"""Tests of the Dataset v1 figures: they are drawn from the table and the archives alone."""

from __future__ import annotations

import pytest

import v1_figures

PNG = b"\x89PNG\r\n\x1a\n"
SAMPLE = ("sample_systems.png", "sample_responses.png", "sample_responses_1e.png",
          "sample_reach.png", "sample_change.png")


def test_without_a_run_only_the_families_are_drawn(tiny_v1_tables, tmp_path, capsys):
    out = tmp_path / "figures"
    assert v1_figures.main(["--out", str(out)]) == 0
    assert sorted(path.name for path in out.iterdir()) == ["families.png"]
    assert (out / "families.png").read_bytes().startswith(PNG)


def test_every_figure_is_drawn_from_a_run(tiny_v1, tiny_v1_tables, tmp_path, capsys):
    out = tmp_path / "figures"
    assert v1_figures.main(["--out", str(out), "--runs", str(tiny_v1["run_dir"])]) == 0
    assert sorted(path.name for path in out.iterdir()) == sorted(("families.png", *SAMPLE))
    for path in out.iterdir():
        assert path.read_bytes().startswith(PNG) and path.stat().st_size > 10_000
    printed = capsys.readouterr().out.split()
    assert sorted(name.rsplit("/", 1)[-1] for name in printed) == sorted(("families.png", *SAMPLE))
    # The run directory is read and never written to.
    assert not (tiny_v1["run_dir"] / "figures").exists()


def test_archives_of_several_shards_are_read_together(tiny_v1, tiny_v1_tables):
    archives = v1_figures.load_archives([tiny_v1["run_dir"], tiny_v1["run_dir"]])
    assert len(archives) == 42
    assert v1_figures.stored_families(archives) == ["V1S001", "V1D001", "V1A002"]
    x, n = v1_figures.read(archives, "V1D001", "2e", "B+", "x", "n")
    assert n.shape[1] == x.size and n.shape[0] > 1


def test_a_one_electron_run_is_drawn_without_the_other_sector(tiny_v1_phased, tiny_v1_tables, tmp_path):
    out = tmp_path / "figures"
    assert v1_figures.main(["--out", str(out), "--runs", str(tiny_v1_phased["1e"]["run_dir"])]) == 0
    assert sorted(path.name for path in out.iterdir()) == sorted(
        name for name in ("families.png", *SAMPLE) if name != "sample_responses_1e.png")


def test_a_sealed_family_is_never_offered_to_a_figure_or_opened(tiny_v1_phased, tiny_v1_tables,
                                                                tmp_path, monkeypatch):
    # Athena's case: the standalone command on a run that holds all three splits.
    import numpy as np

    text = tiny_v1_tables.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("V1D001"))
    tiny_v1_tables.write_text(text.replace(row, row[: -len("train")] + "test"), encoding="utf-8")
    run_dir = tiny_v1_phased["1e"]["run_dir"]
    archives = v1_figures.load_archives([run_dir])
    assert any(name.startswith("V1D001") for name in archives)  # its archives are in the run
    assert v1_figures.sealed_families() == {"V1D001"}
    assert v1_figures.stored_families(archives) == ["V1S001", "V1A002"]

    opened, real = [], np.load

    def spy(path, *args, **kwargs):
        opened.append(str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(v1_figures.np, "load", spy)
    with pytest.raises(ValueError, match="sealed test split"):
        v1_figures.read(archives, "V1D001", "1e", "Z", "n")
    assert opened == []  # refused before the archive is opened
    out = tmp_path / "figures"
    assert v1_figures.main(["--out", str(out), "--runs", str(run_dir)]) == 0
    assert opened and not any("V1D001" in path for path in opened)
    assert (out / "sample_systems.png").exists()
