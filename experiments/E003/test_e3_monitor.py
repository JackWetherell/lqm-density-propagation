"""Tests of the E003 monitor: the files the page reads, neutrality and the local-only server."""
from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
import torch

import e3_train as T
import test_e3_train as toy
from monitor import serve
from monitor.writer import Monitor, encode


def examples(training, validation):
    """One live example per split, and a training and a validation pulse as the showcase."""
    pick = lambda split, name, drive: {"split": name, "index": split.drives.index(drive),
                                       "label": f"{split.families[split.drives.index(drive)]} {drive}",
                                       "family": split.families[split.drives.index(drive)],
                                       "cls": split.classes[split.drives.index(drive)], "drive": drive}
    return [pick(training, "train", "D"), pick(validation, "validation", "P")], \
           [pick(training, "train", "P"), pick(validation, "validation", "P")]


def baselines(n, j):
    """Copying only, enough to exercise the page's reference lines."""
    return {"copy": (n[:-1], j[:-1])}


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.7   # every second call crosses the live period
        return self.now


def run(tmp_path, monitored: bool):
    training, validation = toy.splits()
    live, showcase = examples(training, validation)
    monitor = Monitor(tmp_path / "run" / "monitor", live, showcase, baselines=baselines, clock=Clock()) if monitored else None
    state = T.train(toy.settings(), toy.SCALES, toy.H, training, validation, tmp_path / "run",
                    branches=toy.branch_inputs(validation), monitor=monitor)
    return state, torch.load(tmp_path / "run" / "checkpoints" / "final.pt", weights_only=False)["model"]


def test_arrays_survive_the_encoding():
    values = np.arange(12, dtype=np.float64).reshape(3, 4) / 7
    o = encode(values)
    back = np.frombuffer(base64.b64decode(o["b64"]), dtype="<f4").reshape(o["shape"])
    np.testing.assert_allclose(back, values, rtol=1e-6)


def test_the_monitor_writes_every_file_the_page_reads(tmp_path):
    state, _ = run(tmp_path, monitored=True)
    folder = tmp_path / "run" / "monitor"
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["parameters"] == sum(p.numel() for p in T.Model(toy.SMALL, toy.SCALES, toy.H).parameters())
    assert [s["id"] for s in meta["stages"]][:2] == ["rows", "embed"] and meta["stages"][-1]["id"] == "update"
    assert len(meta["showcase"]) == 2 and "copy" in meta["showcase"][0]["baselines"]
    lines = (folder / "scalars.jsonl").read_text().splitlines()
    assert len(lines) == state["update"] and {"ln", "lj", "sn", "sj"} <= set(json.loads(lines[0]))
    live = json.loads((folder / "live.json").read_text())
    film = live["films"][0]
    assert len(live["films"]) == 2 and film["z"]["shape"] == [toy.K, 255]
    assert film["attention"][0]["shape"] == [toy.SMALL.heads, toy.K + 1, toy.K + 1]
    assert film["activation_rms"]["embed"]["shape"] == [toy.K + 1]
    assert meta["live"][0]["rows"]["shape"] == [toy.K + 1, 383] and meta["live"][0]["targets"]["shape"] == [toy.K, 255]
    contributions = json.loads((folder / "contributions.json").read_text())
    assert contributions["update"] == live["update"] and len(contributions["films"]) == 2
    assert contributions["films"][0]["parts"]["shape"] == [toy.SMALL.blocks, toy.K + 1, toy.K + 1]
    assert contributions["films"][0]["whole"]["shape"] == [toy.SMALL.blocks, toy.K + 1]
    sensitivity = json.loads((folder / "sensitivity.json").read_text())
    assert sensitivity["update"] == state["update"] and len(sensitivity["films"]) == 2   # written again at the end
    shares = np.frombuffer(base64.b64decode(sensitivity["films"][0]["shares"]["b64"]), dtype="<f4").reshape(toy.K + 1, toy.K + 1)
    np.testing.assert_allclose(shares[1:].sum(axis=1), 1.0, atol=1e-5)
    assert np.all(np.triu(shares, 1) == 0) and np.all(shares[0] == 0)
    index = json.loads((folder / "evaluation" / "index.json").read_text())
    assert [h["epoch"] for h in index["history"]] == [0, 1, 2, 3]
    entry = index["history"][-1]
    assert {"train", "validation"} <= set(entry["exact"]) and "share_switch_intervals" in entry["exact"]["train"]["j"]
    assert set(entry["rollout"]["validation"]["physical"]) >= {"negative_mass_tail", "continuity_rms_bulk"}
    epoch = json.loads((folder / "evaluation" / "epoch-003.json").read_text())
    item = epoch["showcase"][0]
    assert item["exact_dn"]["shape"] == [toy.K, 128] and item["auto_dn"]["shape"] == [toy.K + 1, 128]
    assert item["auto_j"]["shape"] == [toy.K + 1, 127]
    for path in folder.rglob("*.json"):
        json.loads(path.read_text())          # strict JSON: no NaN or infinity anywhere
    status = json.loads((folder / "status.json").read_text())
    assert status["state"] == "finished"


def test_the_untrained_autonomous_state_in_the_showcase_is_the_ground_state(tmp_path):
    run(tmp_path, monitored=True)
    item = json.loads((tmp_path / "run" / "monitor" / "evaluation" / "epoch-000.json").read_text())["showcase"][1]
    dn = np.frombuffer(base64.b64decode(item["auto_dn"]["b64"]), dtype="<f4")
    assert np.all(dn == 0.0)


def test_training_with_the_real_monitor_is_bit_for_bit_the_training_without_it(tmp_path):
    _, plain = run(tmp_path / "plain", monitored=False)
    _, watched = run(tmp_path / "watched", monitored=True)
    assert all(torch.equal(plain[key], watched[key]) for key in plain)


@pytest.fixture
def server(tmp_path):
    runs = tmp_path / "runs"
    (runs / "run-a" / "monitor").mkdir(parents=True)
    (runs / "run-a" / "monitor" / "meta.json").write_text('{"ok": true}')
    (runs / "run-a" / "monitor" / "scalars.jsonl").write_text('{"u":1}\n{"u":2}\n{"u":3')
    (runs / "run-a" / "secret.txt").write_text("not served")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(runs))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.read(), response.headers


def test_the_server_serves_the_page_the_runs_and_whole_lines_of_the_log(server):
    status, body, _ = get(server + "/")
    assert status == 200 and b"LQM E003 training monitor" in body
    assert get(server + "/static/vendor/uPlot.iife.min.js")[1].startswith(b"/*! https://github.com/leeoniya/uPlot")
    assert json.loads(get(server + "/api/runs")[1]) == {"runs": ["run-a"]}
    _, body, headers = get(server + "/api/scalars/run-a?from=0")
    assert body == b'{"u":1}\n{"u":2}\n' and headers["X-Next-Offset"] == "16"


@pytest.mark.parametrize("path", ["/data/run-a/../secret.txt", "/static/../serve.py", "/data/run-b/meta.json", "/nothing"])
def test_the_server_serves_nothing_outside_the_monitor_files(server, path):
    with pytest.raises(urllib.error.HTTPError) as caught:
        get(server + path)
    assert caught.value.code == 404


def test_the_server_binds_to_this_machine_only():
    import inspect
    assert '("127.0.0.1", args.port)' in inspect.getsource(serve.main)


def test_the_server_lists_the_newest_run_first(tmp_path):
    import os
    runs = tmp_path / "runs"
    for name, stamp in (("b-old", 1000), ("a-new", 3000), ("c-middle", 2000)):
        (runs / name / "monitor").mkdir(parents=True)
        meta = runs / name / "monitor" / "meta.json"
        meta.write_text("{}")
        os.utime(meta, (stamp, stamp))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(runs))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        listed = json.loads(get(f"http://127.0.0.1:{httpd.server_address[1]}/api/runs")[1])["runs"]
    finally:
        httpd.shutdown()
    assert listed == ["a-new", "c-middle", "b-old"]
