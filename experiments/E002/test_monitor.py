"""Tests of the training monitor: what it writes, that it changes nothing, and what the server serves."""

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

import test_train as toy
import train as T
from monitor import serve
from monitor.writer import Monitor, encode, signed_thumbnail


def decode(item: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(item["b64"]), dtype="<" + np.dtype(item["dtype"]).str[1:]).reshape(item["shape"])


def monitored(tmp_path, name="run", ticks=None):
    training, validation = toy.split(4, 1), toy.split(4, 2)
    examples = [{"split": training, "index": 1, "label": "F0 T+", "family": "F0", "cls": "single", "drive": "T+",
                 "split_name": "train"},
                {"split": validation, "index": 2, "label": "F1 T+", "family": "F1", "cls": "symmetric", "drive": "T+",
                 "split_name": "validation"}]
    rollouts = [{"index": 1, "label": "F0 T+", "family": "F0", "cls": "single", "drive": "T+"}]
    clock = iter(ticks) if ticks is not None else None
    # The monitor lives inside the run directory, which the trainer must be the one to create.
    monitor = Monitor(tmp_path / name / "monitor", examples, rollouts, toy.X, identity={"run_id": name},
                      **({"clock": lambda: next(clock)} if clock else {}))
    assert not (tmp_path / name).exists()
    state = T.train(toy.SETTINGS, toy.SCALES, toy.X, training, validation, toy.pairs(4), 1e-12,
                    tmp_path / name, record={"source": "test"}, monitor=monitor)
    return tmp_path / name / "monitor", state


def test_arrays_survive_the_encoding():
    values = torch.linspace(-1, 1, 24).reshape(4, 6)
    assert np.allclose(decode(encode(values)), values.numpy())
    assert decode(encode(values.to(torch.int8), "int8")).dtype == np.int8
    picture = signed_thumbnail(torch.arange(200.0 * 300).reshape(200, 300) - 3e4)
    assert picture["shape"] == [64, 64] and abs(decode(picture)).max() == 127 and picture["scale"] > 0
    assert signed_thumbnail(torch.zeros(8, 8))["scale"] == 0.0


def test_the_monitor_writes_every_file_the_page_reads(tmp_path):
    directory, state = monitored(tmp_path)
    names = sorted(path.name for path in directory.iterdir())
    assert names == ["live.json", "meta.json", "scalars.jsonl", "status.json", "validation", "weights.json"]
    meta = json.loads((directory / "meta.json").read_text())
    assert [stage["id"] for stage in meta["stages"]] == ["window", "tokens", "embed", "block0", "condition",
                                                        "final_norm", "readout", "output"]
    assert meta["stages"][1]["shape"] == "128 × 28" and meta["parameters"]["total"] == sum(
        stage["parameters"] for stage in meta["stages"])
    assert decode(meta["x_bohr"]).shape == (128,) and meta["planned_updates"] == 6
    lines = [json.loads(line) for line in (directory / "scalars.jsonl").read_text().splitlines()]
    assert [line["u"] for line in lines] == [1, 2, 3, 4, 5, 6]
    assert lines[0]["loss"] == pytest.approx(lines[0]["fit"] + 0.1 * lines[0]["overlap"])
    live = json.loads((directory / "live.json").read_text())
    assert decode(live["y_hist"]).shape == (8, 128) and decode(live["pred_a"]).shape == (8, 128)
    assert decode(live["target"]).shape == (9, 128) and len(live["error_a"]) == 8 and len(live["overlap"]) == 7
    attention = decode(live["attention"]["block0"]["mean"])
    assert attention.shape == (128, 128) and attention.max() == 255
    frames = decode(live["attention"]["block0"]["frames"])
    assert frames.shape == (2, 8, 8) and np.allclose(frames.sum(axis=2), 1.0, atol=1e-5)   # 2 heads here
    weights = json.loads((directory / "weights.json").read_text())
    assert {layer["name"] for layer in weights["layers"]} >= {"embed.weight", "readout.weight", "condition_in.weight"}
    assert all(layer["moved"] > 0 for layer in weights["layers"])        # training moved every matrix
    moved = weights["moved"]                                              # and the page gets the whole curve
    assert moved["updates"][0] == 0 and moved["updates"][-1] == 6 and moved["updates"] == sorted(set(moved["updates"]))
    assert set(moved) == {"updates", "embed", "block0", "condition", "readout"}
    assert all(len(moved[stage]) == len(moved["updates"]) for stage in moved) and moved["embed"][0] == 0.0
    index = json.loads((directory / "validation" / "index.json").read_text())
    assert [entry["epoch"] for entry in index["history"]] == [1, 2, 3] and index["best"] == state["best"]
    epoch = json.loads((directory / "validation" / "epoch-003.json").read_text())
    assert decode(epoch["rollouts"][0]["solver"]).shape == (161, 128) and len(epoch["medians"]) == 5
    assert json.loads((directory / "status.json").read_text())["state"] == "finished"


def test_the_live_window_slides_along_a_trajectory_and_then_moves_to_the_next_example(tmp_path):
    # A clock that jumps two seconds a call makes every update write a live window.
    directory, _ = monitored(tmp_path, ticks=(2.0 * i for i in range(10_000)))
    live = json.loads((directory / "live.json").read_text())
    assert live["tick"] == 8 and live["k"] == 14 and live["example"]["split_name"] == "train"
    assert {"tokens", "embed", "block0", "condition", "readout"} <= set(live["activation_rms"])


def test_training_with_the_real_monitor_is_bit_for_bit_the_training_without_it(tmp_path):
    T.train(toy.SETTINGS, toy.SCALES, toy.X, toy.split(4, 1), toy.split(4, 2), toy.pairs(4), 1e-12,
            tmp_path / "plain", record={"source": "test"})
    monitored(tmp_path, "watched", ticks=(2.0 * i for i in range(10_000)))
    plain = torch.load(tmp_path / "plain" / "checkpoints" / "final.pt", weights_only=False)["model"]
    watched = torch.load(tmp_path / "watched" / "checkpoints" / "final.pt", weights_only=False)["model"]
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
    assert status == 200 and b"LQM training monitor" in body
    assert get(server + "/static/vendor/uPlot.iife.min.js")[1].startswith(b"/*! https://github.com/leeoniya/uPlot")
    assert json.loads(get(server + "/api/runs")[1]) == {"runs": ["run-a"]}
    assert json.loads(get(server + "/data/run-a/meta.json")[1]) == {"ok": True}
    _, body, headers = get(server + "/api/scalars/run-a?from=0")
    assert body == b'{"u":1}\n{"u":2}\n' and headers["X-Next-Offset"] == "16"     # the half line waits
    _, body, headers = get(server + "/api/scalars/run-a?from=16")
    assert body == b"" and headers["X-Next-Offset"] == "16"
    assert headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize("path", ["/data/run-a/../secret.txt", "/data/run-a/../../secret.txt",
                                  "/static/../serve.py", "/data/run-b/meta.json", "/nothing", "/api/scalars/run-b"])
def test_the_server_serves_nothing_outside_the_monitor_files(server, path):
    with pytest.raises(urllib.error.HTTPError) as caught:
        get(server + path)
    assert caught.value.code == 404


def test_the_server_binds_to_this_machine_only():
    import inspect
    assert '("127.0.0.1", args.port)' in inspect.getsource(serve.main)
