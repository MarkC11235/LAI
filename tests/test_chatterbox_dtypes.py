"""Chatterbox's _run mixes fp16 and fp32 ONNX files (tts/chatterbox/server.py).

Loads only _run from the server source, so the server's heavier imports
(transformers, librosa) aren't needed; skipped without onnx/onnxruntime.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

SRC = (Path(__file__).resolve().parent.parent / "tts/chatterbox/server.py").read_text()


def _load_run():
    start = SRC.index("_NP_FOR_ORT = ")
    end = SRC.index("\n\n\ndef ", SRC.index("def _run("))
    ns: dict = {"np": np, "ort": ort}
    exec(SRC[start:end], ns)  # our own source file
    return ns["_run"]


def _identity_session(tmp_path: Path, elem_type: int) -> ort.InferenceSession:
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", elem_type, [1, 3])
    y = helper.make_tensor_value_info("y", elem_type, [1, 3])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path / f"id-{elem_type}.onnx"
    onnx.save(model, path)
    assert TensorProto.FLOAT16 != TensorProto.FLOAT
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def test_fp32_feed_into_fp16_graph_returns_fp32(tmp_path):
    from onnx import TensorProto

    run = _load_run()
    sess = _identity_session(tmp_path, TensorProto.FLOAT16)
    out = run(sess, {"x": np.array([[1.0, 2.5, -3.0]], np.float32)})
    assert out[0].dtype == np.float32
    np.testing.assert_allclose(out[0], [[1.0, 2.5, -3.0]])


def test_fp16_feed_into_fp32_graph_and_ints_untouched(tmp_path):
    from onnx import TensorProto

    run = _load_run()
    out = run(_identity_session(tmp_path, TensorProto.FLOAT), {"x": np.array([[1, 2, 3]], np.float16)})
    assert out[0].dtype == np.float32

    int_sess = _identity_session(tmp_path, TensorProto.INT64)
    ints = run(int_sess, {"x": np.array([[7, 8, 9]], np.int64)})
    assert ints[0].dtype == np.int64


def test_colocate_puts_graph_and_data_in_one_real_folder(tmp_path):
    """The HF cache layout that newer ONNX Runtime rejects: two symlinks into
    different blobs/ subfolders. After _colocate both are real files side by side."""
    import os
    import shutil

    start = SRC.index("def _colocate(")
    end = SRC.index("\n\n\n", start)
    ns: dict = {"os": os, "shutil": shutil, "Path": Path}
    exec(SRC[start:end], ns)  # our own source file
    colocate = ns["_colocate"]

    blobs = tmp_path / "hub/blobs"
    (blobs / "e7").mkdir(parents=True)
    (blobs / "02").mkdir(parents=True)
    (blobs / "e7/graph").write_bytes(b"GRAPH")
    (blobs / "02/data").write_bytes(b"DATA")
    snap = tmp_path / "hub/snapshots/abc/onnx"
    snap.mkdir(parents=True)
    (snap / "m.onnx").symlink_to(blobs / "e7/graph")
    (snap / "m.onnx_data").symlink_to(blobs / "02/data")

    flat = tmp_path / "flat"
    graph = colocate(str(snap / "m.onnx"), str(snap / "m.onnx_data"), "m.onnx", flat)
    assert graph == str(flat / "m.onnx")
    for name, body in (("m.onnx", b"GRAPH"), ("m.onnx_data", b"DATA")):
        f = flat / name
        assert not f.is_symlink() and f.read_bytes() == body
    assert os.path.dirname(os.path.realpath(graph)) == os.path.dirname(os.path.realpath(flat / "m.onnx_data"))
    # Idempotent: a second call keeps the same files.
    assert colocate(str(snap / "m.onnx"), str(snap / "m.onnx_data"), "m.onnx", flat) == graph
