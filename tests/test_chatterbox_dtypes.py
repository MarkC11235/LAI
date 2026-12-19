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
