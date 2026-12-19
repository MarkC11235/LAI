"""A nemo target takes one agent per session; other targets keep one agent."""

import jarvis.server.app  # noqa: F401  (missions is only importable after the app, as at runtime)
from jarvis.server.missions import busy_by_capacity, target_capacity

MODELS = [
    {"id": "mistral-5-nano", "engine": "nemo", "parallel": 8, "device": "ALL"},
    {"id": "qwen4-35b-c1", "engine": "llama.cpp", "parallel": 2, "device": "SYCL1"},
]
TARGETS = {"ALL": "mistral-5-nano", "SYCL1": "qwen4-35b-c1"}


def test_capacity_follows_nemo_sessions_only():
    assert target_capacity("ALL", TARGETS, MODELS) == 8
    assert target_capacity("SYCL1", TARGETS, MODELS) == 1
    assert target_capacity("HP", TARGETS, MODELS) == 1


def test_busy_once_capacity_is_reached():
    assert busy_by_capacity(["all"] * 7 + ["SYCL1"], TARGETS, MODELS) == {"SYCL1"}
    assert busy_by_capacity(["ALL"] * 8, TARGETS, MODELS) == {"ALL"}
    assert busy_by_capacity([], TARGETS, MODELS) == set()
