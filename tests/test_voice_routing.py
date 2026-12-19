"""Voice failover: Victus first, the local containers last (jarvis/server/voice.py)."""

from __future__ import annotations

import asyncio
from typing import ClassVar

import pytest

httpx = pytest.importorskip("httpx")

from jarvis.server import voice  # noqa: E402
from jarvis.server.voice import VoiceEndpoint, VoicePool, build_routing, with_failover  # noqa: E402

VICTUS = "https://mark-victus.tail1234.ts.net:9443"


def _routing():
    return build_routing(
        (("victus", VICTUS),),
        speaches_url="http://127.0.0.1:8001",
        jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004/",
    )


def test_routing_puts_peers_first_on_their_tailnet_ports():
    routing = _routing()
    assert [(ep.node, ep.url) for ep in routing.speaches.endpoints] == [
        ("victus", "https://mark-victus.tail1234.ts.net:8001"),
        ("local", "http://127.0.0.1:8001"),
    ]
    assert routing.piper.endpoints[0].url == "https://mark-victus.tail1234.ts.net:8003"
    assert routing.chatterbox.endpoints[-1].url == "http://127.0.0.1:8004"


def test_failed_node_sits_out_the_cooldown_then_returns():
    now = [0.0]
    a, b = VoiceEndpoint("victus", "https://a"), VoiceEndpoint("local", "http://b")
    pool = VoicePool((a, b), cooldown_s=60.0, clock=lambda: now[0])
    pool.mark_down(a)
    assert pool.ordered() == [b]
    now[0] = 61.0
    assert pool.ordered() == [a, b]


def test_all_nodes_cooling_down_are_still_tried():
    a, b = VoiceEndpoint("victus", "https://a"), VoiceEndpoint("local", "http://b")
    pool = VoicePool((a, b), clock=lambda: 0.0)
    pool.mark_down(a)
    pool.mark_down(b)
    assert pool.ordered() == [a, b]


def _status_error(code: int) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://a")
    return httpx.HTTPStatusError("x", request=req, response=httpx.Response(code, request=req))


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("refused"), httpx.ConnectTimeout("asleep"), _status_error(502)],
)
def test_unreachable_peer_fails_over_to_local(failure):
    pool = _routing().speaches
    tried: list[str] = []

    async def attempt(url: str) -> str:
        tried.append(url)
        if "victus" in url:
            raise failure
        return "ok"

    assert asyncio.run(with_failover(pool, attempt)) == ("ok", "local")
    # The peer now sits out: the next request goes straight to local.
    tried.clear()
    assert asyncio.run(with_failover(pool, attempt)) == ("ok", "local")
    assert tried == ["http://127.0.0.1:8001"]


def test_a_real_http_error_is_not_retried_elsewhere():
    pool = _routing().speaches
    tried: list[str] = []

    async def attempt(url: str) -> str:
        tried.append(url)
        raise _status_error(400)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(with_failover(pool, attempt))
    assert tried == ["https://mark-victus.tail1234.ts.net:8001"]


def test_every_node_down_raises_the_last_error():
    pool = _routing().piper

    async def attempt(url: str) -> str:
        raise httpx.ConnectError(f"down: {url}")

    with pytest.raises(httpx.ConnectError, match=r"127\.0\.0\.1:8003"):
        asyncio.run(with_failover(pool, attempt))


class _FakeClient:
    """httpx.AsyncClient stand-in: Victus refuses connections, local answers."""

    seen: ClassVar[list[str]] = []

    def __init__(self, **_kw) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return False

    async def post(self, url: str, **_kw):
        _FakeClient.seen.append(url)
        req = httpx.Request("POST", url)
        if "mark-victus" in url:
            raise httpx.ConnectError("no route to host", request=req)
        if url.endswith("/v1/audio/transcriptions"):
            return httpx.Response(200, request=req, json={"text": "hello sir"})
        return httpx.Response(200, request=req, content=b"ID3-AUDIO", headers={"content-type": "audio/mpeg"})


def test_stt_and_tts_fall_back_to_local_when_victus_is_down(monkeypatch):
    _FakeClient.seen = []
    monkeypatch.setattr(voice.httpx, "AsyncClient", _FakeClient)
    routing = _routing()

    text, node = asyncio.run(voice.transcribe_with_failover(routing.speaches, b"RIFF....WAVE"))
    assert (text, node) == ("hello sir", "local")

    audio, ctype, node = asyncio.run(
        voice.synthesize_routed(
            text="Systems nominal, sir.", engine="jarvis", voice="jarvis", routing=routing,
        ),
    )
    assert (audio, ctype, node) == (b"ID3-AUDIO", "audio/mpeg", "local")
    assert _FakeClient.seen == [
        "https://mark-victus.tail1234.ts.net:8001/v1/audio/transcriptions",
        "http://127.0.0.1:8001/v1/audio/transcriptions",
        "https://mark-victus.tail1234.ts.net:8003/v1/audio/speech",
        "http://127.0.0.1:8003/v1/audio/speech",
    ]


def test_chatterbox_down_everywhere_falls_back_to_piper_on_victus(monkeypatch):
    seen: list[str] = []

    class Client(_FakeClient):
        async def post(self, url: str, **_kw):
            seen.append(url)
            req = httpx.Request("POST", url)
            if ":8004" in url:
                raise httpx.ConnectError("refused", request=req)
            return httpx.Response(
                200, request=req, content=b"ID3-PIPER", headers={"content-type": "audio/mpeg"},
            )

    monkeypatch.setattr(voice.httpx, "AsyncClient", Client)
    audio, _ctype, node = asyncio.run(
        voice.synthesize_routed(text="Hello.", engine="chatterbox", voice="jarvis", routing=_routing()),
    )
    assert (audio, node) == (b"ID3-PIPER", "victus")
    assert seen == [
        "https://mark-victus.tail1234.ts.net:8004/v1/audio/speech",
        "http://127.0.0.1:8004/v1/audio/speech",
        "https://mark-victus.tail1234.ts.net:8003/v1/audio/speech",
    ]
