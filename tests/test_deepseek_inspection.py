import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("httpx")
from jarvis.server import chat
from jarvis.server.config import load_config
from jarvis.server.db import JarvisDB

SID = "ses_example123456"
BLOCK = f"""<｜DSML｜ calls>
<｜DSML｜ invoke name="inspect_coding_session">
<｜DSML｜ parameter name="session_id" string="true">{SID}</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>"""


@pytest.mark.parametrize(
    "case", ["valid", "wrong_thread", "abort", "truncated", "quoted", "disabled", "native"]
)
def test_split_dsml_chat(tmp_path, monkeypatch, case):
    model = "deepseek-v41-flash-1214"
    db = JarvisDB(tmp_path / "jarvis.db")
    tid = db.create_thread("test")["id"]
    db.upsert_coding_session(
        opencode_session_id=SID,
        title="x",
        project_dir=str(tmp_path),
        model_id=model,
        thread_id=tid if case != "wrong_thread" else None,
    )
    tel = Mock()
    tel.load_registry_models.return_value = (
        {},
        [dict(id=model, device="ALL", tools=True, slot_context=131072)],
    )
    tel.snapshot.return_value = {"loaded_models": [model]}
    rt = Mock()
    rt.all_tool_schemas = AsyncMock(
        return_value=[{"type": "function", "function": {"name": "inspect_coding_session"}}]
    )
    rt.execute = AsyncMock(return_value={"ok": True})
    payloads = []

    class Client:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def stream(self, *args, **kw):
            payloads.append(kw["json"])
            return self

        async def aiter_lines(self):
            text = "Checking." + BLOCK if len(payloads) == 1 else "Result received."
            if case == "abort":
                text = text.replace("inspect_coding_session", "abort_coding_session")
            for c in text:
                yield "data: " + json.dumps({"choices": [{"delta": {"content": c}}]})
            if case == "native" and len(payloads) == 1:
                tc = {
                    "index": 0,
                    "function": {
                        "name": "inspect_coding_session",
                        "arguments": json.dumps(dict(session_id=SID)),
                    },
                }
                yield "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [tc]}}]})
            finish = "length" if case == "truncated" else "stop"
            yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]})
            yield "data: [DONE]"

    monkeypatch.setattr(chat.httpx, "AsyncClient", lambda *a, **kw: Client())

    async def run():
        return [
            event
            async for event in chat.stream_chat_turn(
                config=load_config(),
                db=db,
                tools_runtime=rt,
                telemetry=tel,
                thread_id=tid,
                user_text=BLOCK if case == "quoted" else "Check the session",
                model_id=model,
                enable_tools=case != "disabled",
            )
        ]

    events = asyncio.run(run())
    if case in ("valid", "native"):
        rt.execute.assert_awaited_once_with("inspect_coding_session", {"session_id": SID}, thread_id=tid)
        assert len(payloads) == 2
        assert "Result received." in db.list_messages(tid)[-1]["content"]
    else:
        rt.execute.assert_not_awaited()
        assert "did not run" in db.list_messages(tid)[-1]["content"]
    assert not any("DSML" in e for e in events if "content_delta" in e)
