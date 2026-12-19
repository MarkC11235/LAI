"""OpenCode (:4096) REST & SSE client for shared human + JARVIS coding session control."""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from lai import paths, stack
from lai.render import OPENCODE_PROVIDER


class OpenCodeError(RuntimeError):
    """Raised when OpenCode is unavailable or returns an unexpected response."""


async def check_model_route(client: OpenCodeClient, model_id: str | None, directory: str | None) -> None:
    """Reject confirmed catalogue misses before taking ownership of a new attempt."""
    if not model_id or not hasattr(type(client), "model_visibility"):
        return
    visibility = await client.model_visibility(model_id, directory=directory)
    if visibility in ("model missing", "provider missing", "provider disconnected"):
        raise OpenCodeError(
            f"OpenCode {visibility} for {OPENCODE_PROVIDER}/{model_id} in this project. "
            "No prompt sent. Check the installed config and refresh lai-opencode when idle."
        )


class OpenCodeClient:
    def __init__(self, base_url: str, password_file: Path | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.password_file = password_file or paths.OPENCODE_PASSWORD_FILE
        self._shared_client: httpx.AsyncClient | None = None
        self._shared_auth: tuple[str, str] | None = None

    def _auth(self) -> tuple[str, str] | None:
        try:
            pw = self.password_file.read_text().strip()
            if pw:
                return ("opencode", pw)
        except OSError:
            pass
        return None

    def _get_client(self) -> httpx.AsyncClient:
        auth = self._auth()
        if (
            self._shared_client is None
            or self._shared_client.is_closed
            or self._shared_auth != auth
        ):
            self._shared_auth = auth
            self._shared_client = httpx.AsyncClient(
                base_url=self.base_url,
                auth=auth,
                timeout=30.0,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._shared_client

    async def aclose(self) -> None:
        if self._shared_client is not None and not self._shared_client.is_closed:
            await self._shared_client.aclose()
        self._shared_client = None

    def _client(self, timeout: float = 30.0) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, auth=self._auth(), timeout=timeout)

    @staticmethod
    def _params(directory: str | None) -> dict[str, str]:
        return {"directory": directory} if directory else {}

    async def healthy(self) -> bool:
        try:
            client = self._get_client()
            r = await client.get("/session", timeout=2.5)
            return r.status_code < 500
        except httpx.HTTPError:
            return False

    async def ensure_running(self) -> bool:
        """Ensure OpenCode is answering on loopback; starts lai-opencode systemd unit if installed."""
        if await self.healthy():
            return True
        if not paths.OPENCODE_SYSTEMD_UNIT.exists():
            raise OpenCodeError(
                "OpenCode server is not running and lai-opencode.service is not installed. "
                "Start it with `lai opencode ~/projects` or `lai opencode --install-service ~/projects`."
            )
        proc = await asyncio.to_thread(
            subprocess.run,
            ["systemctl", "--user", "start", "lai-opencode"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise OpenCodeError(f"failed to start lai-opencode: {proc.stderr.strip()}")
        for _ in range(40):
            if await self.healthy():
                return True
            await asyncio.sleep(0.25)
        raise OpenCodeError("lai-opencode started but did not answer on loopback within 10s")

    @staticmethod
    def list_projects(projects_root: str) -> list[dict[str, Any]]:
        root = Path(projects_root).expanduser()
        if not root.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            entries.append({
                "name": child.name,
                "path": str(child.resolve()),
                "is_git": (child / ".git").exists(),
            })
        return entries

    @staticmethod
    def resolve_project_dir(project: str, projects_root: str) -> str:
        """Resolve `project` to a directory inside `projects_root`.

        The argument comes from the model, so it is confined to the root:
        absolute paths, `..` and symlinks that land outside it are refused.
        Callers check file paths against the result, so this is the boundary
        that keeps tools from reading the rest of the filesystem.
        """
        root = Path(projects_root).expanduser().resolve()
        raw = project.strip()
        if not raw:
            return str(root)

        def _inside_root(path: Path) -> Path | None:
            resolved = path.resolve()
            return resolved if resolved.is_dir() and resolved.is_relative_to(root) else None

        candidate = Path(raw).expanduser()
        if candidate.is_absolute():
            inside = _inside_root(candidate)
            if inside is None:
                raise OpenCodeError(
                    f"Project directory '{project}' is outside the projects root ({root})."
                )
            return str(inside)

        direct = _inside_root(root / raw)
        if direct is not None:
            return str(direct)

        # Case-insensitive match inside projects_root
        if root.is_dir():
            lowered = raw.lower()
            children = sorted(root.iterdir())
            for matches in (
                lambda name: name == lowered,
                lambda name: lowered in name,
            ):
                for child in children:
                    if matches(child.name.lower()) and (inside := _inside_root(child)):
                        return str(inside)

        raise OpenCodeError(
            f"Project directory '{project}' not found (checked exact path and under {root})."
        )

    async def list_sessions(self, directory: str | None = None) -> list[dict[str, Any]]:
        client = self._get_client()
        resp = await client.get("/session", params=self._params(directory), timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else []

    async def list_all_sessions(self, directories: list[str | None]) -> list[dict[str, Any]]:
        """Query /session across OpenCode's default dir plus all tracked project dirs."""
        unique_dirs = list(dict.fromkeys([None, *directories]))

        async def _fetch(d: str | None) -> list[dict[str, Any]]:
            try:
                return await self.list_sessions(d)
            except httpx.HTTPError:
                return []

        results = await asyncio.gather(*(_fetch(d) for d in unique_dirs))
        by_id: dict[str, dict[str, Any]] = {}
        for batch in results:
            for item in batch:
                sid = str(item.get("id") or "")
                if sid and sid not in by_id:
                    by_id[sid] = item
        return list(by_id.values())

    async def get_statuses(self, directory: str | None = None) -> dict[str, Any]:
        try:
            client = self._get_client()
            resp = await client.get("/session/status", params=self._params(directory), timeout=6.0)
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, dict) else {}
        except httpx.HTTPError:
            pass
        return {}

    async def get_all_statuses(self, directories: list[str | None]) -> dict[str, Any]:
        """Merge /session/status across default + every tracked project directory."""
        unique_dirs = list(dict.fromkeys([None, *directories]))
        results = await asyncio.gather(*(self.get_statuses(d) for d in unique_dirs))
        merged: dict[str, Any] = {}
        for batch in results:
            for sid, status in batch.items():
                # Prefer an active (non-idle) status if another directory reported idle
                prev = merged.get(sid)
                prev_type = (prev or {}).get("type") if isinstance(prev, dict) else None
                curr_type = status.get("type") if isinstance(status, dict) else None
                if sid not in merged or (prev_type in (None, "idle") and curr_type not in (None, "idle")):
                    merged[sid] = status
        return merged

    async def create_session(self, directory: str, title: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if title:
            body["title"] = title
        client = self._get_client()
        resp = await client.post("/session", params=self._params(directory), json=body, timeout=15.0)
        resp.raise_for_status()
        return resp.json()

    async def send_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        directory: str | None = None,
        model_id: str | None = None,
        async_mode: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "parts": [{"type": "text", "text": prompt}],
        }
        if model_id:
            body["model"] = {"providerID": OPENCODE_PROVIDER, "modelID": model_id}

        endpoint = f"/session/{session_id}/prompt_async" if async_mode else f"/session/{session_id}/message"
        req_timeout = 30.0 if async_mode else 180.0
        client = self._get_client()
        resp = await client.post(endpoint, params=self._params(directory), json=body, timeout=req_timeout)
        if async_mode and resp.status_code == 404:
            # Older OpenCode versions only expose /message
            resp = await client.post(
                f"/session/{session_id}/message",
                params=self._params(directory),
                json=body,
                timeout=180.0,
            )
        resp.raise_for_status()
        if not resp.content:
            return {"accepted": True}
        try:
            return resp.json()
        except ValueError:
            return {"accepted": True}

    async def model_visibility(self, model_id: str, directory: str | None = None) -> str:
        """Inspect the LAI route in this project's live OpenCode catalogue."""
        try:
            response = await self._get_client().get("/provider", params=self._params(directory), timeout=5)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError, OSError):
            return "unknown"
        providers = data.get("all") if isinstance(data, dict) else None
        if not isinstance(providers, list) or not all(
            isinstance(p, dict) and isinstance(p.get("id"), str) for p in providers
        ):
            return "unknown"
        provider = next((p for p in providers if p["id"] == OPENCODE_PROVIDER), None)
        if provider is None:
            return "provider missing"
        models = provider.get("models")
        if not isinstance(models, dict):
            return "unknown"
        if model_id not in models:
            return "model missing"
        connected = data.get("connected")
        if isinstance(connected, list) and all(isinstance(key, str) for key in connected):
            return "connected" if OPENCODE_PROVIDER in connected else "provider disconnected"
        return "listed"

    async def observe_session(self, session_id: str, directory: str | None = None):
        """Strict reads for decisions. Only a missing session itself counts as lost."""
        client = self._get_client()
        params = self._params(directory)
        session = await client.get(f"/session/{session_id}", params=params, timeout=8)
        session.raise_for_status()
        if session.json().get("id") != session_id:
            raise OpenCodeError("Unexpected session identity")

        async def read(path, shape):
            response = await client.get(path, params=params, timeout=8)
            if not response.is_success:
                raise OpenCodeError(f"Observation unavailable ({response.status_code})")
            data = response.json()
            if not isinstance(data, shape):
                raise OpenCodeError("Invalid observation")
            return data

        messages, permissions, questions = await asyncio.gather(
            read(f"/session/{session_id}/message", list), read("/permission", list), read("/question", list)
        )
        statuses = await read("/session/status", dict)
        def relevant(items):
            return [p for p in items if (p.get("sessionID") or p.get("session_id")) == session_id]
        status = statuses.get(session_id, {"type": "idle"})
        if not isinstance(status, dict) or not status.get("type"):
            raise OpenCodeError("Invalid status")
        diffs = None
        if status["type"] == "idle":
            with contextlib.suppress(OpenCodeError, httpx.HTTPError, ValueError):
                diffs = await read(f"/session/{session_id}/diff", list)
        return dict(session=session.json(), messages=messages, status=status,
                    permissions=relevant(permissions),
                    questions=relevant(questions), diffs=diffs or [], diffs_available=diffs is not None)

    async def get_session_detail(self, session_id: str, directory: str | None = None) -> dict[str, Any]:
        params = self._params(directory)
        client = self._get_client()
        s_resp = await client.get(f"/session/{session_id}", params=params, timeout=15.0)
        s_resp.raise_for_status()
        session = s_resp.json()

        messages: list[dict[str, Any]] = []
        m_resp = await client.get(f"/session/{session_id}/message", params=params, timeout=15.0)
        if m_resp.status_code == 200:
            raw = m_resp.json()
            if isinstance(raw, list):
                messages = raw

        diffs: list[dict[str, Any]] = []
        try:
            d_resp = await client.get(f"/session/{session_id}/diff", params=params, timeout=15.0)
            if d_resp.status_code == 200:
                raw_d = d_resp.json()
                if isinstance(raw_d, list):
                    diffs = raw_d
        except httpx.HTTPError:
            pass

        statuses = await self.get_statuses(directory)
        permissions = await self.list_permissions(directory)
        session_perms = [
            p for p in permissions
            if p.get("sessionID") == session_id or p.get("session_id") == session_id
        ]
        questions = await self.list_questions(directory)
        session_questions = [q for q in questions if q.get("sessionID") == session_id]

        return {
            "session": session,
            "status": statuses.get(session_id, {"type": "idle"}),
            "messages": messages,
            "diffs": diffs,
            "permissions": session_perms,
            "questions": session_questions,
        }

    async def abort_session(self, session_id: str, directory: str | None = None) -> dict[str, Any]:
        client = self._get_client()
        resp = await client.post(f"/session/{session_id}/abort", params=self._params(directory), timeout=10.0)
        resp.raise_for_status()
        return {"aborted": True, "session_id": session_id}

    async def delete_session(
        self,
        session_id: str,
        directory: str | None = None,
        *,
        extra_directories: list[str] | None = None,
    ) -> dict[str, Any]:
        """Delete a session, scoping the request to the directory OpenCode filed it under.

        OpenCode resolves sessions per project instance (the `directory` query param),
        so a DELETE scoped to the wrong directory 404s even though the session exists.
        Find the session's own `directory` first, then delete it there.
        """
        client = self._get_client()
        candidates = list(dict.fromkeys([directory, *(extra_directories or []), None]))

        found_dir: str | None = None
        found = False
        for cand in candidates:
            try:
                r = await client.get(f"/session/{session_id}", params=self._params(cand), timeout=8.0)
            except httpx.HTTPError:
                continue
            if r.status_code == 200:
                found = True
                try:
                    info = r.json()
                except ValueError:
                    info = {}
                own = str(info.get("directory") or "") if isinstance(info, dict) else ""
                found_dir = own or cand
                break
        if not found:
            # Not visible under any directory we know: nothing left to delete.
            return {"deleted": False, "not_found": True, "session_id": session_id}

        attempts: list[str] = []
        for cand in dict.fromkeys([found_dir, *candidates]):
            headers = {"x-opencode-directory": cand} if cand else None
            resp = await client.delete(
                f"/session/{session_id}", params=self._params(cand), headers=headers, timeout=10.0,
            )
            if resp.status_code == 404:
                attempts.append(f"{cand or '(default)'}: 404 {resp.text[:120].strip()}")
                continue
            if resp.status_code >= 400:
                raise OpenCodeError(
                    f"OpenCode DELETE /session/{session_id} returned {resp.status_code}: "
                    f"{resp.text[:200].strip()}"
                )
            # OpenCode answers `true`/`false`; a `false` body means nothing was removed.
            try:
                body = resp.json() if resp.content else True
            except ValueError:
                body = True
            if body is False:
                raise OpenCodeError(f"OpenCode reported session {session_id} was not deleted")
            return {"deleted": True, "session_id": session_id, "directory": cand}

        raise OpenCodeError(
            f"OpenCode lists session {session_id} but refused to delete it ("
            + "; ".join(attempts) + ")"
        )

    async def list_permissions(self, directory: str | None = None) -> list[dict[str, Any]]:
        try:
            client = self._get_client()
            resp = await client.get("/permission", params=self._params(directory), timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, list) else []
        except httpx.HTTPError:
            pass
        return []

    async def list_all_permissions(self, directories: list[str | None]) -> list[dict[str, Any]]:
        """Merge pending /permission prompts across default + tracked project directories."""
        unique_dirs = list(dict.fromkeys([None, *directories]))
        results = await asyncio.gather(*(self.list_permissions(d) for d in unique_dirs))
        by_id: dict[str, dict[str, Any]] = {}
        for batch in results:
            for perm in batch:
                pid = str(perm.get("id") or "")
                if pid and pid not in by_id:
                    by_id[pid] = perm
        return list(by_id.values())

    async def list_questions(self, directory: str | None = None) -> list[dict[str, Any]]:
        """Pending questions from OpenCode's `question` tool (GET /question).

        Each is {id, sessionID, questions: [{question, header, options: [{label,
        description}], multiple?}], tool: {messageID, callID}}. The session stays
        busy until the question is answered or rejected; a new prompt only queues.
        """
        try:
            client = self._get_client()
            resp = await client.get("/question", params=self._params(directory), timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, list) else []
        except (httpx.HTTPError, ValueError):
            pass
        return []

    async def list_all_questions(self, directories: list[str | None]) -> list[dict[str, Any]]:
        """Merge pending questions across default + tracked project directories."""
        unique_dirs = list(dict.fromkeys([None, *directories]))
        results = await asyncio.gather(*(self.list_questions(d) for d in unique_dirs))
        by_id: dict[str, dict[str, Any]] = {}
        for batch in results:
            for q in batch:
                qid = str(q.get("id") or "")
                if qid and qid not in by_id:
                    by_id[qid] = q
        return list(by_id.values())

    async def reply_question(
        self,
        question_id: str,
        answers: list[list[str]],
        *,
        directory: str | None = None,
    ) -> dict[str, Any]:
        """Answer a pending question: one list of chosen labels (or free text) per question."""
        client = self._get_client()
        resp = await client.post(
            f"/question/{question_id}/reply",
            params=self._params(directory),
            json={"answers": answers},
            timeout=10.0,
        )
        resp.raise_for_status()
        return {"ok": True, "question_id": question_id, "answers": answers}

    async def reject_question(self, question_id: str, *, directory: str | None = None) -> dict[str, Any]:
        """Dismiss a pending question; the agent continues without an answer."""
        client = self._get_client()
        resp = await client.post(
            f"/question/{question_id}/reject", params=self._params(directory), timeout=10.0,
        )
        resp.raise_for_status()
        return {"ok": True, "question_id": question_id, "rejected": True}

    async def reply_permission(
        self,
        session_id: str,
        permission_id: str,
        decision: str,
        *,
        directory: str | None = None,
    ) -> dict[str, Any]:
        """decision: 'once' | 'always' | 'reject'."""
        if decision not in ("once", "always", "reject"):
            raise OpenCodeError("decision must be 'once', 'always', or 'reject'")
        params = self._params(directory)
        client = self._get_client()
        # OpenCode API supports POST /permission/{id}/reply or /session/{sid}/permissions/{pid}
        resp = await client.post(
            f"/permission/{permission_id}/reply",
            params=params,
            json={"reply": decision},
            timeout=10.0,
        )
        if resp.status_code == 404:
            resp = await client.post(
                f"/session/{session_id}/permissions/{permission_id}",
                params=params,
                json={"response": decision},
                timeout=10.0,
            )
        resp.raise_for_status()
        return {"ok": True, "permission_id": permission_id, "decision": decision}

    async def stream_events(self, directory: str | None = None) -> AsyncIterator[str]:
        async with (
            self._client(timeout=None) as client,
            client.stream("GET", "/event", params=self._params(directory)) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                yield line + "\n"

    def external_session_url(self, session_id: str, *, use_tailscale: bool = False) -> str:
        if use_tailscale:
            dns = stack.tailscale_dns_name()
            if dns:
                return f"https://{dns}:8443/session/{session_id}"
        return f"{self.base_url}/session/{session_id}"
