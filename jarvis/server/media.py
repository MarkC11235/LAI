"""Async image & video generation manager backed by llama-swap + sd-server.

Images go through llama-swap's OpenAI-compatible POST /v1/images/generations
(which automatically swaps the SYCL1 backend via the co-residency matrix while
keeping J.A.R.V.I.S. resident on SYCL0).

Videos go through llama-swap's /upstream/<model-id>/sdcpp/v1/vid_gen passthrough
and poll /sdcpp/v1/jobs/<upstream-id>, emitting live progress over EventHub SSE.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from jarvis.server.config import ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.telemetry import TelemetryCollector

DEFAULT_IMAGE_WIDTH = 1024
DEFAULT_IMAGE_HEIGHT = 1024
DEFAULT_VIDEO_WIDTH = 832
DEFAULT_VIDEO_HEIGHT = 480
DEFAULT_VIDEO_FRAMES = 33
DEFAULT_VIDEO_FPS = 16


class MediaError(RuntimeError):
    """User-facing media generation failure."""


def sniff_media_format(data: bytes, *, default_kind: str) -> tuple[str, str]:
    """Infer (extension, mime_type) from magic bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg", "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp", "image/webp"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm", "video/webm"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return ".mp4", "video/mp4"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return ".avi", "video/x-msvideo"
    if default_kind == "video":
        return ".webm", "video/webm"
    return ".png", "image/png"


def _clamp_dim(value: Any, default: int, *, minimum: int = 256, maximum: int = 2048) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    n = max(minimum, min(maximum, n))
    return (n // 16) * 16


def parse_sdcpp_progress(state: dict[str, Any]) -> tuple[float | None, str]:
    """Parse sd-server /sdcpp/v1/jobs/{id} progress into (fraction 0..1, human stage label).

    sd-server returns a structured progress object:
      {"stage": "sampling", "completed": 5, "total": 20, "unit": "steps"}
    Older or alternative servers may return a scalar float (0..1 or 0..100).
    """
    raw = state.get("progress")
    if isinstance(raw, (int, float)):
        prog = float(raw)
        if prog > 1.0:
            prog = prog / 100.0
        prog = max(0.05, min(0.99, prog))
        return prog, f"Rendering · {round(prog * 100)}%"

    if not isinstance(raw, dict):
        status = str(state.get("status") or "").lower()
        if status == "queued":
            return 0.03, "Queued on SYCL1"
        if status == "running":
            return None, "Running"
        return None, ""

    stage = str(raw.get("stage") or "").strip().lower()
    completed = raw.get("completed")
    total = raw.get("total")
    unit = str(raw.get("unit") or "").strip()
    has_ratio = (
        isinstance(completed, (int, float))
        and isinstance(total, (int, float))
        and float(total) > 0
    )
    ratio = max(0.0, min(1.0, float(completed) / float(total))) if has_ratio else None

    if stage in ("queued", "waiting"):
        return 0.03, "Queued on SYCL1"
    if stage in ("preparing", "loading", "load_model"):
        if ratio is not None:
            return 0.04 + 0.06 * ratio, f"Loading weights ({int(completed)}/{int(total)})"
        return 0.06, "Loading weights"
    if stage in ("conditioning", "vae_encode"):
        label = "Encoding prompt" if stage == "conditioning" else "Encoding latents"
        return 0.12, label
    if stage == "sampling":
        if ratio is not None:
            pct = 0.15 + 0.75 * ratio
            suffix = f" {unit}" if unit else ""
            return pct, f"Sampling {int(completed)}/{int(total)}{suffix}"
        return 0.20, "Sampling"
    if stage == "vae_decode":
        if ratio is not None:
            return 0.91 + 0.06 * ratio, f"Decoding VAE ({int(completed)}/{int(total)})"
        return 0.93, "Decoding VAE"
    if stage == "encoding":
        return 0.97, "Encoding output"

    if ratio is not None:
        pretty = stage.replace("_", " ").title() if stage else "Rendering"
        return max(0.05, min(0.99, ratio)), f"{pretty} ({int(completed)}/{int(total)})"
    if stage:
        return None, stage.replace("_", " ").title()
    return None, ""


def _extract_b64_payload(payload: Any) -> bytes | None:
    """Pull base64 media bytes out of OpenAI or sd-server native response shapes."""
    if not isinstance(payload, dict):
        return None
    # OpenAI /v1/images/generations: {"data": [{"b64_json": "..."}]}
    # sd-server /sdcpp/v1/jobs/{id}: {"result": {"data": [{"b64_json": "..."}]}} or {"outputs": [...]}
    candidates: list[Any] = []
    for key in ("data", "outputs", "files", "videos", "images"):
        val = payload.get(key)
        if isinstance(val, list):
            candidates.extend(val)
    result = payload.get("result")
    if isinstance(result, dict):
        for key in ("data", "outputs", "files", "videos", "images"):
            val = result.get(key)
            if isinstance(val, list):
                candidates.extend(val)
        for key in ("b64_json", "b64", "video_b64", "data_url"):
            if isinstance(result.get(key), str):
                candidates.append(result[key])
    for key in ("b64_json", "b64", "video_b64", "data_url"):
        if isinstance(payload.get(key), str):
            candidates.append(payload[key])

    for item in candidates:
        raw_str: str | None = None
        if isinstance(item, str):
            raw_str = item
        elif isinstance(item, dict):
            for k in ("b64_json", "b64", "video_b64", "content", "data"):
                if isinstance(item.get(k), str) and item[k]:
                    raw_str = item[k]
                    break
        if not raw_str:
            continue
        if raw_str.startswith("data:") and "," in raw_str:
            raw_str = raw_str.split(",", 1)[1]
        try:
            decoded = base64.b64decode(raw_str, validate=True)
            if len(decoded) >= 64:
                return decoded
        except ValueError:
            continue
    return None


def _extract_output_url(payload: Any) -> str | None:
    """If sd-server returned a relative download URL instead of inline base64, find it."""
    if not isinstance(payload, dict):
        return None
    sources = [payload]
    if isinstance(payload.get("result"), dict):
        sources.append(payload["result"])
    for src in sources:
        for key in ("url", "output_url", "download_url", "path"):
            if isinstance(src.get(key), str) and src[key]:
                return src[key]
        for list_key in ("data", "outputs", "files", "videos", "images"):
            items = src.get(list_key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        for key in ("url", "output_url", "download_url"):
                            if isinstance(item.get(key), str) and item[key]:
                                return item[key]
    return None


class MediaManager:
    """Owns media job dispatch, background polling, cancellation, and safe file storage."""

    def __init__(
        self,
        *,
        config: ServerConfig,
        db: JarvisDB,
        telemetry: TelemetryCollector,
        publish: Callable[[str, dict[str, Any]], None],
    ) -> None:
        self.config = config
        self.db = db
        self.telemetry = telemetry
        self.publish = publish
        self.media_dir = config.resolved_media_dir
        self.media_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            self.media_dir.chmod(0o700)
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def available_models(self, kind: str | None = None) -> list[dict[str, Any]]:
        _, models = self.telemetry.load_registry_models()
        out = [m for m in models if m.get("engine") == "sd.cpp"]
        if kind in ("image", "video"):
            out = [m for m in out if m.get("modality") == kind]
        return out

    def resolve_model(self, kind: str, requested: str | None = None) -> dict[str, Any]:
        if kind not in ("image", "video"):
            raise MediaError(f"Unsupported media kind {kind!r}; expected 'image' or 'video'")
        candidates = self.available_models(kind)
        if not candidates:
            raise MediaError(
                f"No enabled {kind} generation model in models.py. "
                f"Enable a {kind} sd.cpp entry and run `lai gen && lai restart`."
            )
        if requested:
            chosen = next((m for m in candidates if m["id"] == requested), None)
            if chosen is None:
                known = ", ".join(m["id"] for m in candidates)
                raise MediaError(f"Unknown or disabled {kind} model {requested!r}. Enabled: {known}")
            return chosen
        settings = self.db.get_settings()
        pref_key = "default_image_model" if kind == "image" else "default_video_model"
        preferred = str(settings.get(pref_key) or "")
        if preferred:
            match = next((m for m in candidates if m["id"] == preferred), None)
            if match:
                return match
        return candidates[0]

    def resolve_file_path(self, job: dict[str, Any]) -> Path | None:
        file_name = str(job.get("file_name") or "").strip()
        if not file_name or "/" in file_name or "\\" in file_name or file_name.startswith("."):
            return None
        candidate = (self.media_dir / file_name).resolve()
        root = self.media_dir.resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    async def start_job(
        self,
        *,
        kind: str,
        prompt: str,
        model_id: str | None = None,
        negative_prompt: str = "",
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        seed: int | None = None,
        video_frames: int | None = None,
        fps: int | None = None,
        thread_id: str | None = None,
        wait: bool = False,
    ) -> dict[str, Any]:
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise MediaError("Prompt cannot be empty")
        model = self.resolve_model(kind, model_id)
        if kind == "video":
            w = _clamp_dim(width, DEFAULT_VIDEO_WIDTH, minimum=256, maximum=1280)
            h = _clamp_dim(height, DEFAULT_VIDEO_HEIGHT, minimum=256, maximum=1280)
        else:
            w = _clamp_dim(width, DEFAULT_IMAGE_WIDTH, minimum=256, maximum=2048)
            h = _clamp_dim(height, DEFAULT_IMAGE_HEIGHT, minimum=256, maximum=2048)

        params: dict[str, Any] = {"width": w, "height": h}
        if steps is not None and int(steps) > 0:
            params["steps"] = max(1, min(int(steps), 100))
        if cfg_scale is not None:
            params["cfg_scale"] = float(cfg_scale)
        if seed is not None:
            params["seed"] = int(seed)
        if kind == "video":
            params["video_frames"] = max(5, min(int(video_frames or DEFAULT_VIDEO_FRAMES), 161))
            params["fps"] = max(4, min(int(fps or DEFAULT_VIDEO_FPS), 60))

        job = self.db.create_media_job(
            kind=kind,
            model_id=model["id"],
            prompt=clean_prompt,
            negative_prompt=negative_prompt or "",
            params=params,
            thread_id=thread_id,
        )
        self.publish("media_job_updated", {"job": job})

        task = asyncio.create_task(self._run_job(job["id"]), name=f"media-job-{job['id']}")
        self._tasks[job["id"]] = task
        task.add_done_callback(lambda _t, jid=job["id"]: self._tasks.pop(jid, None))

        if wait:
            await task
            return self.db.get_media_job(job["id"]) or job
        return job

    async def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        job = self.db.get_media_job(job_id)
        if not job:
            return None
        upstream_id = str(job.get("upstream_job_id") or "")
        if upstream_id and job["status"] in ("queued", "running"):
            model_enc = urllib.parse.quote(job["model_id"], safe="")
            cancel_url = (
                f"{self.config.swap_base_url}/upstream/{model_enc}"
                f"/sdcpp/v1/jobs/{upstream_id}/cancel"
            )
            with contextlib.suppress(Exception):
                async with httpx.AsyncClient(timeout=10.0) as client:
                    await client.post(cancel_url)
        task = self._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
        if job["status"] in ("queued", "running"):
            job = self.db.update_media_job(
                job_id,
                status="cancelled",
                error="Cancelled by user",
                completed_at=time.time(),
            )
            if job:
                self.publish("media_job_updated", {"job": job})
        return job

    async def delete_job(self, job_id: str) -> bool:
        job = self.db.get_media_job(job_id)
        if not job:
            return False
        if job["status"] in ("queued", "running"):
            await self.cancel_job(job_id)
        path = self.resolve_file_path(job)
        if path:
            with contextlib.suppress(OSError):
                path.unlink()
        deleted = self.db.delete_media_job(job_id)
        if deleted:
            self.publish("media_job_deleted", {"id": job_id})
            return True
        return False

    async def shutdown(self) -> None:
        for task in list(self._tasks.values()):
            task.cancel()
        for task in list(self._tasks.values()):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._tasks.clear()

    async def _run_job(self, job_id: str) -> None:
        job = self.db.get_media_job(job_id)
        if not job:
            return
        job = self.db.update_media_job(
            job_id, status="running", progress=0.05, stage="Starting on SYCL1",
        ) or job
        self.publish("media_job_updated", {"job": job})
        try:
            if job["kind"] == "video":
                raw = await self._execute_video_job(job)
            else:
                raw = await self._execute_image_job(job)

            ext, mime = sniff_media_format(raw, default_kind=job["kind"])
            file_name = f"{job_id}{ext}"
            dest = self.media_dir / file_name
            dest.write_bytes(raw)
            done = self.db.update_media_job(
                job_id,
                status="completed",
                progress=1.0,
                stage="Complete",
                file_name=file_name,
                mime_type=mime,
                completed_at=time.time(),
            )
            if done:
                self.publish("media_job_completed", {"job": done})
                self.publish("media_job_updated", {"job": done})
        except asyncio.CancelledError:
            cur = self.db.get_media_job(job_id)
            if cur and cur["status"] in ("queued", "running"):
                cancelled = self.db.update_media_job(
                    job_id,
                    status="cancelled",
                    error="Cancelled",
                    completed_at=time.time(),
                )
                if cancelled:
                    self.publish("media_job_updated", {"job": cancelled})
            raise
        except Exception as exc:
            failed = self.db.update_media_job(
                job_id,
                status="failed",
                error=str(exc)[:500],
                completed_at=time.time(),
            )
            if failed:
                self.publish("media_job_failed", {"job": failed})
                self.publish("media_job_updated", {"job": failed})

    async def _execute_image_job(self, job: dict[str, Any]) -> bytes:
        params = job.get("params") or {}
        width = int(params.get("width") or DEFAULT_IMAGE_WIDTH)
        height = int(params.get("height") or DEFAULT_IMAGE_HEIGHT)
        model_enc = urllib.parse.quote(job["model_id"], safe="")
        base = f"{self.config.swap_base_url}/upstream/{model_enc}"

        native_body: dict[str, Any] = {
            "prompt": job["prompt"],
            "width": width,
            "height": height,
        }
        if job.get("negative_prompt"):
            native_body["negative_prompt"] = job["negative_prompt"]
        if "steps" in params:
            native_body["sample_steps"] = params["steps"]
        if "cfg_scale" in params:
            native_body["cfg_scale"] = params["cfg_scale"]
        if "seed" in params:
            native_body["seed"] = params["seed"]

        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
            # Prefer sd-server's async /sdcpp/v1/img_gen for live step progress & cancel;
            # fall back to OpenAI /v1/images/generations if an older backend returns 404/405.
            submit = await client.post(f"{base}/sdcpp/v1/img_gen", json=native_body)
            if submit.status_code in (200, 202):
                return await self._finish_sdcpp_submission(client, job, base, submit, timeout_s=600.0)
            if submit.status_code not in (404, 405):
                raise MediaError(f"sd-server img_gen HTTP {submit.status_code}: {submit.text[:300]}")

            openai_body: dict[str, Any] = {
                "model": job["model_id"],
                "prompt": job["prompt"],
                "n": 1,
                "size": f"{width}x{height}",
                "response_format": "b64_json",
            }
            if job.get("negative_prompt"):
                openai_body["negative_prompt"] = job["negative_prompt"]
            if "steps" in params:
                openai_body["sample_steps"] = params["steps"]
            if "cfg_scale" in params:
                openai_body["cfg_scale"] = params["cfg_scale"]
            if "seed" in params:
                openai_body["seed"] = params["seed"]

            resp = await client.post(f"{self.config.swap_base_url}/v1/images/generations", json=openai_body)
            if resp.status_code != 200:
                raise MediaError(f"sd-server HTTP {resp.status_code}: {resp.text[:300]}")
            payload = resp.json()
            raw = _extract_b64_payload(payload)
            if raw:
                return raw
            rel_url = _extract_output_url(payload)
            if rel_url:
                return await self._download_upstream_output(client, job["model_id"], rel_url)
            raise MediaError("sd-server returned no image payload")

    async def _execute_video_job(self, job: dict[str, Any]) -> bytes:
        params = job.get("params") or {}
        model_enc = urllib.parse.quote(job["model_id"], safe="")
        base = f"{self.config.swap_base_url}/upstream/{model_enc}"
        body: dict[str, Any] = {
            "prompt": job["prompt"],
            "width": int(params.get("width") or DEFAULT_VIDEO_WIDTH),
            "height": int(params.get("height") or DEFAULT_VIDEO_HEIGHT),
            "video_frames": int(params.get("video_frames") or DEFAULT_VIDEO_FRAMES),
            "fps": int(params.get("fps") or DEFAULT_VIDEO_FPS),
        }
        if job.get("negative_prompt"):
            body["negative_prompt"] = job["negative_prompt"]
        if "steps" in params:
            body["sample_steps"] = params["steps"]
        if "cfg_scale" in params:
            body["cfg_scale"] = params["cfg_scale"]
        if "seed" in params:
            body["seed"] = params["seed"]

        async with httpx.AsyncClient(timeout=httpx.Timeout(900.0, connect=30.0)) as client:
            submit = await client.post(f"{base}/sdcpp/v1/vid_gen", json=body)
            if submit.status_code not in (200, 202):
                raise MediaError(f"sd-server vid_gen HTTP {submit.status_code}: {submit.text[:300]}")
            return await self._finish_sdcpp_submission(client, job, base, submit, timeout_s=3600.0)

    async def _finish_sdcpp_submission(
        self,
        client: httpx.AsyncClient,
        job: dict[str, Any],
        base: str,
        submit: httpx.Response,
        *,
        timeout_s: float,
    ) -> bytes:
        ct = submit.headers.get("content-type", "").lower()
        if ct.startswith(("video/", "image/")) or ct == "application/octet-stream":
            return submit.content

        payload = submit.json()
        immediate = _extract_b64_payload(payload)
        if immediate:
            return immediate
        upstream_id = str(payload.get("id") or payload.get("job_id") or "")
        if not upstream_id:
            rel_url = _extract_output_url(payload)
            if rel_url:
                return await self._download_upstream_output(client, job["model_id"], rel_url)
            raise MediaError(f"Unexpected sd-server response: {submit.text[:300]}")

        poll_path = str(payload.get("poll_url") or f"/sdcpp/v1/jobs/{upstream_id}")
        if not poll_path.startswith("/"):
            poll_path = f"/{poll_path}"
        updated = self.db.update_media_job(job["id"], upstream_job_id=upstream_id)
        if updated:
            self.publish("media_job_updated", {"job": updated})

        last_prog = float(job.get("progress") or 0.05)
        last_stage = str(job.get("stage") or "")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            await asyncio.sleep(1.0)
            poll = await client.get(f"{base}{poll_path}", timeout=30.0)
            if poll.status_code != 200:
                raise MediaError(f"sd-server job poll HTTP {poll.status_code}: {poll.text[:300]}")
            state = poll.json()
            status = str(state.get("status") or "").lower()
            prog, stage_label = parse_sdcpp_progress(state)
            patch: dict[str, Any] = {}
            if prog is not None and abs(prog - last_prog) >= 0.005:
                patch["progress"] = prog
                last_prog = prog
            if stage_label and stage_label != last_stage:
                patch["stage"] = stage_label
                last_stage = stage_label
            if patch:
                upd = self.db.update_media_job(job["id"], **patch)
                if upd:
                    self.publish("media_job_updated", {"job": upd})
            if status in ("completed", "done", "succeeded"):
                raw = _extract_b64_payload(state)
                if raw:
                    return raw
                rel_url = _extract_output_url(state)
                if rel_url:
                    return await self._download_upstream_output(client, job["model_id"], rel_url)
                raise MediaError(f"{job['kind'].title()} job completed but returned no media payload")
            if status in ("failed", "error", "cancelled"):
                raise MediaError(str(state.get("error") or f"Job {status}"))
        mins = int(timeout_s // 60)
        raise MediaError(f"{job['kind'].title()} generation timed out after {mins} minutes")

    async def _download_upstream_output(
        self, client: httpx.AsyncClient, model_id: str, url_or_path: str
    ) -> bytes:
        """Fetch an output file from the same loopback llama-swap upstream only (never arbitrary hosts)."""
        if url_or_path.startswith(("http://", "https://")):
            parsed = urllib.parse.urlparse(url_or_path)
            if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise MediaError(f"Refusing non-loopback media URL: {url_or_path}")
            target = url_or_path
        else:
            model_enc = urllib.parse.quote(model_id, safe="")
            suffix = url_or_path if url_or_path.startswith("/") else f"/{url_or_path}"
            target = f"{self.config.swap_base_url}/upstream/{model_enc}{suffix}"
        resp = await client.get(target, timeout=120.0)
        if resp.status_code != 200:
            raise MediaError(f"Failed downloading generated media (HTTP {resp.status_code})")
        return resp.content
