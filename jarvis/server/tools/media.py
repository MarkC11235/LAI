"""J.A.R.V.I.S. tools for local image & video generation via MediaManager (SYCL1)."""

from __future__ import annotations

from typing import Any

from jarvis.server.media import MediaError, MediaManager


async def generate_image(
    media: MediaManager,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return {"error": "prompt is required"}
    try:
        job = await media.start_job(
            kind="image",
            prompt=prompt,
            model_id=str(args["model"]).strip() if args.get("model") else None,
            negative_prompt=str(args.get("negative_prompt") or ""),
            width=args.get("width"),
            height=args.get("height"),
            steps=args.get("steps"),
            cfg_scale=args.get("cfg_scale"),
            seed=args.get("seed"),
            thread_id=thread_id,
            wait=True,
        )
    except MediaError as exc:
        return {"error": str(exc)}

    if job.get("status") != "completed":
        return {
            "job_id": job["id"],
            "kind": "image",
            "status": job.get("status"),
            "model_id": job.get("model_id"),
            "error": job.get("error") or "Image generation failed",
        }
    return {
        "job_id": job["id"],
        "kind": "image",
        "status": "completed",
        "model_id": job["model_id"],
        "prompt": job["prompt"],
        "file_url": job["file_url"],
        "mime_type": job.get("mime_type"),
        "params": job.get("params") or {},
    }


async def generate_video(
    media: MediaManager,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return {"error": "prompt is required"}
    try:
        job = await media.start_job(
            kind="video",
            prompt=prompt,
            model_id=str(args["model"]).strip() if args.get("model") else None,
            negative_prompt=str(args.get("negative_prompt") or ""),
            width=args.get("width"),
            height=args.get("height"),
            steps=args.get("steps"),
            cfg_scale=args.get("cfg_scale"),
            seed=args.get("seed"),
            video_frames=args.get("video_frames"),
            fps=args.get("fps"),
            thread_id=thread_id,
            wait=False,
        )
    except MediaError as exc:
        return {"error": str(exc)}

    return {
        "job_id": job["id"],
        "kind": "video",
        "status": job["status"],
        "model_id": job["model_id"],
        "prompt": job["prompt"],
        "params": job.get("params") or {},
        "note": "Video rendering started in the background on SYCL1; open Studio to watch progress.",
    }


def check_media_job(media: MediaManager, args: dict[str, Any]) -> dict[str, Any]:
    job_id = str(args.get("job_id") or "").strip()
    if job_id:
        job = media.db.get_media_job(job_id)
        if not job:
            return {"error": f"Media job {job_id!r} not found"}
        return job
    jobs = media.db.list_media_jobs(limit=1)
    if not jobs:
        return {"error": "No media jobs found"}
    return jobs[0]


def list_media_jobs(media: MediaManager, args: dict[str, Any]) -> dict[str, Any]:
    kind = str(args.get("kind") or "").strip() or None
    limit = int(args.get("limit") or 10)
    jobs = media.db.list_media_jobs(kind=kind, limit=limit)
    return {
        "available_image_models": [m["id"] for m in media.available_models("image")],
        "available_video_models": [m["id"] for m in media.available_models("video")],
        "jobs": jobs,
    }
