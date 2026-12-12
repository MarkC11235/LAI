"""Dynamic mcpo (:8002) OpenAPI tool discovery, recursive $ref resolution, and execution."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from lai import paths

_SAFE_TOOL_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass
class McpoEndpoint:
    tool_name: str
    server_name: str
    path: str
    method: str
    description: str
    parameters: dict[str, Any]


def deref_schema(
    node: Any,
    components: dict[str, Any],
    defs: dict[str, Any],
    seen: frozenset[str] = frozenset(),
) -> Any:
    """Recursively inline JSON Schema $ref pointers so llama-server never sees missing components."""
    if isinstance(node, list):
        return [deref_schema(item, components, defs, seen) for item in node]
    if not isinstance(node, dict):
        return node

    local_defs = dict(defs)
    if isinstance(node.get("$defs"), dict):
        local_defs.update(node["$defs"])
    if isinstance(node.get("definitions"), dict):
        local_defs.update(node["definitions"])

    ref = node.get("$ref")
    if isinstance(ref, str):
        ref_name = ref.rsplit("/", 1)[-1]
        if ref_name in seen:
            return {"type": "object"}
        target = components.get(ref_name) or local_defs.get(ref_name)
        if isinstance(target, dict):
            resolved = deref_schema(target, components, local_defs, seen | {ref_name})
            if isinstance(resolved, dict):
                merged = dict(resolved)
                for k in ("description", "title", "default"):
                    if k in node and k not in merged:
                        merged[k] = node[k]
                return merged
            return resolved
        return {"type": "object"}

    cleaned: dict[str, Any] = {}
    for key, val in node.items():
        if key in ("$defs", "definitions", "components"):
            continue
        cleaned[key] = deref_schema(val, components, local_defs, seen)
    return cleaned


def extract_request_schema(op: dict[str, Any], components: dict[str, Any]) -> dict[str, Any]:
    body = op.get("requestBody") or {}
    content = (body.get("content") or {}).get("application/json") or {}
    raw = content.get("schema") or {"type": "object", "properties": {}}
    schema = deref_schema(raw, components, {})
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return {"type": "object", "properties": {}}
    return {
        "type": "object",
        "properties": schema.get("properties") or {},
        "required": schema.get("required") or [],
    }


async def discover_mcpo(mcpo_url: str) -> tuple[list[dict[str, Any]], dict[str, McpoEndpoint]]:
    """Fetch OpenAPI schemas from mcpo (:8002) and return deterministic sorted tool schemas."""
    server_names: list[str] = []
    if paths.MCPO_CONFIG.exists():
        try:
            cfg = json.loads(paths.MCPO_CONFIG.read_text())
            server_names = sorted((cfg.get("mcpServers") or {}).keys())
        except (OSError, json.JSONDecodeError):
            pass
    if not server_names:
        server_names = ["ldr", "playwright", "searxng"]

    schemas: list[dict[str, Any]] = []
    endpoint_map: dict[str, McpoEndpoint] = {}

    timeout = httpx.Timeout(2.0, connect=0.6)
    async with httpx.AsyncClient(base_url=mcpo_url, timeout=timeout) as client:
        for srv in server_names:
            try:
                resp = await client.get(f"/{srv}/openapi.json")
                if resp.status_code != 200:
                    continue
                spec = resp.json()
            except (httpx.HTTPError, ValueError):
                continue

            components = spec.get("components", {}).get("schemas", {})
            for route_path, methods in sorted((spec.get("paths") or {}).items()):
                if not isinstance(methods, dict):
                    continue
                for method, op in sorted(methods.items()):
                    if method.lower() != "post" or not isinstance(op, dict):
                        continue
                    raw_name = op.get("operationId") or route_path.strip("/")
                    clean_name = _SAFE_TOOL_RE.sub("_", f"{srv}__{raw_name}").strip("_")[:60]
                    params = extract_request_schema(op, components)
                    raw_desc = op.get("summary") or op.get("description") or f"MCP tool {srv}{route_path}"
                    desc = str(raw_desc)[:400]
                    endpoint = McpoEndpoint(
                        tool_name=clean_name,
                        server_name=srv,
                        path=f"/{srv}{route_path}",
                        method="POST",
                        description=desc,
                        parameters=params,
                    )
                    endpoint_map[clean_name] = endpoint
                    schemas.append({
                        "type": "function",
                        "function": {
                            "name": clean_name,
                            "description": f"[{srv}] {desc}",
                            "parameters": params,
                        },
                    })

    schemas.sort(key=lambda s: s["function"]["name"])
    return schemas, endpoint_map


async def execute_mcpo(
    mcpo_url: str,
    endpoint: McpoEndpoint,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    async with httpx.AsyncClient(base_url=mcpo_url, timeout=180.0) as client:
        resp = await client.post(endpoint.path, json=arguments)
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError:
            data = resp.text
        text = json.dumps(data) if not isinstance(data, str) else data
        if len(text) > 12000:
            return {"result": text[:12000] + "\n...[truncated]"}
        return {"result": data}
