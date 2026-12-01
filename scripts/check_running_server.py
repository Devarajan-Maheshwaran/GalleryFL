#!/usr/bin/env python3
"""HTTP/WebSocket smoke against an already running LOCAL coordinator.

Reads the operator token from a local config, never prints/saves it. Does not
register pretend phones, train, or mutate the model. This is not phone testing.
"""
import argparse
import asyncio
import base64
import hashlib
import importlib.metadata
import json
from pathlib import Path
import struct
from urllib.parse import urlsplit
import zlib

import httpx
import numpy as np
import websockets
from websockets.exceptions import InvalidStatus

from experiments.head_pipeline import ROOT, BACKBONE_SHA256
from model_eval import atomic_write_json


async def check(url: str, config_path: Path):
    if urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("This check only sends the local operator token to loopback, never a remote host")
    token = json.loads(config_path.read_text())["server_token"]
    with httpx.Client(base_url=url, timeout=10) as client:
        public = client.get("/api/training/status")
        assert public.status_code == 200 and public.json()["access_code"] is None
        assert token not in public.text
        assert client.get("/api/metrics/history").status_code == 401
        assert client.post("/api/dashboard/session", json={"token": token}).status_code == 200
        assert client.get("/api/metrics/history").status_code == 200
        assert client.get("/dashboard/").status_code == 200
        schema = client.get("/api/model/schema").json()
        assert schema["num_classes"] == 7 and schema["backbone_sha256"] == BACKBONE_SHA256
        current = client.get("/api/model/current")
        assert current.headers["x-model-format"] == "full"
        raw = zlib.decompress(base64.b64decode(current.text))
        with np.load(ROOT / "server/models/head_weights.npz", allow_pickle=False) as head:
            expected = b"".join(struct.pack("<I", head[key].size * 4) + head[key].astype("<f4").tobytes()
                                for key in ("w1", "b1", "w2", "b2"))
        assert raw == expected and len(raw) == 1056812
        # Emulate trusted proxy forwarding for a HTTPS preview origin. No calls
        # are made to the placeholder Host; TCP stays on loopback.
        proxy = client.post("/api/dashboard/session", headers={"Host": "preview.galleryfl.invalid", "X-Forwarded-Proto": "https",
                            "Origin": "https://preview.galleryfl.invalid"}, json={"token": token})
        assert proxy.status_code == 200 and "secure" in proxy.headers["set-cookie"].lower()
    websocket_url = url.replace("http://", "ws://").replace("https://", "wss://") + "/ws/feed?client_id=dashboard"
    rejected = False
    try:
        async with websockets.connect(websocket_url):
            pass
    except InvalidStatus as exc:
        rejected = exc.response.status_code == 403
    assert rejected
    async with websockets.connect(websocket_url, additional_headers={"X-FGT-Token": token}):
        pass
    return {"command": "python -m scripts.check_running_server --url http://127.0.0.1:8000 --config <isolated-runtime-config> --output results/server_smoke.json",
            "transport": "Real loopback HTTP/WebSocket to Uvicorn; not a physical phone/LAN or browser UI test",
            "passed": True, "public_status_hides_token": True, "protected_metrics_require_auth": True,
            "dashboard_cookie_login": True, "trusted_https_proxy_origin_login": True,
            "unauthenticated_websocket_rejected": True, "authenticated_websocket_connected": True,
            "full_head_matches_shipped_tensors": True, "model_version": schema["model_version"],
            "httpx_version": importlib.metadata.version("httpx"), "websockets_version": importlib.metadata.version("websockets"),
            "participants_registered": 0, "training_executed": False, "token_written_to_report": False}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    report=asyncio.run(check(args.url,args.config))
    atomic_write_json(args.output,report)
    print(json.dumps(report,indent=2))
