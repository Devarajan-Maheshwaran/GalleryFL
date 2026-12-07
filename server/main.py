import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, Response, FileResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
import uvicorn
import logging
import os
import uuid
import numpy as np
import socket
import json
import io
import zipfile
from pathlib import Path
from typing import Optional, List

from config import ServerConfig
from metrics import MetricsStore
from model_manager import ModelManager
from fl_coordinator import FLCoordinator
from ws_manager import ws_manager
from security import AuditLog, TrustScorer, RateLimiter, generate_access_code, token_matches
from taxonomy_parser import TaxonomyParser
from tag_demand import TagDemandStore
from runtime import DATA_DIR, SERVER_DIR, data_path

# Additive product feature: recency-weighted demand over taxonomy tags.
# Clients POST the tags they actually use (applied while organizing, or predicted
# with high confidence). This store powers the dashboard's Trending Tags view and
# is fully decoupled from the FL training loop, aggregation, and WebSocket stack.
tag_demand = TagDemandStore()
try:
    _TAX = TaxonomyParser()
    # Detailed leaf tags remain valid demand signals; parent labels are the
    # seven outputs of the deployed classifier.
    _VALID_TAGS = set(_TAX.leaf_names) | set(_TAX.model_labels)
except Exception:
    _TAX = None
    _VALID_TAGS = set()

class TrainingStartRequest(BaseModel):
    min_clients: Optional[int] = Field(default=None, ge=2, le=100)
    max_rounds: Optional[int] = Field(default=None, ge=1, le=1000)
    local_epochs: Optional[int] = Field(default=None, ge=1, le=20)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")

RUNTIME_DATA_DIR = DATA_DIR

app = FastAPI(title="FGT Server API")


@app.get("/", include_in_schema=False)
async def dashboard_root():
    return RedirectResponse("/dashboard/")


app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/dashboard",
    StaticFiles(directory=str(SERVER_DIR / "dashboard"), html=True),
    name="dashboard",
)

config = ServerConfig.load_or_default()
metrics_store = MetricsStore()
model_manager = ModelManager()
audit_log = AuditLog()
trust_scorer = TrustScorer()
rate_limiter = RateLimiter()
coordinator = FLCoordinator(config, metrics_store, model_manager, trust_scorer)


def get_lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP

@app.on_event("startup")
async def startup_event():
    lan_ip = get_lan_ip()
    port = config.port

    # Start UDP Broadcast Discovery Listener in a daemon thread
    import socket
    import threading
    def listen_udp():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('', 8002))
            while True:
                data, addr = sock.recvfrom(1024)
                if data == b"FGT_DISCOVER":
                    response = f"FGT_OFFER|http://{lan_ip}:{port}".encode('utf-8')
                    sock.sendto(response, addr)
        except Exception as e:
            logging.error(f"UDP listener error: {e}")
        finally:
            sock.close()
            
    if os.environ.get("FGT_DISABLE_DISCOVERY") != "1":
        threading.Thread(target=listen_udp, daemon=True).start()

    # Start background cleanup task for inactive clients (heartbeat timeout)
    import time
    async def cleanup_offline_clients():
        while True:
            await asyncio.sleep(10)
            now = time.time()
            to_disconnect = []
            for cid, meta in list(coordinator.registered_clients.items()):
                if cid not in ws_manager.online_clients:
                    continue
                if cid == "dashboard":
                    continue
                # If they haven't sent a heartbeat in 30 seconds, clean them up
                if now - meta.get("last_heartbeat", 0) > 30:
                    to_disconnect.append(cid)
            
            for cid in to_disconnect:
                logging.info(f"Cleaning up inactive client {cid[:8]} due to heartbeat timeout")
                ws = ws_manager.active_connections.get(cid)
                if ws:
                    try:
                        await ws.close(code=4000, reason="Heartbeat timeout")
                    except Exception:
                        pass
                ws_manager.disconnect(cid)
                await coordinator.on_client_disconnected(cid)
                # Retain registration for authenticated reconnect after heartbeat loss.
                await ws_manager.broadcast({"type": "client_disconnected", "data": {"client_id": cid}})
                
    app.state.cleanup_task = asyncio.create_task(cleanup_offline_clients())

    logging.info("=========================================")
    logging.info("          FGT SERVER STARTUP             ")
    logging.info("=========================================")
    logging.info(f"LAN IP: {lan_ip}")
    logging.info(f"Port: {port}")
    logging.info(f"FGT Access Code: {config.server_token}")
    logging.info("=========================================")
    # Populate a real current-model baseline for the dashboard at startup.
    await asyncio.to_thread(coordinator._run_evaluation)

@app.on_event("shutdown")
async def shutdown_event():
    coordinator.stop()
    task = getattr(app.state, "cleanup_task", None)
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    tag_demand.flush()


class RegisterRequest(BaseModel):
    device_model: str = Field(min_length=1, max_length=128)
    nickname: str = Field(min_length=1, max_length=80)
    client_id: Optional[str] = None
    input_preprocessing: str = "legacy_double_normalization_v1"
    dp_mechanism: str = "legacy_unspecified"

class ClientUpdateRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    client_id: str
    weights: str = Field(min_length=1, max_length=2113624)
    num_samples: int = Field(gt=0, le=10000)
    human_labeled_samples: int = Field(default=0, ge=0, le=10000)
    pseudo_labeled_samples: int = Field(default=0, ge=0, le=10000)
    local_loss: float = Field(ge=0)
    local_accuracy: float = Field(ge=0, le=1)
    round: int
    base_model_version: int
    session_id: str = Field(min_length=1, max_length=64)


class ClientSkipRequest(BaseModel):
    client_id: str
    round: int
    base_model_version: int
    reason: str = "insufficient_usable_examples"
    session_id: str = Field(min_length=1, max_length=64)

def authenticated(request: Request) -> bool:
    token = request.headers.get("x-fgt-token") or request.cookies.get("galleryfl_session", "")
    return token_matches(token, config.server_token)


async def verify_token(request: Request):
    if not authenticated(request):
        raise HTTPException(status_code=401, detail="Enter the server access code")
    # Browser cookie authentication must be same-origin. Native clients use a header.
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(status_code=403, detail="Cross-origin control requests are not allowed")


class DashboardLogin(BaseModel):
    token: str = Field(min_length=1, max_length=128)


@app.post("/api/dashboard/session")
async def dashboard_session(req: DashboardLogin, request: Request):
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(status_code=403, detail="Cross-origin login is not allowed")
    if not token_matches(req.token, config.server_token):
        raise HTTPException(status_code=401, detail="Invalid access code")
    response = JSONResponse({"status": "authenticated"})
    response.set_cookie("galleryfl_session", req.token, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
    return response

@app.post("/api/register", dependencies=[Depends(verify_token)])
async def register_client(req: RegisterRequest):
    if req.input_preprocessing != model_manager.input_preprocessing:
        raise HTTPException(status_code=426, detail="Client preprocessing and server head are incompatible")
    client_id = req.client_id if req.client_id else str(uuid.uuid4())
    if client_id == "dashboard" or len(client_id) > 128:
        raise HTTPException(status_code=400, detail="Invalid client identifier")
    coordinator.register_client(client_id, req.model_dump())
    audit_log.log("client_registered", {"client_id": client_id, "nickname": req.nickname})
    await ws_manager.broadcast({"type": "client_connected", "data": {"client_id": client_id, "nickname": req.nickname, "device_model": req.device_model}})
    return {"client_id": client_id, "status": "registered", "model_version": model_manager.current_version}

@app.get("/api/model/current")
async def get_current_model(client_version: int = 0):
    if client_version > 0 and client_version == model_manager.current_version - 1 and getattr(model_manager, "last_delta", None):
        return Response(
            content=model_manager.get_serialized_delta(), 
            media_type="text/plain", 
            headers={"X-Model-Format": "delta", "X-Model-Version": str(model_manager.current_version),
                     "X-Model-Input-Profile": model_manager.input_preprocessing,
                     "X-Model-Backbone-SHA256": model_manager.backbone_sha256}
        )
    return Response(
        content=model_manager.get_serialized_weights(), 
        media_type="text/plain",
        headers={"X-Model-Format": "full", "X-Model-Version": str(model_manager.current_version),
                 "X-Model-Input-Profile": model_manager.input_preprocessing,
                 "X-Model-Backbone-SHA256": model_manager.backbone_sha256}
    )

@app.get("/api/model/status")
async def model_status():
    """Lightweight liveness/availability check the app can poll on first launch
    (or before Scan & Group) to detect an unsynced / unloaded model and show a
    'Model is not synced' prompt instead of failing silently."""
    head_present = (
        os.path.exists(os.path.join(model_manager.model_dir, "head_weights.npz"))
        or os.path.exists(os.path.join(model_manager.model_dir, "initial_head_weights.npz"))
    )
    return {
        "loaded": len(model_manager.global_weights) > 0,
        "model_version": model_manager.current_version,
        "head_present": head_present,
        "min_clients": config.min_clients,
    }


@app.get("/api/model/schema")
async def get_model_schema():
    """Canonical, versioned tensor and serialization contract for FL clients."""
    return model_manager.get_schema() | {"model_version": model_manager.current_version}

@app.post("/api/training/submit-update", dependencies=[Depends(verify_token)])
async def submit_update(req: ClientUpdateRequest):
    if req.client_id not in coordinator.registered_clients:
        raise HTTPException(status_code=403, detail="Client must register before submitting updates")
    nickname = coordinator.registered_clients[req.client_id].get("nickname", req.client_id[:8])
    # An update is observed even if it will be rejected or the round rolled back.
    metrics_store.observe_release(req.client_id, nickname, config.dp_epsilon, config.dp_delta)
    metadata = req.model_dump(exclude={"client_id", "weights"})
    # Reject expired identities before they consume a current-session flood
    # slot or trigger tensor decompression. The observed release stays counted.
    reason = coordinator._admissible(req.client_id, metadata)
    if reason:
        coordinator._reject(reason)
        audit_log.log("update_rejected", {"client_id": req.client_id, "reason": reason})
        raise HTTPException(status_code=409, detail=reason)
    if not rate_limiter.check(req.client_id, req.round, coordinator.session_id):
        metrics_store.record_rejection("rate_limit")
        raise HTTPException(status_code=429, detail="Repeated submission for the same round")
    try:
        weights = model_manager.deserialize_weights(req.weights)
    except ValueError as exc:
        metrics_store.record_rejection("decode_error")
        audit_log.log("update_rejected", {"client_id": req.client_id, "reason": "decode_error"})
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not coordinator.submit_client_update(req.client_id, weights, metadata):
        reason = coordinator.last_rejection_reason
        if reason in {"layer_count", "shape", "non_finite", "frozen_layer_modified", "excessive_norm"}:
            trust_scorer.update_score(req.client_id, False, reason)
        audit_log.log("update_rejected", {"client_id": req.client_id, "reason": reason})
        conflict = reason in {"stale_round", "stale_version", "duplicate_response", "round_closed", "not_a_participant", "stale_session", "missing_session"}
        raise HTTPException(status_code=409 if conflict else 400, detail=reason)
    trust_scorer.update_score(req.client_id, True)
    audit_log.log("update_accepted", {"client_id": req.client_id, "round": req.round,
                                    "norm": coordinator.last_update_diagnostics[req.client_id]["delta_norm"]})
    await ws_manager.broadcast({"type": "update_received", "data": {"client_id": req.client_id, "round": req.round}})
    return {"status": "accepted"}


@app.post("/api/training/skip-update", dependencies=[Depends(verify_token)])
async def skip_update(req: ClientSkipRequest):
    if req.client_id not in coordinator.registered_clients:
        raise HTTPException(status_code=403, detail="Client must register before responding")
    accepted = coordinator.skip_client_update(
        req.client_id,
        {
            "round": req.round,
            "base_model_version": req.base_model_version,
            "session_id": req.session_id,
            "reason": req.reason[:120],
        },
    )
    if not accepted:
        raise HTTPException(status_code=409, detail="Skip response is stale, duplicate, or no round is active")
    return {"status": "skipped"}


@app.get("/api/training/status")
async def get_training_status(request: Request):
    online_list = []
    for cid in ws_manager.online_clients:
        if cid == "dashboard":
            continue
        meta = coordinator.registered_clients.get(cid, {})
        online_list.append({
            "client_id": cid,
            "nickname": meta.get("nickname", cid[:8]),
            "device_model": meta.get("device_model", "Unknown Device")
        })

    return {
        "is_training": coordinator.is_training,
        "current_round": coordinator.current_round,
        "max_rounds": config.max_rounds,
        "model_version": model_manager.current_version,
        "total_parameters": model_manager.get_total_parameters(),
        "connected_clients": len(online_list),
        "registered_clients": len(coordinator.registered_clients),
        "access_code": f"{get_lan_ip()}:{config.port}@{config.server_token}" if authenticated(request) else None,
        "server_address": f"http://{get_lan_ip()}:{config.port}",
        "online_clients": online_list if authenticated(request) else [],
        "rejections": dict(metrics_store.rejections) if authenticated(request) else {},
        "input_preprocessing": model_manager.input_preprocessing,
    }

@app.post("/api/training/regenerate-token", dependencies=[Depends(verify_token)])
async def regenerate_token(request: Request):
    coordinator.stop()
    config.server_token = generate_access_code(8)
    config.save()
    
    # Revoke registrations
    coordinator.registered_clients.clear()
    
    # Kick active training client sessions
    to_kick = list(ws_manager.online_clients)
    for cid in to_kick:
        ws = ws_manager.active_connections.get(cid)
        if ws:
            try:
                await ws.close(code=4001, reason="Token regenerated")
            except Exception:
                pass
            ws_manager.disconnect(cid)
            
    await ws_manager.broadcast({"type": "clients_cleared"})
    logging.info(f"Regenerated access token. All old registrations revoked. New FGT Access Code: {config.server_token}")
    response = JSONResponse({"access_code": f"{get_lan_ip()}:{config.port}@{config.server_token}",
                             "server_address": f"http://{get_lan_ip()}:{config.port}"})
    response.set_cookie("galleryfl_session", config.server_token, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
    return response

@app.get("/api/metrics/history", dependencies=[Depends(verify_token)])
async def get_metrics_history():
    return {"history": [h.model_dump() for h in metrics_store.history]}

@app.get("/api/metrics/leaderboard", dependencies=[Depends(verify_token)])
async def get_leaderboard():
    return {"leaderboard": metrics_store.get_leaderboard()}

@app.get("/api/metrics/summary", dependencies=[Depends(verify_token)])
async def get_summary():
    return metrics_store.get_summary()

@app.post("/api/training/start", dependencies=[Depends(verify_token)])
async def start_training(req: Optional[TrainingStartRequest] = None):
    if coordinator.is_training:
        return {"status": "already_training"}
    if req:
        if req.min_clients is not None:
            if req.min_clients < 2:
                raise HTTPException(status_code=400, detail="Federated training requires at least two clients")
            config.min_clients = req.min_clients
        if req.max_rounds is not None:
            config.max_rounds = max(1, req.max_rounds)
        if req.local_epochs is not None:
            config.local_epochs = max(1, req.local_epochs)
        logging.info(f"Updated training config from dashboard: min_clients={config.min_clients}, max_rounds={config.max_rounds}, local_epochs={config.local_epochs}")
    if not await coordinator.start_training():
        raise HTTPException(status_code=409, detail=f"Need at least {config.min_clients} online clients")
    return {"status": "started"}

@app.get("/api/taxonomy")
async def get_taxonomy():
    """Live taxonomy (categories + leaf tags) so the dashboard and clients can
    render the tag system from the server's source of truth rather than a
    hardcoded UI list."""
    tax_path = str(SERVER_DIR / "taxonomy.json")
    if not os.path.exists(tax_path):
        return {"categories": []}
    try:
        with open(tax_path, "r") as f:
            return json.load(f)
    except Exception:
        return {"categories": []}


class TagSignalRequest(BaseModel):
    client_id: Optional[str] = None
    tags: List[str] = Field(default_factory=list, max_length=100)


@app.post("/api/taxonomy/signal", dependencies=[Depends(verify_token)])
async def post_tag_signal(req: TagSignalRequest):
    """Clients report the tags they actually use (applied while organizing, or
    predicted with high confidence). The server accumulates a recency-weighted
    demand signal that drives the dashboard's Trending Tags view and can later
    bias taxonomy ordering. Unknown tags are ignored; this is additive and does
    not touch the FL training loop."""
    incoming = req.tags or []
    if _VALID_TAGS:
        accepted = [t for t in incoming if t in _VALID_TAGS]
    else:
        accepted = [t for t in incoming if isinstance(t, str) and t]
    recorded = tag_demand.record(accepted, client_id=req.client_id)
    return {"ok": True, "received": len(incoming), "recorded": recorded, "client_id": req.client_id}


@app.get("/api/taxonomy/demand", dependencies=[Depends(verify_token)])
async def get_tag_demand(client_id: Optional[str] = None):
    """Recency-weighted demand over the taxonomy: which tags are hot right now.

    Pass `?client_id=...` to get that client's *personal* demand histogram
    (the Non-IID personalisation view) instead of the global aggregate.
    """
    return tag_demand.snapshot(client_id=client_id)


@app.get("/api/config")
async def get_runtime_config():
    """Read-only view of the coordinator's active training / privacy knobs.
    Surfaced by the dashboard so operators can see the live aggregation and
    differential-privacy configuration."""
    num_classes = None
    try:
        num_classes = TaxonomyParser().num_classes
    except Exception:
        num_classes = None
    return {
        "min_clients": config.min_clients,
        "max_rounds": config.max_rounds,
        "local_epochs": config.local_epochs,
        "learning_rate": config.learning_rate,
        "mu": config.mu,
        "aggregation": "clipped_sample_weighted_fedavg",
        "dp_epsilon_per_round": config.dp_epsilon,
        "dp_enabled": config.dp_epsilon > 0,
        "privacy_scope": "conditional parameter-vector DP only; counts, metrics and participation are not private",
        "dp_mechanism": "upgraded clients: fixed-size replace-one Gaussian/zCDP",
        "dp_delta_per_round": config.dp_delta,
        "max_grad_norm": config.max_grad_norm,
        "pseudo_label_threshold": config.pseudo_label_threshold,
        "pseudo_label_weight": config.pseudo_label_weight,
        "min_local_samples": config.min_local_samples,
        "server_delta_clip_norm": config.server_delta_clip_norm,
        "min_unlabeled_f1_improvement": config.min_unlabeled_f1_improvement,
        "max_global_f1_drop": config.max_global_f1_drop,
        "num_classes": num_classes,
    }


@app.get("/api/metrics/comparison", dependencies=[Depends(verify_token)])
async def get_comparison():
    categories = []
    
    import json as json_mod
    tax_path = str(SERVER_DIR / "taxonomy.json")
    if os.path.exists(tax_path):
        try:
            with open(tax_path, "r") as tf:
                tax = json_mod.load(tf)
                categories = [c["id"] for c in tax.get("categories", [])]
        except Exception:
            pass
            
    if not categories:
        categories = ["people", "places", "activities", "objects", "documents", "nature", "events"]

    def read_evaluation(path):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            from dependability import usable_evaluation
            if not usable_evaluation(data if "available" in data else data | {"available": True}):
                return None
            return data
        except (OSError, ValueError, KeyError, TypeError):
            return None

    baseline = read_evaluation(Path(model_manager.model_dir) / "baseline_metrics.json")
    current = read_evaluation(RUNTIME_DATA_DIR / "output" / "latest_eval.json")
    if current and current.get("model_version") != model_manager.current_version:
        current = None
    def scores(report):
        return [report.get("per_class", {}).get(cat, {}).get("f1") for cat in categories] if report else None
    return {"categories": categories, "baseline": scores(baseline), "federated": scores(current),
            "evaluated": baseline is not None and current is not None,
            "dataset_note": "Repeated-selection legacy proxy cache, not an untouched gallery test set"}

@app.post("/api/training/stop", dependencies=[Depends(verify_token)])
async def stop_training():
    if not coordinator.is_training:
        return {"status": "not_training"}
    coordinator.stop()
    await ws_manager.broadcast({"type": "training_complete", "data": {"reason": "stopped_by_user", "final_round": coordinator.current_round,
                                                                       "session_id": coordinator.session_id}})
    return {"status": "stopped"}

@app.get("/api/export/model")
async def export_model():
    model_path = os.path.join(model_manager.model_dir, "base_model.tflite")
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail="Model file not found")
    return FileResponse(model_path, media_type="application/octet-stream", filename="fgt_model.tflite")

@app.get("/api/export/report", dependencies=[Depends(verify_token)])
async def export_report():
    return JSONResponse(content=metrics_store.generate_report())

@app.websocket("/ws/feed")
async def websocket_endpoint(websocket: WebSocket):
    client_id = websocket.query_params.get("client_id", f"anon_{id(websocket)}")
    token = websocket.headers.get("x-fgt-token") or websocket.cookies.get("galleryfl_session", "")
    is_dashboard = client_id == "dashboard"
    origin = websocket.headers.get("origin")
    expected_origin = f"{'https' if websocket.url.scheme == 'wss' else 'http'}://{websocket.url.netloc}"
    if ((origin and origin != expected_origin) or not token_matches(token, config.server_token)
            or (not is_dashboard and client_id not in coordinator.registered_clients)):
        await websocket.close(code=1008, reason="Register with a valid access code before opening WebSocket")
        return

    await ws_manager.connect(client_id, websocket)
    if not is_dashboard:
        await coordinator.on_client_reconnected(client_id)
    try:
        while True:
            raw_message = await websocket.receive_text()
            if not is_dashboard:
                try:
                    message = json.loads(raw_message)
                    if isinstance(message, dict) and message.get("type") == "heartbeat":
                        coordinator.record_heartbeat(client_id)
                except (TypeError, ValueError):
                    logging.debug("Ignoring malformed WebSocket message from %s", client_id[:8])
    except WebSocketDisconnect:
        pass
    finally:
        if ws_manager.disconnect(client_id, websocket):
            await coordinator.on_client_disconnected(client_id)
            await ws_manager.broadcast({"type": "client_disconnected", "data": {"client_id": client_id}})


@app.get("/api/export/bundle", dependencies=[Depends(verify_token)])
async def export_bundle():
    """Export the ACTUAL learned head, schema and unchanged backbone together."""
    output = io.BytesIO()
    head = io.BytesIO()
    np.savez_compressed(head, **{name: value for name, value in zip(("w1", "b1", "w2", "b2"), model_manager.global_weights)},
                        model_version=np.asarray(model_manager.current_version))
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("head_weights.npz", head.getvalue())
        archive.writestr("model_schema.json", json.dumps(model_manager.get_schema(), indent=2))
        archive.writestr("model_version.txt", str(model_manager.current_version))
        for name in ("base_model.tflite", "thresholds.json"):
            archive.write(Path(model_manager.model_dir) / name, name)
    return Response(output.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="galleryfl-model-bundle.zip"'})
