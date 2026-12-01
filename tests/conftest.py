"""Isolate every API/model write from the shipped artifacts."""
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
_RUNTIME = tempfile.TemporaryDirectory(prefix="galleryfl-tests-")
os.environ["FGT_DATA_DIR"] = _RUNTIME.name
os.environ["FGT_CONFIG_PATH"] = str(Path(_RUNTIME.name) / "config.json")
os.environ["FGT_DISABLE_DISCOVERY"] = "1"
os.environ["FGT_SERVER_TOKEN"] = "TEST2345"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest
from model_manager import ModelManager


@pytest.fixture
def model_dir(tmp_path):
    target = tmp_path / "models"
    shutil.copytree(ROOT / "server/models", target)
    return target


@pytest.fixture
def manager(model_dir):
    return ModelManager(str(model_dir))


@pytest.fixture
def api_client(monkeypatch, model_dir, tmp_path):
    # Import after environment isolation. The import-time instance also points
    # at a copied model, never at server/models.
    monkeypatch.setenv("FGT_MODEL_DIR", str(model_dir))
    import main
    from config import ServerConfig
    from fl_coordinator import FLCoordinator
    from metrics import MetricsStore
    from security import AuditLog, RateLimiter, TrustScorer
    from fastapi.testclient import TestClient
    from ws_manager import ws_manager
    main.config = ServerConfig(server_token="TEST2345", max_rounds=1)
    main.metrics_store = MetricsStore(str(tmp_path / "history.json"))
    main.model_manager = ModelManager(str(model_dir))
    main.trust_scorer = TrustScorer()
    main.rate_limiter = RateLimiter()
    main.audit_log = AuditLog(str(tmp_path / "audit.jsonl"))
    main.coordinator = FLCoordinator(main.config, main.metrics_store, main.model_manager, main.trust_scorer)
    ws_manager.active_connections.clear()
    ws_manager.online_clients.clear()
    with TestClient(main.app) as client:
        yield client, main
    ws_manager.active_connections.clear()
    ws_manager.online_clients.clear()
