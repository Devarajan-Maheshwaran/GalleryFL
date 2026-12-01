from typing import Dict
import json
import os
import time
import secrets
from runtime import data_path


def generate_access_code(length: int = 8) -> str:
    """Simple, human-friendly access code: uppercase letters + digits,
    excluding visually ambiguous characters (0/O, 1/I/L)."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(secrets.choice(alphabet) for _ in range(length))

def token_matches(provided: str, expected: str) -> bool:
    # compare_digest(str, str) raises on non-ASCII login input.
    return bool(provided) and secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


class AuditLog:
    def __init__(self, log_file: str | None = None):
        self.log_file = log_file or data_path("output/audit.log")
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)

    def log(self, event_type: str, details: dict):
        entry = {
            "timestamp": time.time(),
            "event": event_type,
            "details": details
        }
        with open(self.log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

class TrustScorer:
    def __init__(self):
        self.scores: Dict[str, float] = {}

    def get_score(self, client_id: str) -> float:
        return self.scores.get(client_id, 1.0)

    def update_score(self, client_id: str, is_valid: bool, reason: str = ""):
        current = self.get_score(client_id)
        if is_valid:
            self.scores[client_id] = min(1.0, current + 0.05)
        else:
            self.scores[client_id] = max(0.0, current - 0.2)

class RateLimiter:
    """Anti-flood guard keyed by (client_id, round).

    A legitimate FL client submits exactly one update per round. The
    coordinator already rejects duplicate/stale submissions for the current
    round, so the only thing this limiter needs to prevent is a client
    replaying the *same* round many times in quick succession. It must NOT
    block a client from submitting across successive rounds, even if rounds
    complete faster than a fixed wall-clock window (e.g. fast automated or
    on-device clients). Keying on (client, round) achieves that.
    """

    def __init__(self, window_seconds: float = 2.0):
        self.window = window_seconds
        self.last_update: Dict[tuple, float] = {}

    def check(self, client_id: str, round_no: int, session_id: str = "") -> bool:
        key = (session_id, client_id, round_no)
        now = time.monotonic()
        self.last_update = {k: t for k, t in self.last_update.items() if now - t < self.window}
        last = self.last_update.get(key, 0.0)
        if now - last < self.window:
            return False
        self.last_update[key] = now
        return True
