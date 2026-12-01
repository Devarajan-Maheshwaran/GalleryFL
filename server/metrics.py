"""Durable telemetry. Missing validation is null, never a made-up accuracy."""
import json
import logging
from collections import Counter
from typing import Dict

from pydantic import BaseModel, Field

from model_eval import atomic_write_json
from runtime import data_path


class ClientContribution(BaseModel):
    client_id: str
    nickname: str
    rounds_participated: int = 0
    images_contributed: int = 0
    avg_local_accuracy: float = 0.0
    cumulative_epsilon: float = 0.0
    cumulative_delta: float = 0.0
    releases_observed: int = 0


class RoundMetrics(BaseModel):
    round: int
    timestamp: float
    num_clients: int
    global_loss: float | None = None
    global_accuracy: float | None = None
    global_macro_f1: float | None = None
    validation_available: bool = False
    accepted: bool = False
    decision: str = "historical_unknown"
    model_version: int = 0
    session_id: str = "historical"
    clip_norm: float = 1.0
    total_samples: int = 0
    rejections: Dict[str, int] = Field(default_factory=dict)
    client_contributions: Dict[str, int] = Field(default_factory=dict)
    candidate_evaluation: dict = Field(default_factory=dict)
    historical_reported: dict = Field(default_factory=dict)


class MetricsStore:
    def __init__(self, history_file: str | None = None):
        self.history_file = history_file or data_path("output/metrics_history.json")
        self.history: list[RoundMetrics] = []
        self.client_cumulative: dict[str, ClientContribution] = {}
        self.rejections: Counter = Counter()
        self.load()

    def load(self):
        try:
            with open(self.history_file, encoding="utf-8") as handle:
                data = json.load(handle)
            # Old global_accuracy was overloaded (F1 OR client-local accuracy
            # on evaluator failure). Its provenance cannot be recovered.
            # Preserve the values as untyped history, not validated metrics.
            for row in data.get("history", []):
                if "global_macro_f1" not in row:
                    row["historical_reported"] = {"score": row.pop("global_accuracy", None),
                                                  "loss": row.pop("global_loss", None)}
                    row["global_macro_f1"] = row["global_accuracy"] = row["global_loss"] = None
                self.history.append(RoundMetrics(**row))
            self.client_cumulative = {cid: ClientContribution(**value)
                                      for cid, value in data.get("client_cumulative", {}).items()}
            self.rejections.update(data.get("rejections", {}))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError):
            logging.exception("Metrics history could not be loaded; retaining the original file")
            raise

    def save(self):
        atomic_write_json(self.history_file, {
            "schema_version": 2,
            "history": [r.model_dump() for r in self.history],
            "client_cumulative": {cid: c.model_dump() for cid, c in self.client_cumulative.items()},
            "rejections": dict(self.rejections),
        })

    def log_round(self, metrics: RoundMetrics):
        self.history.append(metrics)
        self.save()

    def record_rejection(self, reason: str):
        self.rejections[reason] += 1
        self.save()

    def observe_release(self, client_id: str, nickname: str, epsilon: float, delta: float):
        """Charge every handled schema-valid authenticated release, including rejected/rolled-back ones.

        This is a claimed-parameter budget ledger, NOT proof that an untrusted
        device actually applied noise. Exact network retries may overcount:
        conservative accounting is preferable to silently refunding privacy.
        """
        c = self.client_cumulative.setdefault(client_id, ClientContribution(client_id=client_id, nickname=nickname))
        c.releases_observed += 1
        c.cumulative_epsilon += max(0, epsilon)
        c.cumulative_delta += max(0, delta) if epsilon > 0 else 0
        self.save()

    def update_client_contribution(self, client_id, nickname, images, local_acc, **_unused):
        c = self.client_cumulative.setdefault(client_id, ClientContribution(client_id=client_id, nickname=nickname))
        c.rounds_participated += 1
        c.images_contributed += images
        c.avg_local_accuracy += (local_acc - c.avg_local_accuracy) / c.rounds_participated
        self.save()

    def get_leaderboard(self):
        return [{"client_id": c.client_id, "nickname": c.nickname,
                 "images": c.images_contributed, "rounds": c.rounds_participated,
                 "accuracy": c.avg_local_accuracy, "score": c.images_contributed,
                 "epsilon": c.cumulative_epsilon, "delta": c.cumulative_delta,
                 "releases_observed": c.releases_observed}
                for c in sorted(self.client_cumulative.values(), key=lambda x: x.images_contributed, reverse=True)]

    def get_summary(self):
        latest = self.history[-1] if self.history else None
        return {"total_rounds": len(self.history), "total_participants": len(self.client_cumulative),
                "total_images": sum(c.images_contributed for c in self.client_cumulative.values()),
                "latest_accuracy": latest.global_accuracy if latest else None,
                "latest_macro_f1": latest.global_macro_f1 if latest else None,
                "latest_loss": latest.global_loss if latest else None,
                "rejections": dict(self.rejections)}

    def generate_report(self):
        return {"schema_version": 2, "session": self.get_summary(),
                "privacy": {"mechanism": "Gaussian/zCDP on output gradients for upgraded clients",
                            "adjacency": "fixed-size replace-one example; public selection and sample count",
                            "scope": "trained parameter vector only; NOT full-protocol or client-level DP",
                            "ledger": "sum of configured claimed budgets for handled schema-valid authenticated submissions, including rejected ones",
                            "unprotected": ["participation", "sample counts", "local metrics", "legacy tag signals"],
                            "secure_aggregation": False},
                "leaderboard": self.get_leaderboard(),
                "per_round_history": [r.model_dump() for r in self.history]}
