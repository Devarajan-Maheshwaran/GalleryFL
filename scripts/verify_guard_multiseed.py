"""Multi-seed commit-guard ablation and DP utility sweep.

Reuses the local training, DP noise, data splitting, Dirichlet partitioning,
pseudo-labelling, and seed runner from ``scripts.verify_guard_ten_seeds``,
summarised with the same 95% percentile bootstrap methodology as
``experiments.bofl_multiseed``.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

from scripts import verify_guard_ten_seeds as guard_harness
from scripts.verify_guard_ten_seeds import (
    CACHE,
    DEPLOYED_HEAD,
    INITIAL_HEAD,
    NUM_CLASSES,
    REPO,
    dirichlet_partition,
    dp_sigma,
    load_cache,
    local_train,
    macro_f1,
    make_correction_mask,
    pseudo_targets,
    run_seed,
    split_indices,
)

# Re-exported symbols from scripts.verify_guard_ten_seeds for provenance/reuse.
_REUSED_FUNCTIONS = (
    run_seed,
    local_train,
    dp_sigma,
    split_indices,
    dirichlet_partition,
    pseudo_targets,
    make_correction_mask,
    macro_f1,
)

BOFL_STATS_PATH = REPO / "results" / "bofl_multiseed_v1" / "statistics.json"
ARMS = ("guarded", "unguarded")
DP_SWEEP_EPSILONS = (0.0, 1.0, 3.0, 8.0)
THREADS = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bofl_seeds() -> list[int]:
    if not BOFL_STATS_PATH.is_file():
        raise FileNotFoundError(f"Missing BOFL statistics file: {BOFL_STATS_PATH}")
    data = json.loads(BOFL_STATS_PATH.read_text(encoding="utf-8"))
    seeds = data.get("completed_seeds")
    if not isinstance(seeds, list) or len(seeds) < 2:
        raise ValueError(f"Invalid completed_seeds in {BOFL_STATS_PATH}")
    return [int(s) for s in seeds]


def write_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_output_dir(output: Path) -> None:
    output = output.resolve()
    for protected in (REPO / "server", REPO / "android", REPO / "docs", REPO / ".git"):
        if output == protected or protected in output.parents:
            raise ValueError(f"Refusing to write into protected directory: {output}")
    if output.name.startswith("guard_ablation_ten_seeds"):
        raise ValueError(f"Refusing to write into committed guard artefact path: {output}")
    if output.exists():
        if not output.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {output}")
        if any(output.iterdir()):
            raise ValueError(f"Refusing to write into existing non-empty directory: {output}")
    else:
        output.mkdir(parents=True, exist_ok=False)


def bootstrap_describe(values: np.ndarray, indices: np.ndarray) -> dict[str, object]:
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite statistical input")
    if len(values) > 1:
        ci_low, ci_high = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
        std = float(values.std(ddof=1))
        ci_low_f, ci_high_f = float(ci_low), float(ci_high)
    else:
        std = None
        ci_low_f, ci_high_f = None, None
    return {
        "n_seeds": int(len(values)),
        "mean": float(values.mean()),
        "std": std,
        "ci95_low": ci_low_f,
        "ci95_high": ci_high_f,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def summarize_rows(
    rows: list[dict[str, object]],
    *,
    resamples: int,
    bootstrap_seed: int,
    extra_group_cols: tuple[str, ...] = (),
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if resamples < 1000 or bootstrap_seed < 0:
        raise ValueError("Need >= 1000 bootstrap resamples and a nonnegative bootstrap seed")
    if not rows:
        return [], []
    skip_cols = {"seed", "arm", *extra_group_cols}
    metric_cols = [k for k in rows[0] if k not in skip_cols]

    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = tuple(row[c] for c in extra_group_cols)
        groups.setdefault(key, []).append(row)

    arm_stats: list[dict[str, object]] = []
    paired_stats: list[dict[str, object]] = []
    rng = np.random.default_rng(bootstrap_seed)

    for group_key, group_rows in groups.items():
        indexed = {(r["seed"], r["arm"]): r for r in group_rows}
        seeds = sorted({int(r["seed"]) for r in group_rows})
        if len(indexed) != len(group_rows) or any((s, a) not in indexed for s in seeds for a in ARMS):
            raise ValueError("Statistics require unique complete paired seeds")
        indices = rng.integers(0, len(seeds), size=(resamples, len(seeds)))
        group_prefix = {col: val for col, val in zip(extra_group_cols, group_key)}
        extra_summary = {}
        if "epsilon" in group_prefix:
            eps = float(group_prefix["epsilon"])
            extra_summary["sigma_analytic_n300_steps1"] = float(dp_sigma(eps, 1e-5, 1.0, 300, 1))

        for metric in metric_cols:
            vals = {arm: np.asarray([float(indexed[(s, arm)][metric]) for s in seeds], dtype=np.float64) for arm in ARMS}
            for arm in ARMS:
                arm_stats.append({
                    **group_prefix,
                    "arm": arm,
                    **extra_summary,
                    "metric": metric,
                    **bootstrap_describe(vals[arm], indices),
                })
            diff = vals["guarded"] - vals["unguarded"]
            paired_stats.append({
                **group_prefix,
                "left": "guarded",
                "right": "unguarded",
                **extra_summary,
                "metric": metric,
                **bootstrap_describe(diff, indices),
                "positive_differences": int(np.sum(diff > 0)),
                "zero_differences": int(np.sum(diff == 0)),
                "negative_differences": int(np.sum(diff < 0)),
            })
    return arm_stats, paired_stats


def build_environment_info() -> dict[str, object]:
    np_cfg = io.StringIO()
    with redirect_stdout(np_cfg):
        np.show_config()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions())),
        "numpy_build": np_cfg.getvalue(),
        "child_blas_threads": THREADS,
    }


def collect_source_hashes() -> dict[str, str]:
    files = [
        "scripts/verify_guard_ten_seeds.py",
        "scripts/verify_guard_multiseed.py",
        "server/fl_math.py",
        "server/model_eval.py",
        "server/dependability.py",
    ]
    return {rel: sha256_file(REPO / rel) for rel in files}


def seed_to_arm_rows(raw: dict[str, object], rounds: int, extra: dict[str, object] | None = None) -> list[dict[str, object]]:
    prefix = dict(extra or {})
    out = []
    for arm in ARMS:
        committed = int(raw[f"{arm}_rounds_committed"])
        out.append({
            **prefix,
            "seed": int(raw["seed"]),
            "arm": arm,
            "clients_used": int(raw["clients_used"]),
            "baseline_test_macro_f1": float(raw["baseline_test_macro_f1"]),
            "test_macro_f1": float(raw[f"{arm}_test_macro_f1"]),
            "delta": float(raw[f"{arm}_delta"]),
            "rounds_committed": committed,
            "rounds_rejected": int(rounds) - committed,
            "regressed": int(bool(raw[f"{arm}_regressed"])),
        })
    return out


def run_study(args: argparse.Namespace, command: list[str]) -> dict[str, object]:
    out_dir = Path(args.out_dir).resolve()
    check_output_dir(out_dir)

    features, labels = load_cache()
    head_path = DEPLOYED_HEAD if args.initial_head == "deployed" else INITIAL_HEAD
    if not head_path.is_file():
        raise FileNotFoundError(f"Missing head weights: {head_path}")
    head = np.load(head_path)
    base_weights = [np.asarray(head[k], dtype=np.float32) for k in ("w1", "b1", "w2", "b2")]

    git = lambda *gargs: subprocess.check_output(["git", *gargs], cwd=REPO).decode().strip()
    source_hashes = collect_source_hashes()
    cache_hash = sha256_file(CACHE)

    seeds_planned = list(args.seeds[:5] if args.dp_sweep and not args.seeds_explicit else args.seeds)
    epsilons = list(DP_SWEEP_EPSILONS) if args.dp_sweep else [float(args.epsilon)]
    pseudo_labels = True if args.dp_sweep else bool(args.pseudo_labels)

    config_except_seed = {
        "rounds": int(args.rounds),
        "clients": int(args.clients),
        "alpha": float(args.alpha),
        "local_epochs": int(args.local_epochs),
        "lr": float(args.lr),
        "mu": float(args.mu),
        "epsilon": epsilons if args.dp_sweep else float(args.epsilon),
        "delta": float(args.delta),
        "max_grad_norm": float(args.max_grad_norm),
        "server_clip": float(args.server_clip),
        "min_gain": float(args.min_gain),
        "min_local_samples": int(args.min_local_samples),
        "pseudo_labels": pseudo_labels,
        "pseudo_threshold": float(args.pseudo_threshold),
        "correction_fraction": float(args.correction_fraction),
        "initial_head": args.initial_head,
        "dp_sweep": bool(args.dp_sweep),
    }

    manifest: dict[str, object] = {
        "schema_version": 1,
        "purpose": (
            "DP utility sweep of the commit-guard protocol on the COCO-proxy cached-feature split"
            if args.dp_sweep
            else "Multi-seed commit-guard ablation in the paired BOFL methodology on the COCO-proxy cached-feature split"
        ),
        "status": "running",
        "started_utc": utc_now(),
        "ended_utc": None,
        "command": command,
        "git_commit": git("rev-parse", "HEAD"),
        "working_tree_status_before_run": git("status", "--porcelain"),
        "source_sha256": source_hashes,
        "cache_path": str(CACHE.relative_to(REPO)).replace("\\", "/"),
        "cache_sha256": cache_hash,
        "seeds_planned": seeds_planned,
        "seeds_completed": [],
        "seeds_failed": [],
        "configuration_except_seed": config_except_seed,
        "environment": build_environment_info(),
        "statistics": {
            "unit": "one complete seed, conditional on the fixed cache and stratified split",
            "interval": "95% percentile bootstrap of seed means; matching seeds resampled jointly for paired differences (matching experiments/bofl_multiseed.py)",
            "resamples": int(args.bootstrap_resamples),
            "bootstrap_seed": int(args.bootstrap_seed),
            "sample_std_ddof": 1,
            "multiplicity_adjusted": False,
            "p_values_or_significance_claims": False,
        },
        "definitions": {
            "delta": "final_test_macro_f1 - baseline_test_macro_f1 on the held-out 30% test slice",
            "rounds_committed": "number of rounds (out of args.rounds) admitted by the arm",
            "rounds_rejected": "args.rounds - rounds_committed",
            "sigma_analytic_n300_steps1": "dp_sigma(epsilon, 1e-5, 1.0, 300, 1) from scripts.verify_guard_ten_seeds (analytic noise scale, not a measured noise-to-signal ratio)",
        },
        "limitations": [
            "Environment divergence: executed on Python "
            f"{platform.python_version()} / numpy {np.__version__} / {platform.system()}, "
            "whereas the committed BOFL reference artefacts were generated on Python 3.11.2 / numpy 1.26.4 / Linux.",
            "COCO Maintrain 10K parent-proxy cache; row splits do not establish subject independence and do not measure gallery-domain accuracy.",
            "Only 20 seeds (or 5 seeds in --dp-sweep) are planned; intervals are descriptive, unadjusted, and not population guarantees.",
            "Local DP noise is applied per-example/per-step; sample counts are public.",
        ],
        "runs": [],
        "elapsed_seconds": None,
    }

    manifest_path = out_dir / "manifest.json"
    write_json(manifest_path, manifest)

    t0 = time.perf_counter()
    all_rows: list[dict[str, object]] = []
    runs: list[dict[str, object]] = []
    seeds_completed_set: set[int] = set()
    seeds_failed_set: set[int] = set()

    for eps in epsilons:
        run_args = SimpleNamespace(
            rounds=args.rounds,
            clients=args.clients,
            alpha=args.alpha,
            local_epochs=args.local_epochs,
            lr=args.lr,
            mu=args.mu,
            epsilon=eps,
            delta=args.delta,
            max_grad_norm=args.max_grad_norm,
            server_clip=args.server_clip,
            min_gain=args.min_gain,
            min_local_samples=args.min_local_samples,
            pseudo_labels=pseudo_labels,
            pseudo_threshold=args.pseudo_threshold,
            correction_fraction=args.correction_fraction,
        )
        for seed in seeds_planned:
            tick = time.perf_counter()
            rec: dict[str, object] = {"seed": seed, "epsilon": eps, "status": "running", "started_utc": utc_now()}
            raw = run_seed(seed, features, labels, base_weights, run_args)
            rec["ended_utc"] = utc_now()
            rec["elapsed_seconds"] = time.perf_counter() - tick
            if raw is None:
                rec["status"] = "failed"
                rec["error"] = "insufficient clients (< 2) after min_local_samples filter"
                seeds_failed_set.add(seed)
                runs.append(rec)
                continue
            rec["status"] = "completed"
            seeds_completed_set.add(seed)
            runs.append(rec)
            extra = {"epsilon": eps} if args.dp_sweep else None
            all_rows.extend(seed_to_arm_rows(raw, args.rounds, extra=extra))

    extra_cols = ("epsilon",) if args.dp_sweep else ()
    arm_stats, paired_stats = summarize_rows(
        all_rows,
        resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        extra_group_cols=extra_cols,
    )

    arm_counts: dict[str, object] = {}
    if not args.dp_sweep:
        for arm in ARMS:
            sub = [r for r in all_rows if r["arm"] == arm]
            deltas = np.array([float(r["delta"]) for r in sub])
            arm_counts[arm] = {
                "n_seeds": len(sub),
                "positive_runs": int(np.sum(deltas > 0)),
                "zero_runs": int(np.sum(deltas == 0)),
                "negative_runs": int(np.sum(deltas < 0)),
                "total_rounds": int(len(sub) * args.rounds),
                "total_rounds_committed": int(sum(int(r["rounds_committed"]) for r in sub)),
                "total_rounds_rejected": int(sum(int(r["rounds_rejected"]) for r in sub)),
            }

    stats_payload = {
        "completed_seeds": sorted(seeds_completed_set),
        "failed_seeds": sorted(seeds_failed_set),
        "arm_counts": arm_counts,
        "arm_statistics": arm_stats,
        "paired_comparisons": paired_stats,
    }

    write_csv(out_dir / "per_seed.csv", all_rows)
    write_csv(out_dir / "summary.csv", arm_stats)
    write_csv(out_dir / "paired_comparisons.csv", paired_stats)
    write_json(out_dir / "statistics.json", stats_payload)

    manifest["runs"] = runs
    manifest["seeds_completed"] = sorted(seeds_completed_set)
    manifest["seeds_failed"] = sorted(seeds_failed_set)
    manifest["status"] = "completed" if not seeds_failed_set and len(seeds_completed_set) == len(seeds_planned) else "incomplete"
    manifest["ended_utc"] = utc_now()
    manifest["elapsed_seconds"] = time.perf_counter() - t0
    write_json(manifest_path, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_seeds = load_bofl_seeds()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True, help="New output directory (must not exist or be non-empty)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="Seeds (default: 20 seeds from results/bofl_multiseed_v1/statistics.json)")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--epsilon", type=float, default=0.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--server-clip", type=float, default=1.0)
    ap.add_argument("--min-gain", type=float, default=1e-6)
    ap.add_argument("--min-local-samples", type=int, default=8)
    ap.add_argument("--pseudo-labels", action="store_true")
    ap.add_argument("--pseudo-threshold", type=float, default=0.80)
    ap.add_argument("--correction-fraction", type=float, default=0.30)
    ap.add_argument("--initial-head", choices=("deployed", "initial"), default="deployed")
    ap.add_argument("--bootstrap-resamples", type=int, default=50000)
    ap.add_argument("--bootstrap-seed", type=int, default=7112026)
    ap.add_argument("--dp-sweep", action="store_true", help="Run epsilon in {0.0, 1.0, 3.0, 8.0} x {guarded, unguarded} for 5 seeds and 10 rounds")
    args = ap.parse_args(argv)
    args.seeds_explicit = args.seeds is not None
    if args.seeds is None:
        args.seeds = default_seeds
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = run_study(args, [sys.executable, "-m", "scripts.verify_guard_multiseed", *(argv if argv is not None else sys.argv[1:])])
    print(
        f"Study {manifest['status']}: {len(manifest['seeds_completed'])}/{len(manifest['seeds_planned'])} seeds "
        f"in {manifest['elapsed_seconds']:.2f}s -> {args.out_dir}",
        flush=True,
    )
    if manifest["status"] != "completed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
