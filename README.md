# GalleryFL

[![Stage 1: Android prototype](https://img.shields.io/badge/Stage_1-Android_prototype-526d82?style=flat-square)](#scope-and-architecture)
[![Stage 2: cached-feature study](https://img.shields.io/badge/Stage_2-cached--feature_study-287c70?style=flat-square)](#controlled-bofl-results)
[![License: MIT](https://img.shields.io/badge/Code_license-MIT-64748b?style=flat-square)](LICENSE)

GalleryFL is an on-device Android + Python federated-learning prototype for
private photo organization (Stage 1).
Its controlled Python benchmark audits low-rank adapter aggregation
(`W0 + B @ A`), differential-privacy noise and Byzantine admission gating (Stage 2).

## Scope and architecture

| | Stage 1: Android + coordinator | Stage 2: controlled BOFL benchmark |
|---|---|---|
| Execution | Kotlin/TFLite; Python HTTP/WebSocket server | Python discrete-event simulation |
| Model | Frozen backbone; MLP `w2/b2` training | Rank-4 `W0 + B @ A`; frozen A except naive |
| Data | Local photos and corrections | 4,952 cached feature rows; non-IID clients |
| Aggregation | Round/version and validation guards | Unbuffered baselines; buffered, weighted BOFL |
| Evidence | Python/API/JVM checks; informal phone trials | One seeded cache study, not live phones |

![Separate Android/coordinator and cached-feature verification paths.](docs/assets/architecture.svg)

Photos stay local; the coordinator sees updates/counts. Publicly seeded noise
is research instrumentation, not secure aggregation or end-to-end DP.

## Stage 1 baseline

- Centralized head, 4,952-row cache: **34.07% accuracy / 0.3055 macro F1** (**60.04% selective accuracy at 11.07% coverage**).
- Verified Python/NumPy vs. Kotlin/JVM parity: `1.02e-5` maximum probability delta; `legacy_double_normalization_v1` mismatch isolated and retained for compatibility.

## Controlled BOFL results

Seed `2026`; eight clients; 96 jobs/arm; Dirichlet concentration `0.5`.
Baselines: static clipping/noise; immediate, lag-unweighted factor averaging.
BOFL: frozen A, adaptive clipping, `K=4`, `(1+tau)^(-1)` weights.
Current gate: cosine, norm and per-update validation-loss checks.

[CSV](results/bofl_ablation_metrics.csv) / [full trace](results/bofl_trace.json).
Rates are fractions; noise ratio is not epsilon.
`max E_cross`: maximum measured gap for each arm's actual operator.

<!-- BOFL_RESULTS_START -->

| Arm | Test acc. | Macro F1 | max E_cross | Noise ratio | Attack TPR | Honest FPR | Val. loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| FedLoRA-Naive | 0.287009 | 0.25245 | 0.226436 | 4.21375 | 0 | 0 | 2.78663 |
| FFA-LoRA Baseline | 0.281974 | 0.243964 | 4.71377e-17 | 2.70887 | 0 | 0 | 2.73301 |
| BOFL-Buffered-Gated | 0.282981 | 0.242133 | 2.36215e-17 | 2.60562 | 0.769231 | 0.642857 | 2.73182 |

<!-- BOFL_RESULTS_END -->

- **Algebraic Cross-Term Eliminated:** Freezing $A_0$ removes the bilinear gap
  $\|\overline{BA}-\bar B\bar A\|_F \to 0$ to floating-point precision.
- **The Robustness-Utility Trade-off:** Under non-IID splits and local Gaussian
  DP noise, single-update admission blocks **20/26 attacks (76.9% TPR)** but
  falsely rejects **45/70 honest updates (64.3% FPR)**.
- **Data Starvation:** Discarding 64.3% of honest updates risks starving
  minority-class signal: BOFL reaches **0.2421 macro F1**, versus **0.2525** for
  unbuffered `FedLoRA-Naive`.

![Validation loss, test macro F1 and aggregation gap.](docs/assets/bofl_convergence_and_crossterm.svg)

![Honest/attack admission counts, rejection rates and staleness weights.](docs/assets/bofl_gate_diagnostics.svg)

Reused cache, incomplete image/group provenance: not a subject-independent holdout.
Different models/splits make Stage 1 and Stage 2 scores not directly comparable.

## Next Steps: Fixing the 64.3% False-Rejection Bottleneck

Audit-driven follow-ups:

1. **Buffer-Before-Gate Validation (Post-Aggregation Gating).**
   Validate the staleness-weighted mean of $K$ updates $\Delta B_i$, not each
   noisy client update. Use an explicit, validation-calibrated DP-variance slack
   $\epsilon_{\text{DP}}$ with [Zeno++](https://arxiv.org/abs/1903.07020)-inspired descent acceptance.
   For independent Gaussian noise under the current fixed-$K$ denominator,
   variance is $K^{-2}\sum_i w_i^2\sigma_i^2$; equal variance and unit weights
   recover the $1/K$ reduction.

2. **Pairwise Clustering Over Single-Direction Thresholds.**
   Evaluate FLAME-style HDBSCAN on buffered pairwise cosines instead of the
   global-reference cutoff. Test separation of coordinated ALIE perturbations
   from diverse honest gradients; report per-class FPR.

3. **Orthonormal Frozen Projection ($A_0 A_0^\top = I_r$).**
   QR initialization is **already implemented**. Retain it rather than raw
   Gaussian draws, and extend this guardrail to future block adapters:
   $\|\Delta W_i\|_F=\|\Delta B_i A_0\|_F=\|\Delta B_i\|_F$.
   This prevents singular-value distortion of the clipping norm.

4. **Single-Normalization Feature Re-Extraction & Last-Block Adaptation.**
   Re-extract a fresh grouped train/validation/test split with single normalization
   and retrain its matching head. Compare classifier-only adapters against
   adapters in the final 1-2 backbone blocks; leave the deployed legacy bundle intact.

Compare attack TPR, honest/per-class FPR and held-out macro F1 before deployment.

## Quickstart

Python 3.11, activated environment, repository root. Server terminal:

```bash
python -m pip install -r requirements-dev.txt
python server/run_server.py
```

Separate terminal for verification/replay:

```bash
python -m pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.bofl_benchmark --output-dir results --plots-dir docs/assets
```

Dashboard: `http://localhost:8000/dashboard/`; phone: `PC_LAN_IP:8000@TOKEN`.
[Setup, methods and references](docs/SRS.md). No current APK/device or Windows rebuild is claimed.

## License

[MIT](LICENSE) covers project source, not third-party models, images or dependencies.
Preserve [image attribution](tests/fixtures/smoke_images.json) and bundled notices.
