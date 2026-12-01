# GalleryFL

[![Stage 1: Android prototype](https://img.shields.io/badge/Stage_1-Android_prototype-526d82?style=flat-square)](#scope-and-architecture)
[![Stage 2: cached-feature study](https://img.shields.io/badge/Stage_2-cached--feature_study-287c70?style=flat-square)](#controlled-bofl-results)
[![License: MIT](https://img.shields.io/badge/Code_license-MIT-64748b?style=flat-square)](LICENSE)

**A two-stage engineering-to-verification project for local photo galleries.**

GalleryFL combines an Android photo gallery and Python coordinator with a separate, controlled Python study of federated low-rank updates. Research informs the design; the recorded experiments show both what works and where it falls short.

## From mobile prototype to controlled verification

I built the Android application to browse photos locally, suggest broad categories and learn from user corrections without uploading the photos. In earlier informal trials on my phone and friends' phones, connections, local rounds and dashboard updates worked. Categorization was weak, however, and I could not rigorously tell whether global aggregation was improving utility or silently degrading it under fixed noise settings and phone drop-offs. Those trials were functional observations, not a measured convergence study.

That gap motivated Stage 2: a Python harness with explicit low-rank factors, controlled client partitions, replayable delays and injected attacks. **The BOFL results below were computed on cached feature vectors, not on physical phones.** They are newly reproducible repository runs, not a reconstruction of earlier external experiments.

## Scope and architecture

![Separate Stage 1 Android and Python coordinator path, and Stage 2 cached-feature BOFL benchmark path. No BOFL adapter is deployed to the phone.](docs/assets/architecture.svg)

| | Stage 1: On-Device Android + Python Coordinator Prototype | Stage 2: Controlled Python BOFL Verification Harness |
|---|---|---|
| Execution | Kotlin/TFLite phone app; Python HTTP/WebSocket coordinator | Single-process Python discrete-event multi-client study |
| Model | Frozen backbone; MLP head, locally trainable `w2/b2` | Explicit classifier `W0 + B @ A`, rank 4; not the Android MLP |
| Data | On-device photos and corrections | Existing 4,952-row feature cache; deterministic row splits and non-IID partitions |
| Coordination | Round/version admission, timeout and validation guards | Immediate unweighted baseline arrivals vs BOFL buffers and staleness weights |
| Noise and filtering | Fixed clipping; optional Gaussian noise; schema/norm and aggregate-validation checks | Seeded Gaussian perturbations; adaptive clipping; lightweight cosine/norm/validation gate |
| Evidence boundary | Informal earlier phone trials; current CPU/API/JVM checks | Internal cache experiment with attack labels for scoring; no phone or wireless-network benchmark |

The reproduced **Stage 1 cache baseline is 34.07% accuracy and 0.3055 macro F1**. Current confidence gates give **60.04% selective accuracy at 11.07% coverage**, leaving most images unclassified. These [cache measurements](results/artifact_evaluation.json) are not representative phone accuracy. Saved corrections remain authoritative, and only confirmed categories create folder copies; originals are not rewritten.

## Research basis and experimental design

- **FFA-LoRA-inspired freezing:** a shared frozen A removes the bilinear factor-averaging discrepancy. Here it is tested on a cached-feature classifier, not claimed as a full reproduction of the language-model paper.
- **FedBuff-inspired buffering:** only BOFL waits for four arrivals and applies `w(tau) = (1 + tau)^(-alpha)` to stale deltas. Both baselines are unbuffered: immediately average current-server and arriving stale-client factors equally, with no lag weight or gate. This is not a full FedBuff protocol implementation.
- **Lightweight admission, not FLAME:** BOFL combines a historical/reference-direction cosine check, a norm limit and validation-loss non-degradation. It does not implement FLAME's clustering. ALIE is an attack: this study uses an explicitly oracle-assisted, mean-plus-standard-deviation variant, plus scaling and sign-flip attacks.

[Equations, settings, literature references and metric definitions](docs/SRS.md#11-stage-2-controlled-bofl-verification).

## Controlled BOFL results

One fixed seed (`2026`), eight simulated clients and 96 jobs per arm. The baselines make 96 immediate server updates; BOFL makes 24 four-arrival buffer updates. Curves use the common processed-arrival budget, not unequal round counts. All arms share the same splits, job schedule and underlying B-noise random streams. A common frozen `W0` is fitted on a train-only warm-start subset. The split is 2,968 train / 991 validation / 993 test rows; 592 train rows warm-start `W0`, and the other 2,376 are partitioned across clients.

The table is generated directly from [the CSV](results/bofl_ablation_metrics.csv); full-precision trajectories and decisions are in [the JSON trace](results/bofl_trace.json). Accuracy and rejection rates are fractions. `max E_cross` is the maximum actual-aggregation Frobenius gap (server/client pair for baselines, four rebased endpoints for BOFL); the noise ratio measures effective classifier-space noise relative to the same-step clipped clean update, not a privacy budget.

<!-- BOFL_RESULTS_START -->

| Arm | Test acc. | Macro F1 | max E_cross | Noise ratio | Attack TPR | Honest FPR | Val. loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| FedLoRA-Naive | 0.287009 | 0.25245 | 0.226436 | 4.21375 | 0 | 0 | 2.78663 |
| FFA-LoRA Baseline | 0.281974 | 0.243964 | 4.71377e-17 | 2.70887 | 0 | 0 | 2.73301 |
| BOFL-Buffered-Gated | 0.282981 | 0.242133 | 2.36215e-17 | 2.60562 | 0.769231 | 0.642857 | 2.73182 |

<!-- BOFL_RESULTS_END -->

**Interpretation:** freezing A eliminates the aggregation discrepancy to numerical precision, but does not guarantee better learning. In this run BOFL does **not** beat the naive arm on test macro F1. Its gate rejects 20 of 26 injected attacks **and 45 of 70 honest updates**. The false rejection rate is a serious limitation, not evidence of a deployable poisoning defense. No favorable seed or hyperparameter search was used to replace this outcome.

![Measured validation loss, test macro F1 and factor-aggregation error across the three arms.](docs/assets/bofl_convergence_and_crossterm.svg)

![Measured honest and attack admission counts, per-type rejection rates and observed staleness weights.](docs/assets/bofl_gate_diagnostics.svg)

Stage 2 uses a different classifier and internal split, so its accuracy is not directly comparable to the Stage 1 MLP baseline. The cache lacks raw-image/group/preprocessing provenance and has prior selection use. Row-wise splitting does not establish independent people/events or a new gallery benchmark. Test curves are observed over a fixed run, not used by the gate or for early stopping. The three-arm comparison combines several mechanisms; it does not isolate each BOFL component's causal contribution. It is one seeded run, not multi-seed statistical evidence.

## Reproduce Stage 2

Use Python 3.11 and an activated virtual environment, from the repository root:

```bash
python -m pip install -r requirements-dev.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.bofl_benchmark --output-dir results --plots-dir docs/assets
python -m pytest -q
```

The benchmark needs no downloads, GPU, running coordinator or phone. It performs real local gradient computation and aggregation over the existing cache. The reproduction test runs the command in a temporary output directory and compares the CSV within the documented numeric tolerance. [Full setup and verification commands](docs/SRS.md#10-source-setup-and-reproduction).

To regenerate the figures and this table from existing logs:

```bash
python -m experiments.bofl_plots --results-dir results --assets-dir docs/assets --update-readme README.md
```

## Run Stage 1

```bash
python -m pip install -r server/requirements.txt
python server/run_server.py
```

Open `http://localhost:8000/dashboard/` and enter the private console access code. A phone on the same trusted LAN connects with `PC_LAN_IP:8000@TOKEN`. Open `android/` with SDK Platform 36 and JDK 21 to build the app. The current revision has not been APK/device-tested or rebuilt on Windows; the existing Windows ZIP predates these changes.

`legacy_double_normalization_v1` and the existing head pairing are preserved. Stage 2 does not modify, export or deploy its low-rank adapter to Android. On-device LoRA backpropagation, measured wireless traces and representative gallery evaluation remain future work.

## Privacy, licensing and project layout

Photos are not uploaded by the Stage 1 learning path, but the coordinator sees individual updates, counts and local metrics. There is no secure aggregation or full-protocol privacy guarantee. Use a trusted LAN or TLS. Stage 2 uses **publicly seeded noise and diagnostic traces for replay**, not a private deployment. Its adaptive bound is post-processing of admitted noisy payloads, not an unaccounted private-gradient quantile.

Project source is [MIT licensed](LICENSE). This does **not** relicense third-party images, model artifacts or dependencies. Preserve [image-specific attribution](tests/fixtures/smoke_images.json), bundled dependency notices and the [model/data provenance limitations](docs/SRS.md#12-licensing-and-third-party-materials).

```text
android/       Stage 1 phone application
server/        Stage 1 coordinator, dashboard and unchanged model artifacts
experiments/   Stage 2 BOFL harness, plots and separate offline head tools
scripts/       Repeatable engineering verification
results/       Measured CSV, round trace and verification reports
tests/         Regression tests, fixture provenance and Kotlin harnesses
docs/          Specification and local SVG illustrations
scratch/       Ignored temporary work; kept empty after verification
```
