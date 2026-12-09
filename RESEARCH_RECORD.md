# GalleryFL — Research and implementation record

This file preserves the detailed original README: implementation paths, result tables, experiment protocols, figures, reproducibility commands and limitations. The root [README](README.md) is the plain-language project overview. Start with the [research brief](docs/RESEARCH_BRIEF.md) if you want the question, findings and boundaries before reading the full tables.

**Important distinction:** Stage 1 is the Android gallery and Python coordinator prototype. Stage 2 is a separate Python experiment on cached image features. The Stage 2 low-rank experiment is not integrated into the Android training code or live coordinator.

---

# GalleryFL

[![Stage 1: Android prototype](https://img.shields.io/badge/Stage_1-Android_prototype-526d82?style=flat-square)](#scope-and-architecture)
[![Stage 2: cached-feature study](https://img.shields.io/badge/Stage_2-cached--feature_study-287c70?style=flat-square)](#controlled-bofl-results---federated-learning-benchmark)
[![License: MIT](https://img.shields.io/badge/Code_license-MIT-64748b?style=flat-square)](LICENSE)

**Start here**

- **The main dependability result:** [guard ablation, 20 seeds](#guard-ablation-20-seeds---the-main-dependability-result) - the shipped commit guard against an unguarded arm.
- **The federated-learning benchmark:** [BOFL benchmark code](experiments/bofl_benchmark.py) - the controlled low-rank benchmark behind the BOFL numbers.
- **The Android baseline:** [Stage 1 baseline](#stage-1-baseline) - the recorded evaluation of the shipped head.

Can a photo organizer learn from corrections without uploading the photos?
GalleryFL explores that question through an Android gallery and Python coordinator,
then a separate Python experiment on noisy, delayed and manipulated client updates.
The main experimental finding is a limitation: the update filter rejects many
attack updates, but also many honest ones.

Photo processing is local. Synchronization sends model tensors and metadata, not
image files. **Model updates can still reveal information:** there is no secure
aggregation or demonstrated end-to-end privacy guarantee.

## Motivation

I started GalleryFL to explore privacy in AI through federated learning. A phone
gallery was my first use case because it can hold some of a person's most private
material. Could a model learn from those photos while preserving privacy? That
question led to the gallery prototype first. After it was built, I ran the
separate BOFL experiments.

## What the app does

The prototype implements this flow:

1. Read the photos that Android permissions allow it to access.
2. Suggest broad categories using a local model.
3. Let the user confirm, correct or reject a suggestion.
4. Use eligible corrections and selected confident predictions for local training.
5. Optionally synchronize the resulting model tensors with the coordinator.

**User corrections override predictions.** Only explicitly confirmed categories
can trigger physical category copies; model suggestions alone cannot. Originals
are not rewritten. These are implemented behaviors, not completed device acceptance tests.

## Scope and architecture

| | Stage 1: Android + coordinator | Stage 2: controlled BOFL benchmark |
|---|---|---|
| Execution | Kotlin/TFLite; Python HTTP/WebSocket server | Single-process Python client simulation |
| Model | Frozen feature extractor; neural head with locally trained output layer | Rank-4 classifier `W0 + B @ A` |
| Data | Accessible photos and local corrections | 4,952 cached feature rows; different client class mixtures |
| Aggregation | Round/version, integrity and validation guards | Unbuffered baselines; buffered, weighted and gated BOFL |
| Evidence | CPU/API/JVM checks; earlier informal phone trials | Seed-2026 reference and 20 paired seeds, not live phones |

![Separate Android/coordinator and cached-feature verification paths.](docs/assets/architecture.svg)
*Two execution paths: the low-rank experiment is not integrated into the phone trainer or live coordinator.*

### Where the implementation lives

- [GalleryIndexer](android/app/src/main/java/com/fgt/galleryfl/data/local/GalleryIndexer.kt) combines model suggestions with authoritative corrections; [OrganizeExecutor](android/app/src/main/java/com/fgt/galleryfl/data/local/OrganizeExecutor.kt) restricts category copies to confirmed labels.
- [LocalTrainer](android/app/src/main/java/com/fgt/galleryfl/data/ml/LocalTrainer.kt) trains the multilayer perceptron (MLP) output layer, not low-rank adapters. [GallerySyncEngine](android/app/src/main/java/com/fgt/galleryfl/data/network/GallerySyncEngine.kt) sends **all four head tensors**, plus counts and local metrics; this is not adapter-only communication.
- [The coordinator](server/fl_coordinator.py) checks session/round/version identity, tensor integrity and aggregate validation before committing a candidate head. Training responses now require a current session ID; legacy clients that omit it must upgrade. Read-only model refresh runs on socket connection/reconnection and completion hints even for nonparticipants; only matching-session completion can cancel local training. Within a coordinator, version checks prevent stale/duplicate events from downgrading the saved head. Downloads still require explicit compatible identity headers.
- Android clips each example's output gradient and can add Gaussian noise. Its [calibration](android/app/src/main/java/com/fgt/galleryfl/data/ml/DPNoiseInjector.kt) assumes replacing one example in a fixed-size selected batch, with selection/count treated as public; participation and local metrics are not protected.

## Stage 1 baseline

The [recorded evaluation](results/artifact_evaluation.json) of the shipped head on
the 4,952-row cache gives **34.07% accuracy / 0.3055 macro F1**.
The 0.3055 macro-F1 is measured on the COCO Maintrain 10K parent-proxy cache ([server/models/baseline_metrics.json](server/models/baseline_metrics.json)), and `documents` and `events` are deliberately never auto-assigned because COCO is a weak proxy ([TaxonomyConfig.kt](android/app/src/main/java/com/fgt/galleryfl/data/taxonomy/TaxonomyConfig.kt)).
Macro F1 averages class F1 scores equally, including less frequent classes.
Confidence filtering gives **60.04% selective accuracy at 11.07% coverage**:
only 548 rows are selected, leaving 4,404 unclassified. This is not representative personal-gallery accuracy.

[Recorded NumPy/Kotlin JVM parity](results/kotlin_core.json) has a maximum probability
difference of `1.02e-5` on 22 feature rows; it does not validate the Android UI.
The graph already normalizes RGB, while the legacy client normalizes again.
`legacy_double_normalization_v1` retains the matching head/client behavior.
Replacing it safely requires fresh feature extraction, head retraining and a matched
client release, not a normalization-only edit.

## What the benchmark asks

Instead of updating a full matrix, Stage 2 represents its change with two smaller
matrices, `B` and `A`: **`W = W0 + B @ A`**. The base `W0` is fitted on a train-only
warm-start subset, then frozen; it is not the Android MLP.
Averaging factors separately need not equal averaging their products:
$\overline{BA} \ne \bar{B}\bar{A}$. Keeping a shared `A0` fixed removes this particular mismatch.
QR orthogonalization of `A0` is already implemented, not proposed future work.

The [benchmark](experiments/bofl_benchmark.py) uses seed `2026`, eight clients and
96 jobs per arm. Train/validation/test sizes are 2,968 / 991 / 993; 592 training
rows warm-start `W0`. The remaining training rows have **non-IID partitions**:
clients have different class mixtures, sampled with Dirichlet concentration `0.5`.
**Staleness** means an update was computed from an older server snapshot;
delays are simulated ticks, not measured phone or wireless behavior.

The naive arm trains both factors. The frozen-A baseline trains only B.
Both immediately average current-server and arriving stale-client factors equally,
with static clipping/noise and no staleness weighting or gate.
BOFL instead buffers four arrivals, attenuates stale deltas and adapts clipping
from admitted noisy updates. Each update faces norm, direction (cosine similarity)
and validation-loss checks. **A final aggregate validation-loss check also exists.**

Two client IDs inject attacks: ALIE-style mean plus one coordinate-wise standard
deviation of up to eight recent honest noisy deltas, scaling by `8`, or sign-flip
scaling by `-8`. The ALIE injector has oracle knowledge of honest peers; the gate does not.
Gaussian-noise streams are publicly seeded for replay, **not a private release**.
This is a lightweight gate, not FLAME's full clustering defense.
[Settings, aggregation equations and literature links](docs/SRS.md#11-stage-2-controlled-bofl-verification).

## Guard ablation (20 seeds) - the main dependability result

To evaluate the shipped server validation guard (`dependability.candidate_decision`) in the same paired multi-seed methodology, [scripts/verify_guard_multiseed.py](scripts/verify_guard_multiseed.py) reuses the local trainer, DP noise calibration, Dirichlet partitioning, and pseudo-labelling from [scripts/verify_guard_ten_seeds.py](scripts/verify_guard_ten_seeds.py).

- **Protocol:** `20` BOFL seeds (`2027`–`2046`), `10` rounds, `5` clients, Dirichlet `alpha = 0.25`, `1` local epoch, `lr = 0.05`, FedProx `mu = 0.01`, per-example clip `1.0`, server clip `1.0`, `epsilon = 3.0`, `delta = 1e-5`, confidence-gated pseudo-labels (`threshold = 0.80`), `30%` explicit user-correction fraction, starting from the deployed `0.3055` head (`head_weights.npz`), evaluated on a held-out `30%` test slice (`20%` of the remaining `70%` used as the guard selection slice).
- **Environment divergence:** Executed on `Python 3.13.7` / `numpy 2.5.5` / `Windows`, whereas the committed BOFL reference artefacts (`results/bofl_multiseed_v1/`) were produced on `Python 3.11.2` / `numpy 1.26.4` / `Linux`.
- **Scope note:** This is COCO-proxy cached-feature evidence (`validation_features.npz`), not gallery-domain accuracy.

| Arm | `n` | Test macro-F1 mean | Delta mean | Delta SD | Descriptive 95% CI (delta) | Min | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Guarded | 20 | 0.308359 | +0.000241 | 0.001147 | [-0.000270, 0.000709] (straddles zero) | -0.002327 | +0.001862 |
| Unguarded | 20 | 0.307305 | -0.000814 | 0.001770 | [-0.001596, -0.000092] | -0.004978 | +0.002648 |

This is a 2-fold reduction in regression frequency (guarded 8/20 seeds regressed, unguarded 16/20) on a cached COCO-proxy validation set with pseudo-labels and local DP enabled.
**Definition:** regression = per-seed test macro-F1 delta < 0.
It is not evidence about private gallery distributions, and I have not established why the guard rejects 73% of rounds.

- **Paired difference (`guarded - unguarded`, `n=20`):** mean **+0.001055**, SD **0.001969**, descriptive 95% CI **[+0.000244, +0.001920]** (excludes zero); guarded was better on **15** seeds, tied on **0**, and worse on **5** seeds.
- **Guard rejections:** Across `200` guarded rounds (`20` seeds x `10` rounds), the guard rejected **146** rounds and admitted **54** updates.
- **Regression note (`n=20`):** **8 of 20** guarded seeds regressed (versus **16 of 20** unguarded seeds); the guard reduces regression frequency but does not prevent it.
- **Ten-seed committed reference (`n=10`, seeds `0`–`9`):** [guard_ablation_ten_seeds.csv](results/guard_ablation_ten_seeds.csv) / [guard_ablation_ten_seeds.summary.json](results/guard_ablation_ten_seeds.summary.json) (same `rounds=10`, `clients=5`, `alpha=0.25`, `epsilon=3.0`, pseudo-labels on, deployed head) records guarded mean delta **+0.000285** (**7/10** non-regressing, **3** regressed) versus unguarded mean delta **-0.000481** (**3/10** non-regressing, **7** regressed). Both the ten-seed committed reference and the twenty-seed BOFL-seed run are reported separately without treating either as superseding the other.

#### DP utility sweep (`n=5` seeds, `10` rounds)

Sweeping `epsilon` in `{0.0, 1.0, 3.0, 8.0}` across the first `5` seeds (`2027`–`2031`, `baseline_test_macro_f1` mean `0.299627`):

| `epsilon` | Arm | `n` | `sigma_analytic_n300_steps1` | Test macro-F1 mean | Delta mean | Descriptive 95% CI (delta) |
|---:|---|---:|---:|---:|---:|---:|
| 0.0 | Guarded | 5 | 0.000000 | 0.299957 | +0.000330 | [0.000000, +0.000978] (lower bound at zero) |
| 0.0 | Unguarded | 5 | 0.000000 | 0.299797 | +0.000170 | [-0.000637, +0.000958] (straddles zero) |
| 1.0 | Guarded | 5 | 0.032670 | 0.298966 | -0.000661 | [-0.002482, +0.001160] (straddles zero) |
| 1.0 | Unguarded | 5 | 0.032670 | 0.299059 | -0.000568 | [-0.001971, +0.000652] (straddles zero) |
| 3.0 | Guarded | 5 | 0.011318 | 0.300493 | +0.000865 | [+0.000169, +0.001562] |
| 3.0 | Unguarded | 5 | 0.011318 | 0.299102 | -0.000525 | [-0.001969, +0.000919] (straddles zero) |
| 8.0 | Guarded | 5 | 0.004602 | 0.300139 | +0.000512 | [-0.000134, +0.001170] (straddles zero) |
| 8.0 | Unguarded | 5 | 0.004602 | 0.299477 | -0.000151 | [-0.001050, +0.000748] (straddles zero) |

The DP sweep uses 5 seeds and 10 rounds per cell. Guarded deltas are non-monotone in epsilon (+0.000330, -0.000661, +0.000865, +0.000512 for epsilon 0, 1, 3, 8), and the per-seed standard deviation is of the same order as the differences between adjacent epsilons. This sweep therefore does not establish a utility cost, nor a safe operating point. It records the noise scale (`sigma_analytic_n300_steps1` from 0.0327 at epsilon 1 down to 0.0046 at epsilon 8) and the fact that no epsilon level reached significance against the epsilon=0 arm.

#### Extended DP utility sweep (`n=20` seeds, `10` rounds, `results/guard_dp_sweep_v2/`)

Re-running the same sweep across all `20` BOFL seeds (`2027`–`2046`, `baseline_test_macro_f1` mean `0.308119`):

| `epsilon` | Arm | `n` | `sigma_analytic_n300_steps1` | Delta mean | Delta SD | Descriptive 95% CI (delta) | Pos / Zero / Neg |
|---:|---|---:|---:|---:|---:|---|---|
| 0.0 | Guarded | 20 | 0.000000 | +0.000055 | 0.000497 | [-0.000143, +0.000280] (contains zero) | 5 / 13 / 2 |
| 0.0 | Unguarded | 20 | 0.000000 | -0.000890 | 0.001698 | [-0.001637, -0.000188] | 7 / 0 / 13 |
| 1.0 | Guarded | 20 | 0.032670 | -0.000761 | 0.002038 | [-0.001678, +0.000066] (contains zero) | 11 / 0 / 9 |
| 1.0 | Unguarded | 20 | 0.032670 | -0.000662 | 0.002701 | [-0.001831, +0.000472] (contains zero) | 10 / 0 / 10 |
| 3.0 | Guarded | 20 | 0.011318 | +0.000241 | 0.001147 | [-0.000273, +0.000711] (contains zero) | 11 / 1 / 8 |
| 3.0 | Unguarded | 20 | 0.011318 | -0.000814 | 0.001770 | [-0.001592, -0.000071] | 4 / 0 / 16 |
| 8.0 | Guarded | 20 | 0.004602 | +0.000143 | 0.001207 | [-0.000434, +0.000596] (contains zero) | 12 / 5 / 3 |
| 8.0 | Unguarded | 20 | 0.004602 | -0.001042 | 0.001517 | [-0.001710, -0.000421] | 4 / 0 / 16 |

Guarded deltas at `n=20` are not monotone in `epsilon` (`+0.000055, -0.000761, +0.000241, +0.000143`). Paired differences (`guarded - unguarded`, `n=20`) are: `epsilon = 0.0` mean **+0.000945** (descriptive 95% CI **[+0.000249, +0.001664]**, `13/0/7`), `epsilon = 1.0` mean **-0.000099** (descriptive 95% CI **[-0.001303, +0.001173]**, contains zero, `9/0/11`), `epsilon = 3.0` mean **+0.001055** (descriptive 95% CI **[+0.000231, +0.001911]**, `15/0/5`), and `epsilon = 8.0` mean **+0.001184** (descriptive 95% CI **[+0.000623, +0.001728]**, `16/0/4`).

Reproducing commands:

```bash
python -m scripts.verify_guard_multiseed --out-dir results/guard_multiseed_v1 --pseudo-labels --epsilon 3.0
python -m scripts.verify_guard_multiseed --out-dir results/guard_dp_sweep_v1 --dp-sweep
python -m scripts.verify_guard_multiseed --out-dir results/guard_dp_sweep_v2 --dp-sweep --seeds 2027 2028 2029 2030 2031 2032 2033 2034 2035 2036 2037 2038 2039 2040 2041 2042 2043 2044 2045 2046
```

[Per-seed results](results/bofl_multiseed_v1/per_seed.csv),
[all metric summaries](results/bofl_multiseed_v1/summary.csv),
[paired comparisons](results/bofl_multiseed_v1/paired_comparisons.csv),
[provenance and run status](results/bofl_multiseed_v1/manifest.json), and
[protocol/limitations](docs/SRS.md#119-twenty-seed-audit-of-the-unchanged-benchmark).
The full matrix took about 65 seconds on one BLAS thread; it is not a phone benchmark.

The reused cache has incomplete source-image/group/preprocessing provenance and
prior model-selection use. Row splits do not establish subject independence.
Stage 1 and Stage 2 use different models and evaluation splits; their scores are not directly comparable.

## Controlled BOFL results - federated-learning benchmark

**Historical seed-2026 reference:** [CSV](results/bofl_ablation_metrics.csv) / [full trace](results/bofl_trace.json).
Rates are fractions. `max E_cross` is the maximum measured factor-aggregation gap
for each arm's actual operator; noise ratio is a signal-relative diagnostic, not a differential-privacy budget (`epsilon`).

<!-- BOFL_RESULTS_START -->

| Arm | Test acc. | Macro F1 | max E_cross | Noise ratio | Attack TPR | Honest FPR | Val. loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| FedLoRA-Naive | 0.287009 | 0.25245 | 0.226436 | 4.21375 | 0 | 0 | 2.78663 |
| FFA-LoRA Baseline | 0.281974 | 0.243964 | 4.71377e-17 | 2.70887 | 0 | 0 | 2.73301 |
| BOFL-Buffered-Gated | 0.282981 | 0.242133 | 2.36215e-17 | 2.60562 | 0.769231 | 0.642857 | 2.73182 |

<!-- BOFL_RESULTS_END -->

- **The algebraic mismatch disappears in both frozen-A arms.** Their gaps are at floating-point precision; this is not a benefit unique to full BOFL.
- **A filter that rejects too much.** In the seed-2026 single-seed reference, BOFL rejects **20/26 attacks (76.9% attack-rejection rate, TPR `0.769231`)** and **45/70 honest updates (64.3% false-rejection rate, FPR `0.642857`)**, with macro F1 **0.2421** versus **0.2525** for naive. Across the 20-seed study (`n=20`, [summary.csv](results/bofl_multiseed_v1/summary.csv)), BOFL's mean TPR is **0.6261** (descriptive 95% CI **0.5774-0.6800**) and mean FPR is **0.5448** (descriptive 95% CI **0.5073-0.5790**). The seed-2026 figures are a single-seed reference and are not representative of the 20-seed distribution.
- **The cause remains open.** Losing useful honest updates is one possible explanation, not an established minority-class starvation effect. BOFL changes buffering, weighting, clipping adaptation and admission together, so this is not an isolated gate ablation.

![Validation loss, test macro F1 and aggregation gap.](docs/assets/bofl_convergence_and_crossterm.svg)
*One seed-2026 run, not a multi-seed average. Curves share a processed-arrival axis; baselines make 96 server updates, BOFL 24.*

![Honest/attack admission counts, rejection rates and staleness weights.](docs/assets/bofl_gate_diagnostics.svg)
*Read attack rejection alongside honest rejection: blocking attacks is not enough if useful updates are also lost.*

### Twenty-seed follow-up

All **20 predeclared seeds, 2027-2046, completed**, with no failed or excluded runs.
The benchmark code and every setting except the experiment seed stayed unchanged.
Each seed pairs all three arms on the same client partitions, schedule and batches.
The split and warm-start remain fixed: this measures random-condition sensitivity,
not generalization to new galleries.

| Arm | Accuracy mean +/- SD | Macro F1 mean +/- SD | Macro F1 95% CI |
|---|---:|---:|---:|
| FedLoRA-Naive | 0.28223 +/- 0.00490 | 0.24352 +/- 0.00523 | [0.24133, 0.24579] |
| FFA-LoRA Baseline | 0.28182 +/- 0.00373 | 0.24200 +/- 0.00386 | [0.24034, 0.24363] |
| BOFL-Buffered-Gated | 0.28268 +/- 0.00179 | 0.24113 +/- 0.00186 | [0.24031, 0.24190] |

BOFL's mean attack-labelled rejection is **62.61%** (descriptive 95% CI **57.74-68.00%**, `n=20`), alongside
**54.48% honest rejection** (descriptive 95% CI **50.73-57.90%**, `n=20`). It accepts only **45.52%** of
honest updates on average. The original rejection percentages are not stable point
estimates, although high honest rejection persists across these runs. Two ALIE
jobs per arm used the documented benign fallback; they remain in the original
scoring denominator, as detailed in the protocol.

#### Multi-seed findings (`n=20`)

From [results/bofl_multiseed_v1/summary.csv](results/bofl_multiseed_v1/summary.csv) and [results/bofl_multiseed_v1/paired_comparisons.csv](results/bofl_multiseed_v1/paired_comparisons.csv) (`n=20` seeds):

- **Absolute rejection balance:** BOFL rejects more honest updates in absolute terms (**39.4 of 72.35** submitted, `n=20`) than attacks (**14.85 of 23.65** submitted, `n=20`).
- **Zero-admission flushes:** BOFL averages **2.7** zero-admission flushes per 24-flush run (`n=20`), meaning some aggregations admit no updates.
- **Mechanisms that worked:** Mean staleness fell from **4.577** (naive/FFA) to **1.130** server updates (BOFL, `n=20`), and the rank-4 cross-term error is **1.07e-17** (BOFL) / **4.09e-17** (FFA) versus **0.2361** (naive, `n=20`).

On the paired macro-F1 comparison (BOFL minus naive, `n=20`), the deficit appeared in **14 of 20** paired seeds with a mean of **-0.00239** and a descriptive 95% bootstrap interval (`[-0.004902, -0.0000216]`) whose upper bound is essentially zero, so it is a consistent negative direction rather than an established effect. Versus FFA, the paired macro-F1 mean is **-0.000871** (descriptive 95% CI **[-0.002445, 0.000647]**, straddling zero). These approximate, unadjusted percentile-bootstrap
intervals resample whole seeds 50,000 times, not individual updates or clients.
The near-zero bound and small fixed-cache study do not justify a causality or BOFL-superiority claim. Paired accuracy intervals include zero.

## Recorded checks and remaining gaps

The [original verification record](results/verification.json) is historical and
has not been overwritten. The [pre-correction audit record](results/architecture_audit_v1/verification.json)
separately records the earlier Python/API, real-image TFLite and Kotlin/JVM checks,
including replay regressions and the unchanged seed-2026 reproduction.
Neither record certifies an Android APK or physical-device acceptance. Later late-join/package corrections and their separate verification are described in the SRS; historical study/audit outputs have not been overwritten.
The [learning-loop GIF](docs/assets/learning-flow.gif) is a conceptual illustration, not an app recording.

I also tried the MVP on friends' phones. Those informal trials are not a formal
device or privacy evaluation of the current source.

Current Android APK/build and device acceptance remain unverified: permissions,
migrations, copy/Undo and real two-phone behavior need the [manual checklist](docs/SRS.md#9-verification-status-and-remaining-acceptance-checks).
The checked-in Windows ZIP predates the source upgrade and has not been rebuilt or validated against it.
New Windows builds stage the SRS's ten read-only report/source references at their original relative paths; this documentation subset is not a runnable research environment.

## Setup and safe reproduction

Linux/Python 3.11, from the repository root. [Windows and full toolchain details](docs/SRS.md#10-source-setup-and-reproduction).
Create a fresh ignored output directory so committed evidence stays untouched:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
mkdir -p .cache
REVIEW_DIR="$(mktemp -d "$PWD/.cache/review.XXXXXX")"
```

**Targeted benchmark tests** (includes a real CLI replay in temporary directories):

```bash
python -m pytest -q tests/test_bofl.py
```

**Full Python suite** (separate from Android acceptance; image checks can skip if fixtures are absent):

```bash
python -m pytest -q --junitxml="$REVIEW_DIR/tests.xml"
```

[Image/JVM prerequisites](docs/SRS.md#102-cpu-verification-and-saved-evidence) explain the additional checks.
**Benchmark reproduction**, with new CSV/JSON and plots outside tracked directories:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.bofl_benchmark --output-dir "$REVIEW_DIR/bofl" --plots-dir "$REVIEW_DIR/plots"
```

**Paired 20-seed audit**, using defaults 2027-2046 and refusing an existing output directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.bofl_multiseed --output-dir "$REVIEW_DIR/bofl-multiseed"
```

**Coordinator launch**, using copied models and isolated runtime state in the same shell:

```bash
mkdir "$REVIEW_DIR/server"
cp -R server/models "$REVIEW_DIR/server/models"
FGT_DATA_DIR="$REVIEW_DIR/server" FGT_CONFIG_PATH="$REVIEW_DIR/server/config.json" FGT_MODEL_DIR="$REVIEW_DIR/server/models" python server/run_server.py
```

Open `http://localhost:8000/dashboard/` with the private console code.
A phone uses `PC_LAN_IP:8000@TOKEN`. Default HTTP is not encrypted; use a trusted
LAN or configure TLS. Do not expose the coordinator directly to the internet.
**Android build/device work** is separate: use the [declared setup](docs/SRS.md#101-coordinator-and-android-setup) and manual checklist; a Python/JVM pass is not an APK/device pass.

## Questions to investigate next

1. **Could buffered candidates retain more honest information?** Compare less reliance on individual noisy-update rejection with alternative buffered-candidate checks and validation-calibrated tolerances. Aggregate validation already exists; adding it is not the missing step.
2. **Does the direction rule penalize legitimate class skew?** Compare reference-direction checks with pairwise similarity/clustering at meaningful buffer sizes. Measure class-wise honest rejection as well as attack rejection; clustering may also exclude honest minorities.
3. **Which mechanism changes utility?** The 20-seed follow-up repeats the combined methods, not isolated mechanisms. Compare controlled ablations across matching seeds and report per-class outcomes before attributing the F1 gap to the gate.
4. **Would better-matched features help?** Re-extract consented/licensed, grouped image splits with single normalization and retrain a matching head first. Only then compare classifier-only adapters with final-block adaptation, without replacing the deployed legacy bundle.

## AI assistance

AI tools helped code the project and Android app, and assisted with some design
ideas and suggestions. I directed the work, made the final decisions, and ran
the original experiments and informal phone trials. The separate multi-seed
audit was executed with coding-agent assistance using the recorded commands.

## License

[MIT](LICENSE) covers project source, not third-party models, images or dependencies.
Preserve [image attribution](tests/fixtures/smoke_images.json), bundled notices and
[model/data provenance limits](docs/SRS.md#12-licensing-and-third-party-materials).
