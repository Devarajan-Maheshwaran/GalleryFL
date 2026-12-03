# GalleryFL

[![Stage 1: Android prototype](https://img.shields.io/badge/Stage_1-Android_prototype-526d82?style=flat-square)](#scope-and-architecture)
[![Stage 2: cached-feature study](https://img.shields.io/badge/Stage_2-cached--feature_study-287c70?style=flat-square)](#controlled-bofl-results)
[![License: MIT](https://img.shields.io/badge/Code_license-MIT-64748b?style=flat-square)](LICENSE)

Can a photo organizer learn from corrections without uploading the photos?
GalleryFL explores that question through an Android gallery and Python coordinator,
then a separate Python experiment on noisy, delayed and manipulated client updates.
The main experimental finding is a limitation: the update filter rejects many
attack updates, but also too many honest ones.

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
| Evidence | Recorded CPU/API/JVM checks; earlier informal phone trials | One seeded cache experiment, not live phones |

![Separate Android/coordinator and cached-feature verification paths.](docs/assets/architecture.svg)
*Two execution paths: the low-rank experiment is not integrated into the phone trainer or live coordinator.*

### Where the implementation lives

- [GalleryIndexer](android/app/src/main/java/com/fgt/galleryfl/data/local/GalleryIndexer.kt) combines model suggestions with authoritative corrections; [OrganizeExecutor](android/app/src/main/java/com/fgt/galleryfl/data/local/OrganizeExecutor.kt) restricts category copies to confirmed labels.
- [LocalTrainer](android/app/src/main/java/com/fgt/galleryfl/data/ml/LocalTrainer.kt) trains the multilayer perceptron (MLP) output layer, not low-rank adapters. [GallerySyncEngine](android/app/src/main/java/com/fgt/galleryfl/data/network/GallerySyncEngine.kt) sends **all four head tensors**, plus counts and local metrics; this is not adapter-only communication.
- [The coordinator](server/fl_coordinator.py) checks round/version identity, tensor integrity and aggregate validation before committing a candidate head.
- Android clips each example's output gradient and can add Gaussian noise. Its [calibration](android/app/src/main/java/com/fgt/galleryfl/data/ml/DPNoiseInjector.kt) assumes replacing one example in a fixed-size selected batch, with selection/count treated as public; participation and local metrics are not protected.

## Stage 1 baseline

The [recorded evaluation](results/artifact_evaluation.json) of the shipped head on
the 4,952-row cache gives **34.07% accuracy / 0.3055 macro F1**.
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

## Controlled BOFL results

[CSV](results/bofl_ablation_metrics.csv) / [full trace](results/bofl_trace.json).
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
- **A filter that rejects too much.** BOFL rejects **20/26 attacks (76.9% attack-rejection rate, TPR)** and **45/70 honest updates (64.3% false-rejection rate, FPR)**. Its macro F1 is **0.2421**, versus **0.2525** for naive.
- **The cause remains open.** Losing useful honest updates is one possible explanation, not an established minority-class starvation effect. BOFL changes buffering, weighting, clipping adaptation and admission together, so this is not an isolated gate ablation.

![Validation loss, test macro F1 and aggregation gap.](docs/assets/bofl_convergence_and_crossterm.svg)
*One seed-2026 run, not a multi-seed average. Curves share a processed-arrival axis; baselines make 96 server updates, BOFL 24.*

![Honest/attack admission counts, rejection rates and staleness weights.](docs/assets/bofl_gate_diagnostics.svg)
*Read attack rejection alongside honest rejection: blocking attacks is not enough if useful updates are also lost.*

The reused cache has incomplete source-image/group/preprocessing provenance and
prior model-selection use. Row splits do not establish subject independence.
Stage 1 and Stage 2 use different models and evaluation splits; their scores are not directly comparable.

## Recorded checks and remaining gaps

The [verification record](results/verification.json) covers Python/API checks,
real TFLite inference and Kotlin/JVM math/codec checks. These are **recorded results**,
not checks freshly rerun for this documentation review.
The [learning-loop GIF](docs/assets/learning-flow.gif) is a conceptual illustration, not an app recording.

I also tried the MVP on friends' phones. Those informal trials are not a formal
device or privacy evaluation of the current source.

Current Android APK/build and device acceptance remain unverified: permissions,
migrations, copy/Undo and real two-phone behavior need the [manual checklist](docs/SRS.md#9-verification-status-and-remaining-acceptance-checks).
The checked-in Windows ZIP predates the source upgrade and has not been rebuilt or validated against it.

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
3. **Which mechanism changes utility?** Hold the other mechanisms fixed while varying buffering, staleness weights, clipping adaptation and admission. Repeat across seeds; report per-class outcomes before attributing the F1 gap to the gate.
4. **Would better-matched features help?** Re-extract consented/licensed, grouped image splits with single normalization and retrain a matching head first. Only then compare classifier-only adapters with final-block adaptation, without replacing the deployed legacy bundle.

## AI assistance

AI tools helped code the project and Android app, and assisted with some design
ideas and suggestions. I directed the work, made the final decisions, and ran
the experiments and informal phone trials.

## License

[MIT](LICENSE) covers project source, not third-party models, images or dependencies.
Preserve [image attribution](tests/fixtures/smoke_images.json), bundled notices and
[model/data provenance limits](docs/SRS.md#12-licensing-and-third-party-materials).
