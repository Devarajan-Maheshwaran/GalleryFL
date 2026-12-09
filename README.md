# GalleryFL

[![Stage 1: Android prototype](https://img.shields.io/badge/Stage_1-Android_prototype-526d82?style=flat-square)](#the-android-prototype)
[![Stage 2: cached-feature study](https://img.shields.io/badge/Stage_2-cached--feature_study-287c70?style=flat-square)](#the-separate-research-experiments)
[![License: MIT](https://img.shields.io/badge/Code_license-MIT-64748b?style=flat-square)](LICENSE)

**Can a photo organizer learn from corrections without uploading the photos?**

GalleryFL is an Android gallery prototype that suggests broad photo categories on the phone. A person can accept a suggestion, correct it or reject it. The app treats the person's correction as authoritative: a model suggestion by itself is not enough to organize or copy a photo.

Photo processing stays on the device. When synchronization is enabled, the app sends model updates and related metadata to a local coordinator—not the image files. This is a privacy-minded design, not a guarantee that model updates reveal no information. The project does not implement secure aggregation or demonstrate end-to-end privacy.

The work grew into two related but separate tracks:

- **Stage 1 — the app:** an Android gallery and Python coordinator for local classification, corrections, optional synchronization and guarded model updates.
- **Stage 2 — the research experiments:** controlled Python studies of how a coordinator handles noisy, delayed and manipulated model updates. These studies use cached image features; they do not run inside the Android app or on live phones.

For a short account of the research question and what the experiments found, read the [research brief](docs/RESEARCH_BRIEF.md). The detailed [research and implementation record](RESEARCH_RECORD.md) retains the full tables, figures, protocols and reproduction steps.

## The Android prototype

The app is intended to make model suggestions useful without taking control away from the person using the gallery.

1. It reads the photos that Android permissions allow it to access.
2. A model running on the phone suggests broad categories.
3. The person confirms, changes or rejects each suggestion.
4. Eligible corrections and selected confident predictions can be used for local training.
5. The app can optionally synchronize model updates with a coordinator.

**A correction wins over a prediction.** Only an explicitly confirmed category can trigger a physical category copy. The original photo is not rewritten. These are implemented behaviors, but the current source has not completed full Android build and device acceptance.

![GalleryFL app and coordinator architecture](docs/assets/architecture.svg)

*The Android app and coordinator form Stage 1. The separate low-rank benchmark described below is not connected to this app trainer.*

## The separate research experiments

The research asks two practical questions: can a coordinator avoid committing model updates that make a shared model worse, and can a federated-learning design cope with delayed or malicious updates without discarding too much honest work?

### Guarding the app's shared model

A 20-seed cached-feature experiment compared the server's candidate-update guard with an unguarded version. The guarded runs had fewer seeds with a negative test macro-F1 change (**8 of 20**, compared with **16 of 20** unguarded). However, the guard still had regressions, and the confidence interval for the guarded arm's own mean change includes zero. This is evidence about one controlled cached-feature setup—not proof that the guard will protect personal photo collections or every update.

### Testing buffered updates separately

A separate BOFL benchmark compared three ways of combining low-rank model updates. In its 20-seed study, the BOFL filter rejected **62.6% of attack-labelled updates**, but it also rejected **54.5% of honest updates**. BOFL had the lowest mean test macro-F1 of the three arms in that experiment. The honest-update rejection is a central limitation, not a detail to bury.

The two experiments have different designs and should not be merged into one result. The [research brief](docs/RESEARCH_BRIEF.md) gives their context; the [full record](RESEARCH_RECORD.md) contains the per-seed tables, confidence intervals, diagnostics and exact protocols.

## What this project does not establish

- It does not establish representative accuracy on people's private photo galleries.
- The cached-feature experiments are not live-phone federated-learning trials.
- Sending model updates instead of photos does not by itself provide a formal privacy guarantee. The current design does not include secure aggregation, and the documented privacy scope does not protect participation or all local metadata.
- BOFL's filter rejects many honest updates as well as attack-labelled ones; its current results do not establish that it is a useful production defence.
- The current Android source has not completed a verified APK build or the manual device-acceptance checklist. Earlier informal phone trials are not formal acceptance evidence.
- The checked-in Windows package predates the current source upgrade and has not been rebuilt against it.

These boundaries matter as much as the positive engineering results.

## Where to read next

- [Research brief](docs/RESEARCH_BRIEF.md) — project stages, questions, findings and limits.
- [Full research and implementation record](RESEARCH_RECORD.md) — detailed tables, diagrams, protocol, benchmark results and commands.
- [Engineering specification](docs/SRS.md) — Android behavior, coordinator contract, security/privacy boundaries, verification state and the Stage 2 study specification.
- [Guard experiment](RESEARCH_RECORD.md#guard-ablation-20-seeds---the-main-dependability-result) — paired comparison of guarded and unguarded updates.
- [BOFL benchmark results](RESEARCH_RECORD.md#controlled-bofl-results---federated-learning-benchmark) — separate low-rank experiment and its honest-update rejection problem.
- [Image attribution and model provenance](docs/SRS.md#12-licensing-and-third-party-materials).

## Setup and license

For the Python development environment and safe reproduction commands, see [Setup and safe reproduction](RESEARCH_RECORD.md#setup-and-safe-reproduction). Android build prerequisites and device checks are documented in the [engineering specification](docs/SRS.md#10-source-setup-and-reproduction).

Source code is MIT licensed. The license does not automatically cover third-party model weights, feature caches, images or dependencies; see the [licensing section](docs/SRS.md#12-licensing-and-third-party-materials).
