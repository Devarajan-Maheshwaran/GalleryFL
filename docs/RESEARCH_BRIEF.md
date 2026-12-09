# GalleryFL — Research Brief

## The project

GalleryFL began as an Android photo-gallery prototype. It suggests broad categories for photos on the device and lets the person using the app accept, change or reject each suggestion. A person's correction takes precedence over the model. When synchronization is enabled, the app sends model updates and metadata to a local coordinator rather than uploading the image files.

This is a privacy-minded design, not a complete privacy guarantee. Model updates and metadata can still reveal information, and the current design does not implement secure aggregation.

## Two separate stages

**Stage 1 is the application.** It consists of the Android gallery, local image processing and training, and a Python coordinator that checks and stores shared model updates.

**Stage 2 is a separate set of research experiments.** These are Python simulations using cached image features. They examine how update guards and a low-rank federated-learning approach behave when client updates are noisy, delayed or manipulated. Stage 2 does not run inside the Android app, use live phones or update the deployed Android model.

## What did the experiments show?

### Guarding shared model updates

A 20-seed cached-feature comparison tested the server's candidate-update guard against an unguarded version. A negative test macro-F1 change occurred in 8 of 20 guarded runs and 16 of 20 unguarded runs. The guarded setup still regressed in some runs, and its own mean-change confidence interval included zero. This is a small, controlled result on a reused feature cache—not evidence that the guard protects arbitrary personal photo collections.

### The BOFL experiment

The separate BOFL benchmark explored buffering and filtering delayed or manipulated low-rank updates. Across its 20-seed study, it rejected 62.6% of attack-labelled updates but also rejected 54.5% of honest updates. BOFL had the lowest mean test macro-F1 of the three compared methods in this setup. The filter's high rejection of honest updates is a major limitation; blocking attacks alone is not enough.

These results come from different experimental designs. They should not be pooled or presented as one end-to-end evaluation of the Android app.

## What remains unverified?

- The feature-cache results do not establish accuracy on private, real-world photo galleries.
- BOFL was not run on phones or integrated into the Android trainer.
- Model-update sharing is not a formal end-to-end privacy guarantee. Secure aggregation is not implemented, and participation and some local metadata are outside the documented privacy protection.
- The BOFL filter's rejection of honest updates has not been resolved.
- The current Android source has not completed an APK build or the manual device-acceptance checklist. Earlier informal phone trials are not formal acceptance evidence.
- The checked-in Windows package predates the current source changes and has not been rebuilt and validated against them.

## Read more

- [Project overview](../README.md) — what the app does and how the two stages relate.
- [Full research and implementation record](../RESEARCH_RECORD.md) — detailed tables, figures, protocols, caveats and reproduction commands.
- [Engineering specification](SRS.md) — application behavior, coordinator and privacy boundaries, verification status and detailed BOFL methodology.
- [Guard experiment](../RESEARCH_RECORD.md#guard-ablation-20-seeds---the-main-dependability-result).
- [BOFL benchmark](../RESEARCH_RECORD.md#controlled-bofl-results---federated-learning-benchmark).
- [Licensing and third-party materials](SRS.md#12-licensing-and-third-party-materials).

The useful outcome so far is a prototype and a set of experiments that expose where its safeguards and assumptions need more work. The results do not yet establish a deployable private gallery-learning system.
