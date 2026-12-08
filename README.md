# Uterine Fibroid MRI Segmentation

**Stanford CS230 course project · Hao (Elva) Yu and Kuba Hashemian**

Controlled PyTorch experiments on sagittal T2-weighted MRI, investigating whether feature suppression and counterfactual-guided channel protection can improve fibroid segmentation. The focus is on testing the proposed mechanism against meaningful controls, including when the results do not support an improvement.

This public repository contains Elva's extensions to [Kuba's U-Net baseline](https://github.com/thecodingkuba/CS230). His original [baseline commit](https://github.com/thecodingkuba/CS230/commit/5fa7f8f888c9cc51bee53bf05db074dfe2749a4e), commit history, and [MIT license](LICENSE) are preserved.

## Start here

- **[Research report source](campaigns/elva_20261127/final_report_current_20261203/main.tex):** methods, results, limitations, contributions, and AI disclosure. This is a draft with a 4 December 2026 experiment cutoff.
- **[Experiment map](campaigns/elva_20261127/STATE.md):** completed comparisons and outstanding work.
- **[Counterfactual mechanism and controls](campaigns/elva_20261127/step45_science.py):** the exploratory protected-channel study.
- **[Core model and training code](fibroid/):** U-Net, data processing, metrics, and training entry points.

## Contributions

Kuba's baseline provides the U-Net pipeline, one-, three-, and five-slice inputs, initial regularization variants, and the original data, loss, metric, and training implementations.

Elva's extensions cover:

- Bottleneck suppression and RSC-inspired comparisons with matched random-suppression and normalization controls.
- TRAIN-only lesion edits, sham edits, feature-sensitivity diagnostics, and exploratory counterfactual-, sham-, and random-protected channel selection.
- Controlled learning-rate, sampling, label-budget, and native-detail comparisons.
- Patient-level evaluation, component recall and false-positive analysis, paired augmentation checks, experiment logging, dashboards, and artifact/provenance audits.

Development used Cursor and ChatGPT/Codex assistance for implementation, debugging, experiment infrastructure, and documentation. The report records this assistance and distinguishes the inherited baseline from subsequent extensions.

## Data and evaluation

- **Dataset:** UMD v3, 300 patient studies; the audited cache contains 6,845 sagittal T2 MRI slices.
- **Task:** binary myoma segmentation, using label 3 of the original annotations.
- **Current continuation split:** 204 training and 36 validation patients. Sixty outer-test patients are excluded from these continuation experiments.
- **Primary overlap metric:** mean patient-volume Dice. Secondary diagnostics include reference-component recall, a TRAIN-derived small-component proxy, and false-positive components per patient.
- **Controls:** matched starting checkpoints, patient partitions, augmented input streams, optimization budgets, and explicit BatchNorm policies where specified.

Historical team test scores had already been viewed, so the outer-test group cannot be described as a pristine independent final test for later development. Some mask headers also lack reliable geometry; physical-size and anatomical-alignment claims are limited.

## Findings

### Completed suppression comparison

The following results belong to one matched frozen-BatchNorm, 5% bottleneck-suppression comparison. Best-checkpoint selection includes the starting checkpoint; final refers to the end of 12 continuation epochs.

| Condition | Best patient Dice | Final patient Dice |
| --- | ---: | ---: |
| Matched control | 0.53246 | 0.49551 |
| Random suppression | 0.52882 | 0.48295 |
| RSC-inspired suppression | 0.52294 | 0.49072 |

Neither suppression condition outperformed its matched control on Dice. [Methods and results](campaigns/elva_20261127/final_report_current_20261203/main.tex)

### Counterfactual guidance and other diagnostics

- **Edit validity:** the energy-matched lesion-versus-sham diagnostic did not demonstrate the intended positive median lesion-specific feature response. Edited regions are not verified healthy tissue. [Texture diagnostic](campaigns/elva_20261127/COUNTERFACTUAL_TEXTURE_RESULTS.md)
- **Protected-channel training:** the public snapshot contains provisional continuous and scheduled comparisons. Scheduled counterfactual protection reached final Dice 0.502728 versus 0.501388 for scheduled ordinary RSC, but the remaining schedules and complete study audit were pending at the cutoff. These point estimates do not establish a benefit. [Provisional results](campaigns/elva_20261127/final_report_current_20261203/audited_update.tex)
- **Learning rate and native detail:** individual metrics moved in different directions, and exploratory paired Dice intervals included zero. [Learning-rate results](campaigns/elva_20261127/LR_V2_RESULTS.md) · [Native-detail results](campaigns/elva_20261127/NATIVE_DETAIL_RESULTS.md)

These are exploratory, single-fold/seed results with repeated use of the same validation patients. Ordinary all-ReLU elementwise Dropout had no full-training efficacy result in this snapshot; it is distinct from the inherited channel-dropout implementation.

The project concerns benign-fibroid segmentation. It does not establish cancer diagnosis, clinical sensitivity, external generalization, or a validated causal intervention.

## Repository guide

| Location | Contents |
| --- | --- |
| [`fibroid/model.py`](fibroid/model.py) | U-Net and baseline regularization variants |
| [`fibroid/rsc_suppress.py`](fibroid/rsc_suppress.py) | RSC-inspired bottleneck suppression |
| [`fibroid/qc_edits.py`](fibroid/qc_edits.py) and [`fibroid/qc_features.py`](fibroid/qc_features.py) | Counterfactual edit and feature diagnostics |
| [`campaigns/elva_20261127/`](campaigns/elva_20261127/) | Controlled studies, result notes, dashboards, and audit tools |
| [`tests/`](tests/) | Regression and artifact-validation tests |

## Getting started

Clone the public repository:

```bash
git clone --branch elva/cs230-uterine-fibroid https://github.com/elvayuhao/cs230-fibroid.git
cd cs230-fibroid
```

For the local preprocessing and baseline-training entry points, install Python, PyTorch, NumPy, SciPy, and Pillow in a separate environment. This is a minimal starting environment, not the archived, pinned experiment environment.

```bash
python -m pip install torch numpy scipy pillow
python -m fibroid.prepare --help
python -m fibroid.train --help
```

Training requires a separately obtained UMD dataset and a prepared cache. The default raw-data location is `data/umd/UMD`; preprocessing writes `data/umd/cache256`. See [`prepare.py`](fibroid/prepare.py) and [`train.py`](fibroid/train.py) for options.

Reproducing the reported continuation comparisons additionally requires the original UMD-trained starting checkpoint, exact splits, and archived experiment artifacts. MRI images, checkpoints, caches, credentials, private runtime evidence, compiled reports, and report figure binaries are not bundled. The report source therefore does not compile to the illustrated report from a bare clone alone. Artifact-dependent tests require their corresponding evidence; a full-suite pass is not promised for a bare clone.

Cloud launchers are retained as experiment records and are not part of this quick start.

## Snapshot and attribution

Results above reflect the public experiment snapshot dated **4 December 2026**. This presentation update does not imply that pending experiments have finished. See the [historical execution snapshot](https://github.com/elvayuhao/cs230-fibroid/blob/584318c867c961580bd738f2f969239a3209aacb/README.md) for the detailed status at that cutoff.

Code is distributed under the preserved [MIT license](LICENSE). Dataset licensing and references are documented in the research report.
