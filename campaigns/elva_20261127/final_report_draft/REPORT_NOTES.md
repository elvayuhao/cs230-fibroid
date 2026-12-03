# Final report working draft — 30 November 2026

Target: https://www.overleaf.com/project/6b0e33fd75dd82c20f5ac7a7

This is a partial, evidence-backed draft, not a submission-ready report. The
authors must write/confirm the abstract, core interpretation, conclusion and
contributions. Blue review prompts intentionally remain. The course template
states that AI should assist, not generate the whole report; its AI Disclosure
section is preserved and made explicit.

## Author and format verification

- Existing Overleaf source displayed `Hao Yu`; the user uses Elva. Draft author:
  **Hao (Elva) Yu**. Shared baseline commit author: **Kuba Hashemian**.
- Do not invent university email addresses; authors should add them.
- Instructor template copied from `/Users/elvayu/Downloads/final_report_template 2/`.
  `neurips_2026.sty` is unchanged. No margin/font/spacing compression was added.
  Unused `nicefrac` import omitted because it is not installed locally.
- Local `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` succeeds.
  Main text and qualitative figure occupy pages 1–5; contributions/disclosure/
  references are page 6, appendix page 7. All seven rendered pages reviewed.
  Six bibliography entries are cited; no unresolved citations/references or
  overfull boxes in final log. The source and four-file ZIP are Overleaf-ready.

## Evidence used

- `../STATE.md`, `../COMPLETION_PLAN.md`: current versus historical stage status.
- `../../elva_20261116/STAGE2_RESULTS.md`: frozen-BN control/random/RSC.
- `../../elva_20261116/BN_RESULTS.md`: training-only normalization diagnostic.
- `../../elva_20261116/STAGE3B_RESULTS.md`: negative energy-matched edit diagnostic.
- `../RSC_RECOVERY_RESULTS.md`: schedule comparison, recovery caveat.
- `../LR_V2_RESULTS.md`, `../EFFICIENCY_RANDOM_RESULTS.md`: audited tables.
- `../PAIRED_INTERRUPTION_REPORT.md` and STATE: individually accepted anatomy/
  context/control arms, not an invented full-pilot completion.
- Unchanged `fibroid/data.py`, `losses.py`, `model.py`, `paired_augmentation.py`
  and `paired_continuation.py`: implementation details.
- `../run_outputs/fuas/figshare_metadata.json`: external dataset citation/license.
- Qualitative image copied unchanged from
  `../../elva_20261116/run_outputs/qualitative_review_20261123/input_reference_prediction_errors.png`.
  It shows fixed validation examples, not representative sampling or external tests.
- Primary sources checked: UMD v3 Figshare, U-Net arXiv1505.04597,
  RSC2007.02454, AdamW1711.05101, CF-Seg2506.16213. The FUAS dataset's unusual
  spelling "alation" is retained from its recorded metadata, not silently corrected.

## Deliberately not claimed

No successful counterfactual-guided training, verified healthy tissue, clinical
utility, external accuracy, five-fold result, or matched dropout/five-slice result
is invented. No team W&B data are cited as a research paper. The 60 outer-test
patients are excluded from current pilots; this is not a claim about all historic
team code paths. Native-detail training/audit was still pending at drafting.
Mean Teacher had only local implementation/tests. No new paid job or Git push was
performed to prepare this report. All active experiment source remains frozen.

## Simple next sequence

1. Finish and verify the already-running native-detail experiment.
2. Review all methods on the same dashboard patients/slices; authors write the
   interpretation and choose the final report focus.
3. Inspect saved external outputs and apply a fixed documented model to additional
   compatible images. Without reference masks, show qualitative outputs only.
4. Revisit counterfactual training only with a valid, separately reviewed editor
   and sham controls; do not bypass the negative diagnostic to finish a checklist.

## Overleaf upload verification

After the user explicitly held Chrome open, the four intended source files were
uploaded into the target project. The original minimal `main.tex` had already
been backed up as `overleaf_original_main.txt`; only that starter was replaced.
Overleaf's file tree showed all four files and its successful compiled preview
showed seven pages, both author names, numbered citations, and all six references.
No assignment submission, project sharing change, or public publication occurred.

The user resumed online editing during verification and shortened the abstract
to `Working draft`. Preserve those edits. The local source/ZIP is now an upload
snapshot, not an automatically authoritative copy of the live Overleaf document.
Do not overwrite the online source without reconciling its current contents.
