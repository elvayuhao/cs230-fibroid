# Stage 2 execution note — RSC5 frozen-BN pilot (implement/test only)

**Status:** implemented + full local suite green incl. real `train_arm` E2E harness; **NOT launched** (awaiting independent review).  
**Date:** 2026-11-16  
**Plan:** [STAGE2_PLAN.md](STAGE2_PLAN.md) (supersedes provisional Stage-2 normalization policy)  
**Prompts:** [STAGE2_PROMPT.md](STAGE2_PROMPT.md)  
**Review log (supervising):** [STAGE2_REVIEW.md](STAGE2_REVIEW.md)  
**Prior Stage-1 audit:** [BN_RESULTS.md](BN_RESULTS.md); verified comparison under `run_outputs/.../bn_recalibration_v1/bn_recalibration_v1/verified_bn_comparison.json`

## Adaptation label

**channel_RSC_inspired_binary_segmentation_adaptation** — not an exact Huang et al. / DeLightCMU RSC reproduction. Uses signed correct-class dense logit score, per-example channel masks, floor(0.5·B) random batch gate (not the official probability-drop gate), frozen W0 BN running buffers with trainable affine.

## New modules (legacy train.py / completed pilots unchanged)

| File | Role |
|---|---|
| `fibroid/rsc_suppress.py` | Arms `control→none` / `random5` / `rsc5`; shared gate; mask stream resume validation |
| `fibroid/frozen_bn.py` | BN eval-only enforce; assert-before-repair; resume reject on mismatch |
| `fibroid/train_rsc5.py` | Dedicated trainer: W0-eligible best, stream digests, best+final diagnostics; W&B init try/except/finally + resume fail-closed |
| `fibroid/modal_rsc5.py` | Sequential A10G launcher; continuation ledger guards |
| `tests/test_rsc5.py` | Synthetic + regression guards for the six review blockers |
| `tests/test_rsc5_train_arm_integration.py` | Real `train_arm` E2E harness (TinyUNet + synthetic cache) |

## Review blockers addressed

1. CLI/identity arms `control|random5|rsc5`; suppressor mode maps `control→none`.
2. `FrozenBN.enforce` only sets BN eval (no `copy_` repair); assert before repair; never restore between forward/backward; resume rejects mismatch.
3. Scorer `finally` restores exact module flags; finite logits/scores/grads before topk; preserves existing parameter `.grad`; full mask definition/ratio/gate on resume.
4. Per-epoch ordered augmented input/target digests + shared gate hashes in checkpoints/`stream_parity.json`; `init_wandb_preserving_rng` restores RNG even if init throws; fallback status recorded.
5. Best **and** final patient metrics, predicted+GT foreground fractions, finite checks, BN audits, identical patient IDs, same-patient overlay IDs.
6. Metrics/checkpoints before optional W&B; `run.finish` errors swallowed after persist.
7. Resume fail-closed on missing `stream_digests`/`gate_hashes` and inconsistent `best.pt` epoch/dice vs `last.pt`.

## Local test evidence

```sh
.conda-env/bin/python -m pytest tests/test_rsc5_train_arm_integration.py -v --tb=short
.conda-env/bin/python -m pytest tests/ -q --tb=line
```

Result: **10/10** integration passed; **57 passed** full suite. No GPU launch.

## Budget (unchanged caps; continuation)

- Conservative ledger charge now: **$8.333333**
- Remaining operating: **$31.666667** (+ $10 buffer)
- This job worst-case reserve: 5700s × $2/h = **$3.166667**
- After settle (conservative): ≈ **$28.500000**

## Proposed launch command (DO NOT RUN until reviewed)

```sh
DIRTY=$(.conda-env/bin/python -c "from fibroid.experiment import dirty_diff_hash; print(dirty_diff_hash())")
echo "dirty_hash=$DIRTY"
.conda-env/bin/modal app list
.conda-env/bin/modal run --detach -m fibroid.modal_rsc5::rsc5_pilot \
  --source-commit 5fa7f8f888c9cc51bee53bf05db074dfe2749a4e \
  --dirty-hash "$DIRTY"
```

Output root (refuse if exists): `/runs/elva_campaign_20261116/rsc5_frozenbn_v1`  
W&B group: `elva_20261116_rsc5_frozenbn_v1`

## Explicit non-actions

- No Modal / paid GPU launch.
- No Stage 3.
- No git push.
- No edits to completed Stage-1 outputs, old pilot defaults, billing settings, or foreign repos/W&B.
