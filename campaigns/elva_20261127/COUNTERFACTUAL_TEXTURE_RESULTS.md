# TRAIN-only texture diagnostic — 1 December 2026

Completed, independently recomputed as a diagnostic; **not approval for protected training**.

Same12preserved Stage3A TRAIN patients, frozen original W0, no optimizer, no validation/test pixels. Same-image annotated uterine-wall texture donors selected by fixed context MAE without model scores, full wall-only donor/context requirements, three-pixel myoma clearance, no target overlap. Lesion plus three equal-area sham edits are energy-matched at doses.25/.5/1. No eligible complete four-role bundle means retained exclusion, not relaxed rules.

Eight patients004/005/006/007/012/013/017/018 yielded96edits. Four003/010/020/021 were ineligible. Independent auditor re-ran112full-model forwards, exactly recovered bottleneck features/contrasts, donor pixels/outside masks/RMS and unchanged model/BN. Original Stage3A160file hashes and original W0 retained. AUDIT SHA cfd30906f77777b5e019a7f67ca842cbbb306ad851da18d7c2470a8337f92f68.

| Dose | Positive raw contrast | Median raw | Median normalized |
|---|---:|---:|---:|
| .25 | 4/8 | -.0000033473 | -.0000236253 |
| .5 | 5/8 | +.0000080104 | +.0000267467 |
| 1 | 6/8 | +.0000840298 | +.0004109704 |

These are lesion-minus-sham sensitivity contrasts, NOT Dice or clinical accuracy. Low-dose median remains negative; selection excludes one-third of cases; anatomy/boundaries and “healthy tissue” are unverified. A high-dose positive contrast alone cannot authorize Kuba Step4. This is reused exploratory TRAIN evidence, not independent causal validation. Old method comparison is restricted to the same8patients; absolute perturbation energy differs between methods, so this is not a rigorously equal-dose editor ranking. Original12-case Stage3Bnegative findings remain unchanged.

Local dashboard: `run_outputs/counterfactual_texture_v1/dashboard.html`, all8panels +4excluded cases. Numeric-only own-private W&B: [ae586323c342](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/ae586323c342).24patient-dose/12disposition/48donor/9same-cohort rows,3curve rows read back. Immediate API summary was temporarily empty; failed receipt is retained, later readback-only succeeded with no republishing. No medical image upload.

45diagnostic regressions and46presentation/primitive checks passed. Ordinary Dropout primitive has12real-loop tests but no production launch approval. Mandatory Dropout baseline takes precedence over optional paid MeanTeacher, while Cursor continues local MT integration under its file lease.
