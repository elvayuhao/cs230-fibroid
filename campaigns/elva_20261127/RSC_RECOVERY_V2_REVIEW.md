# Recovery v2 — path-guard repair, not a blind retry

User authorization: Elva explicitly requested rerunning the cancelled training on2026-11-29. Same two unfinished arms and original budget; no completed-arm rerun.

## Diagnosed startup failure retained

Recoveryv1 app `ap-aSxu1Mjfuq08cNGbQpvNGm` stopped before data/model training with `Parent reference changed`. Its remote check compared a resolved child path with an unresolved parent. A local symlink-mount fixture reproduces that false containment rejection. All23bound parent files were rehashed through the Modal volume API after failure and remained identical. No training checkpoint was overwritten. The failed container was already gone, so its canonical mount path could not be inspected; v2 explicitly records both requested and canonical roots to establish this detail rather than assert it from inference.

v2 canonicalizes both paths, separately rejects escape and digest mismatch, and keeps all original SHA requirements. It tests a legitimate symlinked mount, a changed file, and a symlink escaping the root. The shared input volume is additionally mounted read-only. Parent preflight now occurs **inside** the reserved/try/finally scope, so a failure is recorded and conservatively settled. A repeated failure is not auto-retried.

## Scientific protocol is unchanged

Training source SHA remains `4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540`. New execution identity **rsc_recovery_v2**, own W&B group `elva_20261129_rsc_recovery_v2`, new output root only. Restart continuousRSC and3normal/6RSC/3normal from rawW0,12epochs each, equal291updates/epoch, fold0/seed0,204train/36val/60unopenedtest, frozenBN/trainableaffine, lr/wd1e-4, batch16, threshold.5. No changes to original model/loss/augmentation/optimizer. New CPU gate and every batch must match archived control; original exact config/environment/compute guards remain active.

This is a different-container extension of the cancelled parent, not a completed same-container five-arm pilot. Parent failure remains preserved, and old v1 anatomy/context comparison remains BLOCKED. New audit has a strictly bounded two-RSC routing path; it cannot redirect or mark the full parent audit as passed. Separate RECOVERY_AUDIT.json only after both arms and all recomputed metrics/provenance pass.

## Cost and code review

The failed startup was conservatively reconciled at its entire$3.666667ceiling, although the app lasted about8seconds and no invoice was available. Remote ledger now26.166667settled,0reserved,13.833333operatingremaining plus10buffer. Same original50additionalTOTAL; no reset or new authorization.

v2 reserves at most3.666667 from that SAME ledger, leaving10.166667operatingcapacity after reservation. OneA10G/CPU4/RAM16GiB,5400hardtimeout+300startup, retries0. Both local and remote checks reject duplicate identities/open reservations; immutable parent evidence is checked before local launch and again before remote training. Source archive, review and full regression JUnit are bound by SHA. This is an engineering review by the implementing assistant, not a third-party review.

Full test result is bound in `run_outputs/rsc_recovery_v2_review.json` and `rsc_recovery_v2_tests.xml`; do not approve before the suite exits with zero failures/errors/skips. No changes to Kuba/shared inputs or Git pushes. Monitor only this new execution after launch, then deliver evidence and pause; no subsequent paid experiment in this recovery monitor.

Launch verification:220tests passed,44.77s,16priorwarnings; reviewSHA6be6709bfea8155e0444e30c1f09b1bc5708ea993e3d371d158680be67b88fb0. Newappap-32oO1PfEHuRu1e5VSFPtw7 recorded its actual parent root resolving from`/runs/...`to`/__modal/volumes/...`, and all23parenthashes passed. This supplies direct new-container evidence for the mount canonicalization issue. It does not establish training efficacy; CPUgate/W0/training and post-run audits remain required.
