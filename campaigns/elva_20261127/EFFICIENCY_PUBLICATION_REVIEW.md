# Prepared numerical publication — not executed yet

`publish_efficiency.py` is a new, isolated post-audit helper. It does not change any of the six active launch-bound files or `fibroid` source, does not allocate compute, and has not been run against W&B. It is intended only after all four arms are complete, fully retrieved and accepted by the separately reviewed `audit_efficiency_v2.py`.

The acceptance gate requires complete root/arm markers, no recorded failure, the exact four label budgets (21/51/102/204 patients), final-epoch primary endpoint, zero test-pixel exposure, the exact initialization-reference and auditor-amendment hashes, shared initialization and all 36 validation identities. It cross-checks audited arm completion, patient-mean Dice and each subset's small-voxel cutoff. It refuses missing, changed, partial or nonfinite evidence.

Publication writes a single exclusive intent record before any W&B initialization and uses a deterministic run ID with `resume='never'`. A failed or interrupted attempt must be inspected rather than blindly rerun. Only `elvayu-stanford-university/umd-fibroid` is used. Outputs are numerical: 8 best/final metric rows, 288 paired-patient rows, 6 subset-minus-100% Dice differences with exploratory patient-bootstrap intervals, and 13 learning-curve steps plus the table payload. The image is a chart, not an MRI; no new medical images are uploaded by this helper. The training runs and local dashboard separately contain the qualitative evidence.

The chart jointly shows Dice, component recall, false positives and predicted foreground. Small-proxy recall and its cutoff/denominator are in the table, not presented as an identical subgroup across budgets. Equal optimizer updates mean different repetition rates per patient. Final epoch12 is primary; selected-best is secondary. The comparison establishes neither counterfactual/RSC efficacy nor clinical utility or generalization. Bootstrap intervals do not adjust for checkpoint/method selection or training-seed variance.

Thirty-nine focused tests passed, including the reference and completion-gate tests, a complete synthetic fake-client publication, exact row counts, allowed destination, no MRI artifact upload, refusal of nonfinite/changed/partial data and duplicate publication locking. No real publication was triggered by the test. Source inspection and tests are by the same assistant, not an independent human reviewer. Full completed-artifact acceptance and live W&B readback are still required before reporting final research results.

- Helper SHA256: `d632ecb7635b4dd63aa56a1e2be89fa0bf520f1483b4920411be6db94a7745e2`
- Test source SHA256: `82de576bd10fad79110de23fbc56bc57da88930ffb4c98845c1b5205006dc216`
- JUnit evidence: `run_outputs/efficiency_publication_tests.xml`, SHA256 `44147d7ff05687d330a9d5e97924478a9bb3113f9cc6e3e07254ec901a80598b`
