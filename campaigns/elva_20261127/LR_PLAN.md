# LR diagnostic v1 — prespecified continuation

Authority: user said “那你继续做，继续train这个” on 2026-11-29, after the recovery closeout. This authorizes the next bounded experiment, not a new budget or a replay of an old job. Same $50 additional total, $40 operating + $10 buffer. No Kuba writes, Git pushes, shared input changes, or test pixels.

Question: Does reducing the continuation learning rate reduce the validation degradation seen at epoch 12? This is a diagnostic hypothesis, not an established cause or novel method claim.

Two new controls run sequentially in one A10G container: `lr1e4` at 1e-4 and `lr3e5` at 3e-5, each 12 epochs × 291 updates, batch16. Same raw W0 and fresh AdamW, wd1e-4, fold0/seed0, 204train/36validation/60unopenedtest, single input slice, slice-uniform sampling, fixed augmentation, frozen W0 BN buffers/trainable affine, Dice+BCE, threshold.5. No RSC, extra augmentation or auxiliary task. Final epoch 12 is primary; W0-eligible validation-best is secondary.

Reuse unmodified `fibroid.paired_continuation.train_arm`. Dedicated wrapper validates only LR and descriptive metadata differ from archived control. No training monkeypatch/default edits. All12 training streams must match the archived reference before training; actual saved streams must match after each arm before starting the next. Actual two-arm agreement is also verified. Existing legacy reference guard remains unchanged and is not used to misrepresent an LR-altered arm as identical configuration.

Source, immutable W0, exact reference hashes, pinned CPU/GPU flags, disjoint splits, cache hashes, completed equal updates, frozen BN, finite tensors/metrics, best/final probability arrays, all validation-slice montages and optimizer/RNG provenance must pass independent audit. Parent cancellation and blocked older comparisons remain unchanged.

W&B: own entity/project only, group `elva_20261129_lr_diagnostic_v1`, two clearly named arms, numerical curves and complete validation image tables; no public image hosting. Separate local dashboard tab and later audit summary. Report Dice, component recall, small-voxel-proxy recall, FP/patient, predicted foreground and paired patient deltas, both final and best. No claims from recall alone or single selected examples. Repeated validation use and one seed/fold prevent generalization claims.

Execution: one detached Modal app, A10G, CPU4/RAM16GiB maxima, timeout5400 + startup300, retries0, no duplicate identity, no automatic retry. Reserve at most $3.666667 from the existing remote ledger before training. At planning time $29.833333 conservatively settled, $0 reserved, $10.166667 operating capacity. Expected post-reservation capacity $6.50 plus untouched $10 buffer. These are conservative ceilings, not an invoice. Public pricing checked Nov29: A10 .000306/s + CPU4 × .0000131/s + RAM16 × .00000222/s = ~$1.418112/h; reserve at $2/h plus $.50 overhead. Current account billing UI not accessible; authenticated Modal reads and previous successful execution verified, but do not claim a checked credit balance. Payment/account errors must stop without retry or cap changes.

After this pilot: audit before interpreting, publish accepted evidence, then propose next step. No later GPU launch by the monitor. Preserve failures and checkpoints; stop rather than retry blindly.
