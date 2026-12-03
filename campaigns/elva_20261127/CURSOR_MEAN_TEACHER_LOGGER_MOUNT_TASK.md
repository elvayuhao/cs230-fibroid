# Next Cursor task: wire the private logger to the verified own-volume mount

Local preparation only; no launch/network/real patient pixels. Begin only after
Main explicitly accepts and releases the preceding control-guard lease.
The active native-detail app and its 16 files/fibroid sources remain frozen.

## Exact edit lease

1. `campaigns/elva_20261127/mean_teacher_wandb.py`
2. `tests/test_mean_teacher_wandb.py`
3. NEW `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_LOGGER_MOUNT_PROGRESS.md`

Only unique ignored JUnit reports in campaign `run_outputs/` are additionally
allowed. No `/tmp` stamp files. All other code, STATE, dashboard, task/review
notes and supervisor tests are read-only. No Git operation, security setting
change, Modal call, real W&B run or paid job.

## Concrete production integration issue

Read the logger, mount helper/tests, private logger review and production plan.
Current `validate_config` insists the logical `/runs/.../results/arm` path
equals its strict resolution. The actual provider mount resolves through
`/__modal/volumes/vo-8YwJhQf3TIVnwSXuB37IAH` for Elva's own output volume.
This is already evidence-bound by the native-detail review SHA
`87b5dcdaa49f5f0ec05178b07a5a0dfe2bf5b1a332e526732dda1a67847b4574`
and its exact `canonical_cache` field in
`run_outputs/remote/native_detail_v1/review.json`; verify that read-only before
using the value. Do not infer an approved canonical root from an arbitrary
caller input or accept arbitrary provider-volume IDs.

Wire a fixed, separately declared own logical-to-canonical mapping into the
logger. Both arm identities remain exactly
`elva_campaign_20261127/mean_teacher_v1/results/{supervised_control,mean_teacher}`.
Accept the exact logical arm path or its exact approved canonical equivalent,
not another alias. Verify the `/runs` root mapping using the existing
`verify_reviewed_mount_roots` helper. All descendants below the approved root
(campaign/execution/results/arm) must be directories and must not be symlinks,
even if an alias resolves inside the same volume. No caller-supplied bypass,
mutable global override in production, broad `resolve()` acceptance, or loss of
path traversal/ownership/hash/privacy guards.

Validate the root, output identity and all config guards before private-project
queries, W&B initialization or receipt writes. Store the verified canonical
output in the sink and use it consistently for receipts, exports and finish
checks; do not accidentally reject the canonical path later. Preserve the
arm-specific consistency0/1 fix and every other scientific/logging behavior.
Existing pure test fixtures may replace fixed roots through monkeypatching,
but production must expose no such test bypass.

## Required tests and handoff

Use temporary synthetic directories with an actual logical-root symlink to a
fixed approved canonical directory. Mock every SDK call. Test both requested
forms and both arms; wrong logical path, wrong volume, alias-to-valid-arm,
intermediate child symlink, missing/mismatched roots, other execution and
traversal must fail before any query/init/write. Exercise actual mocked sink
creation and best/final finish exports through the allowed mount, not merely a
resolver unit test. Existing privacy drift, RNG parity, full output inventory,
failure/duplicate-init and all preparation regressions must still pass.

Do not change the runner, data loader or generic mount helper. This narrow
integration does not approve the future worker's shared-input mount; that
requires its own verified identity and immutable production review. Record
exact source/test hashes and remaining gates, then hand back for independent
review. Do not claim the native cloud audit is complete.
