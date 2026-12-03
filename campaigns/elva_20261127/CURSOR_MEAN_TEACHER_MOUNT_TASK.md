# Cursor next local task — approved-mount contract, no launch

Supervisor independently ran six MeanTeacher/data/logger suites: **141 passed**,
0 failures/errors/skips (`mean_teacher_post_data_independent_tests.xml`). Data
helper handoff accepted as synthetic preparation, not production readiness.
The preceding three-file lease is released; do not edit it during this task.

One production integration issue remains: Modal's legitimate `/runs` mount
resolves through `/__modal/volumes/...`. The current data entry rejects every
symlink/root alias, including a provider mount. Evidence is in
`RSC_RECOVERY_V2_REVIEW.md` and STATE. Do NOT weaken child-path/content guards or
return to comparing two untrusted `.resolve()` values.

Exclusively create these THREE NEW files, only in this own checkout:

1. `campaigns/elva_20261127/mean_teacher_mount_contract.py`
2. `tests/test_mean_teacher_mount_contract.py`
3. `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_MOUNT_PROGRESS.md`

Implement a pure local resolver for a **review-bound** requested mount root,
approved exact canonical root, and safe relative child path. The caller's
requested root must equal the reviewed logical root; its strict resolution
must equal the independently supplied reviewed canonical root. Reject wrong
targets, arbitrary aliases, relative/parent traversal, missing/nonregular
files, child symlinks (including within-root aliases), and escaped paths.
Record requested/canonical roots and verified child identity without writes.
Never infer an approved canonical root from the same untrusted input being
checked. Canonical mapping must eventually be inside the immutable reviewed
production manifest; this pure helper alone is NOT production integration.

Use synthetic tmp fixtures only. Tests must accept an explicitly reviewed
mount symlink while rejecting unapproved mount aliases/targets and child
symlinks. No real patient decode, no Modal/W&B/network, no train, no model
changes, no security/settings changes, no Git, no existing files touched.
Use `.conda-env/bin/python`; unique ignored JUnit output; do not overwrite
earlier test reports. Stop with a handoff for independent review.

Keep native_detail_v1 frozen and running. No paid launch or acceptance marker.
