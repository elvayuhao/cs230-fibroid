# Supervisor data-helper review notes — scoped local preparation

Read-only review of your initial implementation while you retain the exclusive
write lease on mean_teacher_data.py, its tests and progress note. Do not edit
other modules or supervisor-owned tests. No cloud/W&B/Git/security changes.
Please resolve these findings before handoff, retaining each failed JUnit pass.

1. `assert_no_test_opens` accesses every row's `path`, but unused-image rows
   currently omit it. The successful full preflight will fail with KeyError.
   Supply canonical paths and actual before/after archive hashes for every
   unused-image access. Do not just weaken the proof with `get(..., '')`.
2. Production canonical-root checks compare `.resolve()` with `.resolve()`
   of the same object and cannot reject an alias/symlink. Compare each explicit
   approved absolute path (including parent inventory) with its strict resolved
   value; refuse wrong roots/symlink components before reading evidence.
3. `_safe_cache_path` checks `.is_symlink()` only after resolving, which loses
   the original symlink. Refuse symlinks even to another file within the root,
   and require the expected filename and a regular file. Validate safe IDs.
4. Preflight ALL240 allowed cache paths and integrity bindings before decoding
   the first patient's image/mask. Currently a missing/escaping later unused
   path is discovered only after51TRAIN+36validation loads. Bad path, missing
   file, invalid split or identity must fail before patient decode. Never open
   test paths; test exclusion must derive from verified allowlists and actual
   instrumented access, not a hardcoded zero alone.
5. `load_labeled_cases_strict` treats any role other than train as validation;
   reject invalid roles explicitly. Add actual-access instrumentation tests for
   BOTH file opens and NPZ member reads, not solely self-reported proof fields.
6. Constructing an architecture probe in `load_random_initialization` consumes
   caller Torch RNG. Preserve RNG around the probe; the saved accepted model
   is the only initialization used. Test the caller's RNG is unchanged.

Supervisor will own `tests/test_mean_teacher_data_supervisor.py`; read/run it,
do not edit it. Run your tests and these together with a unique JUnit output,
then stop for independent review. Fixtures remain synthetic only. Source fixes
must not relax production hashes, counts or canonical roots to get a pass.
