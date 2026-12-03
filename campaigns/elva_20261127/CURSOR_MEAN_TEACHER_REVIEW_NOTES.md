# Supervisor review of in-progress runner — NOT acceptance

Read-only review while Cursor owns implementation. Recheck against the final
file before editing: Cursor may already fix some findings. No paid launch.

Preserve the first failed `run_outputs/mean_teacher_runner_tests.xml` (56 tests,
one failure). Every subsequent test pass must use a NEW unique JUnit filename,
such as `mean_teacher_runner_v2_tests.xml`; do not overwrite retained evidence.

1. **Resume refusal must not mutate an existing completed/failed run.** Current
   `train_arm` sets `owned=True` for resume and checks `start_epoch > epochs`
   inside the writing exception handler. Resuming last.pt from a complete run
   therefore writes FAILED.json into that completed run. Reject completion,
   invalid epoch/update cursors, malformed states and missing prior artifacts
   BEFORE any output mutation, logging initialization or restoration. A valid
   resumed failure must preserve the original failure record; use unique
   per-attempt failure records instead of overwriting historical FAILED.json.
2. **Bind complete resume provenance**, not just last-epoch stream hashes:
   config.json, contiguous history/epoch reports, epoch_zero, current last and
   retained best checkpoint/epoch/dice, completed_updates==epoch*steps_per_epoch,
   next_epoch, model/teacher shape/dtype/finiteness, optimizer state/step counts,
   and RNG. Missing best/history must fail before training, not after writing
   later epochs. Resume from an older best checkpoint must not silently append
   over existing newer history. Reject ambiguous rewind; define last-only resume.
3. **Python RNG is omitted by existing capture_rng/isolated_rng.** Add a local
   wrapper without changing frozen modules. Save/restore Python plus Torch/NumPy
   and CUDA RNG; test a logger that consumes Python random too. Capture caller
   RNG before seeding/model construction and restore it on success and exception.
4. **Unlabeled provenance needs actual consumed views.** Record view_seed,
   student/teacher transformed-input hashes, common geometry hash, detached
   teacher-probability hash, weight and diagnostics, not only raw batch hash.
   Do not assert raw and augmented input are the same. Bind array member access
   separately in the future production data auditor.
5. **Do not flag supervised control as teacher collapse.** The current control
   path still computes a positive ramp and applies collapse flags to all-zero
   default teacher diagnostics. Only emit teacher-related diagnostics when the
   teacher/unlabeled path actually ran. Compute-disclosure summary must reflect
   actual counted forwards, including zero-weight tests, rather than arm name.
6. **Validate all protocol config before output creation.** Examples include
   finite positive lr, nonnegative weight_decay, valid threshold/confidence/
   EMA/noise/ramp and initial model tensor schema. Avoid creating a partial
   output root just because a config key is missing outside the protected loop.
   Production-specific exact counts and initial tensor/source bindings still
   belong to a later separately reviewed wrapper, not synthetic-test evidence.

Required adversarial tests include complete-run resume and missing best/history
preserving every byte, malformed teacher or optimizer states and wrong update
counts rejected without output changes, unambiguous valid interruption/resume,
all-RNG restoration on failing logging, recorded transformed-view fingerprints,
and no fabricated control-collapse counts. Retain existing real-loop tests and
do not relax equality to hide a failure. Report unresolved production gates.
