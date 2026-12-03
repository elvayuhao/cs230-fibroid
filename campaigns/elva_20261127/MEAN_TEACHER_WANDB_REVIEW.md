# Mean Teacher private W&B sink — local preparation only

Prepared 1 December 2026 while native_detail_v1 is still auditing. No new
W&B run, MRI upload, Modal function or budget reservation was made. This is
assistant source inspection and synthetic testing, not clinical review or a
complete production launch approval. Cursor owns the separate data helper.

`mean_teacher_wandb.py` is a new isolated, explicitly injected logger. Importing
it does not start a run. Production entrypoint, worker packaging, full artifact
auditor, resource bound and final launch review remain required.

## Upload boundaries and evidence

- Exact own entity/project/API endpoint, canonical own output root, two-arm
  identity, fixed protocol, accepted RANDOM initialization digest and disjoint
  51/153/36/60 IDs. Complete-arm re-publication is refused. No privacy settings
  are changed; the own project must be PRIVATE before run creation and again
  before every medical-image transfer.
- Saved run receipt must match config/owner/arm and resumes only that ID with
  `resume=must`. An ambiguous earlier initialization without a receipt refuses
  a new run. Setup failure closes the started run with error, retaining evidence.
- Before either phase creates images, validate all eight allowlisted metadata
  files, config/summary identity, complete contiguous validation-only best/final
  slice manifests, exact expected image paths, patient order, slice counts and
  Dice/TP/FP/FN arithmetic. No traversal, symlinks, nonfinite values, extra
  patients or missing final-phase coverage. These checks protect uploads;
  the future full artifact auditor must still verify actual pixels/checkpoints.
- Both best and final STUDENT all-slice tables are exported. Preserve the
  component-detection definition and small-voxel caution alongside numerical
  summaries. Explicitly label the records pending independent artifact audit,
  repeated validation, one fold/seed and extra Mean Teacher forward compute.
- Artifact upload uses an explicit eight-JSON allowlist, never arbitrary
  directory globs, checkpoints, credentials or extra local files.

## Validation and preserved failures

**109 focused tests passed**, zero failures/errors/skips,3.42seconds, covering
the37new sink tests plus72existing MeanTeacher core/runner/supervisor tests.
All SDK operations are mocked; no network or actual patient data was used.
The real tiny CPU train_arm test exercises optimizer updates, actual best/final
export formats, four montage images and complete lifecycle through this sink.
A second unlogged run has exactly equal student/teacher tensors and all stream
JSON despite the fake SDK consuming Python/NumPy/Torch RNG during logging.

The first pass had36passed/1failed due solely to the test expecting the nonexistent
`patient_dice_mean` name. Actual reports use `patient_dice`; the assertion was
corrected after inspecting real-loop output. Both reports are retained. During
source preparation, legitimate textual `caution`/`detection_rule` fields were
explicitly preserved; other nonnumeric/nonfinite metric values still fail.

- Helper SHA256: `5b505ec02643e4ecc702a9b16c35860fabb8f1beeaae589f6a15e951fbb83aaa`
- Tests SHA256: `9412204a87b4a6c8cab5bd383f3be618e31d338674e4f374e3d2306a59aa0f75`
- Passing JUnit: `run_outputs/mean_teacher_wandb_v2_tests.xml`
- JUnit SHA256: `fec26384963357bf580b5b49404d643837497dd2f9a1dde9d82d8a949e3d3fee`

All16 native execution files and original fibroid training digest were separately
rechecked unchanged. Same100USD cap; no additional job until native completes,
stops, settles and passes its independent artifact/checkpoint acceptance.
