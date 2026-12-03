# Native resource smoke v2 — packaging repair review

This is a separate source inspection by the same assistant, not an independent
human or clinical review. Scientific scope and bounded compute are unchanged from
NATIVE_SMOKE_REVIEW.md. This review permits only a separately gated native resource
smoke; production12-epoch training still requires measured feasibility and another
review/identity/reservation.

## Observed failure, not a model result

V1 app `ap-UYbgSfogsWX13z4tvgt6l4` stopped at15:04:31PST,0tasks. Its launcher exited1
before any FunctionCall submission. Error: the changing
`run_outputs/native_smoke_v1_launch.json` was modified during image packaging.
No v1 output directory, GPU FunctionCall or budget reservation was observed.
Original v1 source, launch/log, source archive and review remain unchanged;
`native_smoke_v1_failure.json` records the evidence.

Installed Modal SDK `get_entrypoint_mount` includes the entire top-level package
for a package-defined function. The app lives under `campaigns`, which also holds
large/continuously changing experimental outputs. Official documentation confirms
the behavior and the scoped `include_source=False` option:

- https://modal.com/docs/guide/project-structure
- https://modal.com/docs/guide/modal-1-0-migration

The root cause is packaging scope, not MRI preprocessing, numerical instability,
GPU exhaustion or an observed user cancellation.

## Repair and separate review

- New identity `native_smoke_v2`, new app and output path. V1 is never relaunched.
- `include_source=False` is applied explicitly to **this App and Function only**.
  No global settings or security permissions are changed. The exact16reviewed
  Python files and the explicitly includedfibroidPythonpackage supply dependencies;
  changing launch records, `run_outputs`, MRI images and caches are excluded from
  code packaging. Tests inspect the App and Function declarations and the source
  allowlist, not merely a comment.
- `native_smoke_v2.py` reuses the unchanged tested native cache, sampling,
  augmentation, profile, memory/workload accounting and original-W0 helpers.
  A new worker orchestrates the same240allowlisted TRAIN/validation cases and
  eight updates/view. Test pixels remain unopened. Both views still start rawW0;
  smoke weights are not production initialization. No Dice claim or medical image
  upload is part of this resource call.
- The v2 review adapter preserves every original source/resource/science guard,
  checks the additional v2 sources and explicitly requires `include_source:false`
  and the preserved failure hash. The new launcher checks prior failure, fresh
  terminal app list, same ledger, own identity, passing tests, immutable archive,
  predecessor audit/publication and no duplicate output, then submits once using
  detached`.spawn()`. No broad retry loop or new full-training job.
- One A10G, CPU4/RAM16GiB maxima,1800seconds+300startup, retries0 and onecontainer;
  full reservation remains USD1.666667. Internal deadline terminates only its own
  subprocess; all partial results/checkpoints and failures remain preserved.

## Budget treatment and verification

Even though no v1 GPU function was submitted, a separate one-time **conservative
USD1.666667 allocation** covers possible build/startup overhead, rather than
assuming a zero provider invoice. The settlement helper requires stopped0-task
apps, no v1 submission/output/reservation, an unchanged existing ledger and a fresh
read before upload; it appends history, never resets it, and verifies exact readback.
Its receipt must be inspected before v2. Expected settled total43.50; a v2 reservation
would leave44.833333operating capacity plus10buffer under the SAME100total cap.
These are conservative budget figures, not a billing statement.

The45focused pipeline/launch/repair tests passed. A fresh full-suite JUnit, source
inventory and exact hashes are required in the eventual v2 review JSON before
submission; source presence or this document alone does not launch/approve it.
Only cloud metadata will be retrieved while the laptop has~6GiB free, preserving
at least5GiB. The original counterfactual validity gate, failed/cancelled studies,
Kuba's code/W&B and shared input volume remain untouched. No Git push.
