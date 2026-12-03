# Cursor next lease — private Dropout logger, local preparation only

Begin only after Main accepts the auditor handoff. Finish its progress note,
then keep all auditor/runner/primitive/components/MeanTeacher/fibroid read-only.
No network, Modal/W&B calls, real MRI decode, launch, installs, Git operations,
security changes, user-file deletion or edits outside this lease.

Exclusive NEW files:

1. campaigns/elva_20261127/dropout_wandb.py
2. tests/test_dropout_wandb.py
3. campaigns/elva_20261127/CURSOR_DROPOUT_LOGGER_PROGRESS.md

UniqueJUnit and freshcampaignbasetemp allowed. Main must not edit these files
while you work. Use .conda-env/bin/python; preserve failures and command exit
status. Every run needs its own report; do not reuse/delete previous basetemps.

## Read first

DROPOUT_AUDITOR_LOCAL_REVIEW.md, DROPOUT_RUNNER_LOCAL_REVIEW.md,
DROPOUT_RESOURCE_NOTES.md, dropout_runner.py NullSink/finish lifecycle,
audit_dropout.py (read-only), mean_teacher_wandb.py and its strict mount tests,
mean_teacher_mount_contract.py, mean_teacher_production_data.py,
fibroid/paired_continuation.py WandbSink and qualitative export format.

## Implement

Actual PrivateSink interface `(out,cfg)`, `log(row)`, `finish(out,summary,best,rows)`,
`fail()`, compatible with the frozen Dropout runner. Imports create no run or
network. Lazy real W&B only at explicit production instantiation; tests use a
recording fake client/API. No actual login, project change or upload in this task.

- Own entity elvayu-stanford-university, project umd-fibroid, same API base as
  frozen parent. Exact ordinary_dropout_v1/control|ordinary_dropout identity,
  fixed p0/.1 all-ReLU elementwise inversion, production protocol/rawW0/source/
  split identity. No synthetic-mode live upload, user-supplied destination,
  permissive arbitrary output root or foreign-root fallback.
- Strict known logical /runs -> canonical own volume vo-8YwJhQf3TIVnwSXuB37IAH.
  Own output elva_campaign_20261127/ordinary_dropout_v1/results/<arm>. Verify all
  descendant directories/no symlinks and coherent constants on init AND finish.
  Reuse the read-only reviewed mount helper; never infer approved canonical from
  arbitrary caller input. Tests may monkeypatch coherent root constants only.
- Verify own W&B project access PRIVATE before run creation and immediately
  before any MRI Image/Table construction/upload. No changing privacy settings.
  Fake failure tests prove zero image/network calls before privacy/path checks.
- Live numerical epoch curves explicitly marked pending independent artifact
  acceptance. Do not create comparison/acceptance publication. Full validation
  image tables for BOTH best/final, complete contiguous all824slices/36patients,
  input/GT/prediction/error montages. Never test/TRAIN/external images. Validate
  saved manifests, safe unique expected image paths, split/config and metrics,
  supplied best/report rows BEFORE any upload. Correct phase/patient/slice/count
  identities. Private original/reduced/native/other panes remain separate.
- Summary includes final primary/best secondary, component/small proxy cutoff/
  FP/foreground, no clinical/generalization claims; fixed ordinary regularizer
  baseline is NOT strictly matched bottleneck channel-ranking vs RSC.
- Correct runner lifecycle: TRAINING_COMPLETE exists before sink.finish,
  COMPLETE is written afterward. Refuse already-complete/duplicate publication;
  preserve failure/partial receipt and fail-run status without blind retries or
  duplicate init. Do not overwrite existing foreign wandb.json or receipts.
- Capture local provenance/own run URL and deliberate pending-audit status.
  Runtime includes upload; no claim of no-network when real sink injected.
  No acceptance, ledger, launcher or campaign state mutation in this module.

## Tests and handoff

Use actual tiny runner output when possible with local fake-client fixture mode
limited to tests (monkeypatch production constants coherently, no bypass API).
Cover both full phases/row images/numeric history, invalid/private-changed
project, destination/arm/protocol/W0/source/split drift, logical/canonical aliases
and changed mapping atfinish, symlink/traversal, duplicate/missing/slice/order
or phase corruption, missing/nonfinite metrics, incompleteepochs/updates,
alreadyCOMPLETE/duplicate receipt, failure handling and zero external calls.
Preserve strict production36/824 guards in source; tiny tests monkeypatch only
explicit production constants or construct824small synthetic images as needed.

Run new tests and existing allDropout suites with uniqueJUnit. Document counts,
source/test hashes, failures and remaining real-container worker/resource gates.
This task is local logger preparation only. No paid smoke/production approval;
remaining6operating+10buffer is not permission to spend the buffer.
