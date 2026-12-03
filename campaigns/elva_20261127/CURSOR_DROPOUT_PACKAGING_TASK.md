# Next isolated lease — explicit additive source binding, local preparation only

Read STATE, DROPOUT_WRAPPER_REVIEW_NOTES.md, the frozen production contract,
worker, current wrapper and auditor imports. Finish the current wrapper progress
handoff first: 45/46 independent checks pass, but the real audit_pilot packaging
failure remains. Do not call that full acceptance or fix it silently. Release
the wrapper lease without any further source/test edits, then start this lease.

Exclusive THREE NEW writable files:

1. campaigns/elva_20261127/dropout_packaging_contract.py
2. tests/test_dropout_packaging_contract.py
3. campaigns/elva_20261127/CURSOR_DROPOUT_PACKAGING_PROGRESS.md

Only these plus unique own-campaign JUnit and fresh basetemp. Use apply_patch,
.conda-env/bin/python and offline synthetic tests. All existing files, including
modal_dropout.py, its tests, old contract/worker/pipeline/auditor/audit_pilot,
budget_v2, Main tests, 17 smoke files and fibroid, are read-only. No subagents,
network, Modal SDK live call/import, image upload/build, MRI, actual ledger,
Git, security-setting change, paid job or launcher implementation.

Implement a pure additional packaging validation contract, NOT an activated
runtime patch and NOT a replacement/rewrite of the frozen18-file contract.
There is one proven missing campaign dependency:
audit_dropout.py imports audit_pilot.py for check_aggregate and metric_prefix.
Inspect the full file/import graph, report any additional dependencies found.
Do not execute audit_pilot.main or its optional upload code. Existing file SHA:
71f9a33df6fb32f068a2b70d28c0f505de1cb2c1e665ef4babe8814ad0c99d8b.

Required pure behavior:

- Preserve c.FILES exactly18 and c.verify_source_files/check_review semantics.
  An independent packaging_source_files review map must cover exactly those18
  plus unchanged audit_pilot.py plus this NEW dropout_packaging_contract.py
  (20 campaign files total), with no broad checkout copy, wildcard extras,
  symlink components, duplicate normalized paths or missing launcher.
- The new map's base18 entries must exactly equal the original review source_files.
  audit_pilot has the fixed SHA above. The new helper's actual SHA must be bound
  by the external immutable review/archive, not a circular constant in itself.
  Require valid SHA strings and exact evidence; no omitted/None bypass.
- Require actual source checks, canonical paths and frozen fibroid digest. Keep
  review/archive construction noncircular: archive first, external final review
  later. Fail closed if launch_dropout.py is absent. Pure validation must not
  create acceptance/approval files or imply numeric budget authority.
- Provide explicit supplemental verification suitable for future wrapper use
  both before reserve/worker and after subprocess. Do not mutate c.FILES or
  monkeypatch worker/contract state. No runtime activation in this lease.
- Test positive synthetic source trees and missing/changed/extra/map mismatch,
  omitted/None evidence, parent/child/dangling symlinks, launcher absence, and
  late source mutation. Existing old tests must remain unchanged and continue
  to reject the old incomplete18 staged package.
- Add a separate REAL fresh subprocess packaging diagnostic staging exact20
  candidates + fibroid in an isolated own-campaign test directory, blocking all
  Modal imports for the scientific worker import. The only temporary launcher
  sentinel, if necessary while absent, must be explicit diagnostic-only and
  never accepted by production verification. Assert all campaign/fibroid import
  origins are staged, not checkout; no dataset pixels/optimizer/network. This
  diagnostic does not make a launcher or approve the current wrapper image.

Current100/90/10 cap and unpaid status remain unchanged. No $150 approval exists.
Report exact inspected hashes, tests and remaining integration gates. Do not edit
the wrapper/image or Main staged test to activate the new manifest. After Main
independent review, a future separately scoped wrapper/launcher integration is
still required, followed by full source inspection/tests/archive/idle/budget/
reservation/durable identity. User wants actual implementation, not only a plan.
