# New resource components — tested locally, not launch approval

Main implemented three isolated modules; no previous source or accepted output
was edited. All are local preparation and require separate review before use
inside a paid immutable worker.

- `dropout_smoke_core.py`: actual two-arm optimizer path with shared archived
  inputs and raw initialization, in-step keyed-mask replay, complete supplied
  validation/export, actual saved checkpoint inspection and separate input/mask
  replay plus exact re-inference/PIL checks. Smoke files are smoke.pt with explicit
  resource_smoke metadata, never production best/last or initializer. One entire
  parent epoch is replayed per arm to measure input throughput; only eight actual
  updates per arm will run in a real resource smoke, not12epochs. Tests use tiny
  synthetic data and cannot qualify as measured cloud evidence.
- `dropout_bounded_sink.py`: explicit Unix main-thread hard deadlines for each
  private SDK stage, refuses a preexisting alarm, restores handlers, enforces
  epoch0..12 ordering and no finish retry. Exact pair allowance3060seconds:
  two times (180init +13x30curve +900finish +60failurecleanup). This is an ENFORCED
  maximum allowance, not measured upload performance; parent runner isolates
  sink RNG. Actual cloud compatibility/performance still needs review.
- `dropout_resource_bounds.py`: supplements unchanged original planner, retaining
  all real-smoke/resources/ledger guards and explicitly separates measured
  compute/I/O extrapolation from review-hash-bound network wall allowance. It
  cannot change a ledger, spend buffer, accept a synthetic profile or launch.

52focused resource tests passed, including actual tiny paired loops/full output
re-inference and a real short Unix timer. Report
`dropout_resource_components_v2_20261201T0750_tests.xml`, SHA
`4332dc01f8ed87210cfcca194cb668785bfb0045689093869b8473d2b93333de`.
Included in Main's389passed/16module integration report documented in logger
review. Report tags are unique names; XML timestamps record actual execution.

Source SHA256:

| File | Hash |
|---|---|
| dropout_smoke_core.py | ac622d825a66f5cd06e439971975d5d186147726ee572d289e934365f1f409d2 |
| dropout_bounded_sink.py | d6047c37294afcc08e9592cdfa2f846ad1f30e8dd4ae198850cdc4a1cf6709e7 |
| dropout_resource_bounds.py | 07a2154fcdf56bd473ed9206c410bb1fba8a876e642c3c677d53c1c69421cb0a |

Missing: immutable pure resource worker/data/source/W0/runtime guards, actual
full240-case load/reload measurements, RAM/GPU/storage, staged dependency test,
bounded Modal wrapper/launcher/source archive, independent metadata/artifact
review. No actual cloud timing, upload or Dropout efficacy result is claimed.
Future resource evidence must retain failed and partial outputs. Proposed smoke
allocation only: at most1800s+300startup gives1.666667USD under the historical
2USD/hour+.50 conservative policy, NOT a provider price or launch authorization.
At fresh check SAMEledger84settled/0reserved,6operating+10buffer under100total;
no active apps. A proposed125total cap question is unanswered, so100remains.
