# $150 budget adapter — accepted local implementation, not yet applied remotely

User explicitly approved “批准累计$150，按审查流程继续”. Authorization JSON SHA
09ace13759e48af8d7b856dc3bc264fd320ea9cf095394630aca9d95a7723f2a.
This is real numeric authority150total/140operating/10buffer, not launch approval.

Main inspected the complete initial source/own tests and all repairs, then
independently ran both modules: **67passed,0failures/errors/skips**, actual67JUnit
testcases. XML `run_outputs/budget_v3_independent_20261202T195014_tests.xml` SHA
f8196b18e44b5994f837bd16e953fd4aea74ec1b044ff38e0d6ad334785e0aab.
Actual XML timestamp2026-12-02T11:44:20.805498-08:00; filename is a run label.
Source and both test hashes were unchanged across the independent run:

- budget_v3.py:09f7f214a016e40c065c9bdb38cba80f7f0034b1bae983e6369b8ea876a3bc77
- tests/test_budget_v3.py:8b5c0f6ad11fcc54a8890295bd6a54bd758a4afa0d7427cf59033e06b028a300
- tests/test_budget_v3_supervisor.py:1078222743b75a680d556c680ed6b185b75cd01b266f67e8f79bda989c88eaee

Initial Main33cases25pass/8fail are preserved in
`run_outputs/budget_v3_main_20261202T194827_tests.xml`. The repaired issues were
numeric-string summary acceptance, refresh silently replacing malformed summary
values, and missing second-event schema binding. No test waived/xfail/deleted.
Cursor's67case run is corroborating; Main rerun is independent local evidence.

The pure amendment requires the exact trusted prior ledger raw SHA3323fc47bd74390229a4406bcf53e20c72b85cf90d6d0ab78fece0dbff009ca3
and exact auth bytes. It preserves all16entries/15closedreservations/prior
authorization event/unrelated fields and appends one authorization event.
Runtime guards bind historical canonical prefixes and fixed caps; prohibit
duplicate jobs/open reservations/new output identity/negative or malformed money.
Refresh intentionally recomputes valid stale summaries after normal append/
reserve/settle, never malformed values. Buffer is not operating capacity.

Arithmetic:85.666667settled/0reserved→54.333333operating; full44.966667reserve
would leave9.366667operating+10buffer. This is not a reservation or invoice.

No network/real ledger write/SDK/MRI/GPU/paid submission occurred. Remote ledger
still100/90/10 until a separately checked history-preserving application with
fresh idle app/ledger checks and readback. Production chain still imports the old
adapter and must undergo explicit reviewed integration; never monkeypatch or
pass a fake100ledger. All17completed smoke sources and fibroid SHA4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540
remain unchanged. Cursor adapter lease is released/read-only (no chmod).

Next: scoped unlaunched Dropout budget integration; full test/source/archive/
real-wiring/live-identity gates remain. Step4 scientifically gated, MT untrained,
new external inference deferred until feasible experiment-stage audited handoff.
