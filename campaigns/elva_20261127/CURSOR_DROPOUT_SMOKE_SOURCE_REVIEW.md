# Independent source inspection — bounded Dropout resource smoke

**Status:** `independently_inspected_bounded_dropout_smoke_source`  
**Execution:** `dropout_smoke_v1`  
**Scope:** code inspection only. Not launch approval, not ledger reservation, not
real cloud timing, not efficacy. Cap remains **100** total / 90 operating /
10 buffer; proposed 125 still unanswered.  
**Full suite:** Main `dropout_smoke_full_v1_20261201T0754_tests.xml` was still
running at review time (reported ~92% with one known failure). Result **pending**;
this note does not duplicate that suite.  
**Already observed by Main (cited, not re-run here):** staged no-Modal subprocess
passed (`tests/test_dropout_smoke_staging.py`); wrapper lifecycle/contract/staging
35 passed (`packaging_v2_0756`).  
**Flags for launch JSON (when Main binds this inspection):**
`staged_no_modal_import_test_passed=true`,
`actual_tiny_optimizer_reinference_tests_passed=true` (Main smoke_core tiny-loop
suite; not reclaimed as cloud evidence),
`no_real_cloud_timing_claimed=true`.

---

## Verdict

**Two high-severity cloud-binding blockers** prevent treating the composition as
ready for a paid smoke until Main confirms or repairs them. Local packaging,
contract arithmetic, wrapper failure preservation, worker CLI, and no-Modal
staging look coherent for local preparation. This review does **not** clear
`missing_worker_measurements` on the kernel profile or invent cloud timings.

---

## Concrete blockers

### B1 — HIGH — archived `compute.gpu` vs Modal A10G device name

| Item | Detail |
| --- | --- |
| Where | `run_outputs/remote/paired_repair_v2/results/control/config.json` lines 9–15 (`"gpu": "NVIDIA A10"`); `dropout_parent_binding.py` `require_parent_runtime` L108–110 (exact `compute ==`); `dropout_production_data.py` L77; worker `measure_runtime` → `runner.measured_compute()` (`dropout_runner.py` L353–360 uses `torch.cuda.get_device_name`); wrapper `modal_dropout_smoke.py` L37–38 `gpu='A10G'` |
| Why | Parent control archive binds **exact** compute including gpu string `"NVIDIA A10"`. Smoke schedules **A10G**. Campaign `STREAM_REVIEW.md` already records earlier jobs as NVIDIA A10 vs later NVIDIA A10G. On A10G, `get_device_name` commonly returns `"NVIDIA A10G"`, which fails `Archived compute mismatch` before pixels/profile. |
| Severity | **HIGH — likely paid-smoke abort** unless live Modal A10G literally reports `"NVIDIA A10"` (must be confirmed on the intended image, not assumed). |
| Action | Return to Main. Do not relax `require_parent_runtime` in this lease. Options are Main-owned: confirm live device string equals archive, or an explicit reviewed binding policy for A10 vs A10G without weakening hash/mount guards. |

### B2 — HIGH — archived `environment` exact match vs smoke image pins

| Item | Detail |
| --- | --- |
| Where | Same parent `config.json` L16–25 (`python: "3.11.18"`, `torch: "2.5.1+cu124"`, `numpy: "2.1.3"`, `cuda_build: "12.4"`, …); `require_parent_runtime` environment equality; wrapper image `modal_dropout_smoke.py` L18–22 (`debian_slim(python_version='3.11')`, `torch==2.5.1`, `numpy==2.1.3`) |
| Why | Worker measures `numerical_environment()` and requires byte-for-byte equality with the archive. Unpinned patch Python (3.11.x ≠ 3.11.18) or a different CUDA wheel tag (`2.5.1+cu121` vs `2.5.1+cu124`) fails before data load. |
| Severity | **HIGH — likely paid-smoke abort** until the image is proven to reproduce the archived environment dict (or Main revises binding with an explicit reviewed exception). |
| Action | Return to Main. Verify a dry container `numerical_environment()` against the archive before any reserve/launch. |

No other **definite** source defects found that break the local contract/wrapper/worker composition described below. Remaining items are limitations / residual risks, not automatic blockers.

---

## Residual risks / limitations (not automatic approval)

1. **`dropout_smoke_core.profile_pair` L261–263** still embeds
   `missing_worker_measurements` (mount/load/reload/logging/RAM/wrapper). Worker
   top-level `SMOKE_COMPLETE.json` supplies those fields, but nested
   `kernel_profile` remains explicitly incomplete. **Do not clear** those notes
   from inspection alone; Main audits raw evidence after a real run.
2. **`private_logging_bound` is a 3060s enforced wall allowance**, not measured
   upload time (`dropout_bounded_sink.py` / `dropout_resource_bounds.py`).
   Smoke does not call `BoundedPrivateSink` / W&B; bound is attached only.
   Planner still requires later `kind=reviewed_real_dropout_resource_smoke`.
3. **Wrapper image installs `wandb==0.19.8`** (`modal_dropout_smoke.py` L19–20)
   while commenting that no W&B secret is mounted (L42). Smoke path must not
   init SDK; surface area only — low, not a functional upload path by itself.
4. **Wrapper `finally` always settles** the sole open reservation
   (`modal_dropout_smoke.py` L97–113). Correct for the owned path; if
   `check_open_reservation` itself throws, Python may suppress the original
   worker/wrapper error. Preserve both `FAILED.json` and `WRAPPER_FAILED.json`
   on inspection (L89–95 now keep worker FAILED when present).
5. **Launch still requires** separate artifacts Main has not claimed complete:
   `dropout_smoke_v1_review.json`, full passing JUnit ≥389 bound into review,
   `dropout_smoke_v1_source_review.json` (this markdown is not that JSON),
   `CAMPAIGN_HOLD.json` repair approval, remote prior re-hash, idle apps, durable
   `fc-` ID (`launch_dropout_smoke.py`). Presence of packaging tests ≠ hold approval.
6. **No real cloud pair runtime** exists yet. Storage/RAM/update timings in
   synthetic worker tests are not cloud measurements.

---

## Composition checks that look sound

| Concern | Finding |
| --- | --- |
| 17-file allowlist | `dropout_smoke_contract.FILES` exact 17; `check_review` / `verify_source_files` refuse extras/empty; includes worker + `modal_dropout_smoke.py` + `launch_dropout_smoke.py` |
| Budget arithmetic | `TIMEOUT=1800`, `STARTUP=300`, `RESERVE=(2100)/3600*2+0.5 ≈ 1.666667`; `RESOURCES` A10G/CPU4/16GiB/retries0; `budget_v2` TOTAL100/CAP90/BUFFER10 |
| Duplicate before reserve | Wrapper `preflight(..., dest.exists())` before append/save (`modal_dropout_smoke.py` L50–55); launcher also remote-lists name |
| Worker CLI | `python -m ...dropout_smoke_worker --review --expected-review-sha256`; fixed `FIXED_REVIEW`; completion `OWN/SMOKE_COMPLETE.json` status `dropout_resource_smoke_complete_pending_independent_review` |
| No Modal in worker | Worker source has no `import modal` / no wrapper import; Main staging subprocess test is the authoritative check |
| Mounts | `/data` read-only volume option; `/runs` own volume; production_data + mount_contract refuse child aliases; original W0 + BOUND_FILES prior |
| Workload | real_data path: 8 updates/arm, 204/36/60, 824 val slices, mask/checkpoint/export reinference in smoke_core; smoke.pt only (not best/last) |
| Failure / timeout | Worker FAILED preserved; WRAPPER_FAILED separate; timeout at TIMEOUT−120 terminates process then conservative settle max(RESERVE, elapsed…) |
| Honest completion | `launch_approval=false`, `smoke_weights_reused=false`, `reviewed_real_dropout_resource_smoke=false`, `own_output_writes=true` / shared+ledger writes false |
| Compute flags (local) | Worker `apply_deterministic_runtime` matches archived cudnn/matmul TF32/deterministic/benchmark/4 threads (post-repair) |
| Logging bound schema | Exact resource_bounds expected keys; disclaimer top-level `private_logging_was_measured=false` |

---

## Reviewed source SHA256 (checkout at inspection)

```
97eedc50edfcc20213985a7b3b7a630a25fcde305ee32544189ea6df6fba0428  dropout_runner.py
3182a5a45c4415dce67a05ce6af877a47749cfc5978b4282c9919af7a2bc3ca9  matched_dropout.py
bf135e13dceb390de860a29c695512d11409747c92e2c54b9911b3794409b555  dropout_mask_audit.py
d4d79c41b9add94127f70bd78d3d4de9cd4b624db59a44aae3643363cf524d42  dropout_checkpoint_audit.py
2fd550d3b8d3fe162b9b3a2e959dc92c254e31a981a70bea552fc286d1e83995  dropout_parent_binding.py
890462eb947eb4aedc4e3ff155b05e6c1b8bd50e0983fe0e075c27f93c86cfef  dropout_production_data.py
ade137504ac07cf6a119157d02a9147685f08c3f6710bdf8f825090c52c6bc85  mean_teacher_mount_contract.py
ac622d825a66f5cd06e439971975d5d186147726ee572d289e934365f1f409d2  dropout_smoke_core.py
d6047c37294afcc08e9592cdfa2f846ad1f30e8dd4ae198850cdc4a1cf6709e7  dropout_bounded_sink.py
07a2154fcdf56bd473ed9206c410bb1fba8a876e642c3c677d53c1c69421cb0a  dropout_resource_bounds.py
92ae1971c56942bc230ace77d933f459feaa7027d90e4b038323cdcbc6fc2554  dropout_resource_plan.py
1bcf32ff6de9dd78a55be76fd486f1212bf45869fcd2dd64c54c67b805f1ac71  dropout_wandb.py
63ee29f57577be974b9440e8721793c71222e9d4a755c452c03044ab23597fe2  budget_v2.py
865f0ca9ef38f1ef1fe6aa73423f9c0cd28286fad879626279f260a3aa4cffb7  dropout_smoke_contract.py
8ec07e26c1e8e63436519cc815e957fd65a2f030d818c1bf4c5d86f3dc7d1779  dropout_smoke_worker.py
378464013223c0e44356b1677a11db25fa8355c608ce976872a8a0346f1d3d7c  modal_dropout_smoke.py
36f9f0eaede07d238d191a96b062dccaa47823be02b89227a6378f6cce37e179  launch_dropout_smoke.py
```

Fibroid digest still required live as `4014c054…4540` via `p.source_digest()`;
not re-hashed in this note beyond contract binding.

---

## Handoff

- Exclusive write for this lease: this file only. No execution/test edits, no
  Git/network/paid job/ledger/security changes.
- **Main must resolve B1/B2** (or prove live equality) before any bounded smoke
  reserve/launch. Full-suite outcome remains **pending**.
- This inspection is **not** CAMPAIGN_HOLD approval and does not authorize
  `launch_dropout_smoke.py`.

---

## Addendum A — B1/B2 reassessment on saved A10G evidence + launcher prior-app fix

**Scope:** append-only; execution sources still read-only to this lease. No paid
call, ledger write, or guard relaxation. No future-hardware guarantee.

### A.1 Historical evidence re-read (checkout)

| Artifact | SHA256 | Measured on `gpu='A10G'` image path |
| --- | --- | --- |
| `run_outputs/remote/lr_diagnostic_v2/results/lr1e4/config.json` | `2ade146ffef35002b5a8d87e67a2cc2033c77ba7aef393e57fd72cbc0588d490` | `compute.gpu="NVIDIA A10"`; env `python=3.11.18`, `torch=2.5.1+cu124`, `numpy=2.1.3`, `cuda_build=12.4`, `capability_override=default`, `cpu_capability=NO AVX`, `torch_threads=4` |
| `…/lr3e5/config.json` | `d5ad9806b9dcf234163be4c687317915aeef2f7d4455b6a4210a0b21cc03fad2` | Identical compute/environment dicts |
| Parent control (Dropout bind target) | prior review | Same `NVIDIA A10` + same environment dict |
| `run_outputs/remote/native_detail_v1/PRODUCTION_PREFLIGHT.json` | `0564c2d3781469dde4156b649cb41da051131a3cee88a2cc78d5153fbe3dd9ce` | Same environment dict (`status=passed`); no GPU name field in that file |
| Native arm configs `provenance.environment` | (native_detail / reduced_detail) | Same environment dict as parent/LR |

Launcher that produced LR measurements: immutable `modal_lr_v2.py` SHA
`228ebd5405061d82a8cbb57587845375f95c4d86ba21f3e5e12336011461864c` —
`debian_slim(python_version='3.11')` + same pip pins
`torch==2.5.1,numpy==2.1.3,scipy==1.14.1,wandb==0.19.8,tqdm==4.67.1,pillow==11.0.0`
+ `ATEN_CPU_CAPABILITY=default` / OMP/MKL=4 + **`gpu='A10G'`**.

Native production wrapper `modal_native_detail.py` SHA
`143f2825e0f8f915cb100204c0472011a93cb21fed7e0c0f15da8530dcefb592` uses the
**same** debian_slim/pip/env base (+ `PYTHONPATH=/opt/elva`) and `gpu='A10G'`.
Smoke wrapper `modal_dropout_smoke.py` SHA
`378464013223c0e44356b1677a11db25fa8355c608ce976872a8a0346f1d3d7c` matches that
native base chain (same slim/pip/env keys; allowlist file mount pattern like
native, not LR’s older `add_local_python_source`).

### A.2 Independent judgment on B1 / B2 (original text retained above)

**Original B1/B2 concerns are preserved** as written: exact
`require_parent_runtime` equality, no relaxation, STREAM_REVIEW’s A10 vs A10G
narrative, and the general risk that a *future* Modal/torch stack could return a
different `get_device_name` or Python/torch build.

**Reassessment against own saved measurements:** those general assumptions are
**not** a *definite* present mismatch for this image chain. Two completed A10G
LR arms and the parent archive already recorded **`gpu: "NVIDIA A10"`** with the
**exact** parent environment strings the smoke worker will demand. Native
PRODUCTION_PREFLIGHT and native provenance environments match the same
3.11.18 / 2.5.1+cu124 / 12.4 / NO AVX / default override tuple. Smoke’s pip/env
base is the same chain that recently produced that environment on A10G.

Therefore: **no definite blocking B1/B2 source mismatch remains** based on this
evidence. Residual risk only: if the next A10G allocation or image rebuild
differs, the worker **fail-closes before pixels** via unchanged
`require_parent_runtime` — that is the authorized check. A separate dry GPU
container would itself be a paid call and must **not** be improvised outside
budget; the bounded smoke is that check. **Still not launch approval**, not a
hardware warranty, and not clearance of `missing_worker_measurements` / real
cloud timing / CAMPAIGN_HOLD / review JSON binding.

**Full suite citation (Main):** prior `1482 passed / 0 fail/errors/skips`
(`v2_0757`); sole earlier failure was dashboard wording, not scientific/code
guard. That suite predates the launcher prior-app change below and must be
**refreshed by Main** before launch binding.

### A.3 Launcher prior-app lifecycle change (new hash)

Inspected Main update to `launch_dropout_smoke.py` SHA
`80003b3569497f07736735f757cf1f0f6a572b93a319633cd95d1929dd91cdc6`
(prior review listed `36f9f0ea…`; **superseded by this hash**).

| Check | Finding |
| --- | --- |
| Empty `app list` | `c.check_idle(apps)` still runs first; empty `[]` satisfies “all stopped” without treating absence as proof the prior app stopped |
| Explicit prior proof | `read_prior_app_state()` uses read-only `AppGetInfo(PRIOR_APP)` + `FunctionGetCurrentStats(PRIOR_FUNCTION)`; requires `app_id`, `environment=main`, `created_by=elvayu20`, `APP_STATE_STOPPED`, `stopped_at>0`, `functions={'experiment': fu-kXJOpT4sOJLWEAH0IGITJv}`, and **zero** `backlog` / `num_running_inputs` / `num_total_tasks` |
| No inference from absence | Comment + `check_prior_app_state` reject missing fields; regressions in `tests/test_dropout_smoke_contract.py` SHA `d6b7a9e2033b2bb6058d22235e0f81a2e063b32460987eb1b0a296808b8150fb` pop each field / set nonzero stats |
| Order | AST guard: `check_idle` before `read_prior_app_state` before `Popen`; snapshot `dropout_smoke_v1_prior_app_before_launch.json` |
| Idle list retained | Fresh all-app idle check kept; prior stopped app is **additional** exact lifecycle proof |

**Judgment:** This is a **narrow, fail-closed improvement**, not a guard
relaxation. No definite launcher blocker found in the new prior-app path.
Contract/wrapper 17-file allowlist still includes this launcher; Main must
rehash `source_files` / refresh full tests after the change. Still requires
separate hold approval, source-review JSON binding, and durable `fc-` before any
paid smoke.

### A.4 Updated overall inspection stance

- **Definite source blockers for B1/B2:** none remaining on the cited evidence.
- **Original B1/B2 text:** retained above as historical risk rationale.
- **Launcher:** new hash inspected; prior-app empty-list issue addressed without
  inferring stop from absence.
- **Not approved:** paid launch, ledger reserve, resource acceptance, efficacy,
  or clearing kernel `missing_worker_measurements`. Cap **100** remains;
  proposed **125** unanswered.
