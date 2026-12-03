# Native resource smoke v3 — plain-worker dependency repair

Separate inspection by the same assistant, not a human/clinical review. This
extends NATIVE_SMOKE_REVIEW.md and NATIVE_SMOKE_V2_REVIEW.md only for a newly
identified startup dependency error; no scientific protocol, resource bound,
W0/checksum rule or validity gate is relaxed. Production training is still not
approved by this resource-smoke review.

## V2 evidence

The explicit-package v2 fix succeeded in uploading only the intended Python
files and submitting FunctionCall`fc-01M8QBMA8MKJ7A50Y2FPH06E5R` in app
`ap-dV6lvquQCfXrtcBLwrwz2o`. The app then stopped15:11:54PST,0tasks.
Its plain subprocess failed immediately on`import modal` with
`ModuleNotFoundError: No module named 'modal'`. The parent Modal runtime injects
its SDK imports, but an ordinary subprocess does not inherit that runtime path.
No MRI/cache file or trained epoch was produced. Failure logs and source archive
remain preserved; this is not a segmentation-performance finding.

The wrapper already closed its reservation and conservatively allocated its
full USD1.666667 ceiling. Including the separate conservative v1 build allocation,
the SAMEledger now has45.166667settled,0reserved,44.833333operating capacity plus10buffer.
These are conservative allocations, not actual billed GPU costs. No reset/new cap.

## V3 implementation and inspection

- `native_smoke_worker_v3.py` contains only scientific Python worker code, with
  **no Modal SDK import**. It uses unchanged tested cache/profiling primitives,
  exact originalW0,240TRAIN/validation cases, eight optimizer updates/view, and
  the same geometry-selected three-case full-image inference benchmark.
- `native_smoke_v3.py` remains the orchestration layer. Its ordinary subprocess
  executes the pure worker, not the Modal App module. Both the19explicit campaign
  Python files and every unchangedfibroidPythonfile are mounted under`/opt/elva`,
  which is also the subprocess PYTHONPATH. No dependence on runtime-only`/pkg`
  imports or implicit`/root`package paths. App/Function include_source=False remains.
  No medical data, logs, manifests or launch records enter the source mount.
- The new launcher requires the preserved v2 failure with durable FunctionCall,
  local successful submission status and the new failure hash, plus all prior
  audit/publication/source/test/account/app/ledger/identity guards. It uses a new
  output/app identity and single detached`.spawn()`. Old v1/v2 are not restarted.
- The original cumulative budget_v2 module remains unchanged. Historical parent
  split remains paired_repair_v2, never a fictional new split. Two mechanical
  preparation-name mistakes were caught locally before launch and corrected;
  the failed local collection report remains preserved. Added tests explicitly
  guard both original budget module and original split path.
- A fresh real subprocess test copies **only** the allowlisted source tree into
  a temporary staged package, disables all Modal imports via an import finder,
  imports the pure worker and invokes its CLI help. It checks every campaign and
  fibroid dependency resolved from the staged source tree rather than the original
  checkout. This reproduces the missing-runtime-SDK condition without paying for
  another GPU startup. The23focused tests passed; fresh full-suite success and
  exact hashes still must be bound in review JSON before launch.

## Same limits, new identity

OneA10G,CPU4/RAM16GiB maxima,1800seconds+300startup,retries0; reservation USD1.666667
from the same100total/90operating/10buffer ledger. After reservation,43.166667operating
capacity remains plus10buffer. No new funds requested or assumed. Failure retains
partial caches/checkpoints and closes its reservation; unknown submission means
inspect, never retry blindly. No future native training until240case source/cache
audit, measured throughput/RAM/storage and a separately bounded production review.
Smoke weights never initialize production. No test pixels, efficacy ranking, W&B
medical-image upload or public hosting. Preserve at least5GiB local disk.
