# Dropout live-wiring progress — LOCAL ONLY / RELEASED for Main independent review

**Status:** SAME lease repairs complete for the two Main-reproduced real-path
gaps below. Compact inert suite green. **Not ACCEPTED.** No live CLI, no ledger
amendment, no paid spawn, no launch approval. Main still owns final independent
source review + full-repo suite + real idle/ledger gates before any paid use.

## Main-reproduced gaps closed this pass

1. **Volume inventory vs Modal FileEntry.path (no leading `/`)**
   - Real read-only provider evidence (Main, profile `elvayu20`, volume
     `umd-fibroid-elva-runs` / env `main`): parent list of
     `/elva_campaign_20261127` returns paths like
     `elva_campaign_20261127/native_detail_v1` (volume-relative).
   - Added `normalize_volume_relpath` / `volume_paths_equal` /
     `require_volume_child_of_parent`: optional leading `/` only; reject `..`,
     `.`, empty segments, `\`, URI/`~` aliases.
   - `LazyModalVolumeReader.list_remote_prefix` compares exact normalized
     parent+target — not basename-global match; existing empty dir still
     identity; missing parent target still absence.
   - Main expanded inventory cases with `volume_relative` (44 supervisor cases
     expected on Main side). Own inert tests cover absolute + volume_relative +
     basename-refusal + path rejection.

2. **`paid_submission` pristine conflict (`live_mode_20261202T205100`)**
   - Live entry no longer writes `provider_mode.as_dict()` onto the attempt
     before `_execute_bound_provider_lifecycle` / `require_pristine_owned_attempt`.
   - Mode labels (including truthful `paid_submission=True` for live) freeze at
     `claim_transport_dispatch` after pristine. Pre-claim attempt stays unpaid /
     unbound app_id. Durable owned app_id still via filesystem receipt + failure
     persist (0 spawn on pre-spawn refuse).

## Prior real-path items retained

- Hard `asyncio.wait_for` around async volume `iterdir` / `read_file` streams
  (not post-listdir metadata checks).
- `make_pre_spawn_refresh` re-reads actual packaging/fibroid/archive/JUnit/
  source-review/smoke/host-live files and compares to `prior_gates` / hash
  snapshots; owned-app exclusion; 0 spawn on refuse; durable app_id.
- Private `_issue_bound_lifecycle_permit` / `_execute_bound_provider_lifecycle`;
  HOST_LIVE exact8; base19/packaging21 unchanged.

## Compact Cursor report (inert only, no network)

| Field | Value |
| --- | --- |
| Command | `.conda-env/bin/python -m pytest` own four + live own + Main `test_dropout_live_supervisor` (RO) |
| basetemp | `campaigns/elva_20261127/run_outputs/live_cursor_20261202T205400_basetemp` |
| junit | `campaigns/elva_20261127/run_outputs/live_cursor_20261202T205400_tests.xml` |
| Result | **129 passed / 0 failed / 0 errors / 0 skipped** (~15.3s) |
| junit SHA256 | `3a0fbe6c21a23637649017f16842beb0e3dd209b1e5709d455d62281a9060622` (17612 bytes) |

Preserved Main failure reports (not deleted):
- `live_mode_main_20261202T205100_tests.xml` — paid_submission pristine conflict
- `live_volume_main_20261202T205230_tests.xml` — volume_relative identity miss
- `live_mode_main_20261202T205000_*` — Main fixture field typo (kept)

## Lease source digests (this handoff)

| Path | SHA256 | bytes |
| --- | ---: | ---: |
| `dropout_live_submission.py` | `2578e5cd43eef8e273702dc4268a4cfa8ea70ee94a35b2eda8d647c567a3d34c` | 97554 |
| `dropout_provider_transport.py` | `580b372e497cc9fd390d98c30d60fa3d4546b18b0ebdf62949c7289a99df4da2` | 39001 |
| `dropout_dispatch_integration.py` | `b1eb8e1bdc1531d1f8b1212055a7a47d395b23c93d82bb62d5420c280fd092bb` | 42055 |
| `dropout_submission.py` | `2f21243d49657413e7333ec1233a9c52d59910a7b1fdc6b571c425ce4639f6ae` | 36625 |
| `launch_dropout.py` | `57bb9bb67f1c55ce8349ceadcfde6417a6317c8c6cac740871b0c73b5f183d38` | 51655 |
| `tests/test_dropout_live_submission.py` | `8c02c22c3625e3b55e8a536d635c81118801f5732d7555ad1e9d3eb1b274348a` | 26246 |

Main supervisor `tests/test_dropout_live_supervisor.py` remains read-only to Cursor.

## Implemented live surface (honest inventory)

- `run_live_host_submission` — public live entry; gates → permit → pristine attempt
  → lifecycle → readback; mode labels at claim; failure retain observed IDs.
- `validate_live_submission_gates` / `revalidate_live_boundary_evidence` /
  `verify_host_live_eight_file_evidence`
- `LazyModalVolumeReader` + path normalize + bounded async list/read
- `FixedOwnRemoteObserver` / W&B private identity / `LazyReviewedStagedWrapperLoader`
- `make_pre_spawn_refresh` — owned exclusion + file rebind vs prior_gates
- Shared private transport lifecycle + `FilesystemReceiptSink` durable app_id
  before spawn

## Remaining live gates (Main / production — not claimed done)

- Full-repository suite under Main supervision
- Fresh real authenticated idle + own volume inventory + PRIVATE W&B
- Immutable production archive/review after source freeze
- Same-ledger 150 amendment/readback (remote still historical until Main)
- Any paid CLI / spawn — **forbidden until Main acceptance**

## Lease mark

**RELEASED — LOCAL ONLY** for Main final independent review.  
**Not ACCEPTED. Not launch-approved. Not paid-authorized.**
