# CURSOR V2 launch repair handoff — LOCAL ONLY

**Status:** Cursor repair lease complete for the three authorized files.  
**Authority:** LOCAL preparation repair evidence only. Waiting for Main independent re-review.  
**Not claimed:** Main acceptance, full-repository readiness, live host/launch approval, training start, Step4 gate clearance.

No further edits to the three leased files by this Cursor session after this handoff. Lease released below.

---

## 1. Modified files and why

Only these files were in scope (binding tests were left byte-identical):

| Rel path | Before SHA256 (resource-block) | After SHA256 | Changed |
|---|---|---|---|
| `campaigns/elva_20261127/launch_dropout_v2.py` | `a10f58e615ff93bed70e234c730438e404cb21af4d4178e4063e2c0b21caf1d8` | `a9aac3d9b2503fad04b53fae9a41e6842babead36fa7e9425bb14be2b4afbcf8` | yes |
| `tests/test_launch_dropout_v2.py` | `1e725a1b362e5bd023f1bc0d57022dfa42785bac9c3c46a21d63d8e745fda58f` | `5b7a5ae383f2c360b075bf629e5a557ffbb46c4e0802693057df7c2de44af74e` | yes |
| `tests/test_dropout_v2_launch_binding.py` | `a62035c6bfb432d440c39db71c63da1f3bf25fe489bae2650d7f84e3fc7065ed` | `a62035c6bfb432d440c39db71c63da1f3bf25fe489bae2650d7f84e3fc7065ed` | no |

Repair reasons (matching the three independent findings):

1. **Exact preparation-root closure through final cleanup** — destination now snapshots and rebinds the exact entry set (stage tree + `source.tar.gz` + `PREPARATION_ONLY.json`) with inode/path identities; late extras / empty dirs / aliases / same-byte replacements are refused; foreign files are never deleted, overwritten, or claimed.
2. **Evidence rebind after last output check** — `verify_supplied_facts` rebinds inputs, test namespace, archive, JUnit, and review identities again after the final `refuse_existing_output`; same-byte different-inode replacements fail.
3. **No self-declared full-repository suite** — `verify_supplied_facts` is subset-only (`suite_scope='supplied_test_subset'`), refuses `full_repository_tests` outright (no silent relabel), returns `full_repository_verified=False` / `independent_review_claimed=False`, and does not grant live/launch authority. Positive fixture labeled subset; explicit one-file/one-case fullrepo negative added.

---

## 2. Genuine reproduction evidence (before repair)

Disk floor was not masking these runs (~13 GiB free). Resource-blocked prior 78-case run remains historical and is **not** treated as defect reproduction.

### Issue 1 + 2 — existing regressions

Command (zsh-quoted nodeid):

```bash
/Users/elvayu/cs230-fibroid-elva/.conda-env/bin/python -B -m pytest \
  'tests/test_dropout_v2_launch_binding.py::test_final_cleanup_drift_cannot_return_prepared[output_extra]' \
  tests/test_dropout_v2_launch_binding.py::test_supplied_checks_rebind_after_final_output_check \
  --basetemp=.../v2_launch_repro12_20261202T221802_basetemp \
  --junitxml=.../v2_launch_repro12_20261202T221802_tests.xml -q --tb=line
```

- Exit code: **1**
- JUnit: `campaigns/elva_20261127/run_outputs/v2_launch_repro12_20261202T221802_tests.xml`
- SHA256: `5db78ec59e7f4ef1d6e7b457d0f267b40f119c75bfa55ed0dfa8aad56f35e8a1`
- Counts: **2 tests / 0 pass / 2 fail / 0 error / 0 skip**
- Failures: both `DID NOT RAISE` (destination extra accepted; post-final-check same-byte review swap accepted)

### Issue 3 — new explicit negative (not the old positive)

Old positive that accepted `full_repository_tests` was **not** counted as negative reproduction. Added and ran:

`tests/test_launch_dropout_v2.py::test_one_file_one_case_self_labeled_full_repository_tests_is_rejected`

- Exit code: **1**
- JUnit: `campaigns/elva_20261127/run_outputs/v2_launch_repro3_20261202T221901_tests.xml`
- SHA256: `24b02552f49b4bdb78f4cc030e7b1629647f3e32a3f38aa73fac3ccbd454f69b`
- Counts: **1 test / 0 pass / 1 fail / 0 error / 0 skip**
- Failure: `DID NOT RAISE ValueError` while one file + one case self-labeled `full_repository_tests`

All three failure XMLs retained.

---

## 3. Post-repair focused evidence

### Targeted three-issue + positive subset check

- JUnit: `campaigns/elva_20261127/run_outputs/v2_launch_fix3_20261202T222021_tests.xml`
- SHA256: `cbd632061a9facf0b74da80336e0eef2d8f452315dc3739e54728a9476e30512`
- Exit: **0** — **4 pass / 0 fail / 0 error / 0 skip**

### Both related modules

```bash
cd /Users/elvayu/cs230-fibroid-elva
/Users/elvayu/cs230-fibroid-elva/.conda-env/bin/python -B -m pytest \
  tests/test_launch_dropout_v2.py tests/test_dropout_v2_launch_binding.py \
  --basetemp=campaigns/elva_20261127/run_outputs/v2_launch_modules_20261202T222103_basetemp \
  --junitxml=campaigns/elva_20261127/run_outputs/v2_launch_modules_20261202T222103_tests.xml \
  -q --tb=line
```

- Exit code: **0**
- JUnit: `campaigns/elva_20261127/run_outputs/v2_launch_modules_20261202T222103_tests.xml`
- SHA256: `1ebf66d36e7c92658f08eb0e74072ddb1cf1f7a700b27083891f18cdce0f0335`
- Counts: **79 tests / 79 pass / 0 fail / 0 error / 0 skip**
- Runtime ~30.87 s

Preserved properties exercised by these modules: exact base27/full29 closure; frozen fibroid + five raw metadata; scientific NoModal import child; inert `is_local=True` staged wrapper; `PREPARATION_ONLY` (not production/paid).

No full-repository suite was re-run. No historical archives regenerated. No training / Modal / ledger / network activity.

---

## 4. Frozen 233-file check

Snapshot: `campaigns/elva_20261127/run_outputs/dropout_v2_launch_before_20261203.json` → `files_before` (233 entries).

After the module run: **233 checked / 0 changed / 0 missing**.  
The three leased files are outside that freeze set (as intended). Binding-test file hash unchanged from the resource-block snapshot.

---

## 5. Disk / retained failures

- Free at handoff measurement: ~**12–13 GiB** (`df -g` reported 12; Python `disk_usage` ~12.97 GiB). Required floor ≥5 GiB retained.
- Retained failure evidence: repro12 XML, repro3 XML, historical resource-block 78-case XML (`v2_launch_initial_20261203T051500_tests.xml`) unchanged.
- No user/historical artifacts deleted.

---

## 6. Remaining gates (explicitly still open)

These remain **future** requirements; this repair does not satisfy them:

- Current full-repository tests for the post-repair three-file bytes
- Independent Main source/resource re-review and acceptance (Main has read sources/XML; **not finally accepted**)
- Immutable image + host archive external review
- Authenticated fresh own app / ledger / output / private W&B observations
- Separately reviewed live host
- Full reservation and durable attempt/app/call IDs
- Any paid submission or training launch

Budget note: cumulative $200 / settled baseline post-probe is recorded history only — **not** launch permission for this turn.

---

## 7. Step4 evidence梳理 (read-only; no model run)

Sources consulted (no MRI pixels / cache / checkpoints opened; texture `*.npz` not opened):

- `campaigns/elva_20261116/STAGE3B_RESULTS.md`
- `campaigns/elva_20261127/COUNTERFACTUAL_TEXTURE_RESULTS.md`
- Aggregate/summary JSON under Stage3B independent analysis and `counterfactual_texture_v1/`
- Code pointers: `campaigns/elva_20261116/analyze_stage3b.py` (expects `record.json` → `dose_results` / `sensitivity` / `contrast_raw` vectors)

### A. What existing published aggregates measure

Published Stage3B / texture **summary tables** report patient-mean lesion-minus-median-sham sensitivity contrasts (mean absolute bottleneck activation change), not Dice and not a certified channel-level lesion-specificity proof by themselves.

- **Can answer (from existing audited aggregates):** whether mean lesion–sham contrasts are robustly positive across the fixed TRAIN cohort/doses/methods; energy-matched dose ladders; sham location roles; retained exclusions; that Stage3B medians were negative; that texture high-dose medians can be positive while low-dose remains negative.
- **Cannot answer from aggregates alone:** clinical validity, held-out generalization, verified healthy tissue, causal lesion removal, or that boundary/texture edit marks are absent.

**Do not conclude “no channel vectors exist” merely because summary JSON lacks a `channel` field.** `analyze_stage3b.py` already binds per-patient `record.json` fields including `dose_results[*].sensitivity.roles[...]` and `contrast_raw` / `contrast_normalized` vectors. Whether those on-disk vectors are complete, still byte-stable, and sufficient for channel-stability / cross-method ranking claims is a **follow-up read-only check for Main**, not performed in this Cursor turn (and must not open texture NPZs that contain pixels).

### B. Channel-level / ranking / sham documentation status

| Item | Status | Where |
|---|---|---|
| Sham / equal-area / energy-matched design | Present in writeups + summaries | Stage3B results; texture results; case disposition in texture `summary.json` |
| Cross-method rank agreement (Stage3B) | Present at aggregate/agreement level | `verified_summary.json` `agreement` (`rank_spearman`, `top13_overlap`) |
| Channel / contrast vectors in case records | **Referenced by analyzer; not freshly inventory-verified here** | Stage3B case `record.json` via `analyze_stage3b.py` expectations — **follow-up check** |
| Texture pixel payloads | Must not be opened in this lease | `counterfactual_texture_v1/**/*.npz` |
| Domain/boundary “healthy tissue” certification | Explicitly missing / unverified | Texture caveats; `donor_verified_healthy: false` |

### C. Minimal subsequent TRAIN-only diagnostic (plan only)

Keep: same-area supports, energy matching, location shams, and **all exclusions retained**.  
Separate: lesion-content change vs boundary/texture edit marks (use already-saved boundary jump metadata where present; do not invent healthy donors).  
Require Kuba/domain review before any protected-suppression or generator training.  
Do **not** implement generators or lift the Step4 gate in this handoff.

### D. Scientific thresholds

Do not treat “mean difference must be positive” as the sole gate. Do not cherry-pick patients/doses/channels. Reuse of the same TRAIN cohort remains **exploratory**, not independent validation.

### E. Three possible next dispositions (evidence-gated; none selected here)

1. **Can advance (diagnostic-only):** only after Main confirms needed case-record vectors/rank stability without pixel opens, and a predeclared TRAIN-only analysis plan passes independent review — still not training approval.
2. **Needs more evidence:** channel-vector inventory / boundary-vs-content separation / domain review of “healthy” assumptions / equal-energy cross-editor ranking limits — listed as open checks, no new model run.
3. **Should stop Step4 training path:** if Main’s read-only check shows vectors absent/unstable, or domain review finds edit marks dominate — keep HOLD; do not waive.

**Step4 gate is not cleared. No generator / protected-suppression training implemented or authorized.**

---

## 8. Lease release

Cursor releases exclusive write lease on:

1. `campaigns/elva_20261127/launch_dropout_v2.py`
2. `tests/test_launch_dropout_v2.py`
3. `tests/test_dropout_v2_launch_binding.py`

Main may now edit/review these files. This Cursor session stops after this document; no next-stage implementation, no automation resume, no training launch.

**LOCAL ONLY — waiting for Main independent re-review — training not started — not Main-accepted.**
