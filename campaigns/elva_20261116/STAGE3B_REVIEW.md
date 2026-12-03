# Stage3B review and execution gate

Activated 2026-11-17 after the user requested a full milestone followed by sequential remaining experiments and a v2. V1 was completed first: https://docs.google.com/document/d/1DywYBpBv4jpTv-wzVKAWeGbdlaMbbBYKKUsV2TTEl9c/edit . Its 25-page export was rendered and inspected. W&B evidence gallery `njyfb6i0` is finished with 12 scientific figures, 12 Stage3A panels, and the complete 24-run pre-report inventory. V1 is an extended briefing, not the three-page submission.

Cursor owns new Stage3B implementation/tests in the existing Elva MRI chat. Supervisor owns independent audit and milestone documents. Exact experiment specification is `STAGE3B_NEXT_PROMPT.md`; no legacy source edits, old-output overwrite, validation/test pixel access, generator fitting, optimizer, Modal job, or publication before review. Current user authorization activates this local diagnostic; it does not erase scientific gates or reset the $50 total budget.

Independent review pending. Required before execution: source/W0 hashes, same fixed training patients/masks, per-method minimum energy and all three doses, no amplification, actual float32 RMS equality, original full-myoma target, saved raw/normalized feature vectors, finite outputs, exact exterior preservation, unchanged model/BN/grads/RNG, bounded CPU work, and refusal to overwrite. Full old regression suite plus new synthetic tests must pass.

Budget remains $11.50 conservative settled charge, zero open reservations, $28.50 operating capacity plus $10 buffer. Modal app listing was empty at this turn's check. No paid compute is authorized by this review file.

## Independent execution gate — passed

Reviewed final new energy helper/runner and tests. Supervisor independently reran the complete suite: **91 passed in 51.67 seconds**, with matplotlib/pyparsing warnings only. Nine legacy source snapshots still match Stage3A review and `git diff --check` passes. The intended output destination does not yet exist. Numeric validation now refuses nonfinite inputs and tests actual rounded energy against both its target and pairwise spread. Source/W0/split hashes, full-myoma targets, exact fixed IDs and exterior preservation are checked; no optimizer, Modal or validation/test array reads occur. Caller Torch/NumPy RNG is restored across the whole invocation. Duplicate-run refusal is outside writing exception handlers and a byte-for-byte output-preservation regression passes.

The bounded execution accounting is refined to 12 ranking + 12 parity + 288 edited encodes = **312 encoder/ranking calls**, rather than the initial approximate 300. No paid computation. The supervisor's separate audit will recompute full-model feature outputs and inspect shared-scale zooms before publication. Original overview panels warn about tight_layout; presentation figures will be independently rendered and inspected.

Authorize one local execution through Cursor: `.conda-env/bin/python -m fibroid.qc_energy_audit`, unchanged defaults and new output destination. No allow-any-W0 override, retries, further experiments, training, W&B publication or source edits during execution. Stop for independent result audit.

Reviewed source SHA256: `qc_energy_match.py` = `40ca37e563b4a6e93d474acff04ef4b14f0ce75e531cec76defa9f5141798ebc`; `qc_energy_audit.py` = `e4dfffc8a54c6312d285e588d968178760e4ddfec140352b6630cbafabceff86`; `test_stage3b_energy.py` = `cab19bf023a0cfbb3ce28d5af65f057ccecd17108bca60a3a3d3c08dc966b3ab`.

## Completed execution and independent result audit

The one-time local execution completed 12/12 patients, 72 conditions and 288 edits with zero failures. Independent full-model recomputation passed all 301 forwards and source/mask/state checks; maximum relative energy spread 1.13954e-6. All 12 visual panels were inspected. Presentation plots were regenerated from verified JSON only to improve tick labels/patient colors, without rerunning the audit or diagnostic. W&B `fu57cgpo` finished with 22 verified remote files. See `STAGE3B_RESULTS.md` for all six settings and caveats. Scientific gate remains HOLD: amplitude matching weakens the earlier signal. No further training, GPU launch or rerun is authorized by this completed review.
