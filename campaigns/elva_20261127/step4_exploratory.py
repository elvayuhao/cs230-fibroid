"""New, bounded local Step4 mechanism pilot. No cloud or validation/test access.

See STEP4_EXPLORATORY_PROTOCOL.md. TRAIN resubstitution is not efficacy.
Existing Stage3B HOLD, sources and completed identities are never changed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.ndimage import label
from scipy.stats import spearmanr
import torch

from fibroid.model import UNet
from fibroid.losses import DiceBCELoss
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.rsc_suppress import ChannelRSCSuppressor, select_gated_indices

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "campaigns/elva_20261127"
OLD = ROOT / "campaigns/elva_20261116/run_outputs"
IDENTITY = "step4_exploratory_local_v1"
SEED = 20261203
METHODS = ("ring_median", "harmonic")
DOSES = ("0.25", "0.5", "1.0")
ROLES = ("lesion", "sham0", "sham1", "sham2")
ARMS = ("clean", "rsc", "counterfactual", "sham", "random")
SUFFIXES = ("003", "004", "005", "006", "007", "010", "012", "013", "017", "018", "020", "021")
PIDS = tuple("UMD_221129_" + s for s in SUFFIXES)
SLICES = (12, 4, 5, 7, 10, 15, 11, 5, 8, 7, 2, 16)
W0_SHA = "b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3"
INVENTORY_SHA = "ba8106a6492846337d8b048fa162ed915aac049f1a9e8b1136ba925365b9c048"
AUDIT_SHA = "61f4f83751fa30408d72f41729dfcd206c60f78c896cb599089e1c00e2f7bf9e"
FLAGS = dict(exploratory_mechanism_pilot=True, train_resubstitution_only=True,
             scientific_gate_cleared=False, healthy_tissue_verified=False,
             does_not_supersede_stage3b_hold=True)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def array_hash(a):
    a = np.ascontiguousarray(a)
    return digest(str((a.shape, a.dtype.str)).encode() + a.tobytes())


def read_bytes(path, expected=None, maximum=8 * 1024**2):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError(f"Invalid bounded regular input: {path}")
    raw = path.read_bytes()
    if len(raw) > maximum or (expected and digest(raw) != expected):
        raise ValueError(f"Input hash/size mismatch: {path}")
    return raw


def read_json(path, expected=None):
    raw = read_bytes(path, expected)
    return json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def write_json(path, obj):
    for key, value in FLAGS.items():
        if key in obj and obj[key] is not value:
            raise ValueError(f"Required result label conflicts: {key}")
    raw = (json.dumps({**obj, **FLAGS}, indent=2, allow_nan=False) + "\n").encode()
    with Path(path).open("xb") as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    if Path(path).read_bytes() != raw:
        raise IOError("Output readback mismatch")


def top_indices(scores, count):
    a = np.asarray(scores, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all() or not 0 < count <= len(a):
        raise ValueError("Invalid ranking vector/count")
    return np.lexsort((np.arange(len(a)), -a))[:count].astype(int).tolist()


def validate_condition(d, channels=256):
    """Recompute contrasts from all four roles, not trusted summary scores."""
    raw, norm, denom = [], [], []
    for role in ROLES:
        r = d["sensitivity"]["roles"][role]
        values = [np.asarray(r[k], dtype=float) for k in ("raw_abs_diff", "normalized", "denom")]
        if any(v.shape != (channels,) or not np.isfinite(v).all() for v in values):
            raise ValueError("Nonfinite/wrong channel dimensions")
        x, n, q = values
        if np.any(x < 0) or np.any(q <= 0) or not np.allclose(n, x / q, rtol=2e-5, atol=2e-7):
            raise ValueError("Role normalization mismatch")
        raw.append(x); norm.append(n); denom.append(q)
    if not all(np.array_equal(denom[0], q) for q in denom[1:]):
        raise ValueError("Role denominators differ")
    raw, norm = np.array(raw), np.array(norm)
    contrasts = [raw[0] - np.median(raw[1:], axis=0), norm[0] - np.median(norm[1:], axis=0)]
    for k, v in zip(("contrast_raw", "contrast_normalized"), contrasts):
        saved = np.asarray(d["sensitivity"][k], dtype=float)
        if saved.shape != (channels,) or not np.isfinite(saved).all() or not np.allclose(saved, v, rtol=2e-5, atol=2e-7):
            raise ValueError("Saved contrast mismatch")
    energies = np.asarray([d["measured_rms"][r] for r in ROLES], dtype=float)
    if not np.isfinite(energies).all() or min(energies) <= 0 or np.ptp(energies) > 1e-7 + 1e-4 * max(energies):
        raise ValueError("Unmatched edit energy")
    sham = norm[1] - np.median(norm[2:], axis=0)
    return contrasts[0], contrasts[1], sham


def build_protections(patient_scores, sham_scores, count=13, seed=SEED):
    """Inputs P x C already mean over ALL editor/dose conditions per patient."""
    scores, sham = np.asarray(patient_scores), np.asarray(sham_scores)
    if scores.ndim != 2 or scores.shape != sham.shape or scores.shape[0] < 3:
        raise ValueError("Need matching patient-level vectors")
    if not np.isfinite(scores).all() or not np.isfinite(sham).all() or scores.shape[1] < 2 * count:
        raise ValueError("Invalid scores/protection capacity")
    random_set = np.random.default_rng(seed).choice(scores.shape[1], count, replace=False).tolist()
    plans = {arm: [] for arm in ARMS}; signs = []
    for i in range(len(scores)):
        others = np.arange(len(scores)) != i
        cf = np.median(scores[others], axis=0); sh = np.median(sham[others], axis=0)
        chosen = top_indices(cf, count)
        plans["clean"].append([]); plans["rsc"].append([])
        plans["counterfactual"].append(chosen)
        plans["sham"].append(top_indices(sh, count)); plans["random"].append(list(random_set))
        signs.append(dict(patient_index=i, negative_count=int((cf[chosen] < 0).sum()),
                          protection_sign_mostly_negative=bool((cf[chosen] < 0).sum() > count / 2),
                          selected_scores=cf[chosen].tolist()))
    return plans, signs


def load_inputs():
    """Fixed actual input path; no caller W0/root/split/override injection."""
    from fibroid.qc_selection import assert_split_gate
    a = OLD / "stage3_qc_v1/audit"
    b = OLD / "stage3_qc_energy_matched_v1"
    manifest = read_json(OLD / "stage3_qc_v1/independent_analysis/source_output_hashes.json", AUDIT_SHA)
    folds_path = OLD / "stage3_qc_v1/cache/folds.json"
    folds = read_json(folds_path, "c5d025bf53c2dec8f0af4ac7a29b568616f795310a4606f7d7b2e08b33961a4b")
    train, val, test, split_hash = assert_split_gate(folds)
    if not set(PIDS) <= set(train) or set(PIDS) & (set(val) | set(test)):
        raise ValueError("Fixed cohort is not exclusively TRAIN")
    summary = read_json(a / "summary.json", manifest["summary.json"])
    if summary["selected_ids"] != list(PIDS):
        raise ValueError("Fixed cohort changed")
    inventory = read_json(CAMPAIGN / "run_outputs/step4_numeric_inventory_20261203.json", INVENTORY_SHA)
    records = {r["path"]: r["sha256"] for r in inventory["records"]}
    if len(records) != 24:
        raise ValueError("Incomplete numeric snapshot")
    raw_vectors, vectors, shams, rows, images, targets, inputs = [], [], [], [], [], [], []
    for pid, slice_index in zip(PIDS, SLICES):
        original_rel = f"cases/{pid}/original.npz"; rec_rel = f"cases/{pid}/record.json"
        original = read_bytes(a / original_rel, manifest[original_rel])
        rec = read_json(a / rec_rel, manifest[rec_rel])
        if rec["slice_index"] != slice_index or rec["id"] != pid:
            raise ValueError("Fixed slice identity changed")
        with np.load(io.BytesIO(original), allow_pickle=False) as z:
            im = z["image"].copy(); target = z["full_myoma"].copy()
            if not np.array_equal(target, z["labels"] == 3):
                raise ValueError("Full-myoma target mismatch")
        if im.shape != (256, 256) or im.dtype != np.float32 or not np.isfinite(im).all() or target.shape != im.shape:
            raise ValueError("Invalid original input")
        images.append(im); targets.append(target.astype(np.float32))
        inputs.append(dict(patient=pid, slice_index=slice_index, original_npz_sha256=digest(original),
                           image_sha256=array_hash(im), target_sha256=array_hash(target.astype(np.float32))))
        rv, nv, sv = [], [], []
        for method in METHODS:
            p = b / f"cases/{pid}/{method}/record.json"
            j = read_json(p, records[str(p.relative_to(ROOT))])
            if j["status"] != "complete" or j["id"] != pid or j["method"] != method or set(j["dose_results"]) != set(DOSES):
                raise ValueError("Method/dose identity changed")
            for dose in DOSES:
                d = j["dose_results"][dose]; raw, norm, sham = validate_condition(d)
                rv.append(raw); nv.append(norm); sv.append(sham)
                # Already independently recomputed boundary contrasts; no pixel inference here.
                rows.append(dict(patient=pid, method=method, dose=float(dose), raw_mean=float(raw.mean()),
                                 normalized_mean=float(norm.mean()), target_rms=float(d["target_rms"])))
        raw_vectors.append(rv); vectors.append(nv); shams.append(sv)
    w0_path = OLD / "elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt"
    w0_raw = read_bytes(w0_path, W0_SHA, maximum=16 * 1024**2)
    w0 = torch.load(io.BytesIO(w0_raw), map_location="cpu", weights_only=True)["model"]
    boundary = read_json(b / "independent_analysis/verified_summary.json")
    if boundary["status"] != "independent_audit_passed" or boundary["w0_sha256"] != W0_SHA:
        raise ValueError("Original independent metadata mismatch")
    boundary_rows = {(x["patient"], x["method"], x["dose"]): x for x in boundary["rows"]}
    for row in rows:
        old = boundary_rows[(row["patient"], row["method"], row["dose"])]
        if not np.isclose(row["raw_mean"], old["mean_raw_contrast"], rtol=1e-4, atol=2e-8):
            raise ValueError("Original audited mean mismatch")
        row["boundary_delta_contrast"] = old["boundary_delta_contrast"]
    proof = dict(inputs=inputs, split_hash=split_hash, counts={"train": len(train), "validation": len(val), "test": len(test)},
                 w0_sha256=W0_SHA, original_audit_manifest_sha256=AUDIT_SHA,
                 numeric_snapshot_sha256=INVENTORY_SHA, numeric_hashes=records,
                 numeric_historical_immutable_archive_verified=False, validation_test_pixels_read=0)
    return np.array(images)[:, None], np.array(targets)[:, None], w0, np.array(raw_vectors), np.array(vectors), np.array(shams), rows, proof


def analysis(raw, normalized, sham, rows, samples=2000):
    means = normalized.mean(axis=1); plans, signs = build_protections(means, sham.mean(axis=1))
    rng = np.random.default_rng(SEED); draws = rng.integers(0, len(means), (samples, len(means)))
    med = np.median(means[draws], axis=1)
    frequencies = np.zeros(means.shape[1], dtype=int)
    for scores in med:
        frequencies[top_indices(scores, 13)] += 1
    per_condition = []
    for m, method in enumerate(METHODS):
        for d, dose in enumerate(DOSES):
            i = 3 * m + d; x = normalized[:, i].mean(axis=1); xr = raw[:, i].mean(axis=1)
            selected = [r for r in rows if r["method"] == method and r["dose"] == float(dose)]
            corr = spearmanr([r["boundary_delta_contrast"] for r in selected], [r["raw_mean"] for r in selected]).statistic
            per_condition.append(dict(method=method, dose=float(dose), n=len(x), positive_raw=int((xr > 0).sum()),
                raw_median=float(np.median(xr)), normalized_median=float(np.median(x)),
                raw_patient_bootstrap95=np.quantile(np.median(xr[draws], axis=1), [.025, .975]).tolist(),
                normalized_patient_bootstrap95=np.quantile(np.median(x[draws], axis=1), [.025, .975]).tolist(),
                boundary_spearman=float(corr) if np.isfinite(corr) else None))
    pooled = np.median(means, axis=0); chosen = top_indices(pooled, 13)
    return plans, dict(signs=signs, per_condition=per_condition, pooled_top13=chosen,
        pooled_top13_scores=pooled[chosen].tolist(), bootstrap_samples=samples,
        bootstrap_top13_frequency=(frequencies / samples).tolist(),
        loo_overlap_with_pooled=[len(set(x) & set(chosen)) for x in plans["counterfactual"]],
        resampling_unit="patient; all six conditions kept together", protection_plans=plans,
        selection_scores_not_causal_or_healthy_tissue_evidence=True)


class ProtectedRSC(ChannelRSCSuppressor):
    """Same Stage2 scoring; choose exactly n_drop from unprotected channels."""
    def __init__(self, protected, *, mask_seed=SEED, count=13):
        super().__init__("rsc5", mask_seed=mask_seed)
        self.protected = [list(v) for v in protected]
        self.count = count
        self.actual_drops = []

    def _drop_count(self, channels):
        if not 0 < self.count <= channels:
            raise ValueError("Invalid drop count")
        return self.count

    def _rsc_drop_indices(self, model, features, skips, gated, n_drop):
        n, channels = features.shape[:2]
        if len(self.protected) != n:
            raise ValueError("Protection batch membership mismatch")
        for group in self.protected:
            if len(set(group)) != len(group) or any(type(c) is not int or not 0 <= c < channels for c in group) or channels - len(group) < n_drop:
                raise ValueError("Invalid protected channel set")
        if not any(self.protected):
            result = super()._rsc_drop_indices(model, features, skips, gated, n_drop)
        else:
            ranked = super()._rsc_drop_indices(model, features, skips, gated, channels)
            result = [features.new_empty(0, dtype=torch.long) for _ in range(n)]
            for i in gated.tolist():
                excluded = set(self.protected[i])
                eligible = [c for c in ranked[i].tolist() if c not in excluded][:n_drop]
                result[i] = torch.tensor(eligible, dtype=torch.long, device=features.device)
        self.actual_drops = [r.tolist() for r in result]
        return result


def state_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        a = value.detach().cpu().numpy()
        h.update(name.encode()); h.update(array_hash(a).encode())
    return h.hexdigest()


def measure(model, images, targets):
    model.eval(); rows, probs = [], []
    criterion = DiceBCELoss()
    with torch.no_grad():
        for i in range(len(images)):
            logits = model(images[i:i+1]); p = logits.sigmoid()[0, 0].numpy(); y = targets[i, 0].numpy() > .5
            if not np.isfinite(p).all():
                raise FloatingPointError("Nonfinite evaluation")
            mask = p >= .5; tp = int((mask & y).sum()); fp = int((mask & ~y).sum()); fn = int((~mask & y).sum())
            components, n = label(mask)
            fp_components = sum(not y[components == k].any() for k in range(1, n + 1))
            rows.append(dict(index=i, dice=2 * tp / max(1, 2 * tp + fp + fn), tp=tp, fp=fp, fn=fn,
                fp_components=int(fp_components), predicted_foreground=float(mask.mean()), reference_foreground=float(y.mean()),
                loss=float(criterion(logits, targets[i:i+1]))))
            probs.append(p)
    return dict(rows=rows, mean_dice=float(np.mean([r["dice"] for r in rows])),
                mean_loss=float(np.mean([r["loss"] for r in rows])),
                mean_fp_components=float(np.mean([r["fp_components"] for r in rows])),
                mean_predicted_foreground=float(np.mean([r["predicted_foreground"] for r in rows])),
                mean_reference_foreground=float(np.mean([r["reference_foreground"] for r in rows]))), np.array(probs)


def train_pair(images, targets, initial, plans, *, widths=(32, 64, 128, 256), epochs=2, count=13):
    """Actual five-arm CPU optimization used unchanged by synthetic tests and pilot."""
    if images.shape != targets.shape or images.ndim != 4 or images.shape[1] != 1 or len(images) % 2:
        raise ValueError("Expected complete paired one-channel batches")
    if not np.isfinite(images).all() or not np.isfinite(targets).all() or not np.isin(targets, [0, 1]).all():
        raise ValueError("Invalid pixels/targets")
    if set(plans) != set(ARMS) or any(len(plans[a]) != len(images) for a in ARMS):
        raise ValueError("Incomplete arm/membership protection plan")
    if epochs != 2:
        raise ValueError("Protocol is exactly two epochs")
    x, y = torch.from_numpy(images.copy()), torch.from_numpy(targets.copy())
    start_hash = state_hash(initial); results, checkpoints = {}, {}
    orders = [np.random.default_rng(SEED + epoch).permutation(len(x)).tolist() for epoch in range(1, epochs+1)]
    reference_stream = None
    for arm in ARMS:
        started = time.monotonic(); torch.manual_seed(SEED)
        model = UNet(1, channels=widths); model.load_state_dict(initial)
        bn = FrozenBNRunningStats(model); opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        if opt.state or state_hash(model.state_dict()) != start_hash:
            raise RuntimeError("Initial model/optimizer differs")
        criterion = DiceBCELoss(); initial_metrics, initial_probs = measure(model, x, y)
        best_loss, best_epoch = initial_metrics["mean_loss"], 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        best_opt = opt.state_dict(); best_report, best_probs = initial_metrics, initial_probs
        history = [dict(epoch=0, **initial_metrics)]; streams = []
        for epoch, order in enumerate(orders, 1):
            model.train(); bn.enforce(model)
            for step in range(len(order)//2):
                idx = order[step*2:step*2+2]; xb, yb = x[idx], y[idx]
                suppressor = ProtectedRSC([plans[arm][i] for i in idx], count=count)
                suppressor.set_epoch(epoch); suppressor.batch_idx=step; suppressor.set_target(yb)
                opt.zero_grad(set_to_none=True)
                logits = model(xb, suppress_fn=None if arm == "clean" else suppressor)
                loss = criterion(logits, yb)
                if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite forward/loss")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError("Nonfinite gradients")
                opt.step(); bn.assert_unchanged(model)
                if any(not torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError("Nonfinite parameters")
                gate = select_gated_indices(2, base_seed=SEED, epoch=epoch, batch_idx=step).tolist()
                drops = [[], []] if arm == "clean" else suppressor.actual_drops
                if arm != "clean":
                    if suppressor.last_stats["gated_indices"] != gate or any(len(drops[i]) != (count if i in gate else 0) or set(drops[i]) & set(plans[arm][idx[i]]) for i in range(2)):
                        raise RuntimeError("Gate/drop/protection invariant failed")
                streams.append(dict(epoch=epoch, step=step, indices=idx, input_sha256=array_hash(xb.numpy()),
                    target_sha256=array_hash(yb.numpy()), gate=gate, protected=[plans[arm][i] for i in idx],
                    drops=drops, training_loss=float(loss.detach())))
            metrics, probs = measure(model, x, y); bn.assert_unchanged(model)
            history.append(dict(epoch=epoch, **metrics))
            if metrics["mean_loss"] < best_loss:
                import copy
                best_loss, best_epoch, best_report, best_probs = metrics["mean_loss"], epoch, metrics, probs.copy()
                best_state = {k: v.clone() for k, v in model.state_dict().items()}; best_opt = copy.deepcopy(opt.state_dict())
        comparable = [{k: r[k] for k in ("epoch", "step", "indices", "input_sha256", "target_sha256", "gate")} for r in streams]
        if reference_stream is None: reference_stream = comparable
        if comparable != reference_stream or state_hash(initial) != start_hash:
            raise RuntimeError("Common streams or immutable initialization changed")
        final_state = {k: v.clone() for k, v in model.state_dict().items()}
        if state_hash(final_state) == start_hash:
            raise RuntimeError("No parameter update occurred")
        checkpoints[arm] = dict(best={**FLAGS, "model": best_state, "optimizer": best_opt, "epoch": best_epoch},
                               final={**FLAGS, "model": final_state, "optimizer": opt.state_dict(), "epoch": epochs})
        # Re-infer actual checkpoint states; both final and best must reproduce outputs.
        for state, expect in ((final_state, probs), (best_state, best_probs)):
            model.load_state_dict(state); bn.assert_unchanged(model); _, got = measure(model, x, y)
            if not np.array_equal(got, expect): raise RuntimeError("Checkpoint reinference differs")
        results[arm] = dict(history=history, initial=initial_metrics, best=best_report, final=metrics,
            best_epoch=best_epoch, final_epoch=epochs, updates=len(streams), streams=streams,
            initial_state_sha256=start_hash, final_state_sha256=state_hash(final_state),
            best_state_sha256=state_hash(best_state), bn_buffers_unchanged=True, optimizer_initially_empty=True,
            checkpoint_reinference_max_error=0., seconds=time.monotonic()-started,
            best_probabilities=best_probs, final_probabilities=probs)
        print(json.dumps(dict(arm=arm, updates=len(streams), train_best_dice=best_report["mean_dice"],
                             train_final_dice=metrics["mean_dice"], seconds=time.monotonic()-started)), flush=True)
    return results, checkpoints


def render_panels(out, images, targets, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for i, pid in enumerate(PIDS):
        fig, axs = plt.subplots(len(ARMS), 5, figsize=(12, 11))
        im, gt = images[i, 0], targets[i, 0] > .5; vmin, vmax = np.percentile(im, [1, 99])
        for row, arm in enumerate(ARMS):
            b = results[arm]["best_probabilities"][i] >= .5; p = results[arm]["final_probabilities"][i] >= .5
            err = np.zeros((*p.shape, 3)); err[p & gt] = [0, .8, 0]; err[p & ~gt] = [1, 0, 0]; err[~p & gt] = [0, .5, 1]
            for col, a in enumerate((im, gt, b, p, err)):
                axs[row, col].imshow(a, cmap="gray", vmin=vmin if col == 0 else 0, vmax=vmax if col == 0 else 1)
                axs[row, col].set_xticks([]); axs[row, col].set_yticks([])
                if row == 0: axs[row, col].set_title(("Actual input", "GT (full myoma)", "Best TRAIN loss", "Final epoch 2", "Final TP/FP/FN")[col])
            axs[row, 0].set_ylabel(arm)
        fig.suptitle(f"{pid}: slice {SLICES[i]} | TRAIN RESUBSTITUTION ONLY\nExploratory local Step4 mechanism pilot — no validation/clinical efficacy")
        fig.tight_layout(); fig.savefig(out / f"{pid}.png", dpi=110); plt.close(fig)


def run_actual():
    if shutil.disk_usage(ROOT).free < 6 * 1024**3:
        raise RuntimeError("Require >=6 GiB before bounded pilot; retain >=5")
    out = CAMPAIGN / "run_outputs" / IDENTITY
    out.mkdir(exist_ok=False)
    sources = (Path(__file__), CAMPAIGN / "STEP4_EXPLORATORY_PROTOCOL.md", ROOT / "tests/test_step4_exploratory.py",
               ROOT / "fibroid/model.py", ROOT / "fibroid/rsc_suppress.py", ROOT / "fibroid/frozen_bn.py", ROOT / "fibroid/losses.py")
    hashes = {str(p.relative_to(ROOT)): digest(read_bytes(p)) for p in sources}
    write_json(out / "STARTED.json", dict(identity=IDENTITY, source_hashes=hashes, paid_calls=0, provider_cost=0))
    try:
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        images, targets, w0, raw, normalized, sham, rows, proof = load_inputs()
        write_json(out / "inputs.json", proof)
        plans, diagnostics = analysis(raw, normalized, sham, rows)
        write_json(out / "ranking.json", diagnostics)
        results, checkpoints = train_pair(images, targets, w0, plans)
        for arm in ARMS:
            d = out / arm; d.mkdir()
            for selection in ("best", "final"):
                checkpoint = {**checkpoints[arm][selection], "arm": arm, "identity": IDENTITY, "w0_sha256": W0_SHA,
                              "source_hashes": hashes, "protection_plan": plans[arm]}
                with (d / f"{selection}.pt").open("xb") as f:
                    torch.save(checkpoint, f); f.flush(); os.fsync(f.fileno())
                actual = torch.load(d / f"{selection}.pt", weights_only=True, map_location="cpu")
                if state_hash(actual["model"]) != results[arm][f"{selection}_state_sha256"]:
                    raise RuntimeError("Actual saved checkpoint hash mismatch")
            write_json(d / "results.json", {k: v for k, v in results[arm].items() if not k.endswith("probabilities")})
        render_panels(out, images, targets, results)
        if {str(p.relative_to(ROOT)): digest(read_bytes(p)) for p in sources} != hashes:
            raise RuntimeError("Source changed during pilot")
        # Original numeric and pixel inputs are rebound; no old output changed.
        _, _, _, _, _, _, _, after = load_inputs()
        if after != proof: raise RuntimeError("Input provenance changed during pilot")
        if shutil.disk_usage(ROOT).free < 5 * 1024**3: raise RuntimeError("Disk reserve crossed")
        files = {str(p.relative_to(out)): digest(p.read_bytes()) for p in sorted(out.rglob("*")) if p.is_file()}
        write_json(out / "COMPLETE_LOCAL_PILOT.json", dict(identity=IDENTITY, status="COMPLETED_PENDING_INDEPENDENT_REVIEW",
            optimizer_updates_total=sum(r["updates"] for r in results.values()), arms=list(ARMS), patients=12,
            validation_test_pixels_read=0, paid_calls=0, files=files,
            summary={a: {k: r[k] for k in ("initial", "best", "final", "best_epoch", "final_epoch", "updates", "seconds")} for a, r in results.items()}))
    except BaseException as exc:
        write_json(out / "FAILED.json", dict(error=f"{type(exc).__name__}: {exc}", no_automatic_retry=True))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-local-pilot", action="store_true", required=True)
    parser.parse_args()
    run_actual()
