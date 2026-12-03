"""Fixed-threshold validation diagnostics; never used to read outer-test labels."""

import numpy as np

from .metrics import dice_score, false_positive_counts, label_lesions, lesion_scores


def training_size_cutoff(cases):
    """Training-only lower-quartile voxel-count proxy, NOT a clinical size cutoff."""
    sizes = []
    for case in cases:
        labels, _ = label_lesions(case["myoma"].numpy())
        sizes.extend(np.bincount(labels.ravel())[1:].tolist())
    return float(np.quantile(sizes, 0.25)) if sizes else None


def patient_record(patient_id, probability, truth, small_cutoff):
    lesions = [
        {"voxels": size, "score": score, "detected": score >= 0.5,
         "small_voxel_proxy": small_cutoff is not None and size <= small_cutoff}
        for size, score in lesion_scores(probability, truth)
    ]
    return {
        "id": patient_id,
        "dice": dice_score(probability >= 0.5, truth),
        "false_positives": false_positive_counts(probability, truth, [0.5])[0],
        "lesions": lesions,
    }


def summarize_records(records, small_cutoff):
    lesions = [lesion for record in records for lesion in record["lesions"]]
    small = [lesion for lesion in lesions if lesion["small_voxel_proxy"]]
    recall = lambda rows: float(np.mean([r["detected"] for r in rows])) if rows else None
    return {
        "val_best/patient_dice": float(np.mean([r["dice"] for r in records])),
        "val_best/lesion_recall": recall(lesions),
        "val_best/small_voxel_proxy_recall": recall(small),
        "val_best/false_positives_per_patient": float(np.mean([r["false_positives"] for r in records])),
        "val_best/n_lesions": len(lesions),
        "val_best/n_small_voxel_proxy": len(small),
        "small_voxel_cutoff_from_training_q25": small_cutoff,
        "threshold": 0.5,
        "detection_rule": "At least 10% of a reference 3D component overlaps predicted foreground",
        "caution": "Voxel-count quartile is an exploratory proxy, not clinical small-fibroid size. FP includes single voxels.",
    }


def make_validation_report(model, cases, training_cases, n_slices, device, predict, run=None):
    cutoff = training_size_cutoff(training_cases)
    records, overlays = [], []
    for case in cases:
        prob = predict(model, case, n_slices, device)
        truth = case["myoma"].numpy()
        records.append(patient_record(case["id"], prob, truth, cutoff))
        if run is not None and len(overlays) < 3:
            import wandb
            # Identical patient ordering and GT-largest slice for every arm.
            z = int(truth.sum(axis=(1, 2)).argmax())
            image = case["image"][z].float().numpy()
            image = (image - image.min()) / max(float(image.max() - image.min()), 1e-8)
            overlays.append(wandb.Image(image, caption=f"{case['id']} slice {z}; GT-largest slice",
                masks={"ground_truth": {"mask_data": truth[z].astype(np.uint8), "class_labels": {0: "background", 1: "fibroid"}},
                       "prediction": {"mask_data": (prob[z] >= .5).astype(np.uint8), "class_labels": {0: "background", 1: "fibroid"}}}))
    summary = summarize_records(records, cutoff)
    if run is not None:
        for key, value in summary.items():
            if isinstance(value, (int, float)):
                run.summary[key] = value
        run.log({"val_best/overlays": overlays})
    return {"summary": summary, "patients": records, "split": "validation"}
