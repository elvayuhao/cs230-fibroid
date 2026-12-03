import numpy as np

from fibroid.validation_report import patient_record, summarize_records


def test_fixed_threshold_diagnostics():
    truth = np.zeros((3, 10, 10), dtype=bool)
    truth[1, 1:3, 1:3] = True
    truth[1, 6:9, 6:9] = True
    prob = np.zeros(truth.shape)
    prob[1, 1:3, 1:3] = .8
    prob[0, 9, 0] = .9
    record = patient_record("synthetic", prob, truth, 4)
    summary = summarize_records([record], 4)
    assert summary["val_best/lesion_recall"] == .5
    assert summary["val_best/small_voxel_proxy_recall"] == 1
    assert summary["val_best/false_positives_per_patient"] == 1


def test_empty_lesions_not_perfect_recall():
    truth = np.zeros((2, 4, 4), dtype=bool)
    summary = summarize_records([patient_record("empty", truth.astype(float), truth, None)], None)
    assert summary["val_best/lesion_recall"] is None
    assert summary["val_best/patient_dice"] == 1
