"""Independent integration guards; local synthetic checks, no paid job."""
import copy
import json
from pathlib import Path

import torch

from campaigns.elva_20261127 import dropout_smoke_worker as worker
from campaigns.elva_20261127 import dropout_resource_bounds as bounds
from campaigns.elva_20261127 import dropout_resource_plan as arithmetic

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_setup_matches_preserved_parent_compute_flags():
    parent = json.loads((ROOT / 'campaigns/elva_20261127/run_outputs/remote/paired_repair_v2/results/control/config.json').read_text())
    original = {key: getattr(torch.backends.cudnn, key) for key in ('allow_tf32', 'benchmark', 'deterministic')}
    matmul = torch.backends.cuda.matmul.allow_tf32
    threads = torch.get_num_threads()
    try:
        worker.apply_deterministic_runtime()
        actual = worker.runner.measured_compute()
        for key in ('cudnn_allow_tf32', 'cudnn_benchmark', 'cudnn_deterministic', 'matmul_allow_tf32'):
            assert actual[key] == parent['compute'][key], key
    finally:
        for key, value in original.items():
            setattr(torch.backends.cudnn, key, value)
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.set_num_threads(threads)


def test_worker_logging_bound_consumed_without_mutating_evidence(monkeypatch):
    evidence = {'private_logging_bound': worker.private_logging_bound()}
    before = copy.deepcopy(evidence)
    def proposal(translated, ledger):
        assert translated['private_logging_seconds'] == 3060
        return {'components_seconds': {'private_logging_seconds': 3060},
                'measured_extrapolation_seconds': 3060}
    monkeypatch.setattr(arithmetic, 'estimate_from_reviewed_smoke', proposal)
    result = bounds.estimate_with_logging_deadlines(evidence, {})
    assert result['private_logging_was_measured'] is False
    assert evidence == before
