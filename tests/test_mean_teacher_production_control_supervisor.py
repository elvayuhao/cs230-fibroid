"""Independent production-shaped control guards; no training or network."""
import copy

from campaigns.elva_20261127 import mean_teacher_runner as runner
from campaigns.elva_20261127 import mean_teacher_wandb as sink
from fibroid.model import UNet


def control_config():
    return {
        **copy.deepcopy(runner.PRODUCTION_DEFAULTS),
        "execution": sink.EXECUTION, "arm": "supervised_control",
        "consistency_max_weight": 0.0,
        "initialization_sha256": sink.INITIAL_SHA,
        "enforce_production_identity": True, "enforce_production_counts": True,
        "train_ids": [f"train_{i}" for i in range(51)],
        "unused_training_ids": [f"unused_{i}" for i in range(153)],
        "validation_ids": [f"val_{i}" for i in range(36)],
        "test_not_loaded": [f"test_{i}" for i in range(60)],
    }


def test_real_production_control_config_accepted_before_training():
    cfg = control_config()
    initial = UNet(1, channels=tuple(cfg["model_channels"])).state_dict()
    cfg["initialization_sha256"] = runner.parameter_digest(initial)
    runner.validate_protocol_config(cfg, initial)


def test_private_sink_accepts_zero_weight_production_control(tmp_path, monkeypatch):
    # The logger now verifies both fixed roots before config checks. Bind the
    # complete synthetic mount instead of only replacing its output leaf.
    volume = (tmp_path / "volume").resolve()
    volume.mkdir()
    logical = tmp_path / "runs"
    logical.symlink_to(volume, target_is_directory=True)
    monkeypatch.setattr(sink, "REVIEWED_LOGICAL_RUNS_ROOT", logical)
    monkeypatch.setattr(sink, "APPROVED_CANONICAL_RUNS_ROOT", volume)
    monkeypatch.setattr(sink, "OUTPUT_ROOT", logical / sink.OUTPUT_RELATIVE)
    monkeypatch.setattr(sink, "CANONICAL_OUTPUT_ROOT", volume / sink.OUTPUT_RELATIVE)
    cfg = control_config()
    out = sink.OUTPUT_ROOT / cfg["arm"]
    out.mkdir(parents=True)
    sink.validate_config(out, cfg)
