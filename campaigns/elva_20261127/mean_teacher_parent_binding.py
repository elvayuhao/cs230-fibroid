"""Read-only accepted labels25 stream/runtime binding for future Mean Teacher.

No pixel/checkpoint decode, optimizer, network, writes or launch authority.
Production mount identity must be verified separately before calling this helper.
Hashes freeze the independently accepted efficiency_random_v1 artifacts, not a
new runtime-generated baseline. Runtime equality never substitutes for replay.
"""
import copy
import hashlib
import json
from pathlib import Path

from fibroid.paired_continuation import json_sha
from campaigns.elva_20261127.mean_teacher_data import (
    ACCEPTED_FILE_SHA256, ACCEPTED_MODEL_TENSOR_SHA256,
)

BOUND_FILES = {
    "EFFICIENCY_AUDIT.json": ACCEPTED_FILE_SHA256["EFFICIENCY_AUDIT.json"],
    "results/labels25/config.json": ACCEPTED_FILE_SHA256["results/labels25/config.json"],
    "results/labels25/history.json": "79f2fac55aed23c2ed0adac3274a1b4677b381d66024f4358b50e7cad9b83c9a",
    "results/labels25/streams/epoch_01.json": "51c6460612b67435c4c11f5feb7dc0e47260ea80d733027545da009ffed5bfd3",
    "results/labels25/streams/epoch_02.json": "199d292c68f524999929f47a39699ceaf847029f91f8af36430f19a662a02484",
    "results/labels25/streams/epoch_03.json": "de5bfedca7b1674e211bce55356799fdf36f0666efc936a2a3d718ae536bbcc9",
    "results/labels25/streams/epoch_04.json": "aba21db5e2272c2ecbc5d78c44a6fd464a6f56a13a17b113890dc0ccd5aacaf2",
    "results/labels25/streams/epoch_05.json": "ab3ddf658a083caf5d945a9cab0d192e59520e9767241760f4eb3449366a1cb4",
    "results/labels25/streams/epoch_06.json": "ed3ac2a31b8bd7a89aa0e2b00d78b9615547f509825681dbaccd5648caa37c5e",
    "results/labels25/streams/epoch_07.json": "39809f65e90aab4524101bcdd0a78eb39b880c26c6fb408e5516ad3bccb8a600",
    "results/labels25/streams/epoch_08.json": "ce9a0be1b2c4a0b25765fb00fa4c836e5143ca54df7d7736df442f97c7544307",
    "results/labels25/streams/epoch_09.json": "8c2b90ecf73c69102dc46b18099dab0edbabfaeb237393d8d9d86a3d6dc32cad",
    "results/labels25/streams/epoch_10.json": "798360baabc1c455ef94b8b908754f20ad6ec4c8cd6acdf82a28ad313bf5eb4b",
    "results/labels25/streams/epoch_11.json": "8910ad8eafd23634e3e0d6be221effbaf1dbefbcff4d55ec23e0f166492bf29b",
    "results/labels25/streams/epoch_12.json": "6e1c07db24264788f9223a62f67ec004887b53015f9b3d30f5e30abcf65b98bd",
}
MAX_FILE_BYTES = 4 * 1024**2


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _bound_json(root, relative):
    candidate = root
    for part in Path(relative).parts:
        candidate = candidate / part
        require(not candidate.is_symlink(), "Parent evidence child symlink")
    require(candidate.is_file(), "Missing parent evidence: " + relative)
    require(candidate.resolve(strict=True).is_relative_to(root), "Parent evidence escaped")
    require(candidate.stat().st_size <= MAX_FILE_BYTES, "Parent evidence file too large")
    raw = candidate.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BOUND_FILES[relative],
            "Parent evidence hash mismatch: " + relative)
    return json.loads(raw)


def load_parent_binding(evidence_root):
    """Bind all 3492 original batches before future data decoding/training."""
    root = Path(evidence_root)
    require(root.is_absolute() and root.resolve(strict=True) == root,
            "Pass a separately reviewed canonical parent root")
    require(root.is_dir() and not root.is_symlink(), "Invalid parent evidence root")
    audit = _bound_json(root, "EFFICIENCY_AUDIT.json")
    require(audit.get("status") == "efficiency_artifacts_passed"
            and audit.get("execution") == "efficiency_random_v1", "Parent audit not accepted")
    cfg = _bound_json(root, "results/labels25/config.json")
    require(cfg.get("initialization_sha256") == ACCEPTED_MODEL_TENSOR_SHA256
            and cfg.get("initialization") == "random" and cfg.get("pretrained") is False,
            "Parent initialization is not accepted RANDOM state")
    groups = [cfg[k] for k in ("train_ids", "unused_training_ids", "validation_ids", "test_not_loaded")]
    require(tuple(map(len, groups)) == (51, 153, 36, 60), "Parent label partition")
    require(len(set(pid for group in groups for pid in group)) == 300, "Parent split overlaps")
    require(cfg.get("epochs") == 12 and cfg.get("steps_per_epoch") == 291
            and cfg.get("batch_size") == 16, "Parent update budget")
    require(isinstance(cfg.get("environment"), dict) and cfg["environment"]
            and isinstance(cfg.get("compute"), dict) and cfg["compute"], "Parent runtime missing")
    history = _bound_json(root, "results/labels25/history.json")
    require([r.get("epoch") for r in history] == list(range(1, 13)), "Parent epoch coverage")
    streams = {}
    for epoch, hist in enumerate(history, 1):
        rows = _bound_json(root, f"results/labels25/streams/epoch_{epoch:02d}.json")
        require(hist.get("steps") == len(rows) == 291, "Parent batch count")
        require(hist.get("stream_sha256") == json_sha(rows), "Parent stream/report mismatch")
        for step, row in enumerate(rows):
            require(row.get("epoch") == epoch and row.get("step") == step,
                    "Parent batch cursor")
            ids = row.get("identities", [])
            require(len(ids) == len(row.get("indices", [])) == 16, "Parent batch size")
            require(all(len(item) == 2 and item[0] in cfg["train_ids"]
                        and type(item[1]) is int and item[1] >= 0 for item in ids),
                    "Parent batch includes non-labeled identity")
        streams[str(epoch)] = rows
    return {"status": "accepted_parent_metadata_bound_not_launch_approval",
            "config": copy.deepcopy(cfg), "history": history,
            "parent_labeled_streams": streams, "file_sha256": copy.deepcopy(BOUND_FILES),
            "initialization_sha256": ACCEPTED_MODEL_TENSOR_SHA256,
            "writes": False, "pixels_decoded": False, "launch_approval": False}


def verify_parent_runtime(binding, *, environment, compute):
    """Exact historical backend/compute match; no platform drift override."""
    require(binding.get("status") == "accepted_parent_metadata_bound_not_launch_approval",
            "Unbound parent metadata")
    require(environment == binding["config"]["environment"], "Parent environment mismatch")
    require(compute == binding["config"]["compute"], "Parent compute mismatch")
    return {"runtime_matches_parent": True, "input_replay_still_required": True}
