"""Fixed production mount/data composition for future Mean Teacher; no launch.

Volume identities were resolved read-only through existing Modal names. The
expected provider mount paths must still be checked INSIDE a future container
before any patient decode. No inferred caller root, configurable binding bypass,
network, writes, optimizer or runtime-setting changes are exposed here.
"""
from pathlib import Path

from campaigns.elva_20261127 import mean_teacher_data as data
from campaigns.elva_20261127 import mean_teacher_parent_binding as parent
from campaigns.elva_20261127.mean_teacher_mount_contract import (
    resolve_reviewed_mount_child, verify_reviewed_mount_roots,
)

INPUT_VOLUME_ID = "vo-1IlimGZlMdtEohNPW4b0Af"
OUTPUT_VOLUME_ID = "vo-8YwJhQf3TIVnwSXuB37IAH"
LOGICAL_DATA = Path("/data")
LOGICAL_RUNS = Path("/runs")
CANONICAL_DATA = Path("/__modal/volumes") / INPUT_VOLUME_ID
CANONICAL_RUNS = Path("/__modal/volumes") / OUTPUT_VOLUME_ID
EVIDENCE_RELATIVE = "elva_campaign_20261127/efficiency_random_v1"
INVENTORY_RELATIVE = "elva_campaign_20261127/paired_repair_v2/results/cache_inventory.json"


def _directory(root, relative):
    cursor = root
    for part in relative.split("/"):
        cursor = cursor / part
        if cursor.is_symlink() or not cursor.is_dir():
            raise RuntimeError("Production descendant must be a non-symlink directory")
    if cursor.resolve(strict=True) != cursor:
        raise RuntimeError("Production directory is not canonical")
    return cursor


def verified_production_roots():
    """Verify independently fixed mount identities and every parent artifact path."""
    proofs = {}
    for key, logical, canonical in (
            ("input", LOGICAL_DATA, CANONICAL_DATA),
            ("output", LOGICAL_RUNS, CANONICAL_RUNS)):
        proofs[key] = verify_reviewed_mount_roots(
            requested_root=logical, reviewed_logical_root=logical,
            approved_canonical_root=canonical)
        if not canonical.is_dir():
            raise RuntimeError("Production volume root must be a directory")
    cache = _directory(CANONICAL_DATA, "cache256")
    evidence = _directory(CANONICAL_RUNS, EVIDENCE_RELATIVE)
    # Strictly inspect every descendant, including within-volume child aliases.
    for rel in set(data.ACCEPTED_FILE_SHA256) | set(parent.BOUND_FILES):
        child = EVIDENCE_RELATIVE + "/" + rel
        _directory(CANONICAL_RUNS, str(Path(child).parent))
        resolve_reviewed_mount_child(
            requested_root=LOGICAL_RUNS, reviewed_logical_root=LOGICAL_RUNS,
            approved_canonical_root=CANONICAL_RUNS, relative_child=child)
    _directory(CANONICAL_RUNS, str(Path(INVENTORY_RELATIVE).parent))
    inventory = resolve_reviewed_mount_child(
        requested_root=LOGICAL_RUNS, reviewed_logical_root=LOGICAL_RUNS,
        approved_canonical_root=CANONICAL_RUNS, relative_child=INVENTORY_RELATIVE)
    return {"evidence": evidence, "cache": cache,
            "inventory": Path(inventory["child_path"]), "mount_proof": proofs}


def prepare_production_data(*, environment, compute):
    """Bind parent/runtime BEFORE all pixel/init decode, then use unchanged loader.

    The future immutable worker must obtain environment/compute from its actual
    runtime, not the parent JSON. This helper verifies equality; it is not proof
    that an arbitrary caller measured those arguments correctly.
    """
    roots = verified_production_roots()
    binding = parent.load_parent_binding(roots["evidence"])
    runtime = parent.verify_parent_runtime(binding, environment=environment, compute=compute)
    loaded = data.mean_teacher_data_preflight(
        roots["evidence"], roots["cache"], roots["inventory"],
        bindings=data.PRODUCTION_BINDINGS)
    if loaded["config"] != binding["config"]:
        raise RuntimeError("Parent/data configuration changed between verification passes")
    if loaded["provenance"]["model_tensor_sha256"] != binding["initialization_sha256"]:
        raise RuntimeError("Parent/data initialization disagreement")
    return {**loaded, "parent_binding": binding, "runtime_proof": runtime,
            "mount_proof": roots["mount_proof"], "launch_approval": False}
