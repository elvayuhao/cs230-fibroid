"""Pure Dropout runtime/reserve arithmetic; no training, network or ledger writes.

Accepts independently reviewed REAL resource-smoke observations only. This
planner cannot approve a launch: source binding, actual smoke artifact audit,
fresh app/output checks, ledger reservation and wrapper review remain separate.
The historical conservative $2/hour + $0.50 overhead policy is an allocation,
not a current Modal price or provider invoice.
"""
import math

from campaigns.elva_20261127 import budget_v2

ARMS = ('control', 'ordinary_dropout')
EPOCHS = 12
STEPS = 291
STARTUP = 300
USD_PER_HOUR = 2.0
OVERHEAD_USD = .5
HEADROOM_FACTOR = 2.0
FIXED_HEADROOM_SECONDS = 600
REQUIRED_STAGES = {
    # Sequential runner: pair preflight, then each arm repeats its own preflight.
    'input_preflight_epoch_seconds': 3 * EPOCHS,
    # Includes CPU mask generation, train forward/backward/step, in-step mask audit.
    'update_seconds': EPOCHS * STEPS,
    # epoch0, twelve epochs, and validation-selected best re-evaluation.
    'validation_all_36_seconds': EPOCHS + 2,
    'export_all_824_slices_seconds': 2,
    # Independent final artifact audit, every saved batch/mask and both checkpoints.
    'audit_input_and_mask_batch_seconds': EPOCHS * STEPS,
    'audit_infer_all_36_seconds': 2,
    # Conservative worst case: epoch0 best plus best+last at every epoch.
    'checkpoint_write_seconds': 2 * EPOCHS + 1,
}
GLOBAL_STAGES = (
    'load_and_verify_all_240_seconds',
    'audit_reload_and_verify_all_240_seconds',
    'audit_w0_all_36_seconds',
    'artifact_hash_and_decode_seconds',
    'private_logging_seconds',
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite_positive(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            'Positive finite measured timing required: ' + label)
    return float(value)


def sha256(value):
    return (type(value) is str and len(value) == 64
            and all(ch in '0123456789abcdef' for ch in value))


def estimate_from_reviewed_smoke(evidence, ledger):
    """Return a conservative proposal, NEVER reserve, amend, or launch.

    Timing stages may conservatively overlap. They must not omit hashing,
    exported images, private logging, or full independent final re-inference.
    Per-update observations must come from >=8 real updates PER ARM with pinned
    full production geometry/resources. Whole-data stages must actually cover
    the stated cases/slices; extrapolated synthetic timings are rejected.
    """
    require(evidence.get('kind') == 'reviewed_real_dropout_resource_smoke',
            'Real-data reviewed resource smoke required, not synthetic timing')
    require(evidence.get('source_binding_verified') is True
            and evidence.get('artifact_audit_passed') is True
            and evidence.get('smoke_weights_reused') is False,
            'Reviewed source/artifact evidence and no smoke-weight reuse required')
    require(sha256(evidence.get('review_sha256'))
            and sha256(evidence.get('smoke_artifact_sha256')),
            'Actual immutable smoke/review hashes required')
    require(evidence.get('resources') == {
        'gpu': 'A10G', 'cpu_max': 4, 'ram_max_mib': 16384, 'retries': 0},
        'Unmatched resource timing')
    require(evidence.get('counts') == {
        'train': 204, 'validation': 36, 'unopened_test': 60,
        'validation_slices': 824, 'test_pixels_loaded': 0,
        'batch_size': 16, 'input_shape': [1, 256, 256]}, 'Wrong measured workload')
    require(set(evidence.get('arms', {})) == set(ARMS), 'Both measured arms required')
    components = {}
    for arm in ARMS:
        data = evidence['arms'][arm]
        require(type(data.get('measured_updates')) is int and data['measured_updates'] >= 8,
                'At least eight actual measured updates per arm required')
        for stage, multiplier in REQUIRED_STAGES.items():
            timing = finite_positive(data.get(stage), arm + '/' + stage)
            components[arm + '/' + stage] = timing * multiplier
    for stage in GLOBAL_STAGES:
        components[stage] = finite_positive(evidence.get(stage), stage)
    peak_ram = finite_positive(evidence.get('peak_ram_mib'), 'peak_ram_mib')
    require(peak_ram <= .8 * 16384, 'Insufficient measured RAM headroom')
    disk_required = finite_positive(evidence.get('projected_output_bytes'), 'output_bytes')
    disk_available = finite_positive(evidence.get('cloud_free_bytes'), 'cloud_free_bytes')
    require(disk_available >= disk_required * 2 + 5 * 1024**3,
            'Insufficient measured cloud storage headroom')
    base = math.fsum(components.values())
    timeout = math.ceil((base * HEADROOM_FACTOR + FIXED_HEADROOM_SECONDS) / 60) * 60
    reserve = (timeout + STARTUP) / 3600 * USD_PER_HOUR + OVERHEAD_USD
    budget_v2.validate_authority(ledger)
    spent, reserved = budget_v2.totals(ledger)
    require(not any(row.get('open') for row in ledger['reservations']),
            'Previous reservation still open')
    require(abs(ledger.get('estimated_spent_usd', -1) - spent) < 1e-6
            and abs(ledger.get('reserved_usd', -1) - reserved) < 1e-6
            and abs(ledger.get('remaining_operating_usd', -1)
                    - (budget_v2.CAP - spent - reserved)) < 1e-6,
            'Ledger summary mismatch; never repair/reset here')
    remaining = budget_v2.CAP - spent - reserved
    return {
        'status': 'resource_estimate_only_not_launch_approval',
        'components_seconds': components,
        'measured_extrapolation_seconds': base,
        'candidate_timeout_seconds': timeout,
        'startup_seconds': STARTUP,
        'conservative_reservation_usd': reserve,
        'settled_usd': spent,
        'reserved_usd': reserved,
        'remaining_operating_usd': remaining,
        'fits_operating_cap': reserve <= remaining + 1e-8,
        'operating_shortfall_usd': max(0., reserve - remaining),
        'buffer_used_usd': 0.,
        'launch_approval': False, 'writes': False, 'network': False,
        'note': 'Conservative allocation, not provider invoice; fresh identity/reserve review still required.',
    }
