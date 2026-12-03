"""Proposal from independently reviewed real smoke + enforced logging deadlines.

This supplements, never rewrites, the prior all-measured planner. Network
upload duration is NOT pretended to be observed by an offline smoke. The exact
review-bound bounded sink provides a separate 3060-second pair allowance.
No ledger writes, launches, source edits or spending authority.
"""
import copy
from pathlib import Path

from campaigns.elva_20261127 import dropout_resource_plan as arithmetic
from campaigns.elva_20261127 import dropout_bounded_sink as limits
from fibroid import paired_continuation as p


def estimate_with_logging_deadlines(evidence, ledger):
    bound = evidence.get('private_logging_bound', {})
    expected = {
        'kind': 'enforced_unix_wall_deadlines_not_measured_upload_time',
        'source_sha256': p.file_sha256(Path(limits.__file__)),
        'init_seconds': 180, 'epoch_log_seconds': 30,
        'epoch_log_calls_per_arm': 13, 'finish_seconds': 900,
        'failure_cleanup_seconds': 60, 'arms': 2,
        'pair_allowance_seconds': limits.maximum_pair_logging_seconds(),
    }
    if bound != expected or limits.maximum_pair_logging_seconds() != 3060:
        raise ValueError('Exact reviewed enforced private logging allowance required')
    if 'private_logging_seconds' in evidence:
        raise ValueError('Do not mislabel a wall allowance as observed private upload time')
    # Delegate unchanged conservative arithmetic/real-data/resources/ledger
    # guards. This one translated term is an explicit worst-case allowance,
    # never written back to the original evidence as a measured observation.
    translated = copy.deepcopy(evidence)
    translated['private_logging_seconds'] = bound['pair_allowance_seconds']
    result = arithmetic.estimate_from_reviewed_smoke(translated, ledger)
    components = result['components_seconds']
    seconds = components.pop('private_logging_seconds')
    components['private_logging_enforced_wall_allowance_seconds'] = seconds
    total = result.pop('measured_extrapolation_seconds')
    result.update({
        'measured_compute_io_extrapolation_seconds': total - seconds,
        'compute_io_plus_network_allowance_seconds': total,
        'private_logging_was_measured': False,
        'private_logging_bound': copy.deepcopy(bound),
        'requires_exact_bounded_sink_in_worker': True,
        'launch_approval': False,
    })
    return result
