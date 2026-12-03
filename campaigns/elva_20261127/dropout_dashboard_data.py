"""Read-only presentation of the accepted resource smoke, never launch authority."""
import hashlib
import json
from pathlib import Path

SUPERVISOR_SHA = 'eb46c9a06eab3b13c1a27cd5ce45ae4ed863d53842273d29dcf705254920f5af'
COMPLETE_SHA = 'eeb02955207f19423c669c2c7bbe3c24a655295296cabae30afbc746bf01f303'
LEDGER_SHA = '3323fc47bd74390229a4406bcf53e20c72b85cf90d6d0ab78fece0dbff009ca3'
MAX_JSON_BYTES = 10 * 1024 * 1024


def bound_json(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError('Missing, aliased, or oversized resource evidence')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Resource evidence hash mismatch')
    return json.loads(raw)


def build_dropout_resource(out):
    """Pinned historical evidence only; do not infer current launch/budget approval."""
    out = Path(out)
    pending = {
        'accepted_resource_evidence': False,
        'efficacy_claim': False,
        'launch_approval': False,
        'status': 'full training NOT launched; resource acceptance unavailable',
        'note': 'Ordinary Dropout remains a mandatory gap. Source preparation or smoke submission is not a completed 12-epoch comparison.',
        'ledger': None,
    }
    try:
        review = bound_json(out / 'dropout_smoke_v1_supervisor_review.json', SUPERVISOR_SHA)
        bound_json(out / 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json', COMPLETE_SHA)
        ledger = bound_json(out / f'dropout_smoke_ledger_{LEDGER_SHA}.json', LEDGER_SHA)
        if (review.get('status') != 'bounded_dropout_resource_smoke_supervisor_checked'
                or review.get('execution') != 'dropout_smoke_v1'
                or review.get('efficacy_claim') is not False
                or review.get('launch_approval') is not False
                or review.get('smoke_artifact_sha256') != COMPLETE_SHA
                or review.get('ledger_sha256') != LEDGER_SHA):
            raise ValueError('Resource evidence identity mismatch')
        proposal = review['resource_proposal']
        return {
            **pending,
            'accepted_resource_evidence': True,
            'supervisor_sha256': SUPERVISOR_SHA,
            'ledger_sha256': LEDGER_SHA,
            'status': 'resource smoke reviewed; full training NOT launched — budget approval pending',
            'note': ('8-update resource measurement only, not efficacy. Full pair+audit '
                     f"~{proposal['compute_io_plus_network_allowance_seconds']/3600:.1f}h estimate / "
                     f"${proposal['conservative_reservation_usd']:.2f} bounded reserve. "
                     'Await explicit numeric budget authorization and final implementation review. '
                     'Proposed $150 cumulative cap is not an authorization. Mandatory before optional MeanTeacher.'),
            'ledger': ledger,
            'snapshot': '2026-12-01 08:11 UTC resource review; conservative allocations, not invoice',
        }
    except (OSError, ValueError, KeyError, TypeError):
        return pending
