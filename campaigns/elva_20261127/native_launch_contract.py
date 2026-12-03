"""Fail-closed contract for ONE resource-smoke call; not production training."""
from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_resource_smoke as smoke

TIMEOUT=1800
STARTUP=300
RESERVE=(TIMEOUT+STARTUP)/3600*2+.5
JOB='20261130_'+smoke.NAME
PREFIX='campaigns/elva_20261127/'
NAMES=('native_pipeline.py','native_runner.py','native_training_core.py','native_store.py',
       'native_patches.py','native_artifact_audit.py','audit_native.py','native_resource_smoke.py',
       'native_launch_contract.py','modal_native_smoke.py','launch_native_smoke.py',
       'efficiency_runner.py','audit_pilot.py','budget_v2.py')
FILES=tuple(PREFIX+name for name in NAMES)
REQUIRED=('paired_repair_v2/results/split_ids.json',
          'efficiency_random_v1/EFFICIENCY_AUDIT.json',
          'efficiency_random_v1/EFFICIENCY_COMPLETE.json')


def check_review(review,files,*,tests=None,junit_sha=None):
    """Exact reviewed execution inventory, not arbitrary user-provided paths."""
    if (review.get('status')!='approved_native_resource_smoke' or review.get('execution')!=smoke.NAME
            or review.get('protocol')!=q.PROTOCOL or review.get('smoke_steps')!=smoke.SMOKE_STEPS
            or review.get('max_cache_bytes')!=smoke.MAX_CACHE_BYTES
            or review.get('training_source_sha256')!=q.TRAINING_SHA
            or review.get('source_files')!=files or set(files)!=set(FILES)
            or review.get('reservation_max_usd')!=RESERVE or review.get('timeout_seconds')!=TIMEOUT
            or review.get('startup_seconds')!=STARTUP or review.get('invocation')!='spawn'
            or review.get('test_pixels_loaded')!=0 or review.get('user_authorized_continuation') is not True
            or review.get('resources')!={'gpu':'A10G','cpu_max':4,'ram_max_mib':16384,'retries':0}
            or set(review.get('required_evidence',{}))!=set(REQUIRED)
            or review.get('split_file_sha256')!=review['required_evidence'][REQUIRED[0]]
            or not isinstance(review.get('tests_passed'),int) or review['tests_passed']<433
            or review.get('tests_failed')!=0 or review.get('tests_skipped')!=0):
        raise ValueError('Native smoke review/source/budget/protocol mismatch')
    if (tests is not None and tests!=review['tests_passed']) or (junit_sha is not None and junit_sha!=review.get('test_report_sha256')):
        raise ValueError('Native smoke full test evidence changed')
    for sha in [*files.values(),*review['required_evidence'].values(),review.get('test_report_sha256')]:
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('Native smoke hash malformed')


def check_prior(root,review):
    for relative,sha in review['required_evidence'].items():
        if q.patches.file_hash(q.child(root,relative))!=sha:
            raise ValueError('Native smoke prior evidence changed')
    audit=q.read(q.child(root,REQUIRED[1]))
    if audit.get('status')!='efficiency_artifacts_passed':
        raise ValueError('Completed efficiency audit required')


def check_apps_idle(apps):
    if not isinstance(apps,list):raise ValueError('Modal app inventory required')
    for app in apps:
        if app.get('state')!='stopped' or str(app.get('tasks'))!='0':
            raise RuntimeError('Active or uncertain app: no native smoke overlap')


def check_previous_publication(verified,audit_sha):
    if (verified.get('status')!='live_readback_verified' or verified.get('state')!='finished'
            or verified.get('execution')!='efficiency_random_v1' or verified.get('audit_sha256')!=audit_sha
            or verified.get('history_rows')!=14 or verified.get('table_rows')!={
                'comparison/metrics':8,'comparison/paired_Dice_vs100':6,'comparison/paired_patients':288}
            or [r.get('arm') for r in verified.get('native_runs',[])]!=['labels10','labels25','labels50','labels100']
            or any(r.get('state')!='finished' for r in verified.get('native_runs',[]))):
        raise ValueError('Preceding efficiency audit/publication readback required')
