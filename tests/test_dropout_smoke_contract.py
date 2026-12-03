"""Pure contract/AST checks. Never imports or launches Modal functions."""
import ast
import copy
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_smoke_contract as c


def review():
    files = {name: 'a' * 64 for name in c.FILES}
    return dict(status='approved_bounded_dropout_resource_smoke', execution=c.NAME,
        training_source_sha256=c.parent.SOURCE, source_files=files, required_evidence=c.PRIOR,
        resources=c.RESOURCES, timeout_seconds=1800, startup_seconds=300,
        reservation_max_usd=c.RESERVE, updates_per_arm=8, arms=list(c.runner.ARMS),
        production_protocol=c.runner.PRODUCTION_FIXED, user_authorized_continuation=True,
        include_source=False, invocation='spawn', test_pixels_loaded=0,
        smoke_weights_reused=False, network_uploads=False, efficacy_claim=False,
        tests_passed=389, tests_failed=0, tests_errors=0, tests_skipped=0,
        test_report_sha256='b' * 64, independent_source_review_sha256='c' * 64)


def test_exact_review_and_bounded_allocation():
    value = review()
    c.check_review(value, value['source_files'], tests=389, junit_sha='b' * 64)
    assert c.RESERVE == pytest.approx(1.6666666666666667)
    assert len(c.FILES) == len(set(c.FILES)) == 17


@pytest.mark.parametrize('key,value', [
    ('updates_per_arm', 291), ('include_source', True), ('network_uploads', True),
    ('smoke_weights_reused', True), ('efficacy_claim', True), ('tests_skipped', 1),
    ('tests_errors', 1), ('tests_passed', 388), ('timeout_seconds', 3600),
    ('reservation_max_usd', 1), ('execution', 'ordinary_dropout_v1'),
    ('independent_source_review_sha256', None), ('required_evidence', {}),
])
def test_review_drift(key, value):
    item = copy.deepcopy(review())
    item[key] = value
    with pytest.raises(ValueError):
        c.check_review(item, item['source_files'])


def test_missing_or_extra_runtime_file():
    item = review()
    for files in ({}, {**item['source_files'], 'unreviewed.py': 'a' * 64}):
        with pytest.raises(ValueError):
            c.check_review(item, files)


@pytest.mark.parametrize('apps', [[{'state': 'detached', 'tasks': '1'}],
                                 [{'state': 'stopped', 'tasks': '1'}], {}, [None]])
def test_no_active_or_ambiguous_app(apps):
    with pytest.raises(ValueError):
        c.check_idle(apps)


def test_idle():
    c.check_idle([{'state': 'stopped', 'tasks': '0'}])


def ledger():
    item = c.budget_v2.amendment({'entries': [{'estimated_usd': 30.}], 'reservations': [],
        'estimated_spent_usd': 30., 'reserved_usd': 0., 'remaining_operating_usd': 10.}, 'd' * 64)
    item['entries'].append({'estimated_usd': 54., 'job': 'prior'})
    item['reservations'].append({'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
                                 'timeout_s': c.TIMEOUT + c.STARTUP})
    return c.budget_v2.refresh(item)


def test_only_exact_open_reservation():
    item = ledger()
    assert c.check_open_reservation(item)
    changed = copy.deepcopy(item)
    changed['reservations'][0]['job'] = 'other'
    with pytest.raises(ValueError):
        c.check_open_reservation(changed)
    changed = copy.deepcopy(item)
    changed['entries'].append({'job': c.JOB, 'estimated_usd': 0.})
    with pytest.raises(ValueError):
        c.check_open_reservation(changed)


def test_wrapper_readonly_input_no_sdk_secret_no_import_launch():
    file = Path('campaigns/elva_20261127/modal_dropout_smoke.py')
    tree = ast.parse(file.read_text())
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'profile')
    decorator = func.decorator_list[0]
    kwargs = {k.arg: k.value for k in decorator.keywords}
    assert ast.literal_eval(kwargs['retries']) == 0
    assert ast.literal_eval(kwargs['include_source']) is False
    assert 'secrets' not in kwargs
    assert 'with_mount_options(read_only=True)' in ast.unparse(kwargs['volumes'])
    top = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr in ('spawn', 'remote') for t in top for n in ast.walk(t))
    assert "'--expected-review-sha256'" in ast.unparse(func)


def test_launcher_junit_rejects_failure_error_skip_empty(tmp_path):
    from campaigns.elva_20261127.launch_dropout_smoke import passed_tests
    file = tmp_path / 'synthetic_tests.xml'
    for attribute in ('failures', 'errors', 'skipped'):
        file.write_text(f'<testsuites><testsuite tests="389" {attribute}="1"/></testsuites>')
        with pytest.raises(ValueError):
            passed_tests(file)
    file.write_text('<testsuites/>')
    with pytest.raises(ValueError):
        passed_tests(file)
    file.write_text('<testsuites><testsuite tests="389" failures="0" errors="0" skipped="0"/></testsuites>')
    assert passed_tests(file) == 389


def test_separate_source_review_cannot_be_generic_pass():
    from campaigns.elva_20261127.launch_dropout_smoke import check_source_review
    item = review()
    note = {'status': 'independently_inspected_bounded_dropout_smoke_source',
            'execution': c.NAME, 'source_files': item['source_files'],
            'test_report_sha256': item['test_report_sha256'],
            'staged_no_modal_import_test_passed': True,
            'actual_tiny_optimizer_reinference_tests_passed': True,
            'no_real_cloud_timing_claimed': True}
    check_source_review(note, item)
    for key in note:
        bad = copy.deepcopy(note)
        bad.pop(key)
        with pytest.raises(ValueError):
            check_source_review(bad, item)


def test_launcher_checks_identity_before_any_remote_sdk_or_launch():
    tree = ast.parse(Path('campaigns/elva_20261127/launch_dropout_smoke.py').read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    code = ast.unparse(main)
    assert code.index('Existing/uncertain identity; no retry') < code.index('import modal')
    assert code.index('c.check_idle(apps)') < code.index('import modal')
    assert code.index('budget_v2.preflight') < code.index('subprocess.Popen')
    assert code.index("with record.open('x')") < code.index('subprocess.Popen')
    assert "'--detach'" in code and "'--expected-review-sha256'" in code


def test_prior_stopped_app_must_be_read_explicitly_not_inferred_from_empty_list():
    from campaigns.elva_20261127 import launch_dropout_smoke as launch
    state = dict(app_id=launch.PRIOR_APP, environment='main', created_by='elvayu20',
        state='APP_STATE_STOPPED', stopped_at=1.,
        functions={'experiment': launch.PRIOR_FUNCTION}, backlog=0,
        num_running_inputs=0, num_total_tasks=0)
    launch.check_prior_app_state(state)
    for key in state:
        changed = copy.deepcopy(state)
        changed.pop(key)
        with pytest.raises(ValueError):
            launch.check_prior_app_state(changed)
    for key in ('backlog', 'num_running_inputs', 'num_total_tasks'):
        changed = {**state, key: 1}
        with pytest.raises(ValueError):
            launch.check_prior_app_state(changed)
    tree = ast.parse(Path(launch.__file__).read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    code = ast.unparse(main)
    assert code.index('c.check_idle(apps)') < code.index('read_prior_app_state()')
    assert code.index('read_prior_app_state()') < code.index('subprocess.Popen')
