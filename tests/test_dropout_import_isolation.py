"""Regression checks for test-only cleanup, including the actual staged loader."""
import importlib
import sys
import types

import pytest

from tests.dropout_import_isolation import preserved_import_state, offline_dropout_imports


def test_offline_scope_blocks_real_sdk_imports(offline_dropout_imports):
    assert 'modal' not in sys.modules
    with pytest.raises(ImportError, match='Real Modal imports forbidden'):
        importlib.import_module('modal')


@pytest.mark.parametrize('original', [None, 'non-module sentinel'])
def test_restore_existing_non_module_parent_attribute(monkeypatch, original):
    from campaigns import elva_20261127 as package
    monkeypatch.setattr(package, '_isolation_probe', original, raising=False)
    with preserved_import_state():
        package._isolation_probe = types.ModuleType(
            'campaigns.elva_20261127._isolation_probe')
    assert package._isolation_probe is original


@pytest.mark.parametrize('fail', [False, True])
def test_restore_exact_module_parent_identity_and_paths(fail):
    from campaigns import elva_20261127 as package
    from campaigns.elva_20261127 import dropout_production_contract as contract
    key = contract.__name__
    original_path = package.__path__
    paths = list(sys.path)
    finders = list(sys.meta_path)
    marker = types.ModuleType('campaigns.elva_20261127._isolation_probe')
    assert not hasattr(package, '_isolation_probe')
    try:
        with preserved_import_state():
            sys.modules[key] = marker
            package.dropout_production_contract = marker
            package._isolation_probe = marker
            sys.modules[marker.__name__] = marker
            package.__path__ = ['not-a-real-stage']
            sys.path.insert(0, 'not-a-real-stage')
            sys.meta_path.insert(0, object())
            if fail:
                raise RuntimeError('synthetic interruption')
    except RuntimeError as error:
        assert fail and str(error) == 'synthetic interruption'
    assert sys.modules[key] is contract
    assert package.dropout_production_contract is contract
    assert not hasattr(package, '_isolation_probe')
    assert marker.__name__ not in sys.modules
    assert package.__path__ is original_path
    assert sys.path == paths
    assert sys.meta_path == finders


@pytest.mark.parametrize('fail', [False, True])
def test_actual_staged_loader_leaves_original_imports_usable(tmp_path, monkeypatch, fail):
    from campaigns.elva_20261127 import dropout_production_contract as contract
    from campaigns.elva_20261127 import dropout_production_worker as worker
    from fibroid import paired_augmentation as augmentation
    from tests.test_dropout_live_submission import _live_bundle
    from tests.test_launch_dropout import fitting_ledger
    originals = (contract, worker, augmentation)
    before_modal = sys.modules.get('modal')
    try:
        with preserved_import_state():
            context = _live_bundle(tmp_path, ledger=fitting_ledger())
            loader = context['loader']
            assert loader._inert is True
            wrapper = loader.load(
                expected_module='campaigns.elva_20261127.modal_dropout',
                expected_source_digest=context['wrapper_digest'],
                expected_origin_root=context['stage'])
            assert str(context['stage']) in wrapper.__file__
            assert sys.modules[contract.__name__] is not contract
            assert sys.modules[augmentation.__name__] is not augmentation
            if fail:
                raise RuntimeError('synthetic post-load interruption')
    except RuntimeError as error:
        assert fail and str(error) == 'synthetic post-load interruption'
    for module in originals:
        assert sys.modules[module.__name__] is module
        assert importlib.import_module(module.__name__) is module
        assert importlib.reload(module) is module
    assert sys.modules.get('modal') is before_modal
    good = dict(machine='x86_64', capability_override='default',
                cpu_capability='NO AVX', torch_threads=4)
    monkeypatch.setattr(augmentation, 'numerical_environment', lambda: good)
    from fibroid.paired_augmentation import require_pinned_remote_cpu
    assert require_pinned_remote_cpu() == good
