"""Opt-in test cleanup for staged imports; never used by production code.

Staged-loader tests intentionally replace modules. Restore the prior objects and
package attributes after each test, rather than changing production origin checks.
"""
from contextlib import contextmanager
import importlib.abc
import sys
import types

import pytest


ROOTS = ('campaigns', 'fibroid', 'modal')


def _target(name):
    return any(name == root or name.startswith(root + '.') for root in ROOTS)


@contextmanager
def preserved_import_state():
    modules = {name: module for name, module in sys.modules.items() if _target(name)}
    packages = {
        name: (module, dict(vars(module)))
        for name, module in modules.items()
        if isinstance(module, types.ModuleType) and hasattr(module, '__path__')
    }
    paths = list(sys.path)
    finders = list(sys.meta_path)
    try:
        yield
    finally:
        for name in tuple(sys.modules):
            if _target(name) and name not in modules:
                del sys.modules[name]
        sys.modules.update(modules)
        for _name, (package, before) in packages.items():
            # Restore original parent references; also remove newly introduced
            # children whose imports did not exist before this test.
            for key, value in tuple(vars(package).items()):
                if isinstance(value, types.ModuleType) and _target(value.__name__):
                    if key not in before:
                        delattr(package, key)
                    else:
                        setattr(package, key, before[key])
            for key, value in before.items():
                if key == '__path__' or isinstance(value, types.ModuleType):
                    setattr(package, key, value)
        sys.path[:] = paths
        sys.meta_path[:] = finders


@pytest.fixture
def preserve_dropout_imports():
    with preserved_import_state():
        yield


class _NoModal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'modal' or fullname.startswith('modal.'):
            raise ImportError('Real Modal imports forbidden in offline test scope')
        return None


@pytest.fixture
def offline_dropout_imports():
    """A clean inert test scope despite unrelated legacy collection imports.

Only tests opt in. Prior SDK objects are restored exactly on exit; production's
preloaded-Modal guard is unchanged and real SDK imports are blocked in this scope.
    """
    with preserved_import_state():
        for name in tuple(sys.modules):
            if name == 'modal' or name.startswith('modal.'):
                del sys.modules[name]
        sys.meta_path.insert(0, _NoModal())
        yield
