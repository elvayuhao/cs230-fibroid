"""Truthful live host submission wiring for ordinary_dropout_v1.

Distinct from fake-only ``orchestrate_submission`` and smoke-only offline
prelaunch. Importing this module performs zero provider/network/ledger writes.

Real bounded subprocess runner, delayed SDK/staged-wrapper loader, and
own-volume read-only observation are implemented here. This lease exercises
them only with injected lowest-boundary doubles — no live Cursor execution.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import subprocess
import sys
import tarfile
import time
import types
from pathlib import Path

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_dispatch_integration as disp
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_provider_transport as tr
from campaigns.elva_20261127 import dropout_submission as sub
from campaigns.elva_20261127 import dropout_wandb as wandb_cfg
from campaigns.elva_20261127 import launch_dropout as launch

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'campaigns' / 'elva_20261127' / 'run_outputs'

LIVE_MODULE_REL = 'campaigns/elva_20261127/dropout_live_submission.py'
LIVE_TESTS_REL = 'tests/test_dropout_live_submission.py'
HOST_LIVE_EIGHT_FILES = disp.HOST_LIVE_EIGHT_FILES
HOST_LIVE_REVIEW_STATUS = 'host_live_submission_review_passed_local_only'

REVIEWED_MODAL_SDK_VERSION = '1.6.3'
FIXED_MODAL_CLI = REPO / '.conda-env' / 'bin' / 'modal'
FIXED_MODAL_PROFILE = 'elvayu20'
FIXED_ENVIRONMENT = 'main'
FIXED_OUTPUT_VOLUME = 'umd-fibroid-elva-runs'
REMOTE_LEDGER_PATH = '/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
REMOTE_OUTPUT_PREFIX = f'/{c.CAMPAIGN}/{c.NAME}/'
MAX_OBSERVER_STDOUT_BYTES = 256 * 1024
MAX_OBSERVER_SECONDS = 45
MAX_VOLUME_READ_BYTES = 8 * 1024 * 1024
MAX_VOLUME_LIST_ENTRIES = 4096
MAX_VOLUME_OP_SECONDS = 45


def require(ok, message):
    if not ok:
        raise ValueError(message)


def normalize_volume_relpath(path):
    """Canonical volume-relative path (no leading '/').

    Modal FileEntry.path is volume-relative without a leading slash. Callers may
    still pass an optional leading '/'. Reject ``..``, ``.``, empty segments,
    backslashes, and URI/drive aliases — never basename-only matching.
    """
    require(type(path) is str and path, 'volume path required')
    require('\0' not in path, 'volume path must not contain NUL')
    require('\\' not in path, 'volume path must use / separators only')
    require('://' not in path, 'volume path must not be a URI alias')
    require(not path.startswith('~'), 'volume path must not use home alias')
    raw = path[1:] if path.startswith('/') else path
    require(raw and not raw.startswith('/'),
            'volume path must not be empty or double-rooted')
    parts = raw.split('/')
    require(all(parts), 'volume path must not contain empty segments')
    for part in parts:
        require(part not in ('.', '..'),
                'volume path must not contain . or .. segments')
    return '/'.join(parts)


def volume_paths_equal(left, right):
    """Exact volume path equality after optional-leading-/ normalization."""
    return normalize_volume_relpath(left) == normalize_volume_relpath(right)


def require_volume_child_of_parent(*, parent, child):
    """Require child is exactly one path segment under parent (no escape)."""
    parent_n = normalize_volume_relpath(parent)
    child_n = normalize_volume_relpath(child)
    require(child_n != parent_n, 'volume child must differ from parent')
    require(child_n.startswith(parent_n + '/'),
            'volume child escapes parent directory')
    remainder = child_n[len(parent_n) + 1:]
    require(remainder and '/' not in remainder,
            'volume child must be an exact direct child of parent')
    return parent_n, child_n


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def live_module_sha256():
    return file_sha(REPO / LIVE_MODULE_REL)


def current_offline_host_digests():
    """Record current offline two-file and six-file hashes into live evidence."""
    two = {
        sub.HOST_MODULE_REL: file_sha(REPO / sub.HOST_MODULE_REL),
        sub.HOST_TESTS_REL: file_sha(REPO / sub.HOST_TESTS_REL),
    }
    six = {rel: file_sha(REPO / rel) for rel in sorted(disp.HOST_DISPATCH_SIX_FILES)}
    eight = {rel: file_sha(REPO / rel) for rel in sorted(HOST_LIVE_EIGHT_FILES)}
    require(set(two) <= set(six) <= set(eight),
            'offline two/six digests must be subsets of live eight')
    require(len(six) == 6 and len(eight) == 8,
            'host digest map sizes must remain exact 6 / exact 8')
    return {
        'offline_two_file_digests': two,
        'offline_six_file_digests': six,
        'live_eight_file_digests': eight,
    }


def reviewed_modal_cli_path():
    path = FIXED_MODAL_CLI
    require(path.is_file() and not path.is_symlink() and os.access(path, os.X_OK),
            f'Fixed Modal CLI missing or not executable: {path}')
    return path


def installed_modal_distribution_binding():
    """Bind reviewed Modal version + exact installed ``modal/__init__.py`` bytes.

    Symlink checks run on the located path BEFORE any ``resolve()`` follow.
    """
    version = importlib.metadata.version('modal')
    require(version == REVIEWED_MODAL_SDK_VERSION,
            f'Reviewed Modal SDK version {REVIEWED_MODAL_SDK_VERSION} required; '
            f'distribution reports {version!r}')
    dist = importlib.metadata.distribution('modal')
    locate = getattr(dist, 'locate_file', None)
    require(callable(locate), 'modal distribution locate_file required')
    origin = None
    files = dist.files or []
    for entry in files:
        text = str(entry).replace('\\', '/')
        if text == 'modal/__init__.py' or text.endswith('/modal/__init__.py'):
            origin = Path(locate(entry))
            break
    require(origin is not None,
            'modal distribution must expose exact modal/__init__.py')
    require(origin.is_file() and not origin.is_symlink(),
            'modal distribution __init__.py must be a regular nonsymlink file')
    return {
        'version': version,
        'origin': str(origin),
        'origin_sha256': file_sha(origin),
    }


# --- Command runner -----------------------------------------------------------------


class CommandRunner:
    """Lowest subprocess boundary for read-only provider commands."""

    name = 'command_runner'

    def run(self, command, *, timeout_s, max_stdout_bytes):
        raise NotImplementedError


class InjectedCommandRunner(CommandRunner):
    """Inert command runner for tests — never a live Modal CLI invocation."""

    name = 'injected_command_runner'

    def __init__(self, *, stdout=b'[]\n', stderr=b'', exit_code=0, fail=False):
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code
        self.fail = fail
        self.calls = []

    def run(self, command, *, timeout_s, max_stdout_bytes):
        self.calls.append({
            'command': list(command),
            'timeout_s': timeout_s,
            'max_stdout_bytes': max_stdout_bytes,
        })
        if self.fail:
            raise RuntimeError('INJECTED_COMMAND_FAIL')
        require(len(self.stdout) <= max_stdout_bytes,
                'Injected command stdout exceeds bounded size')
        return {
            'command': list(command),
            'exit_code': self.exit_code,
            'stdout': self.stdout,
            'stderr': self.stderr,
            'duration_s': 0.0,
        }


class SubprocessCommandRunner(CommandRunner):
    """Real bounded subprocess runner (fixed argv; no shell)."""

    name = 'subprocess_command_runner'

    def run(self, command, *, timeout_s, max_stdout_bytes):
        require(type(command) in (list, tuple) and command,
                'command argv required')
        require(all(type(part) is str for part in command),
                'command argv parts must be str')
        require(type(timeout_s) in (int, float) and timeout_s > 0,
                'timeout_s must be positive')
        require(type(max_stdout_bytes) is int and max_stdout_bytes > 0,
                'max_stdout_bytes must be positive int')
        started = time.time()
        completed = subprocess.run(
            list(command),
            capture_output=True,
            timeout=timeout_s,
            check=False,
            shell=False)
        duration = time.time() - started
        stdout = completed.stdout or b''
        stderr = completed.stderr or b''
        require(len(stdout) <= max_stdout_bytes,
                f'command stdout exceeds bound ({len(stdout)}>{max_stdout_bytes})')
        require(len(stderr) <= max_stdout_bytes,
                f'command stderr exceeds bound ({len(stderr)}>{max_stdout_bytes})')
        return {
            'command': list(command),
            'exit_code': int(completed.returncode),
            'stdout': stdout,
            'stderr': stderr,
            'duration_s': duration,
        }


# --- Volume reader ------------------------------------------------------------------


class VolumeReader:
    """Lowest boundary for own-volume read-only remote bytes."""

    name = 'volume_reader'

    def read_remote_file(self, remote_path):
        raise NotImplementedError

    def list_remote_prefix(self, remote_prefix):
        raise NotImplementedError


class InjectedVolumeReader(VolumeReader):
    """Inert remote-volume double. NEVER production live evidence."""

    name = 'injected_volume_reader'

    def __init__(self, *, files=None, listings=None, fail_on=None):
        self.files = dict(files or {})
        self.listings = dict(listings or {})
        self.fail_on = fail_on
        self.calls = []

    def read_remote_file(self, remote_path):
        self.calls.append(('read_remote_file', remote_path))
        if self.fail_on == 'read':
            raise RuntimeError('INJECTED_VOLUME_READ_FAIL')
        require(remote_path in self.files,
                f'Injected volume missing remote path: {remote_path}')
        payload = self.files[remote_path]
        require(type(payload) is bytes, 'Injected volume payload must be bytes')
        require(len(payload) <= MAX_VOLUME_READ_BYTES,
                'Injected volume payload exceeds bound')
        return {
            'remote_path': remote_path,
            'raw_bytes': payload,
            'raw_sha256': hashlib.sha256(payload).hexdigest(),
            'observed_unix': time.time(),
            'volume': FIXED_OUTPUT_VOLUME,
            'environment': FIXED_ENVIRONMENT,
            'injected_test_mode': True,
        }

    def list_remote_prefix(self, remote_prefix):
        self.calls.append(('list_remote_prefix', remote_prefix))
        if self.fail_on == 'list':
            raise RuntimeError('INJECTED_VOLUME_LIST_FAIL')
        entries = list(self.listings.get(remote_prefix, []))
        require(len(entries) <= MAX_VOLUME_LIST_ENTRIES,
                f'Injected volume list exceeds {MAX_VOLUME_LIST_ENTRIES} entry bound')
        return {
            'remote_prefix': remote_prefix,
            'entries': entries,
            'identity_exists': len(entries) > 0,
            'observed_unix': time.time(),
            'volume': FIXED_OUTPUT_VOLUME,
            'environment': FIXED_ENVIRONMENT,
            'injected_test_mode': True,
            'bounded_timeout_s': MAX_VOLUME_OP_SECONDS,
            'bounded_max_entries': MAX_VOLUME_LIST_ENTRIES,
        }


def _run_coro_sync(coro):
    """Run a coroutine with a dedicated loop (safe if a loop is already running)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result(
            timeout=MAX_VOLUME_OP_SECONDS + 5)


class LazyModalVolumeReader(VolumeReader):
    """Delayed installed-SDK volume reader for fixed own output volume.

    Import of ``modal`` happens only on first use. Tests inject
    ``InjectedVolumeReader`` or an inert volume object instead of networking.
    Listing/reading use async SDK streams under ``asyncio.wait_for`` so a
    blocking aggregate ``listdir`` cannot bypass the total time bound.
    """

    name = 'lazy_modal_volume_reader'

    def __init__(self, *, volume_name=FIXED_OUTPUT_VOLUME,
                 environment_name=FIXED_ENVIRONMENT):
        require(volume_name == FIXED_OUTPUT_VOLUME,
                'Only the reviewed own output volume is permitted')
        require(environment_name == FIXED_ENVIRONMENT,
                'Only environment main is permitted')
        self.volume_name = volume_name
        self.environment_name = environment_name
        self._volume = None
        self.calls = []

    def _volume_client(self):
        if self._volume is not None:
            return self._volume
        binding = installed_modal_distribution_binding()
        modal = importlib.import_module('modal')
        require_production_modal_module(modal, binding=binding)
        self._volume = modal.Volume.from_name(
            self.volume_name, environment_name=self.environment_name)
        return self._volume

    def _async_iterdir_stream(self, volume, path):
        """Prefer SDK async ``iterdir`` (incremental); else None."""
        iterdir = getattr(volume, 'iterdir', None)
        if iterdir is None:
            return None
        aio = getattr(iterdir, 'aio', None)
        if callable(aio):
            return aio(path, recursive=False)
        result = iterdir(path, recursive=False)
        if hasattr(result, '__aiter__'):
            return result
        return None

    def _async_read_file_stream(self, volume, path):
        read_file = getattr(volume, 'read_file', None)
        if read_file is None:
            return None
        aio = getattr(read_file, 'aio', None)
        if callable(aio):
            return aio(path)
        result = read_file(path)
        if hasattr(result, '__aiter__'):
            return result
        return None

    async def _async_bounded_listdir(self, volume, path):
        """Hard total-time bound around incremental iterdir (not post-listdir)."""
        async def consume():
            entries = []
            stream = self._async_iterdir_stream(volume, path)
            if stream is not None:
                async for entry in stream:
                    require(
                        len(entries) < MAX_VOLUME_LIST_ENTRIES,
                        f'volume iterdir exceeded {MAX_VOLUME_LIST_ENTRIES} '
                        f'entry bound:{path}')
                    entries.append(entry)
                return entries
            # Inert sync-only double: still wrap the blocking call in wait_for
            # via to_thread so a hang cannot bypass the outer timeout.
            listdir = getattr(volume, 'listdir', None)
            require(callable(listdir),
                    'volume iterdir or listdir required for inventory')
            listed = await asyncio.to_thread(listdir, path)
            require(type(listed) is list,
                    'volume listdir must return a list')
            require(len(listed) <= MAX_VOLUME_LIST_ENTRIES,
                    f'volume listdir exceeded {MAX_VOLUME_LIST_ENTRIES} '
                    f'entry bound:{path}')
            return listed

        try:
            return await asyncio.wait_for(
                consume(), timeout=MAX_VOLUME_OP_SECONDS)
        except asyncio.TimeoutError as exc:
            raise ValueError(
                f'volume listdir exceeded {MAX_VOLUME_OP_SECONDS}s bound:{path}'
            ) from exc

    async def _async_bounded_read_file(self, volume, remote_path):
        """Hard total-time bound around incremental read_file chunks."""
        async def consume():
            chunks = []
            total = 0
            stream = self._async_read_file_stream(volume, remote_path)
            if stream is not None:
                async for block in stream:
                    require(type(block) is bytes,
                            'volume read_file must yield bytes')
                    total += len(block)
                    require(total <= MAX_VOLUME_READ_BYTES,
                            'remote file exceeds volume read bound')
                    chunks.append(block)
                return b''.join(chunks)
            read_file = getattr(volume, 'read_file', None)
            require(callable(read_file), 'volume read_file required')

            def sync_read():
                parts = []
                size = 0
                for block in read_file(remote_path):
                    require(type(block) is bytes,
                            'volume read_file must yield bytes')
                    size += len(block)
                    require(size <= MAX_VOLUME_READ_BYTES,
                            'remote file exceeds volume read bound')
                    parts.append(block)
                return b''.join(parts)

            return await asyncio.to_thread(sync_read)

        try:
            return await asyncio.wait_for(
                consume(), timeout=MAX_VOLUME_OP_SECONDS)
        except asyncio.TimeoutError as exc:
            raise ValueError(
                f'volume read_file exceeded {MAX_VOLUME_OP_SECONDS}s bound'
            ) from exc

    def _bounded_listdir(self, volume, path):
        return _run_coro_sync(self._async_bounded_listdir(volume, path))

    def read_remote_file(self, remote_path):
        self.calls.append(('read_remote_file', remote_path))
        require(type(remote_path) is str and remote_path.startswith('/'),
                'remote_path must be absolute volume path')
        # Validate shape (optional leading / only; reject .. / aliases) even though
        # the SDK call keeps the reviewed absolute constant path.
        normalize_volume_relpath(remote_path)
        volume = self._volume_client()
        payload = _run_coro_sync(
            self._async_bounded_read_file(volume, remote_path))
        require(payload, 'remote file empty')
        return {
            'remote_path': remote_path,
            'raw_bytes': payload,
            'raw_sha256': hashlib.sha256(payload).hexdigest(),
            'observed_unix': time.time(),
            'volume': self.volume_name,
            'environment': self.environment_name,
            'injected_test_mode': False,
            'bounded_timeout_s': MAX_VOLUME_OP_SECONDS,
            'bounded_max_bytes': MAX_VOLUME_READ_BYTES,
        }

    def list_remote_prefix(self, remote_prefix):
        """Inventory via campaign parent listing — never confuse missing with empty.

        List the fixed campaign parent directory and decide whether the target
        itself exists (file or directory both count as identity present). Only
        when the target exists as a directory is its child listing collected.
        Direct listdir of a missing target (FileNotFoundError) is not treated as
        absence; empty child listing of an existing target is not absence.
        Modal FileEntry.path is volume-relative (no leading '/'); compare via
        ``normalize_volume_relpath`` exact parent+target match — never basename
        global matching. Total-time/entry caps wrap async iterdir/read streams.
        """
        self.calls.append(('list_remote_prefix', remote_prefix))
        require(type(remote_prefix) is str and remote_prefix.startswith('/'),
                'remote_prefix must be absolute volume path')
        require(remote_prefix == REMOTE_OUTPUT_PREFIX,
                'Only the fixed own remote output prefix may be inventoried')
        prefix = remote_prefix.rstrip('/')
        parent = prefix.rsplit('/', 1)[0]
        require(parent and parent.startswith('/') and parent != prefix,
                'fixed campaign parent directory required for output inventory')
        _parent_n, target_n = require_volume_child_of_parent(
            parent=parent, child=prefix)
        volume = self._volume_client()
        try:
            parent_listing = self._bounded_listdir(volume, parent)
        except FileNotFoundError as exc:
            raise ValueError(
                f'Fixed campaign parent missing for output inventory: {parent}'
            ) from exc
        identity_exists = False
        for entry in parent_listing:
            path = getattr(entry, 'path', None) or getattr(entry, 'filename', None)
            require(type(path) is str and path, 'volume list entry path required')
            # Exact normalized full target under parent — never basename-only.
            entry_n = normalize_volume_relpath(path.rstrip('/'))
            if entry_n == target_n:
                identity_exists = True
                break
        entries = []
        if identity_exists:
            try:
                child_listing = self._bounded_listdir(volume, prefix)
            except FileNotFoundError:
                # Target exists in parent but is not a listable directory (file).
                entries = [{'path': prefix}]
            else:
                for entry in child_listing:
                    path = (
                        getattr(entry, 'path', None)
                        or getattr(entry, 'filename', None))
                    require(type(path) is str and path,
                            'volume list entry path required')
                    child_n = normalize_volume_relpath(path.rstrip('/'))
                    require(
                        child_n == target_n
                        or child_n.startswith(target_n + '/'),
                        f'volume child listing escaped output prefix:{path}')
                    entries.append({'path': path})
                if not entries:
                    # Existing empty directory is still identity — never "absent".
                    entries = [{'path': prefix}]
        return {
            'remote_prefix': remote_prefix,
            'entries': entries,
            'identity_exists': identity_exists,
            'observed_unix': time.time(),
            'volume': self.volume_name,
            'environment': self.environment_name,
            'injected_test_mode': False,
            'bounded_timeout_s': MAX_VOLUME_OP_SECONDS,
            'bounded_max_entries': MAX_VOLUME_LIST_ENTRIES,
        }


# --- W&B identity client ------------------------------------------------------------


class WandbIdentityClient:
    """Lowest boundary for authenticated read-only PRIVATE own-project checks."""

    name = 'wandb_identity_client'

    def observe_private_own_project(self):
        raise NotImplementedError


class InjectedWandbIdentityClient(WandbIdentityClient):
    """Inert W&B identity double — never a live authenticated API call."""

    name = 'injected_wandb_identity_client'

    def __init__(self, *, observation=None, fail=False, access='PRIVATE'):
        self.fail = fail
        self.access = access
        self.observation = observation
        self.calls = []

    def observe_private_own_project(self):
        self.calls.append('observe_private_own_project')
        if self.fail:
            raise RuntimeError('INJECTED_WANDB_IDENTITY_FAIL')
        if self.observation is not None:
            obs = dict(self.observation)
        else:
            obs = {
                'entity': wandb_cfg.ENTITY,
                'project': wandb_cfg.PROJECT,
                'base': wandb_cfg.BASE,
                'visibility': self.access,
                'access_required': 'PRIVATE',
                'access': self.access,
                'observed_unix': time.time(),
            }
        obs['injected_test_mode'] = True
        obs['observer'] = self.name
        require_wandb_private_own(obs)
        return obs


class LazyAuthenticatedWandbIdentityClient(WandbIdentityClient):
    """Production: authenticated GraphQL via frozen ``dropout_wandb.private_project``.

    Lazy — importing this module does not construct the client or call W&B.
    """

    name = 'lazy_authenticated_wandb_identity_client'

    def __init__(self, *, api=None):
        self._api = api
        self.calls = []

    def observe_private_own_project(self):
        self.calls.append('observe_private_own_project')
        # Same authenticated read-only query as frozen private_project.
        attested = wandb_cfg.private_project(api=self._api)
        require(attested == {
            'entity': wandb_cfg.ENTITY,
            'project': wandb_cfg.PROJECT,
            'access': 'PRIVATE',
        }, 'Authenticated W&B project attestation mismatch')
        return {
            'entity': attested['entity'],
            'project': attested['project'],
            'base': wandb_cfg.BASE,
            'visibility': attested['access'],
            'access_required': 'PRIVATE',
            'access': attested['access'],
            'observed_unix': time.time(),
            'observer': self.name,
            'injected_test_mode': False,
        }


# --- Observer -----------------------------------------------------------------------


class ReadOnlyProviderObserver:
    """Fresh authenticated read-only observation boundary."""

    name = 'read_only_provider_observer'

    def collect_app_list(self):
        raise NotImplementedError

    def collect_ledger_raw(self):
        raise NotImplementedError

    def collect_output_inventory(self):
        raise NotImplementedError

    def collect_wandb_identity(self):
        raise NotImplementedError


class InjectedReadOnlyObserver(ReadOnlyProviderObserver):
    """Explicit inert observer for tests. NEVER production live evidence."""

    name = 'injected_read_only_observer'

    def __init__(
            self, *,
            apps=None,
            apps_raw=b'[]\n',
            apps_exit_code=0,
            apps_fail=False,
            ledger_observation=None,
            output_observation=None,
            wandb_observation=None):
        self.apps = [] if apps is None else list(apps)
        self.apps_raw = apps_raw
        self.apps_exit_code = apps_exit_code
        self.apps_fail = apps_fail
        self.ledger_observation = ledger_observation
        self.output_observation = output_observation
        self.wandb_observation = wandb_observation
        self.calls = []

    def collect_app_list(self):
        self.calls.append('collect_app_list')
        if self.apps_fail:
            raise RuntimeError('INJECTED_APP_LIST_FAIL')
        require(self.apps_exit_code == 0,
                'Injected app-list command must report successful exit')
        require(type(self.apps_raw) is bytes and self.apps_raw.strip(),
                'Injected app-list raw bytes required')
        parsed = json.loads(self.apps_raw.decode('utf-8'))
        require(type(parsed) is list and parsed == self.apps,
                'Injected apps snapshot must equal parsed raw bytes')
        return {
            'apps': list(self.apps),
            'raw_bytes': self.apps_raw,
            'raw_sha256': hashlib.sha256(self.apps_raw).hexdigest(),
            'command': app_list_command(),
            'exit_code': self.apps_exit_code,
            'profile': FIXED_MODAL_PROFILE,
            'environment': FIXED_ENVIRONMENT,
            'observed_unix': time.time(),
            'observer': self.name,
            'injected_test_mode': True,
        }

    def collect_ledger_raw(self):
        self.calls.append('collect_ledger_raw')
        require(type(self.ledger_observation) is dict,
                'Injected ledger observation required')
        obs = dict(self.ledger_observation)
        require(obs.get('remote_path') == REMOTE_LEDGER_PATH,
                'Injected ledger must use fixed remote ledger path')
        require(obs.get('volume') == FIXED_OUTPUT_VOLUME,
                'Injected ledger must use fixed own volume')
        require(obs.get('environment') == FIXED_ENVIRONMENT,
                'Injected ledger must use fixed environment')
        require(type(obs.get('raw_bytes')) is bytes and obs['raw_bytes'],
                'Injected ledger raw bytes required')
        require(obs.get('raw_sha256')
                == hashlib.sha256(obs['raw_bytes']).hexdigest(),
                'Injected ledger raw_sha256 mismatch')
        obs.setdefault('observed_unix', time.time())
        obs['injected_test_mode'] = True
        obs['observer'] = self.name
        return obs

    def collect_output_inventory(self):
        self.calls.append('collect_output_inventory')
        require(type(self.output_observation) is dict,
                'Injected output observation required')
        obs = dict(self.output_observation)
        require(obs.get('remote_prefix') == REMOTE_OUTPUT_PREFIX,
                'Injected output must use fixed remote output prefix')
        require(obs.get('volume') == FIXED_OUTPUT_VOLUME,
                'Injected output must use fixed own volume')
        require(obs.get('environment') == FIXED_ENVIRONMENT,
                'Injected output must use fixed environment')
        entries, present = require_explicit_output_listing(obs)
        obs['entries'] = entries
        obs['output_identity_present'] = present
        obs['identity_exists'] = present
        obs.setdefault('observed_unix', time.time())
        obs['injected_test_mode'] = True
        obs['observer'] = self.name
        return obs

    def collect_wandb_identity(self):
        self.calls.append('collect_wandb_identity')
        require(type(self.wandb_observation) is dict,
                'Injected W&B observation required')
        obs = dict(self.wandb_observation)
        obs['injected_test_mode'] = True
        obs['observer'] = self.name
        return obs


def app_list_command():
    return [
        str(reviewed_modal_cli_path()),
        'app', 'list', '--json', '--env', FIXED_ENVIRONMENT,
    ]


def profile_command():
    return [str(reviewed_modal_cli_path()), 'profile', 'current']


def require_explicit_output_listing(listing):
    """Missing/malformed entries or contradictory identity flags are not absence."""
    require(type(listing) is dict, 'output listing dict required')
    require('entries' in listing, 'output listing entries key required')
    entries = listing['entries']
    require(type(entries) is list, 'output inventory entries must be a list')
    present = len(entries) > 0
    if 'identity_exists' in listing:
        require(listing['identity_exists'] is present,
                'output identity_exists must agree with entries emptiness')
    if 'output_identity_present' in listing:
        require(listing['output_identity_present'] is present,
                'output_identity_present must agree with entries emptiness')
    return entries, present


class FixedOwnRemoteObserver(ReadOnlyProviderObserver):
    """Production observer: fixed CLI + own-volume reader + W&B identity check."""

    name = 'fixed_own_remote_observer'

    def __init__(self, *, command_runner, volume_reader, wandb_client=None):
        require(isinstance(command_runner, CommandRunner)
                and type(command_runner) is not CommandRunner,
                'explicit CommandRunner required')
        require(isinstance(volume_reader, VolumeReader)
                and type(volume_reader) is not VolumeReader,
                'explicit VolumeReader required')
        if wandb_client is None:
            wandb_client = LazyAuthenticatedWandbIdentityClient()
        require(isinstance(wandb_client, WandbIdentityClient)
                and type(wandb_client) is not WandbIdentityClient,
                'explicit WandbIdentityClient required')
        self.command_runner = command_runner
        self.volume_reader = volume_reader
        self.wandb_client = wandb_client
        self.calls = []

    def _require_own_profile(self):
        result = self.command_runner.run(
            profile_command(),
            timeout_s=MAX_OBSERVER_SECONDS,
            max_stdout_bytes=4096)
        require(result['exit_code'] == 0, 'modal profile current must exit 0')
        profile = result['stdout'].decode('utf-8').strip()
        require(profile == FIXED_MODAL_PROFILE,
                f'Modal profile must be {FIXED_MODAL_PROFILE}; got {profile!r}')
        return profile

    def collect_app_list(self):
        self.calls.append('collect_app_list')
        profile = self._require_own_profile()
        result = self.command_runner.run(
            app_list_command(),
            timeout_s=MAX_OBSERVER_SECONDS,
            max_stdout_bytes=MAX_OBSERVER_STDOUT_BYTES)
        require(result['exit_code'] == 0,
                'modal app list must exit 0 for usable live idle evidence')
        raw = result['stdout']
        require(type(raw) is bytes and raw.strip(),
                'Successful empty-list evidence still requires non-blank JSON bytes')
        parsed = json.loads(raw.decode('utf-8'))
        require(type(parsed) is list, 'modal app list --json must decode to a list')
        apps = [normalize_app_row(row) for row in parsed]
        return {
            'apps': apps,
            'raw_bytes': raw,
            'raw_sha256': hashlib.sha256(raw).hexdigest(),
            'command': app_list_command(),
            'exit_code': result['exit_code'],
            'profile': profile,
            'environment': FIXED_ENVIRONMENT,
            'observed_unix': time.time(),
            'observer': self.name,
            'injected_test_mode': (
                getattr(self.command_runner, 'name', '')
                == 'injected_command_runner'),
        }

    def collect_ledger_raw(self):
        self.calls.append('collect_ledger_raw')
        self._require_own_profile()
        obs = self.volume_reader.read_remote_file(REMOTE_LEDGER_PATH)
        require(obs['remote_path'] == REMOTE_LEDGER_PATH,
                'ledger observation path mismatch')
        obs = dict(obs)
        require(obs.get('volume') == FIXED_OUTPUT_VOLUME,
                'ledger observation volume mismatch')
        require(obs.get('environment') == FIXED_ENVIRONMENT,
                'ledger observation environment mismatch')
        require(type(obs.get('raw_bytes')) is bytes and obs['raw_bytes'],
                'ledger observation raw bytes required')
        require(obs.get('raw_sha256')
                == hashlib.sha256(obs['raw_bytes']).hexdigest(),
                'ledger observation raw_sha256 mismatch')
        obs['observer'] = self.name
        return obs

    def collect_output_inventory(self):
        self.calls.append('collect_output_inventory')
        self._require_own_profile()
        listing = self.volume_reader.list_remote_prefix(REMOTE_OUTPUT_PREFIX)
        require(listing.get('remote_prefix') == REMOTE_OUTPUT_PREFIX,
                'output listing remote_prefix mismatch')
        require(listing.get('volume') == FIXED_OUTPUT_VOLUME,
                'output listing volume mismatch')
        require(listing.get('environment') == FIXED_ENVIRONMENT,
                'output listing environment mismatch')
        entries, present = require_explicit_output_listing(listing)
        return {
            'remote_prefix': REMOTE_OUTPUT_PREFIX,
            'entries': entries,
            'output_identity_present': present,
            'identity_exists': present,
            'observed_unix': listing.get('observed_unix', time.time()),
            'volume': FIXED_OUTPUT_VOLUME,
            'environment': FIXED_ENVIRONMENT,
            'observer': self.name,
            'injected_test_mode': listing.get('injected_test_mode', False),
        }

    def collect_wandb_identity(self):
        self.calls.append('collect_wandb_identity')
        require(wandb_cfg.ENTITY == 'elvayu-stanford-university'
                and wandb_cfg.PROJECT == 'umd-fibroid'
                and wandb_cfg.BASE == 'https://api.forge.coreweave.com',
                'Reviewed PRIVATE own W&B identity constants drifted')
        obs = self.wandb_client.observe_private_own_project()
        require_wandb_private_own(obs)
        obs = dict(obs)
        obs['observer'] = self.name
        if getattr(self.wandb_client, 'name', '') == 'injected_wandb_identity_client':
            obs['injected_test_mode'] = True
        return obs


def normalize_app_row(row):
    require(type(row) is dict, 'app list rows must be objects')
    app_id = row.get('app_id') or row.get('App ID')
    state = row.get('state') or row.get('State')
    if 'tasks' in row:
        tasks = row.get('tasks')
    elif 'Tasks' in row:
        tasks = row.get('Tasks')
    else:
        raise ValueError('App list row missing task count; defaulting refused')
    require(type(app_id) is str and app_id, 'app list row missing app_id')
    require(type(state) is str and state, 'app list row missing state')
    require(tasks is not None and str(tasks) != '',
            'App list row missing task count; defaulting refused')
    return {
        'app_id': app_id,
        'state': str(state).strip().lower(),
        'tasks': str(tasks),
    }


def parse_authenticated_app_observation(observation):
    """Raw success/parse/consistency only — no idle policy (owned exclusion separate)."""
    require(type(observation) is dict, 'app observation dict required')
    require(observation.get('exit_code') == 0,
            'Failed app-list command is not live idle evidence')
    raw = observation.get('raw_bytes')
    require(type(raw) is bytes and raw.strip(),
            'Blank/missing app-list raw bytes are not live idle evidence')
    require(observation.get('raw_sha256') == hashlib.sha256(raw).hexdigest(),
            'app-list raw_sha256 mismatch')
    require(observation.get('command') == app_list_command(),
            'app-list command provenance mismatch')
    require(observation.get('profile') == FIXED_MODAL_PROFILE,
            'app observation profile mismatch')
    require(observation.get('environment') == FIXED_ENVIRONMENT,
            'app observation environment mismatch')
    try:
        parsed = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'app-list raw bytes are not JSON: {exc}') from exc
    require(type(parsed) is list,
            'app-list raw bytes must decode to a JSON list')
    apps_from_raw = [normalize_app_row(row) for row in parsed]
    apps = observation.get('apps')
    require(type(apps) is list, 'app observation apps must be a list')
    require(apps == apps_from_raw,
            'Reported apps must equal authenticated raw-byte parse')
    for app in apps:
        require('tasks' in app and app.get('tasks') not in (None, ''),
                'Observed app missing task count')
    return apps


def require_successful_app_observation(observation):
    """Empty active-app list is valid; failed/blank/malformed/disagreeing raw is not."""
    apps = parse_authenticated_app_observation(observation)
    launch.require_live_idle_apps(apps)
    return apps


def require_idle_apps_excluding_owned(apps, *, owned_app_id):
    """Reject every active/uncertain row except the exact durable owned app id."""
    require(type(owned_app_id) is str and owned_app_id,
            'owned_app_id required for refresh binding')
    require(type(apps) is list, 'apps must be a list')
    foreign_active = []
    for app in apps:
        require(type(app) is dict and app.get('app_id')
                and 'tasks' in app and app.get('tasks') not in (None, ''),
                'pre-spawn app row incomplete')
        if app.get('app_id') == owned_app_id:
            continue
        if app.get('state') != 'stopped' or str(app.get('tasks')) != '0':
            foreign_active.append(app)
    require(not foreign_active,
            'pre-spawn refresh observed active foreign/unknown apps')
    return apps


def require_wandb_private_own(observation):
    require(type(observation) is dict, 'W&B observation required')
    require(observation.get('entity') == wandb_cfg.ENTITY
            and observation.get('project') == wandb_cfg.PROJECT
            and observation.get('base') == wandb_cfg.BASE,
            'W&B observation must match reviewed PRIVATE own identity')
    require(observation.get('visibility') == 'PRIVATE'
            and observation.get('access_required') == 'PRIVATE',
            'W&B observation must attest PRIVATE own access')
    if 'access' in observation:
        require(observation.get('access') == 'PRIVATE',
                'W&B observation access must be PRIVATE')
    return observation


# --- SDK / wrapper loader -----------------------------------------------------------


def require_production_modal_module(modal_module, *, binding):
    """Exact installed ``__init__.py`` path + bytes; no substring / symlink bypass."""
    version = getattr(modal_module, '__version__', None)
    require(version == binding['version'] == REVIEWED_MODAL_SDK_VERSION,
            'Modal module version/provenance mismatch vs distribution binding')
    require(type(binding.get('origin')) is str and binding['origin'],
            'distribution binding origin required')
    require(type(binding.get('origin_sha256')) is str
            and c.valid_hash(binding['origin_sha256']),
            'distribution binding origin_sha256 required')
    origin = Path(getattr(modal_module, '__file__', '') or '')
    # Symlink check BEFORE resolve — resolve follows links and would hide them.
    require(origin.is_file() and not origin.is_symlink(),
            'Modal SDK origin must be a regular nonsymlink file')
    bound_origin = Path(binding['origin'])
    require(bound_origin.is_file() and not bound_origin.is_symlink(),
            'Bound Modal SDK origin must be a regular nonsymlink file')
    require(origin.resolve() == bound_origin.resolve(),
            'Modal SDK __file__ must equal exact installed distribution __init__')
    require(file_sha(origin) == binding['origin_sha256'],
            'Modal SDK origin bytes must equal bound origin_sha256')
    return version


def require_inert_modal_module(modal_module, *, expected_file):
    """Strict inert fixture provenance — separate from production SDK origin."""
    require(type(getattr(modal_module, '__version__', None)) is str,
            'Inert modal fixture version string required')
    origin = Path(getattr(modal_module, '__file__', '') or '')
    expected = Path(expected_file)
    require(origin.is_file() and not origin.is_symlink(),
            'Inert modal fixture must be a regular nonsymlink file')
    require(expected.is_file() and not expected.is_symlink(),
            'Inert provenance file must be a regular nonsymlink file')
    require(origin.resolve() == expected.resolve(),
            'Inert modal fixture __file__ must equal explicit provenance file')
    text = origin.read_text(encoding='utf-8')
    require('inert fake modal provenance' in text,
            'Inert modal fixture must carry explicit inert provenance marker')
    return origin


CAMPAIGN_PACKAGE_NAME = 'campaigns.elva_20261127'


def _packaging_rel_to_module_name(relative):
    require(type(relative) is str and relative.endswith('.py'),
            'packaging python relative required')
    return relative[:-3].replace('/', '.')


def verify_staged_packaging_dependency_origins(origin_root):
    """Byte-bind every exact-21 packaging file under the staged origin root."""
    origin = launch.require_nonsymlink_directory(
        origin_root, 'expected_origin_root')
    digests = {}
    for relative in pkg.packaging_candidate_rels():
        path = launch.require_nonsymlink_file(
            origin / relative, f'staged dependency:{relative}')
        digests[relative] = file_sha(path)
    fibroid_root = launch.require_nonsymlink_directory(
        origin / 'fibroid', 'staged fibroid')
    fibroid_digests = {}
    for path in sorted(fibroid_root.glob('*.py')):
        launch.require_nonsymlink_file(path, f'staged fibroid:{path.name}')
        fibroid_digests[f'fibroid/{path.name}'] = file_sha(path)
    require(fibroid_digests, 'staged fibroid python modules required')
    return origin, digests, fibroid_digests


def _clear_parent_package_attr(module_name):
    """Drop from-import / package-attr caches so staged reimport is not skipped."""
    if '.' not in module_name:
        return
    parent_name, attr = module_name.rsplit('.', 1)
    parent = sys.modules.get(parent_name)
    if parent is None:
        return
    namespace = getattr(parent, '__dict__', None)
    if type(namespace) is dict and attr in namespace:
        try:
            delattr(parent, attr)
        except (AttributeError, TypeError):
            namespace.pop(attr, None)


def _evict_module_for_staged_reimport(module_name):
    sys.modules.pop(module_name, None)
    _clear_parent_package_attr(module_name)


def _evict_fibroid_modules():
    for name in list(sys.modules):
        if name == 'fibroid' or name.startswith('fibroid.'):
            sys.modules.pop(name, None)


def require_loaded_modules_match_staged_origins(origin_root, digests):
    """Every loaded packaging module must come from staged origin bytes."""
    origin = Path(origin_root).resolve()
    for relative, digest in digests.items():
        name = _packaging_rel_to_module_name(relative)
        module = sys.modules.get(name)
        if module is None:
            continue
        path = Path(getattr(module, '__file__', '') or '')
        require(path.is_file() and not path.is_symlink(),
                f'loaded staged dependency must be nonsymlink file:{relative}')
        expected = launch.require_nonsymlink_file(
            origin / relative, f'staged dependency:{relative}')
        require(path.resolve() == expected.resolve(),
                f'loaded dependency origin escaped staged tree:{relative}')
        require(file_sha(path) == digest,
                f'loaded dependency digest drift:{relative}')


def require_wrapper_referenced_modules_staged(
        wrapper, *, origin_root, digests, fibroid_digests):
    """Inspect actual wrapper object references — not only sys.modules keys."""
    origin = Path(origin_root).resolve()
    seen = []
    for key, value in vars(wrapper).items():
        if not isinstance(value, types.ModuleType):
            continue
        name = getattr(value, '__name__', '') or ''
        path = Path(getattr(value, '__file__', '') or '')
        if name.startswith(CAMPAIGN_PACKAGE_NAME + '.'):
            require(path.is_file() and not path.is_symlink(),
                    f'wrapper referenced campaign module must be file:{key}')
            require(path.resolve().is_relative_to(origin),
                    f'wrapper referenced campaign module escaped stage:{key}:{name}')
            relative = str(path.resolve().relative_to(origin)).replace('\\', '/')
            if relative in digests:
                require(file_sha(path) == digests[relative],
                        f'wrapper referenced campaign digest drift:{relative}')
            seen.append((key, name, str(path.resolve())))
        elif name == 'fibroid' or name.startswith('fibroid.'):
            require(path.is_file() and not path.is_symlink(),
                    f'wrapper referenced fibroid module must be file:{key}')
            require(path.resolve().is_relative_to(origin / 'fibroid')
                    or path.resolve().is_relative_to(origin),
                    f'wrapper referenced fibroid module escaped stage:{key}:{name}')
            rel = str(path.resolve().relative_to(origin)).replace('\\', '/')
            if rel in fibroid_digests:
                require(file_sha(path) == fibroid_digests[rel],
                        f'wrapper referenced fibroid digest drift:{rel}')
            seen.append((key, name, str(path.resolve())))
    require(seen,
            'wrapper must reference staged scientific campaign/fibroid modules')
    return seen


class LazyReviewedStagedWrapperLoader(tr.SdkModuleLoader):
    """Delayed installed-SDK + staged wrapper import (no caller import callback).

    Production: imports installed ``modal`` on first load and binds distribution
    origin. Tests: pass ``inert_modal_module`` + ``inert_provenance_file`` only.
    Verifies all exact-21 staged packaging dependency origins — not only wrapper.
    """

    name = 'lazy_reviewed_staged_wrapper_loader'

    def __init__(
            self, *,
            inert_modal_module=None,
            inert_provenance_file=None):
        if inert_modal_module is None:
            require(inert_provenance_file is None,
                    'inert provenance file requires inert_modal_module')
            self._inert = False
            self._inert_module = None
            self._inert_file = None
        else:
            require(inert_provenance_file is not None,
                    'inert_modal_module requires explicit inert_provenance_file')
            require_inert_modal_module(
                inert_modal_module, expected_file=inert_provenance_file)
            self._inert = True
            self._inert_module = inert_modal_module
            self._inert_file = Path(inert_provenance_file)
        self.calls = []
        self._modal = None

    def _load_modal(self):
        if self._modal is not None:
            return self._modal
        if self._inert:
            require(
                getattr(self._inert_module, '__version__', None)
                == REVIEWED_MODAL_SDK_VERSION,
                f'Reviewed Modal SDK version {REVIEWED_MODAL_SDK_VERSION} required; '
                f'got {getattr(self._inert_module, "__version__", None)!r}')
            self._modal = self._inert_module
            sys.modules['modal'] = self._inert_module
            return self._modal
        binding = installed_modal_distribution_binding()
        modal = importlib.import_module('modal')
        require_production_modal_module(modal, binding=binding)
        self._modal = modal
        return modal

    def load(self, *, expected_module, expected_source_digest, expected_origin_root):
        self.calls.append({
            'expected_module': expected_module,
            'expected_source_digest': expected_source_digest,
            'expected_origin_root': str(expected_origin_root),
        })
        self._load_modal()
        origin, digests, fibroid_digests = (
            verify_staged_packaging_dependency_origins(expected_origin_root))
        wrapper_path = launch.require_nonsymlink_file(
            origin / tr.WRAPPER_REL, 'reviewed wrapper')
        require(file_sha(wrapper_path) == expected_source_digest,
                'wrapper digest mismatch before lazy import')
        require(digests.get(tr.WRAPPER_REL) == expected_source_digest,
                'wrapper digest disagrees with staged packaging map')
        # Evict packaging + wrapper modules AND clear parent package attrs /
        # from-import caches. Also point the loaded campaign package __path__ at
        # the staged tree so submodule imports cannot reuse checkout paths.
        for relative in digests:
            _evict_module_for_staged_reimport(
                _packaging_rel_to_module_name(relative))
        for name in list(sys.modules):
            if name == expected_module or name.startswith(expected_module + '.'):
                _evict_module_for_staged_reimport(name)
        _evict_fibroid_modules()
        campaign_pkg = sys.modules.get(CAMPAIGN_PACKAGE_NAME)
        saved_campaign_path = None
        staged_campaign_dir = str(origin / 'campaigns' / 'elva_20261127')
        if campaign_pkg is not None and hasattr(campaign_pkg, '__path__'):
            saved_campaign_path = list(campaign_pkg.__path__)
            campaign_pkg.__path__ = [staged_campaign_dir]
        inserted = str(origin)
        sys.path.insert(0, inserted)
        try:
            spec = importlib.util.spec_from_file_location(
                expected_module, wrapper_path)
            require(spec is not None and spec.loader is not None,
                    'staged wrapper import spec required')
            wrapper = importlib.util.module_from_spec(spec)
            sys.modules[expected_module] = wrapper
            # Keep package attr coherent if parent package is present.
            if campaign_pkg is not None:
                setattr(campaign_pkg, 'modal_dropout', wrapper)
            spec.loader.exec_module(wrapper)
            require_loaded_modules_match_staged_origins(origin, digests)
            require_wrapper_referenced_modules_staged(
                wrapper,
                origin_root=origin,
                digests=digests,
                fibroid_digests=fibroid_digests)
        finally:
            while inserted in sys.path:
                sys.path.remove(inserted)
            if campaign_pkg is not None and saved_campaign_path is not None:
                campaign_pkg.__path__ = saved_campaign_path
        loaded_path = Path(getattr(wrapper, '__file__', '') or '')
        require(loaded_path.is_file() and not loaded_path.is_symlink(),
                'loaded wrapper.__file__ must be nonsymlink')
        require(loaded_path.resolve() == wrapper_path.resolve(),
                'loaded wrapper.__file__ must equal staged WRAPPER_REL path')
        return wrapper


# --- Evidence / gates / entry -------------------------------------------------------


def verify_host_live_eight_file_evidence(
        *,
        host_live_review_path,
        host_live_archive_path,
        host_live_junit_path,
        host_live_tests_root=None):
    """Exact-eight host archive/review/JUnit closure for the live path."""
    review_path = launch.require_nonsymlink_file(
        host_live_review_path, 'host live review')
    archive_path = launch.require_nonsymlink_file(
        host_live_archive_path, 'host live archive')
    junit_path = launch.require_nonsymlink_file(
        host_live_junit_path, 'host live junit')
    note = json.loads(review_path.read_text())
    require(note.get('status') == HOST_LIVE_REVIEW_STATUS,
            'host live review status mismatch')
    require(note.get('launch_approval') is not True,
            'host live review must not grant launch_approval')
    require(note.get('paid_submission') is not True,
            'host live review must not claim paid_submission')
    digests = current_offline_host_digests()
    require(note.get('offline_two_file_digests')
            == digests['offline_two_file_digests'],
            'host live review offline two-file digests mismatch')
    require(note.get('offline_six_file_digests')
            == digests['offline_six_file_digests'],
            'host live review offline six-file digests mismatch')
    live_bytes = {}
    live_digests = {}
    for rel in sorted(HOST_LIVE_EIGHT_FILES):
        path = REPO / rel
        launch.require_nonsymlink_file(path, f'live host member:{rel}')
        payload = path.read_bytes()
        live_bytes[rel] = payload
        live_digests[rel] = hashlib.sha256(payload).hexdigest()
    require(set(note.get('host_live_rels') or []) == HOST_LIVE_EIGHT_FILES,
            'host live review rel set must equal exact eight')
    require(note.get('host_live_digests') == live_digests,
            'host live review digests mismatch vs checkout bytes')
    require(note.get('host_live_source_test_map') == live_digests,
            'host live source/test map mismatch')
    if note.get('synthetic_fixture') is True:
        require(note.get('observation_provenance')
                in ('synthetic_test_fixture', 'injected_live_path_test'),
                'synthetic/injected live evidence must be explicitly labeled')
    else:
        require(note.get('observation_provenance')
                not in ('synthetic_test_fixture', 'injected_live_path_test'),
                'non-synthetic host live review cannot use synthetic provenance labels')
    junit_info = disp.inspect_host_dispatch_junit(junit_path)
    require(note.get('host_live_junit_sha256')
            == junit_info['host_dispatch_junit_sha256'],
            'host live review junit sha mismatch')
    require(note.get('tests_passed') == junit_info['tests_passed'],
            'host live review tests_passed mismatch')
    archive_sha = file_sha(archive_path)
    require(note.get('host_live_archive_sha256') == archive_sha,
            'host live review archive sha mismatch')
    with tarfile.open(archive_path, 'r:gz') as tar:
        launch.inspect_archive_member_layout(tar, HOST_LIVE_EIGHT_FILES)
        for member in tar.getmembers():
            if not member.isfile():
                continue
            bare = launch.normalize_archive_member_name(member.name)
            if bare not in HOST_LIVE_EIGHT_FILES:
                continue
            handle = tar.extractfile(member)
            require(handle is not None, f'missing archive member:{bare}')
            payload = handle.read()
            require(payload == live_bytes[bare]
                    and hashlib.sha256(payload).hexdigest() == live_digests[bare],
                    f'host live archive member drift:{bare}')
    if host_live_tests_root is not None:
        root = launch.require_nonsymlink_directory(
            host_live_tests_root, 'host live tests root')
        for rel in sorted(HOST_LIVE_EIGHT_FILES):
            if not rel.startswith('tests/'):
                continue
            supplied = launch.require_nonsymlink_file(
                root / Path(rel).name, f'supplied live test:{rel}')
            require(supplied.read_bytes() == live_bytes[rel],
                    f'supplied live test bytes mismatch:{rel}')
    return {
        'host_live_digests': live_digests,
        'host_live_archive_sha256': archive_sha,
        'host_live_review_sha256': file_sha(review_path),
        'host_live_junit_sha256': junit_info['host_dispatch_junit_sha256'],
        'host_live_rels': sorted(HOST_LIVE_EIGHT_FILES),
        'offline_two_file_digests': digests['offline_two_file_digests'],
        'offline_six_file_digests': digests['offline_six_file_digests'],
        'tests_passed': junit_info['tests_passed'],
        'tests_failed': junit_info['tests_failed'],
        'tests_errors': junit_info['tests_errors'],
        'tests_skipped': junit_info['tests_skipped'],
        'synthetic_fixture': bool(note.get('synthetic_fixture')),
        'launch_approval': False,
    }


def build_live_freshness(
        *,
        app_observation,
        ledger_observation,
        output_observation,
        wandb_observation,
        source_root,
        ledger,
        injected_test_mode):
    apps = require_successful_app_observation(app_observation)
    require_wandb_private_own(wandb_observation)
    require(type(ledger_observation) is dict, 'ledger observation dict required')
    require(ledger_observation.get('remote_path') == REMOTE_LEDGER_PATH,
            'remote ledger observation path mismatch')
    require(ledger_observation.get('volume') == FIXED_OUTPUT_VOLUME,
            'remote ledger observation volume mismatch')
    require(ledger_observation.get('environment') == FIXED_ENVIRONMENT,
            'remote ledger observation environment mismatch')
    raw_ledger = ledger_observation.get('raw_bytes')
    require(type(raw_ledger) is bytes and raw_ledger,
            'remote ledger observation raw bytes required')
    require(ledger_observation.get('raw_sha256')
            == hashlib.sha256(raw_ledger).hexdigest(),
            'remote ledger raw_sha256 mismatch vs raw bytes')
    ledger_from_bytes = json.loads(raw_ledger.decode('utf-8'))
    require(ledger_from_bytes == ledger,
            'Observed remote ledger bytes must equal supplied ledger object')
    require(type(output_observation) is dict, 'output observation dict required')
    require(output_observation.get('remote_prefix') == REMOTE_OUTPUT_PREFIX,
            'output observation prefix mismatch')
    require(output_observation.get('volume') == FIXED_OUTPUT_VOLUME,
            'output observation volume mismatch')
    require(output_observation.get('environment') == FIXED_ENVIRONMENT,
            'output observation environment mismatch')
    entries, present = require_explicit_output_listing(output_observation)
    require(present is False and entries == [],
            'Live preflight refuses existing remote output identity')
    require(output_observation.get('output_identity_present') is False,
            'Live preflight refuses existing remote output identity')
    require(output_observation.get('identity_exists') is False,
            'Live preflight refuses existing remote output identity_exists')
    # Inert observation fields cannot be promoted to production by a boolean.
    for label, obs in (
            ('app', app_observation),
            ('ledger', ledger_observation),
            ('output', output_observation),
            ('wandb', wandb_observation)):
        if injected_test_mode:
            continue
        require(obs.get('injected_test_mode') is not True,
                f'production freshness refused inert {label} observation')
    observed = app_observation.get('observed_unix')
    require(type(observed) in (int, float) and math.isfinite(observed),
            'app observation observed_unix required')
    for label, obs in (
            ('ledger', ledger_observation),
            ('output', output_observation),
            ('wandb', wandb_observation)):
        stamp = obs.get('observed_unix')
        require(type(stamp) in (int, float) and math.isfinite(stamp),
                f'{label} observation observed_unix required')
        require(abs(stamp - observed) <= launch.MAX_FRESHNESS_AGE_SECONDS,
                f'{label} observation age disagrees with app observation')
    provenance = (
        'injected_live_path_test' if injected_test_mode
        else 'live_observed_not_authority')
    return {
        'observed_unix': observed,
        'apps': apps,
        'source_root': str(Path(source_root)),
        'campaign_root': f'volume:{FIXED_OUTPUT_VOLUME}:{REMOTE_OUTPUT_PREFIX}',
        'ledger_sha256': hashlib.sha256(
            json.dumps(ledger, sort_keys=True, separators=(',', ':')).encode()
        ).hexdigest(),
        'ledger_raw_sha256': ledger_observation['raw_sha256'],
        'output_identity_present': False,
        'observation_provenance': provenance,
        'live_authority': False,
        'app_observation': {
            'raw_sha256': app_observation['raw_sha256'],
            'command': list(app_observation['command']),
            'exit_code': app_observation['exit_code'],
            'observer': app_observation.get('observer'),
            'profile': app_observation.get('profile'),
        },
        'wandb': {
            'entity': wandb_observation['entity'],
            'project': wandb_observation['project'],
            'visibility': wandb_observation['visibility'],
        },
        'injected_test_mode': bool(injected_test_mode),
    }


def validate_live_submission_gates(
        *,
        review,
        source_files,
        packaging_source_files,
        packaging_helper_sha256,
        ledger,
        freshness,
        source_root,
        proposal,
        tests,
        junit_sha,
        archive_sha,
        source_review_sha,
        archive_path,
        junit_path,
        source_review_path,
        smoke_supervisor_path,
        smoke_complete_path,
        host_review_path,
        host_archive_path,
        host_tests_path,
        host_live_review_path,
        host_live_archive_path,
        host_live_junit_path,
        now_unix=None,
        injected_test_mode=False):
    """Complete live preflight BEFORE loader/attempt/dispatch."""
    launch.assert_own_checkout_identity(
        repo=REPO, check_git=(not injected_test_mode))
    require(budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
            and budget_v3.BUFFER == 10.0,
            'Approved budget_v3 150/140/10 required')
    require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
            and budget_v2.BUFFER == 10.0,
            'Frozen budget_v2 must remain unchanged')
    require(len(c.FILES) == 19 and len(pkg.packaging_candidate_rels()) == 21,
            'Base19/packaging21 must remain exact')
    require(LIVE_MODULE_REL not in packaging_source_files
            and LIVE_MODULE_REL not in source_files
            and LIVE_TESTS_REL not in packaging_source_files
            and LIVE_TESTS_REL not in source_files,
            'live_submission must stay outside frozen image/source maps')
    for rel in sorted(HOST_LIVE_EIGHT_FILES):
        require(rel not in packaging_source_files and rel not in source_files,
                f'Host live component must stay outside frozen maps: {rel}')

    provenance = sub.require_observation_provenance(freshness)
    if injected_test_mode:
        require(provenance == 'injected_live_path_test',
                'injected live path tests must label injected_live_path_test')
        clock = time.time() if now_unix is None else now_unix
    else:
        require(provenance == 'live_observed_not_authority',
                'production live path requires live_observed_not_authority')
        require(freshness.get('injected_test_mode') is not True,
                'production live path refused injected_test_mode freshness')
        require(now_unix is None,
                'production live path refuses external now_unix clock override')
        clock = time.time()

    apps = freshness.get('apps')
    launch.require_live_idle_apps(apps)
    c.check_budget_capacity(ledger, output_exists=False)
    budget_v3.validate_authority(ledger)
    _spent, reserved = budget_v3.totals(ledger)
    require(reserved == 0, 'Live preflight refuses open reservations')
    require(ledger.get('buffer_usd') == 10.0, 'buffer 10 must remain untouched')
    require(ledger.get('remaining_operating_usd') + 1e-9 >= c.RESERVE,
            'Live path requires capacity for exact 44.966667 reserve')
    require(freshness.get('output_identity_present') is False,
            'Live preflight refuses existing remote output identity')

    host_evidence = sub.verify_host_submission_evidence(
        host_review_path=host_review_path,
        host_archive_path=host_archive_path,
        host_tests_path=host_tests_path)
    eight = verify_host_live_eight_file_evidence(
        host_live_review_path=host_live_review_path,
        host_live_archive_path=host_live_archive_path,
        host_live_junit_path=host_live_junit_path)

    if not injected_test_mode:
        require(host_evidence.get('synthetic_fixture') is not True,
                'production live path refuses synthetic_fixture host evidence')
        require(eight.get('synthetic_fixture') is not True,
                'production live path refuses synthetic_fixture host live evidence')

    require(source_root is not None, 'source_root required')
    observed = freshness.get('observed_unix')
    require(type(observed) in (int, float) and math.isfinite(observed),
            'freshness.observed_unix required')
    require(type(clock) in (int, float) and math.isfinite(clock),
            'live clock must be finite')
    require(observed <= clock, 'freshness.observed_unix must not be in the future')
    age = clock - observed
    require(0 <= age <= launch.MAX_FRESHNESS_AGE_SECONDS,
            f'freshness snapshot stale or invalid age={age}')
    require(freshness.get('source_root') == str(Path(source_root)),
            'freshness.source_root binding mismatch')
    ledger_bytes = json.dumps(ledger, sort_keys=True, separators=(',', ':')).encode()
    require(freshness.get('ledger_sha256')
            == hashlib.sha256(ledger_bytes).hexdigest(),
            'freshness.ledger_sha256 mismatch')

    archive_file = launch.require_nonsymlink_file(archive_path, 'archive_path')
    require(file_sha(archive_file) == archive_sha, 'archive_path bytes mismatch')
    junit_file = launch.require_nonsymlink_file(junit_path, 'junit_path')
    require(file_sha(junit_file) == junit_sha, 'junit_path bytes mismatch')
    source_review_file = launch.require_nonsymlink_file(
        source_review_path, 'source_review_path')
    require(file_sha(source_review_file) == source_review_sha,
            'source_review_path bytes mismatch')
    launch.require_nonsymlink_file(smoke_supervisor_path, 'smoke_supervisor_path')
    launch.require_nonsymlink_file(smoke_complete_path, 'smoke_complete_path')
    require(file_sha(smoke_supervisor_path) == c.SMOKE_SUPERVISOR_SHA,
            'smoke supervisor evidence hash mismatch')
    require(file_sha(smoke_complete_path) == c.SMOKE_COMPLETE_SHA,
            'smoke complete evidence hash mismatch')

    xml_tests, xml_fail, xml_err, xml_skip = launch._inspect_junit(junit_file)
    require(xml_fail == 0 and xml_err == 0 and xml_skip == 0,
            'JUnit must report zero failures/errors/skips')
    require(xml_tests == tests == review.get('tests_passed'),
            'JUnit/test count/review tests_passed disagreement')
    require(xml_tests >= launch.MIN_FULL_SUITE_TESTS,
            f'Full-suite floor {launch.MIN_FULL_SUITE_TESTS} not met')
    import xml.etree.ElementTree as ET
    root = ET.fromstring(junit_file.read_bytes().decode('utf-8'))
    cases = root.findall('.//testcase')
    require(cases and len(cases) == xml_tests,
            'Full-suite JUnit must expose matching testcase elements')
    require(sum(1 for case in cases if case.find('failure') is not None) == 0
            and sum(1 for case in cases if case.find('error') is not None) == 0
            and sum(1 for case in cases if case.find('skipped') is not None) == 0,
            'Hidden case-level failure/error/skip refused')

    note = json.loads(source_review_file.read_text())
    require(note.get('status') == launch.SOURCE_REVIEW_PASSED_STATUS,
            'source review must have independent_source_review_passed status')
    require(note.get('full_repository_suite') is True,
            'source review must attest full_repository_suite')
    require(note.get('launch_approval') is False,
            'source review must not grant launch_approval')
    require(note.get('source_files') == source_files,
            'source review source_files mismatch')
    require(note.get('packaging_source_files') == packaging_source_files,
            'source review packaging_source_files mismatch')
    if not injected_test_mode:
        require(note.get('synthetic_fixture') is not True,
                'production live path refuses synthetic_fixture source review')

    pkg.check_packaging_source_files(
        source_files, packaging_source_files,
        packaging_helper_sha256=packaging_helper_sha256)
    c.check_review(
        review, source_files, tests=tests, junit_sha=junit_sha,
        archive_sha=archive_sha, source_review_sha=source_review_sha)
    require(review.get('packaging_source_files') == packaging_source_files,
            'review.packaging_source_files mismatch')
    c.check_resource_receipt(review, proposal)
    c.check_idle(apps)
    verified = pkg.verify_packaging_source_files(
        source_root, source_files, packaging_source_files,
        packaging_helper_sha256=packaging_helper_sha256)
    launch.verify_archive_members_against_stage(
        archive_path, source_root,
        packaging_source_files=packaging_source_files,
        training_source_sha256=review.get(
            'training_source_sha256', c.parent.SOURCE))

    return {
        'status': 'ordinary_dropout_v1_live_preflight_validated_local_only',
        'execution': c.NAME,
        'job': c.JOB,
        'reserve_usd': c.RESERVE,
        'host_evidence': host_evidence,
        'host_module_sha256': host_evidence['host_module_sha256'],
        'host_live_evidence': eight,
        'observation_provenance': provenance,
        'injected_test_mode': bool(injected_test_mode),
        'packaging_source_files': verified,
        'launch_approval': False,
        'paid_submission': False,
        'live_authority': False,
    }


def revalidate_live_boundary_evidence(
        *,
        host_review_path,
        host_archive_path,
        host_tests_path,
        host_live_review_path,
        host_live_archive_path,
        host_live_junit_path,
        prior_gates):
    """Re-read live byte bindings at the provider boundary before effects."""
    host_evidence = sub.verify_host_submission_evidence(
        host_review_path=host_review_path,
        host_archive_path=host_archive_path,
        host_tests_path=host_tests_path)
    eight = verify_host_live_eight_file_evidence(
        host_live_review_path=host_live_review_path,
        host_live_archive_path=host_live_archive_path,
        host_live_junit_path=host_live_junit_path)
    require(host_evidence == prior_gates['host_evidence'],
            'live boundary host_evidence drifted since preflight')
    require(eight == prior_gates['host_live_evidence'],
            'live boundary eight-file evidence drifted since preflight')
    return host_evidence, eight


def make_pre_spawn_refresh(
        *,
        observer,
        prior_app_obs,
        prior_ledger_obs,
        prior_output_obs,
        prior_wandb_obs,
        source_root,
        packaging_source_files=None,
        source_files=None,
        packaging_helper_sha256=None,
        archive_path=None,
        archive_sha=None,
        source_review_path=None,
        source_review_sha=None,
        junit_path=None,
        junit_sha=None,
        tests=None,
        smoke_supervisor_path=None,
        smoke_complete_path=None,
        host_review_path=None,
        host_archive_path=None,
        host_tests_path=None,
        host_live_review_path=None,
        host_live_archive_path=None,
        host_live_junit_path=None,
        host_live_evidence=None,
        prior_gates=None,
        prior_freshness=None,
        review=None):
    """Refresh apps (owned excluded) + re-read actual file evidence bindings.

    Does NOT call ``require_successful_app_observation`` (full idle), which would
    reject the owned active app. Optional evidence kwargs are required in the
    production live entry; compact supervisor doubles may omit them.
    """
    def pre_spawn_refresh(*, owned_app_id):
        refreshed = observer.collect_app_list()
        # Raw/auth consistency first — idle policy applied after owned exclusion.
        apps = parse_authenticated_app_observation(refreshed)
        require_idle_apps_excluding_owned(apps, owned_app_id=owned_app_id)
        led = observer.collect_ledger_raw()
        require(led['raw_sha256'] == prior_ledger_obs['raw_sha256'],
                'pre-spawn remote ledger observation drifted')
        require(led.get('remote_path') == REMOTE_LEDGER_PATH,
                'pre-spawn ledger path mismatch')
        require(led.get('raw_bytes') == prior_ledger_obs.get('raw_bytes'),
                'pre-spawn remote ledger raw bytes drifted')
        out = observer.collect_output_inventory()
        require(out.get('remote_prefix') == REMOTE_OUTPUT_PREFIX,
                'pre-spawn output prefix mismatch')
        require(out.get('output_identity_present')
                == prior_output_obs.get('output_identity_present'),
                'pre-spawn remote output identity drifted')
        require(list(out.get('entries') or [])
                == list(prior_output_obs.get('entries') or []),
                'pre-spawn remote output inventory drifted')
        wb = observer.collect_wandb_identity()
        require_wandb_private_own(wb)
        require(wb.get('entity') == prior_wandb_obs.get('entity')
                and wb.get('project') == prior_wandb_obs.get('project')
                and wb.get('visibility') == prior_wandb_obs.get('visibility'),
                'pre-spawn W&B identity drifted')
        root = launch.require_nonsymlink_directory(source_root, 'source_root')
        clock = time.time()
        for label, obs in (
                ('app', refreshed),
                ('ledger', led),
                ('output', out),
                ('wandb', wb)):
            stamp = obs.get('observed_unix')
            require(type(stamp) in (int, float) and math.isfinite(stamp),
                    f'pre-spawn {label} observed_unix required')
            require(abs(clock - stamp) <= launch.MAX_FRESHNESS_AGE_SECONDS,
                    f'pre-spawn {label} observation stale vs refresh clock')
        if prior_freshness is not None:
            require(prior_freshness.get('source_root') == str(Path(source_root)),
                    'pre-spawn freshness.source_root binding mismatch')
            require(prior_freshness.get('ledger_raw_sha256')
                    == led['raw_sha256'],
                    'pre-spawn freshness ledger_raw_sha256 drift')
        # Re-read actual packaging/fibroid/archive/JUnit/smoke/host files — not
        # dict self-attestation — and compare to prior_gates hashes.
        if packaging_source_files is not None and source_files is not None:
            require(packaging_helper_sha256 is not None,
                    'pre-spawn packaging_helper_sha256 required with source maps')
            verified = pkg.verify_packaging_source_files(
                root, source_files, packaging_source_files,
                packaging_helper_sha256=packaging_helper_sha256)
            if prior_gates is not None:
                require(verified == prior_gates.get('packaging_source_files'),
                        'pre-spawn packaging_source_files drifted vs prior_gates')
            fibroid_digest = pkg.staged_fibroid_digest(root)
            if review is not None:
                expected_fibroid = review.get(
                    'training_source_sha256', c.parent.SOURCE)
                require(fibroid_digest == expected_fibroid,
                        'pre-spawn fibroid digest drifted vs review')
            if archive_path is not None:
                require(type(archive_sha) is str and c.valid_hash(archive_sha),
                        'pre-spawn archive_sha required with archive_path')
                require(file_sha(archive_path) == archive_sha,
                        'pre-spawn archive bytes drifted')
                launch.verify_archive_members_against_stage(
                    archive_path, root,
                    packaging_source_files=packaging_source_files,
                    training_source_sha256=(
                        review.get('training_source_sha256', c.parent.SOURCE)
                        if review is not None else fibroid_digest))
        elif packaging_source_files is not None:
            require(type(packaging_source_files) is dict
                    and set(packaging_source_files)
                    == set(pkg.packaging_candidate_rels()),
                    'pre-spawn packaging_source_files must remain exact21')
            for relative, digest in sorted(packaging_source_files.items()):
                path = launch.require_nonsymlink_file(
                    root / relative, f'pre-spawn source:{relative}')
                require(file_sha(path) == digest,
                        f'pre-spawn source digest drift:{relative}')
        if source_review_path is not None:
            require(type(source_review_sha) is str
                    and c.valid_hash(source_review_sha),
                    'pre-spawn source_review_sha required with source_review_path')
            review_file = launch.require_nonsymlink_file(
                source_review_path, 'pre-spawn source_review_path')
            require(file_sha(review_file) == source_review_sha,
                    'pre-spawn source review bytes drifted')
        if junit_path is not None:
            require(type(junit_sha) is str and c.valid_hash(junit_sha),
                    'pre-spawn junit_sha required with junit_path')
            junit_file = launch.require_nonsymlink_file(
                junit_path, 'pre-spawn junit_path')
            require(file_sha(junit_file) == junit_sha,
                    'pre-spawn junit bytes drifted')
            xml_tests, xml_fail, xml_err, xml_skip = launch._inspect_junit(
                junit_file)
            require(xml_fail == 0 and xml_err == 0 and xml_skip == 0,
                    'pre-spawn JUnit must report zero failures/errors/skips')
            if tests is not None:
                require(xml_tests == tests,
                        'pre-spawn JUnit tests count drifted')
        if smoke_supervisor_path is not None:
            launch.require_nonsymlink_file(
                smoke_supervisor_path, 'pre-spawn smoke_supervisor_path')
            require(file_sha(smoke_supervisor_path) == c.SMOKE_SUPERVISOR_SHA,
                    'pre-spawn smoke supervisor hash drift')
        if smoke_complete_path is not None:
            launch.require_nonsymlink_file(
                smoke_complete_path, 'pre-spawn smoke_complete_path')
            require(file_sha(smoke_complete_path) == c.SMOKE_COMPLETE_SHA,
                    'pre-spawn smoke complete hash drift')
        if (host_review_path is not None and host_archive_path is not None
                and host_tests_path is not None):
            host_evidence = sub.verify_host_submission_evidence(
                host_review_path=host_review_path,
                host_archive_path=host_archive_path,
                host_tests_path=host_tests_path)
            if prior_gates is not None:
                require(host_evidence == prior_gates.get('host_evidence'),
                        'pre-spawn host_evidence drifted vs prior_gates')
        if (host_live_review_path is not None
                and host_live_archive_path is not None
                and host_live_junit_path is not None):
            eight = verify_host_live_eight_file_evidence(
                host_live_review_path=host_live_review_path,
                host_live_archive_path=host_live_archive_path,
                host_live_junit_path=host_live_junit_path)
            if prior_gates is not None:
                require(eight == prior_gates.get('host_live_evidence'),
                        'pre-spawn host_live_evidence drifted vs prior_gates')
            if host_live_evidence is not None:
                require(eight == host_live_evidence,
                        'pre-spawn host_live_evidence drifted vs bound snapshot')
        elif host_live_evidence is not None:
            require(type(host_live_evidence) is dict
                    and host_live_evidence.get('host_live_archive_sha256'),
                    'pre-spawn host_live_evidence binding required')
            require(host_live_evidence.get('launch_approval') is not True,
                    'pre-spawn host_live_evidence must not grant launch_approval')
        require(type(prior_app_obs) is dict, 'prior_app_obs required')
    return pre_spawn_refresh


def default_live_dependencies(*, injected_test_mode):
    """Production wiring defaults. Injected tests must supply doubles instead."""
    require(injected_test_mode is False,
            'default live dependencies refused under injected_test_mode')
    runner = SubprocessCommandRunner()
    volume = LazyModalVolumeReader()
    wandb_client = LazyAuthenticatedWandbIdentityClient()
    observer = FixedOwnRemoteObserver(
        command_runner=runner, volume_reader=volume, wandb_client=wandb_client)
    loader = LazyReviewedStagedWrapperLoader()
    return observer, loader


def run_live_host_submission(
        *,
        output_dir,
        review,
        review_json,
        expected_review_sha256,
        ledger,
        packaging_source_files,
        source_files,
        expected_wrapper_source_digest,
        expected_origin_root,
        packaging_helper_sha256,
        source_root,
        proposal,
        tests,
        junit_sha,
        archive_sha,
        source_review_sha,
        archive_path,
        junit_path,
        source_review_path,
        smoke_supervisor_path,
        smoke_complete_path,
        host_review_path,
        host_archive_path,
        host_tests_path,
        host_live_review_path,
        host_live_archive_path,
        host_live_junit_path,
        observer=None,
        loader=None,
        receipt_sink=None,
        now_unix=None,
        injected_test_mode=False):
    """Usable live host entry: observe → gates → revalidate → bound lifecycle.

    Fake-only ``orchestrate_submission`` remains locked and unused.
    """
    # Fixed own checkout/branch guard at the public live boundary.
    launch.assert_own_checkout_identity(
        repo=REPO, check_git=(not injected_test_mode))
    if injected_test_mode:
        require(observer is not None and loader is not None,
                'injected_test_mode requires explicit observer and loader doubles')
        require(
            getattr(observer, 'name', '') in (
                'injected_read_only_observer', 'fixed_own_remote_observer'),
            'injected_test_mode observer must be explicitly labeled')
        if getattr(observer, 'name', '') == 'fixed_own_remote_observer':
            require(
                getattr(getattr(observer, 'command_runner', None), 'name', '')
                == 'injected_command_runner'
                and getattr(getattr(observer, 'volume_reader', None), 'name', '')
                == 'injected_volume_reader'
                and getattr(getattr(observer, 'wandb_client', None), 'name', '')
                == 'injected_wandb_identity_client',
                'fixed observer under injected mode requires inert '
                'runner/volume/wandb doubles')
        require(isinstance(loader, LazyReviewedStagedWrapperLoader)
                and getattr(loader, '_inert', False) is True,
                'injected_test_mode loader must be inert-labeled LazyReviewed...')
        provider_mode = tr.ProviderMode.injected_live_path()
    else:
        require(now_unix is None,
                'production live path refuses external now_unix clock override')
        if observer is None or loader is None:
            observer, loader = default_live_dependencies(
                injected_test_mode=False)
        provider_mode = tr.ProviderMode.live_paid()

    require(isinstance(observer, ReadOnlyProviderObserver)
            and type(observer) is not ReadOnlyProviderObserver,
            'explicit ReadOnlyProviderObserver required')
    require(isinstance(loader, tr.SdkModuleLoader)
            and type(loader) is not tr.SdkModuleLoader,
            'explicit SdkModuleLoader required')

    app_obs = observer.collect_app_list()
    ledger_obs = observer.collect_ledger_raw()
    output_obs = observer.collect_output_inventory()
    wandb_obs = observer.collect_wandb_identity()
    freshness = build_live_freshness(
        app_observation=app_obs,
        ledger_observation=ledger_obs,
        output_observation=output_obs,
        wandb_observation=wandb_obs,
        source_root=source_root,
        ledger=ledger,
        injected_test_mode=injected_test_mode)

    gates = validate_live_submission_gates(
        review=review,
        source_files=source_files,
        packaging_source_files=packaging_source_files,
        packaging_helper_sha256=packaging_helper_sha256,
        ledger=ledger,
        freshness=freshness,
        source_root=source_root,
        proposal=proposal,
        tests=tests,
        junit_sha=junit_sha,
        archive_sha=archive_sha,
        source_review_sha=source_review_sha,
        archive_path=archive_path,
        junit_path=junit_path,
        source_review_path=source_review_path,
        smoke_supervisor_path=smoke_supervisor_path,
        smoke_complete_path=smoke_complete_path,
        host_review_path=host_review_path,
        host_archive_path=host_archive_path,
        host_tests_path=host_tests_path,
        host_live_review_path=host_live_review_path,
        host_live_archive_path=host_live_archive_path,
        host_live_junit_path=host_live_junit_path,
        now_unix=now_unix,
        injected_test_mode=injected_test_mode)

    # Boundary revalidation — boolean "gates passed" is not authority.
    host_evidence, eight = revalidate_live_boundary_evidence(
        host_review_path=host_review_path,
        host_archive_path=host_archive_path,
        host_tests_path=host_tests_path,
        host_live_review_path=host_live_review_path,
        host_live_archive_path=host_live_archive_path,
        host_live_junit_path=host_live_junit_path,
        prior_gates=gates)

    lifecycle_permit = tr._issue_bound_lifecycle_permit(
        host_evidence=host_evidence,
        provider_mode=provider_mode,
        gate_attestation=gates)

    output_dir = launch.require_nonsymlink_directory(output_dir, 'output_dir')
    attempt = sub.create_attempt_identity(
        output_dir=output_dir,
        review_sha256=expected_review_sha256,
        archive_sha256=archive_sha,
        host_module_digest=host_evidence['host_module_sha256'],
        observation_provenance=freshness['observation_provenance'],
        host_evidence=host_evidence)
    attempt_path = attempt['attempt_path']
    events_path = attempt['events_path']
    attempt_id = attempt['record']['attempt_id']
    bound = dict(attempt['record'])
    bound['host_live_evidence'] = eight
    # Provider mode labels freeze at claim_transport_dispatch AFTER pristine
    # check. Writing paid_submission=True here makes require_pristine refuse
    # the only truthful live path (Main live_mode_20261202T205100).
    require(bound.get('paid_submission') is not True,
            'attempt must remain unpaid before transport claim')
    require(bound.get('app_id') in (None, ''),
            'attempt must not bind app_id before transport')
    sub.rewrite_owned_json(attempt_path, bound, expected_attempt_id=attempt_id)
    attempt['record'] = json.loads(Path(attempt_path).read_text())

    if receipt_sink is None:
        receipt_sink = disp.FilesystemReceiptSink(
            attempt_path=attempt_path,
            events_path=events_path,
            expected_attempt_id=attempt_id,
            expected_review_sha256=expected_review_sha256,
            expected_archive_sha256=archive_sha,
            expected_host_module_sha256=host_evidence['host_module_sha256'],
            expected_host_evidence=host_evidence)
    else:
        disp.require_filesystem_receipt_sink(receipt_sink)

    pre_spawn_refresh = make_pre_spawn_refresh(
        observer=observer,
        prior_app_obs=app_obs,
        prior_ledger_obs=ledger_obs,
        prior_output_obs=output_obs,
        prior_wandb_obs=wandb_obs,
        source_root=source_root,
        packaging_source_files=packaging_source_files,
        source_files=source_files,
        packaging_helper_sha256=packaging_helper_sha256,
        archive_path=archive_path,
        archive_sha=archive_sha,
        source_review_path=source_review_path,
        source_review_sha=source_review_sha,
        junit_path=junit_path,
        junit_sha=junit_sha,
        tests=tests,
        smoke_supervisor_path=smoke_supervisor_path,
        smoke_complete_path=smoke_complete_path,
        host_review_path=host_review_path,
        host_archive_path=host_archive_path,
        host_tests_path=host_tests_path,
        host_live_review_path=host_live_review_path,
        host_live_archive_path=host_live_archive_path,
        host_live_junit_path=host_live_junit_path,
        host_live_evidence=eight,
        prior_gates=gates,
        prior_freshness=freshness,
        review=review)

    transport_result = None
    try:
        transport_result = tr._execute_bound_provider_lifecycle(
            lifecycle_permit=lifecycle_permit,
            loader=loader,
            receipt_sink=receipt_sink,
            attempt_path=attempt_path,
            expected_attempt_id=attempt_id,
            review_json=review_json,
            expected_review_sha256=expected_review_sha256,
            archive_sha=archive_sha,
            packaging_source_files=packaging_source_files,
            source_files=source_files,
            expected_wrapper_source_digest=expected_wrapper_source_digest,
            expected_origin_root=expected_origin_root,
            source_root=source_root,
            host_evidence=host_evidence,
            provider_mode=provider_mode,
            review=review,
            pre_spawn_refresh=pre_spawn_refresh)

        readback = disp.readback_dispatch_receipts(
            attempt_path=attempt_path,
            events_path=events_path,
            expected_attempt_id=attempt_id,
            expected_review_sha256=expected_review_sha256,
            expected_archive_sha256=archive_sha,
            expected_host_module_sha256=host_evidence['host_module_sha256'],
            expected_host_evidence=host_evidence)
        record = readback['record']
        require(record.get('app_id') == transport_result['app_id'],
                'live readback app_id disagrees with transport')
        require(record.get('function_call_id')
                == transport_result['function_call_id'],
                'live readback function_call_id disagrees with transport')
        require(record.get('paid_submission') == provider_mode.paid_submission,
                'readback paid_submission drifted from bound mode')
        require(record.get('synthetic') == provider_mode.synthetic,
                'readback synthetic drifted from bound mode')
        require(record.get('status') == provider_mode.status_on_success
                or record.get('validated_provider_identity') is True,
                'readback status/mode inconsistent')

        final = dict(record)
        final['status'] = provider_mode.status_on_success
        final.update(provider_mode.as_dict())
        final['live_observation_authority'] = False
        final['launch_approval'] = False
        final['completion_claimed'] = False
        final['training_claimed'] = False
        final['audit_claimed'] = False
        sub.rewrite_owned_json(
            attempt_path, final, expected_attempt_id=attempt_id)
        sub.append_event(events_path, {
            'event': final['status'],
            'attempt_id': attempt_id,
            'app_id': transport_result['app_id'],
            'function_call_id': transport_result['function_call_id'],
            'unix': time.time(),
            **provider_mode.as_dict(),
        })

        return {
            'submitted': True,
            'status': final['status'],
            'execution': c.NAME,
            'job': c.JOB,
            'attempt_id': attempt_id,
            'attempt_path': str(attempt_path),
            'events_path': str(events_path),
            'app_id': transport_result['app_id'],
            'function_call_id': transport_result['function_call_id'],
            'live_observation_authority': False,
            'launch_approval': False,
            'completion_claimed': False,
            'training_claimed': False,
            'audit_claimed': False,
            'transport': transport_result,
            'host_live': eight,
            'freshness': {
                'observation_provenance': freshness['observation_provenance'],
                'app_observation': freshness['app_observation'],
                'ledger_raw_sha256': freshness['ledger_raw_sha256'],
                'wandb': freshness['wandb'],
            },
            **provider_mode.as_dict(),
        }
    except Exception as exc:
        observed = dict(getattr(exc, 'observed_ids', {}) or {})
        if transport_result is not None:
            if observed.get('app_id') in (None, ''):
                observed['app_id'] = transport_result.get('app_id')
            if observed.get('function_call_id') in (None, ''):
                observed['function_call_id'] = transport_result.get(
                    'function_call_id')
        if not hasattr(exc, 'observed_ids'):
            exc.observed_ids = dict(observed)
        try:
            current = json.loads(Path(attempt_path).read_text())
            current.update(provider_mode.as_dict())
            current['status'] = 'uncertain_pending_reconciliation'
            # Durable owned app identity survives pre-spawn refusal (0 spawn).
            if observed.get('app_id'):
                current['app_id'] = observed['app_id']
                current['raw_returned_app_id'] = (
                    current.get('raw_returned_app_id') or observed['app_id'])
            if observed.get('function_call_id'):
                current['function_call_id'] = (
                    current.get('function_call_id')
                    or observed['function_call_id'])
            sub.rewrite_owned_json(
                attempt_path, current, expected_attempt_id=attempt_id)
        except Exception as rewrite_exc:
            # Preserve primary error and this secondary — never swallow.
            if not hasattr(exc, 'secondary_failures') or exc.secondary_failures is None:
                exc.secondary_failures = []
            else:
                exc.secondary_failures = list(exc.secondary_failures)
            exc.secondary_failures.append(rewrite_exc)
        disp._persist_failure_state(
            attempt_path=attempt_path,
            events_path=events_path,
            expected_attempt_id=attempt_id,
            exc=exc,
            observed=observed)
        raise
