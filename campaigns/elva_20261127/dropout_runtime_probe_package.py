"""Offline metadata-probe packaging only. No provider, data or ledger access.

This NEW 44-file candidate closure is distinct from the frozen failed image.
Its campaign files contain only the scientific import closure. All 32 original
fibroid files are retained for the unchanged source digest, including six legacy
provider modules that the diagnostic must NEVER import. No budget adapter,
credentials, MRI, checkpoints or parent data are included. It is not a cloud
execution image or launch review; a separate wrapper/worker is still needed.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile

REPO = Path(__file__).absolute().parents[2]
OUTPUTS = REPO / 'campaigns/elva_20261127/run_outputs'
ARCHIVE = 'scientific_sources.tar.gz'
MANIFEST = 'PREPARATION_ONLY.json'
MAX_SOURCE_BYTES = 4 * 1024 ** 2
MIN_FREE_BYTES = 5 * 1024 ** 3
FAILED_SOURCE_REVIEW_SHA = 'e0a8a7e2e99a00ac714aa473e5fc1336460fc9063134482c1f38ebc44b1f80f6'
FIBROID_SHA = '4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540'
LEGACY_PROVIDER_FILES = (
    'fibroid/modal_app.py', 'fibroid/modal_bn_recalibrate.py',
    'fibroid/modal_campaign.py', 'fibroid/modal_continuation.py',
    'fibroid/modal_paired.py', 'fibroid/modal_rsc5.py',
)
# Exact recorded bytes, not a fresh unreviewed glob or caller-supplied allowlist.
FILES = {
    "campaigns/elva_20261127/audit_dropout.py": "c1f6e570eb51e0164abc7d672b78057b8686326359973ce5c75a49e0c7bfead4",
    "campaigns/elva_20261127/audit_pilot.py": "71f9a33df6fb32f068a2b70d28c0f505de1cb2c1e665ef4babe8814ad0c99d8b",
    "campaigns/elva_20261127/dropout_bounded_sink.py": "d6047c37294afcc08e9592cdfa2f846ad1f30e8dd4ae198850cdc4a1cf6709e7",
    "campaigns/elva_20261127/dropout_checkpoint_audit.py": "d4d79c41b9add94127f70bd78d3d4de9cd4b624db59a44aae3643363cf524d42",
    "campaigns/elva_20261127/dropout_mask_audit.py": "bf135e13dceb390de860a29c695512d11409747c92e2c54b9911b3794409b555",
    "campaigns/elva_20261127/dropout_parent_binding.py": "2fd550d3b8d3fe162b9b3a2e959dc92c254e31a981a70bea552fc286d1e83995",
    "campaigns/elva_20261127/dropout_pipeline.py": "7cdf838a99318496e57a39a3f3c8b85d71f58dd80790d1e7fef0306cbe0c0d7d",
    "campaigns/elva_20261127/dropout_production_data.py": "890462eb947eb4aedc4e3ff155b05e6c1b8bd50e0983fe0e075c27f93c86cfef",
    "campaigns/elva_20261127/dropout_runner.py": "97eedc50edfcc20213985a7b3b7a630a25fcde305ee32544189ea6df6fba0428",
    "campaigns/elva_20261127/dropout_runtime_evidence.py": "2f23d6c8e7ced06315a855866d8efdff125fffc9f548f2393c8c2086f9f8e3ec",
    "campaigns/elva_20261127/matched_dropout.py": "3182a5a45c4415dce67a05ce6af877a47749cfc5978b4282c9919af7a2bc3ca9",
    "campaigns/elva_20261127/mean_teacher_mount_contract.py": "ade137504ac07cf6a119157d02a9147685f08c3f6710bdf8f825090c52c6bc85",
    "fibroid/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "fibroid/bn_recalibrate.py": "72f1d8249b8dfdaa13946f3009fce5baa44ae95d862ebdbc8e0ad6a4d83ad129",
    "fibroid/continuation.py": "5454d29154a385047beae620570dcb27b61ef8b6fca45e41a1cd95f874d266c2",
    "fibroid/continuation_budget.py": "3f7669b73915b842736bbd097d8b50e0cfa7c1e249c6ca36585bdc5c7837255e",
    "fibroid/data.py": "ed791c5d57dd8a479edb9e2cecca81125589e8b63bda0362c600631f919a2f95",
    "fibroid/download_stage3_cache.py": "b74662d4aca5619ff8f41f06b6612962ab59a594344cfe8a9fdc1429220c20ee",
    "fibroid/experiment.py": "efe5e52316bb2a9049746bd73f2a3a45da2563e444018438840790564881dbc4",
    "fibroid/frozen_bn.py": "6613e7225411a495daadf6f13a55d24a64805ffcc405362472d7f4bbe8eccf44",
    "fibroid/losses.py": "4db005a0abfa028aa1e70b67a188c92390be14947d8cb85428f44837e64cef6a",
    "fibroid/metrics.py": "fe07f05d87611c243fac527f8fd0bf98c0d2e3528f843492ab5a6bd872ffc220",
    "fibroid/modal_app.py": "db22cddfe604ef5aa34a59e087fed41ebf9a3c557ae60a8eac359927be0258fd",
    "fibroid/modal_bn_recalibrate.py": "52d641bcde3590c8efba840f46a524698a82bc81d5aed2d5efcc8a431d0fbe4c",
    "fibroid/modal_campaign.py": "c63b846076feadb86036ee1570c925ad6a355f80b1513b83887527a47323cdc1",
    "fibroid/modal_continuation.py": "2b224570aab83d5e614fdb2461a70bbb699adc8dff87ef4de7211f3cd9dfaa24",
    "fibroid/modal_paired.py": "0b1619b974b83c4c91a27c7145ed5778d563233b318ac33ec33c82251fec9e09",
    "fibroid/modal_rsc5.py": "b8e65ad9d853abaa7cc30f5eb76301c8df915a02c24de14d398d390320d3d482",
    "fibroid/model.py": "6480d29daa6cd27c7f784aa8e6de45ca2b74e7da6a953614e86db5b1a710c31f",
    "fibroid/paired_augmentation.py": "191b50a025919bb6bf9f3251fddca62aa76ca226f56b7284297dbef87a0e127b",
    "fibroid/paired_continuation.py": "94e4f7b33b9b228fce0a4ef7f58c9d5f871654a0ada149d3954683f43854fa3e",
    "fibroid/prepare.py": "e885df610b1de9b4b15b5e50821279d76ed282a660a6263ad1f748b933f4c823",
    "fibroid/qc_audit.py": "9ee5f124435ed301ba75beb46c8328f5d37fdbc0f162e5b541c758245b91897b",
    "fibroid/qc_edits.py": "da5478c9e455f97c47ab65e06b73ed3efeaeac1b7387dafb911ad8cce64e9429",
    "fibroid/qc_energy_audit.py": "e4dfffc8a54c6312d285e588d968178760e4ddfec140352b6630cbafabceff86",
    "fibroid/qc_energy_match.py": "40ca37e563b4a6e93d474acff04ef4b14f0ce75e531cec76defa9f5141798ebc",
    "fibroid/qc_features.py": "2e8c11b60409a7ce4388842e25c2316fcd111913fbedb1efb7427555b2b2a3e1",
    "fibroid/qc_selection.py": "7c0b5f7c5b6d92fdb7500a38346d265a8c727235ea95592df421e383168f2f7a",
    "fibroid/rsc_suppress.py": "95dde3bcf0a5d57235ca1d2756aacc06a336bc916e9892f16771848626e6f90f",
    "fibroid/summarize.py": "43e689626bdf09754cc07a2384860e20d917ad60f7fd42f8429c1665c9b1ffd9",
    "fibroid/suppress.py": "01006c8597f3ee32fce0509552bb7832f921d54d0d5f59b2c7c15e8bfeb3c8b3",
    "fibroid/train.py": "d011ce89a37a93472deaab89ae257cad79a7251a80100b740e13b0165f9c5e71",
    "fibroid/train_rsc5.py": "0926b12fb97fa0ebf392aa4a677634c6dba24f7d8a81f91360abbec25e23f6f2",
    "fibroid/validation_report.py": "0224c7ee54600af9af925201343362e27ee2da625eba4b1b1f52ce89d9e1cb89"
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(path):
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts, 'Absolute canonical path required')
    require(path.is_dir() and not path.is_symlink() and path.resolve(strict=True) == path,
            'Directory alias or missing directory')
    return path


def child(root, relative):
    path = root
    for part in Path(relative).parts:
        require(part not in ('', '.', '..'), 'Unsafe relative component')
        path = path / part
        require(not path.is_symlink(), 'Source symlink refused')
    require(path.is_file() and path.resolve(strict=True) == path, 'Missing canonical source')
    require(path.stat().st_size <= MAX_SOURCE_BYTES, 'Oversized source')
    return path


def snapshot(root, *, exact=False):
    root = canonical(root)
    if exact:
        found = []
        directories = {str(parent) for name in FILES for parent in Path(name).parents
                       if str(parent) != '.'}
        for p in root.rglob('*'):
            require(not p.is_symlink(), 'Staged symlink refused')
            if p.is_file():
                found.append(p.relative_to(root).as_posix())
            else:
                require(p.is_dir() and p.relative_to(root).as_posix() in directories,
                        'Unexpected staged directory/type')
        require(set(found) == set(FILES), 'Exact staged source closure required')
    values = {}
    for name, digest in FILES.items():
        raw = child(root, name).read_bytes()
        require(sha(raw) == digest, 'Source digest mismatch: ' + name)
        values[name] = raw
    require(sum(map(len, values.values())) <= MAX_SOURCE_BYTES, 'Source byte bound exceeded')
    h = hashlib.sha256()
    for name in sorted(n for n in values if n.startswith('fibroid/')):
        h.update(Path(name).name.encode() + b'\0' + values[name] + b'\0')
    require(h.hexdigest() == FIBROID_SHA, 'Frozen fibroid digest mismatch')
    return values


def archive_bytes(values):
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode='wb', filename='', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w', format=tarfile.USTAR_FORMAT) as tar:
            for name in sorted(values):
                info = tarfile.TarInfo(name)
                info.size = len(values[name])
                info.mode = 0o444
                info.mtime = info.uid = info.gid = 0
                tar.addfile(info, io.BytesIO(values[name]))
    raw = out.getvalue()
    require(len(raw) <= MAX_SOURCE_BYTES, 'Archive byte bound exceeded')
    return raw


def expected_manifest(values, archive):
    return dict(schema='runtime_probe_scientific_package_v1', status='PREPARATION_ONLY',
                files=dict(FILES), file_count=len(FILES),
                source_bytes=sum(map(len, values.values())),
                archive_file=ARCHIVE, archive_bytes=len(archive), archive_sha256=sha(archive),
                frozen_failed_source_review_sha256=FAILED_SOURCE_REVIEW_SHA,
                frozen_fibroid_sha256=FIBROID_SHA, new_cloud_observation=False,
                legacy_provider_sources_retained_for_frozen_digest=list(LEGACY_PROVIDER_FILES),
                legacy_provider_imports_permitted=False,
                production_repair=False, launch_approval=False, paid_job_submitted=False,
                parent_metadata_included=False, pixels_included=False,
                note='Scientific import closure only; separate worker/wrapper/review required.')


def write_new(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    require(path.read_bytes() == raw, 'Written-byte readback mismatch')


def prepare(destination, *, source_root=REPO):
    """Create a compact fresh own-campaign stage and deterministic candidate tar.

    No overwrites or automatic cleanup, even on failure. This function only
    prepares local artifacts, does not import their modules or call a provider.
    """
    dest = Path(destination)
    parent = canonical(dest.parent)
    allowed = canonical(OUTPUTS)
    require(parent == allowed or parent.is_relative_to(allowed), 'Own campaign outputs only')
    require(dest.name not in ('', '.', '..') and not dest.exists() and not dest.is_symlink(),
            'Fresh non-aliased output identity required')
    require(shutil.disk_usage(parent).free >= MIN_FREE_BYTES + 2 * MAX_SOURCE_BYTES,
            'Retain five GiB free')
    values = snapshot(source_root)
    archive = archive_bytes(values)
    manifest = expected_manifest(values, archive)
    dest.mkdir(mode=0o700)
    stage = dest / 'source'
    stage.mkdir()
    for name, raw in values.items():
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_new(path, raw)
    write_new(dest / ARCHIVE, archive)
    write_new(dest / MANIFEST, (json.dumps(manifest, sort_keys=True, indent=2) + '\n').encode())
    require(snapshot(source_root) == values, 'Original source changed during packaging')
    verify(dest)
    return manifest


def verify(destination):
    """Re-read every staged/archive byte; never turn this into launch authority."""
    dest = canonical(destination)
    require({p.name for p in dest.iterdir()} == {'source', ARCHIVE, MANIFEST},
            'Unexpected candidate artifact')
    values = snapshot(dest / 'source', exact=True)
    archive_path = child(dest, ARCHIVE)
    archive = archive_path.read_bytes()
    require(archive == archive_bytes(values), 'Archive differs from exact deterministic closure')
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
        members = tar.getmembers()
        require([m.name for m in members] == sorted(FILES), 'Archive member names/duplicates')
        for member in members:
            require(member.isfile() and member.mode == 0o444 and member.uid == member.gid == 0
                    and member.mtime == 0, 'Archive member metadata/type')
            require(tar.extractfile(member).read() == values[member.name], 'Archive source byte mismatch')
    manifest = json.loads(child(dest, MANIFEST).read_bytes())
    require(manifest == expected_manifest(values, archive), 'Candidate manifest drift')
    return manifest

