"""Synthetic colored squares only; no remote API or medical-image access."""
import copy
import hashlib
import io
from pathlib import Path

from PIL import Image
import pytest
from campaigns.elva_20261127 import sync_native_qualitative as q
from tests.test_native_result_gate import fixture as base_fixture, write


class Volume:
    def __init__(self, files): self.files, self.reads = files, []
    def read_file(self, path):
        self.reads.append(path)
        yield self.files[path]


def fixture(out):
    root, audit, _, _, inventory = base_fixture(out)
    b = io.BytesIO()
    Image.new('RGB', (4, 4), (20, 40, 60)).save(b, format='JPEG')
    data = b.getvalue()
    files = {}
    for key in audit['artifact_inventory']:
        if key.endswith('.jpg'):
            audit['artifact_inventory'][key] = hashlib.sha256(data).hexdigest()
            inventory[key] = len(data)
            files[q.PREFIX + 'results/' + key] = data
            (root / 'results' / key).unlink()  # Remove only synthetic fixture images.
    audit['artifact_inventory_sha256'] = q.json_sha(audit['artifact_inventory'])
    write(root / 'NATIVE_AUDIT.json', audit)
    return root, audit, inventory, Volume(files)


def test_plan_is_read_only_and_images_only(tmp_path):
    root, _, inv, volume = fixture(tmp_path)
    before = {p: q.sha(p) for p in tmp_path.rglob('*') if p.is_file()}
    result = q.plan(tmp_path, 'native_detail', 'final', inv, q.BUFFER+q.BATCH)
    assert result['cloud_images'] == result['missing_images'] == 72
    assert len(result['batch']) == 72 and result['already_local_verified'] == 0
    assert all(r['path'].endswith('.jpg') for r in result['batch'])
    assert result['supervisor_acceptance'] is False and not volume.reads
    assert {p: q.sha(p) for p in tmp_path.rglob('*') if p.is_file()} == before
    assert not (root / 'supervisor_acceptance.json').exists()


def test_verified_local_image_fetch_and_idempotent_replanning(tmp_path):
    root, _, inv, volume = fixture(tmp_path)
    plan = q.plan(tmp_path, 'reduced_detail', 'best', inv, q.BUFFER+q.BATCH)
    result = q.fetch_batch(tmp_path, plan, volume, disk_free=lambda: q.BUFFER+q.BATCH)
    assert result['downloaded_images'] == 72 and result['public_uploads'] == 0
    assert len(volume.reads) == 72 and all(p.endswith('.jpg') for p in volume.reads)
    assert not list(root.rglob('*.download.partial'))
    again = q.plan(tmp_path, 'reduced_detail', 'best', inv, q.BUFFER+q.BATCH)
    assert again['already_local_verified'] == 72 and not again['batch']
    other = q.plan(tmp_path, 'reduced_detail', 'final', inv, q.BUFFER+q.BATCH)
    assert other['already_local_verified'] == 36 and len(other['batch']) == 36
    assert not (root / 'supervisor_acceptance.json').exists()


def test_bounded_partial_batch_and_honest_remaining_count(tmp_path, monkeypatch):
    _, _, inv, volume = fixture(tmp_path)
    monkeypatch.setattr(q, 'MAX_FILES', 2)
    plan = q.plan(tmp_path, 'native_detail', 'final', inv, q.BUFFER+q.BATCH)
    assert len(plan['batch']) == 2 and plan['remaining_after_batch'] == 70
    result = q.fetch_batch(tmp_path, plan, volume, disk_free=lambda: q.BUFFER+q.BATCH)
    assert result['remaining_images'] == 70 and len(volume.reads) == 2
    assert q.plan(tmp_path, 'native_detail', 'final', inv, q.BUFFER+q.BATCH)['already_local_verified'] == 2


@pytest.mark.parametrize('fault', ['no_audit', 'pending_audit', 'changed_review', 'bad_inventory',
    'one_arm', 'short_arm', 'test_pixels', 'test_patient', 'local_failure', 'cloud_failure',
    'changed_manifest', 'missing_image', 'large_image', 'disk_full'])
def test_fail_closed_before_any_image_reads(tmp_path, fault):
    root, audit, inv, volume = fixture(tmp_path)
    free = q.BUFFER+q.BATCH
    if fault == 'no_audit': (root / 'NATIVE_AUDIT.json').unlink()
    elif fault == 'changed_manifest': write(root / 'results/native_detail/qualitative_final.json', {})
    elif fault == 'local_failure': write(root / 'FAILED.json', {'fixture': True})
    elif fault == 'cloud_failure': inv['native_detail/FAILED.json'] = 3
    elif fault == 'missing_image': inv.pop('native_detail/qualitative/final/val0.jpg')
    elif fault == 'large_image': inv['native_detail/qualitative/final/val0.jpg'] = q.SINGLE+1
    elif fault == 'disk_full': free = q.BUFFER-1
    else:
        if fault == 'pending_audit': audit['status'] = 'pending'
        elif fault == 'changed_review': audit['review_sha256'] = 'wrong'
        elif fault == 'bad_inventory': audit['artifact_inventory_sha256'] = 'wrong'
        elif fault == 'one_arm': audit['results'] = audit['results'][:1]
        elif fault == 'short_arm': audit['results'][1]['complete']['completed_epochs'] = 11
        elif fault == 'test_pixels': audit['test_pixels_loaded'] = 1
        elif fault == 'test_patient': audit['split']['test_not_loaded'][0] = 'val0'
        write(root / 'NATIVE_AUDIT.json', audit)
    with pytest.raises((ValueError, FileNotFoundError)):
        q.plan(tmp_path, 'native_detail', 'final', inv, free)
    assert not volume.reads


@pytest.mark.parametrize('path', ['../escape.jpg', '/tmp/escape.jpg',
    'native_detail/best.pt', 'native_detail/qualitative/final/a.npz',
    'native_detail/qualitative/best/a.jpg', 'reduced_detail/qualitative/final/a.jpg',
    'native_detail/qualitative/final/../../cache/a.jpg'])
def test_path_scope_guard(tmp_path, path):
    with pytest.raises(ValueError): q.image_target(tmp_path, path, 'native_detail', 'final')


def test_symlink_destination_is_not_a_write_authority(tmp_path):
    root, _, inv, volume = fixture(tmp_path)
    folder = root / 'results/native_detail/qualitative/final'
    outside = tmp_path / 'outside.jpg'; outside.write_bytes(b'original user file fixture')
    (folder / 'val0.jpg').symlink_to(outside)
    with pytest.raises(ValueError, match='Symlink|symlink'):
        q.plan(tmp_path, 'native_detail', 'final', inv, q.BUFFER+q.BATCH)
    assert outside.read_bytes() == b'original user file fixture' and not volume.reads


def test_wrong_existing_image_preserved(tmp_path):
    root, _, inv, _ = fixture(tmp_path)
    f = root / 'results/native_detail/qualitative/final/val0.jpg'
    f.write_bytes(b'preserve me')
    with pytest.raises(ValueError, match='preserve'):
        q.plan(tmp_path, 'native_detail', 'final', inv, q.BUFFER+q.BATCH)
    assert f.read_bytes() == b'preserve me'


@pytest.mark.parametrize('fault', ['bad_bytes', 'oversized_stream', 'low_disk', 'changed_plan',
                                  'changed_audit', 'destination_appeared', 'duplicate_plan'])
def test_fetch_never_commits_bad_or_overwriting_data(tmp_path, fault):
    root, audit, inv, volume = fixture(tmp_path)
    plan = q.plan(tmp_path, 'native_detail', 'final', inv, q.BUFFER+q.BATCH)
    row = plan['batch'][0]
    remote = q.PREFIX+'results/'+row['path']
    dest = root / 'results' / row['path']
    free = lambda: q.BUFFER+q.BATCH
    if fault == 'bad_bytes': volume.files[remote] = b'x'*row['bytes']
    elif fault == 'oversized_stream': volume.files[remote] += b'x'
    elif fault == 'low_disk': free = lambda: q.BUFFER
    elif fault == 'changed_plan': row['sha256'] = 'a'*64
    elif fault == 'changed_audit':
        audit['comment'] = 'changed'; write(root / 'NATIVE_AUDIT.json', audit)
    elif fault == 'destination_appeared': dest.write_bytes(b'preserve race fixture')
    elif fault == 'duplicate_plan': plan['batch'].append(copy.deepcopy(row))
    with pytest.raises((ValueError, FileExistsError)):
        q.fetch_batch(tmp_path, plan, volume, disk_free=free)
    assert not dest.exists() or dest.read_bytes() == b'preserve race fixture'


def test_valid_hash_but_nonimage_payload_not_written(tmp_path):
    root, audit, inv, volume = fixture(tmp_path)
    key = 'native_detail/qualitative/final/val0.jpg'
    data = b'not a real image'
    volume.files[q.PREFIX+'results/'+key] = data
    inv[key] = len(data)
    audit['artifact_inventory'][key] = hashlib.sha256(data).hexdigest()
    audit['artifact_inventory_sha256'] = q.json_sha(audit['artifact_inventory'])
    write(root / 'NATIVE_AUDIT.json', audit)
    plan = q.plan(tmp_path, 'native_detail', 'final', inv, q.BUFFER+q.BATCH)
    with pytest.raises(OSError): q.fetch_batch(tmp_path, plan, volume, disk_free=lambda: q.BUFFER+q.BATCH)
    assert not (root / 'results' / key).exists()
