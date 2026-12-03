"""Synthetic mount-contract tests. No Modal/network/real pixels."""
from pathlib import Path

import pytest

from campaigns.elva_20261127 import mean_teacher_mount_contract as mc


@pytest.fixture
def reviewed_mount(tmp_path):
    """Legitimate provider-style mount: logical symlink → physical canonical."""
    physical = (tmp_path / 'modal_volume' / 'elva_campaign').resolve()
    physical.mkdir(parents=True)
    nested = physical / 'results'
    nested.mkdir()
    child = nested / 'cache_inventory.json'
    child.write_text('{"synthetic":true}', encoding='utf-8')
    logical = tmp_path / 'runs' / 'elva_campaign'
    logical.parent.mkdir(parents=True)
    logical.symlink_to(physical, target_is_directory=True)
    return {
        'requested_root': logical,
        'reviewed_logical_root': logical,
        'approved_canonical_root': physical,
        'relative_child': 'results/cache_inventory.json',
        'child': child,
    }


def test_accepts_explicitly_reviewed_mount_symlink(reviewed_mount):
    proof = mc.resolve_reviewed_mount_child(
        requested_root=reviewed_mount['requested_root'],
        reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
        approved_canonical_root=reviewed_mount['approved_canonical_root'],
        relative_child=reviewed_mount['relative_child'])
    assert proof['requested_root'] == str(reviewed_mount['requested_root'])
    assert proof['approved_canonical_root'] == str(reviewed_mount['approved_canonical_root'])
    assert proof['child_path'] == str(reviewed_mount['child'].resolve())
    assert proof['relative_child'] == 'results/cache_inventory.json'
    assert proof['child_is_symlink'] is False
    assert proof['writes'] is False
    assert proof['production_integration'] is False


def test_roots_helper_records_requested_and_canonical(reviewed_mount):
    roots = mc.verify_reviewed_mount_roots(
        requested_root=reviewed_mount['requested_root'],
        reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
        approved_canonical_root=reviewed_mount['approved_canonical_root'])
    assert roots['requested_resolves_to_canonical'] is True
    assert roots['approved_canonical_root'] == str(reviewed_mount['approved_canonical_root'])


def test_rejects_unapproved_canonical_target(reviewed_mount, tmp_path):
    other = (tmp_path / 'other_volume').resolve()
    other.mkdir()
    with pytest.raises(RuntimeError, match='approved canonical'):
        mc.resolve_reviewed_mount_child(
            requested_root=reviewed_mount['requested_root'],
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=other,
            relative_child=reviewed_mount['relative_child'])


def test_rejects_wrong_logical_root(reviewed_mount, tmp_path):
    wrong_logical = tmp_path / 'wrong_logical'
    wrong_logical.symlink_to(reviewed_mount['approved_canonical_root'], target_is_directory=True)
    with pytest.raises(RuntimeError, match='reviewed logical'):
        mc.resolve_reviewed_mount_child(
            requested_root=wrong_logical,
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=reviewed_mount['approved_canonical_root'],
            relative_child=reviewed_mount['relative_child'])


def test_rejects_unapproved_mount_alias(reviewed_mount, tmp_path):
    # Same physical bytes reachable via a second alias that is NOT the reviewed logical.
    alias = tmp_path / 'alias_runs'
    alias.symlink_to(reviewed_mount['approved_canonical_root'], target_is_directory=True)
    with pytest.raises(RuntimeError, match='reviewed logical'):
        mc.verify_reviewed_mount_roots(
            requested_root=alias,
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=reviewed_mount['approved_canonical_root'])


def test_rejects_relative_requested_root(reviewed_mount):
    with pytest.raises(RuntimeError, match='absolute'):
        mc.verify_reviewed_mount_roots(
            requested_root='runs/relative',
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=reviewed_mount['approved_canonical_root'])


def test_rejects_parent_traversal_child(reviewed_mount):
    with pytest.raises(RuntimeError, match='traversal'):
        mc.resolve_reviewed_mount_child(
            requested_root=reviewed_mount['requested_root'],
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=reviewed_mount['approved_canonical_root'],
            relative_child='../secret.json')


def test_rejects_absolute_child(reviewed_mount):
    with pytest.raises(RuntimeError, match='relative'):
        mc.validate_relative_child('/etc/passwd')


def test_rejects_missing_child(reviewed_mount):
    with pytest.raises(RuntimeError, match='missing'):
        mc.resolve_reviewed_mount_child(
            requested_root=reviewed_mount['requested_root'],
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=reviewed_mount['approved_canonical_root'],
            relative_child='results/does_not_exist.json')


def test_rejects_nonregular_child_directory(reviewed_mount):
    with pytest.raises(RuntimeError, match='regular file'):
        mc.resolve_reviewed_mount_child(
            requested_root=reviewed_mount['requested_root'],
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=reviewed_mount['approved_canonical_root'],
            relative_child='results')


def test_rejects_within_root_child_symlink(reviewed_mount):
    canonical = reviewed_mount['approved_canonical_root']
    target = canonical / 'results' / 'cache_inventory.json'
    alias = canonical / 'results' / 'alias_inventory.json'
    alias.symlink_to(target)
    with pytest.raises(RuntimeError, match='symlink'):
        mc.resolve_reviewed_mount_child(
            requested_root=reviewed_mount['requested_root'],
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=canonical,
            relative_child='results/alias_inventory.json')


def test_rejects_escaped_child_symlink(reviewed_mount, tmp_path):
    outside = tmp_path / 'outside.json'
    outside.write_text('secret', encoding='utf-8')
    escaped = reviewed_mount['approved_canonical_root'] / 'results' / 'escape.json'
    escaped.symlink_to(outside)
    with pytest.raises(RuntimeError, match='symlink'):
        mc.resolve_reviewed_mount_child(
            requested_root=reviewed_mount['requested_root'],
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=reviewed_mount['approved_canonical_root'],
            relative_child='results/escape.json')


def test_does_not_infer_canonical_from_requested_alone(reviewed_mount, tmp_path):
    """Caller must supply approved canonical independently; wrong supply fails closed."""
    # Even though requested.resolve() is knowable, a mismatched reviewed canonical is refused.
    decoy = (tmp_path / 'decoy_canonical').resolve()
    decoy.mkdir()
    with pytest.raises(RuntimeError):
        mc.verify_reviewed_mount_roots(
            requested_root=reviewed_mount['requested_root'],
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=decoy)


def test_approved_canonical_cannot_be_symlink(reviewed_mount, tmp_path):
    linked_canonical = tmp_path / 'linked_canonical'
    linked_canonical.symlink_to(reviewed_mount['approved_canonical_root'], target_is_directory=True)
    with pytest.raises(RuntimeError, match='canonical'):
        mc.verify_reviewed_mount_roots(
            requested_root=reviewed_mount['requested_root'],
            reviewed_logical_root=reviewed_mount['reviewed_logical_root'],
            approved_canonical_root=linked_canonical)


def test_documented_logical_constants_are_absolute():
    assert mc.REVIEWED_LOGICAL_EVIDENCE_ROOT.is_absolute()
    assert mc.REVIEWED_LOGICAL_CACHE_ROOT.is_absolute()
    assert mc.REVIEWED_LOGICAL_PARENT_INVENTORY.is_absolute()
    assert str(mc.REVIEWED_LOGICAL_EVIDENCE_ROOT).startswith('/runs/')
    assert str(mc.REVIEWED_LOGICAL_CACHE_ROOT) == '/data/cache256'
