"""Fixed missing-work scientific completion; no live entry or donor mutation.

The enclosing worker materializes independent-inode, byte-identical donor files
in a NEW owned aggregate. Scientific identity remains step45_full_v1. Execution
and failed-donor provenance live outside that exact audited scientific tree.
"""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from fibroid.train import restore_rng
from campaigns.elva_20261127 import step45_science as s
from campaigns.elva_20261127 import audit_step45 as audit
from campaigns.elva_20261127.step45_local import ancestors, assert_paths, identity, read_bound, rebind, parsed

EXECUTION = 'step45_completion_local_v1'
COMPLETED = s.ARMS[:6]
REMAINING = ('cf_schedule', 'sham_schedule', 'random_schedule')
RESUME_EPOCH = 10


def donor_names(cases):
    all_names = audit.expected_files(cases)
    result = {'STARTED.json', 'ranking.json'}
    result.update(n for n in all_names if n.split('/')[0] in COMPLETED)
    result.update(f'cf_schedule/epochs/epoch_{e:02d}.{suffix}'
                  for e in range(11) for suffix in ('json', 'pt'))
    result.update(f'cf_schedule/streams/epoch_{e:02d}.json' for e in range(1, 11))
    return result


class Borrowed:
    """Hold exact prepared donor bytes and namespace during new computation."""
    def __init__(self, root, cases):
        self.root = Path(root).absolute()
        self.names = donor_names(cases)
        self.bound = ancestors(self.root)
        self.tokens = {}
        found = set()
        directories = {str(Path(n).parent) for n in self.names}
        directories |= {str(p) for n in self.names for p in Path(n).parents}
        for p in self.root.rglob('*'):
            self.bound[p] = identity(p)
            rel = str(p.relative_to(self.root))
            if p.is_symlink():
                raise ValueError('Aliased aggregate donor')
            if p.is_file():
                found.add(rel)
            elif not p.is_dir() or rel not in directories:
                raise ValueError('Unexpected donor directory/object')
        if found != self.names:
            raise ValueError('Exact six complete and cf0-10 donor inventory required')
        for name in sorted(self.names):
            self.raw(name)

    def raw(self, name):
        if name not in self.names:
            raise ValueError('Unreviewed donor request')
        raw, token = read_bound(self.root/name)
        for path, actual in token['bound'].items():
            if path in self.bound and actual != self.bound[path]:
                raise RuntimeError('Borrowed namespace replaced')
        previous = self.tokens.get(name)
        if previous and (token['sha256'] != previous['sha256'] or token['bound'] != previous['bound']):
            raise RuntimeError('Borrowed artifact changed')
        self.tokens[name] = token
        return raw

    def json(self, name, settings):
        return audit.labels(parsed(self.raw(name)), settings)

    def finish(self):
        assert_paths(self.bound)
        for token in self.tokens.values():
            rebind(token)
        assert_paths(self.bound)


def restore_checkpoint_rng(saved, device):
    """Never invent absent Python state; fixed loop has seed-only consumers."""
    rng = saved['rng']
    if 'python' in rng or not {'torch', 'numpy'} <= set(rng):
        raise ValueError('Unexpected or incomplete saved RNG schema')
    restore_rng(rng)
    if str(device) == 'mps':
        if 'mps' not in rng or rng['mps'].device.type != 'cpu' or rng['mps'].dtype != torch.uint8:
            raise ValueError('Actual CPU-byte MPS generator state required')
        torch.mps.set_rng_state(rng['mps'].clone())


def _partial(guard, initial, ranking_sha, settings, device):
    history, checkpoints = [], {}
    saved = None
    for epoch in range(11):
        raw = guard.raw(f'cf_schedule/epochs/epoch_{epoch:02d}.pt')
        ck = audit.check_checkpoint(raw, 'cf_schedule', epoch, initial, ranking_sha, settings, str(device))
        d = guard.json(f'cf_schedule/epochs/epoch_{epoch:02d}.json', settings)
        row = d['history']
        if (row['epoch'] != epoch or row['updates'] != epoch*settings.steps
                or ck['state_sha256'] != row['state_sha256'] or ck['best_epoch'] != row['best_epoch']
                or row['patient_mean_dice'] != float(np.mean([p['dice'] for p in d['report']['patients']]))):
            raise ValueError('Partial checkpoint/history disagreement')
        history.append(row)
        best = int(np.argmax([r['patient_mean_dice'] for r in history]))
        if row['best_epoch'] != best or row['best_dice'] != history[best]['patient_mean_dice']:
            raise ValueError('Partial best/history continuity mismatch')
        checkpoints[epoch] = s.sha(raw)
        if epoch == RESUME_EPOCH:
            saved = ck
    return history, checkpoints, saved


def run_completion(train, val, split, initial, ranking_raw, ranking_sha, out, *,
                   settings=s.Settings(), device='cpu', deadline):
    """Exactly cf11-12 and two fresh schedule arms; no selectable arm/epoch."""
    ranking = s.decode_ranking(ranking_raw, ranking_sha, split, settings)
    s.validate_cases(train, val, split, settings)
    s._deadline(deadline)
    out = Path(out).absolute()
    guard = Borrowed(out, val)
    start = guard.json('STARTED.json', settings)
    initial_hash = s.state_hash(initial)
    if (start['identity'] != s.IDENTITY or start['split'] != split or start['arms'] != list(s.ARMS)
            or start['initial_state_sha256'] != initial_hash or start['ranking_sha256'] != ranking_sha
            or guard.raw('ranking.json') != ranking_raw):
        raise ValueError('Donor start/W0/ranking mismatch')
    all_results = {}
    for arm in COMPLETED:
        d = guard.json(f'{arm}/TRAINED.json', settings)
        if (d['identity'] != s.IDENTITY or d['arm'] != arm or d['updates'] != 12*settings.steps
                or d['final_epoch'] != 12 or len(d['history']) != 13
                or d['ranking_sha256'] != ranking_sha or d['initial_state_sha256'] != initial_hash):
            raise ValueError('Completed donor result mismatch')
        for epoch in range(13):
            if s.sha(guard.raw(f'{arm}/epochs/epoch_{epoch:02d}.pt')) != d['checkpoint_sha256'][str(epoch)]:
                raise ValueError('Completed donor checkpoint changed')
        all_results[arm] = d
    common = {e: guard.json(f'clean/streams/epoch_{e:02d}.json', settings)['rows'] for e in range(1, 13)}
    if any(len(rows) != settings.steps for rows in common.values()):
        raise ValueError('Incomplete donor clean streams')
    clean_rows = {e: guard.json(f'clean/epochs/epoch_{e:02d}.json', settings) for e in range(4)}
    partial_history, partial_checkpoints, partial_saved = _partial(guard, initial, ranking_sha, settings, device)
    try:
        for arm in REMAINING:
            s._deadline(deadline)
            dest = out/arm
            continuing = arm == 'cf_schedule'
            if not continuing:
                dest.mkdir(exist_ok=False)
                (dest/'streams').mkdir()
                (dest/'epochs').mkdir()
                torch.manual_seed(0)
                np.random.seed(0)
                random.seed(0)
            model = s.UNet(1, channels=settings.widths).to(device)
            model.load_state_dict(initial, strict=True)
            bn = s.FrozenBNRunningStats(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            if optimizer.state or s.state_hash(model.state_dict()) != initial_hash:
                raise RuntimeError('W0/optimizer mismatch')
            criterion = s.DiceBCELoss()
            if continuing:
                history = copy.deepcopy(partial_history)
                checkpoints = dict(partial_checkpoints)
                model.load_state_dict(partial_saved['model'], strict=True)
                optimizer.load_state_dict(partial_saved['optimizer'])
                bn.assert_unchanged(model)
                if s.state_hash(model.state_dict()) != history[-1]['state_sha256']:
                    raise ValueError('Loaded continuation state mismatch')
                best_epoch, best_dice = history[-1]['best_epoch'], history[-1]['best_dice']
                epochs = range(11, 13)
            else:
                history, checkpoints, best_epoch = [], {}, 0
                report, best_dice = s._measure(model, val, train, bn)
                if not settings.synthetic_only and abs(best_dice-s.W0_EXPECTED_VAL_DICE) > 1e-4:
                    raise RuntimeError('Original W0 validation parity failed')
                initial_dice = best_dice
                epochs = range(13)
            for epoch in epochs:
                s._deadline(deadline)
                started = time.monotonic()
                rows, loss_total = [], 0.
                if epoch:
                    model.train()
                    bn.enforce(model)
                    if continuing and epoch == 11:
                        guard.finish()
                        restore_checkpoint_rng(partial_saved, device)
                    for step, (x, y, record) in enumerate(s.batches(train, 1, settings.batch, epoch, 0, settings.steps)):
                        s._deadline(deadline)
                        s.assert_batch_match(common[epoch][step], record)
                        if s.tensor_digest(x) != record['full_augmented_input'] or s.tensor_digest(y) != record['augmented_targets']:
                            raise RuntimeError('Actual training batch differs from stream')
                        protected = [ranking['plans'][pid][s._kind(arm)] for pid, _ in record['identities']]
                        gate = s.select_gated_indices(settings.batch, base_seed=0, epoch=epoch, batch_idx=step).tolist()
                        suppressor = s.ProtectedRSC(protected, mask_seed=0, count=settings.count)
                        suppressor.set_epoch(epoch)
                        suppressor.batch_idx = step
                        suppressor.set_target(y[:, :1].to(device))
                        optimizer.zero_grad(set_to_none=True)
                        is_active = s.active(arm, epoch)
                        logits = model(x.to(device), suppress_fn=suppressor if is_active else None)
                        loss = criterion(logits, y[:, :1].to(device))
                        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                            raise FloatingPointError('Nonfinite forward')
                        drops = suppressor.actual_drops if is_active else [[] for _ in protected]
                        if is_active and (suppressor.last_stats['gated_indices'] != gate
                                or suppressor.last_gate_hash != record['gate_hash']
                                or any(len(drops[i]) != (settings.count if i in gate else 0)
                                       or set(drops[i]) & set(protected[i]) for i in range(len(protected)))):
                            raise RuntimeError('Suppression/protection/gate mismatch')
                        loss.backward()
                        s.assert_finite_gradients(model, f'{arm}/{epoch}/{step}')
                        optimizer.step()
                        s.assert_finite_parameters(model, f'{arm}/{epoch}/{step}')
                        bn.assert_unchanged(model)
                        record.update(active=is_active, protected=protected, drops=drops, gate=gate, loss=float(loss.detach()))
                        rows.append(record)
                        loss_total += float(loss.detach())
                    if len(rows) != settings.steps:
                        raise RuntimeError('Incomplete optimizer stream')
                    s.write_json(dest/'streams'/f'epoch_{epoch:02d}.json', dict(rows=rows), settings)
                    report, dice = s._measure(model, val, train, bn)
                    if dice > best_dice:
                        best_dice, best_epoch = dice, epoch
                else:
                    dice = initial_dice
                state = s.state_hash(model.state_dict())
                serial = s.serial_report(report)
                if epoch <= 3 and (state != clean_rows[epoch]['history']['state_sha256'] or serial != clean_rows[epoch]['report']):
                    raise RuntimeError('Scheduled arm not identical to clean through epoch3')
                if epoch == 0 and state != initial_hash:
                    raise RuntimeError('Initialization changed')
                checkpoints[epoch] = s._checkpoint(dest/'epochs'/f'epoch_{epoch:02d}.pt', model, optimizer,
                                                   epoch, arm, ranking_sha, settings, best_epoch)
                row = dict(epoch=epoch, patient_mean_dice=dice, best_epoch=best_epoch, best_dice=best_dice,
                    state_sha256=state, updates=epoch*settings.steps, active_batches=sum(r['active'] for r in rows),
                    mean_train_loss=loss_total/len(rows) if rows else None, seconds=time.monotonic()-started)
                history.append(row)
                s.write_json(dest/'epochs'/f'epoch_{epoch:02d}.json', dict(report=serial, history=row), settings)
                print(json.dumps(s.labeled(dict(arm=arm, **row), settings.synthetic_only)), flush=True)
            for selection, epoch in (('best', best_epoch), ('final', 12)):
                raw, token = read_bound(dest/'epochs'/f'epoch_{epoch:02d}.pt', checkpoints[epoch])
                saved = torch.load(io.BytesIO(raw), map_location=device, weights_only=False)
                model.load_state_dict(saved['model'], strict=True)
                bn.assert_unchanged(model)
                actual, value = s._measure(model, val, train, bn)
                if s.state_hash(model.state_dict()) != history[epoch]['state_sha256'] or value != history[epoch]['patient_mean_dice']:
                    raise RuntimeError('Saved checkpoint reinference mismatch')
                rebind(token)
                s._write(dest/f'{selection}.pt', raw)
                s.write_json(dest/f'{selection}_metrics.json', dict(epoch=epoch, report=s.serial_report(actual)), settings)
                s._export(dest, val, actual, selection, settings)
                s._deadline(deadline)
            result = dict(identity=s.IDENTITY, arm=arm, status='TRAINED_PENDING_INDEPENDENT_AUDIT', history=history,
                best_epoch=best_epoch, best_dice=best_dice, final_epoch=12, final_dice=history[-1]['patient_mean_dice'],
                updates=12*settings.steps, ranking_sha256=ranking_sha, initial_state_sha256=initial_hash,
                checkpoint_sha256=checkpoints, bn_buffers_unchanged=True, optimizer_initially_empty=True)
            s.write_json(dest/'TRAINED.json', result, settings)
            all_results[arm] = result
            if s.state_hash(initial) != initial_hash:
                raise RuntimeError('Original initialization mutated')
            del model, optimizer, report, actual, saved
        guard.finish()
        if set(all_results) != set(s.ARMS):
            raise RuntimeError('Missing aggregate arms')
        s.write_json(out/'TRAINING_COMPLETE_PENDING_AUDIT.json', dict(identity=s.IDENTITY, arms=all_results,
            primary_contrasts=s.PRIMARY, optimizer_updates_total=9*12*settings.steps, full_study_accepted=False), settings)
        return all_results
    except BaseException as primary:
        try:
            s.write_json(out/'FAILED.json', dict(error=f'{type(primary).__name__}: {primary}', no_automatic_retry=True), settings)
        except BaseException as secondary:
            raise BaseExceptionGroup('Completion failure and failure-record error', [primary, secondary])
        raise
