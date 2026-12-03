"""No real SDK/MRI; deterministic wrapper tests plus one actual short alarm."""
import signal
import time
from types import SimpleNamespace

import pytest

from campaigns.elva_20261127 import dropout_bounded_sink_v2 as b
from campaigns.elva_20261127 import dropout_wandb_v2 as w


def test_actual_alarm_expires_and_restores_handler():
    before = signal.getsignal(signal.SIGALRM)
    with pytest.raises(b.LoggerDeadlineExceeded):
        with b.wall_deadline(.02):
            time.sleep(.2)
    assert signal.getsignal(signal.SIGALRM) == before
    assert signal.getitimer(signal.ITIMER_REAL) == (0., 0.)


@pytest.mark.parametrize('duration', [0, -1, True, float('nan'), float('inf')])
def test_invalid_deadline(duration):
    with pytest.raises(RuntimeError):
        with b.wall_deadline(duration):
            pytest.fail('Bad deadline entered')


def test_other_alarm_not_replaced():
    signal.setitimer(signal.ITIMER_REAL, 5)
    try:
        with pytest.raises(RuntimeError, match='Existing'):
            with b.wall_deadline(1):
                pytest.fail('Existing alarm replaced')
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@pytest.fixture
def fake(monkeypatch):
    calls = []
    obj = SimpleNamespace(log=lambda row: calls.append(('log', row)),
        finish=lambda *args: calls.append(('finish', args)),
        fail=lambda: calls.append(('fail',)))
    monkeypatch.setattr(w, 'PrivateSink', lambda out, cfg: obj)
    limits = []
    def call(seconds, operation, *args, **kwargs):
        limits.append(seconds)
        return operation(*args, **kwargs)
    monkeypatch.setattr(b, 'bounded_call', call)
    sink = b.BoundedPrivateSink('/not/real/fixture', {})
    return sink, calls, limits


def test_full_path_bounded_calls_and_budget(fake):
    sink, calls, limits = fake
    for epoch in range(13):
        sink.log({'epoch': epoch, 'val/dice': .1})
    sink.finish('fixture')
    assert limits == [180] + [30] * 13 + [900]
    assert len(calls) == 14
    assert b.maximum_pair_logging_seconds() == 3060
    with pytest.raises(RuntimeError):
        sink.finish('fixture')


def test_extra_curve_or_skipped_epoch_rejected(fake):
    sink, _, limits = fake
    with pytest.raises(RuntimeError):
        sink.log({'epoch': 1})
    for epoch in range(13):
        sink.log({'epoch': epoch})
    with pytest.raises(RuntimeError):
        sink.log({'epoch': 13})
    assert len(limits) == 14


def test_incomplete_finish_does_not_call_sdk(fake):
    sink, calls, limits = fake
    with pytest.raises(RuntimeError):
        sink.finish('fixture')
    assert calls == [] and limits == [180]


def test_failure_cleanup_once(fake):
    sink, calls, limits = fake
    sink.fail()
    sink.fail()
    assert calls == [('fail',)] and limits == [180, 60]
    with pytest.raises(RuntimeError):
        sink.log({'epoch': 0})


def test_ambiguous_finish_not_retried(fake, monkeypatch):
    sink, _, _ = fake
    for epoch in range(13):
        sink.log({'epoch': epoch})
    def timeout(*args):
        raise b.LoggerDeadlineExceeded('fixture')
    monkeypatch.setattr(sink.backend, 'finish', timeout)
    with pytest.raises(b.LoggerDeadlineExceeded):
        sink.finish('fixture')
    with pytest.raises(RuntimeError, match='no retry'):
        sink.finish('fixture')
