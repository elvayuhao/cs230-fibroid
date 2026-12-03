"""Finite wall-clock limits for a future reviewed Dropout private logger.

No network on import; no paid-job or upload approval. These are hard allowances,
NOT measured upload times. A resource review must label them accordingly.
The training runner isolates sink RNG; this wrapper does not change training.
"""
from contextlib import contextmanager
import math
import signal
import threading

INIT_SECONDS = 180
LOG_SECONDS = 30
FINISH_SECONDS = 900
FAIL_SECONDS = 60
EPOCH_LOG_CALLS = 13  # epoch zero plus exactly twelve training epochs, per arm


class LoggerDeadlineExceeded(TimeoutError):
    pass


def maximum_pair_logging_seconds():
    # Includes one fail-cleanup allowance even on the successful path estimate.
    return 2 * (INIT_SECONDS + EPOCH_LOG_CALLS * LOG_SECONDS
                + FINISH_SECONDS + FAIL_SECONDS)


@contextmanager
def wall_deadline(seconds):
    """Unix main-thread only; refuses to overwrite another active alarm."""
    if (type(seconds) not in (int, float) or not math.isfinite(seconds)
            or seconds <= 0 or threading.current_thread() is not threading.main_thread()):
        raise RuntimeError('Positive main-thread wall deadline required')
    if not all(hasattr(signal, name) for name in ('SIGALRM', 'ITIMER_REAL', 'setitimer')):
        raise RuntimeError('Reviewed Unix signal deadline unavailable')
    prior_timer = signal.getitimer(signal.ITIMER_REAL)
    if prior_timer != (0., 0.):
        raise RuntimeError('Existing wall alarm must not be replaced')
    prior_handler = signal.getsignal(signal.SIGALRM)
    def expired(_signum, _frame):
        raise LoggerDeadlineExceeded('Private logger wall deadline; preserve failure, no retry')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior_handler)


def bounded_call(seconds, operation, *args, **kwargs):
    with wall_deadline(seconds):
        return operation(*args, **kwargs)


class BoundedPrivateSink:
    """Exact future production adapter; no alternate backend/destination API."""
    def __init__(self, out, cfg):
        from campaigns.elva_20261127.dropout_wandb_v2 import PrivateSink
        self.backend = bounded_call(INIT_SECONDS, PrivateSink, out, cfg)
        self.epochs = []
        self.finished = False
        self.failed = False

    def log(self, row):
        if self.finished or self.failed or row.get('epoch') != len(self.epochs):
            raise RuntimeError('Logger curve order/closed-state mismatch')
        if len(self.epochs) >= EPOCH_LOG_CALLS:
            raise RuntimeError('Unreviewed additional logging calls')
        bounded_call(LOG_SECONDS, self.backend.log, row)
        self.epochs.append(row['epoch'])

    def finish(self, *args):
        if self.finished or self.failed or self.epochs != list(range(EPOCH_LOG_CALLS)):
            raise RuntimeError('Full epoch logging required before finish; no retry')
        # Mark attempt before network, so an ambiguous timeout cannot be retried.
        self.finished = True
        return bounded_call(FINISH_SECONDS, self.backend.finish, *args)

    def fail(self):
        if not self.failed:
            self.failed = True
            return bounded_call(FAIL_SECONDS, self.backend.fail)
