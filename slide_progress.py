"""Throttled progress shared by command-line extraction and the GUI callback."""
import time


def clock_text(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'


class SlideProgress:
    def __init__(self, callback=None, interval=2.0):
        self.callback = callback
        self.interval = interval
        self.started = time.monotonic()
        self.last_time = -float('inf')
        self.last_stage = None
        self.percent = 0.0

    def update(self, stage, current, total, detail='', *, span=(0, 100), force=False):
        now = time.monotonic()
        fraction = min(1.0, max(0.0, current / total)) if total > 0 else 0.0
        self.percent = max(self.percent, span[0] + fraction * (span[1] - span[0]))
        if not force and stage == self.last_stage and now - self.last_time < self.interval:
            return
        self.last_time, self.last_stage = now, stage
        message = f'[{stage}] {fraction:.1%}'
        if detail:
            message += f' | {detail}'
        message += f' | 已用 {clock_text(now - self.started)}'
        print(message, flush=True)
        if self.callback:
            self.callback(self.percent, 100, message)
