"""Terminal progress for logical target AV tokens processed per Euler step."""
from contextlib import contextmanager
import logging
from time import perf_counter

from tqdm.auto import tqdm


class TerminalProgress:
    def __init__(self):
        self.bar = None
        self.started = perf_counter()
        self.tokens = 0
        self.sample_seconds = 0.0
        self.last_tick = perf_counter()

    @contextmanager
    def phase(self, name):
        logging.info("[H3 Progressive] %s ...", name)
        started = perf_counter()
        try:
            yield
        finally:
            logging.info("[H3 Progressive] %s: %.2fs", name, perf_counter() - started)
            self.last_tick = perf_counter()

    def update(self, done, total, label, video_shape, audio_shape):
        now = perf_counter()
        advancing = done > (0 if self.bar is None else self.bar.n)
        if advancing:
            self.sample_seconds += now - self.last_tick
        self.last_tick = now
        b, _, t, h, w = video_shape
        if advancing:
            self.tokens += b * t * ((h + 1) // 2) * ((w + 1) // 2) + audio_shape[0] * audio_shape[2] * audio_shape[3]
        if self.bar is None:
            self.bar = tqdm(total=total, desc=label, unit="step", dynamic_ncols=True,
                            bar_format="{desc}: {percentage:3.0f}%|{bar}| overall {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]")
        self.bar.set_description_str(label, refresh=False)
        self.bar.set_postfix_str(f"AV {self.tokens / max(self.sample_seconds, 1e-9):,.0f} tk/s", refresh=False)
        self.bar.update(done - self.bar.n)

    def close(self):
        if self.bar is not None:
            self.bar.close()
        logging.info("[H3 Progressive] Total %.2fs; sampling target AV throughput %.0f tk/s (excludes text/reference tokens and extra CFG evaluations).",
                     perf_counter() - self.started, self.tokens / max(self.sample_seconds, 1e-9))
