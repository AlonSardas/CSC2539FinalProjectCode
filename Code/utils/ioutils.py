"""Printing and logging helpers."""
import time


class Tee:
    """Write to the terminal and to the log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def log_progress(name: str, i: int, n: int, energy: float, start: float) -> None:
    elapsed = time.perf_counter() - start
    eta = elapsed / i * (n - i)
    print(f"{name} {i}/{n}  energy {energy:.6g}  elapsed {elapsed:.0f}s  eta {eta:.0f}s", flush=True)
