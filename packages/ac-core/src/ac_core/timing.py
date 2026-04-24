import time


def sleep_to_rate(loop_started: float, interval_sec: float) -> float:
    elapsed = time.perf_counter() - loop_started
    remaining = interval_sec - elapsed
    if remaining > 0:
        time.sleep(remaining)
    return remaining
