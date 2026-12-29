"""計測。ウォームアップのあと繰り返し、中央値の時間と GPU のピークメモリーを返す。"""
import statistics
import time

import torch


def measure(fn, warmup: int = 1, repeat: int = 3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, out = [], None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return out, statistics.median(times), torch.cuda.max_memory_allocated() / 2**30
