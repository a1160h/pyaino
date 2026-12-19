"""pyaino 本体の Embedding 勾配加算を比較する。IDLE で F5 または -m で実行。"""
import csv
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import ml_dtypes
from pyaino.Config import Config
from pyaino import safe_np as snp

cp = Config.np
OUTPUT_DIR = Path.home()  # site-packages 内には CSV を作らない
SHAPES = [                     # V, C, B, T （語彙数、埋め込み次元、バッチ、系列長）
    (4096, 240, 16, 256),
    (4096, 320, 16, 256),
    (150000, 1024, 8, 256),
]
PATTERNS = ('unique', 'uniform', 'hot32')
DTYPES = ('float32', 'float16', 'bfloat16')
WARMUP = 6
EVENT_RUNS = 30
WALL_RUNS = 12
SEED = 1234
BF16 = np.dtype(ml_dtypes.bfloat16)


def setup():
    print('Testing file:', snp.__file__)
    if cp.__name__ != 'cupy':
        raise RuntimeError('This benchmark requires pyaino with the CuPy backend')
    dev = cp.cuda.runtime.getDevice()
    name = cp.cuda.runtime.getDeviceProperties(dev)['name']
    if isinstance(name, bytes):
        name = name.decode()
    print('GPU:', dev, name, 'CC', cp.cuda.Device(dev).compute_capability)
    print('Python', sys.version.split()[0], 'CuPy', cp.__version__, 'NumPy', np.__version__,
          'ml_dtypes', ml_dtypes.__version__)
    print('NVRTC', cp.cuda.nvrtc.getVersion(), 'runtime', cp.cuda.runtime.runtimeGetVersion())
    return name


def inputs(shape, pattern):
    vocab, channels, batch, steps = shape
    n = batch * steps
    rng = np.random.default_rng(SEED)
    if pattern == 'unique':
        ids = rng.choice(vocab, n, replace=False)
    elif pattern == 'uniform':
        ids = rng.integers(vocab, size=n)
    elif pattern == 'hot32':
        # 半数を32個のIDへ均等に集中。残りはそれ以外から一様抽出。
        ids = rng.integers(32, vocab, size=n)
        ids[:n//2] = np.arange(n//2) % 32
        rng.shuffle(ids)
    else:
        raise ValueError(pattern)
    ids = ids.astype(np.int32).reshape(batch, steps)
    # 各項は ±0.5。最大256回までは加算順によらずBF16でも厳密に表現可能。
    rng = np.random.default_rng(SEED + 1)
    gy = rng.integers(0, 2, size=(batch, steps, channels), dtype=np.int8)
    return ids, gy.astype(np.float32) - 0.5


def buffers(shape, host_gy):
    result = {}
    for name in DTYPES:
        if name == 'bfloat16':
            # CuPy 13.3 の BF16 astype は使わない。
            gy = cp.asarray(host_gy.astype(BF16).view(np.uint16)).view(BF16)
            dst = cp.empty(shape[:2], dtype=BF16)
            storage = dst.view(cp.uint16)
        else:
            gy = cp.asarray(host_gy, dtype=name)
            dst = cp.empty(shape[:2], dtype=name)
            storage = dst
        if dst.dtype.name != name or gy.dtype.name != name:
            raise TypeError(name)
        result[name] = (dst, gy, storage)
    return result


def verify(x, data, ids, host_gy):
    used, inverse, counts = np.unique(ids.ravel(), return_inverse=True, return_counts=True)
    if counts.max() > 256:
        raise ValueError('For exact BF16 checks, limit repetitions per ID to 256')
    ref = np.zeros((used.size, host_gy.shape[-1]), np.float32)
    np.add.at(ref, inverse.ravel(), host_gy.reshape(-1, host_gy.shape[-1]))
    rows = cp.asarray(used)
    for name in DTYPES:
        Config.dtype = name
        dst, gy, storage = data[name]
        storage.fill(0)
        snp.add_at(dst, x, gy)
        got = storage[rows].get()
        if name == 'bfloat16':
            got = got.view(BF16)
        np.testing.assert_array_equal(got.astype(np.float32), ref, err_msg=name)
    return int(used.size), int(counts.max())


def measure(x, data):
    stream = cp.cuda.get_current_stream()
    events = {d: [(cp.cuda.Event(), cp.cuda.Event()) for _ in range(EVENT_RUNS)]
              for d in DTYPES}
    wall = {d: [] for d in DTYPES}
    # 各回の先頭のdtypeを交替。毎回ゼロに戻し、累積による値の変化を防ぐ。
    for r in range(WARMUP + EVENT_RUNS + WALL_RUNS):
        offset = r % len(DTYPES)
        for name in DTYPES[offset:] + DTYPES[:offset]:
            Config.dtype = name
            dst, gy, storage = data[name]
            storage.fill(0)
            k = r - WARMUP
            if k < 0:
                snp.add_at(dst, x, gy)
            elif k < EVENT_RUNS:
                start, end = events[name][k]
                start.record(stream)
                snp.add_at(dst, x, gy)
                end.record(stream)
            else:
                # 呼び出しから完了待ちまで。初期化と先行処理は計測外。
                stream.synchronize()
                begin = perf_counter_ns()
                snp.add_at(dst, x, gy)
                stream.synchronize()
                wall[name].append((perf_counter_ns() - begin) / 1000)
    stream.synchronize()
    gpu = {name: [cp.cuda.get_elapsed_time(a, b) * 1000 for a, b in pairs]
           for name, pairs in events.items()}
    return gpu, wall


def run_case(device, shape, pattern):
    ids, host_gy = inputs(shape, pattern)
    x = cp.asarray(ids)
    data = buffers(shape, host_gy)
    used, peak = verify(x, data, ids, host_gy)
    print(f'\n{shape}  {pattern}  distinct={used} max_hits={peak}  check=PASS', flush=True)
    gpu, wall = measure(x, data)
    base = np.median(gpu['float32'])
    print('dtype       event_us   vs_FP32    wall_us   vs_FP32')
    for name in DTYPES:
        event = np.median(gpu[name])
        host = np.median(wall[name])
        if min(event, host) <= 0:
            raise RuntimeError('Invalid measurement')
        speed = base / event
        wall_speed = np.median(wall['float32']) / host
        print(f'{name:<10} {event:9.2f} {speed:8.3f}x {host:9.2f} {wall_speed:8.3f}x')
        yield dict(gpu=device, cupy=cp.__version__, seed=SEED, V=shape[0], C=shape[1],
                   B=shape[2], T=shape[3], pattern=pattern, distinct_ids=used,
                   max_hits=peak, dtype=name, event_us=event, event_vs_fp32=speed,
                   wall_us=host, wall_vs_fp32=wall_speed,
                   event_p10_us=np.percentile(gpu[name], 10),
                   event_p90_us=np.percentile(gpu[name], 90),
                   wall_p10_us=np.percentile(wall[name], 10),
                   wall_p90_us=np.percentile(wall[name], 90),
                   event_runs=EVENT_RUNS, wall_runs=WALL_RUNS)


def main():
    device = setup()
    previous = Config.dtype
    path = OUTPUT_DIR / datetime.now().strftime('embedding_add_at_%Y%m%d_%H%M%S_%f.csv')
    print('Shape = (V,C,B,T)  median us/call, speed > 1 means faster than FP32')
    print('Warmup', WARMUP, 'CUDA event runs', EVENT_RUNS, 'wall runs', WALL_RUNS)
    print('CSV:', path)
    writer = None
    try:
        with path.open('w', encoding='utf-8-sig', newline='') as fp:
            for shape in SHAPES:
                for pattern in PATTERNS:
                    for row in run_case(device, shape, pattern):
                        if writer is None:
                            writer = csv.DictWriter(fp, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    fp.flush()
    finally:
        Config.dtype = previous
        print('Restored Config.dtype:', previous)
    print('ALL EMBEDDING ADD_AT BENCHMARKS COMPLETED')


if __name__ == '__main__':
    main()
