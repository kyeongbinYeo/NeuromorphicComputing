"""주행을 하나씩 평가로 뺀 9가지 경우의 리저버 상태를 계산해 저장한다 (4단계).

실행(저장소 최상위): python -m analog_rc.experiments.collect_states <PVS_ACC_DATA.zip>

전압 변환 기준이 경우마다 다르므로 훈련 창과 평가 창의 상태를 경우마다 모두 다시 계산한다.
결과는 비공개 폴더 private/states/에 둔다.
  test_drive_<주행>.npz  창별 평균 상태, 발산 slot, 범위 밖 횟수, 전류 도수, 설정
  divergence.csv         발산한 소자 목록
  summary.json           축별 전류 요약과 계산 시간
"""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..data import DRIVES, load_pvs, split_by_drive
from ..device import DIVERGENCE_LIMIT_UA
from ..mask import N_AXES, VoltageEncoder, make_mask
from ..params import PRIVATE_DIR
from ..reservoir import DivergenceRecord, Reservoir, ReservoirResult, divergence_records

STATES_DIR = PRIVATE_DIR / "states"
BIN_UA = 0.001  # 백분위를 구하는 전류 도수의 간격
N_BINS = round(2 * DIVERGENCE_LIMIT_UA / BIN_UA)
PERCENTILES = (1, 50, 99)


def current_histogram(result):
    """발산하지 않은 소자의 모든 slot 직후 전류를 축별로 센다. (3, N_BINS)"""
    n_windows, n_samples, n_states = result.states.shape
    states = result.states.reshape(n_windows, n_samples, N_AXES, -1)
    ok = result.diverged_slot < 0  # (W, 3, N)
    length = n_states // ok[0].size
    counts = np.empty((N_AXES, N_BINS), dtype=np.int64)
    for a in range(N_AXES):
        I = states[:, :, a]
        if not ok[:, a].all():
            I = I[np.broadcast_to(np.repeat(ok[:, a], length, axis=1)[:, None], I.shape)]
        index = ((I.ravel() + DIVERGENCE_LIMIT_UA) / BIN_UA).astype(np.int64)
        counts[a] = np.bincount(np.minimum(index, N_BINS - 1), minlength=N_BINS)
    return counts


def histogram_percentiles(counts):
    """축별 도수에서 백분위를 구한다. 오차는 BIN_UA 이내다. (3, 3)"""
    cumulative = np.cumsum(counts, axis=1)
    return np.array([[(np.searchsorted(c, q / 100 * c[-1]) + 0.5) * BIN_UA - DIVERGENCE_LIMIT_UA
                      for q in PERCENTILES] for c in cumulative])


def axis_mean(result):
    """전체 창의 축별 평균 전류. 발산한 소자는 뺀다."""
    return np.nanmean(result.mean.reshape(len(result.mean), N_AXES, -1), axis=(0, 2))


def compute_case(windows, test_drive, seed, batch_size, with_histogram=True):
    """test_drive를 뺀 주행으로 기준을 정하고 모든 창을 계산한다."""
    train, _ = split_by_drive(windows, test_drive)
    encoder = VoltageEncoder.fit(train.acc, make_mask(seed))
    reservoir = Reservoir(encoder)
    parts, counts = [], 0
    for batch in reservoir.iter_batches(windows.acc, batch_size, with_histogram):
        if with_histogram:
            counts = counts + current_histogram(batch)
        parts.append(batch._replace(states=None))
    result = ReservoirResult(*(None if p[0] is None else np.concatenate(p) for p in zip(*parts)))
    return reservoir, result, counts


def run_case(job):
    """작업 프로세스 하나가 한 경우를 계산해 저장하고 요약을 돌려준다."""
    zip_path, test_drive, seed, batch_size = job
    windows = load_pvs(zip_path)
    start = time.perf_counter()
    reservoir, result, counts = compute_case(windows, test_drive, seed, batch_size)
    seconds = time.perf_counter() - start

    np.savez(STATES_DIR / f"test_drive_{test_drive}.npz",
             mean=result.mean, diverged_slot=result.diverged_slot,
             out_of_range_count=result.out_of_range_count, negative_count=result.negative_count,
             update_count=result.update_count, current_counts=counts,
             drive=windows.drive, window_index=windows.window_index, label=windows.label,
             test_drive=test_drive, seed=seed, I0_uA=reservoir.I0_uA,
             mask=reservoir.encoder.mask, z_min=reservoir.encoder.z_min,
             z_max=reservoir.encoder.z_max)
    axes = (0, 2)
    summary = {
        "test_drive": test_drive,
        "n_windows": len(windows.label),
        "n_diverged_windows": int((result.diverged_slot >= 0).any(axis=(1, 2)).sum()),
        "n_diverged_devices": int((result.diverged_slot >= 0).sum()),
        "axis_mean_uA": axis_mean(result).tolist(),
        "axis_percentiles_uA": histogram_percentiles(counts).tolist(),
        "axis_out_of_range_ratio": (result.out_of_range_count.sum(axes)
                                    / result.update_count.sum(axes)).tolist(),
        "axis_negative_count": result.negative_count.sum(axes).tolist(),
        "seconds": seconds,
    }
    return summary, divergence_records(windows, result.diverged_slot)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    STATES_DIR.mkdir(exist_ok=True)
    start = time.perf_counter()
    jobs = [(args.zip_path, d, args.seed, args.batch_size) for d in DRIVES]
    summaries = []
    with (open(STATES_DIR / "divergence.csv", "w", newline="", encoding="utf-8") as f,
          ProcessPoolExecutor(args.workers) as pool):
        writer = csv.writer(f)
        writer.writerow(("test_drive",) + DivergenceRecord._fields)
        for summary, records in pool.map(run_case, jobs):
            summaries.append(summary)
            writer.writerows((summary["test_drive"],) + r for r in records)
            print(f"PVS {summary['test_drive']} 평가: 발산 창 {summary['n_diverged_windows']}개, "
                  f"{summary['seconds']:.1f}초", flush=True)
    total = time.perf_counter() - start
    (STATES_DIR / "summary.json").write_text(json.dumps(
        {"seed": args.seed, "batch_size": args.batch_size, "workers": args.workers,
         "percentiles": PERCENTILES, "total_seconds": total, "cases": summaries},
        indent=2), encoding="utf-8")
    print(f"전체 {total:.1f}초")


if __name__ == "__main__":
    main()
