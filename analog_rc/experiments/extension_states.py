"""6단계 후반부의 조건별 창 평균 상태: 마스크 길이와 소자 수, 초기화 방식, 평가 단위.

전반부(condition_states.py)처럼 축, 마스크 패턴, 전압 변환 기준별로 상태를 한 번만 계산해
저장하고 모든 시드와 평가 경우가 필요한 소자를 골라 쓴다. 다른 점은 길이 3의 마스크,
초기화 방식 세 가지, 주행 여러 개를 빼는 평가 단위다.

초기화 방식 (reset)
  window  창이 시작될 때마다 초기 전류 (전반부와 같음)
  sample  10 ms 샘플마다 초기 전류. 샘플 안의 slot은 상태를 이어받는다
  carry   같은 주행에서 바로 앞 번호의 창이 유효하면 그 창의 마지막 전류에서 시작.
          앞 창이 없거나 제외됐거나 그 소자가 발산했으면 초기 전류에서 시작

어떤 방식이든 발산한 소자의 창 평균은 NaN이며 전류를 고치지 않는다. 결과는
private/states/stage6b/에 두고, 설정이 같은 파일은 다시 계산하지 않는다.
"""
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..data import DRIVES, load_pvs, split_by_drive
from ..device import MPBTFT
from ..mask import N_AXES, VoltageEncoder, make_mask
from ..params import PRIVATE_DIR
from ..reservoir import Reservoir, load_initial_current
from .condition_states import BATCH, FAMILIES, is_current, library_settings, save_atomic

LIBRARY_DIR = PRIVATE_DIR / "states" / "stage6b"
SAMPLE_BATCH = 800  # 샘플마다 초기화할 때 한 번에 넣는 샘플 수. 결과에는 영향이 없다
# 평가 단위 → 묶음 번호 → 그 묶음의 주행
UNITS = {"drive": {d: (d,) for d in DRIVES},
         "vehicle": {1: (1, 2, 3), 2: (4, 5, 6), 3: (7, 8, 9)},
         "environment": {1: (1, 4, 7), 2: (2, 5, 8), 3: (3, 6, 9)}}


class Condition(NamedTuple):
    n_devices: int  # 축마다 소자 수 N
    length: int     # 마스크 길이 M
    reset: str
    unit: str


CONDITIONS = {
    "base": Condition(10, 4, "window", "drive"),  # E의 N=10, F1, G1. 전반부의 A와 C
    "N5": Condition(5, 4, "window", "drive"),
    "N8": Condition(8, 4, "window", "drive"),
    "N16": Condition(16, 4, "window", "drive"),
    "M3N8": Condition(8, 3, "window", "drive"),
    "F2": Condition(10, 4, "sample", "drive"),
    "F3": Condition(10, 4, "carry", "drive"),
    "G2": Condition(10, 4, "window", "vehicle"),
    "G3": Condition(10, 4, "window", "environment"),
}
ALL_PATTERNS = ("N16", "M3N8")  # 가능한 패턴을 모두 쓰므로 시드는 소자 순서만 바꾼다
# 상태 파일의 묶음(reset, M)마다 전압 변환 기준이 필요한 평가 단위
STATE_UNITS = {("window", 4): ("drive", "vehicle", "environment"), ("window", 3): ("drive",),
               ("sample", 4): ("drive",), ("carry", 4): ("drive",)}


def group_labels(drive, unit):
    """창마다 평가 묶음의 번호. 주행 단위이면 주행 번호 그대로다."""
    out = np.zeros_like(drive)
    for group, drives in UNITS[unit].items():
        out[np.isin(drive, drives)] = group
    if (out == 0).any():
        raise ValueError(f"{unit} 단위에 들어 있지 않은 주행이 있습니다.")
    return out


def all_patterns(levels, length):
    """(3, 2^M, M). 모든 패턴이 make_mask와 같은 번호 순서로 들어 있는 마스크."""
    ids = np.arange(len(levels) ** length)
    digits = ids[:, None] // len(levels) ** np.arange(length) % len(levels)
    return np.broadcast_to(np.array(levels)[digits], (N_AXES, len(ids), length)).copy()


def fit_encoder(windows, mask, test_drives):
    """평가 묶음을 뺀 주행으로만 정한 VoltageEncoder."""
    return VoltageEncoder.fit(split_by_drive(windows, test_drives)[0].acc, mask)


def library_encoders(windows, levels, length, units):
    """축마다 서로 다른 기준을 한 번씩 담은 VoltageEncoder 목록. 모자란 축은 마지막 값을 반복한다."""
    mask = all_patterns(levels, length)
    encoders = [fit_encoder(windows, mask, t) for u in units for t in UNITS[u].values()]
    unique = [list(dict.fromkeys((float(e.z_min[a]), float(e.z_max[a])) for e in encoders))
              for a in range(N_AXES)]
    out = []
    for k in range(max(map(len, unique))):
        lo, hi = np.array([u[min(k, len(u) - 1)] for u in unique]).T
        out.append(VoltageEncoder(mask, lo, hi))
    return out


# --- 초기화 방식별 계산 ---

def run_sample_reset(acc, encoder, device, I0_uA, return_states=False):
    """샘플마다 초기 전류에서 시작한다. (창 평균, 발산 slot, 샘플별 상태 또는 None)."""
    means, slots, states = [], [], []
    n_samples, length = acc.shape[1], encoder.mask.shape[2]
    for i in range(0, len(acc), BATCH):
        part = acc[i:i + BATCH]
        # 샘플 하나를 창 하나로 넣으면 Reservoir가 샘플마다 초기 전류에서 시작한다.
        r = Reservoir(encoder, device, I0_uA).run(part.reshape(-1, 1, N_AXES), SAMPLE_BATCH)
        X = r.mean.reshape(len(part), n_samples, -1)
        d = r.diverged_slot.reshape(len(part), n_samples, N_AXES, -1)
        first = (d >= 0).argmax(axis=1)  # 처음 발산한 샘플
        slot = np.take_along_axis(d, first[:, None], axis=1)[:, 0]
        means.append(X.mean(axis=1))
        slots.append(np.where(slot >= 0, first * length + slot, -1))
        states.append(X if return_states else None)
    return (np.concatenate(means), np.concatenate(slots),
            np.concatenate(states) if return_states else None)


def run_position(windows):
    """창마다 앞에서 끊기지 않고 이어진 창의 수. 0이면 초기 전류에서 시작한다."""
    linked = (np.diff(windows.drive) == 0) & (np.diff(windows.window_index) == 1)
    position = np.zeros(len(windows.drive), int)
    for w in np.flatnonzero(linked) + 1:
        position[w] = position[w - 1] + 1
    return position


def run_carry(windows, encoder, device, I0_uA):
    """창 사이에도 전류를 이어받는다. (창 평균, 발산 slot, 시작 전류, 마지막 전류)."""
    position, n = run_position(windows), len(windows.drive)
    shape = (n,) + encoder.mask.shape[:2]
    mean = np.empty((n, encoder.mask.size))
    slot, start, last = np.full(shape, -1), np.full(shape, float(I0_uA)), np.empty(shape)
    for k in range(position.max() + 1):  # 이어진 구간들의 k번째 창을 한 번에 계산한다
        w = np.flatnonzero(position == k)
        if k:
            start[w] = np.where(slot[w - 1] >= 0, I0_uA, last[w - 1])
        r = Reservoir(encoder, device, start[w]).run(windows.acc[w], len(w), return_states=True)
        mean[w], slot[w] = r.mean, r.diverged_slot
        last[w] = r.states[:, -1].reshape(len(w), *encoder.mask.shape)[..., -1]
    return mean, slot, start, last


def compute_arrays(windows, encoder, reset, device, I0_uA):
    """한 기준에서 모든 패턴의 창 평균 상태. 필요한 축만 읽도록 축별로 나누어 담는다."""
    extra = {}
    if reset == "window":
        r = Reservoir(encoder, device, I0_uA).run(windows.acc, BATCH)
        mean, slot = r.mean, r.diverged_slot
    elif reset == "sample":
        mean, slot, _ = run_sample_reset(windows.acc, encoder, device, I0_uA)
    elif reset == "carry":
        mean, slot, extra["start_uA"], extra["last_uA"] = run_carry(windows, encoder, device, I0_uA)
    else:
        raise ValueError(f"없는 초기화 방식입니다: {reset}")
    mean = mean.reshape((len(mean),) + encoder.mask.shape)
    # 마지막 slot에서만 발산해도 그 소자의 창 평균을 쓰지 않는다.
    mean = np.where((slot >= 0)[..., None], np.nan, mean)
    return {**{f"mean_{a}": mean[:, a] for a in range(N_AXES)}, "diverged_slot": slot, **extra}


# --- 저장 ---

def entry_settings(zip_path, encoder, family, reset, length, I0_uA):
    return {**library_settings(zip_path, encoder, FAMILIES[family], I0_uA),
            "reset": np.array(reset), "length": np.array(length)}


def compute_entry(job):
    """저장 파일 하나를 계산한다. 이미 있으면 0초를 돌려준다."""
    zip_path, directory, reset, length, family, k = job
    windows, I0_uA = load_pvs(zip_path), load_initial_current()
    encoder = library_encoders(windows, FAMILIES[family], length, STATE_UNITS[reset, length])[k]
    path = Path(directory) / f"{reset}_M{length}_{family}_{k}.npz"
    settings = entry_settings(zip_path, encoder, family, reset, length, I0_uA)
    if is_current(path, settings):
        return path.name, 0.0
    start = time.perf_counter()
    save_atomic(path, **compute_arrays(windows, encoder, reset, MPBTFT(), I0_uA), **settings)
    return path.name, time.perf_counter() - start


def build_library(zip_path, directory=LIBRARY_DIR, workers=5):
    """없는 파일만 계산하고 파일별 계산 시간을 돌려준다."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    windows = load_pvs(zip_path)
    jobs = [(str(zip_path), str(directory), reset, length, family, k)
            for (reset, length), units in STATE_UNITS.items() for family, levels in FAMILIES.items()
            for k in range(len(library_encoders(windows, levels, length, units)))]
    jobs.sort(key=lambda j: j[2] != "carry")  # 오래 걸리는 것부터
    seconds = {}
    with ProcessPoolExecutor(workers) as pool:
        for name, s in pool.map(compute_entry, jobs):
            seconds[name] = s
            print(f"상태 {name}: " + (f"{s:.1f}초" if s else "저장된 파일 사용"), flush=True)
    return seconds


class StateLibrary:
    """저장한 패턴별 상태에서 (조건, 마스크 값, 시드, 평가 묶음)의 상태를 꺼낸다."""

    def __init__(self, windows, directory=LIBRARY_DIR):
        self.windows, self.directory = windows, Path(directory)
        self._key, self._ranges, self._means = None, [], {}

    def files(self, reset, length, family):
        found = sorted(self.directory.glob(f"{reset}_M{length}_{family}_*.npz"))
        if not found:
            raise FileNotFoundError(f"상태 파일이 없습니다: {self.directory}")
        return found

    def _mean(self, key, axis, lo, hi):
        """한 축의 (창, 패턴, M) 상태. 기준이 완전히 같은 파일에서만 읽는다."""
        if key != self._key:  # 메모리를 아끼려고 한 묶음만 들고 있는다
            self._key, self._ranges, self._means = key, [], {}
            for p in self.files(*key):
                with np.load(p) as f:
                    self._ranges.append((p, f["z_min"], f["z_max"]))
        for p, z_min, z_max in self._ranges:
            if z_min[axis] == lo and z_max[axis] == hi:
                if (p, axis) not in self._means:
                    with np.load(p) as f:
                        self._means[p, axis] = f[f"mean_{axis}"]
                return self._means[p, axis]
        raise ValueError("전압 변환 기준이 완전히 같은 상태가 저장되어 있지 않습니다.")

    def encoder(self, condition, family, seed, group):
        """평가 묶음을 뺀 주행만으로 정한 마스크와 전압 변환 기준."""
        c = CONDITIONS[condition]
        mask = make_mask(seed, c.n_devices, c.length, FAMILIES[family])
        return fit_encoder(self.windows, mask, UNITS[c.unit][group])

    def states(self, condition, family, seed, group):
        """(창 수, 3 * N * M) 상태. 발산한 소자는 NaN이다."""
        c, encoder = CONDITIONS[condition], self.encoder(condition, family, seed, group)
        patterns = all_patterns(FAMILIES[family], c.length)
        out = np.empty((len(self.windows.label),) + encoder.mask.shape)
        for a in range(N_AXES):
            index = [int(np.flatnonzero((patterns[a] == row).all(axis=1))[0])
                     for row in encoder.mask[a]]
            out[:, a] = self._mean((c.reset, c.length, family), a,
                                   encoder.z_min[a], encoder.z_max[a])[:, index]
        return out.reshape(len(out), -1)
