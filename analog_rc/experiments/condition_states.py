"""6단계 전반부의 조건별 창 평균 상태.

소자끼리 독립이므로 한 소자의 상태는 축, 마스크 패턴, 그 축의 전압 변환 기준으로만 정해진다.
길이 4의 두 값 마스크는 패턴이 16개뿐이라, 서로 다른 기준마다 16개 패턴을 한 번만 계산해
저장하고 모든 시드와 평가 경우가 필요한 소자를 골라 쓴다. 기준은 시드와 평가 경우마다
훈련 주행으로 따로 구한 뒤, 완전히 같은 값이 저장되어 있을 때만 재사용한다.

  A 마스크 -3/-1, 상태 유지      B A와 같은 전압, 매 slot의 직전 전류가 항상 초기 전류
  C 마스크 -1/+1, 상태 유지      D A의 상태에서 소자마다 마지막 slot만

결과는 private/states/stage6a/에 둔다. 파일마다 창 평균 상태와 횟수만 있으며, 이미 있는
파일은 설정이 같으면 다시 계산하지 않는다.
"""
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..data import DRIVES, load_pvs, split_by_drive
from ..device import MPBTFT
from ..mask import MASK_LEVELS, N_AXES, VoltageEncoder, make_mask
from ..params import DEFAULT_PARAMS_PATH, PRIVATE_DIR
from ..reservoir import Reservoir, load_initial_current

LIBRARY_DIR = PRIVATE_DIR / "states" / "stage6a"
LENGTH = 4
LEVELS = {"A": MASK_LEVELS, "B": MASK_LEVELS, "C": (-1.0, 1.0), "D": MASK_LEVELS}
CONDITIONS = tuple(LEVELS)
FAMILIES = {"negative": MASK_LEVELS, "signed": (-1.0, 1.0)}  # 저장 파일의 묶음
BATCH = 64


def all_patterns(levels):
    """(3, 2^M, M). 모든 패턴이 번호 순서로 들어 있는 마스크."""
    ids = np.arange(len(levels) ** LENGTH)
    digits = ids[:, None] // len(levels) ** np.arange(LENGTH) % len(levels)
    return np.broadcast_to(np.array(levels)[digits], (N_AXES, len(ids), LENGTH)).copy()


def fit_encoders(windows, mask):
    """평가 주행 → 나머지 주행으로만 정한 VoltageEncoder."""
    return {d: VoltageEncoder.fit(split_by_drive(windows, d)[0].acc, mask) for d in DRIVES}


def library_encoders(windows, levels):
    """축마다 서로 다른 기준을 한 번씩만 담은 VoltageEncoder 목록."""
    mask = all_patterns(levels)
    encoders = fit_encoders(windows, mask).values()
    unique = [list(dict.fromkeys((float(e.z_min[a]), float(e.z_max[a])) for e in encoders))
              for a in range(N_AXES)]
    out = []
    for k in range(max(map(len, unique))):
        lo, hi = np.array([u[min(k, len(u) - 1)] for u in unique]).T
        out.append(VoltageEncoder(mask, lo, hi))
    return out


def memoryless_states(encoder, device, I0_uA, acc):
    """매 slot의 직전 전류를 I0_uA로 두고 (창, 샘플, 상태) 배열과 발산 여부를 돌려준다."""
    V = encoder.transform(acc).V  # (W, S * M, 3, N)
    step = device.step(V, I0_uA)
    n_windows, n_slots, _, n_devices = V.shape
    length = encoder.mask.shape[2]
    I = step.I_next.reshape(n_windows, n_slots // length, length, N_AXES, n_devices)
    states = I.transpose(0, 1, 3, 4, 2).reshape(n_windows, n_slots // length, -1)
    return states, step


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def library_settings(zip_path, encoder, levels, I0_uA):
    """파일을 재사용해도 되는지 판단하는 값. 계수는 넣지 않고 파일의 해시만 쓴다."""
    return {"levels": np.array(levels), "z_min": encoder.z_min, "z_max": encoder.z_max,
            "I0_uA": np.array(I0_uA), "sources": np.array([_sha256(zip_path),
                                                           _sha256(DEFAULT_PARAMS_PATH)])}


def is_current(path, settings):
    if not path.is_file():
        return False
    with np.load(path) as f:
        return all(k in f and np.array_equal(f[k], v) for k, v in settings.items())


def save_atomic(path, **arrays):
    """쓰다가 끊긴 파일이 완성된 파일로 보이지 않게 이름을 마지막에 바꾼다."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        np.savez(f, **arrays)
    os.replace(temporary, path)


def compute_arrays(acc, encoder, family, device, I0_uA):
    """한 기준에서 16개 패턴의 창 평균 상태를 계산한다. B는 A와 같은 전압을 쓴다."""
    result = Reservoir(encoder, device, I0_uA).run(acc, BATCH)
    arrays = {"mean": result.mean, "diverged_slot": result.diverged_slot}
    if family == "negative":
        means, diverged = [], []
        for i in range(0, len(acc), BATCH):
            states, step = memoryless_states(encoder, device, I0_uA, acc[i:i + BATCH])
            means.append(states.mean(axis=1))
            diverged.append(step.diverged.any(axis=1))
        arrays |= {"memoryless_mean": np.concatenate(means),
                   "memoryless_diverged": np.concatenate(diverged)}
    return arrays


def compute_entry(job):
    """저장 파일 하나를 계산한다. 이미 있으면 0초를 돌려준다."""
    zip_path, directory, family, k = job
    windows, levels = load_pvs(zip_path), FAMILIES[family]
    encoder, I0_uA = library_encoders(windows, levels)[k], load_initial_current()
    path = Path(directory) / f"{family}_{k}.npz"
    settings = library_settings(zip_path, encoder, levels, I0_uA)
    if is_current(path, settings):
        return path.name, 0.0
    start = time.perf_counter()
    save_atomic(path, **compute_arrays(windows.acc, encoder, family, MPBTFT(), I0_uA), **settings)
    return path.name, time.perf_counter() - start


def build_library(zip_path, directory=LIBRARY_DIR, workers=3):
    """없는 파일만 계산하고 파일별 계산 시간을 돌려준다."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    windows = load_pvs(zip_path)
    jobs = [(str(zip_path), str(directory), family, k) for family, levels in FAMILIES.items()
            for k in range(len(library_encoders(windows, levels)))]
    seconds = {}
    with ProcessPoolExecutor(workers) as pool:
        for name, s in pool.map(compute_entry, jobs):
            seconds[name] = s
            print(f"상태 {name}: " + (f"{s:.1f}초" if s else "저장된 파일 사용"), flush=True)
    return seconds


class StateLibrary:
    """저장한 패턴별 상태에서 (조건, 시드, 평가 주행)의 상태를 꺼낸다."""

    def __init__(self, windows, directory=LIBRARY_DIR):
        self.windows, self.directory, self._cache = windows, Path(directory), {}

    def _entries(self, family):
        if family not in self._cache:
            self._cache = {}  # 메모리를 아끼려고 한 묶음만 들고 있는다
            files = sorted(self.directory.glob(f"{family}_*.npz"))
            if not files:
                raise FileNotFoundError(f"상태 파일이 없습니다: {self.directory}")
            self._cache[family] = []
            for p in files:
                with np.load(p) as f:
                    self._cache[family].append({k: f[k] for k in f})
        return self._cache[family]

    def encoder(self, condition, seed, test_drive):
        """이 경우의 훈련 주행만으로 정한 마스크와 전압 변환 기준."""
        train, _ = split_by_drive(self.windows, test_drive)
        return VoltageEncoder.fit(train.acc, make_mask(seed, levels=LEVELS[condition]))

    def states(self, condition, seed, test_drive):
        """(창 수, 특징 수) 상태. 발산한 소자는 NaN이다. 기준이 다르면 오류를 낸다."""
        encoder = self.encoder(condition, seed, test_drive)
        family = "signed" if condition == "C" else "negative"
        key = "memoryless_mean" if condition == "B" else "mean"
        entries, patterns = self._entries(family), all_patterns(LEVELS[condition])
        n_windows, n_devices = len(self.windows.label), encoder.mask.shape[1]
        out = np.empty((n_windows, N_AXES, n_devices, LENGTH))
        for a in range(N_AXES):
            match = [e for e in entries if e["z_min"][a] == encoder.z_min[a]
                     and e["z_max"][a] == encoder.z_max[a]]
            if not match:
                raise ValueError("전압 변환 기준이 완전히 같은 상태가 저장되어 있지 않습니다.")
            if condition == "B" and match[0]["memoryless_diverged"][:, a].any():
                raise ValueError("B에서 발산이 생겼습니다. 처리 방법을 먼저 정해야 합니다.")
            index = [int(np.flatnonzero((patterns[a] == row).all(axis=1))[0])
                     for row in encoder.mask[a]]
            out[:, a] = match[0][key].reshape(n_windows, N_AXES, -1, LENGTH)[:, a, index]
        return out[..., -1].reshape(n_windows, -1) if condition == "D" else out.reshape(n_windows, -1)
