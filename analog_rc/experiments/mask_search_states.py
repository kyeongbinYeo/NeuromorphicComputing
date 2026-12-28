"""6-2단계의 마스크, 구성, 창 평균 상태.

구성(Config)은 마스크 값의 종류, 길이 M, 축마다 소자 수 N, 초기화 방식, 평가 단위다. 상태는
저장하지 않고 결과 파일 하나를 계산할 때마다 만든다. 한 축의 상태는 그 축의 마스크와 전압 변환
기준으로만 정해지므로, 기준이 완전히 같은 평가 경우끼리는 한 번만 계산해 함께 쓴다.

가중치 연결 방식
  1  slot마다 다른 가중치. 특징은 3 * N * M개
  2  모든 slot에 같은 가중치. 특징은 소자마다 slot M개의 전류를 평균한 3 * N개
"""
from typing import NamedTuple

import numpy as np

from ..mask import N_AXES, VoltageEncoder, make_mask
from ..reservoir import Reservoir
from .extension_states import UNITS, fit_encoder, run_carry

METHODS = (1, 2)
SLOT_MS = 3.1        # 펄스 폭 100 us + 간격 3 ms
SAMPLE_MS = 10.0
BATCH = 256          # 한 번에 계산하는 창의 수. 결과에는 영향이 없고 속도만 다르다
MANY_KINDS = 10 ** 9  # 연속값은 값의 종류가 가장 많은 것으로 본다


class Family(NamedTuple):
    name: str         # 표시 이름
    values: tuple     # 이산값의 목록 또는 균등분포의 (하한, 상한)
    continuous: bool = False

    @property
    def n_kinds(self):
        return MANY_KINDS if self.continuous else len(self.values)


FAMILIES = {
    "negative": Family("-3/-1", (-3.0, -1.0)),
    "signed": Family("-1/+1", (-1.0, 1.0)),
    "positive": Family("+1/+3", (1.0, 3.0)),
    "wide": Family("-3/+1", (-3.0, 1.0)),
    "negative3": Family("-3/-2/-1", (-3.0, -2.0, -1.0)),
    "signed3": Family("-1/0/+1", (-1.0, 0.0, 1.0)),
    "uniform_signed": Family("연속 [-1, 1]", (-1.0, 1.0), True),
    "uniform_negative": Family("연속 [-3, -1]", (-3.0, -1.0), True),
}


class Config(NamedTuple):
    family: str
    length: int     # M
    n_devices: int  # 축마다 N
    reset: str = "window"  # window 또는 carry
    unit: str = "drive"

    @property
    def excludes_constant(self):
        """값이 모두 같은 마스크를 빼는 구성: 두 값 마스크의 N = 2^M - 2."""
        f = FAMILIES[self.family]
        return not f.continuous and len(f.values) == 2 and self.n_devices == 2 ** self.length - 2

    @property
    def all_patterns(self):
        """가능한 패턴을 모두 쓰는 구성. 시드는 소자 순서만 바꾼다."""
        f = FAMILIES[self.family]
        return self.excludes_constant or (
            not f.continuous and self.n_devices == len(f.values) ** self.length)

    @property
    def label(self):
        return f"{FAMILIES[self.family].name}, M={self.length}, N={self.n_devices}"


def config_mask(config, seed):
    """(3, N, M) 마스크. 같은 시드에서 N이 작은 마스크는 큰 마스크의 앞부분이다(N = 2^M - 2 제외)."""
    f, n, length = FAMILIES[config.family], config.n_devices, config.length
    if f.continuous:
        return np.stack([np.random.default_rng([seed, a]).uniform(*f.values, (n, length))
                         for a in range(N_AXES)])
    if not (config.excludes_constant or 0.0 in f.values):
        return make_mask(seed, n, length, f.values)
    # 모든 패턴을 시드 순서로 섞은 뒤 뺄 패턴을 거르고 앞에서부터 고른다.
    everything = make_mask(seed, len(f.values) ** length, length, f.values)
    if config.excludes_constant:
        keep = (everything != everything[..., :1]).any(axis=2)
    else:  # 값이 모두 0이면 입력과 관계없이 전압이 일정해 표준화할 수 없다
        keep = (everything != 0).any(axis=2)
    return np.stack([p[k][:n] for p, k in zip(everything, keep)])


def slot_mean(X, length):
    """방식 1의 (창, 3 * N * M) 특징을 방식 2의 (창, 3 * N) 특징으로 바꾼다. NaN은 NaN으로 남는다."""
    return X.reshape(len(X), -1, length).mean(axis=2)


def features(X, length, method):
    return X if method == 1 else slot_mean(X, length)


def n_features(config, method):
    return N_AXES * config.n_devices * (config.length if method == 1 else 1)


def fetft_count(config, method):
    """G+와 G-를 쓸 때의 FeTFT 수. 편향은 뺀다."""
    return n_features(config, method) * 3 * 2


def sample_ms(config):
    return config.length * SLOT_MS


def fits_sample(config):
    return sample_ms(config) <= SAMPLE_MS


class GroupStates(NamedTuple):
    """평가 묶음 하나의 상태. 횟수는 훈련 창과 평가 창을 합친 축별 값이다."""

    X: np.ndarray  # (창, 3 * N * M). 발산한 소자는 NaN
    encoder: VoltageEncoder
    out_of_range: list | None  # 측정 범위 밖에서 갱신한 횟수. carry에서는 세지 않는다
    updates: list | None


def group_states(windows, mask, reset, unit, groups, device, I0_uA):
    """평가 묶음 → GroupStates. 축마다 서로 다른 전압 변환 기준을 한 번씩만 계산한다."""
    encoders = {g: fit_encoder(windows, mask, UNITS[unit][g]) for g in groups}
    keys = {g: [(float(e.z_min[a]), float(e.z_max[a])) for a in range(N_AXES)]
            for g, e in encoders.items()}
    unique = [list(dict.fromkeys(k[a] for k in keys.values())) for a in range(N_AXES)]
    passes = []
    for i in range(max(map(len, unique))):  # 모자란 축은 마지막 기준을 되풀이한다
        lo, hi = np.array([u[min(i, len(u) - 1)] for u in unique]).T
        encoder = VoltageEncoder(mask, lo, hi)
        if reset == "window":
            r = Reservoir(encoder, device, I0_uA).run(windows.acc, BATCH)
            counts = r.out_of_range_count.sum(axis=(0, 2)), r.update_count.sum(axis=(0, 2))
            passes.append((r.mean.reshape((-1,) + mask.shape), *counts))
        elif reset == "carry":
            mean, slot, _, _ = run_carry(windows, encoder, device, I0_uA)
            mean = np.where((slot >= 0)[..., None], np.nan, mean.reshape((-1,) + mask.shape))
            passes.append((mean, None, None))
        else:
            raise ValueError(f"없는 초기화 방식입니다: {reset}")
    out = {}
    for g in groups:
        chosen = [passes[unique[a].index(keys[g][a])] for a in range(N_AXES)]
        X = np.stack([p[0][:, a] for a, p in enumerate(chosen)], axis=1).reshape(len(windows.acc), -1)
        counts = [None if chosen[0][k] is None else [int(p[k][a]) for a, p in enumerate(chosen)]
                  for k in (1, 2)]
        out[g] = GroupStates(X, encoders[g], *counts)
    return out


# --- 비교할 구성 ---

def first_configs(families=tuple(FAMILIES)):
    """1차: 마스크 값마다 M=3 N=8과 M=4 N=8."""
    return [Config(f, m, 8) for f in families for m in (3, 4)]


def second_configs(families):
    """2차: 두 값 마스크와 나머지 마스크의 길이, 소자 수 조합."""
    out = []
    for f in families:
        two = not FAMILIES[f].continuous and len(FAMILIES[f].values) == 2
        sizes = {3: (4, 6, 8), 4: (8, 14, 16)} if two else {3: (4, 8, 16), 4: (4, 8, 16)}
        out += [Config(f, m, n) for m, ns in sizes.items() for n in ns]
    return out
