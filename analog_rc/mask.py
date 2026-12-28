"""고정 마스크 생성과 2~4 V 전압 변환 (2단계).

가속도 값 하나에 소자의 마스크 M개를 모두 곱하고, 축마다 하나의 선형식으로 전압을
만든다. 변환 기준(z_min, z_max)은 훈련 주행에서만 정한다.

배열의 축 순서는 (창, slot, 가속도 축, 소자)다. slot은 샘플 → 마스크 순서라서 창
하나가 100샘플이면 100 * M개다. 창 하나의 결과는 device.run에 그대로 넣을 수 있고,
여러 창은 np.moveaxis(V, 1, 0)으로 slot을 맨 앞에 옮겨 넣는다.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

N_AXES = 3
MASK_LEVELS = (-3.0, -1.0)
V_MIN, V_MAX = 2.0, 4.0


def make_mask(seed=0, n_devices=10, length=4, levels=MASK_LEVELS):
    """(3축, n_devices, length) 마스크를 만든다. 축 안의 패턴은 모두 다르다.

    levels는 마스크에 쓸 서로 다른 값들이다. 기본값은 교수님 코드의 -3과 -1이다.
    축끼리는 따로 뽑으므로 다른 축에 같은 패턴이 있을 수 있다.
    """
    if n_devices < 1 or length < 1:
        raise ValueError("소자 수와 마스크 길이는 1 이상이어야 합니다.")
    levels = np.array(levels, dtype=float)
    if levels.ndim != 1 or not np.isfinite(levels).all() or len(np.unique(levels)) != levels.size:
        raise ValueError("levels는 서로 다른 유한한 값의 1차원 목록이어야 합니다.")
    if levels.size < 2:
        raise ValueError("levels에는 값이 2개 이상 있어야 합니다.")
    n_patterns = levels.size ** length
    if n_devices > n_patterns:
        raise ValueError(
            f"마스크 길이 {length}에서 서로 다른 패턴은 {n_patterns}개뿐이라 "
            f"축마다 소자 {n_devices}개에 다른 패턴을 줄 수 없습니다. "
            f"소자 수를 {n_patterns}개 이하로 줄이거나 마스크를 길게 하세요.")
    rng = np.random.default_rng(seed)  # 전역 난수 상태와 무관하다
    patterns = np.stack([rng.permutation(n_patterns)[:n_devices] for _ in range(N_AXES)])
    digits = patterns[..., None] // levels.size ** np.arange(length) % levels.size
    return levels[digits]


def _check_acc(acc):
    acc = np.asarray(acc, dtype=float)
    if acc.ndim < 2 or acc.shape[-1] != N_AXES:
        raise ValueError(f"가속도는 (..., 샘플, {N_AXES}) 배열이어야 합니다. 현재 모양: {acc.shape}")
    if acc.size == 0 or not np.isfinite(acc).all():
        raise ValueError("가속도가 비어 있거나 유한하지 않은 값이 있습니다.")
    return acc


def apply_mask(acc, mask):
    """(..., 샘플, 3) 가속도를 (..., 샘플 * M, 3, 소자) 배열 z로 바꾼다."""
    acc = _check_acc(acc)
    z = acc[..., :, None, :, None] * np.moveaxis(mask, 2, 0)  # (..., 샘플, M, 3, 소자)
    return z.reshape(acc.shape[:-2] + (-1,) + mask.shape[:2])


class VoltageBatch(NamedTuple):
    """변환한 전압과 축별로 잘린 개수. 비율은 clipped_count / value_count다."""

    V: np.ndarray              # (..., 샘플 * M, 3, 소자), 2~4 V
    clipped_count: np.ndarray  # (3,) z가 [z_min, z_max] 밖이라 경계로 자른 값의 수
    value_count: int           # 축 하나의 전체 값 수


@dataclass(frozen=True)
class VoltageEncoder:
    """마스크와, 그 마스크로 훈련 주행에서 정한 축별 변환 기준."""

    mask: np.ndarray   # (3, 소자, M)
    z_min: np.ndarray  # (3,)
    z_max: np.ndarray  # (3,)

    @classmethod
    def fit(cls, train_acc, mask):
        """훈련 주행의 가속도로만 기준을 정한다. 평가 주행은 넣지 않는다."""
        acc = _check_acc(train_acc)
        ends = np.stack([acc.min(axis=tuple(range(acc.ndim - 1))),
                         acc.max(axis=tuple(range(acc.ndim - 1)))])
        # z는 가속도에 대해 선형이므로 전체를 펼치지 않아도 가속도의 양 끝에서 극값이 나온다.
        z = apply_mask(ends, mask)
        z_min, z_max = z.min(axis=(0, 2)), z.max(axis=(0, 2))
        if not np.all(z_max > z_min):
            raise ValueError("훈련 데이터의 z가 한 값뿐인 축이 있어 전압으로 바꿀 수 없습니다.")
        return cls(mask, z_min, z_max)

    def transform(self, acc):
        """가속도를 전압으로 바꾼다. 기준 밖의 값은 2 V나 4 V로 자르고 센다."""
        z = apply_mask(acc, self.mask)
        lo, hi = self.z_min[:, None], self.z_max[:, None]
        outside = (z < lo) | (z > hi)  # 전압이 아니라 z로 세어 반올림 오차를 세지 않는다
        V = V_MIN + (V_MAX - V_MIN) * ((z - lo) / (hi - lo))
        np.clip(V, V_MIN, V_MAX, out=V)
        other_axes = tuple(i for i in range(z.ndim) if i != z.ndim - 2)
        return VoltageBatch(V, np.count_nonzero(outside, axis=other_axes), z.size // N_AXES)

    def iter_batches(self, windows, batch_size=256):
        """(창, 샘플, 3) 가속도를 창 batch_size개씩 순서대로 변환한다."""
        if batch_size < 1:
            raise ValueError("batch_size는 1 이상이어야 합니다.")
        for start in range(0, len(windows), batch_size):
            yield self.transform(windows[start:start + batch_size])
