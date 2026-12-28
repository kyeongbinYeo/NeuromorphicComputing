"""상태형 MPBTFT 소자 모델.

다음 전류는 I_next = I_prev + ΔI(V, I_prev)다. ΔI는 측정 전압별 다항식을 원식
그대로 계산하고, 측정 전압 사이에서는 인접한 두 식의 ΔI를 선형 보간한다.

외삽 보정, 전류 하한, 전류 제한은 없다. 측정 범위 밖 전류, 음수 전류, 발산은
기록만 한다. 입력 순서만 있고 실제 시간은 다루지 않는다. 전류 단위는 모두 μA다.
"""
from typing import NamedTuple

import numpy as np

from .params import load_params

# 전류가 유한하지 않거나 절댓값이 이 값을 넘으면 발산으로 본다.
DIVERGENCE_LIMIT_UA = 50.0
# A→μA 변환의 반올림 때문에 경계의 측정점이 범위 밖으로 세어지지 않게 하는 여유.
_RANGE_TOL_UA = 1e-9


class StepResult(NamedTuple):
    """펄스 한 번의 결과. 모든 항목의 모양은 V와 I_prev를 맞춘 소자 모양이다."""

    I_next: np.ndarray        # 다음 전류. 이미 발산한 소자는 NaN
    out_of_range: np.ndarray  # 직전 전류가 측정 범위 밖
    negative: np.ndarray      # 다음 전류가 음수
    diverged: np.ndarray      # 다음 전류가 발산했거나 이미 발산한 상태


class RunResult(NamedTuple):
    """전압 시퀀스의 결과. T는 slot 수이고 횟수는 소자별 값이다."""

    I: np.ndarray                   # (T, 소자...) slot 직후 전류. 발산 다음 slot부터 NaN
    out_of_range_count: np.ndarray  # 측정 범위 밖에서 갱신한 횟수
    negative_count: np.ndarray      # 갱신한 전류가 음수인 횟수 (발산한 값 포함)
    diverged: np.ndarray            # 발산 여부
    diverged_slot: np.ndarray       # 발산한 slot 번호(0부터). 발산하지 않으면 -1
    diverged_count: int             # 발산한 소자 수


def _is_diverged(current):
    return ~(np.abs(current) <= DIVERGENCE_LIMIT_UA)  # NaN도 발산


def _polyval(coefficients, x):
    """마지막 축이 낮은 차수부터인 계수로 다항식을 계산한다."""
    y = coefficients[..., -1]
    for k in range(coefficients.shape[-1] - 2, -1, -1):
        y = y * x + coefficients[..., k]
    return y


class MPBTFT:
    """상태를 내부에 저장하지 않는 소자 모델. 직전 전류는 호출하는 쪽이 넘긴다."""

    def __init__(self, params=None):
        self.params = load_params() if params is None else params

    def _check_voltage(self, V):
        V = np.asarray(V, dtype=float)
        lo, hi = self.params.knots_V[[0, -1]]
        if not np.all((V >= lo) & (V <= hi)):  # NaN은 비교가 거짓이라 함께 걸린다
            raise ValueError(f"전압은 {lo:g}~{hi:g} V여야 하며 NaN은 쓸 수 없습니다.")
        return V

    def _segment(self, V):
        """V가 속한 구간 knots[a] <= V <= knots[b]. 측정 전압이면 a == b다."""
        knots = self.params.knots_V
        a = np.searchsorted(knots, V, side="right") - 1
        b = np.where(V == knots[a], a, np.minimum(a + 1, knots.size - 1))
        return a, b

    def _advance(self, V, I_prev):
        """검사를 마친 전압과 아직 발산하지 않은 전류의 (다음 전류, 범위 밖 여부)."""
        p = self.params
        a, b = self._segment(V)
        with np.errstate(over="ignore", invalid="ignore"):
            delta_a = _polyval(p.coefficients_uA[a], I_prev)
            delta_b = _polyval(p.coefficients_uA[b], I_prev)
            width = np.where(a == b, 1.0, p.knots_V[b] - p.knots_V[a])
            r = (V - p.knots_V[a]) / width
            delta = np.where(a == b, delta_a, (1.0 - r) * delta_a + r * delta_b)
            I_next = I_prev + delta
        # 두 측정 전압의 공통 측정 범위. 측정 전압이면 그 전압의 범위다.
        lo = np.maximum(p.measured_range_uA[a, 0], p.measured_range_uA[b, 0])
        hi = np.minimum(p.measured_range_uA[a, 1], p.measured_range_uA[b, 1])
        outside = (I_prev < lo - _RANGE_TOL_UA) | (I_prev > hi + _RANGE_TOL_UA)
        return I_next, outside

    def _step(self, V, I_prev):
        stopped = _is_diverged(I_prev)
        I_next, outside = self._advance(V, np.where(stopped, 0.0, I_prev))
        I_next = np.where(stopped, np.nan, I_next)
        return StepResult(I_next, outside & ~stopped, I_next < 0, _is_diverged(I_next))

    def step(self, V, I_prev):
        """펄스 한 번을 넣는다. V와 I_prev는 스칼라나 서로 맞는 모양의 배열이다.

        이미 발산한 I_prev는 계산하지 않고 NaN과 발산 표시로 돌려준다.
        """
        V, I_prev = np.broadcast_arrays(self._check_voltage(V),
                                        np.asarray(I_prev, dtype=float))
        return StepResult(*(x[()] for x in self._step(V, I_prev)))

    def run(self, V_sequence, I0):
        """전압을 순서대로 넣는다.

        V_sequence는 (T,) 또는 (T, 소자...), I0는 스칼라나 소자 모양의 배열이다.
        (T,)이면 모든 소자에 같은 전압을 넣는다. 발산한 소자만 계산을 멈춘다.
        """
        V_sequence = self._check_voltage(V_sequence)
        if V_sequence.ndim == 0:
            raise ValueError("V_sequence의 첫 축은 slot이어야 합니다.")
        I0 = np.asarray(I0, dtype=float)
        if np.any(_is_diverged(I0)):
            raise ValueError("초기 전류는 유한하고 발산 기준 이내여야 합니다.")

        shape = np.broadcast_shapes(V_sequence.shape[1:], I0.shape)
        current = np.broadcast_to(I0, shape)
        currents = np.empty((V_sequence.shape[0],) + shape)
        out_of_range = np.zeros(shape, dtype=int)
        negative = np.zeros(shape, dtype=int)
        diverged_slot = np.full(shape, -1)
        for t, V in enumerate(V_sequence):
            result = self._step(np.broadcast_to(V, shape), current)
            current = currents[t] = result.I_next
            out_of_range += result.out_of_range
            negative += result.negative
            diverged_slot = np.where(result.diverged & (diverged_slot < 0), t, diverged_slot)
        diverged = diverged_slot >= 0
        return RunResult(currents, out_of_range[()], negative[()], diverged[()],
                         diverged_slot[()], int(np.count_nonzero(diverged)))
