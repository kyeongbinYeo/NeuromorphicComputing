"""소자 30개의 리저버 계산과 120차원 상태 수집 (4단계).

mask.py가 만든 전압을 slot 순서대로 device.py의 소자에 넣고 매 slot 직후 전류를 읽는다.
전류는 창이 시작될 때만 초기값으로 두고 창 안에서는 이어서 갱신한다.

샘플 하나의 상태는 축 → 소자 → slot 순서다. 축마다 소자 N개, 마스크 길이 M이면
상태 번호는 (축 * N + 소자) * M + slot이다. 전류 단위는 μA다.

발산한 소자의 전류는 고치거나 채우지 않는다. device.py의 규칙대로 발산한 slot의 값은
그대로 두고 그다음 slot부터 NaN이며, 다른 소자는 계속 계산한다.
"""
import json
from typing import NamedTuple

import numpy as np

from .device import MPBTFT
from .mask import N_AXES
from .params import PRIVATE_DIR

REFERENCE_PATH = PRIVATE_DIR / "reservoir_reference.json"


def load_initial_current(path=REFERENCE_PATH):
    """비공개 기준 JSON에서 창 시작 전류(μA)를 읽는다."""
    if not path.is_file():
        raise FileNotFoundError(
            f"초기 전류를 읽을 기준 파일이 없습니다: {path}\n"
            "비공개 자료라 GitHub 저장소에 들어 있지 않습니다.")
    return float(json.loads(path.read_text(encoding="utf-8"))["I0_uA"])


class ReservoirResult(NamedTuple):
    """창별 결과. W는 창 수, S는 샘플 수, D는 상태 수(3 * N * M)다."""

    mean: np.ndarray                # (W, D) 샘플 평균. 발산한 소자의 상태는 모두 NaN
    diverged_slot: np.ndarray       # (W, 3, N) 발산한 slot(창 시작이 0). 없으면 -1
    out_of_range_count: np.ndarray  # (W, 3, N) 측정 범위 밖에서 갱신한 횟수
    negative_count: np.ndarray      # (W, 3, N) 갱신한 전류가 음수인 횟수
    update_count: np.ndarray        # (W, 3, N) 실제로 갱신한 횟수. 발산하면 그 slot까지
    states: np.ndarray | None       # (W, S, D) 모든 샘플의 상태. 요청할 때만


class DivergenceRecord(NamedTuple):
    """발산한 소자 하나. 축, 소자, slot 번호는 모두 0부터다."""

    drive: int         # 주행 번호 1~9
    window_index: int  # 그 주행 원본에서의 창 번호
    label: int         # 0 아스팔트, 1 돌길, 2 흙길
    axis: int          # 0 X, 1 Y, 2 Z
    device: int
    slot: int          # 창 시작부터 센 slot


class Reservoir:
    """전압 변환 기준(VoltageEncoder)이 정해진 리저버. 창과 창 사이에 상태를 남기지 않는다."""

    def __init__(self, encoder, device=None, I0_uA=None):
        self.encoder = encoder
        self.device = MPBTFT() if device is None else device
        self.I0_uA = load_initial_current() if I0_uA is None else I0_uA

    def _run_batch(self, acc, return_states):
        V = self.encoder.transform(acc).V  # (W, S * M, 3, N)
        run = self.device.run(np.moveaxis(V, 1, 0), self.I0_uA)

        n_windows, n_slots, _, n_devices = V.shape
        length = self.encoder.mask.shape[2]
        I = run.I.reshape(-1, length, n_windows, N_AXES, n_devices)  # (S, M, W, 3, N)
        mean = np.moveaxis(I.mean(axis=0), 0, -1)                    # (W, 3, N, M)
        # 마지막 샘플에서 발산하면 앞쪽 slot의 평균은 유한하게 남으므로 소자 단위로 표시한다.
        mean = np.where(run.diverged[..., None], np.nan, mean)
        states = None
        if return_states:
            states = I.transpose(2, 0, 3, 4, 1).reshape(n_windows, I.shape[0], -1)
        updates = np.where(run.diverged, run.diverged_slot + 1, n_slots)
        return ReservoirResult(mean.reshape(n_windows, -1), run.diverged_slot,
                               run.out_of_range_count, run.negative_count, updates, states)

    def iter_batches(self, acc, batch_size=64, return_states=False):
        """(W, S, 3) 가속도를 창 batch_size개씩 계산해 ReservoirResult를 차례로 준다."""
        acc = np.asarray(acc)
        if acc.ndim != 3 or len(acc) == 0:
            raise ValueError(f"가속도는 (창, 샘플, 3) 배열이어야 합니다. 현재 모양: {acc.shape}")
        if batch_size < 1:
            raise ValueError("batch_size는 1 이상이어야 합니다.")
        for start in range(0, len(acc), batch_size):
            yield self._run_batch(acc[start:start + batch_size], return_states)

    def run(self, acc, batch_size=64, return_states=False):
        """모든 창의 결과를 이어 붙여 돌려준다.

        return_states=True이면 창마다 (S, D) 배열을 함께 돌려준다. 기본 설정에서 창 하나가
        약 96 KB이므로 창이 많으면 iter_batches로 나누어 쓴다.
        """
        parts = zip(*self.iter_batches(acc, batch_size, return_states))
        return ReservoirResult(*(None if p[0] is None else np.concatenate(p) for p in parts))


def divergence_records(windows, diverged_slot):
    """PVSWindows와 같은 순서의 diverged_slot에서 발산한 소자의 목록을 만든다."""
    if len(windows.drive) != len(diverged_slot):
        raise ValueError("창 수와 diverged_slot의 길이가 다릅니다.")
    return [DivergenceRecord(int(windows.drive[w]), int(windows.window_index[w]),
                             int(windows.label[w]), int(a), int(n), int(diverged_slot[w, a, n]))
            for w, a, n in np.argwhere(diverged_slot >= 0)]
