"""비공개 계수 파일(private/의 JSON) 읽기.

JSON의 계수는 Excel 원본과 같은 A 단위로 보관한다. 소자 모델의 입출력 전류는
μA이므로, 계산에는 단위만 바꾼 계수(`coefficients_uA`)를 쓴다.
"""
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

UA_PER_A = 1e6
PRIVATE_DIR = Path(__file__).resolve().parent / "private"
DEFAULT_PARAMS_PATH = PRIVATE_DIR / "mpbtft_delta_i.json"


@dataclass(frozen=True)
class DeltaIParams:
    """전압별 ΔI 다항식의 계수와 측정 범위.

    knots_V: 측정 전압 (K,), 오름차순.
    coefficients_A: 계수 (K, 차수+1), 낮은 차수부터. 전류 단위는 A.
    measured_range_A: 전압별로 측정된 직전 전류의 최솟값과 최댓값 (K, 2), A.
    """

    knots_V: np.ndarray
    coefficients_A: np.ndarray
    measured_range_A: np.ndarray

    def __post_init__(self):
        for name in ("knots_V", "coefficients_A", "measured_range_A"):
            object.__setattr__(self, name, np.array(getattr(self, name), dtype=float))
        k = self.knots_V.size
        if self.knots_V.ndim != 1 or k < 2 or not np.all(np.diff(self.knots_V) > 0):
            raise ValueError("측정 전압은 2개 이상이고 오름차순이어야 합니다.")
        if self.coefficients_A.ndim != 2 or self.coefficients_A.shape[0] != k:
            raise ValueError("계수는 (전압 수, 차수+1) 배열이어야 합니다.")
        if self.measured_range_A.shape != (k, 2):
            raise ValueError("측정 범위는 (전압 수, 2) 배열이어야 합니다.")
        if not all(np.isfinite(a).all() for a in
                   (self.knots_V, self.coefficients_A, self.measured_range_A)):
            raise ValueError("계수 파일에 유한하지 않은 값이 있습니다.")
        if np.any(self.measured_range_A[:, 0] > self.measured_range_A[:, 1]):
            raise ValueError("측정 범위의 최솟값이 최댓값보다 큽니다.")

    @cached_property
    def coefficients_uA(self):
        """I와 ΔI를 모두 μA로 쓸 때의 계수. c_k[μA] = c_k[A] * 1e6**(1-k)."""
        k = np.arange(self.coefficients_A.shape[1])
        return self.coefficients_A * UA_PER_A ** (1.0 - k)

    @cached_property
    def measured_range_uA(self):
        return self.measured_range_A * UA_PER_A


def load_params(path=None):
    """계수 JSON을 읽는다. 파일이 없거나 단위가 A가 아니면 오류를 낸다."""
    path = DEFAULT_PARAMS_PATH if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"MPBTFT 계수 파일이 없습니다: {path}\n"
            "이 파일은 비공개 자료라 GitHub 저장소에 들어 있지 않습니다. "
            "교수님 Excel에서 만든 JSON을 이 위치에 직접 두어야 합니다."
        )
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    try:
        units = (raw["units"]["current"], raw["units"]["delta_current"])
        models = sorted(raw["models"], key=lambda m: m["voltage_V"])
        knots = [m["voltage_V"] for m in models]
        coefficients = [m["coefficients"] for m in models]
        ranges = [m["measured_I_prev_range"] for m in models]
    except KeyError as e:
        raise ValueError(f"계수 파일에 {e} 항목이 없습니다: {path}") from e
    if units != ("A", "A"):
        raise ValueError(f"계수 파일의 전류 단위는 A여야 합니다. 현재 값: {units}")
    width = max(len(c) for c in coefficients)
    return DeltaIParams(
        knots_V=knots,
        coefficients_A=[c + [0.0] * (width - len(c)) for c in coefficients],
        measured_range_A=ranges,
    )
