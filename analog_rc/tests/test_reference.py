"""1단계 완료 기준 테스트.

계수, 실측값, 목표값은 비공개이므로 private/의 JSON에서 읽는다. 파일이 없으면
이 파일의 테스트를 건너뛴다.
"""
import json

import numpy as np
import pytest

from analog_rc.device import MPBTFT
from analog_rc.params import DEFAULT_PARAMS_PATH, PRIVATE_DIR, UA_PER_A

REFERENCE_PATH = PRIVATE_DIR / "mpbtft_reference.json"
pytestmark = pytest.mark.skipif(
    not (DEFAULT_PARAMS_PATH.is_file() and REFERENCE_PATH.is_file()),
    reason="비공개 계수 또는 기준 JSON이 없음",
)


@pytest.fixture(scope="module")
def device():
    return MPBTFT()


@pytest.fixture(scope="module")
def ref():
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


def assert_digits(actual, expected, decimals):
    """표시한 자릿수까지 같은지 확인한다."""
    assert abs(actual - expected) <= 0.5 * 10.0 ** -decimals


def test_single_step(device, ref):
    c = ref["single_step"]
    result = device.step(c["V"], c["I_prev"])
    assert_digits(result.I_next, c["expected"], c["decimals"])
    assert not result.out_of_range  # 측정 범위의 끝점은 범위 안이다


@pytest.mark.parametrize("n", [0, 1])
def test_sequence_final_current(device, ref, n):
    c = ref["sequences"][n]
    assert_digits(device.run(c["V"], c["I0"]).I[-1], c["expected_final"], c["decimals"])


def test_negative_then_divergence(device, ref):
    c = ref["divergence"]
    result = device.run(c["V"], c["I0"])
    for slot, expected in c["expected_at"].items():
        assert_digits(result.I[int(slot)], expected, c["decimals"])
    assert np.flatnonzero(result.I < 0)[0] == c["first_negative_slot"]
    assert result.diverged and result.diverged_slot == c["diverged_slot"]
    before = device.run(c["V"][:c["diverged_slot"]], c["I0"])
    assert before.negative_count == 1 and not before.diverged


def test_measured_sequences_rmse(device, ref):
    c, sequences = ref["rmse"], ref["measured_sequences"]
    V = np.array([s["V"] for s in sequences]).T
    I = np.array([s["I_A"] for s in sequences]).T * UA_PER_A
    assert len(sequences) == c["n_sequences"] and V.size == c["n_transitions"]
    one_step = device.step(V, I[:-1]).I_next
    recursive = device.run(V, I[0]).I
    for predicted, key in ((one_step, "one_step"), (recursive, "recursive")):
        assert_digits(np.sqrt(np.mean((predicted - I[1:]) ** 2)), c[key], c["decimals"])


def test_array_equals_one_by_one(device):
    rng = np.random.default_rng(1)
    V, I0 = rng.uniform(2.0, 4.0, (60, 30)), rng.uniform(0.0, 5.0, 30)
    batch = device.run(V, I0)
    for d in range(30):
        one = device.run(V[:, d], I0[d])
        np.testing.assert_array_equal(batch.I[:, d], one.I)
        for name in ("out_of_range_count", "negative_count", "diverged", "diverged_slot"):
            assert getattr(batch, name)[d] == getattr(one, name)
