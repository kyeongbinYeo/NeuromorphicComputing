"""device.py 테스트. 계수는 모두 임의로 만든 가짜 값이며 private 파일이 필요 없다."""
import numpy as np
import pytest

from analog_rc.device import DIVERGENCE_LIMIT_UA, MPBTFT, _is_diverged
from analog_rc.params import DeltaIParams

KNOTS = [2.0, 2.5, 3.0, 3.5, 4.0]
# μA 단위 가짜 계수(낮은 차수부터). 2.5 V 식은 큰 전류에서 발산하도록 만들었다.
FAKE_UA = np.array([
    [0.0, -0.5, 0.0],
    [1.0, 0.0, 1.0],
    [2.0, -0.5, 0.0],
    [4.0, -0.5, 0.0],
    [8.0, -0.5, 0.0],
])
FAKE_RANGE_UA = np.array([[1.0, 3.0], [0.0, 5.0], [2.0, 8.0], [0.0, 6.0], [0.0, 4.0]])


@pytest.fixture
def device():
    return MPBTFT(DeltaIParams(
        knots_V=KNOTS,
        coefficients_A=FAKE_UA * 1e6 ** (np.arange(3) - 1.0),
        measured_range_A=FAKE_RANGE_UA * 1e-6,
    ))


def fake_delta(k, i):
    c = FAKE_UA[k]
    return c[0] + c[1] * i + c[2] * i ** 2


# --- 보간 ---

@pytest.mark.parametrize("k", range(5))
def test_knot_equals_its_own_polynomial(device, k):
    i = np.array([0.5, 2.0, 6.0])
    # 이웃 식이 섞이지 않는지 보려고, 모델이 쓰는 계수로 직접 계산한 값과 완전히 같은지 확인
    c = device.params.coefficients_uA[k]
    np.testing.assert_array_equal(device.step(KNOTS[k], i).I_next, i + ((c[2] * i + c[1]) * i + c[0]))
    np.testing.assert_allclose(device.step(KNOTS[k], i).I_next, i + fake_delta(k, i))


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("r", [0.1, 0.5, 0.8])
def test_interpolates_between_adjacent_knots(device, k, r):
    V, i = KNOTS[k] + 0.5 * r, 1.5
    expected = i + (1 - r) * fake_delta(k, i) + r * fake_delta(k + 1, i)
    assert device.step(V, i).I_next == pytest.approx(expected, rel=1e-12)


def test_continuous_at_knots(device):
    for V in KNOTS[1:-1]:
        near = device.step([V - 1e-9, V, V + 1e-9], 1.5).I_next
        assert np.ptp(near) < 1e-6


# --- 오류 처리 ---

@pytest.mark.parametrize("V", [1.999, 4.001, np.nan, np.inf, -np.inf, [3.0, np.nan], [3.0, 4.5]])
def test_bad_voltage_raises(device, V):
    with pytest.raises(ValueError, match="전압"):
        device.step(V, 1.0)
    with pytest.raises(ValueError, match="전압"):
        device.run(np.atleast_1d(V), 1.0)


@pytest.mark.parametrize("I0", [np.nan, np.inf, DIVERGENCE_LIMIT_UA + 1])
def test_bad_initial_current_raises(device, I0):
    with pytest.raises(ValueError, match="초기 전류"):
        device.run([3.0], I0)


# --- 측정 범위 밖, 음수 ---

@pytest.mark.parametrize("V, inside, outside", [
    (2.0, [1.0, 3.0], [0.8, 3.1]),   # 측정 전압: 그 전압의 범위만
    (2.5, [0.0, 5.0], [-0.1, 5.1]),
    (2.75, [2.0, 5.0], [1.9, 5.1]),  # 사이: 두 범위의 공통 부분
    (3.75, [0.0, 4.0], [-0.1, 4.1]),
])
def test_out_of_range_definition(device, V, inside, outside):
    assert not device.step(V, inside).out_of_range.any()
    assert device.step(V, outside).out_of_range.all()


def test_negative_current_is_kept_and_counted(device):
    result = device.run([2.0, 2.0, 3.0], -1.0)
    np.testing.assert_allclose(result.I, [-0.5, -0.25, 1.875])
    assert result.negative_count == 2
    assert result.out_of_range_count == 3
    assert not result.diverged and result.diverged_slot == -1


# --- 발산 ---

def test_only_diverged_device_stops(device):
    V = np.array([[2.5, 3.0]] * 6)
    result = device.run(V, 5.0)
    # 소자 0: 5 → 31 → 993(발산) → 정지
    np.testing.assert_allclose(result.I[:2, 0], [31.0, 993.0])
    assert np.isnan(result.I[2:, 0]).all()
    np.testing.assert_array_equal(result.diverged, [True, False])
    np.testing.assert_array_equal(result.diverged_slot, [1, -1])
    assert result.diverged_count == 1
    assert result.out_of_range_count[0] == 1  # 정지한 뒤에는 세지 않는다
    np.testing.assert_array_equal(result.I[:, 1], device.run(V[:, 1], 5.0).I)
    assert np.isfinite(result.I[:, 1]).all()


def test_divergence_limit_is_exclusive(device):
    x = np.array([50.0, -50.0, 50.001, -50.001, np.nan, np.inf])
    np.testing.assert_array_equal(_is_diverged(x), [False, False, True, True, True, True])


def test_step_does_not_resume_diverged_current(device):
    result = device.step(3.0, [100.0, np.nan, 1.0])
    assert np.isnan(result.I_next[:2]).all()
    np.testing.assert_array_equal(result.diverged, [True, True, False])
    assert not result.out_of_range[:2].any()


# --- 배열 계산과 상태 ---

def test_array_equals_one_by_one(device):
    rng = np.random.default_rng(0)
    V = rng.uniform(2.0, 4.0, (40, 6, 5))
    V[::4] = rng.choice(KNOTS, (10, 6, 5))
    V[:, :3] = np.maximum(V[:, :3], 3.0)  # 앞의 15개는 발산하는 2.5 V 식을 쓰지 않는다
    I0 = rng.uniform(0.0, 5.0, (6, 5))
    batch = device.run(V, I0)
    assert 0 < batch.diverged_count < 30  # 발산한 소자와 아닌 소자가 섞인 경우
    for idx in np.ndindex(6, 5):
        one = device.run(V[(slice(None),) + idx], I0[idx])
        np.testing.assert_array_equal(batch.I[(slice(None),) + idx], one.I)
        for name in ("out_of_range_count", "negative_count", "diverged", "diverged_slot"):
            assert getattr(batch, name)[idx] == getattr(one, name)


def test_run_equals_repeated_steps(device):
    V, current = [3.0, 4.0, 3.2, 2.0], 1.0
    result = device.run(V, current)
    for t, v in enumerate(V):
        current = device.step(v, current).I_next
        assert result.I[t] == current


def test_order_matters_and_devices_are_independent(device):
    assert device.run([3.0, 4.0], 1.0).I[-1] != device.run([4.0, 3.0], 1.0).I[-1]
    V = np.full((5, 3), 3.0)
    base = device.run(V, 1.0).I
    V[:, 1] = 4.0
    changed = device.run(V, 1.0).I
    np.testing.assert_array_equal(base[:, [0, 2]], changed[:, [0, 2]])
    assert (base[:, 1] != changed[:, 1]).all()


def test_shapes_and_inputs_unchanged(device):
    assert device.run([3.0, 3.0], np.ones((2, 3))).I.shape == (2, 2, 3)
    assert device.run(np.full((2, 3), 3.0), 1.0).I.shape == (2, 3)
    assert np.ndim(device.step(3.0, 1.0).I_next) == 0
    V, I0 = np.full((3, 2), 3.0), np.array([1.0, 2.0])
    V0, I00 = V.copy(), I0.copy()
    device.run(V, I0)
    np.testing.assert_array_equal(V, V0)
    np.testing.assert_array_equal(I0, I00)
