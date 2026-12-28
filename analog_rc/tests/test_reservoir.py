"""reservoir.py 테스트. 가짜 계수와 가짜 가속도만 쓰므로 비공개 파일이 필요 없다."""
import numpy as np
import pytest

from analog_rc.data import PVSWindows
from analog_rc.device import MPBTFT
from analog_rc.experiments.collect_states import (N_BINS, axis_mean, current_histogram,
                                                  histogram_percentiles)
from analog_rc.mask import VoltageEncoder, make_mask
from analog_rc.params import DeltaIParams
from analog_rc.reservoir import Reservoir, divergence_records, load_initial_current

I0 = 0.5
# μA 단위 가짜 계수(낮은 차수부터). 4 V 근처에 오래 머물면 발산하도록 만들었다.
FAKE_UA = np.array([[0.2, -0.5, 0.0], [1.0, -0.5, 0.0], [2.0, -0.5, 0.0],
                    [3.0, -0.4, 0.0], [4.0, -0.5, 0.1]])


@pytest.fixture(scope="module")
def device():
    return MPBTFT(DeltaIParams([2.0, 2.5, 3.0, 3.5, 4.0], FAKE_UA * 1e6 ** (np.arange(3) - 1.0),
                               np.array([[0.0, 4.0]] * 5) * 1e-6))


@pytest.fixture(scope="module")
def acc():
    x = np.random.default_rng(0).normal(0.0, 1.0, (7, 100, 3))
    x[2, 40:45, 0] = -30.0  # 창 2의 X축에 큰 전압을 이어서 넣어 일부 소자를 발산시킨다
    return x


@pytest.fixture(scope="module")
def reservoir(acc, device):
    return Reservoir(VoltageEncoder.fit(acc, make_mask()), device, I0)


@pytest.fixture(scope="module")
def result(reservoir, acc):
    result = reservoir.run(acc, return_states=True)
    diverged = result.diverged_slot >= 0
    assert diverged[2, 0].any() and diverged.sum() == diverged[2, 0].sum() < 10
    return result


def assert_same(a, b):
    for name in a._fields:
        if getattr(a, name) is not None and getattr(b, name) is not None:
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


# --- 완료 기준 1~4 ---

def test_batch_equals_one_device_at_a_time(reservoir, result, acc, device):
    """상태 순서(축 → 소자 → slot)도 함께 확인한다."""
    mask, z_min, z_max = reservoir.encoder.mask, reservoir.encoder.z_min, reservoir.encoder.z_max
    for w in range(len(acc)):
        for a in range(3):
            for n in range(10):
                z = [acc[w, s, a] * mask[a, n, k] for s in range(100) for k in range(4)]
                V = np.clip(2 + 2 * ((np.array(z) - z_min[a]) / (z_max[a] - z_min[a])), 2, 4)
                one = device.run(V, I0)
                first = (a * 10 + n) * 4
                np.testing.assert_array_equal(result.states[w, :, first:first + 4],
                                              one.I.reshape(100, 4))
                assert result.diverged_slot[w, a, n] == one.diverged_slot
                assert result.out_of_range_count[w, a, n] == one.out_of_range_count
                assert result.negative_count[w, a, n] == one.negative_count


def test_changing_one_device_leaves_others(reservoir, result, acc):
    a, n = 1, 3
    mask = reservoir.encoder.mask.copy()
    mask[a, n] = -4.0 - mask[a, n]  # -3과 -1을 맞바꾼다
    encoder = VoltageEncoder(mask, reservoir.encoder.z_min, reservoir.encoder.z_max)
    changed = Reservoir(encoder, reservoir.device, I0).run(acc, return_states=True).states
    mine = np.zeros(120, bool)
    mine[(a * 10 + n) * 4:(a * 10 + n) * 4 + 4] = True
    np.testing.assert_array_equal(changed[..., ~mine], result.states[..., ~mine])
    assert (changed[..., mine] != result.states[..., mine]).any(axis=(0, 1)).all()


def test_sample_order_matters(reservoir, result, acc):
    reversed_mean = reservoir.run(acc[:1, ::-1]).mean
    assert (reversed_mean != result.mean[:1]).all()


@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_window_alone_equals_with_others(reservoir, result, acc, batch_size):
    assert_same(reservoir.run(acc, batch_size, return_states=True), result)
    order = np.array([4, 2, 0, 6, 1, 3, 5])  # 앞에 온 창의 상태가 남지 않는다
    np.testing.assert_array_equal(reservoir.run(acc[order], batch_size).mean, result.mean[order])


# --- 출력 ---

def test_shapes_and_default_has_no_states(reservoir, result, acc):
    assert result.states.shape == (7, 100, 120) and result.mean.shape == (7, 120)
    default = reservoir.run(acc)
    assert default.states is None
    assert_same(default, result)


def test_other_mask_sizes(acc, device):
    encoder = VoltageEncoder.fit(acc, make_mask(0, 8, 3))
    assert Reservoir(encoder, device, I0).run(acc, return_states=True).states.shape == (7, 100, 72)


def test_mean_is_sample_average(result):
    ok = np.repeat((result.diverged_slot < 0).reshape(7, 30), 4, axis=1)
    np.testing.assert_array_equal(np.isnan(result.mean), ~ok)
    np.testing.assert_allclose(result.mean[ok], result.states.mean(axis=1)[ok], rtol=1e-12)


def test_bad_input_is_error(reservoir, acc):
    with pytest.raises(ValueError, match="창, 샘플, 3"):
        reservoir.run(acc[0])
    with pytest.raises(ValueError, match="batch_size"):
        reservoir.run(acc, 0)


def test_missing_reference_explains_reason(tmp_path):
    with pytest.raises(FileNotFoundError, match="비공개"):
        load_initial_current(tmp_path / "none.json")


# --- 발산 ---

def test_only_diverged_device_becomes_nan(result):
    states = result.states.reshape(7, 100, 3, 10, 4).transpose(0, 2, 3, 1, 4).reshape(7, 3, 10, 400)
    for idx in np.ndindex(7, 3, 10):
        slot = result.diverged_slot[idx]
        if slot < 0:
            assert np.isfinite(states[idx]).all() and result.update_count[idx] == 400
        else:
            assert np.isfinite(states[idx][:slot]).all() and np.isnan(states[idx][slot + 1:]).all()
            assert abs(states[idx][slot]) > 50  # 발산한 값은 고치지 않는다
            assert result.update_count[idx] == slot + 1


def test_divergence_in_last_sample_marks_all_four_states(reservoir, acc):
    late = acc[:1].copy()
    late[0, 98:, 0] = -30.0
    found = reservoir.run(late)
    last = found.diverged_slot[0, 0]
    assert (last >= 396).any()
    np.testing.assert_array_equal(np.isnan(found.mean[0, :40].reshape(10, 4)),
                                  np.repeat((last >= 0)[:, None], 4, axis=1))


def test_divergence_records(result, acc):
    windows = PVSWindows(acc, np.array([0, 1, 2, 0, 1, 2, 0]), np.array([1, 1, 5, 5, 5, 6, 6]),
                         np.array([3, 4, 70, 71, 75, 0, 2]))
    records = divergence_records(windows, result.diverged_slot)
    assert [r.device for r in records] == np.flatnonzero(result.diverged_slot[2, 0] >= 0).tolist()
    for r in records:
        assert r[:4] == (5, 70, 2, 0) and r.slot == result.diverged_slot[2, 0, r.device]
    with pytest.raises(ValueError, match="길이"):
        divergence_records(windows, result.diverged_slot[1:])


# --- 요약 ---

def test_summary_excludes_diverged_devices(result):
    counts = current_histogram(result)
    assert counts.shape == (3, N_BINS)
    p, mean = histogram_percentiles(counts), axis_mean(result)
    states = result.states.reshape(7, 100, 3, 10, 4)
    for a in range(3):
        I = np.moveaxis(states[:, :, a], 2, 1)[result.diverged_slot[:, a] < 0]
        assert counts[a].sum() == I.size
        np.testing.assert_allclose(p[a], np.percentile(I, [1, 50, 99]), atol=0.01)
        assert mean[a] == pytest.approx(I.mean(), rel=1e-12)
