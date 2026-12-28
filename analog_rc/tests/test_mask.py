"""mask.py 테스트. 가짜 데이터만 쓰므로 PVS ZIP과 비공개 계수가 필요 없다."""
import numpy as np
import pytest

from analog_rc.data import PVSWindows, split_by_drive
from analog_rc.mask import VoltageEncoder, apply_mask, make_mask


def fake_acc(n_windows=6, seed=0):
    return np.random.default_rng(seed).normal([0.0, 0.5, 9.8], [2.0, 3.0, 4.0],
                                              (n_windows, 100, 3))


# --- 마스크 ---

def test_mask_shape_and_values():
    mask = make_mask()
    assert mask.shape == (3, 10, 4)
    assert set(np.unique(mask)) == {-3.0, -1.0}


def test_same_seed_same_mask_and_default_is_zero():
    np.testing.assert_array_equal(make_mask(5), make_mask(5))
    np.testing.assert_array_equal(make_mask(), make_mask(0))


def test_different_seeds_give_different_masks():
    assert len({make_mask(seed).tobytes() for seed in range(100)}) == 100


@pytest.mark.parametrize("n, m", [(10, 4), (16, 4), (8, 3), (1, 1)])
def test_no_duplicate_pattern_within_axis(n, m):
    for seed in range(50):
        for axis in make_mask(seed, n, m):
            assert axis.shape == (n, m) and len(np.unique(axis, axis=0)) == n


def test_too_few_patterns_error_explains_why():
    with pytest.raises(ValueError, match=r"길이 3.*8개뿐.*소자 10개"):
        make_mask(length=3)


@pytest.mark.parametrize("n, m", [(0, 4), (10, 0)])
def test_nonpositive_size_is_error(n, m):
    with pytest.raises(ValueError, match="1 이상"):
        make_mask(0, n, m)


@pytest.mark.parametrize("n, m", [(10, 4), (16, 4), (8, 3), (20, 6)])
def test_default_levels_equal_original_formula(n, m):
    # levels 인자가 없던 때의 계산. 기본값의 시드별 결과가 바뀌면 이전 실험과 비교할 수 없다.
    for seed in range(100):
        rng = np.random.default_rng(seed)
        patterns = np.stack([rng.permutation(2 ** m)[:n] for _ in range(3)])
        old = np.array([-3.0, -1.0])[(patterns[..., None] >> np.arange(m)) & 1]
        np.testing.assert_array_equal(make_mask(seed, n, m), old)
        np.testing.assert_array_equal(make_mask(seed, n, m, levels=(-3, -1)), old)


def test_levels_only_replace_the_values():
    base = make_mask(4)
    np.testing.assert_array_equal(make_mask(4, levels=(-1, 1)), np.where(base == -3, -1.0, 1.0))


def test_three_levels_have_no_duplicates():
    mask = make_mask(0, 27, 3, levels=(-3, -2, -1))
    assert set(np.unique(mask)) == {-3.0, -2.0, -1.0}
    for axis in mask:
        assert len(np.unique(axis, axis=0)) == 27


@pytest.mark.parametrize("levels", [(-1,), (), (-1, -1), (-1, np.nan), -1, [[-3, -1]]])
def test_bad_levels_are_error(levels):
    with pytest.raises(ValueError, match="levels"):
        make_mask(levels=levels)


def test_global_random_state_is_untouched():
    np.random.seed(123)
    expected = np.random.random(5)
    np.random.seed(123)
    make_mask(7)
    np.testing.assert_array_equal(np.random.random(5), expected)


# --- 곱하기 ---

def test_sample_then_slot_order():
    mask = np.tile([-3.0, -1.0, -3.0, -1.0], (3, 1, 1))
    z = apply_mask(np.array([[9.8] * 3, [12.0] * 3]), mask)
    assert z.shape == (8, 3, 1)
    expected = [-29.4, -9.8, -29.4, -9.8, -36, -12, -36, -12]
    for axis in range(3):
        np.testing.assert_allclose(z[:, axis, 0], expected, rtol=1e-14)


def test_every_element_uses_its_own_axis_device_and_slot():
    acc, mask = fake_acc(2), make_mask(1)
    z = apply_mask(acc, mask)
    assert z.shape == (2, 400, 3, 10)
    for w, s, k, a, n in np.random.default_rng(0).integers(0, (2, 100, 4, 3, 10), (300, 5)):
        assert z[w, 4 * s + k, a, n] == acc[w, s, a] * mask[a, n, k]


# --- 전압 변환 ---

def test_fit_equals_min_max_of_expanded_values():
    acc, mask = fake_acc(), make_mask()
    encoder, z = VoltageEncoder.fit(acc, mask), apply_mask(acc, mask)
    np.testing.assert_array_equal(encoder.z_min, z.min(axis=(0, 1, 3)))
    np.testing.assert_array_equal(encoder.z_max, z.max(axis=(0, 1, 3)))


def test_voltage_formula_and_training_is_not_clipped():
    acc, mask = fake_acc(), make_mask()
    encoder, z = VoltageEncoder.fit(acc, mask), apply_mask(acc, mask)
    result = encoder.transform(acc)
    lo, hi = encoder.z_min[:, None], encoder.z_max[:, None]
    np.testing.assert_allclose(result.V, 2 + 2 * (z - lo) / (hi - lo), rtol=1e-14)
    assert result.clipped_count.tolist() == [0, 0, 0]
    assert result.value_count == 6 * 400 * 10
    np.testing.assert_array_equal(result.V.min(axis=(0, 1, 3)), 2.0)
    np.testing.assert_array_equal(result.V.max(axis=(0, 1, 3)), 4.0)


def test_clipping_is_counted_per_axis():
    mask = np.tile([-3.0, -1.0], (3, 1, 1))
    train = np.array([[-1.0] * 3, [1.0] * 3])  # 모든 축에서 z는 -3~3
    encoder = VoltageEncoder.fit(train, mask)
    # X: -6(잘림), -2 / Y: 12(잘림), 4(잘림) / Z: 경계값 3과 1은 자르지 않는다
    result = encoder.transform(np.array([[2.0, -4.0, -1.0]]))
    assert result.clipped_count.tolist() == [1, 2, 0] and result.value_count == 2
    assert result.V[0, :, 0].tolist() == [2.0, 4.0, 4.0]
    assert result.V[1, 1, 0] == 4.0


def test_voltage_never_leaves_range_by_rounding():
    rng = np.random.default_rng(3)
    for seed in range(300):
        acc = rng.normal(rng.normal(0, 10, 3), rng.lognormal(0, 3, 3), (20, 3))
        result = VoltageEncoder.fit(acc, make_mask(seed)).transform(acc)
        assert result.V.min() >= 2.0 and result.V.max() <= 4.0
        assert not result.clipped_count.any()


@pytest.mark.parametrize("batch_size", [1, 4, 100])
def test_batches_equal_whole(batch_size):
    acc = fake_acc()
    encoder = VoltageEncoder.fit(acc[:3] * 0.5, make_mask())
    whole, parts = encoder.transform(acc), list(encoder.iter_batches(acc, batch_size))
    np.testing.assert_array_equal(np.concatenate([p.V for p in parts]), whole.V)
    np.testing.assert_array_equal(sum(p.clipped_count for p in parts), whole.clipped_count)
    assert sum(p.value_count for p in parts) == whole.value_count
    assert whole.clipped_count.any()


def test_test_drive_does_not_change_the_scale():
    acc, drive = fake_acc(), np.repeat([1, 2, 3], 2)
    changed = acc.copy()
    changed[drive == 1] *= 1000
    encoders = []
    for values in (acc, changed):
        windows = PVSWindows(values, np.zeros(6, int), drive, np.arange(6))
        encoders.append(VoltageEncoder.fit(split_by_drive(windows, 1)[0].acc, make_mask()))
    np.testing.assert_array_equal(encoders[0].z_min, encoders[1].z_min)
    np.testing.assert_array_equal(encoders[0].z_max, encoders[1].z_max)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_acceleration_is_error(bad):
    acc = fake_acc()
    encoder = VoltageEncoder.fit(acc, make_mask())
    acc[0, 0, 0] = bad
    with pytest.raises(ValueError, match="유한"):
        encoder.transform(acc)
    with pytest.raises(ValueError, match="유한"):
        VoltageEncoder.fit(acc, make_mask())


def test_constant_training_axis_is_error():
    with pytest.raises(ValueError, match="한 값뿐"):
        VoltageEncoder.fit(np.zeros((5, 3)), make_mask())


def test_wrong_acceleration_shape_is_error():
    with pytest.raises(ValueError, match="샘플, 3"):
        apply_mask(np.zeros((3, 100)), make_mask())
