"""6단계 전반부 테스트. 가짜 계수와 가짜 가속도만 쓰므로 비공개 파일이 필요 없다."""
import numpy as np
import pytest

from analog_rc.data import PVSWindows, split_by_drive
from analog_rc.device import MPBTFT
from analog_rc.experiments import compare_conditions as cc
from analog_rc.experiments import condition_states as cs
from analog_rc.mask import VoltageEncoder, make_mask
from analog_rc.params import DeltaIParams
from analog_rc.readout import Standardizer, evaluate, fit_ridge, one_hot, predict
from analog_rc.reservoir import Reservoir

I0 = 0.5
# test_reservoir.py와 같은 가짜 계수. 4 V 근처에 오래 머물면 발산한다.
FAKE_UA = np.array([[0.2, -0.5, 0.0], [1.0, -0.5, 0.0], [2.0, -0.5, 0.0],
                    [3.0, -0.4, 0.0], [4.0, -0.5, 0.1]])


@pytest.fixture(scope="module")
def device():
    return MPBTFT(DeltaIParams([2.0, 2.5, 3.0, 3.5, 4.0], FAKE_UA * 1e6 ** (np.arange(3) - 1.0),
                               np.array([[0.0, 4.0]] * 5) * 1e-6))


@pytest.fixture(scope="module")
def windows():
    """주행 9개, 창 45개. 창 12의 X축은 큰 전압이 이어져 일부 소자가 발산한다."""
    rng = np.random.default_rng(0)
    acc = rng.normal(0.0, 1.0, (45, 100, 3))
    acc[12, 40:45, 0] = -30.0
    acc[30, 7, 1] = 20.0
    return PVSWindows(acc, rng.integers(0, 3, 45), np.repeat(np.arange(1, 10), 5),
                      np.tile(np.arange(5), 9))


@pytest.fixture(scope="module")
def library(windows, device, tmp_path_factory):
    folder = tmp_path_factory.mktemp("library")
    for family, levels in cs.FAMILIES.items():
        for k, encoder in enumerate(cs.library_encoders(windows, levels)):
            cs.save_atomic(folder / f"{family}_{k}.npz", z_min=encoder.z_min, z_max=encoder.z_max,
                           **cs.compute_arrays(windows.acc, encoder, family, device, I0))
    return cs.StateLibrary(windows, folder)


# --- 상태 ---

@pytest.mark.parametrize("condition", ["A", "C"])
@pytest.mark.parametrize("seed, drive", [(0, 1), (3, 3), (7, 7)])
def test_reused_states_equal_direct_calculation(windows, library, device, condition, seed, drive):
    mask = make_mask(seed, levels=cs.LEVELS[condition])
    encoder = VoltageEncoder.fit(split_by_drive(windows, drive)[0].acc, mask)
    direct = Reservoir(encoder, device, I0).run(windows.acc).mean
    np.testing.assert_array_equal(library.states(condition, seed, drive), direct)
    if condition == "A":
        assert np.isnan(direct).any()
        np.testing.assert_array_equal(library.states("D", seed, drive), direct[:, 3::4])


def test_memoryless_states_equal_one_pulse_at_a_time(windows, library, device):
    encoder = library.encoder("B", 2, 4)
    X = library.states("B", 2, 4)
    V = encoder.transform(windows.acc[3]).V  # (400, 3, 10)
    for a, n in np.ndindex(3, 10):
        I = np.array([device.step(v, I0).I_next for v in V[:, a, n]]).reshape(100, 4)
        np.testing.assert_allclose(X[3, (a * 10 + n) * 4:(a * 10 + n) * 4 + 4], I.mean(axis=0),
                                   rtol=1e-13)
    assert np.unique(X, axis=1).shape[1] == 6  # 축마다 마스크 값이 두 가지뿐이다


def test_memoryless_current_moves_with_its_slot(windows, library, device):
    V = library.encoder("B", 0, 1).transform(windows.acc[:2]).V
    order = np.random.default_rng(1).permutation(400)
    np.testing.assert_array_equal(device.step(V[:, order], I0).I_next,
                                  device.step(V, I0).I_next[:, order])
    with_memory = device.run(np.moveaxis(V, 1, 0), I0).I
    assert (device.run(np.moveaxis(V[:, order], 1, 0), I0).I != with_memory[order]).any()


def test_masks_of_A_and_C_correspond():
    assert cc.check_masks()


def test_missing_voltage_range_is_error(windows, library):
    changed = windows._replace(acc=windows.acc * 1.5)
    with pytest.raises(ValueError, match="완전히 같은"):
        cs.StateLibrary(changed, library.directory).states("A", 0, 1)


def test_unfinished_or_different_file_is_not_reused(tmp_path):
    path, settings = tmp_path / "x.npz", {"z_min": np.arange(3.0)}
    assert not cs.is_current(path, settings)
    cs.save_atomic(path, mean=np.ones(2), **settings)
    assert cs.is_current(path, settings) and list(tmp_path.iterdir()) == [path]
    assert not cs.is_current(path, {"z_min": np.arange(3.0) + 1e-12})


# --- alpha 선택 ---

@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    label, drive = rng.integers(0, 3, 360), np.repeat(np.arange(1, 10), 40)
    X = rng.normal(size=(360, 8)) + 0.7 * label[:, None] * rng.normal(size=8)
    X[[3, 100, 355]] = np.nan
    return X, label, drive


def test_tie_picks_larger_alpha():
    assert cc.pick_alpha([5, 7, 7, 6, 7]) == 4
    assert cc.pick_alpha([9, 7, 7, 6, 7]) == 0


def test_inner_validation_equals_explicit_loop(data):
    X, label, drive = data
    found = cc.inner_validation(X, label, drive, 4)
    assert found["drives"] == [1, 2, 3, 5, 6, 7, 8, 9] and found["n_windows"] == 320
    ok = np.isfinite(X).all(axis=1)
    for i, alpha in enumerate(cc.ALPHAS):
        correct = 0
        for v in found["drives"]:
            train = ok & (drive != 4) & (drive != v)
            s = Standardizer.fit(X[train])
            r = fit_ridge(s.transform(X[train]), one_hot(label[train]), alpha)
            correct += (predict(r.scores(s.transform(X[drive == v]))) == label[drive == v]).sum()
        assert found["correct"][i] == correct


def test_selection_ignores_test_drive(data):
    X, label, drive = (x.copy() for x in data)
    before = cc.inner_validation(X, label, drive, 9)
    X[drive == 9], label[drive == 9] = 1e5, 0
    assert cc.inner_validation(X, label, drive, 9) == before
    label[drive == 2] = 0  # 훈련 주행을 바꾸면 달라져야 한다
    assert cc.inner_validation(X, label, drive, 9) != before


# --- 평가와 요약 ---

def test_fold_and_summary(data):
    X, label, drive = data
    folds, scores = zip(*(cc.evaluate_fold(X, label, drive, d) for d in range(1, 10)))
    for f in folds:
        assert f["n_features"] == f["n_unique_features"] == 8
        for r in cc.READOUTS:
            assert np.sum(f["readouts"][r]["confusion"]) == 40
    m = cc.combine(folds, ["ridge_1"] * 9)
    prediction = np.concatenate([predict(s["ridge_1"]) for s in scores])
    expected = evaluate(label, prediction)
    assert m["n_diverged"] == 3 and {k: m[k] for k in expected} == expected
    noisy = [f["readouts"]["ridge_1"]["noisy_correct"][0] for f in folds]
    assert m["noise_0.01"] == pytest.approx(np.sum(noisy) / 10 / 360)

    names = cc.selected_names(folds, "select_accuracy")
    assert names == [cc.RIDGES[cc.pick_alpha(f["inner_validation"]["correct"])] for f in folds]
    raw = {"seed": None, "conditions": {k: folds for k in cc.RAW_MODELS}}
    results = [{"seed": s, "conditions": {c: folds for c in cc.CONDITIONS}} for s in (0, 1)]
    summary, _ = cc.summarize(results, raw)
    d = summary["differences"]["A-B"]["pinv"]["accuracy"]
    assert d["mean"] == d["std"] == 0 and d["n_seeds_A_higher"] == 0 and d["n_seeds"] == 2
    assert sum(summary["conditions"]["A"]["alpha_selection"]["select_noise"].values()) == 18
    assert summary["conditions"]["raw300"]["readouts"]["pinv"]["accuracy"]["std"] is None
