"""6단계 후반부 테스트. 가짜 계수와 가짜 가속도만 쓰므로 비공개 파일이 필요 없다."""
import csv

import numpy as np
import pytest

from analog_rc.data import PVSWindows, split_by_drive
from analog_rc.experiments import compare_conditions as cc
from analog_rc.experiments import compare_extensions as ce
from analog_rc.experiments import condition_states as cs
from analog_rc.experiments import extension_states as es
from analog_rc.mask import VoltageEncoder, make_mask
from analog_rc.readout import Standardizer, fit_pinv, one_hot, predict
from analog_rc.reservoir import Reservoir
from analog_rc.tests.test_compare_conditions import I0, data, device  # noqa: F401 (fixture)


@pytest.fixture(scope="module")
def windows():
    """주행 9개, 창 45개. 주행마다 창 번호 2가 빠져 있고, 두 번째 창에서 일부 소자가 발산한다."""
    rng = np.random.default_rng(0)
    acc = rng.normal(0.0, 1.0, (45, 100, 3))
    acc[11, 40:45, 0] = -30.0
    acc[30, 7, 1] = 20.0
    return PVSWindows(acc, rng.integers(0, 3, 45), np.repeat(np.arange(1, 10), 5),
                      np.tile([0, 1, 3, 4, 5], 9))


@pytest.fixture(scope="module")
def library(windows, device, tmp_path_factory):  # noqa: F811
    folder = tmp_path_factory.mktemp("library")
    for (reset, length), units in es.STATE_UNITS.items():
        for family, levels in es.FAMILIES.items():
            for k, e in enumerate(es.library_encoders(windows, levels, length, units)):
                cs.save_atomic(folder / f"{reset}_M{length}_{family}_{k}.npz", z_min=e.z_min,
                               z_max=e.z_max, **es.compute_arrays(windows, e, reset, device, I0))
    return es.StateLibrary(windows, folder)


# --- 조건 ---

def test_patterns_follow_make_mask_numbering():
    np.testing.assert_array_equal(es.all_patterns((-3.0, -1.0), 4), cs.all_patterns((-3.0, -1.0)))
    for length, n in ((3, 8), (4, 16)):  # 모든 패턴을 쓰면 시드는 순서만 바꾼다
        for seed in (0, 5):
            mask = make_mask(seed, n, length)
            for a in range(3):
                assert set(map(tuple, mask[a])) == set(map(tuple, es.all_patterns((-3.0, -1.0), length)[a]))


def test_smaller_masks_are_first_devices():
    assert ce.check_masks() == {"N5": True, "N8": True}


def test_fetft_counts():
    assert {c: ce.fetft_count(c) for c in ("N5", "N8", "base", "N16", "M3N8")} == {
        "N5": 360, "N8": 576, "base": 720, "N16": 1152, "M3N8": 432}


def test_groups():
    drive = np.arange(1, 10)
    assert es.group_labels(drive, "drive").tolist() == drive.tolist()
    assert es.group_labels(drive, "vehicle").tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert es.group_labels(drive, "environment").tolist() == [1, 2, 3] * 3
    with pytest.raises(ValueError):
        es.group_labels(np.array([1, 10]), "vehicle")


# --- 상태 ---

@pytest.mark.parametrize("condition", list(es.CONDITIONS))
@pytest.mark.parametrize("family", list(es.FAMILIES))
def test_reused_states_equal_direct_calculation(windows, library, device, condition, family):  # noqa: F811
    c = es.CONDITIONS[condition]
    for seed, group in ((0, 1), (4, 3)):
        mask = make_mask(seed, c.n_devices, c.length, es.FAMILIES[family])
        train = split_by_drive(windows, es.UNITS[c.unit][group])[0]
        encoder = VoltageEncoder.fit(train.acc, mask)
        if c.reset == "window":
            direct = Reservoir(encoder, device, I0).run(windows.acc).mean
        elif c.reset == "sample":
            direct = es.run_sample_reset(windows.acc, encoder, device, I0)[0]
        else:
            direct = es.run_carry(windows, encoder, device, I0)[0]
        np.testing.assert_array_equal(library.states(condition, family, seed, group), direct)


def test_sample_reset_equals_one_sample_at_a_time(windows, library, device):  # noqa: F811
    encoder = library.encoder("F2", "negative", 1, 2)
    acc = windows.acc[:3]
    mean, slot, states = es.run_sample_reset(acc, encoder, device, I0, return_states=True)
    V = encoder.transform(acc).V.reshape(3, 100, 4, 3, 10)
    for w, s in ((0, 0), (1, 57), (2, 99)):
        I = device.run(V[w, s], I0).I  # (4, 3, 10)
        np.testing.assert_array_equal(states[w, s], np.moveaxis(I, 0, -1).ravel())
    np.testing.assert_array_equal(mean, states.mean(axis=1))
    order = np.random.default_rng(2).permutation(100)
    again = es.run_sample_reset(acc[:, order], encoder, device, I0, return_states=True)[2]
    np.testing.assert_array_equal(again, states[:, order])
    # 상태는 샘플 안의 마스크 앞부분에만 달려 있다: 축마다 최대 2 + 4 + 8 + 10개
    assert np.unique(mean, axis=1).shape[1] <= 72


def test_carry_equals_window_by_window(windows, library, device):  # noqa: F811
    encoder = library.encoder("F3", "negative", 0, 1)
    mean, slot, start, last = es.run_carry(windows, encoder, device, I0)
    current = None
    for w in range(len(windows.drive)):
        linked = w > 0 and windows.drive[w] == windows.drive[w - 1] and (
            windows.window_index[w] == windows.window_index[w - 1] + 1)
        begin = np.full((3, 10), I0)
        if linked:
            begin = np.where(slot[w - 1] >= 0, I0, current)
        np.testing.assert_array_equal(start[w], begin)
        run = device.run(encoder.transform(windows.acc[w]).V, begin)
        current = run.I[-1]
        np.testing.assert_array_equal(last[w], current)
        np.testing.assert_array_equal(slot[w], run.diverged_slot)
        ok = ~run.diverged
        np.testing.assert_allclose(mean[w].reshape(3, 10, 4)[ok],
                                   np.moveaxis(run.I.reshape(100, 4, 3, 10).mean(axis=0), 0, -1)[ok],
                                   rtol=1e-13)
    assert (slot >= 0).any() and (start[1] != I0).any() and (start[2] == I0).all()
    assert es.run_position(windows)[:6].tolist() == [0, 1, 0, 1, 2, 0]


def test_divergence_restarts_only_that_device(windows, library, device):  # noqa: F811
    acc = windows.acc.copy()
    acc[13, 40:45, 0] = -30.0  # 다음 창(14)이 이어진다
    changed = windows._replace(acc=acc)
    encoder = library.encoder("F3", "negative", 0, 1)
    _, slot, start, last = es.run_carry(changed, encoder, device, I0)
    bad = slot[13] >= 0
    assert bad.any() and not bad.all()
    assert (start[14][bad] == I0).all()
    np.testing.assert_array_equal(start[14][~bad], last[13][~bad])


# --- 안쪽 검증 ---

def test_pinv_validation_equals_explicit_loop(data):  # noqa: F811
    X, label, drive = data
    group = es.group_labels(drive, "vehicle")
    found = ce.pinv_validation(X, label, group, 2)
    assert found["groups"] == [1, 3] and found["n_windows"] == 240
    ok, correct = np.isfinite(X).all(axis=1), 0
    for v in (1, 3):
        train = ok & (group == 4 - v)
        s = Standardizer.fit(X[train])
        r = fit_pinv(s.transform(X[train]), one_hot(label[train]))
        correct += (predict(r.scores(s.transform(X[group == v]))) == label[group == v]).sum()
    assert found["correct"] == correct
    changed_X, changed_label = X.copy(), label.copy()
    changed_X[group == 2], changed_label[group == 2] = 1e4, 0
    assert ce.pinv_validation(changed_X, changed_label, group, 2) == found
    changed_label[group == 1] = 0
    assert ce.pinv_validation(changed_X, changed_label, group, 2) != found


def test_group_fold_uses_six_drives_and_same_unit_inside(data):  # noqa: F811
    X, label, drive = data
    group = es.group_labels(drive, "environment")
    fold, _ = cc.evaluate_fold(X, label, group, 3)
    assert fold["n_test"] == 120 and fold["n_train"] == 240 - np.isnan(X[group != 3]).any(axis=1).sum()
    assert fold["inner_validation"]["drives"] == [1, 2]


# --- 요약 ---

def test_tables(data, tmp_path, monkeypatch):  # noqa: F811
    X, label, drive = data
    monkeypatch.setattr(ce, "N_WINDOWS", 360)
    made = {}
    for unit in es.UNITS:
        group = es.group_labels(drive, unit)
        made[unit] = {"folds": [cc.evaluate_fold(X, label, group, g)[0] for g in es.UNITS[unit]],
                      "pinv_validation": [ce.pinv_validation(X, label, group, g) for g in es.UNITS[unit]]}
    results = {(c, f): [{"seed": s, **made[es.CONDITIONS[c].unit]} for s in ce.seeds_of(c)]
               for c in es.CONDITIONS for f in es.FAMILIES}
    assert ce.check_counts(results)
    ce.write_tables(tmp_path, results)

    def read(name):
        with open(tmp_path / name, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    table = read("comparison_table.csv")
    assert len(table) == len(ce.ROWS) * 2 * len(ce.ALL_READOUTS)
    assert {r["accuracy_std"] for r in table if r["condition"] in ("M4 N16", "M3 N8")} == {"전체 패턴"}
    assert all(float(r["mean"]) == 0 for r in read("paired_differences.csv") if r["difference"] == "F1-F2")
    groups = [r for r in read("group_results.csv") if r["readout"] == "pinv" and r["mask"] == "-3/-1"]
    assert len(groups) == 12 and {r["n_windows"] for r in groups} == {"120"}
    base = next(r for r in table if r["condition"] == "G1 주행" and r["readout"] == "pinv")
    g1 = [float(r["accuracy_mean"]) for r in groups if r["evaluation"] == "G1" and r["unit"] == "vehicle"]
    assert np.mean(g1) == pytest.approx(float(base["accuracy_mean"]))
    confusion = read("confusion.csv")
    assert sum(float(r[k]) for r in confusion if (r["condition"], r["mask"], r["readout"],
               r["test_group"]) == ("G2", "-3/-1", "pinv", "all")
               for k in list(r)[5:]) == pytest.approx(360)
