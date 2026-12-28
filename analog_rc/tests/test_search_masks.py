"""6-2단계 테스트. 가짜 계수와 가짜 가속도만 쓰므로 비공개 파일이 필요 없다."""
import copy
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from analog_rc.data import PVSWindows, split_by_drive
from analog_rc.device import MPBTFT
from analog_rc.experiments import extension_states as es
from analog_rc.experiments import mask_search_states as ms
from analog_rc.experiments import search_masks as sm
from analog_rc.experiments.compare_conditions import evaluate_fold, read_json
from analog_rc.mask import VoltageEncoder, make_mask
from analog_rc.params import DeltaIParams
from analog_rc.readout import fit_fold
from analog_rc.reservoir import Reservoir
from analog_rc.tests.test_compare_conditions import FAKE_UA, I0, device  # noqa: F401 (fixture)

Config = ms.Config


@pytest.fixture(scope="module")
def windows():
    """주행 9개, 창 90개, 창마다 10샘플. 창 13에서는 일부 소자가 발산한다."""
    rng = np.random.default_rng(0)
    acc = rng.normal(0.0, 1.0, (90, 10, 3))
    acc[13, 3:8, 0] = -30.0
    label = rng.integers(0, 3, 90)
    acc += label[:, None, None] * 0.3
    return PVSWindows(acc, label, np.repeat(np.arange(1, 10), 10), np.tile(np.arange(10), 9))


# --- 마스크와 구성 ---

@pytest.mark.parametrize("family", list(ms.FAMILIES))
@pytest.mark.parametrize("length", [3, 4])
def test_masks(family, length):
    f = ms.FAMILIES[family]
    for seed in range(10):
        mask = ms.config_mask(Config(family, length, 8), seed)
        assert mask.shape == (3, 8, length)
        assert all(len(np.unique(axis, axis=0)) == 8 for axis in mask)
        np.testing.assert_array_equal(mask, ms.config_mask(Config(family, length, 8), seed))
        np.testing.assert_array_equal(mask[:, :4], ms.config_mask(Config(family, length, 4), seed))
        if f.continuous:
            assert (mask >= f.values[0]).all() and (mask < f.values[1]).all()
        else:
            assert set(np.unique(mask)) <= set(f.values)
            assert (mask != 0).any(axis=2).all()  # 입력이 없는 소자가 없다
            if family != "signed3":
                np.testing.assert_array_equal(mask, make_mask(seed, 8, length, f.values))


def test_zero_mask_is_only_dropped_pattern():
    values = ms.FAMILIES["signed3"].values
    for seed in range(10):
        plain = make_mask(seed, 9, 3, values)
        for a, axis in enumerate(plain):
            kept = axis[(axis != 0).any(axis=1)][:8]
            np.testing.assert_array_equal(ms.config_mask(Config("signed3", 3, 8), seed)[a], kept)


def test_excluding_constant_masks():
    for length, n in ((3, 6), (4, 14)):
        c = Config("signed", length, n)
        assert c.excludes_constant and c.all_patterns
        for axis in ms.config_mask(c, 3):
            assert len(np.unique(axis, axis=0)) == n and (axis != axis[:, :1]).any(axis=1).all()
    assert not Config("signed3", 3, 6).excludes_constant
    assert not Config("uniform_signed", 3, 6).excludes_constant


def test_configs_and_counts():
    assert len(ms.first_configs()) == 16
    full = [c for c in ms.first_configs() if c.all_patterns]
    assert {(c.family, c.length) for c in full} == {(f, 3) for f in ("negative", "signed", "positive", "wide")}
    assert [(c.length, c.n_devices) for c in ms.second_configs(("wide",))] == [
        (3, 4), (3, 6), (3, 8), (4, 8), (4, 14), (4, 16)]
    assert [(c.length, c.n_devices) for c in ms.second_configs(("uniform_signed",))] == [
        (3, 4), (3, 8), (3, 16), (4, 4), (4, 8), (4, 16)]
    assert sm.seeds_of(Config("wide", 4, 14), range(10)) == (0,)
    assert sm.seeds_of(Config("wide", 4, 8), range(10)) == tuple(range(10))
    c = Config("signed", 4, 8)
    assert (ms.fetft_count(c, 1), ms.fetft_count(c, 2)) == (576, 144)
    assert not ms.fits_sample(c) and ms.fits_sample(Config("signed", 3, 8))


# --- 상태와 두 방식 ---

@pytest.mark.parametrize("config", [Config("signed", 3, 8), Config("signed3", 4, 8),
                                    Config("uniform_negative", 3, 4), Config("wide", 4, 14, "carry"),
                                    Config("negative3", 3, 8, "window", "vehicle")])
def test_states_equal_direct_calculation(windows, device, config):  # noqa: F811
    mask, groups = ms.config_mask(config, 2), tuple(es.UNITS[config.unit])
    found = ms.group_states(windows, mask, config.reset, config.unit, groups, device, I0)
    for g in groups:
        train = split_by_drive(windows, es.UNITS[config.unit][g])[0]
        encoder = VoltageEncoder.fit(train.acc, mask)
        if config.reset == "window":
            r = Reservoir(encoder, device, I0).run(windows.acc)
            np.testing.assert_array_equal(found[g].X, r.mean)
            assert found[g].out_of_range == r.out_of_range_count.sum(axis=(0, 2)).tolist()
            assert found[g].updates == r.update_count.sum(axis=(0, 2)).tolist()
        else:
            mean, slot = es.run_carry(windows, encoder, device, I0)[:2]
            bad = np.repeat((slot >= 0).reshape(len(slot), -1), config.length, axis=1)
            np.testing.assert_array_equal(found[g].X, np.where(bad, np.nan, mean))


@pytest.mark.parametrize("length", [3, 4])
def test_method2_is_method1_with_equal_slot_weights(length):
    rng = np.random.default_rng(length)
    X = rng.normal(size=(300, 12 * length)) * rng.uniform(0.1, 3, 12 * length)
    X[5, 3] = np.nan
    X2 = ms.slot_mean(X, length)
    assert X2.shape == (300, 12) and np.isnan(X2[5]).any()
    np.testing.assert_allclose(X2[0, 1], X[0, length:2 * length].mean(), rtol=1e-14)
    label, drive = rng.integers(0, 3, 300), np.repeat(np.arange(1, 4), 100)
    f1, f2 = (fit_fold(x, label, drive, 3) for x in (X, X2))
    for r in f2.readouts:
        tied = sm.tied_readout(f2.readouts[r], f1.standardizer, f2.standardizer, length)
        np.testing.assert_allclose(tied.scores(f1.standardizer.transform(X[200:])),
                                   f2.readouts[r].scores(f2.standardizer.transform(X2[200:])), atol=1e-10)
        per_current = (tied.W / f1.standardizer.std[:, None]).reshape(12, length, 3)
        np.testing.assert_allclose(per_current, per_current[:, :1].repeat(length, axis=1), rtol=1e-12)


@pytest.mark.parametrize("family", list(ms.FAMILIES))
def test_positive_scale_does_not_change_result(windows, device, family):  # noqa: F811
    mask = ms.config_mask(Config(family, 3, 8), 0)
    a, b = (es.fit_encoder(windows, m, (1,)) for m in (mask, 2.0 * mask))
    np.testing.assert_array_equal(a.transform(windows.acc).V, b.transform(windows.acc).V)
    ra, rb = (Reservoir(e, device, I0).run(windows.acc, return_states=True) for e in (a, b))
    np.testing.assert_array_equal(ra.states, rb.states)
    c = es.fit_encoder(windows, 3.0 * mask, (1,))
    np.testing.assert_allclose(c.transform(windows.acc).V, a.transform(windows.acc).V, atol=1e-13)


def test_compute_part(windows, device):  # noqa: F811
    c = Config("signed", 3, 8)
    part = sm.compute_part(windows, c, 0, None, device, I0)
    assert [f["group"] for f in part["folds"]] == list(range(1, 10))
    X = ms.group_states(windows, ms.config_mask(c, 0), "window", "drive", (4,), device, I0)[4].X
    for m in ms.METHODS:
        x = ms.features(X, 3, m)
        assert part["folds"][3][str(m)]["fold"] == evaluate_fold(x, windows.label, windows.drive, 4)[0]
    assert sm.check_unchanged([part])["passed"]
    part["folds"][0]["changed_test"]["inner_validation"]["2"]["noisy_correct"][0] += 1
    assert not sm.check_unchanged([part])["passed"]


# --- 선택 규칙 ---

def test_choose_config_order():
    small, large = Config("signed", 3, 4), Config("signed", 4, 16)
    assert sm.choose_config({small: 0.75, large: 0.755}, 1)[0] == small       # 정확히 0.5%p
    assert sm.choose_config({small: 0.7499, large: 0.755}, 1)[0] == large
    three, four = Config("uniform_signed", 3, 8), Config("signed", 4, 8)
    assert sm.choose_config({four: 0.75, three: 0.75}, 2)[0] == three         # FeTFT가 같으면 작은 M
    two = Config("signed", 3, 8)
    assert sm.choose_config({three: 0.753, two: 0.75}, 2)[0] == two           # 그다음 값의 종류
    other = Config("wide", 3, 8)
    assert sm.choose_config({two: 0.75, other: 0.751}, 2)[0] == other         # 그다음 점수
    assert sm.choose_config({four: 0.75, Config("signed", 3, 6): 0.75}, 1)[0].n_devices == 6


def test_extra_jobs_only_for_cases_with_other_family():
    overall = {1: "wide", 2: "signed"}
    cases = {1: {1: "wide", 2: "signed"}, 2: {1: "negative3", 2: "wide"}, 5: {1: "negative3", 2: "signed"}}
    assert sm.ordered_families(overall.values()) == ("signed", "wide")
    assert sm.extra_jobs(overall, cases) == {"negative3": (2, 5)}


# --- 처음부터 끝까지 ---

def test_search_and_tables(windows, tmp_path, monkeypatch):
    linear = FAKE_UA * [1, 1, 0]  # 2차항이 없어 발산하지 않는 가짜 소자
    calm = MPBTFT(DeltaIParams([2.0, 2.5, 3.0, 3.5, 4.0], linear * 1e6 ** (np.arange(3) - 1.0),
                               np.array([[0.0, 4.0]] * 5) * 1e-6))
    monkeypatch.setattr(sm, "SEEDS", (0, 1))
    monkeypatch.setattr(sm, "FIRST_SEEDS", (0,))
    monkeypatch.setattr(sm, "N_WINDOWS", 90)

    def run_parts(jobs, zip_path, out, settings, workers):
        (out / "parts").mkdir(exist_ok=True)
        for c, s, g in dict.fromkeys(jobs):
            path = sm.part_path(out, c, s, g)
            if not path.is_file():
                sm.write_json(path, {"settings": settings, **sm.compute_part(windows, c, s, g, calm, I0)})
        return {}

    monkeypatch.setattr(sm, "run_parts", run_parts)
    args = SimpleNamespace(zip_path=None, out=tmp_path, workers=1)
    results = sm.search(args, {}, {})
    first_runs, second_runs, extra_runs, final_runs, selection = results
    assert selection["a_same_after_change"]
    sm.write_tables(tmp_path, *results)

    def read(name):
        with open(tmp_path / name, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    assert len(read("first_comparison.csv")) == 16 * 2 * 2
    assert len(read("second_comparison.csv")) == len(second_runs) * 4
    chosen = read_json(tmp_path / "selection.json")
    # (b)의 정확도는 2차 표의 같은 구성과 같다.
    for m in ms.METHODS:
        c = selection["b"][m]
        row = next(r for r in read("second_comparison.csv") if (r["mask"], int(r["M"]), int(r["N"]), r["method"],
                   r["readout"]) == (ms.FAMILIES[c.family].name, c.length, c.n_devices, str(m), "pinv"))
        b = next(r for r in read("selection_results.csv") if (r["selection"], r["method"], r["readout"])
                 == ("b", str(m), "pinv"))
        assert float(b["accuracy_mean"]) == pytest.approx(float(row["accuracy_mean"]))
        assert chosen["b"][str(m)]["n_fetft"] == ms.fetft_count(c, m)
    for r in read("confusion.csv"):
        assert r["condition"] in ("a", "b", "F3", "G2", "G3")
    # (a)는 그 경우의 내부 검증만 쓴다: 다른 경우의 점수를 바꿔도 PVS 4의 선택은 같다.
    changed = copy.deepcopy(first_runs)
    for runs in changed.values():
        for run in runs:
            for f in run["folds"]:
                if f["group"] != 4:
                    for m in ("1", "2"):
                        f[m]["fold"]["inner_validation"]["noisy_correct"] = [0] * 5
    assert sm.select_families(changed)[1][4] == selection["cases"][4]
    assert sm.check_counts([r for runs in second_runs.values() for r in runs])["passed"]
