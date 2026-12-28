"""5단계 완료 기준 중 PVS ZIP과 저장한 상태 파일이 필요한 테스트. 정확도 값은 검사하지 않는다."""
import numpy as np
import pytest

from analog_rc.data import DRIVES, load_pvs
from analog_rc.experiments.cross_validate import (check_leakage, cross_validate, load_case,
                                                  state_path)
from analog_rc.params import DEFAULT_PARAMS_PATH
from analog_rc.readout import READOUTS
from analog_rc.tests.test_data_real import ZIP_PATH

pytestmark = pytest.mark.skipif(
    not (ZIP_PATH.is_file() and DEFAULT_PARAMS_PATH.is_file()
         and all(state_path(d).is_file() for d in DRIVES)),
    reason="PVS ZIP, 비공개 계수 또는 상태 파일이 없음")


@pytest.fixture(scope="module")
def windows():
    return load_pvs(ZIP_PATH)


@pytest.fixture(scope="module")
def result(windows):
    return cross_validate(windows)


@pytest.mark.parametrize("drive", DRIVES)
def test_no_leakage(windows, drive):
    found = check_leakage(load_case(drive), windows)
    assert found["passed"], [k for k, v in found["checks"].items() if not v]


def test_window_mean_score_equals_sample_average(result):
    for fold in result[0]["folds"]:
        check = fold["mean_score_check"]
        assert check["n_windows"] == 20 and check["recomputed_mean_equals_stored"]
        for r in READOUTS:
            assert check[r]["max_abs_error"] < 1e-8 and check[r]["same_prediction"]


def test_every_window_evaluated_once(result, windows):
    metrics, rows = result
    source = sorted(zip(windows.drive.tolist(), windows.window_index.tolist(),
                        windows.label.tolist()))
    for r in READOUTS:
        assert sorted(row[:3] for row in rows[r]) == source
        assert metrics["overall"][r]["n_windows"] == 10_523


def test_diverged_evaluation_windows(result):
    for r in READOUTS:
        diverged = [row for row in result[1][r] if row[-1]]
        assert [row[0] for row in diverged] == [3, 8]
        assert all(row[3] == -1 and np.isnan(row[4:7]).all() for row in diverged)
        assert result[0]["overall"][r]["n_diverged"] == 2


def test_rerun_is_identical(result, windows):
    metrics, rows = cross_validate(windows)
    assert metrics == result[0]
    for r in READOUTS:
        np.testing.assert_array_equal(np.array(rows[r]), np.array(result[1][r]))


def test_ridge_equals_sklearn_svd(result):
    for fold in result[0]["folds"]:
        check = fold["ridge_check"]
        assert max(check["max_abs_weight_error"], check["max_abs_score_error"]) < 1e-8
        assert check["same_prediction"]
