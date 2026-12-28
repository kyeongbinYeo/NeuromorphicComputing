"""6단계 전반부 테스트 중 PVS ZIP과 저장한 상태가 필요한 것. 정확도 값은 검사하지 않는다."""
import json

import numpy as np
import pytest

from analog_rc.data import DRIVES, load_pvs, split_by_drive
from analog_rc.experiments.compare_conditions import RESULTS_DIR, check_counts, evaluate_fold
from analog_rc.experiments.condition_states import (CONDITIONS, LEVELS, LIBRARY_DIR, StateLibrary)
from analog_rc.experiments.cross_validate import load_case, state_path
from analog_rc.mask import VoltageEncoder, make_mask
from analog_rc.params import DEFAULT_PARAMS_PATH
from analog_rc.reservoir import Reservoir
from analog_rc.tests.test_data_real import ZIP_PATH

pytestmark = pytest.mark.skipif(
    not (ZIP_PATH.is_file() and DEFAULT_PARAMS_PATH.is_file() and any(LIBRARY_DIR.glob("*.npz"))
         and all(state_path(d).is_file() for d in DRIVES)),
    reason="PVS ZIP, 비공개 계수 또는 상태 파일이 없음")


@pytest.fixture(scope="module")
def library():
    return StateLibrary(load_pvs(ZIP_PATH))


@pytest.mark.parametrize("drive", DRIVES)
def test_seed0_states_equal_stage4(library, drive):
    np.testing.assert_array_equal(library.states("A", 0, drive), load_case(drive)["mean"])


@pytest.mark.parametrize("condition, seed, drive", [("A", 7, 8), ("C", 0, 3), ("C", 9, 8)])
def test_reused_states_equal_direct_calculation(library, condition, seed, drive):
    """발산한 창 전부와 고르게 뽑은 창 100개를 재사용 없이 다시 계산한다."""
    X, windows = library.states(condition, seed, drive), library.windows
    pick = np.union1d(np.flatnonzero(np.isnan(X).any(axis=1))[:50],
                      np.linspace(0, len(X) - 1, 100).astype(int))
    mask = make_mask(seed, levels=LEVELS[condition])
    encoder = VoltageEncoder.fit(split_by_drive(windows, drive)[0].acc, mask)
    np.testing.assert_array_equal(X[pick], Reservoir(encoder).run(windows.acc[pick]).mean)


def test_D_is_last_slot_and_B_has_six_features(library):
    np.testing.assert_array_equal(library.states("D", 4, 2), library.states("A", 4, 2)[:, 3::4])
    B = library.states("B", 4, 2)
    assert np.isfinite(B).all() and np.unique(B, axis=1).shape[1] == 6


@pytest.mark.skipif(not (RESULTS_DIR / "seeds" / "seed_9.json").is_file(), reason="시드 9 결과가 없음")
def test_saved_results(library):
    saved = [json.loads(p.read_text(encoding="utf-8"))
             for p in sorted((RESULTS_DIR / "seeds").glob("*.json"))]
    assert len(saved) == 11 and check_counts(saved)
    fold = saved[-1]["conditions"]["D"][4]  # 시드 9, PVS 5 평가를 다시 계산한다
    X = library.states("D", 9, 5)
    again, _ = evaluate_fold(X, library.windows.label, library.windows.drive, 5)
    assert json.loads(json.dumps(again)) == fold
    assert set(saved[-1]["conditions"]) == set(CONDITIONS)
