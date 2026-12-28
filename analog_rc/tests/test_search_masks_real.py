"""6-2단계 테스트 중 PVS ZIP과 저장한 결과가 필요한 것. 정확도 값은 검사하지 않는다."""
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from analog_rc.data import load_pvs
from analog_rc.device import MPBTFT
from analog_rc.experiments import extension_states as es
from analog_rc.experiments import mask_search_states as ms
from analog_rc.experiments import search_masks as sm
from analog_rc.experiments.compare_conditions import read_json
from analog_rc.params import DEFAULT_PARAMS_PATH
from analog_rc.reservoir import load_initial_current
from analog_rc.tests.test_data_real import ZIP_PATH

pytestmark = pytest.mark.skipif(
    not (ZIP_PATH.is_file() and DEFAULT_PARAMS_PATH.is_file() and any(es.LIBRARY_DIR.glob("*.npz"))),
    reason="PVS ZIP, 비공개 계수 또는 상태 파일이 없음")
needs_results = pytest.mark.skipif(not (sm.RESULTS_DIR / "check_rerun.json").is_file(),
                                   reason="6-2단계 결과가 없음")


@pytest.fixture(scope="module")
def windows():
    return load_pvs(ZIP_PATH)


@pytest.mark.parametrize("name, config, seed, group", [
    ("M3N8", ms.Config("signed", 3, 8), 0, 8), ("N8", ms.Config("negative", 4, 8), 3, 2),
    ("G2", ms.Config("signed", 4, 10, "window", "vehicle"), 5, 3)])
def test_states_equal_stage6b(windows, name, config, seed, group):
    found = ms.group_states(windows, ms.config_mask(config, seed), config.reset, config.unit, (group,),
                            MPBTFT(), load_initial_current())[group].X
    np.testing.assert_array_equal(found, es.StateLibrary(windows).states(name, config.family, seed, group))


@needs_results
def test_one_saved_fold_is_reproduced(windows):
    config = ms.Config("signed", 3, 4)
    saved = read_json(sm.part_path(sm.RESULTS_DIR, config, 7))["folds"][5]
    with threadpool_limits(sm.BLAS_THREADS, "blas"):
        assert sm.as_json(sm.compute_part(windows, config, 7, (6,)))["folds"][0] == saved


@needs_results
def test_saved_results_and_selection():
    assert sm.equal_to_stage6b(sm.RESULTS_DIR, sm.FIRST_SEEDS)["passed"]
    first = {c: sm.load_runs(sm.RESULTS_DIR, c, sm.FIRST_SEEDS) for c in ms.first_configs()}
    overall, cases, _ = sm.select_families(first)
    assert (overall, cases) == sm.select_families(first, changed=True)[:2]
    second = {c: sm.load_runs(sm.RESULTS_DIR, c, sm.SEEDS)
              for c in ms.second_configs(sm.ordered_families(overall.values()))}
    assert sm.check_counts([r for t in (first, second) for runs in t.values() for r in runs])["passed"]
    for f, groups in sm.extra_jobs(overall, cases).items():
        second |= {c: sm.load_runs(sm.RESULTS_DIR, c, sm.SEEDS, groups) for c in ms.second_configs((f,))}
    a, _, b, _ = sm.select_configs(second, overall, cases)
    saved = read_json(sm.RESULTS_DIR / "selection.json")
    assert {str(m): c.label for m, (c, _) in b.items()} == {m: x["config"] for m, x in saved["b"].items()}
    assert {str(m): {str(g): c.label for g, c in x.items()} for m, x in a.items()} == saved["a"]
