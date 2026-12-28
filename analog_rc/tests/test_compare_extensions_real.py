"""6단계 후반부 테스트 중 PVS ZIP과 저장한 상태가 필요한 것. 정확도 값은 검사하지 않는다."""
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from analog_rc.data import load_pvs
from analog_rc.device import MPBTFT
from analog_rc.experiments import compare_extensions as ce
from analog_rc.experiments import extension_states as es
from analog_rc.experiments.condition_states import LIBRARY_DIR as FIRST_DIR
from analog_rc.experiments.condition_states import StateLibrary as FirstLibrary
from analog_rc.params import DEFAULT_PARAMS_PATH
from analog_rc.reservoir import Reservoir, load_initial_current
from analog_rc.tests.test_data_real import ZIP_PATH

pytestmark = pytest.mark.skipif(
    not (ZIP_PATH.is_file() and DEFAULT_PARAMS_PATH.is_file() and any(FIRST_DIR.glob("*.npz"))
         and any(es.LIBRARY_DIR.glob("*.npz"))),
    reason="PVS ZIP, 비공개 계수 또는 상태 파일이 없음")


@pytest.fixture(scope="module")
def library():
    return es.StateLibrary(load_pvs(ZIP_PATH))


@pytest.mark.parametrize("family", list(es.FAMILIES))
@pytest.mark.parametrize("seed, drive", [(0, 1), (3, 8), (9, 2)])
def test_base_states_equal_first_half(library, family, seed, drive):
    np.testing.assert_array_equal(
        library.states("base", family, seed, drive),
        FirstLibrary(library.windows).states(ce.FIRST_CONDITION[family], seed, drive))


@pytest.mark.parametrize("condition, family, seed, group", [
    ("N16", "negative", 0, 8), ("M3N8", "signed", 0, 2), ("N5", "signed", 6, 3),
    ("G2", "negative", 2, 3), ("G3", "signed", 5, 2)])
def test_window_reset_states_equal_direct_calculation(library, condition, family, seed, group):
    X, encoder = (f(condition, family, seed, group) for f in (library.states, library.encoder))
    pick = np.union1d(np.flatnonzero(np.isnan(X).any(axis=1))[:30], np.linspace(0, len(X) - 1, 60).astype(int))
    np.testing.assert_array_equal(X[pick], Reservoir(encoder).run(library.windows.acc[pick]).mean)


def test_sample_reset_check(library):
    assert ce.check_sample_reset(library)["passed"]


def test_carry_on_one_drive_equals_direct_calculation(library):
    """PVS 6만 따로 계산해도 저장된 상태와 같다. 다른 주행의 전류가 섞이지 않는다."""
    windows = library.windows
    one = windows.drive == 6
    part = type(windows)(*(x[one] for x in windows))
    encoder = library.encoder("F3", "signed", 4, 6)
    mean, slot, start, _ = es.run_carry(part, encoder, MPBTFT(), load_initial_current())
    mean = np.where((slot >= 0)[..., None], np.nan, mean.reshape((-1,) + encoder.mask.shape))
    np.testing.assert_array_equal(library.states("F3", "signed", 4, 6)[one], mean.reshape(len(mean), -1))
    assert (start[0] == load_initial_current()).all()


@pytest.mark.skipif(not ce.part_path(ce.RESULTS_DIR, "G3", "signed", 9).is_file(),
                    reason="시드 9 결과가 없음")
def test_saved_results(library):
    results = ce.load_results(ce.RESULTS_DIR)
    assert ce.check_counts(results)
    assert sum(len(r) for r in results.values()) == 144
    saved = results["G3", "signed"][9]
    with threadpool_limits(ce.BLAS_THREADS, "blas"):
        again = ce.as_json(ce.compute_part(library, "G3", "signed", 9))
    assert again == {k: saved[k] for k in again}
