"""4단계 완료 기준 중 PVS ZIP과 비공개 파일이 필요한 테스트. 목표값은 기준 JSON에서 읽는다."""
import json

import numpy as np
import pytest

from analog_rc.data import DRIVES, load_pvs, split_by_drive
from analog_rc.device import MPBTFT
from analog_rc.experiments.collect_states import axis_mean, compute_case
from analog_rc.mask import VoltageEncoder, make_mask
from analog_rc.params import DEFAULT_PARAMS_PATH
from analog_rc.reservoir import REFERENCE_PATH, Reservoir
from analog_rc.tests.test_data_real import ZIP_PATH

pytestmark = pytest.mark.skipif(
    not (ZIP_PATH.is_file() and DEFAULT_PARAMS_PATH.is_file() and REFERENCE_PATH.is_file()),
    reason="PVS ZIP, 비공개 계수 또는 기준 JSON이 없음")


@pytest.fixture(scope="module")
def windows():
    return load_pvs(ZIP_PATH)


@pytest.fixture(scope="module")
def ref():
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def first20(windows):
    train, test = split_by_drive(windows, 1)
    return Reservoir(VoltageEncoder.fit(train.acc, make_mask())), test.acc[:20]


def test_first_20_windows_one_device_at_a_time(first20, ref):
    reservoir, acc = first20
    result = reservoir.run(acc, return_states=True)
    assert np.isfinite(result.states).all()
    V, device = reservoir.encoder.transform(acc).V, MPBTFT()
    for w, a, n in np.ndindex(20, 3, 10):
        first = (a * 10 + n) * 4
        np.testing.assert_array_equal(result.states[w, :, first:first + 4],
                                      device.run(V[w, :, a, n], ref["I0_uA"]).I.reshape(100, 4))


def test_first_20_windows_alone_and_reordered(first20):
    reservoir, acc = first20
    mean = reservoir.run(acc).mean
    for w in range(20):
        np.testing.assert_array_equal(reservoir.run(acc[w:w + 1]).mean[0], mean[w])
    assert (reservoir.run(acc[:, ::-1]).mean != mean).all()


@pytest.mark.parametrize("drive", DRIVES)
def test_diverged_windows_and_mean_current(windows, ref, drive):
    _, result, _ = compute_case(windows, drive, seed=0, batch_size=128, with_histogram=False)
    diverged = (result.diverged_slot >= 0).any(axis=(1, 2)).sum()
    assert diverged == ref["diverged_windows"][str(drive)]
    c = ref["mean_current"]
    if drive == c["test_drive"]:
        np.testing.assert_allclose(axis_mean(result), c["expected_uA"], rtol=0,
                                   atol=c["tolerance_uA"])
