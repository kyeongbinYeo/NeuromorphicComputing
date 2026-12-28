"""2단계 완료 기준 중 PVS ZIP이 필요한 테스트. ZIP을 찾는 방법은 test_data_real.py와 같다."""
import json

import numpy as np
import pytest

from analog_rc.data import DRIVES, load_pvs, split_by_drive
from analog_rc.device import MPBTFT
from analog_rc.mask import VoltageEncoder, make_mask
from analog_rc.params import DEFAULT_PARAMS_PATH, PRIVATE_DIR
from analog_rc.tests.test_data_real import ZIP_PATH

pytestmark = pytest.mark.skipif(not ZIP_PATH.is_file(), reason="PVS ZIP이 없음")

REFERENCE_PATH = PRIVATE_DIR / "mpbtft_reference.json"


@pytest.fixture(scope="module")
def windows():
    return load_pvs(ZIP_PATH)


def test_scale_without_drive_1(windows):
    train, _ = split_by_drive(windows, 1)
    encoder = VoltageEncoder.fit(train.acc, make_mask())
    np.testing.assert_allclose(encoder.z_min, [-41.872, -54.831, -103.514], rtol=0, atol=5e-4)
    np.testing.assert_allclose(encoder.z_max, [29.009, 58.980, 28.475], rtol=0, atol=5e-4)


@pytest.mark.parametrize("drive", DRIVES)
def test_scale_ignores_test_drive_values(windows, drive):
    changed = windows.acc.copy()
    changed[windows.drive == drive] = 1e6
    a, b = (VoltageEncoder.fit(split_by_drive(w, drive)[0].acc, make_mask())
            for w in (windows, windows._replace(acc=changed)))
    np.testing.assert_array_equal(a.z_min, b.z_min)
    np.testing.assert_array_equal(a.z_max, b.z_max)


@pytest.mark.parametrize("drive", DRIVES)
def test_all_voltages_in_range(windows, drive):
    train, test = split_by_drive(windows, drive)
    encoder = VoltageEncoder.fit(train.acc, make_mask())
    for part, is_train in ((train, True), (test, False)):
        total = 0
        for batch in encoder.iter_batches(part.acc):
            assert batch.V.min() >= 2.0 and batch.V.max() <= 4.0
            assert not (is_train and batch.clipped_count.any())
            total += batch.value_count
        assert total == len(part.acc) * 400 * 10


@pytest.mark.skipif(not (DEFAULT_PARAMS_PATH.is_file() and REFERENCE_PATH.is_file()),
                    reason="비공개 계수 또는 기준 JSON이 없음")
def test_one_window_runs_through_device(windows):
    train, test = split_by_drive(windows, 1)
    V = VoltageEncoder.fit(train.acc, make_mask()).transform(test.acc[0]).V
    I0_uA = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))["sequences"][0]["I0"]
    result = MPBTFT().run(V, I0_uA)
    assert result.I.shape == (400, 3, 10)
    assert np.isfinite(result.I).all() and result.diverged_count == 0
