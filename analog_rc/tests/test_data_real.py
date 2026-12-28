"""3단계 완료 기준 테스트. 실제 PVS ZIP이 없으면 건너뛴다.

ZIP은 환경변수 PVS_ZIP의 경로, 없으면 저장소 옆 handoff 폴더에서 찾는다.
"""
import csv
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from analog_rc.data import ACC_COLUMNS, DRIVES, check_windows, load_pvs, read_drive, split_by_drive

HANDOFF = Path(__file__).resolve().parents[3] / "handoff"
ZIP_PATH = Path(os.environ.get("PVS_ZIP") or HANDOFF / "Claude_Neuromorphic_Handoff_20261228"
                / "Claude_Neuromorphic_Handoff" / "data" / "PVS_ACC_DATA.zip")
pytestmark = pytest.mark.skipif(not ZIP_PATH.is_file(), reason="PVS ZIP이 없음")

# 주행별 유효 창 수 (아스팔트, 돌길, 흙길)
EXPECTED = {
    1: (556, 577, 254), 2: (563, 206, 445), 3: (505, 255, 285),
    4: (501, 536, 236), 5: (524, 180, 605), 6: (402, 310, 238),
    7: (496, 506, 234), 8: (570, 188, 449), 9: (427, 246, 229),
}


@pytest.fixture(scope="module")
def drives():
    return {k: read_drive(ZIP_PATH, k) for k in DRIVES}


@pytest.fixture(scope="module")
def windows():
    return load_pvs(ZIP_PATH)


def test_total_rows_and_windows(drives):
    assert sum(len(d.acc) for d in drives.values()) == 1_080_905
    assert sum(len(check_windows(d).valid) for d in drives.values()) == 10_804


def test_valid_window_counts(windows):
    assert windows.acc.shape == (10_523, 100, 3)
    assert np.bincount(windows.label).tolist() == [4544, 3004, 2975]


@pytest.mark.parametrize("drive", DRIVES)
def test_counts_per_drive(windows, drive):
    label = windows.label[windows.drive == drive]
    assert tuple(np.bincount(label, minlength=3).tolist()) == EXPECTED[drive]


@pytest.mark.parametrize("drive", DRIVES)
def test_timestamp_interval(drives, drive):
    np.testing.assert_allclose(np.diff(drives[drive].timestamp), 0.01, atol=1e-5)


@pytest.mark.parametrize("drive", DRIVES)
def test_values_equal_original_csv(windows, drive):
    """data.py와 pandas를 거치지 않고 csv 모듈로 다시 읽은 값과 완전히 같은지 본다."""
    with zipfile.ZipFile(ZIP_PATH) as z, z.open(f"PVS {drive}/acceleration.csv") as f:
        raw = np.array([[float(row[c]) for c in ACC_COLUMNS]
                        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))])
    mine = windows.drive == drive
    rows = windows.window_index[mine][:, None] * 100 + np.arange(100)
    np.testing.assert_array_equal(windows.acc[mine], raw[rows])


def test_leave_one_drive_out(windows):
    for drive in DRIVES:
        train, test = split_by_drive(windows, drive)
        assert set(test.drive) == {drive} and drive not in train.drive
        assert len(train.label) + len(test.label) == 10_523
