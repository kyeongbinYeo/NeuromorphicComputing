"""data.py 테스트. 작은 가짜 데이터만 쓰므로 PVS ZIP이 필요 없다."""
import zipfile

import numpy as np
import pytest

from analog_rc.data import (DriveData, PVSWindows, check_windows, cut_windows, load_pvs,
                            read_drive, split_by_drive)


def fake_drive(n_windows, extra=0, road=0):
    """모든 창이 유효한 가짜 주행."""
    n = n_windows * 100 + extra
    roads = np.zeros((n, 3))
    roads[:, road] = 1
    acc = np.random.default_rng(0).normal([0.0, 0.0, 9.8], 1.0, (n, 3))
    return DriveData(np.arange(n) * 0.01, acc, roads, np.ones(n))


def write_zip(path, drives, drop_label_rows=0):
    """원본과 다른 열 순서, 관계없는 열을 넣어 가짜 ZIP을 만든다."""
    with zipfile.ZipFile(path, "w") as z:
        for k, d in drives.items():
            rows = ["acc_z_dashboard,junk,acc_x_dashboard,timestamp,acc_y_dashboard"]
            rows += [f"{float(a[2])!r},7,{float(a[0])!r},{float(t)!r},{float(a[1])!r}"
                     for t, a in zip(d.timestamp, d.acc)]
            z.writestr(f"PVS {k}/acceleration.csv", "\n".join(rows))
            rows = ["no_speed_bump,dirt_road,paved_road,asphalt_road,cobblestone_road"]
            rows += [f"{b:g},{r[2]:g},1,{r[0]:g},{r[1]:g}"
                     for r, b in zip(d.road, d.no_speed_bump)]
            z.writestr(f"PVS {k}/dataset_labels.csv",
                       "\n".join(rows[:len(rows) - drop_label_rows]))
    return path


# --- 창 나누기 ---

@pytest.mark.parametrize("n, expected", [(99, 0), (100, 1), (199, 1), (250, 2)])
def test_cut_drops_only_the_tail(n, expected):
    x = np.arange(n * 3).reshape(n, 3)
    w = cut_windows(x)
    assert w.shape == (expected, 100, 3)
    np.testing.assert_array_equal(w.reshape(-1, 3), x[:expected * 100])


# --- 제외 조건 ---

def reasons(check, i):
    return {n for n in ("not_finite", "bad_label", "road_change", "speed_bump")
            if getattr(check, n)[i]}


@pytest.mark.parametrize("road", [0, 1, 2])
def test_clean_windows_are_valid(road):
    check = check_windows(fake_drive(3, extra=50, road=road))
    assert check.valid.tolist() == [True] * 3
    assert check.label.tolist() == [road] * 3


@pytest.mark.parametrize("sample", [100, 150, 199])  # 창 1의 처음, 중간, 끝
@pytest.mark.parametrize("field, value, reason", [
    ("acc", [0.0, np.nan, 9.8], "not_finite"),
    ("acc", [0.0, 0.0, np.inf], "not_finite"),
    ("road", [0, 0, 0], "bad_label"),
    ("road", [1, 1, 0], "bad_label"),
    ("road", [np.nan, 0, 0], "bad_label"),
    ("road", [0, 1, 0], "road_change"),
    ("no_speed_bump", 0, "speed_bump"),
    ("no_speed_bump", np.nan, "speed_bump"),
])
def test_one_bad_sample_excludes_only_its_window(sample, field, value, reason):
    data = fake_drive(3)
    getattr(data, field)[sample] = value
    check = check_windows(data)
    assert check.valid.tolist() == [True, False, True]
    assert check.label.tolist() == [0, -1, 0]
    assert reasons(check, 1) == {reason}


def test_change_at_window_boundary_is_allowed():
    data = fake_drive(2)
    data.road[100:] = [0, 0, 1]
    assert check_windows(data).label.tolist() == [0, 2]


def test_several_reasons_are_all_recorded():
    data = fake_drive(1)
    data.acc[3, 0] = np.nan
    data.road[50:] = [0, 1, 0]
    data.no_speed_bump[9] = 0
    assert reasons(check_windows(data), 0) == {"not_finite", "road_change", "speed_bump"}


def test_bad_samples_in_dropped_tail_do_not_matter():
    data = fake_drive(1, extra=10)
    data.acc[105] = np.nan
    assert check_windows(data).valid.tolist() == [True]


# --- ZIP 읽기 ---

def test_reads_by_name_and_keeps_values_and_order(tmp_path):
    first, second = fake_drive(3, extra=20, road=1), fake_drive(2, road=2)
    first.no_speed_bump[120] = 0
    path = write_zip(tmp_path / "fake.zip", {1: first, 2: second})
    np.testing.assert_array_equal(read_drive(path, 1).timestamp, first.timestamp)
    w = load_pvs(path, [1, 2])
    assert w.acc.shape == (4, 100, 3)
    assert w.label.tolist() == [1, 1, 2, 2]
    assert w.drive.tolist() == [1, 1, 2, 2]
    assert w.window_index.tolist() == [0, 2, 0, 1]
    for acc, drive, i in zip(w.acc, w.drive, w.window_index):
        source = {1: first, 2: second}[drive].acc
        np.testing.assert_array_equal(acc, source[i * 100:(i + 1) * 100])


def test_row_count_mismatch_raises(tmp_path):
    path = write_zip(tmp_path / "fake.zip", {1: fake_drive(1)}, drop_label_rows=1)
    with pytest.raises(ValueError, match="100행과 라벨 99행"):
        load_pvs(path, [1])


def test_missing_column_or_drive_raises(tmp_path):
    path = write_zip(tmp_path / "fake.zip", {1: fake_drive(1)})
    with pytest.raises(FileNotFoundError, match="PVS 2"):
        load_pvs(path, [1, 2])
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as z:
        z.writestr("PVS 1/acceleration.csv", "timestamp,acc_x_dashboard,acc_y_dashboard\n0,1,2")
    with pytest.raises(ValueError, match="acc_z_dashboard"):
        read_drive(tmp_path / "bad.zip", 1)


# --- 주행별 분할 ---

@pytest.fixture
def windows():
    drive = np.repeat([1, 2, 3], 4)
    return PVSWindows(np.arange(12 * 300.0).reshape(12, 100, 3), np.arange(12) % 3,
                      drive, np.tile(np.arange(4), 3))


def test_split_has_no_shared_drive_and_loses_nothing(windows):
    train, test = split_by_drive(windows, 2)
    assert set(train.drive) == {1, 3} and set(test.drive) == {2}
    for field in PVSWindows._fields:
        x = getattr(windows, field)
        np.testing.assert_array_equal(getattr(train, field), x[windows.drive != 2])
        np.testing.assert_array_equal(getattr(test, field), x[windows.drive == 2])
    train, test = split_by_drive(windows, [1], [3])
    assert set(train.drive) == {3} and set(test.drive) == {1}


@pytest.mark.parametrize("test, train, message", [
    ([1, 2], [2, 3], "같은 주행"),
    ([4], None, "없는 주행"),
    ([1, 2, 3], None, "하나 이상"),
    ([], None, "하나 이상"),
])
def test_bad_split_raises(windows, test, train, message):
    with pytest.raises(ValueError, match=message):
        split_by_drive(windows, test, train)
