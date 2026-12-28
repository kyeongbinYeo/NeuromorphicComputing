"""PVS 가속도와 노면 라벨 읽기, 100샘플 창 나누기 (3단계).

ZIP을 풀지 않고 바로 읽는다. 가속도의 값, 부호, 중력 성분, 순서는 원본 그대로이며
미분, 정규화, 필터는 없다. 가속도 단위는 원본과 같은 m/s²다.
"""
import zipfile
from typing import NamedTuple

import numpy as np
import pandas as pd

WINDOW = 100
DRIVES = tuple(range(1, 10))
ACC_COLUMNS = ["acc_x_dashboard", "acc_y_dashboard", "acc_z_dashboard"]
# 열의 순서가 라벨 번호다: 0 아스팔트, 1 돌길, 2 흙길
ROAD_COLUMNS = ["asphalt_road", "cobblestone_road", "dirt_road"]
NO_BUMP_COLUMN = "no_speed_bump"


class DriveData(NamedTuple):
    """주행 하나의 원본. N은 행 수다."""

    timestamp: np.ndarray      # (N,) 초
    acc: np.ndarray            # (N, 3) X, Y, Z
    road: np.ndarray           # (N, 3) ROAD_COLUMNS 순서의 원본 라벨
    no_speed_bump: np.ndarray  # (N,)


class WindowCheck(NamedTuple):
    """창별 라벨과 제외 이유. W는 전체 창 수이고, 한 창에 이유가 여럿일 수 있다."""

    label: np.ndarray         # (W,) 유효하지 않은 창은 -1
    valid: np.ndarray         # (W,) 아래 네 이유에 하나도 걸리지 않은 창
    not_finite: np.ndarray    # 유한하지 않은 가속도가 있음
    bad_label: np.ndarray     # 세 노면 중 정확히 하나만 1이 아닌 샘플이 있음
    road_change: np.ndarray   # 노면이 하나로 정해진 샘플끼리 노면이 다름
    speed_bump: np.ndarray    # no_speed_bump가 1이 아닌 샘플이 있음


class PVSWindows(NamedTuple):
    """유효 창. 주행 번호 순서이고, 주행 안에서는 원본 시간 순서다."""

    acc: np.ndarray           # (창 수, 100, 3)
    label: np.ndarray         # (창 수,) 0 아스팔트, 1 돌길, 2 흙길
    drive: np.ndarray         # (창 수,) 주행 번호 1~9
    window_index: np.ndarray  # (창 수,) 그 주행 원본에서의 창 번호. 시작 행은 번호 * 100


def _read_csv(archive, name, columns):
    try:
        f = archive.open(name)
    except KeyError as e:
        raise FileNotFoundError(f"ZIP 안에 파일이 없습니다: {name}") from e
    with f:
        table = pd.read_csv(f, usecols=columns)
    return table[columns].to_numpy(dtype=float)  # usecols는 순서를 보장하지 않는다


def read_drive(zip_path, drive):
    """주행 하나를 열 이름으로 읽는다. 두 파일의 행 수가 다르면 오류를 낸다."""
    with zipfile.ZipFile(zip_path) as archive:
        acc = _read_csv(archive, f"PVS {drive}/acceleration.csv", ["timestamp"] + ACC_COLUMNS)
        labels = _read_csv(archive, f"PVS {drive}/dataset_labels.csv",
                           ROAD_COLUMNS + [NO_BUMP_COLUMN])
    if len(acc) != len(labels):
        raise ValueError(f"PVS {drive}: 가속도 {len(acc)}행과 라벨 {len(labels)}행의 수가 다릅니다.")
    return DriveData(acc[:, 0], acc[:, 1:], labels[:, :3], labels[:, 3])


def cut_windows(x):
    """(N, ...)을 겹치지 않는 (N // 100, 100, ...)으로 나눈다. 끝에 남는 샘플은 버린다."""
    x = np.asarray(x)
    n = len(x) // WINDOW
    return x[:n * WINDOW].reshape((n, WINDOW) + x.shape[1:])


def check_windows(data):
    """DriveData의 모든 창을 검사해 라벨과 제외 이유를 돌려준다."""
    is_road = cut_windows(data.road) == 1  # NaN은 거짓
    one_road = is_road.sum(axis=2) == 1
    # 라벨이 잘못된 샘플은 bad_label로만 세고 노면 변화 판단에서는 뺀다.
    roads_present = (is_road & one_road[..., None]).any(axis=1)

    not_finite = ~np.isfinite(cut_windows(data.acc)).all(axis=(1, 2))
    bad_label = ~one_road.all(axis=1)
    road_change = roads_present.sum(axis=1) > 1
    speed_bump = ~(cut_windows(data.no_speed_bump) == 1).all(axis=1)
    valid = ~(not_finite | bad_label | road_change | speed_bump)
    label = np.where(valid, roads_present.argmax(axis=1), -1)
    return WindowCheck(label, valid, not_finite, bad_label, road_change, speed_bump)


def load_pvs(zip_path, drives=DRIVES):
    """여러 주행을 읽어 유효 창만 이어 붙인다."""
    parts = []
    for drive in drives:
        data = read_drive(zip_path, drive)
        check = check_windows(data)
        index = np.flatnonzero(check.valid)
        parts.append((cut_windows(data.acc)[index], check.label[index],
                      np.full(index.size, drive), index))
    if not parts:
        raise ValueError("읽을 주행 번호가 없습니다.")
    return PVSWindows(*(np.concatenate(x) for x in zip(*parts)))


def split_by_drive(windows, test_drives, train_drives=None):
    """주행 번호로 (훈련용, 평가용) PVSWindows를 나눈다.

    train_drives를 생략하면 평가용이 아닌 주행을 모두 훈련에 쓴다. 양쪽에 같은 주행이
    있거나, 데이터에 없는 주행을 주거나, 한쪽이 비면 오류를 낸다.
    """
    available = set(np.unique(windows.drive).tolist())
    test = set(np.atleast_1d(test_drives).tolist())
    train = available - test if train_drives is None else set(np.atleast_1d(train_drives).tolist())
    if train & test:
        raise ValueError(f"훈련과 평가에 같은 주행이 있습니다: {sorted(train & test)}")
    if (train | test) - available:
        raise ValueError(f"데이터에 없는 주행입니다: {sorted((train | test) - available)}")
    if not train or not test:
        raise ValueError("훈련용과 평가용 주행이 각각 하나 이상 있어야 합니다.")
    return tuple(PVSWindows(*(x[np.isin(windows.drive, sorted(side))] for x in windows))
                 for side in (train, test))
