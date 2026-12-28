"""선형 판독의 학습과 평가: 유사역행렬(pinv) 선형 회귀와 Ridge (5단계).

두 판독층은 같은 표준화 특징과 one-hot 목표를 쓰고 편향을 포함한다. 점수는 Z @ W + b이고
예측은 점수가 가장 큰 클래스다. 표준화와 학습에는 훈련 창만 쓴다.

발산한 창은 상태가 NaN이라 점수를 구할 수 없다. 학습과 표준화에서 빼고, 평가에서는
예측을 NO_PREDICTION으로 두어 오답으로 센다.
"""
from typing import NamedTuple

import numpy as np

N_CLASSES = 3
NO_PREDICTION = -1
READOUTS = ("pinv", "ridge")
# numpy.linalg.pinv의 기본값. 최대 특잇값에 이 값을 곱한 것 이하의 특잇값을 0으로 본다.
PINV_RCOND = 1e-15


class Standardizer(NamedTuple):
    mean: np.ndarray  # (D,)
    std: np.ndarray   # (D,) 모집단 표준편차(ddof=0)

    @classmethod
    def fit(cls, X):
        std = X.std(axis=0)
        if not (np.isfinite(std).all() and (std > 0).all()):
            raise ValueError("훈련 특징에 유한하지 않은 값이나 값이 하나뿐인 열이 있습니다.")
        return cls(X.mean(axis=0), std)

    def transform(self, X):
        return (X - self.mean) / self.std


class LinearReadout(NamedTuple):
    W: np.ndarray  # (D, 3) 표준화 특징에 곱하는 가중치
    b: np.ndarray  # (3,) 편향

    def scores(self, Z):
        return Z @ self.W + self.b


def one_hot(label):
    return np.eye(N_CLASSES)[label]


def with_bias(Z):
    """pinv에 넣는 행렬. 마지막 열이 편향이다."""
    return np.column_stack([Z, np.ones(len(Z))])


def fit_pinv(Z, Y):
    """제곱오차의 합을 최소로 하는 최소 노름 해. 특잇값 제거 기준은 numpy 기본값이다."""
    coefficients = np.linalg.pinv(with_bias(Z)) @ Y
    return LinearReadout(coefficients[:-1], coefficients[-1])


def fit_ridge(Z, Y, alpha=1.0):
    """제곱오차의 합 + alpha * (가중치 제곱합)을 최소로 한다. 편향에는 규제가 없다."""
    # 규제가 없는 편향은 평균을 뺀 뒤 가중치만 풀고 나중에 구하는 것과 같다.
    z_mean, y_mean = Z.mean(axis=0), Y.mean(axis=0)
    Zc = Z - z_mean
    W = np.linalg.solve(Zc.T @ Zc + alpha * np.eye(Z.shape[1]), Zc.T @ (Y - y_mean))
    return LinearReadout(W, y_mean - z_mean @ W)


class Fold(NamedTuple):
    """평가 주행 하나를 뺀 학습 결과."""

    train: np.ndarray  # (창 수,) 학습에 쓴 창. 평가 주행과 발산한 창은 거짓
    test: np.ndarray   # (창 수,) 평가 주행의 모든 창. 발산한 창도 참
    standardizer: Standardizer
    readouts: dict     # 이름 → LinearReadout


def is_diverged(X):
    return ~np.isfinite(X).all(axis=1)


def fit_fold(X, label, drive, test_drive, alpha=1.0):
    """전체 창에서 test_drive와 발산한 창을 뺀 나머지로 표준화와 두 판독층을 맞춘다."""
    test = drive == test_drive
    if not test.any():
        raise ValueError(f"데이터에 없는 평가 주행입니다: {test_drive}")
    train = ~test & ~is_diverged(X)
    standardizer = Standardizer.fit(X[train])
    Z, Y = standardizer.transform(X[train]), one_hot(label[train])
    return Fold(train, test, standardizer, {"pinv": fit_pinv(Z, Y), "ridge": fit_ridge(Z, Y, alpha)})


def predict(scores):
    """점수가 가장 큰 클래스. 점수가 유한하지 않은 창은 NO_PREDICTION이다."""
    ok = np.isfinite(scores).all(axis=1)
    return np.where(ok, np.where(ok[:, None], scores, 0.0).argmax(axis=1), NO_PREDICTION)


def evaluate(label, prediction):
    """정확도, Macro F1, 재현율, 혼동행렬. 예측이 없는 창은 오답이며 분모에 들어간다.

    혼동행렬은 (정답 3, 예측 4)이고 마지막 열이 예측 없음(발산)이다.
    """
    column = np.where(prediction == NO_PREDICTION, N_CLASSES, prediction)
    confusion = np.bincount(label * (N_CLASSES + 1) + column,
                            minlength=N_CLASSES * (N_CLASSES + 1)).reshape(N_CLASSES, -1)
    correct = np.diag(confusion)
    actual, predicted = confusion.sum(axis=1), confusion[:, :N_CLASSES].sum(axis=0)
    # F1 = 2TP / (정답 수 + 예측 수). 한 번도 나오지 않은 클래스는 0으로 둔다.
    f1 = 2 * correct / np.maximum(actual + predicted, 1)
    return {"n_windows": int(len(label)), "n_correct": int(correct.sum()),
            "n_diverged": int(confusion[:, N_CLASSES].sum()),
            "accuracy": float(correct.sum() / len(label)), "macro_f1": float(f1.mean()),
            "recall": (correct / np.maximum(actual, 1)).tolist(), "f1": f1.tolist(),
            "confusion": confusion.tolist()}


def perturb_weights(readout, noise, relative_error):
    """가중치마다 (1 + relative_error * noise)를 곱한다. noise는 표준정규 난수다. 편향은 그대로다."""
    return readout._replace(W=readout.W * (1 + relative_error * noise))


def feature_diagnostics(Z):
    """표준화한 훈련 특징의 조건수와, pinv가 기본 기준으로 0으로 보는 특잇값의 수."""
    s = np.linalg.svd(Z, compute_uv=False)
    s_bias = np.linalg.svd(with_bias(Z), compute_uv=False)
    condition = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    return {"condition_number": condition, "singular_max": float(s[0]),
            "singular_min": float(s[-1]),
            "pinv_removed_singular_values": int((s_bias <= PINV_RCOND * s_bias[0]).sum())}
