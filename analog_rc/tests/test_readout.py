"""readout.py 테스트. 가짜 특징만 쓰므로 비공개 파일이 필요 없다."""
import inspect

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from analog_rc.readout import (NO_PREDICTION, PINV_RCOND, LinearReadout, Standardizer, evaluate,
                               feature_diagnostics, fit_fold, fit_pinv, fit_ridge, one_hot,
                               perturb_weights, predict)


@pytest.fixture(scope="module")
def data():
    """주행 4개, 창 400개, 특징 12개. 창 5(주행 1)와 창 390(주행 4)은 발산했다."""
    rng = np.random.default_rng(0)
    label = rng.integers(0, 3, 400)
    X = rng.normal(5.0, 2.0, (400, 12)) + 0.8 * label[:, None] * rng.normal(size=12)
    X[5, :4] = np.nan
    X[390] = np.nan
    return X, label, np.repeat([1, 2, 3, 4], 100)


@pytest.fixture(scope="module")
def fold(data):
    return fit_fold(*data, test_drive=4)


# --- 학습 ---

def test_ridge_minimizes_stated_objective(data, fold):
    """제곱오차의 합 + alpha * 가중치 제곱합의 기울기가 0이고, 편향에는 규제가 없다."""
    X, label, _ = data
    Z, Y = fold.standardizer.transform(X[fold.train]) + 0.3, one_hot(label[fold.train])
    for alpha in (0.1, 1.0, 50.0):
        r = fit_ridge(Z, Y, alpha)
        residual = r.scores(Z) - Y
        np.testing.assert_allclose(Z.T @ residual + alpha * r.W, 0, atol=1e-9)
        np.testing.assert_allclose(residual.sum(axis=0), 0, atol=1e-9)


def test_ridge_equals_sklearn(data, fold):
    X, label, _ = data
    Z, Y = fold.standardizer.transform(X[fold.train]), one_hot(label[fold.train])
    other = Ridge(alpha=1.0, solver="svd").fit(Z, Y)
    np.testing.assert_allclose(fold.readouts["ridge"].W, other.coef_.T, atol=1e-12)
    np.testing.assert_allclose(fold.readouts["ridge"].b, other.intercept_, atol=1e-12)


def test_pinv_equals_linear_regression(data, fold):
    X, label, _ = data
    Z, Y = fold.standardizer.transform(X[fold.train]) + 0.3, one_hot(label[fold.train])
    other, mine = LinearRegression().fit(Z, Y), fit_pinv(Z, Y)
    np.testing.assert_allclose(mine.W, other.coef_.T, atol=1e-11)
    np.testing.assert_allclose(mine.b, other.intercept_, atol=1e-11)


def test_recorded_rcond_is_numpy_default():
    A = np.random.default_rng(1).normal(size=(30, 5))
    np.testing.assert_array_equal(np.linalg.pinv(A), np.linalg.pinv(A, rcond=PINV_RCOND))
    assert "1e-15" in inspect.getsource(np.linalg.pinv)


def test_training_excludes_test_drive_and_diverged(data, fold):
    X, _, drive = data
    assert fold.train.sum() == 299 and not fold.train[5] and not fold.train[drive == 4].any()
    np.testing.assert_array_equal(fold.test, drive == 4)
    np.testing.assert_array_equal(fold.standardizer.mean, X[fold.train].mean(axis=0))
    np.testing.assert_array_equal(fold.standardizer.std, X[fold.train].std(axis=0))


def test_changed_test_drive_leaves_fit(data, fold):
    X, label, drive = (x.copy() for x in data)
    X[drive == 4] = 1e4
    label[drive == 4] = 0
    changed = fit_fold(X, label, drive, 4)
    for name in ("pinv", "ridge"):
        np.testing.assert_array_equal(changed.readouts[name].W, fold.readouts[name].W)
        np.testing.assert_array_equal(changed.readouts[name].b, fold.readouts[name].b)
    X[0] += 1.0  # 훈련 창을 바꾸면 달라져야 이 비교에 의미가 있다
    assert (fit_fold(X, label, drive, 4).readouts["ridge"].W != fold.readouts["ridge"].W).any()


def test_bad_training_data_is_error(data):
    with pytest.raises(ValueError, match="평가 주행"):
        fit_fold(*data, test_drive=9)
    with pytest.raises(ValueError, match="하나뿐인 열"):
        Standardizer.fit(np.ones((5, 2)))


# --- 평가 ---

def test_diverged_window_is_wrong(data, fold):
    X, label, _ = data
    prediction = predict(fold.readouts["ridge"].scores(fold.standardizer.transform(X[fold.test])))
    assert np.flatnonzero(prediction == NO_PREDICTION).tolist() == [90]
    m = evaluate(label[fold.test], prediction)
    assert m["n_windows"] == 100 and m["n_diverged"] == 1
    assert m["n_correct"] == (prediction == label[fold.test]).sum()


def test_metrics_equal_sklearn():
    rng = np.random.default_rng(2)
    label, prediction = rng.integers(0, 3, 500), rng.integers(-1, 3, 500)
    m = evaluate(label, prediction)
    options = dict(labels=[0, 1, 2], average=None)
    np.testing.assert_allclose(m["recall"], recall_score(label, prediction, **options))
    np.testing.assert_allclose(m["f1"], f1_score(label, prediction, **options))
    assert m["macro_f1"] == pytest.approx(np.mean(m["f1"]))
    assert m["accuracy"] == pytest.approx((label == prediction).mean())
    np.testing.assert_array_equal(m["confusion"], confusion_matrix(label, prediction,
                                                                   labels=[0, 1, 2, -1])[:3])


def test_class_never_predicted_has_zero_f1():
    m = evaluate(np.array([0, 1, 2]), np.array([0, 0, 0]))
    assert m["f1"][1:] == [0.0, 0.0] and m["recall"] == [1.0, 0.0, 0.0]


# --- 진단 ---

def test_weight_noise_is_relative_and_keeps_bias():
    r = LinearReadout(np.array([[2.0, 0.0, -4.0]]), np.ones(3))
    noisy = perturb_weights(r, np.array([[1.0, 1.0, -2.0]]), 0.01)
    np.testing.assert_allclose(noisy.W, [[2.02, 0.0, -3.92]])
    np.testing.assert_array_equal(noisy.b, r.b)


def test_diagnostics_find_duplicate_feature():
    Z = np.random.default_rng(3).normal(size=(50, 4))
    d = feature_diagnostics(Z)
    assert d["condition_number"] == pytest.approx(np.linalg.cond(Z))
    assert d["pinv_removed_singular_values"] == 0
    duplicated = feature_diagnostics(np.column_stack([Z, np.zeros(50)]))
    assert duplicated["pinv_removed_singular_values"] == 1
