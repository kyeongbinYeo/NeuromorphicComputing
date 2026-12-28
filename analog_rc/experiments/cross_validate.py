"""주행 하나씩 평가로 빼는 9회 교차검증 (5단계). collect_states를 먼저 실행해야 한다.

실행(저장소 최상위): python -m analog_rc.experiments.cross_validate <PVS_ACC_DATA.zip>

누설 점검을 먼저 하고 하나라도 실패하면 학습 결과를 내지 않고 멈춘다. --check-only를 주면
누설 점검만 한다. 평가 주행마다 private/states/test_drive_<번호>.npz를 따로 쓴다.

결과는 private/results/stage5/에 둔다. 실행 시각은 적지 않으므로 다시 실행한 파일과 그대로
비교할 수 있다.
  leakage_check.json      누설 점검
  metrics.json            판독층별 전체 지표, 주행별 지표, 안정성 진단, 계산 확인
  predictions_<판독층>.csv  창별 예측
  config.json             설정
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import Ridge

from ..data import DRIVES, ROAD_COLUMNS, load_pvs, split_by_drive
from ..mask import VoltageEncoder
from ..params import PRIVATE_DIR
from ..readout import (NO_PREDICTION, PINV_RCOND, READOUTS, evaluate, feature_diagnostics,
                       fit_fold, is_diverged, one_hot, perturb_weights, predict)
from ..reservoir import Reservoir
from .collect_states import STATES_DIR

RESULTS_DIR = PRIVATE_DIR / "results" / "stage5"
ALPHA = 1.0
NOISE_LEVELS = (0.001, 0.01, 0.05)
NOISE_REPEATS = 10
NOISE_SEED = 0
N_SCORE_CHECK = 20
CSV_HEADER = ("drive", "window_index", "label", "prediction",
              "score_asphalt", "score_cobblestone", "score_dirt", "diverged")


def state_path(test_drive):
    return STATES_DIR / f"test_drive_{test_drive}.npz"


def load_case(test_drive):
    """평가 주행에 맞는 상태 파일을 읽는다. 파일 안의 평가 주행이 다르면 오류를 낸다."""
    with np.load(state_path(test_drive)) as f:
        case = {k: f[k] for k in ("mean", "diverged_slot", "drive", "window_index", "label",
                                  "test_drive", "seed", "I0_uA", "mask", "z_min", "z_max")}
    if case["test_drive"] != test_drive:
        raise ValueError(f"{state_path(test_drive).name}의 평가 주행이 {case['test_drive']}입니다.")
    if not np.array_equal(is_diverged(case["mean"]), (case["diverged_slot"] >= 0).any(axis=(1, 2))):
        raise ValueError("NaN 상태와 발산 기록이 맞지 않습니다.")
    return case


def fit_case(case):
    return fit_fold(case["mean"], case["label"], case["drive"], int(case["test_drive"]), ALPHA)


# --- 누설 점검 ---

def same_fit(a, b):
    """표준화 기준과 두 판독층의 가중치, 편향이 비트까지 같은지 본다."""
    return (all(np.array_equal(x, y) for x, y in zip(a.standardizer, b.standardizer))
            and all(np.array_equal(x, y) for r in READOUTS
                    for x, y in zip(a.readouts[r], b.readouts[r])))


def check_leakage(case, windows):
    """평가 주행이 어디에도 들어가지 않았는지 본다. passed가 아닌 항목은 참고 기록이다."""
    d = int(case["test_drive"])
    fold = fit_case(case)
    X, label, drive = case["mean"], case["label"], case["drive"]
    test = drive == d

    train_windows, _ = split_by_drive(windows, d)
    changed_acc = windows.acc.copy()
    changed_acc[windows.drive == d] *= -10.0
    changed_train, _ = split_by_drive(windows._replace(acc=changed_acc), d)
    stored = (case["z_min"], case["z_max"])

    def same_range(acc):
        encoder = VoltageEncoder.fit(acc, case["mask"])
        return all(np.array_equal(a, b) for a, b in zip((encoder.z_min, encoder.z_max), stored))

    usable = np.isin(drive, [k for k in DRIVES if k != d]) & np.isfinite(X).all(axis=1)
    rng = np.random.default_rng(d)
    changed_X, changed_label = X.copy(), label.copy()
    changed_X[test] = rng.normal(0.0, 1e3, changed_X[test].shape)
    changed_label[test] = rng.integers(0, 3, test.sum())
    nan_X = X.copy()
    nan_X[test] = np.nan
    control_X = X.copy()
    control_X[np.flatnonzero(fold.train)[0]] += 1.0

    checks = {
        "windows_match_source": all(np.array_equal(case[k], getattr(windows, k))
                                    for k in ("drive", "window_index", "label")),
        "no_test_drive_in_training": not (fold.train & test).any() and d not in drive[fold.train],
        "training_is_all_other_finite_windows": np.array_equal(fold.train, usable),
        "standardizer_from_training_only":
            np.array_equal(fold.standardizer.mean, X[usable].mean(axis=0))
            and np.array_equal(fold.standardizer.std, X[usable].std(axis=0)),
        "voltage_range_from_training_only": same_range(train_windows.acc),
        "voltage_range_ignores_changed_test_drive": same_range(changed_train.acc),
        "weights_ignore_changed_test_features_and_labels": same_fit(
            fold, fit_fold(changed_X, changed_label, drive, d, ALPHA)),
        "weights_ignore_missing_test_features": same_fit(
            fold, fit_fold(nan_X, label, drive, d, ALPHA)),
        "control_changed_training_window_changes_weights": not same_fit(
            fold, fit_fold(control_X, label, drive, d, ALPHA)),
    }
    checks = {k: bool(v) for k, v in checks.items()}
    return {"test_drive": d, "n_train": int(fold.train.sum()), "n_test": int(test.sum()),
            "n_diverged_excluded_from_training": int((~test & is_diverged(X)).sum()),
            "passed": all(checks.values()), "checks": checks,
            # 거짓인 경우에만 저장된 기준이 평가 주행을 쓰지 않았음을 값으로 구별할 수 있다.
            "range_same_even_with_test_drive": bool(same_range(windows.acc))}


# --- 계산 확인 ---

def check_mean_score(case, fold, windows):
    """평가 창 20개에서 샘플별 점수 100개의 평균과 창 평균 상태의 점수를 비교한다."""
    ok = np.flatnonzero(fold.test & ~is_diverged(case["mean"]))
    pick = ok[np.linspace(0, len(ok) - 1, N_SCORE_CHECK).astype(int)]
    encoder = VoltageEncoder(case["mask"], case["z_min"], case["z_max"])
    result = Reservoir(encoder, I0_uA=float(case["I0_uA"])).run(windows.acc[pick], return_states=True)
    out = {"n_windows": len(pick),
           "recomputed_mean_equals_stored": bool(np.array_equal(result.mean, case["mean"][pick]))}
    for name, readout in fold.readouts.items():
        by_sample = readout.scores(fold.standardizer.transform(result.states))  # (20, 100, 3)
        by_mean = readout.scores(fold.standardizer.transform(case["mean"][pick]))
        out[name] = {"max_abs_error": float(np.abs(by_sample.mean(axis=1) - by_mean).max()),
                     "max_abs_sample_score": float(np.abs(by_sample).max()),
                     "same_prediction": bool(np.array_equal(predict(by_sample.mean(axis=1)),
                                                            predict(by_mean)))}
    return out


def check_ridge(case, fold):
    """scikit-learn의 SVD 풀이와 비교한다. readout.py는 정규방정식을 푼다."""
    X, label = case["mean"], case["label"]
    Z = fold.standardizer.transform(X[fold.train])
    other = Ridge(alpha=ALPHA, solver="svd").fit(Z, one_hot(label[fold.train]))
    mine = fold.readouts["ridge"]
    Z_test = fold.standardizer.transform(X[fold.test & ~is_diverged(X)])
    a, b = mine.scores(Z_test), other.predict(Z_test)
    return {"max_abs_weight_error": float(np.abs(mine.W - other.coef_.T).max()),
            "max_abs_bias_error": float(np.abs(mine.b - other.intercept_).max()),
            "max_abs_score_error": float(np.abs(a - b).max()),
            "same_prediction": bool(np.array_equal(a.argmax(axis=1), b.argmax(axis=1)))}


# --- 교차검증 ---

def noisy_correct(fold, Z_test, label, test_drive):
    """가중치 오차별, 반복별 정답 수. 같은 반복에서는 두 판독층과 오차 크기가 같은 난수를 쓴다."""
    counts = {r: np.zeros((len(NOISE_LEVELS), NOISE_REPEATS), int) for r in READOUTS}
    for k in range(NOISE_REPEATS):
        noise = np.random.default_rng([NOISE_SEED, test_drive, k]).standard_normal(
            fold.readouts["ridge"].W.shape)
        for r in READOUTS:
            for i, level in enumerate(NOISE_LEVELS):
                noisy = perturb_weights(fold.readouts[r], noise, level)
                counts[r][i, k] = (predict(noisy.scores(Z_test)) == label).sum()
    return counts


def mean_std(values):
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}


def cross_validate(windows):
    """9회 학습과 평가. (지표, 판독층별 예측 행)을 돌려준다."""
    rows = {r: [] for r in READOUTS}
    folds, noisy = [], {r: 0 for r in READOUTS}
    for d in DRIVES:
        case = load_case(d)
        fold = fit_case(case)
        label = case["label"][fold.test]
        Z_test = fold.standardizer.transform(case["mean"][fold.test])
        diverged = is_diverged(case["mean"])[fold.test]
        entry = {"test_drive": d, "n_train": int(fold.train.sum()),
                 "features": feature_diagnostics(
                     fold.standardizer.transform(case["mean"][fold.train])),
                 "mean_score_check": check_mean_score(case, fold, windows),
                 "ridge_check": check_ridge(case, fold)}
        counts = noisy_correct(fold, Z_test, label, d)
        for r in READOUTS:
            scores = fold.readouts[r].scores(Z_test)
            prediction = predict(scores)
            entry[r] = evaluate(label, prediction)
            entry[r]["max_abs_weight"] = float(np.abs(fold.readouts[r].W).max())
            entry[r]["max_abs_bias"] = float(np.abs(fold.readouts[r].b).max())
            entry[r]["noise_accuracy"] = {
                str(v): mean_std(counts[r][i] / len(label)) for i, v in enumerate(NOISE_LEVELS)}
            noisy[r] = noisy[r] + counts[r]
            rows[r] += zip([d] * len(label), case["window_index"][fold.test].tolist(),
                           label.tolist(), prediction.tolist(), *scores.T.tolist(),
                           diverged.astype(int).tolist())
        folds.append(entry)

    overall = {}
    for r in READOUTS:
        table = np.array([row[:4] for row in rows[r]])
        overall[r] = evaluate(table[:, 2], table[:, 3])
        overall[r]["drive_accuracy"] = mean_std([f[r]["accuracy"] for f in folds])
        overall[r]["noise_accuracy"] = {
            str(v): mean_std(noisy[r][i] / len(table)) for i, v in enumerate(NOISE_LEVELS)}
    keys = [(row[0], row[1]) for row in rows["pinv"]]
    source = list(zip(windows.drive.tolist(), windows.window_index.tolist()))
    coverage = {"n_evaluated": len(keys), "n_unique": len(set(keys)),
                "each_window_exactly_once": len(keys) == len(set(keys)) and set(keys) == set(source)
                and keys == [(row[0], row[1]) for row in rows["ridge"]],
                "diverged_by_drive": {str(f["test_drive"]): f["pinv"]["n_diverged"] for f in folds}}
    return {"coverage": coverage, "overall": overall, "folds": folds}, rows


# --- 저장 ---

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_predictions(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for row in rows:
            writer.writerow(["" if x != x else x for x in row])  # 발산한 창의 점수는 빈칸


def make_config(zip_path):
    case = load_case(1)
    return {
        "stage": 5, "drives": DRIVES, "classes": ROAD_COLUMNS,
        "mask_seed": int(case["seed"]), "mask_shape": case["mask"].shape,
        "mask_levels": np.unique(case["mask"]).tolist(),
        "features": "창 평균 상태 120개, 평가 주행마다 해당하는 test_drive_<번호>.npz",
        "standardization": "발산하지 않은 훈련 창의 평균과 표준편차(ddof=0)",
        "target": "one-hot 3개, 예측은 점수가 가장 큰 클래스",
        "diverged_windows": f"학습과 표준화에서 제외, 평가에서는 오답(예측 {NO_PREDICTION})",
        "readouts": {
            "pinv": {"bias": True, "rcond": PINV_RCOND, "rcond_source": "numpy.linalg.pinv 기본값",
                     "removed": "최대 특잇값 * rcond 이하의 특잇값"},
            "ridge": {"bias": True, "alpha": ALPHA, "bias_penalty": False,
                      "objective": "제곱오차의 합 + alpha * 가중치 제곱합"}},
        "weight_noise": {"relative_errors": NOISE_LEVELS, "repeats": NOISE_REPEATS,
                         "seed": NOISE_SEED, "distribution": "가중치 * (1 + 상대 오차 * 표준정규)",
                         "applied_to": "표준화 특징의 가중치 120 x 3개. 편향은 그대로"},
        "std_ddof": 1,
        "source_sha256": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                          for p in [zip_path] + [state_path(d) for d in DRIVES]},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--check-only", action="store_true", help="누설 점검만 한다")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    windows = load_pvs(args.zip_path)
    leakage = [check_leakage(load_case(d), windows) for d in DRIVES]
    write_json(args.out / "leakage_check.json", leakage)
    for x in leakage:
        print(f"PVS {x['test_drive']} 평가: 훈련 {x['n_train']}창, 평가 {x['n_test']}창, "
              f"누설 점검 {'통과' if x['passed'] else '실패'} "
              f"({sum(x['checks'].values())}/{len(x['checks'])})")
    if not all(x["passed"] for x in leakage):
        raise SystemExit("누설 점검에 실패해 멈춥니다. leakage_check.json을 확인하세요.")
    if args.check_only:
        return

    metrics, rows = cross_validate(windows)
    write_json(args.out / "metrics.json", metrics)
    write_json(args.out / "config.json", make_config(args.zip_path))
    for r in READOUTS:
        write_predictions(args.out / f"predictions_{r}.csv", rows[r])
        m = metrics["overall"][r]
        print(f"{r}: 정확도 {m['accuracy']:.4f} ({m['n_correct']}/{m['n_windows']}), "
              f"Macro F1 {m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
