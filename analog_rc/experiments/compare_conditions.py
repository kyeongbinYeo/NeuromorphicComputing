"""6단계 전반부: 기억, 마스크 시드와 값, 마지막 slot, Ridge alpha, 원본 가속도 비교.

실행(저장소 최상위): python -m analog_rc.experiments.compare_conditions <PVS_ACC_DATA.zip>

순서는 상태 계산 → 시드 0 → 완료 기준 1~5 확인 → 나머지 시드 → 요약이다. 시드 0의 확인에
실패하면 멈춘다. 상태와 시드별 결과는 끝난 것부터 저장하므로 끊기면 같은 명령으로 이어서
실행한다. --seed0-only는 확인까지만 한다.

평가 주행의 점수는 alpha 선택에 쓰지 않는다. 안쪽 검증은 바깥쪽 평가 경우의 상태를 그대로
쓰므로 전압 변환 기준에 안쪽 검증 주행이 포함된다(바깥쪽 평가 주행은 포함되지 않는다).

결과는 private/results/stage6a/에 둔다.
  seeds/seed_<시드>.json, seeds/raw.json  경우별 원자료
  checks_seed0.json      완료 기준 1~5
  summary.json           조건 × 판독층 비교표, 조건 차이, alpha 선택
  comparison_table.csv   summary.json의 비교표
  condition_differences.csv  summary.json의 같은 시드끼리 뺀 차이
  seed_results.csv       시드별 전체 지표
  fold_results.csv       시드와 평가 주행별 지표
  alpha_selection.csv    경우별로 뽑힌 alpha와 안쪽 검증 점수
  config.json, timing.json
"""
import argparse
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..data import DRIVES, ROAD_COLUMNS, load_pvs
from ..device import MPBTFT
from ..mask import make_mask
from ..params import PRIVATE_DIR
from ..readout import (PINV_RCOND, Standardizer, evaluate, feature_diagnostics, fit_fold, fit_ridge,
                       is_diverged, one_hot, perturb_weights, predict)
from ..reservoir import load_initial_current
from .condition_states import (CONDITIONS, LEVELS, LIBRARY_DIR, StateLibrary, _sha256, build_library,
                               memoryless_states)
from .cross_validate import NOISE_REPEATS, NOISE_SEED, load_case, state_path
from .cross_validate import RESULTS_DIR as STAGE5_DIR

RESULTS_DIR = PRIVATE_DIR / "results" / "stage6a"
SEEDS = tuple(range(10))
ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0)
RIDGES = tuple(f"ridge_{a:g}" for a in ALPHAS)
READOUTS = ("pinv",) + RIDGES
RULES = {"select_accuracy": "correct", "select_noise": "noisy_correct"}  # 규칙 (가), (나)
NOISE_LEVELS = (0.01, 0.05)
SELECT_NOISE = 0.01
SELECT_REPEATS = 5
SELECT_SEED = 1
RAW_MODELS = ("raw300", "raw_mean3")
SEEDED_PAIRS = (("A", "B"), ("A", "C"), ("A", "D"))


def raw_features(windows, name):
    """원본 가속도 300개(샘플 → 축 순서) 또는 축별 창 평균 3개."""
    if name == "raw300":
        return windows.acc.reshape(len(windows.acc), -1)
    return windows.acc.mean(axis=1)


# --- alpha 선택 ---

def pick_alpha(scores):
    """점수가 가장 높은 alpha의 번호. 같으면 큰 alpha를 고른다."""
    scores = np.asarray(scores)
    return int(np.flatnonzero(scores == scores.max())[-1])


def inner_validation(X, label, drive, test_drive):
    """평가 주행을 뺀 주행을 하나씩 검증으로 두고 alpha별 정답 수를 합한다.

    표준화는 안쪽 훈련 주행으로 다시 맞춘다. 발산한 창은 학습에서 빼고 검증에서는 오답이다.
    noisy_correct는 가중치에 1% 상대 오차를 넣은 5번의 합이며, 같은 난수를 모든 alpha에 쓴다.
    """
    inside = drive != test_drive
    X, label, drive = X[inside], label[inside], drive[inside]  # 여기부터 평가 주행이 없다
    usable = ~is_diverged(X)
    correct, noisy = np.zeros(len(ALPHAS), int), np.zeros(len(ALPHAS), int)
    drives = np.unique(drive).tolist()
    for v in drives:
        train, held = usable & (drive != v), drive == v
        standardizer = Standardizer.fit(X[train])
        Z, Y = standardizer.transform(X[train]), one_hot(label[train])
        Z_held, y = standardizer.transform(X[held]), label[held]
        noises = [np.random.default_rng([SELECT_SEED, test_drive, v, k]).standard_normal(
            (X.shape[1], 3)) for k in range(SELECT_REPEATS)]
        for i, alpha in enumerate(ALPHAS):
            readout = fit_ridge(Z, Y, alpha)
            correct[i] += (predict(readout.scores(Z_held)) == y).sum()
            noisy[i] += sum((predict(perturb_weights(readout, n, SELECT_NOISE).scores(Z_held))
                             == y).sum() for n in noises)
    return {"drives": drives, "n_windows": len(label), "correct": correct.tolist(),
            "noisy_correct": noisy.tolist()}


# --- 평가 ---

def evaluate_fold(X, label, drive, test_drive):
    """한 평가 경우의 모든 판독층. (저장할 결과, 판독층별 점수)를 돌려준다."""
    fold = fit_fold(X, label, drive, test_drive, alpha=1.0)
    Z, Y = fold.standardizer.transform(X[fold.train]), one_hot(label[fold.train])
    Z_test, y = fold.standardizer.transform(X[fold.test]), label[fold.test]
    readouts = {"pinv": fold.readouts["pinv"]}
    for name, alpha in zip(RIDGES, ALPHAS):
        readouts[name] = fold.readouts["ridge"] if alpha == 1.0 else fit_ridge(Z, Y, alpha)
    noises = [np.random.default_rng([NOISE_SEED, test_drive, k]).standard_normal((X.shape[1], 3))
              for k in range(NOISE_REPEATS)]  # 5단계와 같은 난수
    results, scores = {}, {}
    for name, readout in readouts.items():
        scores[name] = readout.scores(Z_test)
        results[name] = {
            "confusion": evaluate(y, predict(scores[name]))["confusion"],
            "noisy_correct": [[int((predict(perturb_weights(readout, n, level).scores(Z_test))
                                    == y).sum()) for n in noises] for level in NOISE_LEVELS],
            "max_abs_weight": float(np.abs(readout.W).max())}
    diverged = is_diverged(X)
    out = {"test_drive": test_drive, "n_train": int(fold.train.sum()), "n_test": len(y),
           "n_diverged_all": int(diverged.sum()), "n_diverged_test": int(diverged[fold.test].sum()),
           "n_features": X.shape[1],
           "n_unique_features": int(np.unique(X[~diverged], axis=1).shape[1]),
           "diagnostics": feature_diagnostics(Z), "readouts": results,
           "inner_validation": inner_validation(X, label, drive, test_drive)}
    return out, scores


def evaluate_features(windows, get_X):
    """평가 주행마다 get_X(평가 주행)의 특징으로 평가한다."""
    return [evaluate_fold(get_X(d), windows.label, windows.drive, d)[0] for d in DRIVES]


# --- 저장과 이어 하기 ---

def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_settings(zip_path):
    """결과를 정하는 설정. 시드별 파일에 함께 적어 두고 다르면 다시 계산한다."""
    return json.loads(json.dumps({
        "stage": "6a", "drives": DRIVES, "classes": ROAD_COLUMNS,
        "condition_mask_levels": LEVELS, "alphas": ALPHAS, "pinv_rcond": PINV_RCOND,
        "noise": {"relative_errors": NOISE_LEVELS, "repeats": NOISE_REPEATS, "seed": NOISE_SEED,
                  "applied_to": "표준화 특징의 가중치. 편향은 그대로"},
        "alpha_selection": {
            "inner_split": "평가 주행을 뺀 주행 8개에서 하나씩 검증",
            "score": "검증 창 전체에서 맞힌 수", "tie": "큰 alpha",
            "select_accuracy": "검증 정확도",
            "select_noise": f"가중치에 상대 오차 {SELECT_NOISE}를 넣은 검증 정확도의 "
                            f"{SELECT_REPEATS}번 평균",
            "noise_seed": SELECT_SEED,
            "limitation": "전압 변환 기준에 안쪽 검증 주행이 포함된다. 평가 주행은 포함되지 않는다."},
        "std_ddof": 1, "pvs_zip_sha256": _sha256(zip_path),
        "versions": {"python": platform.python_version(), "numpy": np.__version__}}))


def run_part(job):
    """시드 하나(또는 원본 가속도 모델)를 계산해 저장한다. 이미 있으면 0초를 돌려준다."""
    zip_path, states_dir, out, part, settings = job
    path = Path(out) / "seeds" / ("raw.json" if part == "raw" else f"seed_{part}.json")
    if path.is_file() and read_json(path)["settings"] == settings:
        return part, 0.0
    start = time.perf_counter()
    windows = load_pvs(zip_path)
    if part == "raw":
        found = {m: evaluate_features(windows, lambda d, X=raw_features(windows, m): X)
                 for m in RAW_MODELS}
    else:
        library = StateLibrary(windows, states_dir)
        found = {c: evaluate_features(windows, lambda d, c=c: library.states(c, part, d))
                 for c in sorted(CONDITIONS, key=lambda c: c == "C")}  # 같은 파일을 쓰는 순서
        found = {c: found[c] for c in CONDITIONS}
    write_json(path, {"settings": settings, "seed": None if part == "raw" else part,
                      "conditions": found})
    return part, time.perf_counter() - start


def run_parts(parts, zip_path, states_dir, out, settings, workers):
    jobs = [(str(zip_path), str(states_dir), str(out), p, settings) for p in parts]
    seconds = {}
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        for part, s in pool.map(run_part, jobs):
            seconds[str(part)] = s
            print(f"{'원본 가속도' if part == 'raw' else f'시드 {part}'}: "
                  + (f"{s:.1f}초" if s else "저장된 결과 사용"), flush=True)
    return seconds


# --- 완료 기준 1~5 (시드 0) ---

def check_stage5_equality(windows, library, seed0):
    """상태, 창별 점수, 혼동행렬, 가중치 오차 진단이 5단계와 비트까지 같은지 본다."""
    metrics = read_json(STAGE5_DIR / "metrics.json")
    names = {"pinv": "pinv", "ridge": "ridge_1"}
    saved = {}
    for old in names:
        with open(STAGE5_DIR / f"predictions_{old}.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))[1:]
        saved[old] = np.array([[float(x) if x else np.nan for x in row] for row in rows])
    same = {"states": True, "scores": True, "confusion": True, "weight_noise": True}
    for d, entry, old_fold in zip(DRIVES, seed0["conditions"]["A"], metrics["folds"]):
        X = library.states("A", 0, d)
        same["states"] &= np.array_equal(X, load_case(d)["mean"], equal_nan=True)
        _, scores = evaluate_fold(X, windows.label, windows.drive, d)
        for old, new in names.items():
            table = saved[old][saved[old][:, 0] == d]
            same["scores"] &= np.array_equal(scores[new], table[:, 4:7], equal_nan=True)
            same["confusion"] &= entry["readouts"][new]["confusion"] == old_fold[old]["confusion"]
            for level, counts in zip(NOISE_LEVELS, entry["readouts"][new]["noisy_correct"]):
                accuracy = np.array(counts) / entry["n_test"]
                same["weight_noise"] &= old_fold[old]["noise_accuracy"][str(level)] == {
                    "mean": float(accuracy.mean()), "std": float(accuracy.std(ddof=1))}
    return {k: bool(v) for k, v in same.items()}


def check_memoryless(windows, library, seed0):
    """창 20개에서 slot 순서를 섞어 B의 전류가 전압만의 함수인지, A는 그렇지 않은지 본다."""
    device, I0_uA = MPBTFT(), load_initial_current()
    encoder = library.encoder("B", 0, 1)
    acc = windows.acc[np.linspace(0, len(windows.acc) - 1, 20).astype(int)]
    states, step = memoryless_states(encoder, device, I0_uA, acc)
    V = encoder.transform(acc).V
    order = np.random.default_rng(0).permutation(V.shape[1])
    shuffled = device.step(V[:, order], I0_uA).I_next
    kept = device.run(np.moveaxis(V, 1, 0), I0_uA).I
    kept_shuffled = device.run(np.moveaxis(V[:, order], 1, 0), I0_uA).I
    values, inverse = np.unique(V, return_inverse=True)
    by_voltage = device.step(values, I0_uA).I_next[inverse].reshape(V.shape)
    return {
        "shuffled_slots_give_same_currents": bool(np.array_equal(shuffled, step.I_next[:, order])),
        "current_is_function_of_voltage_only": bool(np.array_equal(by_voltage, step.I_next)),
        "control_condition_A_depends_on_order": bool((kept_shuffled != kept[order]).any()),
        "stored_mean_matches": bool(np.array_equal(
            states.mean(axis=1), library.states("B", 0, 1)[
                np.linspace(0, len(windows.acc) - 1, 20).astype(int)])),
    }, {c: sorted({f["n_unique_features"] for f in seed0["conditions"][c]}) for c in CONDITIONS}


def check_selection(windows, library, seed0, raw):
    """평가 주행의 특징과 정답을 바꾸거나 지워도 안쪽 검증 점수와 선택이 같은지 본다."""
    out = {}
    for c in CONDITIONS + RAW_MODELS:
        same, separate, control = True, True, False
        folds = (raw if c in RAW_MODELS else seed0)["conditions"][c]
        for d, entry in zip(DRIVES, folds):
            X = raw_features(windows, c) if c in RAW_MODELS else library.states(c, 0, d)
            X, label, test = X.copy(), windows.label.copy(), windows.drive == d
            rng = np.random.default_rng(d)
            X[test] = rng.normal(0.0, 1e3, X[test].shape)
            label[test] = rng.integers(0, 3, test.sum())
            same &= inner_validation(X, label, windows.drive, d) == entry["inner_validation"]
            separate &= d not in entry["inner_validation"]["drives"]
            if d == 1:  # 훈련 주행의 정답을 바꾸면 점수가 달라져야 비교에 의미가 있다
                label[windows.drive == 2] = 0
                control = (inner_validation(X, label, windows.drive, d)
                           != entry["inner_validation"])
        out[c] = {"unchanged": bool(same), "test_drive_not_used": bool(separate),
                  "control_changed_training_label_changes_scores": bool(control)}
    return out


def check_counts(results):
    """모든 조건, 판독층, 시드에서 평가 창이 10,523개인지 본다."""
    return all(sum(np.sum(f["readouts"][r]["confusion"]) for f in folds) == 10_523
               for result in results for folds in result["conditions"].values() for r in READOUTS)


def check_masks():
    """모든 시드에서 A의 -3, -1이 C의 -1, +1에 대응하는지 본다."""
    return all(np.array_equal(np.where(make_mask(s, levels=LEVELS["A"]) == -3.0, -1.0, 1.0),
                              make_mask(s, levels=LEVELS["C"])) for s in SEEDS)


def check_seed0(zip_path, states_dir, out):
    windows = load_pvs(zip_path)
    library = StateLibrary(windows, states_dir)
    seed0, raw = read_json(out / "seeds" / "seed_0.json"), read_json(out / "seeds" / "raw.json")
    equality = check_stage5_equality(windows, library, seed0)
    memoryless, unique = check_memoryless(windows, library, seed0)
    selection = check_selection(windows, library, seed0, raw)
    checks = {
        "1_seed0_A_equals_stage5": {"passed": all(equality.values()), **equality},
        "2_B_has_no_memory": {"passed": all(memoryless.values()), **memoryless,
                              "n_unique_features": unique},
        "3_A_and_C_patterns_match_all_seeds": {"passed": check_masks()},
        "4_evaluated_windows_10523": {"passed": check_counts([seed0, raw])},
        "5_alpha_selection_ignores_test_drive": {
            "passed": all(all(v.values()) for v in selection.values()), **selection}}
    write_json(out / "checks_seed0.json", checks)
    return checks


# --- 요약 ---

def combine(folds, names):
    """평가 경우마다 정한 판독층(names)의 결과를 합쳐 10,523개 창의 지표를 만든다."""
    chosen = [f["readouts"][n] for f, n in zip(folds, names)]
    confusion = np.sum([c["confusion"] for c in chosen], axis=0)
    label, prediction = np.nonzero(np.ones_like(confusion))
    prediction = np.where(prediction == 3, -1, prediction)
    m = evaluate(np.repeat(label, confusion.ravel()), np.repeat(prediction, confusion.ravel()))
    noisy = np.sum([c["noisy_correct"] for c in chosen], axis=0) / m["n_windows"]
    for level, values in zip(NOISE_LEVELS, noisy):
        m[f"noise_{level:g}"] = float(values.mean())
        m[f"noise_{level:g}_repeat_std"] = float(values.std(ddof=1))
    m["max_abs_weight"] = max(c["max_abs_weight"] for c in chosen)
    return m


def selected_names(folds, rule):
    return [RIDGES[pick_alpha(f["inner_validation"][RULES[rule]])] for f in folds]


def spread(values):
    """시드별 값의 평균과 표준편차. 값이 하나이면 표준편차가 없다."""
    values = np.asarray(values, float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "min": float(values.min()), "max": float(values.max())}


def summarize(results, raw):
    """results는 시드 순서의 시드별 결과. (요약, 시드별 지표)를 돌려준다."""
    all_readouts = READOUTS + tuple(RULES)
    seeds = [r["seed"] for r in results]
    table, metrics = {}, {}
    for c in CONDITIONS + RAW_MODELS:
        runs = [raw["conditions"][c]] if c in RAW_MODELS else [r["conditions"][c] for r in results]
        everything = [f for folds in runs for f in folds]
        info = {"n_features": everything[0]["n_features"],
                "n_unique_features": sorted({f["n_unique_features"] for f in everything}),
                "diverged_windows_per_case": [min(f["n_diverged_all"] for f in everything),
                                              max(f["n_diverged_all"] for f in everything)],
                "diverged_test_windows_per_seed":
                    [f(sum(x["n_diverged_test"] for x in folds) for folds in runs) for f in (min, max)],
                "condition_number": [min(f["diagnostics"]["condition_number"] for f in everything),
                                     max(f["diagnostics"]["condition_number"] for f in everything)],
                "pinv_removed_singular_values": sorted(
                    {f["diagnostics"]["pinv_removed_singular_values"] for f in everything}),
                "readouts": {}, "alpha_selection": {}}
        for r in all_readouts:
            names = [selected_names(folds, r) if r in RULES else [r] * len(folds) for folds in runs]
            ms = metrics[c, r] = [combine(folds, n) for folds, n in zip(runs, names)]
            info["readouts"][r] = {
                **{k: spread([m[k] for m in ms]) for k in
                   ("accuracy", "macro_f1", "noise_0.01", "noise_0.05", "max_abs_weight")},
                "recall": [spread([m["recall"][i] for m in ms]) for i in range(3)],
                "confusion_total": np.sum([m["confusion"] for m in ms], axis=0).tolist()}
            if r in RULES:
                flat = [n for x in names for n in x]
                info["alpha_selection"][r] = {n: flat.count(n) for n in RIDGES}
        table[c] = info
    differences = {}
    for a, b in SEEDED_PAIRS:
        for r in all_readouts:
            for k in ("accuracy", "macro_f1"):
                d = [x[k] - y[k] for x, y in zip(metrics[a, r], metrics[b, r])]
                differences.setdefault(f"{a}-{b}", {}).setdefault(r, {})[k] = {
                    **spread(d), "n_seeds_A_higher": int(np.sum(np.array(d) > 0)), "n_seeds": len(d)}
    return {"seeds": seeds, "conditions": table, "differences": differences}, metrics


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write_summary_tables(out, summary):
    columns = ("accuracy", "macro_f1", "noise_0.01", "noise_0.05")
    roads = ("asphalt", "cobblestone", "dirt")
    write_csv(out / "comparison_table.csv",
              ("condition", "readout") + tuple(f"{k}_{x}" for k in columns + tuple(
                  f"recall_{road}" for road in roads) for x in ("mean", "std"))
              + ("diverged_windows_min", "diverged_windows_max"),
              [(c, r, *(m[x] for m in [v[k] for k in columns] + v["recall"] for x in ("mean", "std")),
                *info["diverged_windows_per_case"])
               for c, info in summary["conditions"].items() for r, v in info["readouts"].items()])
    fields = ("mean", "std", "min", "max", "n_seeds_A_higher", "n_seeds")
    write_csv(out / "condition_differences.csv", ("difference", "readout", "metric") + fields,
              [(pair, r, k, *(d[x] for x in fields)) for pair, by_readout in
               summary["differences"].items() for r, v in by_readout.items() for k, d in v.items()])


def write_tables(out, results, raw, summary, metrics):
    write_summary_tables(out, summary)
    seeds = [r["seed"] for r in results]
    write_csv(out / "seed_results.csv",
              ("condition", "seed", "readout", "n_windows", "n_correct", "n_diverged", "accuracy",
               "macro_f1", "recall_asphalt", "recall_cobblestone", "recall_dirt", "accuracy_noise_1pct",
               "accuracy_noise_1pct_repeat_std", "accuracy_noise_5pct",
               "accuracy_noise_5pct_repeat_std", "max_abs_weight"),
              [(c, "" if c in RAW_MODELS else seeds[i], r, m["n_windows"], m["n_correct"],
                m["n_diverged"], m["accuracy"], m["macro_f1"], *m["recall"], m["noise_0.01"],
                m["noise_0.01_repeat_std"], m["noise_0.05"], m["noise_0.05_repeat_std"],
                m["max_abs_weight"]) for (c, r), ms in metrics.items() for i, m in enumerate(ms)])
    cases = [(c, "" if r["seed"] is None else r["seed"], f) for r in results + [raw]
             for c, folds in r["conditions"].items() for f in folds]
    write_csv(out / "fold_results.csv",
              ("condition", "seed", "test_drive", "readout", "n_train", "n_test", "n_diverged_all",
               "n_diverged_test", "n_unique_features", "condition_number",
               "pinv_removed_singular_values", "n_correct", "accuracy", "accuracy_noise_1pct",
               "accuracy_noise_5pct", "max_abs_weight"),
              [(c, s, f["test_drive"], r, f["n_train"], f["n_test"], f["n_diverged_all"],
                f["n_diverged_test"], f["n_unique_features"], f["diagnostics"]["condition_number"],
                f["diagnostics"]["pinv_removed_singular_values"], int(np.trace(x["confusion"])),
                np.trace(x["confusion"]) / f["n_test"],
                *(np.mean(n) / f["n_test"] for n in x["noisy_correct"]), x["max_abs_weight"])
               for c, s, f in cases for r, x in f["readouts"].items()])
    write_csv(out / "alpha_selection.csv",
              ("condition", "seed", "test_drive", "rule", "alpha", "test_accuracy",
               "n_validation_windows") + tuple(f"validation_{n}" for n in RIDGES),
              [(c, s, f["test_drive"], rule, ALPHAS[i],
                np.trace(f["readouts"][RIDGES[i]]["confusion"]) / f["n_test"],
                f["inner_validation"]["n_windows"],
                *(v / f["inner_validation"]["n_windows"]
                  / (SELECT_REPEATS if rule == "select_noise" else 1)
                  for v in f["inner_validation"][key]))
               for c, s, f in cases for rule, key in RULES.items()
               for i in [pick_alpha(f["inner_validation"][key])]])


def add_timing(out, run):
    """실행할 때마다 한 줄씩 더한다. 이어서 실행했으면 전체 시간은 wall_seconds의 합이다."""
    path = out / "timing.json"
    runs = read_json(path)["runs"] if path.is_file() else []
    runs.append(run)
    write_json(path, {"total_wall_seconds": sum(x["wall_seconds"] for x in runs), "runs": runs})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--states", type=Path, default=LIBRARY_DIR)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed0-only", action="store_true", help="시드 0의 확인까지만 한다")
    parser.add_argument("--rerun-seed", type=int,
                        help="상태와 이 시드만 계산하고 끝낸다. --out과 --states를 새 폴더로 준다")
    args = parser.parse_args()
    (args.out / "seeds").mkdir(parents=True, exist_ok=True)
    settings = make_settings(args.zip_path)

    start = time.perf_counter()
    run = {"workers": args.workers}
    try:
        run_all(args, settings, run)
    finally:
        run["wall_seconds"] = time.perf_counter() - start
        add_timing(args.out, run)


def run_all(args, settings, run):
    """걸린 시간을 run에 적으면서 상태 계산부터 요약까지 진행한다."""
    common = args.zip_path, args.states, args.out, settings, args.workers
    start = time.perf_counter()
    run["state_seconds"] = build_library(args.zip_path, args.states, args.workers)
    run["states_wall_seconds"] = time.perf_counter() - start
    if args.rerun_seed is not None:
        run["part_seconds"] = run_parts([args.rerun_seed], *common)
        return

    run["part_seconds"] = run_parts([0, "raw"], *common)
    start = time.perf_counter()
    checks = check_seed0(args.zip_path, args.states, args.out)
    run["checks_wall_seconds"] = time.perf_counter() - start
    for name, c in checks.items():
        print(f"{name}: {'통과' if c['passed'] else '실패'}", flush=True)
    if not all(c["passed"] for c in checks.values()):
        raise SystemExit("완료 기준을 통과하지 못해 멈춥니다. checks_seed0.json을 확인하세요.")
    if args.seed0_only:
        return

    run["part_seconds"] |= run_parts(SEEDS[1:], *common)
    results = [read_json(args.out / "seeds" / f"seed_{s}.json") for s in SEEDS]
    raw = read_json(args.out / "seeds" / "raw.json")
    if not check_counts(results + [raw]):
        raise SystemExit("평가 창의 합계가 10,523개가 아닌 조건이 있습니다.")
    summary, metrics = summarize(results, raw)
    write_json(args.out / "summary.json", summary)
    write_tables(args.out, results, raw, summary, metrics)
    write_json(args.out / "config.json", {**settings, "seeds": SEEDS})


if __name__ == "__main__":
    main()
