"""6-2단계: 마스크 값, 길이, 소자 수, 가중치 연결 방식의 비교와 구성 선택.

실행(저장소 최상위): python -m analog_rc.experiments.search_masks <PVS_ACC_DATA.zip>

순서는 1차 시드 0 → 완료 기준 확인 → 1차 나머지 → 2차 → 구성 선택 → 최종 확인 → 전체 확인과
표 → 시드 0 재계산이다. 시드 0의 확인에 실패하면 멈춘다. 결과는 끝난 것부터 저장하므로 끊기면
같은 명령으로 이어서 실행한다. --seed0-only는 확인까지만 한다.

학습, alpha 후보와 선택, 오차 진단은 6단계의 evaluate_fold, inner_validation, pinv_validation을
그대로 쓴다. 선택 점수는 내부 검증에서 가중치에 1% 오차를 넣은 규칙 (나) Ridge의 정확도다.
평가 점수는 선택에 쓰지 않는다. 내부 검증은 바깥쪽 평가 경우의 상태를 그대로 쓰므로 전압 변환
기준에 안쪽 검증 묶음이 포함된다. 바깥쪽 평가 묶음은 포함되지 않는다.

결과는 private/results/stage6_2/에 둔다.
  parts/<구성>_<시드>.json  경우별 원자료
  checks_seed0.json, checks_all.json, check_rerun.json  완료 기준
  selection.json            1차와 2차 점수, (a)와 (b)의 선택
  first_comparison.csv, second_comparison.csv, final_check.csv  비교표
  hardware.csv              구성별 하드웨어 표
  selection_results.csv     (a)와 (b)의 평가 결과
  confusion.csv, seed_results.csv, fold_results.csv, config.json, timing.json
"""
import argparse
import ctypes
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..data import load_pvs
from ..device import MPBTFT
from ..params import PRIVATE_DIR
from ..readout import fit_fold, is_diverged
from ..reservoir import Reservoir, load_initial_current
from . import compare_conditions as first
from . import compare_extensions as second
from .compare_conditions import (ALPHAS, RIDGES, SEEDS, SELECT_REPEATS, combine, evaluate_fold,
                                 inner_validation, pick_alpha, read_json, spread, write_csv,
                                 write_json)
from .compare_extensions import (ALL_PATTERNS_LABEL, BLAS_THREADS, N_WINDOWS, as_json, names_of,
                                 pinv_validation)
from .extension_states import UNITS, fit_encoder, group_labels
from .mask_search_states import (FAMILIES, METHODS, Config, config_mask, features, fetft_count,
                                 first_configs, fits_sample, group_states, n_features, sample_ms,
                                 second_configs, slot_mean)

RESULTS_DIR = PRIVATE_DIR / "results" / "stage6_2"
FIRST_SEEDS = SEEDS[:5]
ALWAYS = "signed"  # 2차에 항상 넣는 마스크 값
MARGIN = 0.005     # 최고 점수에서 이 이내면 FeTFT가 적은 구성을 고른다
SHOWN = ("pinv", "select_noise")
FINAL = (("F3", "carry", "drive"), ("G2", "window", "vehicle"), ("G3", "window", "environment"))
SCALES = (2.0, 3.0, 0.1)  # 2는 완료 기준, 나머지는 2의 거듭제곱이 아닐 때의 참고


def seeds_of(config, seeds):
    """가능한 패턴을 모두 쓰는 구성은 시드 0만 계산한다."""
    return tuple(s for s in seeds if s == 0) if config.all_patterns else tuple(seeds)


# --- 구성 하나의 계산 ---

def changed_test_validation(windows, mask, unit, g, X, device, I0_uA):
    """평가 묶음의 가속도와 정답을 바꾸고 전압 변환부터 다시 한 (방식별 안쪽 검증, 기준이 같은지)."""
    group = group_labels(windows.drive, unit)
    test, rng = group == g, np.random.default_rng(g)
    acc, label = windows.acc.copy(), windows.label.copy()
    acc[test] *= -10.0
    label[test] = rng.integers(0, 3, test.sum())
    encoder = fit_encoder(windows._replace(acc=acc), mask, UNITS[unit][g])
    X = X.copy()
    X[test] = Reservoir(encoder, device, I0_uA).run(acc[test]).mean
    length = mask.shape[2]
    return {str(m): inner_validation(features(X, length, m), label, group, g) for m in METHODS}, encoder


def compute_part(windows, config, seed, groups=None, device=None, I0_uA=None):
    """한 구성과 시드의 평가 묶음별 결과. 두 방식은 같은 상태를 쓴다."""
    device = MPBTFT() if device is None else device
    I0_uA = load_initial_current() if I0_uA is None else I0_uA
    unit = config.unit
    groups = tuple(UNITS[unit]) if groups is None else tuple(groups)
    mask, group, folds = config_mask(config, seed), group_labels(windows.drive, unit), []
    states = group_states(windows, mask, config.reset, unit, groups, device, I0_uA)
    for g in groups:
        s = states[g]
        entry = {"group": g, "out_of_range": s.out_of_range, "updates": s.updates}
        for m in METHODS:
            X = features(s.X, config.length, m)
            entry[str(m)] = {"fold": evaluate_fold(X, windows.label, group, g)[0],
                             "pinv_validation": pinv_validation(X, windows.label, group, g)}
        if config.reset == "window":
            changed, encoder = changed_test_validation(windows, mask, unit, g, s.X, device, I0_uA)
            entry["changed_test"] = {
                "voltage_range_unchanged": bool(np.array_equal(encoder.z_min, s.encoder.z_min)
                                                and np.array_equal(encoder.z_max, s.encoder.z_max)),
                "inner_validation": changed}
        folds.append(entry)
    return {**config._asdict(), "seed": seed, "folds": folds}


def make_settings(zip_path):
    base = first.make_settings(zip_path)
    del base["condition_mask_levels"]
    base["alpha_selection"]["inner_split"] = "평가 묶음을 뺀 나머지에서 같은 단위로 하나씩 검증"
    base["alpha_selection"]["limitation"] = (
        "전압 변환 기준에 안쪽 검증 묶음이 포함된다. 평가 묶음은 포함되지 않는다.")
    return as_json({
        **base, "stage": "6-2", "families": {k: f._asdict() for k, f in FAMILIES.items()},
        "units": {u: {str(g): d for g, d in groups.items()} for u, groups in UNITS.items()},
        "first_seeds": FIRST_SEEDS, "second_seeds": SEEDS, "blas_threads": BLAS_THREADS,
        "excluded_patterns": {"N = 2^M - 2": "값이 모두 같은 마스크", "-1/0/+1": "값이 모두 0인 마스크"},
        "method_2": "표준화하기 전에 소자마다 slot M개의 전류를 평균",
        "selection": {
            "score": "내부 검증에서 가중치 1% 오차를 넣은 규칙 (나) Ridge의 정확도. 시드 평균, "
                     "(b)와 1차는 9개 경우의 단순 평균",
            "margin": MARGIN, "order": "FeTFT 수, M, 값의 종류, 높은 점수",
            "always_included": FAMILIES[ALWAYS].name,
            "candidates": "두 방식이 고른 마스크 값과 항상 넣는 값의 2차 구성 전체",
            "a": "1차 마스크 값과 2차 구성을 모두 그 평가 경우의 내부 검증만으로 고른다",
            "b_limitation": "모든 주행이 선택에 간접적으로 들어간다"}})


# --- 저장과 이어 하기 ---

_windows = None


def disable_efficiency_mode():
    """Windows가 뒤에서 도는 이 프로세스를 저전력 코어로 보내지 않게 한다. 속도에만 영향이 있다."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                                 ctypes.c_uint]
        state = (ctypes.c_uint * 3)(1, 1, 0)  # 버전, 실행 속도 제한 항목, 제한하지 않음
        kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, state, ctypes.sizeof(state))


def _start_worker(zip_path):
    global _windows
    disable_efficiency_mode()
    _windows = load_pvs(zip_path)


def part_path(out, config, seed, groups=None):
    c = config
    extra = "" if groups is None else "_only" + "".join(map(str, groups))
    return (Path(out) / "parts" /
            f"{c.family}_M{c.length}_N{c.n_devices}_{c.reset}_{c.unit}_{seed}{extra}.json")


def run_part(job):
    """결과 파일 하나를 계산한다. 이미 있으면 0초를 돌려준다."""
    out, settings, config, seed, groups = job
    path = part_path(out, config, seed, groups)
    if path.is_file() and read_json(path)["settings"] == settings:
        return path.stem, 0.0
    start = time.perf_counter()
    with threadpool_limits(BLAS_THREADS, "blas"):
        result = compute_part(_windows, config, seed, groups)
    write_json(path, {"settings": settings, **result})
    return path.stem, time.perf_counter() - start


def run_parts(jobs, zip_path, out, settings, workers):
    """jobs는 (구성, 시드, 평가 묶음 또는 None)의 목록이다."""
    (Path(out) / "parts").mkdir(parents=True, exist_ok=True)
    jobs = sorted(dict.fromkeys(jobs), key=lambda j: -j[0].length * j[0].n_devices)  # 큰 것부터
    seconds = {}
    with ProcessPoolExecutor(min(workers, max(len(jobs), 1)), initializer=_start_worker,
                             initargs=(str(zip_path),)) as pool:
        futures = [pool.submit(run_part, (str(out), settings, *j)) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            name, s = f.result()
            seconds[name] = s
            print(f"[{i}/{len(jobs)}] {name}: " + (f"{s:.1f}초" if s else "저장된 결과 사용"), flush=True)
    return seconds


def load_runs(out, config, seeds, groups=None):
    return [read_json(part_path(out, config, s, groups)) for s in seeds_of(config, seeds)]


# --- 선택 ---

def noise_score(validation):
    """규칙 (나)가 고른 alpha의, 1% 오차를 넣은 내부 검증 정확도."""
    noisy = validation["noisy_correct"]
    return noisy[pick_alpha(noisy)] / validation["n_windows"] / SELECT_REPEATS


def case_scores(runs, method, changed=False):
    """평가 경우 → 시드 평균 점수. changed이면 평가 주행을 바꾼 뒤의 내부 검증을 쓴다."""
    out = {}
    for run in runs:
        for f in run["folds"]:
            v = (f["changed_test"] if changed else f[str(method)]["fold"])["inner_validation"]
            out.setdefault(f["group"], []).append(noise_score(v[str(method)] if changed else v))
    return {g: float(np.mean(v)) for g, v in out.items()}


def choose_family(scores):
    """scores는 구성 → 점수(1차 구성만). M=3과 M=4의 평균이 가장 높은 마스크 값. 같으면 앞의 것."""
    means = {f: float(np.mean([scores[c] for c in first_configs((f,))])) for f in FAMILIES}
    return max(means, key=means.get), means


def choose_config(scores, method):
    """최고 점수에서 MARGIN 이내인 구성 가운데 FeTFT 수, M, 값의 종류가 차례로 가장 적은 것."""
    limit = max(scores.values()) - MARGIN - 1e-12
    near = [c for c in scores if scores[c] >= limit]
    return min(near, key=lambda c: (fetft_count(c, method), c.length, FAMILIES[c.family].n_kinds,
                                    -scores[c])), near


def ordered_families(chosen):
    """고른 값들과 항상 넣는 값의 합집합을 FAMILIES 순서로."""
    return tuple(f for f in FAMILIES if f in set(chosen) | {ALWAYS})


def select_families(first_runs, changed=False):
    """(전체 평균으로 고른 마스크 값, 평가 경우별로 고른 마스크 값, 1차 점수)."""
    by_case = {m: {c: case_scores(r, m, changed) for c, r in first_runs.items()} for m in METHODS}
    average = {m: {c: float(np.mean(list(s.values()))) for c, s in by_case[m].items()} for m in METHODS}
    overall = {m: choose_family(average[m])[0] for m in METHODS}
    groups = list(UNITS["drive"])
    cases = {g: {m: choose_family({c: s[g] for c, s in by_case[m].items()})[0] for m in METHODS}
             for g in groups}
    return overall, cases, average


def extra_jobs(overall, cases):
    """2차에 없는 마스크 값을 고른 평가 경우만 따로 계산할 작업: 마스크 값 → 평가 묶음."""
    have, out = ordered_families(overall.values()), {}
    for g, chosen in cases.items():
        for f in ordered_families(chosen.values()):
            if f not in have:
                out.setdefault(f, []).append(g)
    return {f: tuple(g) for f, g in out.items()}


def select_configs(second_runs, overall, cases, changed=False):
    """(a) 평가 경우별 선택과 (b) 평균 선택. second_runs는 구성 → 결과(추가 계산 포함)."""
    scores = {m: {c: case_scores(r, m, changed) for c, r in second_runs.items()} for m in METHODS}
    average = {m: {c: float(np.mean(list(scores[m][c].values())))
                   for c in second_configs(ordered_families(overall.values()))} for m in METHODS}
    b = {m: choose_config(average[m], m) for m in METHODS}
    a, a_common = {}, {}
    for m in METHODS:
        a[m] = {g: choose_config({c: scores[m][c][g] for c in second_configs(
            ordered_families(cases[g].values()))}, m)[0] for g in cases}
        a_common[m] = {g: choose_config({c: scores[m][c][g] for c in average[m]}, m)[0] for g in cases}
    return a, a_common, b, average


# --- 완료 기준 ---

def equal_to_stage6b(out, seeds):
    """-3/-1과 -1/+1의 방식 1 결과(평가, 내부 검증, 가중치 오차)가 6단계 후반부와 같은지."""
    found = {}
    for family in ("negative", "signed"):
        for length, name in ((3, "M3N8"), (4, "N8")):
            for s in seeds_of(Config(family, length, 8), seeds):
                new = read_json(part_path(out, Config(family, length, 8), s))["folds"]
                old = read_json(second.part_path(second.RESULTS_DIR, name, family, s))
                found[f"{family}_M{length}_N8_{s}"] = (
                    [f["1"]["fold"] for f in new] == old["folds"]
                    and [f["1"]["pinv_validation"] for f in new] == old["pinv_validation"])
    return {"passed": all(found.values()), "n_compared": len(found), **found}


def tied_readout(readout2, standard1, standard2, length):
    """방식 2의 판독층을, slot마다 전류 가중치가 같은 방식 1의 판독층으로 바꾼다."""
    per_current = readout2.W / standard2.std[:, None] / length  # 전류 1 uA에 곱하는 가중치
    W = np.repeat(per_current, length, axis=0) * standard1.std[:, None]
    return readout2._replace(W=W)


def check_methods(windows, config, X, encoder, device, I0_uA, g=1):
    """방식 2의 특징과 점수를 방식 1에서 따로 구한 값과 비교한다."""
    M, X2 = config.length, slot_mean(X, config.length)
    by_hand = np.stack([sum(X[:, i * M + k] for k in range(M)) / M for i in range(X2.shape[1])], axis=1)
    pick = np.flatnonzero(~is_diverged(X))[::len(X) // 20]
    states = Reservoir(encoder, device, I0_uA).run(windows.acc[pick], return_states=True).states
    raw = states.reshape(len(pick), -1, X2.shape[1], M).mean(axis=(1, 3))
    ok = ~is_diverged(X)
    f1, f2 = (fit_fold(x, windows.label, windows.drive, g) for x in (X, X2))
    out = {"feature_error_uA": float(np.abs(by_hand[ok] - X2[ok]).max()),
           "feature_error_from_all_currents_uA": float(np.abs(raw - X2[pick]).max()),
           "same_diverged_windows": bool(np.array_equal(is_diverged(X), is_diverged(X2))),
           "scores": {}}
    test = f1.test & ok
    for r, readout in f2.readouts.items():
        a = readout.scores(f2.standardizer.transform(X2[test]))
        b = tied_readout(readout, f1.standardizer, f2.standardizer, M).scores(
            f1.standardizer.transform(X[test]))
        free = f1.readouts[r].scores(f1.standardizer.transform(X[test]))
        out["scores"][r] = {"max_error": float(np.abs(a - b).max()),
                            "same_prediction": bool(np.array_equal(a.argmax(1), b.argmax(1))),
                            "control_free_weights_differ": float(np.abs(a - free).max())}
    out["passed"] = (out["same_diverged_windows"] and out["feature_error_uA"] < 1e-9
                     and out["feature_error_from_all_currents_uA"] < 1e-9
                     and all(s["max_error"] < 1e-6 and s["same_prediction"] and
                             s["control_free_weights_differ"] > 1e-3 for s in out["scores"].values()))
    return out


def check_scale(windows, mask, X, encoder, device, I0_uA):
    """마스크에 양수를 곱하고 변환 기준부터 다시 정했을 때 전압, 전류, 상태의 최대 차이."""
    diverged = np.flatnonzero(is_diverged(X))[:50]
    pick = np.union1d(np.linspace(0, len(X) - 1, 300).astype(int), diverged)
    acc = windows.acc[pick]
    V = encoder.transform(acc).V
    base = device.run(np.moveaxis(V, 1, 0), I0_uA)
    out = {}
    for k in SCALES:
        scaled = fit_encoder(windows, mask * k, UNITS["drive"][1])
        V2 = scaled.transform(acc).V
        run = device.run(np.moveaxis(V2, 1, 0), I0_uA)
        ok = ~base.diverged & ~run.diverged
        out[f"{k:g}"] = {
            "voltage_identical": bool(np.array_equal(V, V2)),
            "max_voltage_error_V": float(np.abs(V - V2).max()),
            "current_identical": bool(np.array_equal(base.I, run.I, equal_nan=True)),
            "max_current_error_uA": float(np.abs(base.I - run.I)[:, ok].max()),
            "same_divergence": bool(np.array_equal(base.diverged_slot, run.diverged_slot))}
    # 완료 기준인 2배는 창 전체의 상태도 비교한다.
    full = Reservoir(fit_encoder(windows, mask * 2.0, UNITS["drive"][1]), device, I0_uA).run(windows.acc)
    out["all_windows_mean_state_identical_x2"] = bool(np.array_equal(full.mean, X, equal_nan=True))
    two = out["2"]
    out["passed"] = (two["max_voltage_error_V"] < 1e-12 and two["max_current_error_uA"] < 1e-9
                     and two["same_divergence"] and out["all_windows_mean_state_identical_x2"])
    return out


def check_job(job):
    """1차 구성 하나(시드 0, PVS 1 평가)의 완료 기준 2와 3, 그리고 5의 대조 확인."""
    out, config = job
    with threadpool_limits(BLAS_THREADS, "blas"):
        device, I0_uA, windows = MPBTFT(), load_initial_current(), _windows
        mask = config_mask(config, 0)
        s = group_states(windows, mask, "window", "drive", (1,), device, I0_uA)[1]
        label = windows.label.copy()
        label[windows.drive == 2] = 0  # 훈련 주행의 정답을 바꾸면 점수가 달라져야 한다
        saved = read_json(part_path(out, config, 0))["folds"][0]
        control = all(inner_validation(features(s.X, config.length, m), label, windows.drive, 1)
                      != saved[str(m)]["fold"]["inner_validation"] for m in METHODS)
        return config.label, {"methods": check_methods(windows, config, s.X, s.encoder, device, I0_uA),
                              "scale": check_scale(windows, mask, s.X, s.encoder, device, I0_uA),
                              "control_changed_training_label_changes_validation": bool(control)}


def check_counts(runs):
    """모든 결과 파일, 방식, 판독층에서 평가 창이 10,523개인지 본다."""
    bad = [f"{r['family']}_M{r['length']}_N{r['n_devices']}_{r['reset']}_{r['unit']}_{r['seed']}"
           for r in runs if any(
               sum(np.sum(f[str(m)]["fold"]["readouts"][k]["confusion"]) for f in r["folds"]) != N_WINDOWS
               for m in METHODS for k in ("pinv",) + RIDGES)]
    return {"passed": not bad, "n_checked": len(runs), "failed": bad}


def check_unchanged(runs):
    """평가 묶음을 바꾼 뒤에도 전압 변환 기준, 안쪽 검증 점수, alpha 선택이 같은지 본다."""
    folds = [f for r in runs if r["reset"] == "window" for f in r["folds"]]
    pairs = [(f["changed_test"]["inner_validation"][str(m)], f[str(m)]["fold"]["inner_validation"])
             for f in folds for m in METHODS]
    out = {"voltage_range_unchanged": all(f["changed_test"]["voltage_range_unchanged"] for f in folds),
           "inner_validation_unchanged": all(a == b for a, b in pairs),
           "alpha_unchanged": all(pick_alpha(a["noisy_correct"]) == pick_alpha(b["noisy_correct"])
                                  for a, b in pairs),
           "test_group_not_validated": all(
               f["group"] not in f[str(m)]["fold"]["inner_validation"]["drives"]
               for f in folds for m in METHODS)}
    return {"passed": all(out.values()), "n_cases": len(folds), **out}


def check_seed0(zip_path, out, workers):
    configs = first_configs()
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(str(zip_path),)) as pool:
        details = dict(pool.map(check_job, [(str(out), c) for c in configs]))
    runs = [read_json(part_path(out, c, 0)) for c in configs]
    unchanged = check_unchanged(runs)
    control = all(d["control_changed_training_label_changes_validation"] for d in details.values())
    worst = {k: {x: max(d["scale"][k][x] for d in details.values())
                 for x in ("max_voltage_error_V", "max_current_error_uA")}
             for k in (f"{s:g}" for s in SCALES)}
    checks = {
        "1_equals_stage6b_seed0": equal_to_stage6b(out, (0,)),
        "2_method2_is_slot_mean": {
            "passed": all(d["methods"]["passed"] for d in details.values()),
            "max_feature_error_uA": max(max(d["methods"][k] for k in (
                "feature_error_uA", "feature_error_from_all_currents_uA")) for d in details.values()),
            "max_score_error": {r: max(d["methods"]["scores"][r]["max_error"] for d in details.values())
                                for r in ("pinv", "ridge")}},
        "3_mask_scale": {"passed": all(d["scale"]["passed"] for d in details.values()),
                         "x2_bit_identical": all(d["scale"]["2"]["voltage_identical"]
                                                 and d["scale"]["2"]["current_identical"]
                                                 for d in details.values()), "worst": worst},
        "4_evaluated_windows_10523": check_counts(runs),
        "5_selection_ignores_test_drive": {**unchanged, "passed": unchanged["passed"] and control,
                                           "control_training_label_matters": control},
        "details": {"passed": True, **details}}
    write_json(Path(out) / "checks_seed0.json", checks)
    return checks


# --- 표 ---

def fold_of(run, method, g):
    return next(f for f in run["folds"] if f["group"] == g)[str(method)]["fold"]


def run_metrics(run, method, readout):
    folds = [f[str(method)]["fold"] for f in run["folds"]]
    m = combine(folds, names_of(folds, readout))
    clean, noisy = [], []
    for f in run["folds"]:
        v = f[str(method)]["pinv_validation"] if readout == "pinv" else (
            f[str(method)]["fold"]["inner_validation"])
        i = pick_alpha(v["noisy_correct"]) if readout != "pinv" else None
        c, n = (v[k] if i is None else v[k][i] for k in ("correct", "noisy_correct"))
        clean.append(c / v["n_windows"])
        noisy.append(n / v["n_windows"] / SELECT_REPEATS)
    return {**m, "seed": run["seed"], "validation": float(np.mean(clean)),
            "validation_noise": float(np.mean(noisy))}


COLUMNS = ("accuracy", "macro_f1", "recall_asphalt", "recall_cobblestone", "recall_dirt",
           "accuracy_noise_1pct", "accuracy_noise_5pct", "validation_accuracy",
           "validation_accuracy_noise_1pct")


def values_of(m):
    return (m["accuracy"], m["macro_f1"], *m["recall"], m["noise_0.01"], m["noise_0.05"],
            m.get("validation"), m.get("validation_noise"))


def out_of_range_ratios(runs):
    """시드와 평가 경우마다, 갱신한 횟수 가운데 측정 범위 밖에서 갱신한 비율(훈련과 평가 창 전체)."""
    return [sum(f["out_of_range"]) / sum(f["updates"]) for r in runs for f in r["folds"]
            if f["updates"] is not None]


TABLE_HEADER = (("condition", "mask", "M", "N", "method", "readout", "n_features", "n_fetft", "n_seeds")
                + tuple(f"{k}_{x}" for k in COLUMNS for x in ("mean", "std"))
                + ("diverged_windows_per_case_min", "diverged_windows_per_case_max",
                   "diverged_test_windows_per_seed_min", "diverged_test_windows_per_seed_max",
                   "out_of_range_mean", "out_of_range_min", "out_of_range_max"))


def table_rows(table, condition="window"):
    """table은 구성 → 시드 순서의 결과."""
    rows = []
    for c, runs in table.items():
        ratio = out_of_range_ratios(runs)
        ratio = (np.mean(ratio), min(ratio), max(ratio)) if ratio else ("", "", "")
        for m in METHODS:
            folds = [f[str(m)]["fold"] for r in runs for f in r["folds"]]
            diverged = [f["n_diverged_all"] for f in folds]
            test = [sum(f[str(m)]["fold"]["n_diverged_test"] for f in r["folds"]) for r in runs]
            for readout in SHOWN:
                stats = [spread(v) for v in zip(*(values_of(run_metrics(r, m, readout)) for r in runs))]
                rows.append((condition, FAMILIES[c.family].name, c.length, c.n_devices, m, readout,
                             n_features(c, m), fetft_count(c, m), len(runs),
                             *(x for s in stats for x in (
                                 s["mean"], ALL_PATTERNS_LABEL if c.all_patterns else s["std"])),
                             min(diverged), max(diverged), min(test), max(test), *ratio))
    return rows


def hardware_rows(configs):
    return [(FAMILIES[c.family].name, c.length, c.n_devices, m, 3 * c.n_devices, n_features(c, m),
             fetft_count(c, m), 3 * c.n_devices * c.length, round(sample_ms(c), 1),
             "예" if fits_sample(c) else "아니요", "필요" if m == 1 else "불필요")
            for c in configs for m in METHODS]


def evaluate_selection(chosen, table, method):
    """평가 경우마다 고른 구성의 결과를 이어 붙인 시드별 지표. 시드 0만 있는 구성은 시드 0을 쓴다."""
    out = {r: [] for r in SHOWN}
    for s in SEEDS:
        folds = []
        for g, c in chosen.items():
            runs = {r["seed"]: r for r in table[c]}
            folds.append(fold_of(runs.get(s, runs[0]), method, g))
        for r in SHOWN:
            out[r].append(combine(folds, names_of(folds, r)))
    return out


def write_tables(out, first_runs, second_runs, extra_runs, final_runs, selection):
    write_csv(out / "first_comparison.csv", TABLE_HEADER, table_rows(first_runs))
    write_csv(out / "second_comparison.csv", TABLE_HEADER, table_rows(second_runs))
    b = selection["b"]
    write_csv(out / "final_check.csv", TABLE_HEADER,
              [x for name, _, _ in (("F1/G1", None, None),) + FINAL for x in table_rows(
                  {c: second_runs[c] for c in dict.fromkeys(b.values())} if name == "F1/G1"
                  else final_runs[name], name)])
    write_csv(out / "hardware.csv",
              ("mask", "M", "N", "method", "n_mpbtft", "n_features", "n_fetft", "reads_per_sample",
               "sample_time_ms", "fits_10ms", "mux"),
              hardware_rows(dict.fromkeys(list(first_runs) + list(second_runs))))
    rows, confusion, both = [], [], {**second_runs, **extra_runs}
    roads = ("asphalt", "cobblestone", "dirt")
    picks = [("a", m, selection["a"][m]) for m in METHODS]
    picks += [("a_common_candidates", m, selection["a_common"][m]) for m in METHODS]
    picks += [("b", m, {g: b[m] for g in UNITS["drive"]}) for m in METHODS]
    for name, m, chosen in picks:
        for r, ms in evaluate_selection(chosen, both, m).items():
            stats = [spread(v) for v in zip(*(values_of(x)[:7] for x in ms))]
            fixed = all(c.all_patterns for c in chosen.values())
            rows.append((name, m, r, *(x for s in stats for x in (
                s["mean"], ALL_PATTERNS_LABEL if fixed else s["std"]))))
            if name != "a_common_candidates":
                matrix = np.mean([x["confusion"] for x in ms], axis=0)
                confusion += [(name, m, r, roads[i], *map(float, matrix[i])) for i in range(3)]
    write_csv(out / "selection_results.csv", ("selection", "method", "readout") + tuple(
        f"{k}_{x}" for k in COLUMNS[:7] for x in ("mean", "std")), rows)
    for name, table in final_runs.items():
        for m in METHODS:
            for r in SHOWN:
                ms = [run_metrics(run, m, r)["confusion"] for run in table[b[m]]]
                confusion += [(name, m, r, roads[i], *map(float, np.mean(ms, axis=0)[i])) for i in range(3)]
    write_csv(out / "confusion.csv", ("condition", "method", "readout", "label", "predicted_asphalt",
                                      "predicted_cobblestone", "predicted_dirt", "diverged"), confusion)

    named = [("window", c, r) for c, runs in {**first_runs, **second_runs}.items() for r in runs]
    named += [(name, c, r) for name, t in final_runs.items() for c, runs in t.items() for r in runs]
    partial = [("a_extra", c, r) for c, runs in extra_runs.items() for r in runs]
    key = lambda n, c, r, m: (n, FAMILIES[c.family].name, c.length, c.n_devices, r["seed"], m)  # noqa: E731
    write_csv(out / "seed_results.csv",
              ("condition", "mask", "M", "N", "seed", "method", "readout") + COLUMNS + ("max_abs_weight",),
              [(*key(n, c, r, m), readout, *values_of(x), x["max_abs_weight"]) for n, c, r in named
               for m in METHODS for readout in SHOWN for x in [run_metrics(r, m, readout)]])
    rows = []
    for n, c, r in named + partial:
        for m in METHODS:
            for f in r["folds"]:
                x = f[str(m)]["fold"]
                v, p = x["inner_validation"], f[str(m)]["pinv_validation"]
                i = pick_alpha(v["noisy_correct"])
                scores = {"pinv": (p["correct"], p["noisy_correct"]),
                          "select_noise": (v["correct"][i], v["noisy_correct"][i])}
                for readout, name in (("pinv", "pinv"), ("select_noise", RIDGES[i])):
                    y = x["readouts"][name]
                    rows.append((*key(n, c, r, m), f["group"], readout,
                                 "" if readout == "pinv" else ALPHAS[i], x["n_train"], x["n_test"],
                                 x["n_diverged_all"], x["n_diverged_test"], x["n_unique_features"],
                                 "" if f["updates"] is None else sum(f["out_of_range"]) / sum(f["updates"]),
                                 np.trace(y["confusion"]) / x["n_test"],
                                 *(np.mean(k) / x["n_test"] for k in y["noisy_correct"]),
                                 scores[readout][0] / v["n_windows"],
                                 scores[readout][1] / v["n_windows"] / SELECT_REPEATS, y["max_abs_weight"]))
    write_csv(out / "fold_results.csv",
              ("condition", "mask", "M", "N", "seed", "method", "test_group", "readout", "alpha", "n_train",
               "n_test", "n_diverged_all", "n_diverged_test", "n_unique_features", "out_of_range_ratio",
               "accuracy", "accuracy_noise_1pct", "accuracy_noise_5pct", "validation_accuracy",
               "validation_accuracy_noise_1pct", "max_abs_weight"), rows)


# --- 실행 ---

def timed(run, name, function, *args):
    start = time.perf_counter()
    result = function(*args)
    run[f"{name}_wall_seconds"] = time.perf_counter() - start
    return result


def jobs_for(configs, seeds, groups=None):
    return [(c, s, groups) for c in configs for s in seeds_of(c, seeds)]


def final_jobs(configs):
    """최종 확인은 요청대로 시드 0~9를 모두 계산한다. 전체 패턴이면 시드는 소자 순서만 바꾼다."""
    return [(c._replace(reset=reset, unit=unit), s, None) for _, reset, unit in FINAL
            for c in dict.fromkeys(configs) for s in SEEDS]


def search(args, settings, run):
    """1차부터 최종 확인까지 계산하고 고른다. 결과와 선택을 돌려준다."""
    common = args.zip_path, args.out, settings, args.workers
    seconds = run.setdefault("part_seconds", {})
    seconds |= timed(run, "first", run_parts, jobs_for(first_configs(), FIRST_SEEDS), *common)
    first_runs = {c: load_runs(args.out, c, FIRST_SEEDS) for c in first_configs()}
    overall, cases, first_scores = select_families(first_runs)
    extra = extra_jobs(overall, cases)
    print("1차에서 고른 마스크 값: " + ", ".join(
        f"방식 {m} {FAMILIES[f].name}" for m, f in overall.items()), flush=True)

    families = ordered_families(overall.values())
    jobs = jobs_for(second_configs(families), SEEDS)
    for f, groups in extra.items():
        jobs += jobs_for(second_configs((f,)), SEEDS, groups)
    seconds |= timed(run, "second", run_parts, jobs, *common)
    second_runs = {c: load_runs(args.out, c, SEEDS) for c in second_configs(families)}
    extra_runs = {c: load_runs(args.out, c, SEEDS, g) for f, g in extra.items() for c in second_configs((f,))}
    a, a_common, b, second_scores = select_configs({**second_runs, **extra_runs}, overall, cases)
    b_config = {m: b[m][0] for m in METHODS}
    selection = {"a": a, "a_common": a_common, "b": b_config, "overall": overall, "cases": cases}

    # 평가 주행을 바꾼 뒤의 내부 검증으로 처음부터 다시 고른다.
    overall2, cases2, _ = select_families(first_runs, changed=True)
    same = overall2 == overall and cases2 == cases
    a2 = select_configs({**second_runs, **extra_runs}, overall2, cases2, changed=True)[0] if same else None
    selection["a_same_after_change"] = same and a2 == a

    text = lambda c: c.label  # noqa: E731
    write_json(args.out / "selection.json", {
        "first_scores": {str(m): {text(c): v for c, v in first_scores[m].items()} for m in METHODS},
        "first_family_scores": {str(m): {FAMILIES[f].name: v for f, v in choose_family(
            first_scores[m])[1].items()} for m in METHODS},
        "family_from_average": {str(m): FAMILIES[f].name for m, f in overall.items()},
        "family_by_case": {str(g): {str(m): FAMILIES[f].name for m, f in x.items()} for g, x in cases.items()},
        "extra_cases": {FAMILIES[f].name: g for f, g in extra.items()},
        "second_scores": {str(m): {text(c): v for c, v in second_scores[m].items()} for m in METHODS},
        "b": {str(m): {"config": text(b[m][0]), **b[m][0]._asdict(), "n_fetft": fetft_count(b[m][0], m),
                       "best_score": max(second_scores[m].values()),
                       "within_margin": [text(c) for c in b[m][1]]} for m in METHODS},
        "b_limitation": "모든 주행이 선택에 간접적으로 들어간다",
        "a": {str(m): {str(g): text(c) for g, c in a[m].items()} for m in METHODS},
        "a_common_candidates": {str(m): {str(g): text(c) for g, c in a_common[m].items()} for m in METHODS},
        "a_unchanged_after_changing_test_drive": selection["a_same_after_change"]})
    for m in METHODS:
        print(f"(b) 방식 {m}: {b_config[m].label}, FeTFT {fetft_count(b_config[m], m)}개", flush=True)

    seconds |= timed(run, "final", run_parts, final_jobs(b_config.values()), *common)
    final_runs = {name: {c: [read_json(part_path(args.out, c._replace(reset=reset, unit=unit), s))
                             for s in SEEDS] for c in dict.fromkeys(b_config.values())}
                  for name, reset, unit in FINAL}
    return first_runs, second_runs, extra_runs, final_runs, selection


def check_all(out, first_runs, second_runs, extra_runs, final_runs, selection):
    whole = [r for t in (first_runs, second_runs, *final_runs.values()) for runs in t.values() for r in runs]
    everything = whole + [r for runs in extra_runs.values() for r in runs]
    unchanged = check_unchanged(everything)
    checks = {"1_equals_stage6b": equal_to_stage6b(out, FIRST_SEEDS),
              "4_evaluated_windows_10523": check_counts(whole),
              "5_selection_ignores_test_drive": {
                  **unchanged, "a_configs_unchanged": selection["a_same_after_change"],
                  "passed": unchanged["passed"] and selection["a_same_after_change"]}}
    write_json(out / "checks_all.json", checks)
    return checks


def check_rerun(args, settings, seed=0):
    """새 폴더에 시드 하나를 상태부터 다시 계산해 저장된 결과와 비교한다. 새 폴더는 끝나면 지운다."""
    saved = [p for p in sorted((args.out / "parts").glob(f"*_{seed}*.json"))
             if p.stem.split("_only")[0].endswith(f"_{seed}")]
    jobs = []
    for p in saved:
        r = read_json(p)
        groups = tuple(f["group"] for f in r["folds"]) if "_only" in p.stem else None
        jobs.append((Config(*(r[k] for k in Config._fields)), seed, groups))
    with tempfile.TemporaryDirectory(dir=args.out, prefix="rerun_") as folder:
        run_parts(jobs, args.zip_path, folder, settings, args.workers)
        same = {p.stem: read_json(Path(folder) / "parts" / p.name) == read_json(p) for p in saved}
    result = {"seed": seed, "states_recomputed": True, "passed": bool(same) and all(same.values()),
              "n_parts": len(same), "parts": same}
    write_json(args.out / "check_rerun.json", result)
    return result


def report(checks):
    for name, c in checks.items():
        if name != "details":
            print(f"{name}: {'통과' if c['passed'] else '실패'}", flush=True)
    if not all(c["passed"] for c in checks.values()):
        raise SystemExit("완료 기준을 통과하지 못해 멈춥니다. checks 파일을 확인하세요.")


def run_all(args, settings, run):
    run["part_seconds"] = timed(run, "seed0", run_parts, jobs_for(first_configs(), (0,)), args.zip_path,
                                args.out, settings, args.workers)
    report(timed(run, "checks", check_seed0, args.zip_path, args.out, args.workers))
    if args.seed0_only:
        return
    results = search(args, settings, run)
    checks = check_all(args.out, *results)
    write_tables(args.out, *results)
    write_json(args.out / "config.json", settings)
    report(checks)
    rerun = timed(run, "rerun", check_rerun, args, settings)
    report({f"6_rerun_seed_{rerun['seed']}": rerun})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed0-only", action="store_true", help="시드 0의 확인까지만 한다")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    settings, start = make_settings(args.zip_path), time.perf_counter()
    run = {"workers": args.workers, "blas_threads": BLAS_THREADS}
    try:
        run_all(args, settings, run)
    finally:
        run["wall_seconds"] = time.perf_counter() - start
        first.add_timing(args.out, run)


if __name__ == "__main__":
    main()
