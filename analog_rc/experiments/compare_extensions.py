"""6단계 후반부: E 마스크 길이와 소자 수, F 초기화 방식, G 평가 단위.

실행(저장소 최상위): python -m analog_rc.experiments.compare_extensions <PVS_ACC_DATA.zip>

순서는 상태 계산 → 시드 0 → 완료 기준 1~5 확인 → 나머지 시드 → 요약 → 시드 0 재계산이다.
시드 0의 확인에 실패하면 멈춘다. 상태와 시드별 결과는 끝난 것부터 저장하므로 끊기면 같은
명령으로 이어서 실행한다. --seed0-only는 확인까지만 한다.

학습, alpha 후보와 선택, 오차 진단은 전반부의 evaluate_fold와 inner_validation을 그대로 쓴다.
차량이나 환경 단위에서는 주행 번호 자리에 묶음 번호를 넣으므로 안쪽 검증도 같은 단위가 된다.
기본 조건(M=4, N=10, 창 시작 초기화, 주행 단위)의 평가는 전반부에 저장한 A와 C의 결과를 쓴다.
pinv는 전반부에 안쪽 검증 점수가 없어 같은 나누기와 같은 난수로 여기서 따로 구한다.

안쪽 검증은 바깥쪽 평가 경우의 상태를 그대로 쓰므로 전압 변환 기준에 안쪽 검증 묶음이
포함된다. 바깥쪽 평가 묶음은 포함되지 않는다.

결과는 private/results/stage6b/에 둔다.
  parts/<조건>_<마스크>_<시드>.json  경우별 원자료
  checks_seed0.json, check_rerun.json  완료 기준 1~5, 6
  comparison_table.csv      조건 × 마스크 값 × 판독층 비교표
  paired_differences.csv    같은 시드끼리 뺀 차이
  m3_vs_m4.csv              M=3 N=8과 M=4 N=8
  group_results.csv         차량별, 환경별 지표
  confusion.csv             조건 전체와 묶음별 혼동행렬
  validation_summary.csv    훈련 주행 내부 검증 점수
  seed_results.csv, fold_results.csv, validation_folds.csv  원자료
  config.json, timing.json
"""
import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..data import DRIVES, load_pvs
from ..device import MPBTFT
from ..mask import VoltageEncoder, make_mask
from ..params import PRIVATE_DIR
from ..readout import (Standardizer, fit_fold, fit_pinv, is_diverged, one_hot, perturb_weights,
                       predict)
from ..reservoir import Reservoir, load_initial_current
from . import compare_conditions as first
from .compare_conditions import (ALPHAS, READOUTS, RIDGES, RULES, SEEDS, SELECT_NOISE,
                                 SELECT_REPEATS, SELECT_SEED, combine, evaluate_fold,
                                 inner_validation, pick_alpha, read_json, selected_names, spread,
                                 write_csv, write_json)
from .condition_states import FAMILIES
from .condition_states import StateLibrary as FirstLibrary
from .extension_states import (ALL_PATTERNS, CONDITIONS, LIBRARY_DIR, UNITS, StateLibrary,
                               all_patterns, build_library, group_labels, run_sample_reset)

RESULTS_DIR = PRIVATE_DIR / "results" / "stage6b"
FIRST_CONDITION = {"negative": "A", "signed": "C"}  # 전반부에서 같은 조건의 이름
SHOWN = ("pinv",) + tuple(RULES)
ALL_READOUTS = READOUTS + tuple(RULES)
BLAS_THREADS = 1  # 작업자 하나가 쓰는 BLAS 스레드. 작업자를 여러 개 돌린다
N_WINDOWS = 10_523
ALL_PATTERNS_LABEL = "전체 패턴"
# 비교표의 (비교 묶음, 표시 이름, 조건). 기본 조건은 세 비교에 모두 나온다.
ROWS = (("E", "M4 N5", "N5"), ("E", "M4 N8", "N8"), ("E", "M4 N10", "base"), ("E", "M4 N16", "N16"),
        ("E", "M3 N8", "M3N8"),
        ("F", "F1 창마다", "base"), ("F", "F2 샘플마다", "F2"), ("F", "F3 이어받음", "F3"),
        ("G", "G1 주행", "base"), ("G", "G2 차량", "G2"), ("G", "G3 환경", "G3"))
PAIRS = (("F1-F2", "base", "F2"), ("F1-F3", "base", "F3"), ("G1-G2", "base", "G2"),
         ("G1-G3", "base", "G3"), ("N10-N5", "base", "N5"), ("N10-N8", "base", "N8"))
PAIR_METRICS = ("accuracy", "macro_f1", "noise_0.01", "noise_0.05")


def seeds_of(condition):
    return SEEDS[:1] if condition in ALL_PATTERNS else SEEDS


def fetft_count(condition):
    """G+와 G-를 쓸 때 필요한 FeTFT 수. 편향은 뺀다."""
    c = CONDITIONS[condition]
    return 3 * c.n_devices * c.length * 3 * 2


# --- 계산 ---

def pinv_validation(X, label, group, test_group):
    """pinv의 안쪽 검증 정답 수. 나누기, 표준화, 난수는 inner_validation과 같다."""
    inside = group != test_group
    X, label, group = X[inside], label[inside], group[inside]  # 여기부터 평가 묶음이 없다
    usable = ~is_diverged(X)
    correct = noisy = 0
    groups = np.unique(group).tolist()
    for v in groups:
        train, held = usable & (group != v), group == v
        standardizer = Standardizer.fit(X[train])
        readout = fit_pinv(standardizer.transform(X[train]), one_hot(label[train]))
        Z_held, y = standardizer.transform(X[held]), label[held]
        correct += int((predict(readout.scores(Z_held)) == y).sum())
        for k in range(SELECT_REPEATS):
            noise = np.random.default_rng([SELECT_SEED, test_group, v, k]).standard_normal(
                (X.shape[1], 3))
            noisy += int((predict(perturb_weights(readout, noise, SELECT_NOISE).scores(Z_held))
                          == y).sum())
    return {"groups": groups, "n_windows": len(label), "correct": correct, "noisy_correct": noisy}


def compute_part(library, condition, family, seed):
    """한 조건, 마스크 값, 시드의 모든 평가 묶음. 기본 조건은 pinv의 안쪽 검증만 구한다."""
    windows, unit = library.windows, CONDITIONS[condition].unit
    group, folds, validation = group_labels(windows.drive, unit), [], []
    for g in UNITS[unit]:
        X = library.states(condition, family, seed, g)
        if condition != "base":
            folds.append(evaluate_fold(X, windows.label, group, g)[0])
        validation.append(pinv_validation(X, windows.label, group, g))
    return {"condition": condition, "family": family, "seed": seed, "folds": folds,
            "pinv_validation": validation}


def make_settings(zip_path):
    base = first.make_settings(zip_path)
    del base["condition_mask_levels"]
    base["alpha_selection"]["inner_split"] = "평가 묶음을 뺀 나머지에서 같은 단위로 하나씩 검증"
    base["alpha_selection"]["limitation"] = (
        "전압 변환 기준에 안쪽 검증 묶음이 포함된다. 평가 묶음은 포함되지 않는다.")
    return json.loads(json.dumps({
        **base, "stage": "6b", "mask_levels": FAMILIES,
        "conditions": {k: c._asdict() for k, c in CONDITIONS.items()},
        "units": {u: {str(g): d for g, d in groups.items()} for u, groups in UNITS.items()},
        "all_patterns_conditions": ALL_PATTERNS,
        "base_condition_source": "전반부 stage6a의 A(-3/-1)와 C(-1/+1)",
        "blas_threads": BLAS_THREADS}))


_library = None


def _start_worker(zip_path, states_dir):
    global _library
    _library = StateLibrary(load_pvs(zip_path), states_dir)


def part_path(out, condition, family, seed):
    return Path(out) / "parts" / f"{condition}_{family}_{seed}.json"


def run_part(job):
    """결과 파일 하나를 계산한다. 이미 있으면 0초를 돌려준다."""
    out, settings, condition, family, seed = job
    path = part_path(out, condition, family, seed)
    if path.is_file() and read_json(path)["settings"] == settings:
        return path.stem, 0.0
    start = time.perf_counter()
    with threadpool_limits(BLAS_THREADS, "blas"):
        result = compute_part(_library, condition, family, seed)
    write_json(path, {"settings": settings, **result})
    return path.stem, time.perf_counter() - start


def run_parts(seeds, zip_path, states_dir, out, settings, workers):
    (Path(out) / "parts").mkdir(parents=True, exist_ok=True)
    # 같은 상태 파일을 쓰는 작업이 이어지게 조건 순서로 둔다.
    jobs = [(str(out), settings, c, f, s) for c in CONDITIONS for f in FAMILIES
            for s in seeds_of(c) if s in seeds]
    seconds = {}
    with ProcessPoolExecutor(workers, initializer=_start_worker,
                             initargs=(str(zip_path), str(states_dir))) as pool:
        for i, (name, s) in enumerate(pool.map(run_part, jobs), 1):
            seconds[name] = s
            print(f"[{i}/{len(jobs)}] {name}: " + (f"{s:.1f}초" if s else "저장된 결과 사용"),
                  flush=True)
    return seconds


def load_results(out, seeds=SEEDS):
    """(조건, 마스크 값) → 시드 순서의 결과. 기본 조건의 folds는 전반부 파일에서 채운다."""
    results = {(c, f): [read_json(part_path(out, c, f, s)) for s in seeds_of(c) if s in seeds]
               for c in CONDITIONS for f in FAMILIES}
    for s in seeds:
        saved = read_json(first.RESULTS_DIR / "seeds" / f"seed_{s}.json")
        for f, name in FIRST_CONDITION.items():
            r = next(r for r in results["base", f] if r["seed"] == s)
            for k in ("alphas", "pinv_rcond", "noise", "pvs_zip_sha256"):
                if saved["settings"][k] != r["settings"][k]:
                    raise ValueError(f"전반부와 설정이 다릅니다: {k}")
            r["folds"] = saved["conditions"][name]
    return results


# --- 완료 기준 1~5 (시드 0) ---

def as_json(value):
    return json.loads(json.dumps(value))


def relative_difference(a, b):
    """같은 구조의 결과에서 정수가 모두 같은지와 실수의 최대 상대 차이."""
    if isinstance(a, dict):
        parts = [relative_difference(a[k], b[k]) for k in a]
    elif isinstance(a, list):
        parts = [relative_difference(x, y) for x, y in zip(a, b)]
    elif isinstance(a, float):
        return True, 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))
    else:
        return a == b, 0.0
    return all(p[0] for p in parts), max((p[1] for p in parts), default=0.0)


def check_base(library):
    """새 상태와 평가가 전반부와 비트까지 같은지 본다. 전반부처럼 BLAS 스레드 수는 기본값이다."""
    windows, same = library.windows, {"states": True, "folds": True}
    old_states = FirstLibrary(windows)
    old = read_json(first.RESULTS_DIR / "seeds" / "seed_0.json")["conditions"]
    integers, largest = True, 0.0
    for family, name in FIRST_CONDITION.items():
        for d, saved in zip(DRIVES, old[name]):
            X = library.states("base", family, 0, d)
            same["states"] &= np.array_equal(X, old_states.states(name, 0, d), equal_nan=True)
            same["folds"] &= as_json(evaluate_fold(X, windows.label, windows.drive, d)[0]) == saved
            with threadpool_limits(BLAS_THREADS, "blas"):
                single = as_json(evaluate_fold(X, windows.label, windows.drive, d)[0])
            equal, difference = relative_difference(single, saved)
            integers, largest = integers and equal, max(largest, difference)
    return {"passed": bool(all(same.values())), **{k: bool(v) for k, v in same.items()},
            "one_blas_thread_same_counts": bool(integers),
            "one_blas_thread_max_relative_float_difference": largest}


def check_sample_reset(library):
    """창 20개에서 샘플 순서를 섞어도 F2의 샘플별 상태가 따라 움직이기만 하는지 본다."""
    windows, device, I0_uA = library.windows, MPBTFT(), load_initial_current()
    pick = np.linspace(0, len(windows.acc) - 1, 20).astype(int)
    order = np.random.default_rng(0).permutation(windows.acc.shape[1])
    acc, out = windows.acc[pick], {}
    for family in FAMILIES:
        encoder = library.encoder("F2", family, 0, 1)
        mean, _, states = run_sample_reset(acc, encoder, device, I0_uA, return_states=True)
        shuffled = run_sample_reset(acc[:, order], encoder, device, I0_uA, return_states=True)[2]
        kept = Reservoir(encoder, device, I0_uA)
        a = kept.run(acc, return_states=True).states
        b = kept.run(acc[:, order], return_states=True).states
        out[family] = {
            "shuffled_samples_give_same_states": bool(np.array_equal(shuffled, states[:, order])),
            "first_sample_equals_window_reset": bool(np.array_equal(states[:, 0], a[:, 0])),
            "stored_mean_matches": bool(np.array_equal(
                mean, library.states("F2", family, 0, 1)[pick])),
            "control_window_reset_depends_on_order": bool((b != a[:, order]).any())}
    return {"passed": all(all(v.values()) for v in out.values()), **out}


def check_carry(library):
    """저장된 시작 전류가 규칙과 같은지 모든 창에서 보고, 그 전류에서 다시 계산해 맞춰 본다."""
    windows, device, I0_uA = library.windows, MPBTFT(), load_initial_current()
    row = {k: i for i, k in enumerate(zip(windows.drive.tolist(), windows.window_index.tolist()))}
    previous = np.array([row.get((d, i - 1), -1) for d, i in row])
    drive_start = np.r_[True, np.diff(windows.drive) != 0]
    after_gap = (previous < 0) & ~drive_start
    out = {"n_drive_starts": int(drive_start.sum()),
           "n_after_missing_or_excluded_window": int(after_gap.sum()),
           "n_linked_windows": int((previous >= 0).sum()), "files": {}}
    for family in FAMILIES:
        for path in library.files("carry", 4, family):
            with np.load(path) as f:
                start, last, slot = f["start_uA"], f["last_uA"], f["diverged_slot"]
                mean = np.stack([f[f"mean_{a}"] for a in range(3)], axis=1)
                encoder = VoltageEncoder(all_patterns(FAMILIES[family], 4), f["z_min"], f["z_max"])
            linked, diverged = previous >= 0, slot >= 0
            before = previous[linked]
            carried = np.where(diverged[before], I0_uA, last[before])
            # 경계, 발산 다음 창, 고르게 뽑은 창을 저장된 시작 전류에서 다시 계산한다.
            after_divergence = np.zeros(len(start), bool)
            after_divergence[linked] = diverged[before].any(axis=(1, 2))
            pick = np.union1d(np.flatnonzero((previous < 0) | after_divergence),
                              np.linspace(0, len(start) - 1, 200).astype(int))
            again = Reservoir(encoder, device, start[pick]).run(
                windows.acc[pick], len(pick), return_states=True)
            again_last = again.states[:, -1].reshape((len(pick),) + mean.shape[1:])[..., -1]
            ok = ~diverged[pick]
            out["files"][path.name] = {
                "linked_start_equals_previous_last": bool(np.array_equal(start[linked], carried)),
                "drive_start_is_initial": bool((start[drive_start] == I0_uA).all()),
                "after_gap_is_initial": bool((start[after_gap] == I0_uA).all()),
                "recomputed_from_start_matches": bool(
                    np.array_equal(again_last[ok], last[pick][ok])
                    and np.array_equal(again.mean.reshape((len(pick),) + mean.shape[1:])[ok],
                                       mean[pick][ok])
                    and np.array_equal(again.diverged_slot, slot[pick])),
                "carried_current_differs_from_initial": bool((carried != I0_uA).any())}
            out[f"n_restarted_after_divergence_{path.stem}"] = int(diverged[before].sum())
    out["passed"] = all(all(v.values()) for v in out["files"].values())
    return out


def check_masks():
    """N=5와 N=8이 같은 시드의 N=10 마스크에서 앞의 소자를 고른 것과 같은지 본다."""
    return {f"N{n}": all(np.array_equal(make_mask(s, n, 4, levels), make_mask(s, 10, 4, levels)[:, :n])
                         for s in SEEDS for levels in FAMILIES.values()) for n in (5, 8)}


def check_counts(results):
    """모든 조건, 마스크 값, 시드, 판독층에서 평가 창이 10,523개인지 본다."""
    return all(sum(np.sum(f["readouts"][r]["confusion"]) for f in run["folds"]) == N_WINDOWS
               for runs in results.values() for run in runs for r in READOUTS)


def same_fold(a, b):
    return (np.array_equal(a.train, b.train)
            and all(np.array_equal(x, y) for x, y in zip(a.standardizer, b.standardizer))
            and all(np.array_equal(x, y) for r in a.readouts
                    for x, y in zip(a.readouts[r], b.readouts[r])))


def check_group(job):
    """평가 묶음의 가속도와 정답을 바꾸고 전압 변환부터 다시 해도 학습 쪽이 모두 같은지 본다."""
    out, condition, family, g = job
    with threadpool_limits(BLAS_THREADS, "blas"):
        library, windows = _library, _library.windows
        unit = CONDITIONS[condition].unit
        group, held = group_labels(windows.drive, unit), UNITS[unit][g]
        test, rng = np.isin(windows.drive, held), np.random.default_rng(g)
        acc, label = windows.acc.copy(), windows.label.copy()
        acc[test] *= -10.0
        label[test] = rng.integers(0, 3, test.sum())
        changed = StateLibrary(windows._replace(acc=acc, label=label), library.directory)
        encoders = [(library.encoder(condition, family, s, g), changed.encoder(condition, family, s, g))
                    for s in SEEDS]
        X = library.states(condition, family, 0, g)
        # 바꾼 가속도의 평가 창 전부와, 훈련 창 300개 및 발산한 훈련 창을 실제로 다시 계산한다.
        train_rows = np.flatnonzero(~test)
        again = np.union1d(train_rows[np.linspace(0, len(train_rows) - 1, 300).astype(int)],
                           np.flatnonzero(~test & is_diverged(X)))
        reservoir = Reservoir(encoders[0][1])
        X_changed = X.copy()
        X_changed[test] = reservoir.run(acc[test]).mean
        fold = fit_fold(X, windows.label, group, g)
        saved = read_json(part_path(out, condition, family, 0))
        entry = next(f for f in saved["folds"] if f["test_drive"] == g)
        ridge = as_json(inner_validation(X_changed, label, group, g))
        pinv = as_json(pinv_validation(X_changed, label, group, g))
        control = label.copy()
        control[group == g % 3 + 1] = 0
        used = np.unique(windows.drive[fold.train]).tolist()
        checks = {
            "training_drives_are_the_other_six":
                len(used) == 6 and not set(used) & set(held) and not (fold.train & test).any(),
            "voltage_range_unchanged_all_seeds": all(
                np.array_equal(a.z_min, b.z_min) and np.array_equal(a.z_max, b.z_max)
                for a, b in encoders),
            "test_states_really_changed": not np.array_equal(X_changed[test], X[test], equal_nan=True),
            "recomputed_training_states_unchanged": np.array_equal(
                reservoir.run(acc[again]).mean, X[again], equal_nan=True),
            "standardizer_and_weights_unchanged":
                same_fold(fold, fit_fold(X_changed, label, group, g)),
            "ridge_validation_unchanged": ridge == entry["inner_validation"],
            "pinv_validation_unchanged": pinv == saved["pinv_validation"][g - 1],
            "selected_alpha_unchanged": all(
                pick_alpha(ridge[k]) == pick_alpha(entry["inner_validation"][k])
                for k in RULES.values()),
            "test_group_not_validated": g not in ridge["drives"] and g not in pinv["groups"]
                and len(ridge["drives"]) == len(pinv["groups"]) == 2,
            "control_changed_training_label_changes_validation":
                as_json(inner_validation(X_changed, control, group, g)) != entry["inner_validation"]}
    return f"{condition}_{family}_{g}", {"training_drives": used, "test_drives": list(held),
                                         **{k: bool(v) for k, v in checks.items()}}


def check_seed0(zip_path, states_dir, out, workers):
    library = StateLibrary(load_pvs(zip_path), states_dir)
    base = check_base(library)  # 전반부와 같은 스레드 수를 쓰므로 다른 계산과 겹치지 않게 한다
    jobs = [(str(out), c, f, g) for c in ("G2", "G3") for f in FAMILIES for g in (1, 2, 3)]
    with ProcessPoolExecutor(workers, initializer=_start_worker,
                             initargs=(str(zip_path), str(states_dir))) as pool:
        groups = pool.map(check_group, jobs)
        sample, carry = check_sample_reset(library), check_carry(library)
        groups = dict(groups)
    results, masks = load_results(out, (0,)), check_masks()
    unique = {f: sorted({x["n_unique_features"] for x in results["F2", f][0]["folds"]})
              for f in FAMILIES}
    checks = {
        "1_base_equals_first_half": base,
        "2_F2_samples_are_independent": {**sample, "n_unique_features_seed0": unique},
        "3_F3_start_currents": carry,
        "4_evaluated_windows_10523": {"passed": check_counts(results)},
        "5_held_out_group_not_used": {
            "passed": all(v for x in groups.values() for v in x.values()), **groups},
        "mask_N5_N8_are_first_devices_of_N10": {"passed": all(masks.values()), **masks}}
    write_json(Path(out) / "checks_seed0.json", checks)
    return checks


def check_rerun(zip_path, states_dir, out, settings, workers, seed=0):
    """상태부터 새 폴더에 다시 계산해 저장된 결과와 비교한다. 새 폴더는 끝나면 지운다."""
    with tempfile.TemporaryDirectory(dir=Path(states_dir), prefix="rerun_") as folder:
        folder = Path(folder)
        build_library(zip_path, folder / "states", workers)
        run_parts((seed,), zip_path, folder / "states", folder, settings, workers)
        same = {p.stem: read_json(p) == read_json(Path(out) / "parts" / p.name)
                for p in sorted((folder / "parts").glob("*.json"))}
    result = {"seed": seed, "states_recomputed": True, "passed": bool(same) and all(same.values()),
              "parts": same}
    write_json(Path(out) / "check_rerun.json", result)
    return result


# --- 요약 ---

def validation_scores(run, readout):
    """훈련 주행 내부 검증의 (정확도, 1% 오차 정확도). 모든 평가 묶음의 안쪽 검증을 합친다."""
    correct = noisy = total = 0
    for f, p in zip(run["folds"], run["pinv_validation"]):
        v = f["inner_validation"]
        if readout == "pinv":
            c, n = p["correct"], p["noisy_correct"]
        else:
            i = pick_alpha(v[RULES[readout]]) if readout in RULES else RIDGES.index(readout)
            c, n = v["correct"][i], v["noisy_correct"][i]
        correct, noisy, total = correct + c, noisy + n, total + v["n_windows"]
    return correct / total, noisy / total / SELECT_REPEATS


def names_of(folds, readout):
    return selected_names(folds, readout) if readout in RULES else [readout] * len(folds)


def seed_metrics(results):
    """(조건, 마스크 값, 판독층) → 시드별 지표."""
    out = {}
    for (c, f), runs in results.items():
        for r in ALL_READOUTS:
            out[c, f, r] = [{**combine(run["folds"], names_of(run["folds"], r)), "seed": run["seed"],
                             **dict(zip(("validation", "validation_noise_0.01"),
                                        validation_scores(run, r)))} for run in runs]
    return out


def mask_name(family):
    return "/".join(f"{v:+g}" for v in FAMILIES[family])


def mean_std(condition, values):
    s = spread(values)
    return s["mean"], ALL_PATTERNS_LABEL if condition in ALL_PATTERNS else s["std"]


def comparison_rows(results, metrics):
    rows = []
    for block, name, c in ROWS:
        for f in FAMILIES:
            folds = [x for run in results[c, f] for x in run["folds"]]
            diverged = [x["n_diverged_all"] for x in folds]
            unique = [x["n_unique_features"] for x in folds]
            test = [sum(x["n_diverged_test"] for x in run["folds"]) for run in results[c, f]]
            for r in ALL_READOUTS:
                ms = metrics[c, f, r]
                columns = [[m[k] for m in ms] for k in PAIR_METRICS]
                columns += [[m["recall"][i] for m in ms] for i in range(3)]
                columns += [[m[k] for m in ms] for k in ("validation", "validation_noise_0.01")]
                rows.append((block, name, mask_name(f), r, CONDITIONS[c].n_devices,
                             CONDITIONS[c].length, folds[0]["n_features"], min(unique), max(unique),
                             fetft_count(c), len(ms), *(x for v in columns for x in mean_std(c, v)),
                             min(diverged), max(diverged), min(test), max(test)))
    return rows


COMPARISON_HEADER = (
    ("comparison", "condition", "mask", "readout", "n_devices_per_axis", "mask_length", "n_features",
     "n_unique_features_min", "n_unique_features_max", "n_fetft", "n_seeds")
    + tuple(f"{k}_{x}" for k in ("accuracy", "macro_f1", "accuracy_noise_1pct", "accuracy_noise_5pct",
                                 "recall_asphalt", "recall_cobblestone", "recall_dirt",
                                 "validation_accuracy", "validation_accuracy_noise_1pct")
            for x in ("mean", "std"))
    + ("diverged_windows_per_case_min", "diverged_windows_per_case_max",
       "diverged_test_windows_per_seed_min", "diverged_test_windows_per_seed_max"))


def difference_rows(metrics):
    pairs = [(name, mask_name(f), (a, f), (b, f)) for name, a, b in PAIRS for f in FAMILIES]
    pairs += [(f"mask -3/-1 minus -1/+1 [{c}]", "", (c, "negative"), (c, "signed"))
              for c in CONDITIONS]
    rows = []
    for name, mask, a, b in pairs:
        for r in ALL_READOUTS:
            x, y = metrics[(*a, r)], metrics[(*b, r)]
            if [m["seed"] for m in x] != [m["seed"] for m in y]:
                raise ValueError("짝지은 시드가 다릅니다.")
            for k in PAIR_METRICS:
                d = np.array([m[k] - n[k] for m, n in zip(x, y)])
                mean, std = mean_std(a[0], d)
                rows.append((name, mask, r, k, mean, std, d.min(), d.max(), int((d > 0).sum()),
                             int((d < 0).sum()), len(d)))
    return rows


def m3_rows(metrics):
    rows = []
    for f in FAMILIES:
        for r in ALL_READOUTS:
            for k in PAIR_METRICS + ("validation", "validation_noise_0.01"):
                m3, m4 = metrics["M3N8", f, r][0][k], np.array([m[k] for m in metrics["N8", f, r]])
                rows.append((mask_name(f), r, k, m3, m4.mean(), m4.std(ddof=1), m4.min(), m4.max(),
                             m4.mean() - m3, int((m4 > m3).sum()), len(m4), fetft_count("M3N8"),
                             fetft_count("N8")))
    return rows


def group_metrics(results):
    """차량별, 환경별 지표. G1은 같은 주행들의 결과를 묶어 다시 센 참고값이다."""
    rows, confusions = [], []
    for c, unit in (("G2", "vehicle"), ("G3", "environment")):
        for f in FAMILIES:
            for r in SHOWN:
                for g, drives in UNITS[unit].items():
                    for name, condition in ((c, c), ("G1", "base")):
                        ms = []
                        for run in results[condition, f]:
                            chosen = [(x, n) for x, n in zip(run["folds"], names_of(run["folds"], r))
                                      if x["test_drive"] in (drives if name == "G1" else (g,))]
                            ms.append(combine(*zip(*chosen)))
                        stats = [spread(v) for v in ([m["accuracy"] for m in ms],
                                                     [m["macro_f1"] for m in ms],
                                                     *([m["recall"][i] for m in ms] for i in range(3)))]
                        rows.append((unit, g, " ".join(map(str, drives)), name, mask_name(f), r,
                                     ms[0]["n_windows"],
                                     *(s[k] for s in stats for k in ("mean", "std"))))
                        if name != "G1":
                            confusions.append((c, f, r, g, np.mean([m["confusion"] for m in ms], axis=0)))
    return rows, confusions


def confusion_rows(metrics, by_group):
    roads = ("asphalt", "cobblestone", "dirt")
    cells = [(c, f, r, "all", np.mean([m["confusion"] for m in metrics[c, f, r]], axis=0))
             for c in CONDITIONS for f in FAMILIES for r in SHOWN] + by_group
    return [(c, mask_name(f), r, g, roads[i], *(float(v) for v in matrix[i]))
            for c, f, r, g, matrix in cells for i in range(3)]


def write_tables(out, results):
    metrics = seed_metrics(results)
    write_csv(out / "comparison_table.csv", COMPARISON_HEADER, comparison_rows(results, metrics))
    write_csv(out / "paired_differences.csv",
              ("difference", "mask", "readout", "metric", "mean", "std", "min", "max",
               "n_seeds_positive", "n_seeds_negative", "n_seeds"), difference_rows(metrics))
    write_csv(out / "m3_vs_m4.csv",
              ("mask", "readout", "metric", "M3_N8", "M4_N8_mean", "M4_N8_std", "M4_N8_min",
               "M4_N8_max", "M4_minus_M3", "n_seeds_M4_higher", "n_seeds", "n_fetft_M3_N8",
               "n_fetft_M4_N8"), m3_rows(metrics))
    rows, by_group = group_metrics(results)
    write_csv(out / "group_results.csv",
              ("unit", "group", "drives", "evaluation", "mask", "readout", "n_windows")
              + tuple(f"{k}_{x}" for k in ("accuracy", "macro_f1", "recall_asphalt",
                                           "recall_cobblestone", "recall_dirt") for x in ("mean", "std")),
              rows)
    write_csv(out / "confusion.csv",
              ("condition", "mask", "readout", "test_group", "label", "predicted_asphalt",
               "predicted_cobblestone", "predicted_dirt", "diverged"), confusion_rows(metrics, by_group))
    write_csv(out / "validation_summary.csv",
              ("condition", "unit", "mask", "readout", "n_fetft", "validation_accuracy_mean",
               "validation_accuracy_std", "validation_accuracy_noise_1pct_mean",
               "validation_accuracy_noise_1pct_std"),
              [(c, CONDITIONS[c].unit, mask_name(f), r, fetft_count(c),
                *(x for k in ("validation", "validation_noise_0.01")
                  for x in mean_std(c, [m[k] for m in ms]))) for (c, f, r), ms in metrics.items()])
    write_csv(out / "seed_results.csv",
              ("condition", "mask", "seed", "readout", "n_windows", "n_correct", "n_diverged",
               "accuracy", "macro_f1", "recall_asphalt", "recall_cobblestone", "recall_dirt",
               "accuracy_noise_1pct", "accuracy_noise_5pct", "max_abs_weight", "validation_accuracy",
               "validation_accuracy_noise_1pct"),
              [(c, mask_name(f), m["seed"], r, m["n_windows"], m["n_correct"], m["n_diverged"],
                m["accuracy"], m["macro_f1"], *m["recall"], m["noise_0.01"], m["noise_0.05"],
                m["max_abs_weight"], m["validation"], m["validation_noise_0.01"])
               for (c, f, r), ms in metrics.items() for m in ms])
    cases = [(c, mask_name(f), run["seed"], x, p) for (c, f), runs in results.items()
             for run in runs for x, p in zip(run["folds"], run["pinv_validation"])]
    write_csv(out / "fold_results.csv",
              ("condition", "mask", "seed", "test_group", "readout", "n_train", "n_test",
               "n_diverged_all", "n_diverged_test", "n_features", "n_unique_features",
               "condition_number", "pinv_removed_singular_values", "n_correct", "accuracy",
               "accuracy_noise_1pct", "accuracy_noise_5pct", "max_abs_weight"),
              [(c, m, s, x["test_drive"], r, x["n_train"], x["n_test"], x["n_diverged_all"],
                x["n_diverged_test"], x["n_features"], x["n_unique_features"],
                x["diagnostics"]["condition_number"], x["diagnostics"]["pinv_removed_singular_values"],
                int(np.trace(v["confusion"])), np.trace(v["confusion"]) / x["n_test"],
                *(np.mean(n) / x["n_test"] for n in v["noisy_correct"]), v["max_abs_weight"])
               for c, m, s, x, _ in cases for r, v in x["readouts"].items()])
    write_csv(out / "validation_folds.csv",
              ("condition", "mask", "seed", "test_group", "n_validation_windows", "alpha_select_accuracy",
               "alpha_select_noise") + tuple(f"validation_{r}{x}" for x in ("", "_noise_1pct")
                                             for r in READOUTS),
              [(c, m, s, x["test_drive"], p["n_windows"],
                *(ALPHAS[pick_alpha(x["inner_validation"][k])] for k in RULES.values()),
                *(v / p["n_windows"] for v in [p["correct"]] + x["inner_validation"]["correct"]),
                *(v / p["n_windows"] / SELECT_REPEATS
                  for v in [p["noisy_correct"]] + x["inner_validation"]["noisy_correct"]))
               for c, m, s, x, p in cases])


# --- 실행 ---

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--states", type=Path, default=LIBRARY_DIR)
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


def timed(run, name, function, *args):
    start = time.perf_counter()
    result = function(*args)
    run[f"{name}_wall_seconds"] = time.perf_counter() - start
    return result


def run_all(args, settings, run):
    common = args.zip_path, args.states, args.out, settings, args.workers
    run["state_seconds"] = timed(run, "states", build_library, args.zip_path, args.states, args.workers)
    run["part_seconds"] = timed(run, "seed0", run_parts, (0,), *common)
    checks = timed(run, "checks", check_seed0, args.zip_path, args.states, args.out, args.workers)
    for name, c in checks.items():
        print(f"{name}: {'통과' if c['passed'] else '실패'}", flush=True)
    if not all(c["passed"] for c in checks.values()):
        raise SystemExit("완료 기준을 통과하지 못해 멈춥니다. checks_seed0.json을 확인하세요.")
    if args.seed0_only:
        return

    run["part_seconds"] |= timed(run, "other_seeds", run_parts, SEEDS[1:], *common)
    results = load_results(args.out)
    if not check_counts(results):
        raise SystemExit("평가 창의 합계가 10,523개가 아닌 조건이 있습니다.")
    write_tables(args.out, results)
    write_json(args.out / "config.json", {**settings, "seeds": SEEDS})
    rerun = timed(run, "rerun", check_rerun, args.zip_path, args.states, args.out, settings,
                  args.workers)
    print(f"6_rerun_seed_{rerun['seed']}: {'통과' if rerun['passed'] else '실패'}", flush=True)


if __name__ == "__main__":
    main()
