"""6단계 전반부 결과 그림. compare_conditions를 먼저 실행해야 한다.

실행(저장소 최상위): python -m analog_rc.experiments.plot_conditions
summary.json과 seed_results.csv만 읽고, 같은 폴더에 PNG 3개를 저장한다.
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare_conditions import ALPHAS, RAW_MODELS, RESULTS_DIR, RIDGES
from .condition_states import CONDITIONS
from .plot_cross_validation import BLUES, INK, INK2, ROADS, style

NAMES = {"A": "A 기본", "B": "B 기억 없음", "C": "C 마스크 -1/+1", "D": "D 마지막 slot",
         "raw300": "원본 300개", "raw_mean3": "원본 축 평균 3개"}
MODELS = CONDITIONS + RAW_MODELS
SHOWN = {"pinv": ("pinv", "#257de0", "o"),
         "select_accuracy": ("Ridge, 규칙 (가) 검증 정확도", "#f47230", "s"),
         "select_noise": ("Ridge, 규칙 (나) 1% 오차 검증 정확도", "#00b894", "^")}


def save(fig, title, note, name, top):
    height = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.02, y=1 - 0.12 / height, ha="left", fontsize=14, color=INK)
    fig.text(0.02, 1 - 0.62 / height, note, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(RESULTS_DIR / name, dpi=130)
    plt.close(fig)


def plot_accuracy(values):
    fig, ax = plt.subplots(figsize=(13, 6), facecolor="white")
    style(ax)
    for k, (readout, (label, color, marker)) in enumerate(SHOWN.items()):
        for i, c in enumerate(MODELS):
            y = values[c, readout] * 100
            x = i + (k - 1) * 0.27
            ax.plot(x + np.linspace(-0.07, 0.07, len(y)) if len(y) > 1 else [x], y, ls="",
                    marker=marker, ms=5 if len(y) > 1 else 8, color=color, mec="white", mew=0.6,
                    alpha=0.75 if len(y) > 1 else 1, label=label if i == 0 else None)
            if len(y) > 1:
                ax.plot([x - 0.11, x + 0.11], [y.mean()] * 2, color=INK, lw=1.8)
            ax.annotate(f"{y.mean():.1f}", (x, y.max()), (0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(MODELS)), [NAMES[c] for c in MODELS])
    ax.set(ylim=(30, 90))
    ax.set_ylabel("전체 정확도 (%)", color=INK2)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, labelcolor=INK)
    save(fig, "조건별 정확도", "점은 마스크 시드 10개, 가로선과 숫자는 평균. 원본 가속도 모델은 시드가 없어 "
         "점이 하나다. 세로축은 30%부터 시작", "accuracy_by_condition.png", 0.86)


def plot_alpha(values):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True, facecolor="white")
    lines = (("accuracy", "오차 없음", "#257de0", "o"),
             ("accuracy_noise_1pct", "가중치 1% 상대 오차", "#f47230", "s"))
    for ax, c in zip(axes.ravel(), MODELS):
        style(ax)
        for column, label, color, marker in lines:
            y = np.array([values[c, r, column] for r in RIDGES]) * 100  # (alpha, 시드)
            std = y.std(axis=1, ddof=1) if y.shape[1] > 1 else None
            ax.errorbar(ALPHAS, y.mean(axis=1), std, color=color, marker=marker, lw=2, ms=7,
                        mec="white", capsize=3, label=label)
        ax.set_xscale("log")
        ax.set_xticks(ALPHAS, [f"{a:g}" for a in ALPHAS])
        ax.minorticks_off()
        ax.set(ylim=(0, 100))
        ax.set_title(NAMES[c], loc="left", fontsize=11, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("Ridge alpha", color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("전체 정확도 (%)", color=INK2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False,
               labelcolor=INK)
    save(fig, "alpha에 따른 평가 정확도 (참고용, 선택에 쓰지 않음)",
         "시드 10개의 평균, 막대는 시드 사이 표준편차", "accuracy_by_alpha.png", 0.9)


def plot_confusion(conditions, readout, note):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), facecolor="white")
    for ax, c in zip(axes.ravel(), MODELS):
        r = conditions[c]["readouts"][readout]
        count = np.array(r["confusion_total"], float)
        n_seeds = count.sum() / 10_523
        ratio = count / count.sum(axis=1, keepdims=True)
        ax.imshow(ratio, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i, j in np.ndindex(count.shape):
            ax.text(j, i, f"{ratio[i, j] * 100:.1f}%\n{count[i, j] / n_seeds:,.1f}", ha="center",
                    va="center", fontsize=10, color="white" if ratio[i, j] > 0.5 else INK)
        ax.set_xticks(range(4), ROADS + ["발산(오답)"])
        ax.set_yticks(range(3), ROADS)
        ax.set_xticks(np.arange(0.5, 3), minor=True)
        ax.set_yticks(np.arange(0.5, 2), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0, colors=INK2)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{NAMES[c]}   정확도 {r['accuracy']['mean'] * 100:.1f}%", loc="left",
                     fontsize=11, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("예측", color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("정답", color=INK2)
    save(fig, f"조건별 혼동행렬: {SHOWN[readout][0]}", note, f"confusion_{readout}.png", 0.9)


def main():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    values = {}
    with open(RESULTS_DIR / "seed_results.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for column in ("accuracy", "accuracy_noise_1pct"):
                values.setdefault((row["condition"], row["readout"], column), []).append(
                    float(row[column]))
    values = {k: np.array(v) for k, v in values.items()}
    plot_accuracy({(c, r): v for (c, r, column), v in values.items() if column == "accuracy"})
    plot_alpha(values)
    for readout in SHOWN:
        plot_confusion(summary["conditions"], readout,
                       "칸마다 정답 클래스 안의 비율과 창 수. 창 수는 시드 10개의 평균")


if __name__ == "__main__":
    main()
