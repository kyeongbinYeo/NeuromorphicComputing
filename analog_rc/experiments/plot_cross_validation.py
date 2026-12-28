"""5단계 결과 그림. cross_validate를 먼저 실행해야 한다.

실행(저장소 최상위): python -m analog_rc.experiments.plot_cross_validation
metrics.json과 config.json만 읽고, 같은 폴더에 PNG 3개를 저장한다.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ..data import DRIVES
from ..readout import READOUTS
from .cross_validate import RESULTS_DIR

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = {"pinv": "#257de0", "ridge": "#f47230"}
MARKERS = {"pinv": "o", "ridge": "s"}
NAMES = {"pinv": "pinv", "ridge": "Ridge (alpha=1)"}
ROADS = ["아스팔트", "돌길", "흙길"]
BLUES = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def save(fig, title, note, name, top):
    fig.suptitle(title, x=0.02, y=0.98, ha="left", fontsize=14, color=INK)
    fig.text(0.02, top + 0.015, note, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(RESULTS_DIR / name, dpi=130)
    plt.close(fig)


def plot_confusion(overall):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
    for ax, r in zip(axes, READOUTS):
        count = np.array(overall[r]["confusion"])
        ratio = count / count.sum(axis=1, keepdims=True)
        ax.imshow(ratio, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i, j in np.ndindex(count.shape):
            ax.text(j, i, f"{count[i, j]:,}\n{ratio[i, j] * 100:.1f}%", ha="center", va="center",
                    fontsize=11, color="white" if ratio[i, j] > 0.5 else INK)
        ax.set_xticks(range(4), ROADS + ["발산(오답)"])
        ax.set_yticks(range(3), ROADS)
        ax.set_xticks(np.arange(0.5, 3), minor=True)
        ax.set_yticks(np.arange(0.5, 2), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0, colors=INK2)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel("예측", color=INK2)
        ax.set_ylabel("정답", color=INK2)
        ax.set_title(f"{NAMES[r]}   정확도 {overall[r]['accuracy'] * 100:.1f}%", loc="left",
                     fontsize=12, color=INK)
    save(fig, "혼동행렬 (9개 주행 합계)", "칸마다 창 수와 정답 클래스 안의 비율", "confusion_matrix.png", 0.88)


def plot_drives(metrics):
    fig, ax = plt.subplots(figsize=(12, 5), facecolor="white")
    style(ax)
    x, width = np.arange(len(DRIVES)), 0.38
    for k, r in enumerate(READOUTS):
        y = np.array([f[r]["accuracy"] for f in metrics["folds"]]) * 100
        s = metrics["overall"][r]["drive_accuracy"]
        bars = ax.bar(x + (k - 0.5) * (width + 0.02), y, width, color=COLORS[r],
                      label=f"{NAMES[r]}   평균 {s['mean'] * 100:.1f}%, 표준편차 {s['std'] * 100:.1f}%p")
        ax.bar_label(bars, fmt="%.1f", fontsize=9, color=INK2, padding=2)
    ax.set_xticks(x, [f"PVS {f['test_drive']}\n({f['pinv']['n_windows']:,}창)"
                      for f in metrics["folds"]])
    ax.set(ylim=(0, 100))
    ax.set_ylabel("정확도 (%)", color=INK2)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, labelcolor=INK)
    save(fig, "평가 주행별 정확도", "주행 8개로 학습하고 나머지 1개로 평가", "accuracy_by_drive.png", 0.88)


def plot_noise(overall, repeats):
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="white")
    style(ax)
    for r in READOUTS:
        levels = list(overall[r]["noise_accuracy"])
        stats = [overall[r]["noise_accuracy"][v] for v in levels]
        y = np.array([overall[r]["accuracy"]] + [s["mean"] for s in stats]) * 100
        ax.errorbar(range(len(y)), y, [0] + [s["std"] * 100 for s in stats], color=COLORS[r], lw=2,
                    marker=MARKERS[r], ms=8, mec="white", capsize=4, label=NAMES[r])
        for i, v in enumerate(y):
            above = r == "ridge" and i > 0 or r == "pinv" and i == 0
            ax.annotate(f"{v:.1f}", (i, v), (0, 16 if above else -22), textcoords="offset points",
                        ha="center", fontsize=10, color=INK)
    ax.set_xticks(range(len(levels) + 1), ["없음"] + [f"{float(v) * 100:g}%" for v in levels])
    ax.set(ylim=(0, 100), xlim=(-0.3, len(levels) + 0.3))
    ax.set_xlabel("가중치의 상대 오차 (표준편차)", color=INK2)
    ax.set_ylabel("전체 정확도 (%)", color=INK2)
    ax.legend(loc="upper right", frameon=False, labelcolor=INK)
    save(fig, "가중치 오차에 따른 정확도",
         f"{repeats}번 반복한 평균, 막대는 표준편차. 편향에는 오차를 넣지 않음", "weight_noise.png", 0.89)


def main():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    config = json.loads((RESULTS_DIR / "config.json").read_text(encoding="utf-8"))
    plot_confusion(metrics["overall"])
    plot_drives(metrics)
    plot_noise(metrics["overall"], config["weight_noise"]["repeats"])


if __name__ == "__main__":
    main()
