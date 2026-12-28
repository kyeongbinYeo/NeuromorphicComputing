"""6-2단계 결과 그림. search_masks를 먼저 실행해야 한다.

실행(저장소 최상위): python -m analog_rc.experiments.plot_mask_search
CSV와 selection.json만 읽고, 같은 폴더에 PNG를 저장한다.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .compare_conditions import read_json
from .mask_search_states import FAMILIES, METHODS, Config, fits_sample
from .plot_conditions import SHOWN as STYLE
from .plot_cross_validation import BLUES, INK, INK2, ROADS, style
from .search_masks import RESULTS_DIR, SHOWN

METHOD_NAMES = {1: "방식 1: slot마다 다른 가중치", 2: "방식 2: 모든 slot에 같은 가중치"}
METHOD_STYLE = {1: ("#257de0", "o"), 2: ("#f47230", "s")}
READOUT_NAMES = {r: STYLE[r][0] for r in SHOWN}


def read(name):
    with open(RESULTS_DIR / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def finish(fig, title, note, name, top, bottom=0.0):
    height = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.02, y=1 - 0.12 / height, ha="left", fontsize=14, color=INK)
    fig.text(0.02, 1 - 0.62 / height, note, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.savefig(RESULTS_DIR / name, dpi=130)
    plt.close(fig)


def plot_masks(seeds):
    """1차: 마스크 값별 정확도. 시드 0~4만 쓴다."""
    names = [f.name for f in FAMILIES.values()]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True, facecolor="white")
    lowest = 100.0
    for line, length in zip(axes, (3, 4)):
        for ax, method in zip(line, METHODS):
            style(ax)
            for k, readout in enumerate(SHOWN):
                label, color, marker = STYLE[readout]
                for i, mask in enumerate(names):
                    y = np.array([float(r["accuracy"]) * 100 for r in seeds
                                  if (r["condition"], r["mask"], r["M"], r["N"], r["method"], r["readout"])
                                  == ("window", mask, str(length), "8", str(method), readout)
                                  and int(r["seed"]) < 5])
                    x, many = i + (k - 0.5) * 0.4, len(y) > 1
                    lowest = min(lowest, y.min())
                    ax.plot(x + np.linspace(-0.09, 0.09, len(y)) if many else [x], y, ls="", marker=marker,
                            ms=5.5 if many else 8, color=color, mec="white", mew=0.6,
                            label=label if i == 0 else None)
                    if many:
                        ax.plot([x - 0.14, x + 0.14], [y.mean()] * 2, color=INK, lw=1.6)
                    ax.annotate(f"{y.mean():.1f}", (x, y.max()), (0, 7), textcoords="offset points",
                                ha="center", fontsize=8.5, color=INK)
            ax.set_title(f"M={length}, N=8, {METHOD_NAMES[method]}", loc="left", fontsize=11, color=INK)
            ax.set_xticks(range(len(names)), names)
        line[0].set_ylabel("전체 정확도 (%)", color=INK2)
    low = int(lowest // 5 * 5)
    axes[0, 0].set_ylim(low, max(ax.get_ylim()[1] for ax in axes.flat) + 1.5)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               labelcolor=INK)
    finish(fig, "마스크 값별 정확도 (1차)", "점은 마스크 시드 0~4, 가로선과 숫자는 평균. 점이 하나인 조건은 가능한 "
           f"패턴을 모두 쓴 경우다. 세로축은 {low}%부터 시작", "accuracy_by_mask.png", 0.92, 0.04)


def config_of(row):
    family = next(k for k, f in FAMILIES.items() if f.name == row["mask"])
    return Config(family, int(row["M"]), int(row["N"]))


def plot_fetft(rows, selection):
    """2차: FeTFT 수에 따른 정확도. 채운 점은 10 ms 안에 들어가는 M=3이다."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=True, facecolor="white")
    chosen = {m: Config(*(selection["b"][str(m)][k] for k in Config._fields)) for m in METHODS}
    for ax, readout in zip(axes, SHOWN):
        style(ax)
        for r in (r for r in rows if r["readout"] == readout):
            c, method = config_of(r), int(r["method"])
            color, marker = METHOD_STYLE[method]
            x, y = int(r["n_fetft"]), float(r["accuracy_mean"]) * 100
            inside = fits_sample(c)
            ax.plot([x], [y], ls="", marker=marker, ms=8.5, color=color, mfc=color if inside else "white",
                    mew=1.6, mec=color, zorder=3)
            if c == chosen[method]:
                ax.plot([x], [y], ls="", marker="o", ms=18, mfc="none", mec=INK, mew=1.4, zorder=4)
                ax.annotate(f"방식 {method} 선택\n{c.label}\n{y:.1f}%", (x, y), (14, -46) if method == 1 else (-125, 14),
                            textcoords="offset points", fontsize=9, color=INK,
                            arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
        ax.set_xscale("log")
        ticks = sorted({int(r["n_fetft"]) for r in rows})
        shown = [t for i, t in enumerate(ticks) if i == 0 or t / ticks[i - 1] > 1.12]
        ax.set_xticks(shown, [f"{t:,}" for t in shown], rotation=45)
        ax.minorticks_off()
        ax.set_xlabel("FeTFT 수 (G+와 G-, 편향 제외, 로그 눈금)", color=INK2)
        ax.set_title(READOUT_NAMES[readout], loc="left", fontsize=11, color=INK)
    axes[0].set_ylabel("전체 정확도 (%)", color=INK2)
    handles = [Line2D([], [], ls="", marker=METHOD_STYLE[m][1], ms=8.5, color=METHOD_STYLE[m][0],
                      label=METHOD_NAMES[m]) for m in METHODS]
    handles += [Line2D([], [], ls="", marker="o", ms=8.5, color=INK2, label="채운 점: M=3, 9.3 ms (10 ms 안)"),
                Line2D([], [], ls="", marker="o", ms=8.5, color=INK2, mfc="white", mew=1.6,
                       label="빈 점: M=4, 12.4 ms (10 ms 초과)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, labelcolor=INK)
    finish(fig, "FeTFT 수에 따른 정확도 (2차)", "점 하나가 구성 하나이고 마스크 시드의 평균이다. 검은 원은 (b) 9개 경우의 "
           "내부 검증 평균으로 고른 구성. 두 그림의 세로축 범위는 다르다", "accuracy_by_fetft.png", 0.88, 0.06)


def plot_confusion(rows, selection, readout, name):
    kinds = (("b", "주행 제외"), ("F3", "F3 창 사이 이어받음"), ("G2", "G2 차량 제외"), ("G3", "G3 환경 제외"))
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5), facecolor="white")
    for line, method in zip(axes, METHODS):
        for ax, (condition, title) in zip(line, kinds):
            count = np.array([[float(r[k]) for k in ("predicted_asphalt", "predicted_cobblestone",
                                                     "predicted_dirt", "diverged")] for r in rows
                              if (r["condition"], r["method"], r["readout"]) == (condition, str(method), readout)])
            ratio = count / count.sum(axis=1, keepdims=True)
            ax.imshow(ratio, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
            for i, j in np.ndindex(count.shape):
                ax.text(j, i, f"{ratio[i, j] * 100:.1f}%\n{count[i, j]:,.1f}", ha="center", va="center",
                        fontsize=10, color="white" if ratio[i, j] > 0.5 else INK)
            ax.set_xticks(range(4), ROADS + ["발산(오답)"])
            ax.set_yticks(range(3), ROADS)
            ax.tick_params(length=0, colors=INK2)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.set_title(f"방식 {method}, {title}, {np.trace(count) / count.sum() * 100:.1f}%", loc="left",
                         fontsize=11, color=INK)
        line[0].set_ylabel("정답", color=INK2)
    for ax in axes[-1]:
        ax.set_xlabel("예측", color=INK2)
    b = selection["b"]
    finish(fig, f"최종 구성의 혼동행렬: {READOUT_NAMES[readout]}",
           f"방식 1은 {b['1']['config']}, 방식 2는 {b['2']['config']}. 칸마다 정답 클래스 안의 비율과 창 수(시드 평균)",
           name, 0.89)


def main():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    selection = read_json(RESULTS_DIR / "selection.json")
    plot_masks(read("seed_results.csv"))
    plot_fetft(read("second_comparison.csv"), selection)
    for readout in SHOWN:
        plot_confusion(read("confusion.csv"), selection, readout, f"confusion_final_{readout}.png")


if __name__ == "__main__":
    main()
