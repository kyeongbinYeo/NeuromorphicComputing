"""6단계 후반부 결과 그림. compare_extensions를 먼저 실행해야 한다.

실행(저장소 최상위): python -m analog_rc.experiments.plot_extensions
seed_results.csv와 confusion.csv만 읽고, 같은 폴더에 PNG를 저장한다.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare_extensions import RESULTS_DIR, SHOWN, fetft_count, mask_name
from .condition_states import FAMILIES
from .extension_states import UNITS
from .plot_conditions import SHOWN as STYLE
from .plot_cross_validation import BLUES, INK, INK2, ROADS, style

MASKS = [mask_name(f) for f in FAMILIES]
FIGURES = (
    ("accuracy_by_devices.png", "마스크 길이와 소자 수에 따른 정확도",
     [(c, f"M={m}, N={n}\nFeTFT {fetft_count(c):,}개") for c, m, n in
      (("M3N8", 3, 8), ("N5", 4, 5), ("N8", 4, 8), ("base", 4, 10), ("N16", 4, 16))]),
    ("accuracy_by_reset.png", "초기화 방식별 정확도 (M=4, N=10)",
     [("base", "F1\n1초 창마다 초기화"), ("F2", "F2\n샘플마다 초기화"), ("F3", "F3\n창 사이 이어받음")]),
    ("accuracy_by_unit.png", "평가 단위별 정확도 (M=4, N=10)",
     [("base", "G1\n주행 하나를 뺌"), ("G2", "G2\n차량 하나를 뺌"), ("G3", "G3\n환경 하나를 뺌")]),
)


def read(name):
    with open(RESULTS_DIR / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def finish(fig, title, note, name, top, bottom=0):
    height = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.02, y=1 - 0.12 / height, ha="left", fontsize=14, color=INK)
    fig.text(0.02, 1 - 0.62 / height, note, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.savefig(RESULTS_DIR / name, dpi=130)
    plt.close(fig)


def plot_accuracy(values, name, title, conditions, low):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True, facecolor="white")
    for ax, mask in zip(axes, MASKS):
        style(ax)
        for k, readout in enumerate(SHOWN):
            label, color, marker = STYLE[readout]
            for i, (c, _) in enumerate(conditions):
                y = values[c, mask, readout] * 100
                x, many = i + (k - 1) * 0.28, len(y) > 1
                ax.plot(x + np.linspace(-0.07, 0.07, len(y)) if many else [x], y, ls="", marker=marker,
                        ms=5 if many else 8, color=color, mec="white", mew=0.6,
                        alpha=0.75 if many else 1, label=label if i == 0 else None)
                if many:
                    ax.plot([x - 0.11, x + 0.11], [y.mean()] * 2, color=INK, lw=1.8)
                ax.annotate(f"{y.mean():.1f}", (x, y.max()), (0, 8), textcoords="offset points",
                            ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(conditions)), [n for _, n in conditions])
        ax.set_ylim(low, 90)
        ax.set_title(f"마스크 {mask}", loc="left", fontsize=11, color=INK)
    axes[0].set_ylabel("전체 정확도 (%)", color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               labelcolor=INK)
    single = any(len(values[c, MASKS[0], SHOWN[0]]) == 1 for c, _ in conditions)
    finish(fig, title, "점은 마스크 시드 10개, 가로선과 숫자는 평균. "
           + ("점이 하나인 조건은 가능한 패턴을 모두 쓴 경우다. " if single else "")
           + f"세로축은 {low}%부터 시작", name, 0.88, 0.06)


def plot_group_confusion(rows, readout):
    fig, axes = plt.subplots(4, 3, figsize=(14, 15), facecolor="white")
    kinds = [(c, unit, name, mask) for c, unit, name in
             (("G2", "vehicle", "차량"), ("G3", "environment", "환경")) for mask in MASKS]
    for line, (c, unit, name, mask) in zip(axes, kinds):
        for ax, (g, drives) in zip(line, UNITS[unit].items()):
            count = np.array([[float(v) for v in list(r.values())[5:]] for r in rows
                              if (r["condition"], r["mask"], r["readout"], r["test_group"])
                              == (c, mask, readout, str(g))])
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
            accuracy = np.trace(count) / count.sum() * 100
            ax.set_title(f"{c} {name} {g} (PVS {'·'.join(map(str, drives))}), 마스크 {mask}, "
                         f"{accuracy:.1f}%", loc="left", fontsize=10, color=INK)
        line[0].set_ylabel("정답", color=INK2)
    for ax in axes[-1]:
        ax.set_xlabel("예측", color=INK2)
    finish(fig, f"뺀 차량과 환경별 혼동행렬: {STYLE[readout][0]}",
           "칸마다 정답 클래스 안의 비율과 창 수. 창 수는 시드 10개의 평균",
           f"confusion_groups_{readout}.png", 0.94)


def main():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    values = {}
    for r in read("seed_results.csv"):
        values.setdefault((r["condition"], r["mask"], r["readout"]), []).append(float(r["accuracy"]))
    values = {k: np.array(v) for k, v in values.items()}
    for name, title, conditions in FIGURES:
        smallest = min(values[c, m, r].min() for c, _ in conditions for m in MASKS for r in SHOWN)
        plot_accuracy(values, name, title, conditions, int(smallest * 10 - 0.5) * 10)
    rows = read("confusion.csv")
    for readout in SHOWN:
        plot_group_confusion(rows, readout)


if __name__ == "__main__":
    main()
