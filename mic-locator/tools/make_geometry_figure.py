"""Отрисовка новой геометрии для визуальной проверки.

Сохраняет docs/geometry_mics.png — круговая решётка при нескольких M, с
подписями микрофонов и центральным M1 в начале координат.
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micarray_sim import core, solve  # noqa: E402
from micarray_sim import visualize  # noqa: E402

L = 2.0
MS = [3, 4, 6, 8]


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    fig, axes = plt.subplots(1, len(MS), figsize=(4.0 * len(MS), 4.4))
    for ax, m in zip(np.atleast_1d(axes), MS):
        pos = core.mic_positions(L, m)
        cols = visualize._palette(m)
        ap = solve.aperture_effective(pos)

        # Окружность, на которой стоят периферийные микрофоны.
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(L / 2 * np.cos(th), L / 2 * np.sin(th), ls=":",
                color="#9aa3b2", lw=1.0, zorder=1)

        # Лучи от центрального микрофона к периферийным — это базы.
        for i in range(1, m):
            ax.plot([pos[0, 0], pos[i, 0]], [pos[0, 1], pos[i, 1]],
                    color="#d7dbe2", lw=0.8, zorder=1)

        ax.scatter(pos[:, 0], pos[:, 1], s=170, c=cols, edgecolors="black",
                   linewidths=1.2, zorder=4)
        for i, (x, y) in enumerate(pos):
            nrm = float(np.hypot(x, y))
            dx, dy = ((0.16 * x / nrm, 0.16 * y / nrm) if nrm > 1e-9
                      else (-0.13, -0.13))
            ax.text(x + dx, y + dy, core.mic_labels(m)[i], color=cols[i],
                    fontsize=10, weight="bold", ha="center", va="center",
                    zorder=5)

        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        ax.set_title(f"M = {m}\nпар {len(core.pairs(m))}, "
                     f"апертура {ap:.2f} м", fontsize=10)
        ax.set_xlabel("x, м")
        if ax is np.atleast_1d(axes)[0]:
            ax.set_ylabel("y, м")
        lim = L * 0.75
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)

    fig.suptitle("Круговая решётка: M1 в центре, остальные по окружности "
                 f"диаметра D = {L} м", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join("docs", "geometry_mics.png")
    os.makedirs("docs", exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"OK  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
