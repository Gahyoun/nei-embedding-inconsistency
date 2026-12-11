"""Plot the archived size sweep with explicit numerical labels."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = dict(grid="#a36324", ER="#4054c9", SBM="#6751a2", RGG="#24767a")


def rows(source, name):
    return [json.loads(line) for line in (source / name).read_text(encoding="utf-8").splitlines()]


def curve(ax, pairs, color, marker="o", linestyle="-", filled=True):
    x, y = zip(*sorted(pairs))
    if linestyle != "none":
        ax.plot(x, y, linestyle, color=color, linewidth=1, alpha=0.65)
    ax.plot(x, y, ls="none", marker=marker, ms=4.3, alpha=0.65 if filled else 0.4,
            markerfacecolor=color if filled else "none",
            markeredgewidth=0 if filled else 0.9, markeredgecolor=color)


def main(source, output):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "axes.labelsize": 8.5})
    size = [64, 128, 256, 512, 1024]
    high = rows(source, "res2.jsonl")
    dim12 = rows(source, "res.jsonl")
    critical = {
        (r["n"], r["k"]): r["gamma_c"]
        for file in ("gcbig.jsonl", "gcbig_k5.jsonl")
        for r in rows(source, file)
    }
    fig, axs = plt.subplots(3, 1, figsize=(3.75, 9), layout="constrained")
    a, b, c = axs
    for family, color in COLORS.items():
        for gamma, marker, linestyle in ((0, "o", "-"), (2, "^", "--")):
            curve(a, [(r["N"], r["actual_reduction"]) for r in high
                      if r["fam"] == family and r["gamma"] == gamma], color, marker, linestyle)
            curve(a, [(r["N"], r["actual_reduction"]) for r in dim12
                      if r["fam"] == family and r["gamma"] == gamma and r["N"] > 300],
                  color, marker, "none", filled=False)
        curve(b, [(r["N"], r["rank_eff"]) for r in high if r["fam"] == family and r["gamma"] == 0], color)
    a.set_title("(a) Stress reduction from the restart mean", loc="left", fontsize=9)
    a.set_ylabel(r"$(\langle F_2\rangle-F_{\mathrm{high}})/\langle F_2\rangle$")
    a.set_ylim(-0.03, 1.02)
    b.set_title(r"(b) Numerical effective rank at $\gamma=0$", loc="left", fontsize=9)
    b.set_ylabel("Effective rank")
    b.set_yscale("log", base=2)
    b.set_yticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
    reference = np.array([64, 256])
    b.plot(reference, 2.1 * np.sqrt(reference), ":", color="black", linewidth=0.9, alpha=0.65)
    for k, color in zip(range(5, 9), COLORS.values(), strict=True):
        series = [(n, critical[n, k]) for n in size if (n, k) != (1024, 5)]
        curve(c, series, color)
    c.errorbar([1024], [0.875], yerr=[[0.025], [0.025]], fmt="o", mfc="none",
               color=COLORS["grid"], alpha=0.4, lw=0.9, ms=4.3, capsize=2)
    c.axhline(1, ls=":", color="black", lw=0.9, alpha=0.65)
    c.set_title("(c) Transverse stability of the planar branch", loc="left", fontsize=9)
    c.set_ylabel(r"$\gamma_c(n,k)$")
    c.set_ylim(0.49, 1.04)
    for ax, label, ticks in zip(axs, ("$N$", "$N$", "$n$"), (size, size[:3], size), strict=True):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [str(n) for n in ticks])
        ax.set_xlabel(label)
    fig.savefig(output, dpi=220)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
