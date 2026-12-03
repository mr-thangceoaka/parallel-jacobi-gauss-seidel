#!/usr/bin/env python3
"""
analyze.py - Aggregate experiment results and draw the figures.

Input  : results/raw/*.csv  (one row = one run)
Output : results/summary.csv     - per-configuration statistics: median, min, max, Q1, Q3, IQR, std
         results/speedup.csv     - speedup and efficiency vs. the sequential median
         results/figures/*.png   - figures

Speedup S(p)    = T_seq / T_par(p)   (median t_compute; same for t_total)
Efficiency E(p) = S(p) / p           (OpenMP / MPI only; the GPU has no comparable "p")

Usage: python scripts/analyze.py
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

KEYS = ["problem", "impl", "method", "variant", "stop", "n", "p"]
METRICS = ["t_init", "t_compute", "t_comm", "t_total"]

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def q1(s):
    return s.quantile(0.25)


def q3(s):
    return s.quantile(0.75)


def load():
    files = sorted(glob.glob(os.path.join(RAW, "*.csv")))
    if not files:
        sys.exit("No data in results/raw/. Run scripts/run_experiments.sh first.")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["group"] = os.path.splitext(os.path.basename(f))[0]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def summarize(df):
    agg = {m: ["median", "min", "max", q1, q3, "std"] for m in METRICS}
    agg.update({"iters": "median", "converged": "min", "err": "max", "resid": "max", "run": "count"})
    s = df.groupby(["group"] + KEYS).agg(agg)
    s.columns = ["_".join(c).replace("<lambda>", "") if isinstance(c, tuple) else c for c in s.columns]
    s = s.rename(columns={"run_count": "runs", "iters_median": "iters", "converged_min": "all_converged",
                          "err_max": "err_max", "resid_max": "resid_max"})
    for m in METRICS:
        s[f"{m}_iqr"] = s[f"{m}_q3"] - s[f"{m}_q1"]
    return s.reset_index()


def add_speedup(s):
    """Speedup vs. the sequential run with the same problem / method / stop / n / experiment group."""
    seq = s[s.impl == "seq"][["group", "problem", "method", "stop", "n", "t_compute_median", "t_total_median"]]
    seq = seq.rename(columns={"t_compute_median": "seq_compute", "t_total_median": "seq_total"})
    m = s.merge(seq, on=["group", "problem", "method", "stop", "n"], how="left")
    m["speedup_compute"] = m.seq_compute / m.t_compute_median
    m["speedup_total"] = m.seq_total / m.t_total_median
    cpu = m.impl.isin(["omp", "mpi", "seq"])
    m["eff_compute"] = (m.speedup_compute / m.p).where(cpu)
    m["eff_total"] = (m.speedup_total / m.p).where(cpu)
    return m


def label(r):
    return f"{r.impl}:{r.variant}"


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("  ->", os.path.relpath(path, ROOT))


# ------------------------------------------------------------------ #
def fig_dot(m):
    d = m[m.group == "dot"]
    if d.empty:
        return
    sizes = sorted(d.n.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.6), sharey=False)
    for ax, n in zip(axes if len(sizes) > 1 else [axes], sizes):
        dn = d[d.n == n]
        for (impl, var), g in dn[dn.impl.isin(["omp", "mpi"])].groupby(["impl", "variant"]):
            g = g.sort_values("p")
            ax.plot(g.p, g.speedup_compute, marker="o", ms=3, label=f"{impl}:{var}")
        ps = sorted(dn[dn.impl.isin(["omp", "mpi"])].p.unique())
        ax.plot(ps, ps, "k--", lw=0.8, label="ideal")
        ax.set_xscale("log", base=2)
        ax.set_title(f"Dot product n = {n:.0e}")
        ax.set_xlabel("threads / processes p")
        ax.set_ylabel("speedup (t_compute)")
    axes_list = axes if len(sizes) > 1 else [axes]
    axes_list[-1].legend(fontsize=6, loc="upper left")
    save(fig, "dot_speedup.png")

    # absolute time at the largest size, best p
    n = sizes[-1]
    dn = d[d.n == n].copy()
    best = dn.loc[dn.groupby(["impl", "variant"]).t_compute_median.idxmin()].sort_values("t_compute_median")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    lbl = [f"{r.impl}:{r.variant} (p={r.p})" if r.impl in ("omp", "mpi") else f"{r.impl}:{r.variant}"
           for r in best.itertuples()]
    err = [best.t_compute_median - best.t_compute_min, best.t_compute_max - best.t_compute_median]
    ax.barh(lbl, best.t_compute_median * 1e3, xerr=[e * 1e3 for e in err], capsize=2)
    ax.set_xlabel("t_compute (ms), median, error bar = min-max")
    ax.set_title(f"Dot product n = {n:.0e}: best configuration of each variant")
    ax.invert_yaxis()
    save(fig, "dot_best.png")


def fig_scaling(m, group, method, title, fname):
    d = m[(m.group == group) & (m.method == method)]
    if d.empty:
        return
    sizes = sorted(d.n.unique())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for n in sizes:
        for impl, mk in (("omp", "o"), ("mpi", "s")):
            g = d[(d.n == n) & (d.impl == impl)]
            for var, gg in g.groupby("variant"):
                gg = gg.sort_values("p")
                lbl = f"{impl} n={n}" + (f" ({var})" if g.variant.nunique() > 1 else "")
                axes[0].plot(gg.p, gg.speedup_compute, marker=mk, ms=3, label=lbl)
                axes[1].plot(gg.p, gg.eff_compute, marker=mk, ms=3, label=lbl)
    ps = sorted(d[d.impl.isin(["omp", "mpi"])].p.unique())
    axes[0].plot(ps, ps, "k--", lw=0.8, label="ideal")
    for ax, yl in zip(axes, ["speedup (t_compute)", "efficiency"]):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("p")
        ax.set_ylabel(yl)
    axes[0].legend(fontsize=6)
    fig.suptitle(title)
    save(fig, fname)


def fig_breakdown(m, group, method, fname):
    d = m[(m.group == group) & (m.method == method)]
    if d.empty:
        return
    n = d.n.max()
    d = d[d.n == n].copy()
    d = d.sort_values(["impl", "p"])
    lbl = [f"{r.impl} p={r.p}" if r.impl in ("omp", "mpi") else r.impl for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bottom = None
    for col, name in (("t_init_median", "initialisation"), ("t_compute_median", "computation"), ("t_comm_median", "communication / H2D-D2H")):
        vals = d[col].values
        ax.bar(lbl, vals, bottom=bottom, label=name)
        bottom = vals if bottom is None else bottom + vals
    ax.set_ylabel("time (s), median")
    ax.set_title(f"Time breakdown {method}, n = {n}")
    ax.tick_params(axis="x", rotation=60)
    ax.legend()
    save(fig, fname)


def fig_sync(m):
    d = m[(m.group == "sync") & (m.impl != "seq")]
    if d.empty:
        return
    for n in sorted(d.n.unique()):
        dn = d[d.n == n].copy()
        dn["cfg"] = dn.impl + ":" + dn.variant + " p=" + dn.p.astype(str)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
        for ax, stop in zip(axes, ["diff", "resid"]):
            g = dn[dn.stop == stop].sort_values("cfg")
            err = [g.t_compute_median - g.t_compute_min, g.t_compute_max - g.t_compute_median]
            ax.barh(g.cfg, g.t_compute_median, xerr=err, capsize=2)
            for y, (t, it) in enumerate(zip(g.t_compute_median, g.iters)):
                ax.text(t, y, f" {int(it)} it", va="center", fontsize=6)
            ax.set_title(f"stop = {stop}")
            ax.set_xlabel("t_compute (s)")
        fig.suptitle(f"Jacobi n = {n}: reduction organisation / test every k iterations / vector gathering")
        save(fig, f"sync_n{n}.png")


def fig_gs(m):
    d = m[m.group == "gs"]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for (impl, var, n), g in d[d.impl != "seq"].groupby(["impl", "variant", "n"]):
        g = g.sort_values("p")
        axes[0].plot(g.p, g.speedup_compute, marker="o", ms=3, label=f"{impl}:{var.split('-')[0]} n={n}")
        axes[1].plot(g.p, g.iters, marker="o", ms=3, label=f"{impl}:{var.split('-')[0]} n={n}")
    axes[0].set_ylabel("speedup vs. sequential GS")
    axes[1].set_ylabel("iterations")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("p")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=6)
    fig.suptitle("Gauss-Seidel: exact GS (rowdot) vs block GS (hybrid with Jacobi)")
    save(fig, "gs.png")


def fig_cuda(m):
    d = m[m.group == "cuda"]
    if d.empty:
        return
    sizes = sorted(d.n.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.8))
    for ax, n in zip(axes if len(sizes) > 1 else [axes], sizes):
        g = d[d.n == n].sort_values("variant")
        err = [g.t_compute_median - g.t_compute_min, g.t_compute_max - g.t_compute_median]
        ax.barh(g.variant, g.t_compute_median * 1e3, xerr=[e * 1e3 for e in err], capsize=2)
        for y, (t, it) in enumerate(zip(g.t_compute_median, g.iters)):
            ax.text(t * 1e3, y, f" {int(it)} it", va="center", fontsize=6)
        ax.set_xscale("log")
        ax.set_title(f"GPU Jacobi n = {n}")
        ax.set_xlabel("t_compute (ms, log)")
    save(fig, "cuda_variants.png")


def main():
    df = load()
    bad = df[(df.problem == "linsys") & (df.converged != 1)]
    if len(bad):
        print(f"WARNING: {len(bad)} runs did not converge")
    s = summarize(df)
    m = add_speedup(s)
    s.to_csv(os.path.join(OUT, "summary.csv"), index=False, float_format="%.6g")
    cols = ["group", "problem", "impl", "method", "variant", "stop", "n", "p", "runs", "iters",
            "t_init_median", "t_compute_median", "t_compute_min", "t_compute_max", "t_compute_iqr",
            "t_compute_std", "t_comm_median", "t_total_median", "speedup_compute", "eff_compute",
            "speedup_total", "eff_total", "err_max", "resid_max"]
    m[cols].to_csv(os.path.join(OUT, "speedup.csv"), index=False, float_format="%.6g")
    print("  ->", "results/summary.csv, results/speedup.csv")

    fig_dot(m)
    fig_scaling(m, "jacobi", "jacobi", "Jacobi: speedup & efficiency (vs. sequential Jacobi)", "jacobi_scaling.png")
    fig_breakdown(m, "jacobi", "jacobi", "jacobi_breakdown.png")
    fig_sync(m)
    fig_gs(m)
    fig_cuda(m)


if __name__ == "__main__":
    main()
