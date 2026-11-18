"""Essential Phase 2 Visualizations strictly matching Table 1.1 of Phase 1 Design Report.

Runs simulations directly in-memory and outputs ONLY the 4 core plots:
  1. fig1_demand_vs_delay.png       (Question 1: S1 M/M/1 Demand vs Delay)
  2. fig2_workers_impact.png        (Question 2: S2 M/M/c Worker scaling)
  3. fig3_capacity_vs_workers.png   (Question 3: S4 M/M/c/K Capacity vs Workers trade-off)
  4. fig4_bottleneck_stress.png     (Question 4: N5 Network Bottleneck Weak A vs Weak B)
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(RESULTS_DIR, ".mpl_cache"))

import matplotlib.pyplot as plt
import numpy as np

from scenarios.experiments_runner import (
    run_all_network_experiments,
    run_all_single_station_experiments,
)

PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "lines.linewidth": 2,
    "lines.markersize": 7,
    "grid.alpha": 0.5,
    "grid.linestyle": "--",
})


# -----------------------------------------------------------------------------
# 1. Question 1: How does increasing demand change delay? (S1 M/M/1)
# -----------------------------------------------------------------------------
def plot_q1_demand_vs_delay(station_data: List[Dict[str, Any]]) -> None:
    s1_items = sorted([d for d in station_data if d["exp_id"] == "S1"], key=lambda x: x["rate"])
    lambdas = [d["rate"] for d in s1_items]
    wq_sim = [d["waiting"]["mean"] for d in s1_items]
    wq_ci = [d["waiting"]["ci_half"] for d in s1_items]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(lambdas, wq_sim, yerr=wq_ci, fmt='o', color='#1f77b4',
                capsize=5, label='Simulation (Mean ± 95% CI)', zorder=4)

    lam_dense = np.linspace(1.5, 4.8, 100)
    mu = 5.0
    wq_curve = lam_dense / (mu * (mu - lam_dense))
    ax.plot(lam_dense, wq_curve, 'r--', label=r'Theory: $W_q = \frac{\lambda}{\mu(\mu - \lambda)}$')

    for x, y in zip(lambdas, wq_sim):
        ax.annotate(f"{y:.3f}s", (x, y), textcoords="offset points", xytext=(-10, 10), fontweight='bold')

    ax.set_xlabel(r"Arrival Rate $\lambda$ (jobs/s)")
    ax.set_ylabel(r"Mean Waiting Time $W_q$ (s)")
    ax.set_title("Question 1: Demand vs Delay in M/M/1 (mu = 5.0)")
    ax.grid(True)
    ax.legend()

    out = os.path.join(PLOTS_DIR, "fig1_demand_vs_delay.png")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Generated: {out}")


# -----------------------------------------------------------------------------
# 2. Question 2: How much do extra workers help? (S2 M/M/c)
# -----------------------------------------------------------------------------
def plot_q2_workers_impact(station_data: List[Dict[str, Any]]) -> None:
    s2_items = sorted([d for d in station_data if d["exp_id"] == "S2"], key=lambda x: x["servers"])
    servers = [d["servers"] for d in s2_items]
    wq_sim = [d["waiting"]["mean"] for d in s2_items]
    wq_ci = [d["waiting"]["ci_half"] for d in s2_items]
    wq_th = [d["waiting"]["theory"] for d in s2_items]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(servers, wq_sim, yerr=wq_ci, fmt='o-', color='#2ca02c',
                capsize=5, label='Simulation (Mean ± 95% CI)', markersize=8, zorder=4)
    ax.plot(servers, wq_th, 'r--', marker='x', label='Theory (Erlang-C)')

    for x, y, th in zip(servers, wq_sim, wq_th):
        ax.annotate(f"Sim: {y:.4f}s\nTh: {th:.4f}s", (x, y),
                    textcoords="offset points", xytext=(12, -5), fontsize=9)

    ax.set_xticks(servers)
    ax.set_xlabel("Number of Parallel Workers c")
    ax.set_ylabel(r"Mean Waiting Time $W_q$ (s) [log scale]")
    ax.set_title("Question 2: Worker Count vs Waiting Time in M/M/c (lambda=3.5, mu=5)")
    ax.set_yscale("log")
    ax.grid(True, which="both")
    ax.legend()

    out = os.path.join(PLOTS_DIR, "fig2_workers_impact.png")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Generated: {out}")


# -----------------------------------------------------------------------------
# 3. Question 3: How useful is more capacity? (S4 M/M/c/K: Worker vs Buffer)
# -----------------------------------------------------------------------------
def plot_q3_capacity_vs_workers(station_data: List[Dict[str, Any]]) -> None:
    s4_items = [d for d in station_data if d["exp_id"] == "S4"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {1: '#1f77b4', 2: '#2ca02c', 4: '#ff7f0e'}

    for c in [1, 2, 4]:
        group = sorted([d for d in s4_items if d["servers"] == c], key=lambda x: x["capacity"])
        caps = [d["capacity"] for d in group]
        bp_sim = [d["blocking"]["mean"] for d in group]
        bp_ci = [d["blocking"]["ci_half"] for d in group]
        bp_th = [d["blocking"]["theory"] for d in group]

        r_sim = [d["response"]["mean"] for d in group]
        r_ci = [d["response"]["ci_half"] for d in group]

        ax1.errorbar(caps, bp_sim, yerr=bp_ci, fmt='o-', color=colors[c],
                     capsize=4, label=f'c={c} Sim')
        ax1.plot(caps, bp_th, '--', color=colors[c], alpha=0.5, label=f'c={c} Theory')

        ax2.errorbar(caps, r_sim, yerr=r_ci, fmt='s-', color=colors[c],
                     capsize=4, label=f'c={c} Sim')

    ax1.set_xlabel("Total Capacity K")
    ax1.set_ylabel(r"Blocking Probability $b_P$ [log scale]")
    ax1.set_title("Blocking Rate across (c, K)")
    ax1.set_yscale("log")
    ax1.grid(True, which="both")
    ax1.legend(ncol=2, fontsize=8)

    ax2.set_xlabel("Total Capacity K")
    ax2.set_ylabel("Mean Response Time R (s)")
    ax2.set_title("Response Time across (c, K)")
    ax2.grid(True)
    ax2.legend(fontsize=9)

    fig.suptitle("Question 3: Worker Expansion vs Buffer Expansion in M/M/c/K", fontsize=13)
    out = os.path.join(PLOTS_DIR, "fig3_capacity_vs_workers.png")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Generated: {out}")


# -----------------------------------------------------------------------------
# 4. Question 4: Which network station limits performance? (N5 Bottleneck)
# -----------------------------------------------------------------------------
def plot_q4_bottleneck_stress(network_data: List[Dict[str, Any]]) -> None:
    n5_items = sorted([d for d in network_data if d["exp_id"] == "N5"], key=lambda x: x["param_value"])

    labels = ["Weak Stage A\n(cA=1, cB=2)", "Weak Stage B\n(cA=2, cB=1)"]
    response = [d["response"]["mean"] for d in n5_items]
    response_ci = [d["response"]["ci_half"] for d in n5_items]

    rejection = [d["rejection"]["mean"] * 100 for d in n5_items]  # in %
    rejection_ci = [d["rejection"]["ci_half"] * 100 for d in n5_items]

    unfinished = [d["unfinished_mean"] for d in n5_items]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4.2))
    colors = ['#3498db', '#e74c3c']

    # 1. Latency
    bars1 = ax1.bar(labels, response, yerr=response_ci, capsize=6, color=colors, alpha=0.85, width=0.45)
    ax1.set_ylabel("Mean Latency R_net (s)")
    ax1.set_title("Latency (Delayed at Stage A)")
    ax1.grid(axis='y')
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.05, f"{yval:.2f}s", ha='center', va='bottom', fontweight='bold')

    # 2. Rejection Rate
    bars2 = ax2.bar(labels, rejection, yerr=rejection_ci, capsize=6, color=colors, alpha=0.85, width=0.45)
    ax2.set_ylabel("Network Rejection Rate (%)")
    ax2.set_title("Rejection (Dropped at Stage B)")
    ax2.grid(axis='y')
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.2, f"{yval:.2f}%", ha='center', va='bottom', fontweight='bold')

    # 3. Unfinished
    bars3 = ax3.bar(labels, unfinished, color=colors, alpha=0.85, width=0.45)
    ax3.set_ylabel("Mean Jobs Stranded N(T)")
    ax3.set_title("Stranded Jobs inside Network")
    ax3.grid(axis='y')
    for bar in bars3:
        yval = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2.0, yval + 0.2, f"{yval:.1f}", ha='center', va='bottom', fontweight='bold')

    fig.suptitle("Question 4: Bottleneck Stress Comparison at High Load (lambda=4.5, mu=5.0)", fontsize=13, y=1.03)
    out = os.path.join(PLOTS_DIR, "fig4_bottleneck_stress.png")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Generated: {out}")


def main() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    print("\nRunning simulations in-memory for the 4 core Phase 2 plots...")
    station_data = run_all_single_station_experiments()
    network_data = run_all_network_experiments()

    print(f"\nGenerating 4 essential plots into {PLOTS_DIR}...")
    plot_q1_demand_vs_delay(station_data)
    plot_q2_workers_impact(station_data)
    plot_q3_capacity_vs_workers(station_data)
    plot_q4_bottleneck_stress(network_data)
    print("\n[OK] 4 essential plots generated directly in-memory!")


if __name__ == "__main__":
    main()
