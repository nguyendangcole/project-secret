"""Comprehensive Experiment Runner for Phase 2.

Covers:
  - Single-Station Experiments: S1 through S6 (Table 4.2 in Report)
  - Two-Station Network Experiments: Baseline and N1 through N5 (Table 4.3 in Report)
  - Statistical Protocol: 10 independent replications (seeds 101-110),
    sample mean, sample std, 95% Student-t confidence intervals (t_{9, 0.975} = 2.262),
    and exact theoretical verification.
"""
from __future__ import annotations

import math
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from scenarios.analytic import INF, TheoryResult, theory
from scenarios.queue_network import (
    BASELINE,
    SEEDS,
    T_CRITICAL_9_DOF,
    NetworkMetrics,
    network_theory,
    run_network,
)
from scenarios.queue_station import (
    DEFAULT_ARRIVAL_RATE,
    DEFAULT_END_TIME,
    DEFAULT_SERVICE_RATE,
    StationConfig,
    StationMetrics,
    run_station,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


@dataclass
class StatsSummary:
    mean: float
    std: float
    ci_half: float
    ci_lower: float
    ci_upper: float
    theory: Optional[float]
    inside_ci: Optional[bool]
    rel_error_pct: Optional[float]


def calc_stats(values: List[float], theory_val: Optional[float]) -> StatsSummary:
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        std = 0.0
        ci_half = 0.0
    else:
        std = statistics.stdev(values)
        ci_half = T_CRITICAL_9_DOF * std / math.sqrt(n)
    
    ci_lower = mean - ci_half
    ci_upper = mean + ci_half
    
    inside_ci = None
    rel_err = None
    if theory_val is not None and not math.isnan(theory_val):
        inside_ci = (ci_lower <= theory_val <= ci_upper)
        if abs(theory_val) > 1e-12:
            rel_err = abs(mean - theory_val) / abs(theory_val) * 100.0
        else:
            rel_err = abs(mean - theory_val) * 100.0
            
    return StatsSummary(
        mean=round(mean, 6),
        std=round(std, 6),
        ci_half=round(ci_half, 6),
        ci_lower=round(ci_lower, 6),
        ci_upper=round(ci_upper, 6),
        theory=round(theory_val, 6) if theory_val is not None and not math.isnan(theory_val) else None,
        inside_ci=inside_ci,
        rel_error_pct=round(rel_err, 4) if rel_err is not None else None,
    )


def _worker_run_station(task: Tuple) -> Tuple[int, StationMetrics]:
    seed, rate, config, end_time = task
    station = run_station(rate, config, seed, end_time)
    return seed, station.metrics(end_time)


def _worker_run_network(task: Tuple) -> Tuple[int, NetworkMetrics]:
    seed, rate, config_a, config_b, end_time = task
    res = run_network(rate, config_a, config_b, seed, end_time)
    return seed, res


# -----------------------------------------------------------------------------
# Single-Station Experiment Definitions (S1 - S6)
# -----------------------------------------------------------------------------
def define_single_station_experiments() -> List[Dict[str, Any]]:
    mu = DEFAULT_SERVICE_RATE
    experiments = []

    # S1: M/M/1 - Vary lambda
    for lam in [2.0, 3.5, 4.5]:
        experiments.append({
            "exp_id": "S1",
            "model": "M/M/1",
            "label": f"S1 (lambda={lam})",
            "rate": lam,
            "mu": mu,
            "servers": 1,
            "capacity": INF,
            "varied_param": "lambda",
            "param_value": lam,
        })

    # S2: M/M/c - Vary c
    for c in [1, 2, 4]:
        experiments.append({
            "exp_id": "S2",
            "model": f"M/M/{c}",
            "label": f"S2 (c={c})",
            "rate": 3.5,
            "mu": mu,
            "servers": c,
            "capacity": INF,
            "varied_param": "c",
            "param_value": c,
        })

    # S3: M/M/1/K - Vary K
    for K in [5, 10, 20]:
        experiments.append({
            "exp_id": "S3",
            "model": f"M/M/1/{K}",
            "label": f"S3 (K={K})",
            "rate": 3.5,
            "mu": mu,
            "servers": 1,
            "capacity": K,
            "varied_param": "K",
            "param_value": K,
        })

    # S4: M/M/c/K - Worker vs Buffer Expansion (c in [1, 2, 4], K in [5, 10, 20])
    for c in [1, 2, 4]:
        for K in [5, 10, 20]:
            if K >= c:
                experiments.append({
                    "exp_id": "S4",
                    "model": f"M/M/{c}/{K}",
                    "label": f"S4 (c={c}, K={K})",
                    "rate": 3.5,
                    "mu": mu,
                    "servers": c,
                    "capacity": K,
                    "varied_param": f"c={c},K",
                    "param_value": K,
                    "server_group": c,
                })

    # S5: M/M/n/n - Erlang Loss System (n in [1, 2, 4])
    for n in [1, 2, 4]:
        experiments.append({
            "exp_id": "S5",
            "model": f"M/M/{n}/{n}",
            "label": f"S5 (n={n})",
            "rate": 3.5,
            "mu": mu,
            "servers": n,
            "capacity": n,
            "varied_param": "n",
            "param_value": n,
        })

    # S6: M/M/inf - Vary lambda
    for lam in [2.0, 3.5, 4.5]:
        experiments.append({
            "exp_id": "S6",
            "model": "M/M/inf",
            "label": f"S6 (lambda={lam})",
            "rate": lam,
            "mu": mu,
            "servers": INF,
            "capacity": INF,
            "varied_param": "lambda",
            "param_value": lam,
        })

    return experiments


# -----------------------------------------------------------------------------
# Network Experiment Definitions (Baseline, N1 - N5)
# -----------------------------------------------------------------------------
def define_network_experiments() -> List[Dict[str, Any]]:
    experiments = [
        {
            "exp_id": "Baseline",
            "label": "Baseline",
            "rate": 3.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "none",
            "param_value": 0,
        },
        # N1: Vary offered rate lambda
        {
            "exp_id": "N1",
            "label": "N1 (rate=2.0)",
            "rate": 2.0,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "rate",
            "param_value": 2.0,
        },
        {
            "exp_id": "N1",
            "label": "N1 (rate=3.5)",
            "rate": 3.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "rate",
            "param_value": 3.5,
        },
        {
            "exp_id": "N1",
            "label": "N1 (rate=4.5)",
            "rate": 4.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "rate",
            "param_value": 4.5,
        },
        # N2: Vary cA (Socket I/O slots)
        {
            "exp_id": "N2",
            "label": "N2 (cA=1)",
            "rate": 3.5,
            "servers_a": 1,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "cA",
            "param_value": 1,
        },
        {
            "exp_id": "N2",
            "label": "N2 (cA=2)",
            "rate": 3.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "cA",
            "param_value": 2,
        },
        {
            "exp_id": "N2",
            "label": "N2 (cA=4)",
            "rate": 3.5,
            "servers_a": 4,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "cA",
            "param_value": 4,
        },
        # N3: Vary cB (App workers)
        {
            "exp_id": "N3",
            "label": "N3 (cB=1)",
            "rate": 3.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 1,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "cB",
            "param_value": 1,
        },
        {
            "exp_id": "N3",
            "label": "N3 (cB=2)",
            "rate": 3.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "cB",
            "param_value": 2,
        },
        {
            "exp_id": "N3",
            "label": "N3 (cB=4)",
            "rate": 3.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 4,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "cB",
            "param_value": 4,
        },
        # N4: Vary KB (App capacity)
        {
            "exp_id": "N4",
            "label": "N4 (KB=5)",
            "rate": 3.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 5,
            "mu": 5.0,
            "varied_param": "KB",
            "param_value": 5,
        },
        {
            "exp_id": "N4",
            "label": "N4 (KB=10)",
            "rate": 3.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "KB",
            "param_value": 10,
        },
        {
            "exp_id": "N4",
            "label": "N4 (KB=20)",
            "rate": 3.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 20,
            "mu": 5.0,
            "varied_param": "KB",
            "param_value": 20,
        },
        # N5: Bottleneck Stress Comparison at lambda = 4.5
        {
            "exp_id": "N5",
            "label": "N5 (Weak A: cA=1, cB=2)",
            "rate": 4.5,
            "servers_a": 1,
            "capacity_a": INF,
            "servers_b": 2,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "bottleneck",
            "param_value": "weak_A",
        },
        {
            "exp_id": "N5",
            "label": "N5 (Weak B: cA=2, cB=1)",
            "rate": 4.5,
            "servers_a": 2,
            "capacity_a": INF,
            "servers_b": 1,
            "capacity_b": 10,
            "mu": 5.0,
            "varied_param": "bottleneck",
            "param_value": "weak_B",
        },
    ]
    return experiments


# -----------------------------------------------------------------------------
# Main Execution Logic
# -----------------------------------------------------------------------------
def run_all_single_station_experiments(end_time: float = DEFAULT_END_TIME,
                                      seeds: range = SEEDS) -> List[Dict[str, Any]]:
    exp_defs = define_single_station_experiments()
    print(f"\n[1/2] Running {len(exp_defs)} Single-Station Experiments (S1-S6) across {len(seeds)} seeds...")
    start_time = time.time()

    tasks = []
    task_mapping = []  # (exp_index, seed)
    for idx, exp in enumerate(exp_defs):
        config = StationConfig(
            servers=exp["servers"],
            capacity=exp["capacity"],
            service_rate=exp["mu"],
        )
        for seed in seeds:
            tasks.append((seed, exp["rate"], config, end_time))
            task_mapping.append((idx, seed))

    # Run tasks with ProcessPoolExecutor
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(_worker_run_station, tasks))

    # Group results by experiment
    grouped_metrics: Dict[int, List[StationMetrics]] = {i: [] for i in range(len(exp_defs))}
    for (exp_idx, seed), (_, metrics) in zip(task_mapping, results):
        grouped_metrics[exp_idx].append(metrics)

    processed_results = []
    for idx, exp in enumerate(exp_defs):
        metrics_list = grouped_metrics[idx]
        expected = theory(exp["rate"], exp["mu"], exp["servers"], exp["capacity"])

        stats_r = calc_stats([m.response for m in metrics_list], expected.response if expected else None)
        stats_wq = calc_stats([m.waiting for m in metrics_list], expected.waiting if expected else None)
        stats_l = calc_stats([m.in_system for m in metrics_list], expected.in_system if expected else None)
        stats_lq = calc_stats([m.in_queue for m in metrics_list], expected.in_queue if expected else None)
        stats_u = calc_stats([m.utilization for m in metrics_list], (exp["rate"] / (exp["servers"] * exp["mu"])) if exp["servers"] != INF and expected else None)
        stats_x = calc_stats([m.throughput for m in metrics_list], expected.throughput if expected else None)
        stats_bp = calc_stats([m.blocking for m in metrics_list], expected.blocking if expected else None)
        unfinished_mean = statistics.fmean(m.unfinished for m in metrics_list)

        entry = {
            **exp,
            "response": asdict(stats_r),
            "waiting": asdict(stats_wq),
            "in_system": asdict(stats_l),
            "in_queue": asdict(stats_lq),
            "utilization": asdict(stats_u),
            "throughput": asdict(stats_x),
            "blocking": asdict(stats_bp),
            "unfinished_mean": round(unfinished_mean, 2),
        }
        processed_results.append(entry)

    print(f"Single-Station Experiments completed in {time.time() - start_time:.2f}s")
    return processed_results


def run_all_network_experiments(end_time: float = DEFAULT_END_TIME,
                                seeds: range = SEEDS) -> List[Dict[str, Any]]:
    exp_defs = define_network_experiments()
    print(f"\n[2/2] Running {len(exp_defs)} Network Experiments (Baseline, N1-N5) across {len(seeds)} seeds...")
    start_time = time.time()

    tasks = []
    task_mapping = []
    for idx, exp in enumerate(exp_defs):
        cfg_a = StationConfig(servers=exp["servers_a"], capacity=exp["capacity_a"], service_rate=exp["mu"])
        cfg_b = StationConfig(servers=exp["servers_b"], capacity=exp["capacity_b"], service_rate=exp["mu"])
        for seed in seeds:
            tasks.append((seed, exp["rate"], cfg_a, cfg_b, end_time))
            task_mapping.append((idx, seed))

    with ProcessPoolExecutor() as executor:
        results = list(executor.map(_worker_run_network, tasks))

    grouped_metrics: Dict[int, List[NetworkMetrics]] = {i: [] for i in range(len(exp_defs))}
    for (exp_idx, seed), (_, metrics) in zip(task_mapping, results):
        grouped_metrics[exp_idx].append(metrics)

    processed_results = []
    for idx, exp in enumerate(exp_defs):
        metrics_list = grouped_metrics[idx]
        exp_theory = network_theory(
            exp["rate"], exp["mu"], exp["servers_a"], exp["servers_b"], exp["capacity_b"]
        )
        th_r, th_x, th_b = exp_theory if exp_theory else (None, None, None)

        stats_r = calc_stats([m.response for m in metrics_list], th_r)
        stats_x = calc_stats([m.throughput for m in metrics_list], th_x)
        stats_b = calc_stats([m.rejection for m in metrics_list], th_b)
        unfinished_mean = statistics.fmean(m.unfinished for m in metrics_list)
        offered_mean = statistics.fmean(m.offered for m in metrics_list)
        completed_mean = statistics.fmean(m.completed for m in metrics_list)
        rejected_mean = statistics.fmean(m.rejected for m in metrics_list)

        entry = {
            **exp,
            "response": asdict(stats_r),
            "throughput": asdict(stats_x),
            "rejection": asdict(stats_b),
            "unfinished_mean": round(unfinished_mean, 2),
            "offered_mean": round(offered_mean, 1),
            "completed_mean": round(completed_mean, 1),
            "rejected_mean": round(rejected_mean, 1),
        }
        processed_results.append(entry)

    print(f"Network Experiments completed in {time.time() - start_time:.2f}s")
    return processed_results


def print_summary_tables(station_results: List[Dict[str, Any]],
                         network_results: List[Dict[str, Any]]) -> None:
    print("\n" + "="*95)
    print("SINGLE-STATION EXPERIMENTAL RESULTS (S1-S6) vs THEORY (95% CI)")
    print("="*95)
    print(f"{'Label':<20} {'R_sim ± CI':<18} {'R_th':<10} {'Wq_sim ± CI':<18} {'Wq_th':<10} {'Block_sim':<10} {'Blk_th':<8}")
    print("-" * 95)
    for r in station_results:
        r_str = f"{r['response']['mean']:.3f} ± {r['response']['ci_half']:.3f}"
        r_th = f"{r['response']['theory']:.3f}" if r['response']['theory'] is not None else "-"
        wq_str = f"{r['waiting']['mean']:.3f} ± {r['waiting']['ci_half']:.3f}"
        wq_th = f"{r['waiting']['theory']:.3f}" if r['waiting']['theory'] is not None else "-"
        bp_str = f"{r['blocking']['mean']:.4f}"
        bp_th = f"{r['blocking']['theory']:.4f}" if r['blocking']['theory'] is not None else "-"
        print(f"{r['label']:<20} {r_str:<18} {r_th:<10} {wq_str:<18} {wq_th:<10} {bp_str:<10} {bp_th:<8}")

    print("\n" + "="*95)
    print("TWO-STATION NETWORK EXPERIMENTAL RESULTS (Baseline, N1-N5) vs THEORY (95% CI)")
    print("="*95)
    print(f"{'Label':<24} {'R_net ± CI':<18} {'R_th':<10} {'X_net ± CI':<18} {'X_th':<10} {'Reject ± CI':<18} {'N(T)':<6}")
    print("-" * 95)
    for r in network_results:
        r_str = f"{r['response']['mean']:.3f} ± {r['response']['ci_half']:.3f}"
        r_th = f"{r['response']['theory']:.3f}" if r['response']['theory'] is not None else "-"
        x_str = f"{r['throughput']['mean']:.3f} ± {r['throughput']['ci_half']:.3f}"
        x_th = f"{r['throughput']['theory']:.3f}" if r['throughput']['theory'] is not None else "-"
        b_str = f"{r['rejection']['mean']:.5f} ± {r['rejection']['ci_half']:.5f}"
        unf = f"{r['unfinished_mean']:.1f}"
        print(f"{r['label']:<24} {r_str:<18} {r_th:<10} {x_str:<18} {x_th:<10} {b_str:<18} {unf:<6}")
    print("="*95 + "\n")


def main() -> None:
    station_results = run_all_single_station_experiments()
    network_results = run_all_network_experiments()
    print_summary_tables(station_results, network_results)


if __name__ == "__main__":
    main()
