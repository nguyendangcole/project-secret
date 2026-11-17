from __future__ import annotations

import argparse
import math
import statistics
from dataclasses import dataclass
from typing import Optional

from scenarios.analytic import INF, theory
from scenarios.queue_station import (
    DEFAULT_ARRIVAL_RATE,
    DEFAULT_END_TIME,
    DEFAULT_SERVICE_RATE,
    SOURCE_SEED_OFFSET,
    Source,
    Station,
    StationConfig,
    StationMetrics,
    create_event_loop,
)

SOURCE_ID = 0
STATION_A_ID = 1
STATION_B_ID = 2
B_SEED_OFFSET = 500
SEEDS = range(101, 111)
T_CRITICAL_9_DOF = 2.262          # 95% CI with 10 replications

BASELINE = dict(rate=DEFAULT_ARRIVAL_RATE, servers_a=2, servers_b=2, capacity_b=10)

# Experiments of the design report: (label, changed parameters)
EXPERIMENTS = (
    ("baseline", {}),
    ("N1 rate=2.0", dict(rate=2.0)),
    ("N1 rate=4.5", dict(rate=4.5)),
    ("N2 cA=1", dict(servers_a=1)),
    ("N2 cA=4", dict(servers_a=4)),
    ("N3 cB=1", dict(servers_b=1)),
    ("N3 cB=4", dict(servers_b=4)),
    ("N4 KB=5", dict(capacity_b=5)),
    ("N4 KB=20", dict(capacity_b=20)),
    ("N5 weak A", dict(rate=4.5, servers_a=1, servers_b=2)),
    ("N5 weak B", dict(rate=4.5, servers_a=2, servers_b=1)),
)


@dataclass
class NetworkMetrics:
    offered: int            # external arrivals in the window
    completed: int          # successful completions at B in the window
    rejected: int           # rejections at A or B in the window
    unfinished: int         # jobs still inside A or B at the end
    response: float         # mean end-to-end response of successful requests
    throughput: float       # successful completions per second
    rejection: float        # rejected / offered
    station_a: StationMetrics
    station_b: StationMetrics


def run_network(rate: float, config_a: StationConfig, config_b: StationConfig, seed: int,
                end_time: float, warmup: float = 0.0) -> NetworkMetrics:
    event_loop = create_event_loop(end_time)
    station_b = Station(STATION_B_ID, config_b, seed + B_SEED_OFFSET, warmup)
    station_a = Station(STATION_A_ID, config_a, seed, warmup, next_id=STATION_B_ID)
    source = Source(SOURCE_ID, STATION_A_ID, rate, seed + SOURCE_SEED_OFFSET)
    for lp in (source, station_a, station_b):
        event_loop.register_lp(lp)
        lp.set_event_loop(event_loop)
    event_loop.run()
    return network_metrics(station_a, station_b, end_time, warmup)


def network_metrics(station_a: Station, station_b: Station, end_time: float,
                    warmup: float) -> NetworkMetrics:
    entered = {visit.job_id: visit.arrived for visit in station_a.visits}   # external arrival time
    delays = [visit.finished - entered[visit.job_id]
              for visit in station_b.visits if visit.finished >= warmup]
    metrics_a = station_a.metrics(end_time)
    metrics_b = station_b.metrics(end_time)
    rejected = station_a.rejected + station_b.rejected
    return NetworkMetrics(
        offered=station_a.arrivals,
        completed=len(delays),
        rejected=rejected,
        unfinished=metrics_a.unfinished + metrics_b.unfinished,
        response=sum(delays) / len(delays) if delays else float("nan"),
        throughput=len(delays) / (end_time - warmup),
        rejection=rejected / station_a.arrivals if station_a.arrivals else 0.0,
        station_a=metrics_a,
        station_b=metrics_b,
    )


def network_theory(rate: float, service_rate: float, servers_a: float, servers_b: float,
                   capacity_b: float) -> Optional[tuple]:
    """Exact steady-state values when A has unlimited waiting room.

    A's departures are then Poisson (Burke's theorem), so B behaves as an
    isolated queue fed at the same rate. Returns (response, throughput, rejection).
    """
    stage_a = theory(rate, service_rate, servers_a, INF)
    stage_b = theory(rate, service_rate, servers_b, capacity_b)
    if stage_a is None or stage_b is None:
        return None
    return stage_a.response + stage_b.response, stage_b.throughput, stage_b.blocking


def mean_and_half_width(values: list) -> tuple:
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, float("nan")
    return mean, T_CRITICAL_9_DOF * statistics.stdev(values) / math.sqrt(len(values))


def run_experiment(label: str, changes: dict, service_rate: float, end_time: float,
                   warmup: float, seeds) -> None:
    setting = {**BASELINE, **changes}
    config_a = StationConfig(servers=setting["servers_a"], service_rate=service_rate)
    config_b = StationConfig(servers=setting["servers_b"], capacity=setting["capacity_b"],
                             service_rate=service_rate)
    runs = [run_network(setting["rate"], config_a, config_b, seed, end_time, warmup)
            for seed in seeds]
    response, response_hw = mean_and_half_width([run.response for run in runs])
    throughput, throughput_hw = mean_and_half_width([run.throughput for run in runs])
    rejection, rejection_hw = mean_and_half_width([run.rejection for run in runs])
    unfinished = statistics.fmean(run.unfinished for run in runs)
    expected = network_theory(setting["rate"], service_rate, setting["servers_a"],
                              setting["servers_b"], setting["capacity_b"])
    theory_r, theory_x, theory_b = expected if expected else (float("nan"),) * 3
    print(f"{label:<12} {response:7.4f} ±{response_hw:6.4f} {theory_r:7.4f}   "
          f"{throughput:7.4f} ±{throughput_hw:6.4f} {theory_x:7.4f}   "
          f"{rejection:8.5f} ±{rejection_hw:7.5f} {theory_b:8.5f}   {unfinished:5.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-station network A -> B, experiments N1-N5.")
    parser.add_argument("--mu", type=float, default=DEFAULT_SERVICE_RATE, help="service rate per slot")
    parser.add_argument("--time", type=float, default=DEFAULT_END_TIME, help="simulated seconds T")
    parser.add_argument("--warmup", type=float, default=0.0, help="seconds left out of the measurement")
    parser.add_argument("--runs", type=int, default=len(SEEDS), help="number of replications")
    args = parser.parse_args()
    seeds = list(SEEDS)[:args.runs]
    print(f"mu {args.mu}  T {args.time:.0f} s  warm-up {args.warmup:.0f} s  {len(seeds)} runs  (mean ± 95% CI)")
    print(f"{'experiment':<12} {'R_net':>7} {'':>7} {'theory':>7}   {'X_net':>7} {'':>7} {'theory':>7}   "
          f"{'reject':>8} {'':>8} {'theory':>8}   {'N(T)':>5}")
    for label, changes in EXPERIMENTS:
        run_experiment(label, changes, args.mu, args.time, args.warmup, seeds)


if __name__ == "__main__":
    main()