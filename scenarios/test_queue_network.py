"""Tests for the two-station network A -> B (queue_network.py).

Run: python -m scenarios.test_queue_network
"""
from __future__ import annotations

import logging
import sys

from scenarios.analytic import INF
from scenarios.queue_network import (
    SEEDS,
    SOURCE_ID,
    STATION_A_ID,
    STATION_B_ID,
    mean_and_half_width,
    network_metrics,
    network_theory,
    run_network,
)
from scenarios.queue_station import ScriptedSource, Station, StationConfig, create_event_loop

ARRIVAL_RATE = 3.5
SERVICE_RATE = 5.0
END_TIME = 1000.0
SHORT_END_TIME = 100.0
SERVICE_A = 2.0
SERVICE_B = 3.0
TOLERANCE = 1e-9
TABLE_DIGITS = 1e-6

BASELINE_A = StationConfig(servers=2, service_rate=SERVICE_RATE)
BASELINE_B = StationConfig(servers=2, capacity=10, service_rate=SERVICE_RATE)


def run_scripted_network(config_a: StationConfig, config_b: StationConfig, times: list):
    """Network fed with arrivals at fixed times (for exact, hand-checkable cases)."""
    event_loop = create_event_loop(SHORT_END_TIME)
    station_b = Station(STATION_B_ID, config_b, 2)
    station_a = Station(STATION_A_ID, config_a, 1, next_id=STATION_B_ID)
    source = ScriptedSource(SOURCE_ID, STATION_A_ID, times)
    for lp in (source, station_a, station_b):
        event_loop.register_lp(lp)
        lp.set_event_loop(event_loop)
    event_loop.run()
    return network_metrics(station_a, station_b, SHORT_END_TIME, 0.0)


def test_single_job_end_to_end() -> None:
    # One job at t=0: 2 s at A, then 3 s at B, so it leaves at t=5.
    metrics = run_scripted_network(StationConfig(service_time=SERVICE_A),
                                   StationConfig(service_time=SERVICE_B), [0.0])
    assert (metrics.offered, metrics.completed, metrics.rejected) == (1, 1, 0)
    assert abs(metrics.response - (SERVICE_A + SERVICE_B)) < TOLERANCE


def test_second_job_rejected_at_full_b() -> None:
    # B holds one job (c=1, K=1). Jobs at t=0 and t=1 each take 2 s at A
    # with 2 servers at A, so they reach B at t=2 and t=3.
    # The first is still at B (3 s service) when the second arrives -> rejected at B.
    metrics = run_scripted_network(StationConfig(servers=2, service_time=SERVICE_A),
                                   StationConfig(servers=1, capacity=1, service_time=SERVICE_B),
                                   [0.0, 1.0])
    assert (metrics.offered, metrics.completed, metrics.rejected) == (2, 1, 1)
    assert metrics.station_a.completed == 2
    assert abs(metrics.response - (SERVICE_A + SERVICE_B)) < TOLERANCE


def test_network_conservation() -> None:
    # Every external request is completed, rejected, or still inside (report eq. 2.2).
    for config_b in (BASELINE_B, StationConfig(servers=1, capacity=2, service_rate=SERVICE_RATE)):
        metrics = run_network(ARRIVAL_RATE, BASELINE_A, config_b, SEEDS[0], END_TIME)
        assert metrics.offered == metrics.completed + metrics.rejected + metrics.unfinished


def test_unlimited_a_never_rejects() -> None:
    small_b = StationConfig(servers=1, capacity=2, service_rate=SERVICE_RATE)
    metrics = run_network(ARRIVAL_RATE, BASELINE_A, small_b, SEEDS[0], END_TIME)
    assert metrics.rejected > 0
    assert metrics.station_a.blocking == 0.0


def test_end_to_end_at_least_sum_of_services() -> None:
    # A successful request spends at least its two service times in the network,
    # so mean end-to-end response must exceed each station's mean response.
    metrics = run_network(ARRIVAL_RATE, BASELINE_A, BASELINE_B, SEEDS[0], END_TIME)
    assert metrics.response > metrics.station_a.response
    assert metrics.response > metrics.station_b.response


def test_theory_baseline_matches_report() -> None:
    response, throughput, rejection = network_theory(ARRIVAL_RATE, SERVICE_RATE, 2, 2, 10)
    assert abs(response - 0.455802) < TABLE_DIGITS
    assert abs(throughput - 3.499907) < TABLE_DIGITS
    assert abs(rejection - 0.000027) < TABLE_DIGITS


def test_theory_changing_a_does_not_change_loss() -> None:
    # Burke: with unlimited waiting at A, B always sees the same Poisson stream.
    losses = {network_theory(ARRIVAL_RATE, SERVICE_RATE, servers_a, 2, 10)[2]
              for servers_a in (1, 2, 4)}
    assert len(losses) == 1


def test_theory_unstable_a_returns_none() -> None:
    assert network_theory(6.0, SERVICE_RATE, 1, 2, 10) is None


def test_baseline_inside_confidence_interval() -> None:
    runs = [run_network(ARRIVAL_RATE, BASELINE_A, BASELINE_B, seed, END_TIME) for seed in SEEDS]
    expected_response, expected_throughput, _ = network_theory(ARRIVAL_RATE, SERVICE_RATE, 2, 2, 10)
    response, response_hw = mean_and_half_width([run.response for run in runs])
    throughput, throughput_hw = mean_and_half_width([run.throughput for run in runs])
    assert abs(response - expected_response) <= response_hw, (response, response_hw)
    assert abs(throughput - expected_throughput) <= throughput_hw, (throughput, throughput_hw)


def test_weak_b_loses_more_than_weak_a() -> None:
    # N5: a weak A mostly adds delay, a weak B mostly adds loss.
    rate = 4.5
    weak_a = [run_network(rate, StationConfig(servers=1, service_rate=SERVICE_RATE),
                          BASELINE_B, seed, END_TIME) for seed in SEEDS]
    weak_b = [run_network(rate, BASELINE_A,
                          StationConfig(servers=1, capacity=10, service_rate=SERVICE_RATE),
                          seed, END_TIME) for seed in SEEDS]
    mean = lambda runs, key: sum(getattr(run, key) for run in runs) / len(runs)
    assert mean(weak_b, "rejection") > 10 * mean(weak_a, "rejection")
    assert mean(weak_a, "response") > mean(weak_b, "response")


def main() -> int:
    logging.disable(logging.CRITICAL)
    tests = [obj for name, obj in globals().items() if name.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"pass  {test.__name__}")
        except AssertionError as error:
            failed += 1
            print(f"FAIL  {test.__name__}  {error}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())