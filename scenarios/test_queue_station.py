from __future__ import annotations

import logging
import math
import statistics
import sys

from bkitevsim.core import BkSysCoEventLoop, Event
from scenarios.analytic import INF, theory
from scenarios.queue_station import (
    ARRIVAL,
    REFERENCE_MODELS,
    Job,
    ScriptedSource,
    Source,
    Station,
    StationConfig,
    create_event_loop,
    run_station,
)

SHORT_END_TIME = 100.0
FIXED_SERVICE = 2.0
SECOND_STAGE_SERVICE = 3.0
ARRIVAL_RATE = 3.5
SERVICE_RATE = 5.0
END_TIME = 1000.0
SEEDS = range(101, 111)
T_CRITICAL_9_DOF = 2.262
TOLERANCE = 1e-9
SOURCE_ID = 0
STATION_A_ID = 1
STATION_B_ID = 2
SECOND_SEED = 202
SOURCE_SEED = 1101
TABLE_DIGITS = 1e-6

TABLE_5_1 = {
    "M/M/1": (0.666667, 0.466667, 3.500000, 0.0),
    "M/M/2": (0.227920, 0.027920, 3.500000, 0.0),
    "M/M/1/10": (0.608529, 0.408529, 3.469742, 0.008645),
    "M/M/2/10": (0.227882, 0.027882, 3.499907, 0.000027),
    "M/M/2/2": (0.200000, 0.0, 3.059126, 0.125964),
    "M/M/inf": (0.200000, 0.0, 3.500000, 0.0),
}

OTHER_LEVELS = (
    (2.0, 4.0, 4, INF),
    (4.5, 6.0, 2, 5),
    (4.5, 4.0, 1, 5),
    (2.0, 5.0, 4, 4),
)


class CheckedStation(Station):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_in_system = 0
        self.max_busy = 0

    def handle_event(self, event: Event) -> None:
        super().handle_event(event)
        self.max_in_system = max(self.max_in_system, self.busy + len(self.waiting))
        self.max_busy = max(self.max_busy, self.busy)


def run_scripted(config: StationConfig, times: list) -> Station:
    event_loop = create_event_loop(SHORT_END_TIME)
    station = Station(STATION_A_ID, config, 1)
    source = ScriptedSource(SOURCE_ID, station.lp_id, times)
    for lp in (source, station):
        event_loop.register_lp(lp)
        lp.set_event_loop(event_loop)
    event_loop.run()
    return station


def run_tie_case(event_loop: BkSysCoEventLoop) -> Station:
    station = Station(STATION_A_ID, StationConfig(capacity=1, service_time=FIXED_SERVICE), 1)
    event_loop.register_lp(station)
    station.set_event_loop(event_loop)
    event_loop.schedule_event(Event(0.0, SOURCE_ID, station.lp_id, ARRIVAL, Job(0, 0.0)))
    event_loop.schedule_event(
        Event(FIXED_SERVICE, SOURCE_ID, station.lp_id, ARRIVAL, Job(1, FIXED_SERVICE)))
    event_loop.run()
    return station


def run_network(config_a: StationConfig, config_b: StationConfig) -> tuple:
    event_loop = create_event_loop(END_TIME)
    station_b = CheckedStation(STATION_B_ID, config_b, SECOND_SEED)
    station_a = CheckedStation(STATION_A_ID, config_a, SEEDS[0], next_id=STATION_B_ID)
    source = Source(SOURCE_ID, STATION_A_ID, ARRIVAL_RATE, SOURCE_SEED)
    for lp in (source, station_a, station_b):
        event_loop.register_lp(lp)
        lp.set_event_loop(event_loop)
    event_loop.run()
    return event_loop, station_a, station_b


def test_v1_single_job_starts_immediately() -> None:
    station = run_scripted(StationConfig(service_time=FIXED_SERVICE), [0.0])
    visit = station.visits[0]
    assert (visit.started, visit.finished, visit.waiting) == (0.0, FIXED_SERVICE, 0.0)


def test_v2_infinite_servers_never_wait() -> None:
    station = run_scripted(StationConfig(servers=INF, service_time=FIXED_SERVICE), [0.0] * 3)
    assert len(station.visits) == 3
    assert all(visit.started == 0.0 for visit in station.visits)


def test_v3_full_station_rejects() -> None:
    station = run_scripted(StationConfig(capacity=1, service_time=FIXED_SERVICE), [0.0, 1.0])
    assert (station.arrivals, len(station.visits), station.rejected) == (2, 1, 1)
    assert station.visits[0].finished == FIXED_SERVICE


def test_v4_third_job_waits_fcfs() -> None:
    station = run_scripted(StationConfig(servers=2, service_time=FIXED_SERVICE), [0.0] * 3)
    waits = {visit.job_id: visit.waiting for visit in station.visits}
    assert waits == {0: 0.0, 1: 0.0, 2: FIXED_SERVICE}


def test_v5_loss_system_rejects_without_queue() -> None:
    config = StationConfig(servers=2, capacity=2, service_time=FIXED_SERVICE)
    station = run_scripted(config, [0.0, 0.0, 1.0])
    assert station.rejected == 1
    assert len(station.visits) == 2


def test_v6_departure_before_arrival_at_same_time() -> None:
    plain = run_tie_case(BkSysCoEventLoop(end_time=SHORT_END_TIME, bucket_width=1.0))
    ordered = run_tie_case(create_event_loop(SHORT_END_TIME))
    assert plain.rejected == 1
    assert ordered.rejected == 0
    assert len(ordered.visits) == 2


def test_v7_same_seed_same_output() -> None:
    config = StationConfig(service_rate=SERVICE_RATE)
    first = run_station(ARRIVAL_RATE, config, SEEDS[0], END_TIME).metrics(END_TIME)
    second = run_station(ARRIVAL_RATE, config, SEEDS[0], END_TIME).metrics(END_TIME)
    assert first == second


def test_v8_two_stage_single_job() -> None:
    event_loop = create_event_loop(SHORT_END_TIME)
    station_b = Station(STATION_B_ID, StationConfig(service_time=SECOND_STAGE_SERVICE), 2)
    station_a = Station(STATION_A_ID, StationConfig(service_time=FIXED_SERVICE), 1,
                        next_id=STATION_B_ID)
    source = ScriptedSource(SOURCE_ID, STATION_A_ID, [0.0])
    for lp in (source, station_a, station_b):
        event_loop.register_lp(lp)
        lp.set_event_loop(event_loop)
    event_loop.run()
    assert len(station_a.visits) == 1 and len(station_b.visits) == 1
    assert station_b.visits[0].arrived == FIXED_SERVICE
    assert station_b.visits[0].finished == FIXED_SERVICE + SECOND_STAGE_SERVICE


def test_v9_coroutines_finish_and_no_duplicate_completion() -> None:
    event_loop, station_a, station_b = run_network(
        StationConfig(servers=2, service_rate=SERVICE_RATE),
        StationConfig(servers=2, capacity=10, service_rate=SERVICE_RATE))
    assert all(task.done() for task in event_loop._lp_coroutines.values())
    for station in (station_a, station_b):
        job_ids = [visit.job_id for visit in station.visits]
        assert len(job_ids) == len(set(job_ids))


def test_v10_network_with_finite_b_conserves_jobs() -> None:
    _, station_a, station_b = run_network(
        StationConfig(servers=2, service_rate=SERVICE_RATE),
        StationConfig(servers=1, capacity=2, service_rate=SERVICE_RATE))
    assert station_b.rejected > 0
    unfinished = (station_a.busy + len(station_a.waiting)
                  + station_b.busy + len(station_b.waiting))
    rejected = station_a.rejected + station_b.rejected
    assert station_a.arrivals == len(station_b.visits) + rejected + unfinished
    assert station_b.max_in_system <= 2 and station_b.max_busy <= 1


def test_response_equals_waiting_plus_service() -> None:
    config = StationConfig(servers=2, capacity=10, service_rate=SERVICE_RATE)
    station = run_station(ARRIVAL_RATE, config, SEEDS[0], END_TIME)
    assert all(abs(v.response - v.waiting - v.service) < TOLERANCE for v in station.visits)


def test_single_station_conservation() -> None:
    config = StationConfig(servers=1, capacity=5, service_rate=SERVICE_RATE)
    station = run_station(ARRIVAL_RATE, config, SEEDS[0], END_TIME)
    metrics = station.metrics(END_TIME)
    assert station.arrivals == metrics.completed + station.rejected + metrics.unfinished


def test_littles_law() -> None:
    config = StationConfig(servers=2, capacity=10, service_rate=SERVICE_RATE)
    metrics = run_station(ARRIVAL_RATE, config, SEEDS[0], END_TIME).metrics(END_TIME)
    assert metrics.unfinished == 0
    assert abs(metrics.in_system - metrics.throughput * metrics.response) < TOLERANCE


def test_metrics_do_not_change_station_state() -> None:
    station = run_station(ARRIVAL_RATE, StationConfig(), SEEDS[0], END_TIME)
    before = (station.in_queue.area, station.in_queue.last_time, station.in_service.area)
    first = station.metrics(END_TIME)
    after = (station.in_queue.area, station.in_queue.last_time, station.in_service.area)
    assert before == after
    assert first == station.metrics(END_TIME)


def test_late_event_does_not_hide_earlier_events() -> None:
    late_service = SHORT_END_TIME * 2
    last_arrival = SHORT_END_TIME - FIXED_SERVICE
    station = run_scripted(StationConfig(service_time=late_service), [0.0, last_arrival])
    assert station.arrivals == 2
    assert station.busy == 1 and len(station.waiting) == 1


def mean_response_interval(rate: float, config: StationConfig) -> tuple:
    responses = [run_station(rate, config, seed, END_TIME).metrics(END_TIME).response for seed in SEEDS]
    half_width = T_CRITICAL_9_DOF * statistics.stdev(responses) / math.sqrt(len(responses))
    return statistics.mean(responses), half_width


def test_formulas_match_table_5_1() -> None:
    for name, servers, capacity in REFERENCE_MODELS:
        expected = theory(ARRIVAL_RATE, SERVICE_RATE, servers, capacity)
        computed = (expected.response, expected.waiting, expected.throughput, expected.blocking)
        assert all(abs(a - b) < TABLE_DIGITS for a, b in zip(computed, TABLE_5_1[name])), name


def test_formulas_report_unstable_queue() -> None:
    assert theory(4.5, 4.0, 1, INF) is None
    assert theory(10.0, 5.0, 2, INF) is None
    assert theory(4.5, 4.0, 1, 5) is not None


def test_formulas_obey_littles_law() -> None:
    for rate, service_rate, servers, capacity in OTHER_LEVELS:
        result = theory(rate, service_rate, servers, capacity)
        assert abs(result.in_system - result.throughput * result.response) < TOLERANCE
        assert abs(result.in_queue - result.throughput * result.waiting) < TOLERANCE


def test_table_5_1_inside_confidence_interval() -> None:
    for name, servers, capacity in REFERENCE_MODELS:
        config = StationConfig(servers=servers, capacity=capacity, service_rate=SERVICE_RATE)
        center, half_width = mean_response_interval(ARRIVAL_RATE, config)
        assert abs(center - TABLE_5_1[name][0]) <= half_width, name


def test_simulation_matches_formulas_at_other_levels() -> None:
    for rate, service_rate, servers, capacity in OTHER_LEVELS:
        config = StationConfig(servers=servers, capacity=capacity, service_rate=service_rate)
        center, half_width = mean_response_interval(rate, config)
        expected = theory(rate, service_rate, servers, capacity).response
        assert abs(center - expected) <= half_width, (rate, service_rate, servers, capacity)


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