from __future__ import annotations

import argparse
import logging
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional

from bkitevsim.core import (
    BkSysCoLogicalProcess,
    BkSysLogicalProcessState,
    Event,
)
from scenarios.analytic import INF, TheoryResult, theory
from scenarios.priority_event_loop import PriorityEventLoop

ARRIVAL = "ARRIVAL"
DEPARTURE = "DEPARTURE"
REJECTED = "REJECTED"

EVENT_PRIORITY = {DEPARTURE: 0, ARRIVAL: 1}

BUCKET_COUNT = 1000
SOURCE_SEED_OFFSET = 1000

DEFAULT_ARRIVAL_RATE = 3.5
DEFAULT_SERVICE_RATE = 5.0
DEFAULT_END_TIME = 1000.0
DEFAULT_SEED = 101

REFERENCE_MODELS = (
    ("M/M/1", 1, INF),
    ("M/M/2", 2, INF),
    ("M/M/1/10", 1, 10),
    ("M/M/2/10", 2, 10),
    ("M/M/2/2", 2, 2),
    ("M/M/inf", INF, INF),
)

logger = logging.getLogger("queue_station")


@dataclass
class Job:
    job_id: int
    created: float
    arrived: float = 0.0
    started: float = 0.0


@dataclass
class Visit:
    job_id: int
    arrived: float
    started: float
    finished: float

    @property
    def waiting(self) -> float:
        return self.started - self.arrived

    @property
    def service(self) -> float:
        return self.finished - self.started

    @property
    def response(self) -> float:
        return self.finished - self.arrived


@dataclass
class StationConfig:
    servers: float = 1
    capacity: float = INF
    service_rate: float = 5.0
    service_time: Optional[float] = None


@dataclass
class StationMetrics:
    completed: int
    response: float
    waiting: float
    in_queue: float
    in_system: float
    utilization: float
    throughput: float
    blocking: float
    unfinished: int


class Source(BkSysCoLogicalProcess):
    def __init__(self, lp_id: int, target_id: int, rate: float, seed: int) -> None:
        super().__init__(lp_id, BkSysLogicalProcessState())
        self.target_id = target_id
        self.rate = rate
        self.rng = random.Random(seed)

    async def coroutine_run(self) -> None:
        job_id = 0
        while True:
            gap = self.rng.expovariate(self.rate)
            now = await self.advance_time(gap)
            self.send_event(Event(now, self.lp_id, self.target_id, ARRIVAL, Job(job_id, now)))
            job_id += 1


class ScriptedSource(BkSysCoLogicalProcess):
    def __init__(self, lp_id: int, target_id: int, times: list) -> None:
        super().__init__(lp_id, BkSysLogicalProcessState())
        self.target_id = target_id
        self.times = times

    async def coroutine_run(self) -> None:
        for job_id, t in enumerate(self.times):
            now = await self.wait_until(t)
            self.send_event(Event(now, self.lp_id, self.target_id, ARRIVAL, Job(job_id, now)))


class TimeAverage:
    def __init__(self, start: float) -> None:
        self.start = start
        self.value = 0.0
        self.last_time = 0.0
        self.area = 0.0

    def update(self, now: float, new_value: float) -> None:
        begin = max(self.last_time, self.start)
        if now > begin:
            self.area += self.value * (now - begin)
        self.last_time = now
        self.value = new_value

    def mean(self, end: float) -> float:
        begin = max(self.last_time, self.start)
        tail = self.value * (end - begin) if end > begin else 0.0
        return (self.area + tail) / (end - self.start)


class Station(BkSysCoLogicalProcess):
    def __init__(self, lp_id: int, config: StationConfig, seed: int,
                 warmup: float = 0.0, next_id: Optional[int] = None) -> None:
        super().__init__(lp_id, BkSysLogicalProcessState())
        self.config = config
        self.rng = random.Random(seed)
        self.warmup = warmup
        self.next_id = next_id
        self.busy = 0
        self.waiting = deque()
        self.arrivals = 0
        self.rejected = 0
        self.visits = []
        self.in_queue = TimeAverage(warmup)
        self.in_service = TimeAverage(warmup)

    async def coroutine_run(self) -> None:
        return

    def handle_event(self, event: Event) -> None:
        now = event.timestamp
        job = event.payload
        label = event.event_type
        if event.event_type == ARRIVAL:
            if not self.arrival(now, job):
                label = REJECTED
        elif event.event_type == DEPARTURE:
            self.end_service(now, job)
        self.in_queue.update(now, len(self.waiting))
        self.in_service.update(now, self.busy)
        logger.debug("%10.4f  station %d  %-9s  job %-6d  busy %-3d  queue %d",
                     now, self.lp_id, label, job.job_id, self.busy, len(self.waiting))

    def arrival(self, now: float, job: Job) -> bool:
        job.arrived = now
        if now >= self.warmup:
            self.arrivals += 1
        if self.busy + len(self.waiting) >= self.config.capacity:
            if now >= self.warmup:
                self.rejected += 1
            return False
        if self.busy < self.config.servers:
            self.busy += 1
            self.begin_service(now, job)
        else:
            self.waiting.append(job)
        return True

    def end_service(self, now: float, job: Job) -> None:
        self.visits.append(Visit(job.job_id, job.arrived, job.started, now))
        if self.next_id is not None:
            self.send_event(Event(now, self.lp_id, self.next_id, ARRIVAL, job))
        if self.waiting:
            self.begin_service(now, self.waiting.popleft())
        else:
            self.busy -= 1

    def begin_service(self, now: float, job: Job) -> None:
        job.started = now
        if self.config.service_time is not None:
            duration = self.config.service_time
        else:
            duration = self.rng.expovariate(self.config.service_rate)
        self.send_event(Event(now + duration, self.lp_id, self.lp_id, DEPARTURE, job))

    def metrics(self, end_time: float) -> StationMetrics:
        finished = [v for v in self.visits if v.finished >= self.warmup]
        count = len(finished)
        queue_mean = self.in_queue.mean(end_time)
        busy_mean = self.in_service.mean(end_time)
        if self.config.servers == INF:
            utilization = busy_mean
        else:
            utilization = busy_mean / self.config.servers
        return StationMetrics(
            completed=count,
            response=sum(v.response for v in finished) / count if count else float("nan"),
            waiting=sum(v.waiting for v in finished) / count if count else float("nan"),
            in_queue=queue_mean,
            in_system=queue_mean + busy_mean,
            utilization=utilization,
            throughput=count / (end_time - self.warmup),
            blocking=self.rejected / self.arrivals if self.arrivals else 0.0,
            unfinished=self.busy + len(self.waiting),
        )


def create_event_loop(end_time: float) -> PriorityEventLoop:
    return PriorityEventLoop(end_time, end_time / BUCKET_COUNT, EVENT_PRIORITY)


def run_station(rate: float, config: StationConfig, seed: int, end_time: float,
                warmup: float = 0.0) -> Station:
    event_loop = create_event_loop(end_time)
    station = Station(1, config, seed, warmup)
    source = Source(0, station.lp_id, rate, seed + SOURCE_SEED_OFFSET)
    for lp in (source, station):
        event_loop.register_lp(lp)
        lp.set_event_loop(event_loop)
    event_loop.run()
    return station


def model_name(servers: float, capacity: float) -> str:
    server_text = "inf" if servers == INF else str(int(servers))
    if capacity == INF:
        return "M/M/" + server_text
    return f"M/M/{server_text}/{int(capacity)}"


def theory_text(value: Optional[float], width: int, digits: int) -> str:
    return f"{'-':>{width}}" if value is None else f"{value:{width}.{digits}f}"


def print_header(rate: float, service_rate: float, end_time: float, seed: int) -> None:
    print(f"lambda {rate}  mu {service_rate}  T {end_time:.0f} s  seed {seed}")
    print(f"{'model':<9} {'R':>7} {'theory':>7} {'Wq':>7} {'theory':>7} {'L':>7} {'Lq':>7} "
          f"{'U':>6} {'X':>6} {'block':>7} {'theory':>7} {'N(T)':>5}")


def print_row(name: str, metrics: StationMetrics, expected: Optional[TheoryResult]) -> None:
    print(f"{name:<9} {metrics.response:7.3f} "
          f"{theory_text(expected and expected.response, 7, 3)} "
          f"{metrics.waiting:7.3f} {theory_text(expected and expected.waiting, 7, 3)} "
          f"{metrics.in_system:7.3f} {metrics.in_queue:7.3f} "
          f"{metrics.utilization:6.3f} {metrics.throughput:6.3f} "
          f"{metrics.blocking:7.4f} {theory_text(expected and expected.blocking, 7, 4)} "
          f"{metrics.unfinished:5d}")


def run_and_print(rate: float, service_rate: float, servers: float, capacity: float,
                  end_time: float, seed: int, warmup: float) -> None:
    config = StationConfig(servers=servers, capacity=capacity, service_rate=service_rate)
    metrics = run_station(rate, config, seed, end_time, warmup).metrics(end_time)
    print_row(model_name(servers, capacity), metrics, theory(rate, service_rate, servers, capacity))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate one queueing station. Without --servers it runs the six reference models.")
    parser.add_argument("--servers", type=float, help="number of servers c, or inf")
    parser.add_argument("--capacity", type=float, default=INF, help="total capacity K, default inf")
    parser.add_argument("--rate", type=float, default=DEFAULT_ARRIVAL_RATE, help="arrival rate lambda")
    parser.add_argument("--mu", type=float, default=DEFAULT_SERVICE_RATE, help="service rate per server")
    parser.add_argument("--time", type=float, default=DEFAULT_END_TIME, help="simulated seconds T")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument("--warmup", type=float, default=0.0, help="seconds left out of the measurement")
    parser.add_argument("--trace", action="store_true", help="print every event to stderr")
    args = parser.parse_args()
    if args.servers is not None and args.capacity < args.servers:
        parser.error("--capacity must be at least --servers")
    if args.warmup >= args.time:
        parser.error("--warmup must be shorter than --time")
    return args


def main() -> None:
    args = parse_arguments()
    if args.trace:
        logging.basicConfig(format="%(message)s")
        logger.setLevel(logging.DEBUG)
    print_header(args.rate, args.mu, args.time, args.seed)
    if args.servers is None:
        for _, servers, capacity in REFERENCE_MODELS:
            run_and_print(args.rate, args.mu, servers, capacity, args.time, args.seed, args.warmup)
    else:
        run_and_print(args.rate, args.mu, args.servers, args.capacity, args.time, args.seed, args.warmup)


if __name__ == "__main__":
    main()