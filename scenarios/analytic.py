from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

INF = float("inf")


@dataclass
class TheoryResult:
    response: float
    waiting: float
    in_system: float
    in_queue: float
    throughput: float
    blocking: float


def state_probabilities(offered_load: float, servers: int, capacity: int) -> list:
    weights = []
    for j in range(capacity + 1):
        if j <= servers:
            weights.append(offered_load ** j / math.factorial(j))
        else:
            weights.append(offered_load ** j / (math.factorial(servers) * servers ** (j - servers)))
    total = sum(weights)
    return [w / total for w in weights]


def infinite_servers(rate: float, service_rate: float) -> TheoryResult:
    offered_load = rate / service_rate
    return TheoryResult(1 / service_rate, 0.0, offered_load, 0.0, rate, 0.0)


def unlimited_queue(rate: float, service_rate: float, servers: int) -> Optional[TheoryResult]:
    offered_load = rate / service_rate
    rho = offered_load / servers
    if rho >= 1:
        return None
    tail = offered_load ** servers / (math.factorial(servers) * (1 - rho))
    p0 = 1 / (sum(offered_load ** j / math.factorial(j) for j in range(servers)) + tail)
    waiting = p0 * tail / (servers * service_rate - rate)
    response = waiting + 1 / service_rate
    return TheoryResult(response, waiting, rate * response, rate * waiting, rate, 0.0)


def limited_capacity(rate: float, service_rate: float, servers: int, capacity: int) -> TheoryResult:
    probabilities = state_probabilities(rate / service_rate, servers, capacity)
    blocking = probabilities[capacity]
    throughput = rate * (1 - blocking)
    in_system = sum(j * p for j, p in enumerate(probabilities))
    in_queue = sum((j - servers) * p for j, p in enumerate(probabilities) if j > servers)
    return TheoryResult(in_system / throughput, in_queue / throughput, in_system, in_queue,
                        throughput, blocking)


def theory(rate: float, service_rate: float, servers: float, capacity: float) -> Optional[TheoryResult]:
    if servers == INF:
        return infinite_servers(rate, service_rate)
    if capacity == INF:
        return unlimited_queue(rate, service_rate, int(servers))
    if capacity < servers:
        raise ValueError("capacity must be at least the number of servers")
    return limited_capacity(rate, service_rate, int(servers), int(capacity))