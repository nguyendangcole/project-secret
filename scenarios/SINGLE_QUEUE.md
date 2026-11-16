# Single-station queues (Thai Khang)

## What this part does

Simulates **one service station**. Customers arrive at random, the station has `c` servers and holds at most `K` customers. Changing `c` and `K` gives all six models: M/M/1, M/M/c, M/M/1/K, M/M/c/K, M/M/n/n and M/M/∞.

Each run reports response time (R), waiting time (Wq), mean number in system and in queue (L, Lq), utilization (U), throughput (X), blocking rate, and customers still inside at the end (N(T)). Next to the simulated values it prints the values from the queueing formulas.

## Run it

From the repo folder:

```
python -m scenarios.queue_station          # the six models at lambda 3.5, mu 5 (Table 5.1)
python -m scenarios.test_queue_station     # 20 tests, should print 20/20 passed
```

Any other setting:

```
python -m scenarios.queue_station --servers 2 --capacity 10 --rate 4.5 --mu 5 --time 1000 --seed 102
python -m scenarios.queue_station --servers inf --rate 3.5
python -m scenarios.queue_station --help
```

Options: `--servers` (c, or `inf`), `--capacity` (K, default no limit), `--rate` (lambda), `--mu`, `--time` (T), `--seed`, `--warmup`, `--trace` (prints every event).

On Windows use `python`, not `python3`. In WSL you can use `make station` and `make test`.

## Files

| File | What it holds |
|---|---|
| `scenarios/queue_station.py` | Station, arrival source, measurements, command line |
| `scenarios/analytic.py` | Formulas for the six models (report Appendix A) |
| `scenarios/priority_event_loop.py` | Event loop that handles a departure before an arrival at the same time |
| `scenarios/test_queue_station.py` | Tests for V1–V10, conservation, Little's law, Table 5.1, formulas |

## Using it in your part

**Run one station and compare with the formulas** (experiments):
```python
from scenarios.analytic import theory
from scenarios.queue_station import run_station, StationConfig

config = StationConfig(servers=2, capacity=10, service_rate=5.0)
station = run_station(3.5, config, seed=101, end_time=1000.0)
m = station.metrics(1000.0)
t = theory(3.5, 5.0, 2, 10)
print(m.response, t.response, m.blocking, t.blocking)
```
- Run seeds 101 to 110 and average them. `test_table_5_1_inside_confidence_interval` shows how to build the 95% confidence interval.
- For M/M/∞ set `servers=float("inf")`.
- To skip the warm-up period, pass `warmup=100.0` to `run_station`.
- `theory(...)` returns `None` when a queue without a capacity limit is unstable (lambda ≥ c·mu).
- Close to saturation (for example lambda 4.5, mu 5, one server) 1000 s is too short and the result drifts from the formula. Run longer there.

**Connect two stations A → B** (network): see `test_v8` and `test_v10` in the test file.
- Create the loop with `create_event_loop(T)`.
- Give station A `next_id=<id of B>`; a customer who finishes at A goes to B.
- `job.created` is the time the customer entered the system, for end-to-end time.
- Do timeouts with an event in simulation time. **Do not** use the framework's `wait_for(timeout=...)`, it counts real seconds. A new event type needs one line in `EVENT_PRIORITY`.

**Testing** (examiners): each case V1–V10 is a `test_v...` function in the test file.

## Good to know

- `bucket_width` must be `T / 1000`. A smaller value makes the framework process events out of order. `create_event_loop` already does this.
- The code does not use the framework's `Simulation` class, because it builds its own event loop and the priority rule cannot be added to it.
- If something is unclear, ask Thai Khang or paste the code into an AI and ask it to explain.