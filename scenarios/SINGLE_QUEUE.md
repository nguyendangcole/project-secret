# Single-station queues (Thai Khang)

One configurable station. Setting `c` (servers) and `K` (capacity) gives the six models. The same station is used as A and B in the network.

## The whole system

```
Real system:  Client -> [Socket I/O] -> [App Workers] -> Response

Model:
  Source --lambda--> [ Station A ] --next_id--> [ Station B ] --> Response
  (coroutine)         c_A, K_A, mu_A             c_B, K_B, mu_B
                          | full                     | full
                          v                          v
                       rejected                   rejected

  One way, no retries, FCFS.
```

Inside one station:

```
  arrival --> N >= K ? --yes--> rejected
                 | no
                 v
           free server? --yes--> begin_service --> DEPARTURE after exp(mu)
                 | no                  ^                    |
                 v                     |                    v
             waiting line --- first ---+              end_service --> next station or done
```

Six models = six settings of one station:

| Model | c | K |
|---|---|---|
| M/M/1 | 1 | inf |
| M/M/c | c | inf |
| M/M/1/K | 1 | K |
| M/M/c/K | c | K |
| M/M/n/n | n | n |
| M/M/inf | inf | inf |

Two kinds of runs:

```
(1) One station, each model separately   (2) Network A -> B
    Thai Khang, done                          The Khang

    S1-S6: vary lambda, mu, c, K              baseline: A = M/M/2, B = M/M/2/10, lambda 3.5, mu 5
    measure R, Wq, L, Lq, U, X,               N1 lambda, N2 c_A, N3 c_B, N4 K_B, N5 bottleneck
    blocking, N(T); compare with formulas     measure end-to-end R, throughput, rejection, N(T)
                 \                              /
                  +---> Hung: seeds 101-110, T = 1000 s, mean + 95% CI, plots
```

## Run

In WSL (Ubuntu), from the repo folder:

```
make station                                
make station ARGS="--servers 2 --capacity 10 --rate 4.5 --mu 5"
make station ARGS="--help"
make test                                                
make clean                                                
```

Options for `ARGS`: `--servers` (number or `inf`), `--capacity`, `--rate`, `--mu`, `--time`, `--seed`, `--warmup`, `--trace`.

Without make (Windows): `python -m scenarios.queue_station [options]` and `python -m scenarios.test_queue_station`. 

## Files

| File | Contents |
|---|---|
| `queue_station.py` | Station, Source, measurements, command line |
| `analytic.py` | Formulas for the six models (report Appendix A) |
| `priority_event_loop.py` | Event loop: departure before arrival at the same time |
| `test_queue_station.py` | V1-V10, conservation, Little's law, Table 5.1, formulas |