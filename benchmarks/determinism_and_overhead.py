"""Benchmark: reproducibility and per-step overhead of CoNSA's CycleMind versus
cst_python's threaded Mind (the CST execution model).

A pipeline of K codelets passes a value along memories x0 -> x1 -> ... -> xK;
each codelet adds 1 and logs its name. We measure:

  1. distinct execution orders over R repeated runs (1 = fully reproducible);
  2. share of observations where xK is consistent with x0 (xK == x0 + K): for
     CycleMind after one cycle, for cst_python a fixed wait after the input
     changes (--wait-ms; codelets run every 1 ms on their own threads);
  3. mean wall time per codelet step in CycleMind (overhead of the cycle,
     trace and workspace).

Run:  python benchmarks/determinism_and_overhead.py  [--runs 20]
Numbers depend on the machine; report them with its CPU and Python version.
"""
import argparse
import platform
import statistics
import sys
import threading
import time

from cst_python import Codelet, Mind

from consa import ConsaCodelet, CycleMind

K = 6


def consa_run(cycles, log):
    m = CycleMind([f"x{i}" for i in range(K + 1)], stages=[f"s{i}" for i in range(K)])

    class Inc(ConsaCodelet):
        def __init__(self, mind, i):
            self.reads, self.writes = (f"x{i}",), (f"x{i + 1}",)
            super().__init__(mind, name=f"c{i}")
            self.i = i

        def proc(self):
            log.append(self.name)
            self.put(f"x{self.i + 1}", self.get(f"x{self.i}") + 1)

    for i in range(K):
        m.add(Inc(m, i), f"s{i}")
    ok = 0
    for c in range(cycles):
        m.write("x0", c * 10)
        m.cycle()
        ok += m.read(f"x{K}") == c * 10 + K
    return ok / cycles, m


def cst_run(duration, log, lock, wait_ms):
    mind = Mind()
    mos = [mind.create_memory_object(f"x{i}", 0) for i in range(K + 1)]

    class Inc(Codelet):
        def __init__(self, i):
            super().__init__()
            self.i = i
            self.name = f"c{i}"
            self.time_step = 1          # ms between runs, CST's timer mode

        def access_memory_objects(self):
            pass

        def calculate_activation(self):
            self.activation = 1.0

        def proc(self):
            with lock:
                log.append(self.name)
            mos[self.i + 1].set_info(mos[self.i].get_info() + 1)

    for i in reversed(range(K)):        # insertion order should not matter in CST
        mind.insert_codelet(Inc(i))
    mind.start()
    ok = n = 0
    t_end = time.time() + duration
    c = 0
    while time.time() < t_end:
        mos[0].set_info(c * 10)
        time.sleep(wait_ms / 1000)
        n += 1
        ok += mos[K].get_info() == c * 10 + K
        c += 1
    mind.shutdown()
    return ok / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--cycles", type=int, default=200)
    ap.add_argument("--seconds", type=float, default=0.5)
    ap.add_argument("--wait-ms", type=float, default=20.0, help="wait after each input change (cst_python)")
    a = ap.parse_args()

    orders, coh, per_step = set(), [], []
    for _ in range(a.runs):
        log = []
        c, m = consa_run(a.cycles, log)
        orders.add(tuple(log[:60]))
        coh.append(c)
        per_step.append(statistics.mean(t for *_, t in m.timing))
    print(f"machine: {platform.processor() or platform.machine()}, Python {sys.version.split()[0]}")
    print(f"CycleMind     distinct orders over {a.runs} runs: {len(orders)}; "
          f"coherent xK after one pass: {statistics.mean(coh):.3f}; "
          f"mean step {1e6 * statistics.mean(per_step):.1f} us")

    orders, coh = set(), []
    lock = threading.Lock()
    for _ in range(a.runs):
        log = []
        coh.append(cst_run(a.seconds, log, lock, a.wait_ms))
        orders.add(tuple(log[:60]))
    print(f"cst_python    distinct orders over {a.runs} runs: {len(orders)}; "
          f"coherent xK {a.wait_ms:g} ms after an input change: {statistics.mean(coh):.3f}")


if __name__ == "__main__":
    main()
