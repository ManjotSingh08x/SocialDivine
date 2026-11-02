"""Synthetic three-component pipeline for testing pipemon without real models (stdlib only).

Each component allocates and touches memory while loading, takes a while to load, and per
item does CPU work plus a temporary allocation, so pipemon sees real startup, memory and
latency. An eval loop sends queries through encoder -> retrieval -> matcher.

    python3 fake_pipeline.py --mode single          # all components in this process (default)
    python3 fake_pipeline.py --mode multi           # one process per component
    python3 fake_pipeline.py --queries 5 --scale 0.1   # quick (smaller and faster)
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import pipemon as pm  # noqa: E402

# name, load MB, load s, per-item temporary MB, per-item ms
COMPONENTS = [
    ("encoder", 300, 1.0, 64, 120),
    ("retrieval", 100, 0.3, 16, 30),
    ("matcher", 150, 0.5, 32, 80),
]


def touch(nbytes):
    """Allocate and write one byte per page so the memory is resident (counts in RSS)."""
    buf = bytearray(nbytes)
    buf[::4096] = b"\x01" * len(range(0, nbytes, 4096))
    return buf


class Component:
    def __init__(self, name, load_mb, load_s, work_mb, work_ms, scale):
        self.name = name
        self.load_bytes = int(load_mb * scale * 2**20)
        self.load_s = load_s * scale
        self.work_bytes = int(work_mb * scale * 2**20)
        self.work_s = work_ms * scale / 1000
        self.state = None

    def load(self):
        pm.register(self.name, paths=[os.path.abspath(__file__)])
        pm.loading(self.name)
        self.state = touch(self.load_bytes)
        time.sleep(self.load_s)
        pm.ready(self.name)

    def __call__(self, item, x):
        with pm.span(self.name, item):
            tmp = touch(self.work_bytes)
            end = time.perf_counter() + self.work_s
            while time.perf_counter() < end:  # busy CPU, like real compute
                pass
            del tmp
        return x + 1


def run_single(args):
    comps = [Component(*spec, args.scale) for spec in COMPONENTS]
    for c in comps:
        c.load()
    for q in range(args.queries):
        pm.mark("query_sent", item=q)
        x = q
        for c in comps:
            x = c(q, x)
        pm.mark("result_received", item=q)


def worker(spec, scale, inbox, outbox, control):
    comp = Component(*spec, scale)
    comp.load()
    control.put(comp.name)
    while True:
        msg = inbox.get()
        if msg is None:
            outbox.put(None)
            return
        q, x = msg
        outbox.put((q, comp(q, x)))


def run_multi(args):
    queues = [mp.Queue() for _ in range(len(COMPONENTS) + 1)]
    control = mp.Queue()
    procs = [mp.Process(target=worker, args=(spec, args.scale, queues[i], queues[i + 1], control))
             for i, spec in enumerate(COMPONENTS)]
    for p in procs:
        p.start()
    for _ in procs:
        control.get()  # wait until every component is ready
    for q in range(args.queries):
        pm.mark("query_sent", item=q)
        queues[0].put((q, q))
        queues[-1].get()
        pm.mark("result_received", item=q)
    queues[0].put(None)
    queues[-1].get()
    for p in procs:
        p.join()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", choices=["single", "multi"], default="single")
    p.add_argument("--queries", type=int, default=20)
    p.add_argument("--scale", type=float, default=1.0, help="multiplies all sizes and times")
    args = p.parse_args()
    t0 = time.perf_counter()
    (run_single if args.mode == "single" else run_multi)(args)
    print(f"fake pipeline ({args.mode}): {args.queries} queries in {time.perf_counter() - t0:.2f} s; "
          f"pipemon {pm.stats()}")


if __name__ == "__main__":
    main()
