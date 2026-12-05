"""Original standard-I/O tasks with public, private and withheld inputs."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass


def _reconcile_shipments(text):
    seen = set()
    totals = {}
    for line in text.splitlines()[1:]:
        event, sku, delta = line.split()
        if event not in seen:
            seen.add(event)
            totals[sku] = totals.get(sku, 0) + int(delta)
    return "\n".join(f"{sku} {total}" for sku, total in sorted(totals.items()) if total) or "EMPTY"


def _snapshot_at_cutoff(text):
    header, *rows = text.splitlines()
    _, cutoff = map(int, header.split())
    snapshots = {}
    for row in rows:
        region, timestamp, value = row.split()
        timestamp = int(timestamp)
        if timestamp <= cutoff and (region not in snapshots or timestamp >= snapshots[region][0]):
            snapshots[region] = (timestamp, int(value))
    return "\n".join(f"{region} {state[1]}" for region, state in sorted(snapshots.items())) or "EMPTY"


def _sensor_area(text):
    samples = [tuple(map(int, line.split())) for line in text.splitlines()[1:]]
    area = sum(
        (right_t - left_t) * (left_v + right_v)
        for (left_t, left_v), (right_t, right_v) in zip(samples[:-1], samples[1:], strict=True)
    )
    return str(area)


def _reflecting_grid(text):
    header, data = text.splitlines()
    _, steps = map(int, header.split())
    cells = list(map(int, data.split()))
    for _ in range(steps):
        padded = [cells[0], *cells, cells[-1]]
        cells = [left + 2 * center + right for left, center, right in zip(padded[:-2], cells, padded[2:], strict=True)]
    return " ".join(map(str, cells))


def _service_desks(text):
    header, *jobs = text.splitlines()
    desks, _ = map(int, header.split())
    available = [0] * desks
    result = []
    for job in jobs:
        arrival, duration = map(int, job.split())
        desk = min(range(desks), key=lambda index: (max(arrival, available[index]), index))
        available[desk] = max(arrival, available[desk]) + duration
        result.append(f"{desk + 1} {available[desk]}")
    return "\n".join(result)


def _backorder_log(text):
    header, orders = text.splitlines()
    stock, _ = map(int, header.split())
    result = []
    for change in map(int, orders.split()):
        stock += change
        result.append(f"{max(stock, 0)} {max(-stock, 0)}")
    return "\n".join(result)


@dataclass(frozen=True)
class _Task:
    id: str
    family: str
    split: str
    statement: str
    solve: Callable[[str], str]
    public: tuple[str, ...]
    private: tuple[str, ...]
    fresh: tuple[str, ...]


_TASKS = (
    _Task(
        "reconcile-shipments", "data-processing", "train",
        "Reconcile a warehouse adjustment log. Read n (1..2000), then n lines with event ID, lowercase SKU, and "
        "signed integer quantity change. Only the first line for each event ID counts, even when a repeated line "
        "has different fields. Sum the accepted adjustments per SKU. Print one line 'SKU total' for each "
        "nonzero total in lexicographic SKU order. Print EMPTY if all totals are zero.",
        _reconcile_shipments,
        ("4\ne1 bolts 4\ne2 nuts 3\ne1 nuts 99\ne3 bolts 2",),
        ("2\ne1 a 4\ne2 a -4", "3\ne1 z -7\ne2 a 8\ne2 z 6", "3\ne0 a 0\ne0 a 9\ne1 b 2"),
        ("4\ne2 a -9\ne1 b 8\ne2 b -8\ne3 a 9", "1\ne1 a -2", "2\ne1 ab 1\ne2 a 1"),
    ),
    _Task(
        "snapshot-at-cutoff", "data-processing", "valid",
        "Build a historical snapshot from out-of-order readings. The first line gives n (1..2000) and cutoff T. "
        "Each of the next n lines gives a lowercase region, an integer timestamp, and an integer reading. "
        "For each region, retain the latest reading at or before T. If timestamps tie, take the last line in "
        "input order. Print each retained region and reading, separated by a space, in lexicographic region order. "
        "Print EMPTY when every reading is after T.",
        _snapshot_at_cutoff,
        ("4 8\nwest 7 9\neast 2 3\neast 8 5\nwest 10 4",),
        ("2 0\na 1 3\nb 2 4", "3 2\nz 2 7\nz 1 8\nz 2 6", "3 -1\nb -2 -4\na -1 0\nb -1 -3"),
        ("2 10\na 8 1\na 7 2", "1 0\na 0 5", "2 3\nz 4 2\na 3 -2"),
    ),
    _Task(
        "sensor-area", "numerical", "train",
        "Compute the signed integral of a linearly interpolated sensor signal without floating point. Read n "
        "(1..5000), followed by n lines containing an integer timestamp and a signed integer reading. "
        "Timestamps are strictly increasing and their magnitudes, like the readings, are at most 10^12. "
        "The signal is linear between adjacent samples. Print twice the signed integral from the first to the "
        "last timestamp as one exact integer. A single sample gives zero.",
        _sensor_area,
        ("3\n0 1\n2 3\n5 2",),
        ("1\n9 -31", "3\n-3 -4\n-2 2\n3 3", "2\n0 1000000000000\n1000000000000 999999999999"),
        ("2\n-5 9\n1 -9", "4\n0 1\n2 1\n3 -5\n5 -5", "2\n5 -4\n9 -4"),
    ),
    _Task(
        "reflecting-grid", "numerical", "valid",
        "Advance an integer stencil on a strip of cells. The first line gives n (1..100) and steps (0..20). "
        "The second line gives n signed integer cell values. In one step replace each cell with its old left "
        "neighbor plus twice its own old value plus its old right neighbor. A missing neighbor has the old "
        "value of the edge cell itself. All replacements use the same old row. Print the final row as "
        "space-separated integers.",
        _reflecting_grid,
        ("3 1\n1 2 0",),
        ("1 4\n-8", "2 0\n5 -3", "4 2\n0 3 -2 5"),
        ("3 3\n2 3 4", "2 1\n-1 1", "4 1\n0 0 0 1"),
    ),
    _Task(
        "service-desks", "simulation", "train",
        "Assign jobs to parallel service desks. Read the number of desks d (1..30) and number of jobs "
        "n (1..2000), then n lines with nonnegative arrival time and positive processing time. Jobs arrive in "
        "nondecreasing timestamp order; handle ties in input order. A desk starts the job at the later of its "
        "arrival and the desk's previous finish time. Choose the desk with the earliest possible start, then "
        "lowest desk number. Assign immediately even if all desks are busy. All desks are initially idle. For "
        "each job print its 1-based desk number and finish time.",
        _service_desks,
        ("2 3\n0 4\n1 3\n2 1",),
        ("2 3\n0 5\n1 1\n8 1", "1 3\n0 3\n0 1\n4 2", "3 4\n0 4\n0 3\n0 2\n0 1"),
        ("2 4\n3 2\n3 2\n5 7\n5 1", "1 1\n8 5", "2 3\n0 10\n0 1\n1 2"),
    ),
    _Task(
        "backorder-log", "simulation", "valid",
        "Replay a stock ledger with backorders. Read initial stock S (nonnegative) and number of events n "
        "(1..2000). The second line has n signed integer changes. Positive events add stock and first cover "
        "outstanding backorders. Negative events request items and backorder any unfilled quantity. Zero has "
        "no effect. After each event print two integers, stock on hand and unfilled quantity.",
        _backorder_log,
        ("5 3\n-2 -4 -1",),
        ("0 4\n-5 2 3 6", "5 3\n0 -5 0", "0 3\n-1000000000000 999999999999 2"),
        ("2 3\n-2 -1 1", "1 4\n-4 1 0 6", "0 1\n0"),
    ),
)


def authored_pairs():
    """Return original tasks in the same public/private record format as the contest corpus."""
    splits = {"train": [], "valid": []}
    for task in _TASKS:
        problem_id = f"authored:{task.id}"
        public = {
            "problem_id": problem_id,
            "source": "authored",
            "task_family": task.family,
            "statement": task.statement,
            "public_tests": [{"input": text, "output": task.solve(text)} for text in task.public],
        }
        reference = f"import sys\n\n{inspect.getsource(task.solve)}\nprint({task.solve.__name__}(sys.stdin.read()))\n"
        private = {
            "problem_id": problem_id,
            "private_tests": [{"input": text, "output": task.solve(text)} for text in task.private],
            "reference": reference,
            "fresh_inputs": list(task.fresh),
        }
        splits[task.split].append((public, private))
    return splits
