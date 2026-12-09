"""Training-only synthetic workspace tasks with deterministic reference generation."""

import csv
import json
from collections import Counter
from io import StringIO
from itertools import chain

_JSON_FORMAT = "Use one JSON line with sorted keys, a space after commas and colons, and one final newline."


def _json(value):
    return json.dumps(value, sort_keys=True) + "\n"


def _orders():
    orders = [
        {"order_id": "ORD-001", "state": "pending", "items": ["clip", "tape"]},
        {"order_id": "ORD-002", "state": "packed", "items": ["brush"], "packed_at": "2031-04-15T08:00:00Z"},
        {"order_id": "ORD-003", "state": "shipped", "items": ["tray"], "shipped_at": "2031-04-15T07:15:00Z"},
    ]
    transitions = {"pending": "packed", "packed": "shipped"}
    timestamp = "2031-04-15T09:30:00Z"
    updated = []
    for order in orders:
        stage = transitions.get(order["state"])
        updated.append({**order, "state": stage, f"{stage}_at": timestamp} if stage else order)
    return (
        "order-fulfillment-state-machine",
        "Process each entry in orders.json once, in its original position. A pending order becomes packed "
        "and gains packed_at. A packed order becomes shipped and gains shipped_at. A shipped order stays "
        f"unchanged. Set each new timestamp to {timestamp} and preserve all previous fields. Write the resulting "
        f"array to orders_updated.json. {_JSON_FORMAT}",
        {"orders.json": _json(orders)},
        {"orders_updated.json": _json(updated)},
    )


def _inventory():
    sizes = (
        (("C300", 5, "11:15", "G"), ("B200", 15, "09:30", "D"), ("A100", 30, "10:00", "A"),
         ("E500", 18, "10:10", "H"), ("F600", 2, "08:50", "J")),
        (("A100", 28, "10:00", "M"), ("B200", 20, "09:45", "X"), ("D400", 12, "08:00", "O"),
         ("E500", 18, "10:10", "P"), ("F600", 3, "08:49", "Q")),
    )
    first, second = (
        [{"sku": sku, "quantity": units, "last_updated": f"2031-07-01T{clock}:00Z", "bin": location}
         for sku, units, clock, location in batch]
        for batch in sizes
    )
    winners = {}
    for row in chain(first, second):
        sku = row["sku"]
        key = (row["last_updated"], row["quantity"])
        if sku not in winners or key > winners[sku][0]:
            winners[sku] = (key, row)
    return (
        "warehouse-catalog-reconciliation",
        "Find warehouse B's current snapshot in the frozen catalog. Search for title words and narrow to current "
        "records when needed. Merge that snapshot with warehouse_a.json into merged_inventory.json. "
        "For every SKU keep the full record "
        "with the later UTC timestamp. At equal timestamps choose the greater quantity. At equal timestamps and "
        "quantities choose warehouse A, including its bin. Sort the output array by SKU. "
        + _JSON_FORMAT,
        {"warehouse_a.json": _json(first)},
        {"merged_inventory.json": _json([winners[sku][1] for sku in sorted(winners)])},
        [
            {"id": "warehouse-b-archive", "title": "Warehouse B archived snapshot",
             "text": _json([{"sku": "B200", "quantity": 70, "last_updated": "2031-07-01T09:55:00Z", "bin": "A"}])},
            {"id": "warehouse-b-current", "title": "Warehouse B current snapshot", "text": _json(second)},
            {"id": "warehouse-queue", "title": "Warehouse dispatch queue", "text": "No outbound freight today."},
        ],
    )


def _credits():
    ledger = {"tick": 26, "available": {"C7": 8, "D9": 3}}
    claims = [
        {"id": "Q1", "member": "C7", "units": 5, "expires": 26},
        {"id": "Q2", "member": "D9", "units": 2, "expires": 25},
        {"id": "Q3", "member": "C7", "units": 4, "expires": 40},
        {"id": "Q4", "member": "C7", "units": 2, "expires": 35},
    ]
    outcomes = []
    remaining = ledger["available"].copy()
    for claim in claims:
        member, requested = claim["member"], claim["units"]
        if claim["expires"] < ledger["tick"]:
            outcome = "expired"
        elif requested > remaining[member]:
            outcome = "insufficient"
        else:
            outcome = "accepted"
            remaining[member] -= requested
        outcomes.append({"id": claim["id"], "result": outcome})
    return (
        "support-credit-window",
        "Process claims.json from first to last using ledger.json. A claim expires when expires is less than the "
        "ledger tick. Otherwise accept only when the member has enough available units, deducting units immediately. "
        "Write updated_ledger.json with the original tick and remaining balances. Write receipts.json as an array "
        "in claim order with id and result fields only. Result labels are expired, insufficient, and accepted. "
        + _JSON_FORMAT,
        {"ledger.json": _json(ledger), "claims.json": _json(claims)},
        {"updated_ledger.json": _json({**ledger, "available": remaining}), "receipts.json": _json(outcomes)},
    )


def _ranked_csv():
    scores = (
        "id,name,score\n11,Adi,88\n2,Bo,92\n10,Cai,88\n4,Dara,92\n5,Eli,78\n6,Fen,85\n"
    )
    rows = list(csv.DictReader(StringIO(scores)))
    ranked = sorted(rows, key=lambda row: (-int(row["score"]), int(row["id"])))
    cutoff = int(ranked[2]["score"])
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=("id", "name", "score"), lineterminator="\n")
    writer.writeheader()
    writer.writerows(row for row in ranked if int(row["score"]) >= cutoff)
    return (
        "csv-filter-and-rank",
        "Create top_three.csv from students.csv. Rank rows by descending score, breaking ties by increasing numeric ID. "
        "Select the first three rows and any subsequent rows tied with the third row's score. Preserve the header "
        "and original column order. Separate columns with commas and end each row with a newline.",
        {"students.csv": scores},
        {"top_three.csv": buffer.getvalue()},
    )


def _invoices():
    invoices = [
        {"invoice_id": identifier, "amount_due": due, "status": "unpaid"}
        for identifier, due in (("INV-003", 7500), ("INV-001", 15000), ("INV-002", 20000), ("INV-005", 13000))
    ]
    payments = [
        {"payment_id": payment, "invoice_id": invoice, "amount_paid": paid}
        for payment, invoice, paid in (
            ("PAY-001", "INV-001", 18000),
            ("PAY-002", "INV-002", 5000),
            ("PAY-003", "INV-004", 3000),
            ("PAY-004", "INV-002", 2500),
            ("PAY-005", "INV-005", 13000),
        )
    ]
    totals = Counter()
    for payment in payments:
        totals[payment["invoice_id"]] += payment["amount_paid"]
    updated = []
    for invoice in sorted(invoices, key=lambda row: row["invoice_id"]):
        balance = max(0, invoice["amount_due"] - totals[invoice["invoice_id"]])
        updated.append({**invoice, "amount_due": balance, "status": "unpaid" if balance else "paid"})
    return (
        "json-reconcile-payments",
        "Create reconciled_invoices.json from invoices.json and payments.json. All amounts are integer cents. "
        "Deduct every payment from its matching invoice, clamp the final balance to zero, and set status to paid "
        "exactly when the balance is zero. Ignore payments without a matching invoice. Preserve the record fields "
        "and sort the output array by invoice_id. " + _JSON_FORMAT,
        {"invoices.json": _json(invoices), "payments.json": _json(payments)},
        {"reconciled_invoices.json": _json(updated)},
    )


def _dispatch():
    objects = "id,title,shelf\nF12,Blue paper,West\nF07,Glazed cup,East\nF03,Mirror frame,West\nF20,Loom shuttle,East\n"
    corrections = "id,title,decision\nF07,White cup,print\nF12,Blue folio,print\nF03,Glass frame,hold\nAX2,,print\n"
    by_id = {row["id"]: row for row in csv.DictReader(StringIO(objects))}
    ready = []
    held = []
    for review in csv.DictReader(StringIO(corrections)):
        record = by_id.get(review["id"])
        if record:
            if review["decision"] == "print":
                ready.append((record["shelf"], review["id"], review["title"]))
            else:
                held.append(review["id"])
    print_rows = "".join(f"{shelf}\t{identifier}\t{title}\n" for shelf, identifier, title in sorted(ready))
    return (
        "exhibit-catalog-label-dispatch",
        "Retrieve the current exhibit label corrections from the frozen catalog. Join the correction CSV with "
        "objects.csv by id. Ignore any row without a match in both sources. "
        "For print decisions use the corrected title and the original shelf. Write print.tsv with the tab-separated "
        "header shelf,id,title (using tabs in place of the commas) and rows sorted by shelf then id. "
        "Write hold.txt with one id per hold decision in alphabetical order. End each output line with a newline.",
        {"objects.csv": objects},
        {"print.tsv": "shelf\tid\ttitle\n" + print_rows, "hold.txt": "".join(f"{item}\n" for item in sorted(held))},
        [
            {"id": "label-draft", "title": "Exhibit label draft corrections",
             "text": "id,title,decision\nF07,Yellow cup,print\nF12,Blue paper,hold\n"},
            {"id": "label-current", "title": "Exhibit label current corrections", "text": corrections},
            {"id": "label-historical", "title": "Exhibit label historic index", "text": "F20 was acquired in spring."},
        ],
    )


def _job_schedule():
    # id, ready tick, priority, processing ticks, expedited at an optional tick
    jobs = (
        ("J5", 3, 2, 3, 4), ("J2", 0, 2, 3, 0), ("J8", 8, 1, 2, None),
        ("J4", 1, 1, 3, 3), ("J1", 0, 2, 2, None), ("J6", 3, 1, 1, None),
        ("J3", 1, 1, 2, None), ("J7", 5, 2, 2, 6), ("J9", 8, 1, 3, None),
    )
    capacity = [1, 1, 1, 1, 2, 0, 1, 2, 1]
    waiting = set(jobs)
    schedule = {}
    for tick, slots in enumerate(capacity):
        eligible = sorted(
            (job for job in waiting if job[1] <= tick),
            key=lambda job: (0 if job[4] is not None and job[4] <= tick else job[2], job[1], job[0]),
        )
        for job in eligible[:slots]:
            waiting.remove(job)
            schedule[job[0]] = (tick, tick + job[3])
    result = "".join(
        f"{job},{schedule[job][0]},{schedule[job][1]}\n" if job in schedule else f"{job},queued,queued\n"
        for job, *_ in sorted(jobs)
    )
    return (
        "state-simulation-chronicle",
        "Schedule the fictional finishing line for ticks 0 through 8. Read jobs.csv and slots.csv. "
        "Each tick has a fresh allocation of start slots. A job joins the queue at ready and stays there until started. "
        "At the beginning of each tick, any waiting job whose boost time has arrived takes priority 0. "
        "A blank boost means no boost. Fill the tick's slots from waiting jobs by lowest priority number, then earliest "
        "ready tick, then ascending job ID. Started jobs leave the queue immediately and finish at start plus duration. "
        "Finishes do not consume start slots and boosts do not change started jobs. Retain finishes after tick 8. "
        "Write schedule.csv with header job,start,finish. Sort by job ID and use queued in both time columns for "
        "a job still waiting after tick 8. End every line with a newline.",
        {
            "jobs.csv": "job,ready,priority,duration,boost\n" + "".join(
                f"{job},{ready},{priority},{duration},{boost if boost is not None else ''}\n"
                for job, ready, priority, duration, boost in jobs
            ),
            "slots.csv": "tick,slots\n" + "".join(f"{tick},{slots}\n" for tick, slots in enumerate(capacity)),
        },
        {"schedule.csv": "job,start,finish\n" + result},
    )


def _inventory_revisions():
    initial = {"C1": 5, "C2": 3, "C3": 7, "C4": 2, "C6": 4, "C9": 3, "C10": 5, "C11": 2}
    reported = {"C1": 6, "C2": 4, "C3": 8, "C4": 1, "C6": 2, "C9": 5, "C10": 4, "C12": 4}
    # Batch, component, revision, delta. The latest revision for each pair replaces the earlier entry.
    corrections = (
        (2, "C1", 1, 2), (1, "C4", 1, -4), (1, "C3", 2, -1), (2, "C10", 1, -1),
        (1, "C3", 1, 6), (1, "C6", 1, -5), (2, "C6", 1, 0), (3, "C12", 1, 2),
        (3, "C2", 1, 1), (2, "C1", 2, 1), (3, "C4", 1, 2), (2, "C11", 1, 3),
    )
    revisions = {}
    for batch, component, revision, delta in corrections:
        key = (batch, component)
        if key not in revisions or revision > revisions[key][0]:
            revisions[key] = revision, delta
    counts = dict.fromkeys(reported, 0) | initial
    clamped = set()
    for batch in range(1, 4):
        for component in reported:
            candidate = counts[component] + revisions.get((batch, component), (0, 0))[1]
            if candidate < 0:
                clamped.add(component)
            counts[component] = max(0, candidate)
            if batch == 2 and int(component[1:]) % 3 == 0:
                counts[component] += 2
    lines = ["component,initial,net,final,status\n"]
    for component in sorted(initial.keys() | reported.keys(), key=lambda item: int(item[1:])):
        start = initial.get(component, 0)
        ending = counts[component] if component in reported else 0
        if component not in reported:
            status = "REMOVED"
        elif ending != reported[component]:
            status = "MISMATCH"
        else:
            status = "CLAMPED" if component in clamped else "OK"
        lines.append(f"{component},{start},{ending - start},{ending},{status}\n")
    return (
        "artifact-reconciliation-matrix",
        "Build reconciliation.csv from the opening.csv counts and audit.json. Audit has reported closing counts "
        "and adjustment rows written as [batch, component, revision, delta]. For each (batch, component) keep only "
        "the highest revision and process batches 1, 2, 3 in order. Start a newly reported component at zero. "
        "For each reported component, apply its selected delta or zero, clamp a negative count to zero immediately, "
        "and remember every component that was clamped. After batch 2 adjustments and clamping, add two to the count "
        "of each reported component whose numeric ID is divisible by three. An opening-only component closes at zero "
        "and ignores adjustments. Report computed counts and net as final minus initial. Choose status in this order "
        "REMOVED for opening-only, MISMATCH if computed and reported closings differ, CLAMPED if they match and a clamp "
        "occurred, OK otherwise. Use header component,initial,net,final,status. Include the union of component IDs "
        "sorted by numeric suffix and end every line with a newline.",
        {
            "opening.csv": "component,count\n" + "".join(f"{key},{value}\n" for key, value in initial.items()),
            "audit.json": _json({"reported": reported, "adjustments": corrections}),
        },
        {"reconciliation.csv": "".join(lines)},
    )


def _transfer_allowances():
    queue = [
        {"id": "T7", "lane": "warm", "requested": 5}, {"id": "T8", "lane": "cold", "requested": 5},
        {"id": "T9", "lane": "warm", "requested": 4}, {"id": "T10", "lane": "ambient", "requested": 2},
        {"id": "T11", "lane": "cold", "requested": 3},
    ]
    limits = {"cold": 7, "warm": 8}
    balances = limits.copy()
    results = []
    for transfer in queue:
        lane = transfer["lane"]
        granted = min(transfer["requested"], balances.get(lane, 0))
        if lane in balances:
            balances[lane] -= granted
        results.append({"id": transfer["id"], "granted": granted})
    return (
        "transfer-lane-catalog-allowances",
        "Use the current Cedar depot transfer allowances from the frozen catalog to process transfers.json. "
        "Process transfers in source order. Grant up to the units left for the transfer's lane, with partial "
        "grants allowed. A lane absent from the allowance notice grants zero units. Deduct units immediately. "
        "Write transfers_applied.json as an array in source order, each object containing only id and granted. "
        + _JSON_FORMAT,
        {"transfers.json": _json(queue)},
        {"transfers_applied.json": _json(results)},
        [
            {"id": "cedar-depot-draft", "title": "Cedar depot draft transfer allowances",
             "text": _json({"cold": 5, "warm": 12, "ambient": 4})},
            {"id": "cedar-depot-current", "title": "Cedar depot current transfer allowances", "text": _json(limits)},
            {"id": "birch-depot-current", "title": "Birch depot current transfer allowances",
             "text": _json({"cold": 9, "warm": 9})},
        ],
    )


def _restoration_labels():
    measurements = "lot,kind,width\nL3,paper,18\nL9,linen,29\nL4,paper,25\nL2,foil,26\nL7,linen,27\n"
    thresholds = {"paper": 25, "linen": 29}
    keep = []
    for row in csv.DictReader(StringIO(measurements)):
        kind, width = row["kind"], int(row["width"])
        if kind in thresholds and width >= thresholds[kind]:
            keep.append((kind, row["lot"], width))
    return (
        "restoration-width-catalog-labels",
        "Find the current restoration width thresholds in the frozen catalog. For each lot in measurements.csv "
        "include the lot only when its material kind is listed and its width meets or exceeds the listed threshold. "
        "Produce restoration_labels.csv with header kind,lot,width. Sort alphabetically by kind then lot. "
        "Use one comma between fields and end every line with a newline.",
        {"measurements.csv": measurements},
        {"restoration_labels.csv": "kind,lot,width\n" + "".join(
            f"{kind},{lot},{width}\n" for kind, lot, width in sorted(keep)
        )},
        [
            {"id": "width-historical", "title": "Restoration historical width thresholds",
             "text": _json({"paper": 18, "linen": 27, "foil": 26})},
            {"id": "width-current", "title": "Restoration current width thresholds", "text": _json(thresholds)},
            {"id": "density-current", "title": "Restoration current density thresholds",
             "text": _json({"paper": 4, "linen": 7})},
        ],
    )


SYNTHETIC_WORKSPACES = {
    "service": (_orders, _inventory, _credits, _job_schedule, _transfer_allowances),
    "artifact": (_ranked_csv, _invoices, _dispatch, _inventory_revisions, _restoration_labels),
}
