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
        "inventory-sync-conflict-resolution",
        "Merge warehouse_a.json and warehouse_b.json into merged_inventory.json. For every SKU keep the full record "
        "with the later UTC timestamp. At equal timestamps choose the greater quantity. At equal timestamps and "
        "quantities choose warehouse A, including its bin. Sort the output array by SKU. "
        + _JSON_FORMAT,
        {"warehouse_a.json": _json(first), "warehouse_b.json": _json(second)},
        {"merged_inventory.json": _json([winners[sku][1] for sku in sorted(winners)])},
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
        "exhibit-label-dispatch",
        "Join objects.csv and corrections.csv by id. Ignore any row without a match in both files. "
        "For print decisions use the corrected title and the original shelf. Write print.tsv with the tab-separated "
        "header shelf,id,title (using tabs in place of the commas) and rows sorted by shelf then id. "
        "Write hold.txt with one id per hold decision in alphabetical order. End each output line with a newline.",
        {"objects.csv": objects, "corrections.csv": corrections},
        {"print.tsv": "shelf\tid\ttitle\n" + print_rows, "hold.txt": "".join(f"{item}\n" for item in sorted(held))},
    )


# Four Baseten-authored prototypes are recorded in swarm_synthetic_provenance.json.
SYNTHETIC_WORKSPACES = {
    "service": (_orders, _inventory, _credits),
    "artifact": (_ranked_csv, _invoices, _dispatch),
}
