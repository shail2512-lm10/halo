"""One-off trace mining: call sites of aten::masked_fill_ in the rank-0 profile (not committed).

Streams the chrome trace by decoding the events of the top-level "traceEvents" array one at
a time with raw_decode: only python_function spans and masked_fill_ ops are kept in memory.
"""

import collections
import json

path = "/tmp/nemotron_rank0.trace.json"
decoder = json.JSONDecoder()

# Locate the traceEvents array inside the top-level object, without loading the document.
head = open(path).read(1 << 20)
anchor = head.find('"traceEvents"')
assert anchor >= 0, "traceEvents not found in the first MiB"
bracket = head.index("[", anchor)

pyfns = collections.defaultdict(list)  # tid -> [(ts, dur, name)]
mf_events = []
seen = 0
with open(path) as f:
    f.seek(bracket + 1)
    buf = ""
    start = 0
    while True:
        chunk = f.read(1 << 23)  # 8 MiB
        if chunk:
            buf = buf[start:] + chunk if start else buf + chunk
            start = 0
        # skip separators between array items
        while start < len(buf) and buf[start] in " ,\n\t\r":
            start += 1
        if start >= len(buf):
            if not chunk:
                break  # EOF
            continue
        if buf[start] == "]":
            break  # end of traceEvents
        try:
            obj, end = decoder.raw_decode(buf, start)
        except json.JSONDecodeError:
            if not chunk:
                raise
            continue
        start = end
        seen += 1
        if seen % 1000000 == 0:
            print(f"scanned {seen} events", flush=True)
        if obj.get("cat") == "python_function":
            pyfns[obj["tid"]].append((obj["ts"], obj.get("dur", 0), obj.get("name", "")))
        elif obj.get("name") == "aten::masked_fill_":
            mf_events.append(obj)

print(f"scanned {seen} events, kept {sum(len(v) for v in pyfns.values())} python_function, {len(mf_events)} masked_fill_")

for tid in pyfns:
    pyfns[tid].sort()

targets = collections.defaultdict(lambda: [0, 0.0])
for e in mf_events:
    tid, ts = e["tid"], e["ts"]
    frames = [fr for fr in pyfns.get(tid, ()) if fr[0] <= ts <= fr[0] + fr[1]]
    frames.sort(key=lambda fr: fr[0])
    names = []
    for fr in frames[::-1]:
        if fr[2] not in names:
            names.append(fr[2])
        if len(names) >= 10:
            break
    key = " <- ".join(names)
    targets[key][0] += 1
    targets[key][1] += e.get("dur", 0)

for key, (cnt, dur) in sorted(targets.items(), key=lambda kv: -kv[1][0]):
    print(f"\n{cnt} calls, cpu {dur/1e3:.1f}ms")
    for i, nm in enumerate(key.split(" <- ")):
        print(f"  {'  ' * i}{nm}")
