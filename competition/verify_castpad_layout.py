"""One-off pure-Python check of the cast-pad layout change (not committed): the kernel's new
addressing must produce the [batch, chunk, group, position, state] layout the G bmm reads, with
padded rows zeroed and valid rows carrying the source values.
"""

chunk = 2
state = 2
groups = 3
src = {  # [batch, rows, groups, state], two rows pad to four
    (0, 0): [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
    (0, 1): [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
}
batch, valid_rows, padded_rows = 1, 2, 4
chunks = padded_rows // chunk
trailing = groups * state

out = [0.0] * (batch * padded_rows * trailing)
for position in range(padded_rows):
    in_chunk = position % chunk
    chunk_index = position // chunk
    valid = position < valid_rows
    for t in range(trailing):
        gg, nn = divmod(t, state)
        value = src[(0, position)][gg][nn] if valid else 0.0
        address = (((0 * chunks + chunk_index) * groups + gg) * chunk + in_chunk) * state + nn
        out[address] = value

# the layout the bmm reads: [batch, chunk, group, position, state]
view = [
    [[out[(((0 * chunks + ci) * groups + gg) * chunk + ic) * state + nn] for nn in range(state)]
     for ic in range(chunk)]
    for gg in range(groups)
    for ci in range(chunks)
]
# as a flat bmm view [b*c*g, l, n]
bmm_view = []
for ci in range(chunks):
    for gg in range(groups):
        bmm_view.append([[out[(((0 * chunks + ci) * groups + gg) * chunk + ic) * state + nn] for nn in range(state)] for ic in range(chunk)])
print("native [b,c,g,l,n]:", view)
print("bmm view [bcg, l, n]:", bmm_view)
expected_c = [  # C: row 0 then row 1, rows 2-3 padded
    [[1.0, 2.0], [7.0, 8.0], [0.0, 0.0], [0.0, 0.0]],  # group 0, positions 0..3
    [[3.0, 4.0], [9.0, 10.0], [0.0, 0.0], [0.0, 0.0]],  # group 1
    [[5.0, 6.0], [11.0, 12.0], [0.0, 0.0], [0.0, 0.0]],  # group 2
]
ok = True
for ci in range(chunks):
    for gg in range(groups):
        for ic in range(chunk):
            for nn in range(state):
                address = (((0 * chunks + ci) * groups + gg) * chunk + ic) * state + nn
                pos = ci * chunk + ic
                if out[address] != expected_c[gg][pos][nn]:
                    ok = False
                    print("MISMATCH", (ci, gg, ic, nn), out[address], expected_c[gg][pos][nn])
print("cast-pad layout ok" if ok else "cast-pad layout WRONG")
