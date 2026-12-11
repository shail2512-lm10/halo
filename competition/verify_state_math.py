"""One-off pure-Python check of the state-recurrence region's math (not committed): the eager
inter-chunk block against the linear recurrence, and the adjoint backward against finite
differences, at a tiny shape, with no numpy dependency.
"""

import math
from copy import deepcopy
import random

random.seed(0)
b, h, c, p, n = 1, 2, 4, 2, 2


def segment_sum(x):
    """transformers v5.24.1's segment_sum for the inter-chunk call."""
    s = len(x[0])
    out = [[[-math.inf] * s for _ in range(s)] for _ in range(h)]
    for hh in range(h):
        for i in range(s):
            for j in range(s):
                if j <= i:
                    out[hh][i][j] = sum(x[hh][t] for t in range(j + 1, i + 1))
    return out


a_last = [[-random.random() for _ in range(c)] for _ in range(h)]
prev = [[[random.random() for _ in range(n)] for _ in range(p)] for _ in range(h)]
states = [[[[[random.random() for _ in range(n)] for _ in range(p)] for _ in range(h)] for _ in range(c)]]

def eager(al, pr, st):
    padded = [[0.0] + al[hh] for hh in range(h)]
    E = segment_sum(padded)
    new = [[[[[0.0] * n for _ in range(p)] for _ in range(h)] for _ in range(c + 1)] for _ in range(b)]
    for z in range(b):
        for i in range(c + 1):
            for hh in range(h):
                for pp in range(p):
                    for nn in range(n):
                        tot = 0.0
                        for j in range(c + 1):
                            e = E[hh][i][j]
                            if e != -math.inf:
                                u = pr[hh][pp][nn] if j == 0 else st[z][j - 1][hh][pp][nn]
                                tot += math.exp(e) * u
                        new[z][i][hh][pp][nn] = tot
    return new


def recurrence(al, pr, st):
    rec = [[[[[0.0] * n for _ in range(p)] for _ in range(h)] for _ in range(c + 1)] for _ in range(b)]
    for z in range(b):
        for hh in range(h):
            for pp in range(p):
                for nn in range(n):
                    s = pr[hh][pp][nn]
                    rec[z][0][hh][pp][nn] = s
                    for k in range(1, c + 1):
                        s = math.exp(al[hh][k - 1]) * s + st[z][k - 1][hh][pp][nn]
                        rec[z][k][hh][pp][nn] = s
    return rec


e = eager(a_last, prev, states)
r = recurrence(a_last, prev, states)
diff = max(
    abs(e[z][i][hh][pp][nn] - r[z][i][hh][pp][nn])
    for z in range(b)
    for i in range(c + 1)
    for hh in range(h)
    for pp in range(p)
    for nn in range(n)
)
print("fwd eager vs recurrence max abs diff:", diff)

g = [[[[[random.random() for _ in range(n)] for _ in range(p)] for _ in range(h)] for _ in range(c)] for _ in range(b)]
gf = [[[random.random() for _ in range(n)] for _ in range(p)] for _ in range(h)]


def wloss(al, pr, st):
    ns = eager(al, pr, st)
    t = 0.0
    for z in range(b):
        for k in range(c):
            for hh in range(h):
                for pp in range(p):
                    for nn in range(n):
                        t += ns[z][k][hh][pp][nn] * g[z][k][hh][pp][nn]
        for hh in range(h):
            for pp in range(p):
                for nn in range(n):
                    t += ns[z][c][hh][pp][nn] * gf[hh][pp][nn]
    return t


def adjoint(al, pr, st, stable):
    lam = [[[gf[hh][pp][nn] for nn in range(n)] for pp in range(p)] for hh in range(h)]
    ga = [[0.0] * c for _ in range(h)]
    gs = [[[[[0.0] * n for _ in range(n)] for _ in range(p)] for _ in range(h)] for _ in range(c)]
    for k in range(c, 0, -1):
        for hh in range(h):
            acc = 0.0
            for pp in range(p):
                for nn in range(n):
                    acc += lam[hh][pp][nn] * stable[k - 1][hh][pp][nn]
            ga[hh][k - 1] = math.exp(al[hh][k - 1]) * acc
        for hh in range(h):
            for pp in range(p):
                for nn in range(n):
                    gs[k - 1][hh][pp][nn] = lam[hh][pp][nn]
        for hh in range(h):
            for pp in range(p):
                for nn in range(n):
                    lam[hh][pp][nn] = g[0][k - 1][hh][pp][nn] + math.exp(al[hh][k - 1]) * lam[hh][pp][nn]
    return ga, gs, lam


stable = [[r[0][k][hh] for hh in range(h)] for k in range(c + 1)]
ga, gs, gp = adjoint(a_last, prev, states, stable)

eps = 1e-6


def pert_a(d):
    al = [row[:] for row in a_last]
    al[0][2] += d
    return wloss(al, prev, states)


num = (pert_a(eps) - pert_a(-eps)) / (2 * eps)
print("grad_a[0][2] adjoint:", ga[0][2], "finite diff:", num, "abs diff:", abs(ga[0][2] - num))


def pert_s(d):
    st = [[[[[x for x in nn2] for nn2 in pp2] for pp2 in hh2] for hh2 in kk] for kk in states]
    st[0][3][0][1][1] += d
    return wloss(a_last, prev, st)


num = (pert_s(eps) - pert_s(-eps)) / (2 * eps)
print("grad_states[3] adjoint:", gs[3][0][1][1], "finite diff:", num, "abs diff:", abs(gs[3][0][1][1] - num))


def pert_p(d):
    pr = deepcopy(prev)
    pr[0][0][0] += d
    return wloss(a_last, pr, states)


num = (pert_p(eps) - pert_p(-eps)) / (2 * eps)
print("grad_prev[0][0][0] adjoint:", gp[0][0][0], "finite diff:", num, "abs diff:", abs(gp[0][0][0] - num))
