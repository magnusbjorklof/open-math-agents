"""Rigorous enclosure of the topological entropy h of the Henon map H(x,y) = (1 + y - 7/5 x^2, 3/10 x) on its set K of
bounded orbits. The last line printed is {"interval": [lower, upper]}; this program proves both ends. README.md has the proofs:
its part U and part L correspond to the two parts below, which share no code. main() at the end runs part L, then part U.

Part U, upper bound h <= u (README part U, sections U1-U6)
  1. h <= limsup (1/n) log #Fix(H^n)                                   (Katok's horseshoe theorem for surfaces; U1)
  2. Code orbits x_{k+1} = 1 - a x_k^2 + b x_{k-1} by three cells L, C, R; list every word of length m that interval
     arithmetic cannot exclude. These words are the states of a finite graph; every periodic orbit is a closed path (U2).
  2b. Near the fold, split each state by the longer words (windows) around it, enclose x_now again for every window, cutting
     it into pieces that are contracted separately, and drop the windows that no orbit has. Every periodic orbit still follows
     a closed path of the new graph (U5).
  3. Multiplicity lemma: mark some states critical. If the inequalities checked in verify() hold, at most
     2^(number of critical states on the path) real periodic orbits follow one and the same closed path (U3, U4).
  4. Hence h <= log rho(A), A = adjacency matrix of the new graph with weight 2 on critical states; rho(A) is bounded with
     an integer vector x > 0 and A x <= lambda x (Collatz-Wielandt).
  Rounding: IEEE double precision with outward padding (up(), inv(), PAD; U6), exact integers in step 4, an mpmath interval for
  the logarithm. The search for slopes, radii, critical states and the centres of step 2b needs no rigour: verify() checks the
  values found.

Part L, lower bound h >= l (README part L, sections L1-L4), in lower_bound()
  Covering relations of h-sets (Zgliczynski-Gidea) along the shift of a symbolic coding by a partition curve. Every closed walk
  of verified coverings gives a periodic point, and points of different walks are separated because every h-set lies strictly
  on the side of the curve given by its symbol; so h >= log rho(A) for the 0-1 matrix of verified coverings. The h-sets are
  not stored: Part 2 of lower_bound() rebuilds them by a deterministic non-rigorous search, and Part 3 verifies whatever Part 2
  built, with interval arithmetic (np.nextafter after every operation), exact integers and an mpmath interval for the logarithm.

Adapted by magnusbjorklof under Apache-2.0 from detochenko #314132
at 78c1b61e9ff6461e9badff3855b653d2fc48e825, based on the methods and proof
of vladimir23904-afk #307077 (004b8da9) and the earlier cells of detochenko.
New in part U: use candidate critical flags to initialize the radius search,
 project orbit tails to a quadratic, intersect overlapping
word boxes, keep longer contexts near the fold, and refine extreme pieces.
Part L is the prior covering proof and program.
"""
import json
import sys
import time
from fractions import Fraction

import numpy as np
from mpmath import iv, mp

a, b = 1.4, 0.3                       # rounded; the exact 7/5 and 3/10 differ by less than 2e-16
M = 10 / 7 + 1e-12                    # |x| <= 10/7 on K
PAD = 1e-12
PAST, FUTURE = 4, 16                  # a state is a word of PAST + 1 + FUTURE symbols; "now" is position PAST
CELLS = ((0.0105, 0.035), (0.0, 0.035), (-0.095, 0.04))   # (centre, half-width) of the cell C after L, C, R
J, DEPTH, TOL = 4, 16, 0.000003       # refinement near the fold: radius, bisection depth, piece width
NEAR = (-0.18, 0.12)                  # centres of the refinement: states whose interval meets this range
WBLOCK = 12000                         # rows per call of window_box() in refine(); rows are independent, so this only bounds memory
BLOCK = 8192                          # source words per block in extend(); rows are independent, so this only bounds memory
T0 = time.time()


def log(*args):
    print("[%6.1f s]" % (time.time() - T0), *args, flush=True)


def up(x):
    """an upper bound for a non-negative quantity whose computed value is x"""
    return x * (1 + 1e-9) + 1e-13


def inv(lo, hi):
    """(l, h, ok): where ok, 1/y lies in [l, h] for all real y in [lo, hi] (lo, hi known up to 1e-13); ok is False where the
    interval comes closer than 1e-4 to zero. For a complex disc with real diameter [lo, hi], 1/disc is then the disc with real
    diameter [l, h]."""
    lo, hi = lo - PAD, hi + PAD
    ok = (lo > 1e-4) | (hi < -1e-4)
    return 1 / np.where(ok, hi, 1.0), 1 / np.where(ok, lo, 1.0), ok


def dist(l, h, mu):
    """upper bound of |z - mu| for z in [l, h], or in the disc with real diameter [l, h]"""
    return up(np.maximum(np.abs(l - mu), np.abs(h - mu)))


# ---------------------------------------------------------------------------------------------------------------------
# Step 2: words and interval enclosures. W[i] is a word (0,1,2 = L,C,R); the orbit points x_j, j = 0..n-1, of every orbit
# with this word satisfy lo[i,j] <= x_j <= hi[i,j].

CELL = np.zeros((4, 3, 2))            # CELL[previous symbol][symbol]; previous symbol 3 = unknown (hull of the three cases)
for _p in range(3):
    _c, _d = CELLS[_p]
    CELL[_p] = [(-M, _c - _d), (_c - _d, _c + _d), (_c + _d, M)]
CELL[3, :, 0], CELL[3, :, 1] = CELL[:3, :, 0].min(0), CELL[:3, :, 1].max(0)


def propagate(W, lo, hi, sweeps):
    """interval constraint propagation with x_i^2 = (1 + b x_{i-1} - x_{i+1})/a and x_i = 1 - a x_{i-1}^2 + b x_{i-2}"""
    n = lo.shape[1]
    lo, hi = np.asfortranarray(lo), np.asfortranarray(hi)                     # column-major copies: same arithmetic, faster
    for _ in range(sweeps):
        alive = np.ones(len(lo), bool)
        for i in list(range(n)) + list(range(n - 2, -1, -1)):
            pl, ph = (lo[:, i - 1], hi[:, i - 1]) if i > 0 else (-M, M)
            nl, nh = (lo[:, i + 1], hi[:, i + 1]) if i < n - 1 else (-M, M)
            q0 = (1 + b * pl - nh) / a - PAD                                  # q0 <= x_i^2 <= q1
            q1 = (1 + b * ph - nl) / a + PAD
            alive &= q1 >= 0
            big, small = np.sqrt(np.maximum(q1, 0)) + PAD, np.maximum(np.sqrt(np.maximum(q0, 0)) - PAD, 0)
            l, h = np.maximum(lo[:, i], -big), np.minimum(hi[:, i], big)
            l, h = np.where(l > -small, np.maximum(l, small), l), np.where(h < small, np.minimum(h, -small), h)
            if i > 0:
                ppl, pph = (lo[:, i - 2], hi[:, i - 2]) if i > 1 else (-M, M)
                s1 = np.maximum(pl * pl, ph * ph)
                s0 = np.where((pl <= 0) & (ph >= 0), 0, np.minimum(pl * pl, ph * ph))
                l, h = np.maximum(l, 1 - a * s1 + b * ppl - PAD), np.minimum(h, 1 - a * s0 + b * pph + PAD)
            alive &= l <= h
            lo[:, i], hi[:, i] = l, h
        W, lo, hi = W[alive], lo[alive], hi[alive]
    return W, lo, hi


def eliminate(W, lo, hi, rounds=2, sweeps=4):
    """README section 3 (lemma 1) applied to V = x - c, c an approximate orbit with residual e: |V_k| <= v_k. Rows = positions."""
    n = lo.shape[1]
    if n < 4:
        return W, lo, hi
    L, H = lo.T.copy(), hi.T.copy()
    alive = np.ones(L.shape[1], bool)
    for _ in range(rounds):
        c = (L + H) / 2                                                       # centre: Newton steps, no rigour needed
        for _ in range(4):
            d, y, x = np.ones_like(c), np.zeros_like(c), np.zeros_like(c)
            r = 1 - a * c[1:-1] ** 2 + b * c[:-2] - c[2:]
            for k in range(1, n - 1):
                d[k] = 2 * a * c[k] + (b / d[k - 1] if k > 1 else 0)
                d[k] = np.where(np.abs(d[k]) < 0.02, 0.02, d[k])
                y[k] = r[k - 1] + (b * y[k - 1] / d[k - 1] if k > 1 else 0)
            for k in range(n - 2, 0, -1):
                x[k] = (y[k] - x[k + 1]) / d[k]
            c = np.clip(c + np.clip(x, -0.1, 0.1), L, H)
        e = np.zeros_like(c)
        e[1:-1] = up(np.abs(1 - a * c[1:-1] ** 2 + b * c[:-2] - c[2:]))       # |residual|
        v = up(np.maximum(H - c, c - L))
        A0, A1 = a * (L + c), a * (H + c)                                     # range of 2a mid_k, mid_k = (x_k + c_k)/2
        mu, s = np.zeros_like(c), np.zeros_like(c)                            # slopes: any values are allowed
        G, R = [None] * n, [None] * n
        for k in range(n - 2, 0, -1):
            G[k] = l, h, ok = inv(A0[k] + mu[k], A1[k] + mu[k])
            mu[k - 1] = np.where(ok & (np.maximum(np.abs(l), np.abs(h)) * b < 0.35), b * (l + h) / 2, 0)
        for k in range(1, n - 1):
            R[k] = l, h, ok = inv(A0[k] - b * s[k], A1[k] - b * s[k])
            s[k + 1] = np.where(ok & (np.maximum(np.abs(l), np.abs(h)) < 1.2), -(l + h) / 2, 0)
        tau, sig = np.zeros_like(c), np.zeros_like(c)
        tau[:-1] = up(v[1:] + np.abs(mu[:-1]) * v[:-1])
        sig[1:] = up(v[:-1] + np.abs(s[1:]) * v[1:])
        d0, d1 = A0 + mu - b * s - PAD, A1 + mu - b * s + PAD
        dm = np.maximum(d0, -d1)                                              # |2a mid + mu - b s| >= dm
        for _ in range(sweeps):
            for k in range(n - 3, 0, -1):
                l, h, ok = G[k + 1]
                t = up(dist(b * l, b * h, mu[k]) * v[k] + (tau[k + 1] + e[k + 1]) * dist(l, h, 0))
                tau[k] = np.minimum(tau[k], np.where(ok, t, np.inf))
            for k in range(2, n - 1):
                l, h, ok = R[k - 1]
                t = up(dist(-h, -l, s[k]) * v[k] + (b * sig[k - 1] + e[k - 1]) * dist(l, h, 0))
                sig[k] = np.minimum(sig[k], np.where(ok, t, np.inf))
            for k in range(1, n - 1):
                ok = dm[k] > 1e-4
                t = up((tau[k] + b * sig[k] + e[k]) / np.where(ok, dm[k], 1))
                v[k] = np.minimum(v[k], np.where(ok, t, np.inf))
        L, H = np.maximum(L, c - v - PAD), np.minimum(H, c + v + PAD)
        bad = (L > H).any(0)                                                  # no orbit has this word
        alive &= ~bad
        L, H = np.where(bad, 0, L), np.where(bad, 1, H)
    return W[alive], L.T[alive].copy(), H.T[alive].copy()


def bisect(W, lo, hi, tol=0.06, rounds=3, parts=4):
    """cut the widest interval of a word into parts, contract each part, and take the hull of what is left"""
    n = lo.shape[1]
    if n < 7:
        return W, lo, hi
    for _ in range(rounds):
        width = (hi - lo)[:, 1:(n - 4 if n > 8 else n - 2)]
        rows = np.flatnonzero(width.max(1) > tol)
        if len(rows) == 0:
            break
        tag, col, f = np.repeat(rows, parts), np.repeat(width[rows].argmax(1) + 1, parts), np.tile(np.arange(parts), len(rows))
        l, h, r = lo[tag].copy(), hi[tag].copy(), np.arange(len(tag))
        l0, h0 = l[r, col].copy(), h[r, col].copy()
        l[r, col] = np.where(f == 0, l0, l0 + f * ((h0 - l0) / parts))
        h[r, col] = np.where(f == parts - 1, h0, l0 + (f + 1) * ((h0 - l0) / parts))
        tag, l, h = propagate(*eliminate(*propagate(tag, l, h, 3), sweeps=3), 1)
        nl, nh = np.full(lo.shape, np.inf), np.full(lo.shape, -np.inf)
        np.minimum.at(nl, tag, l)
        np.maximum.at(nh, tag, h)
        lo, hi = lo.copy(), hi.copy()
        lo[rows], hi[rows] = np.maximum(lo[rows], nl[rows]), np.minimum(hi[rows], nh[rows])
        ok = (lo <= hi).all(1)
        W, lo, hi = W[ok], lo[ok], hi[ok]
    return W, lo, hi


def keys(W):
    k = np.zeros(len(W), np.int64)
    for j in range(W.shape[1]):
        k = 3 * k + W[:, j]
    return k


def extend(W, lo, hi, cols=None):
    """all words of length n+1 whose two subwords of length n are in the (sorted) list, minus those proved empty.
    The source words u are processed in blocks of BLOCK; every row is contracted on its own, so the result does not depend
    on the blocks. cols: keep only these columns of the enclosures (to save memory)."""
    n = W.shape[1]
    k = keys(W)
    assert (np.diff(k) > 0).all()
    out = []
    for b0 in range(0, len(k), BLOCK):
        u0 = np.arange(b0, min(b0 + BLOCK, len(k)))
        q = 3 * (k[u0] % 3 ** (n - 1))                                        # u = q0 w, v = w q1: key(v) in q, q+1, q+2
        u = np.repeat(u0, 3)
        want = np.repeat(q, 3) + np.tile(np.arange(3), len(u0))
        v = np.minimum(np.searchsorted(k, want), len(k) - 1)
        ok = k[v] == want
        u, v = u[ok], v[ok]
        W2 = np.concatenate([W[u], W[v][:, -1:]], 1)
        cell = CELL[W2[:, -2], W2[:, -1]]
        lo2 = np.concatenate([lo[u], np.maximum(lo[v][:, -1:], cell[:, :1])], 1)
        hi2 = np.concatenate([hi[u], np.minimum(hi[v][:, -1:], cell[:, 1:])], 1)
        lo2[:, 1:-1], hi2[:, 1:-1] = np.maximum(lo2[:, 1:-1], lo[v][:, :-1]), np.minimum(hi2[:, 1:-1], hi[v][:, :-1])
        ok = (lo2 <= hi2).all(1)
        if n >= 17:
            W3, lo3, hi3 = propagate(W2[ok], lo2[ok], hi2[ok], 2)
            W3, lo3, hi3 = eliminate(W3, lo3, hi3, rounds=1, sweeps=3)
            W3, lo3, hi3 = focus(W3, lo3, hi3, PAST, 2)
            W3, lo3, hi3 = bisect(W3, lo3, hi3, tol=0.11, rounds=1)
        else:
            W3, lo3, hi3 = bisect(*propagate(*eliminate(*propagate(W2[ok], lo2[ok], hi2[ok], 3 if n > 6 else 10)), 2))
        if cols is not None:
            lo3, hi3 = lo3[:, cols], hi3[:, cols]
        out.append((W3, np.ascontiguousarray(lo3), np.ascontiguousarray(hi3)))
    return tuple(np.concatenate([o[j] for o in out]) for j in range(3))


def graph():
    """states = words of length m, edges = words of length m+1; returns U, V (edge U -> V) and the enclosure of x_now"""
    W = np.array([[0], [1], [2]], np.int8)
    W, lo, hi = propagate(W, CELL[3, :, :1].copy(), CELL[3, :, 1:].copy(), 3)
    m = PAST + 1 + FUTURE
    for n in range(2, m + 1):
        W, lo, hi = extend(W, lo, hi)
        while True:                                                           # a word on a bi-infinite path has neighbours
            k = keys(W)
            ok = np.isin(k % 3 ** (n - 1), k // 3) & np.isin(k // 3, k % 3 ** (n - 1))
            if ok.all():
                break
            W, lo, hi = W[ok], lo[ok], hi[ok]
        log('shift',n,len(W))
    k = keys(W)
    c = PAST
    W1, lo1, hi1 = extend(W, lo, hi, cols=[c, c + 1])                         # edges: only positions c, c+1 are used below
    k1 = keys(W1)
    U, V = np.searchsorted(k, k1 // 3), np.searchsorted(k, k1 % 3 ** m)
    while True:
        ok = np.isin(np.arange(len(k)), U) & np.isin(np.arange(len(k)), V)
        if ok.all():
            break
        new, e = np.cumsum(ok) - 1, ok[U] & ok[V]
        U, V, lo1, hi1, W, lo, hi, k = new[U[e]], new[V[e]], lo1[e], hi1[e], W[ok], lo[ok], hi[ok], k[ok]
    N = len(k)
    I0 = np.maximum(lo[:, c], np.maximum(emin(U, lo1[:, 0], N), emin(V, lo1[:, 1], N)))
    I1 = np.minimum(hi[:, c], np.minimum(emax(U, hi1[:, 0], N), emax(V, hi1[:, 1], N)))
    assert (I0 <= I1).all() and np.all(np.abs(I0) <= M) and np.all(np.abs(I1) <= M)
    return W, U, V, I0, I1, lo, hi


def emax(idx, val, N):
    r = np.full(N, -np.inf)
    np.maximum.at(r, idx, val)
    return r


def emin(idx, val, N):
    return -emax(idx, -val, N)


# ---------------------------------------------------------------------------------------------------------------------
# Step 3: the multiplicity certificate (README sections 3 and 4)

# Candidate flags from a previous search. Only verify() and radius()
# certify them, including the cost of each flagged state.
FLAGS = """
c-rmVJ&v0|7ywWsB2lDpyB(2o5ZvV)xk#YcV?^2_7qM~yU%^p|ZBn4EC@d!HHP{fd@n3dhvF}wD8ZgWZ_BYrw-(&&+0000000000
00000000000000000000000000000000000000000000000000000000000005A^qY`Rnn000000000000000000000000000000
000000000000000000000000000000000000MHW`Q5f{=ue;?TeCw9354=tGsatxb-bZ5^uG{>@?wqH?mwQ`6XsV^$oy4+JD(T!Y
X$U`uPj%Y4Q?d|>rgUgtHa1&AwSN624|*d2j6!lstW$48kR#)wY#W%odx|vr@k|?soDf2#O@NY=`-kctF0S%T)N)|h&_+`~`Z3h&
$iwxUziN$SqqqtH00000000000000+=<{MXpSuiI-kI8+*7+)HCWB8yR;SIJ>?GWUX)}vE4vRW50R{k$w_7r3y1$;vzNnd5oceBs
e`~kGz~E%?)!oq6hry}zi@{KM_^{y(EA=`6004k1l6&mLq+KhsT>oTIw4I_juusw~;~FiadHY+(;b!=L#@XG>PTr+?@_XOyBh@)~
!-oU=45bw4rHttOX(Db8HkietTixBI@@Ks!dcN297WAKgT<)6a&vkeAuXtTJsv@Z_0002~mt!-k6umL!{iL5;r9Vim+u`MQ2>HIB
{4MSO)j#f!QIiugDL&c^y7Tic|K^ID=Ay?{Z*-&`e|_wy#dD8ZE^>Qhi&V2Cvq0Wn*u>{p`osf(mk^CB$sGUy000000000000000
00000a20+7J?0S-
"""


class Certificate:
    def __init__(self, U, V, I0, I1):
        self.U, self.V, self.I0, self.I1, self.N = U, V, I0, I1, len(I0)

    def choose_slopes(self, crit):
        """mu_k ~ V_{k+1}/V_k and s_k ~ V_{k-1}/V_k: a heuristic choice, any values are allowed"""
        U, V, N = self.U, self.V, self.N
        cold = not hasattr(self,'mu')
        mu,s = (np.zeros(N),np.zeros(N)) if cold else (self.mu,self.s)
        for _ in range(24 if cold else 5):
            l, h, ok = inv(2 * a * self.I0 + mu, 2 * a * self.I1 + mu)
            ok = ok & ~crit
            B0, B1 = emin(U, np.where(ok, b * l, -9)[V], N), emax(U, np.where(ok, b * h, 9)[V], N)
            l, h, ok = inv(2 * a * self.I0 - b * s, 2 * a * self.I1 - b * s)
            ok = ok & ~crit
            C0, C1 = emin(V, np.where(ok, -h, -9)[U], N), emax(V, np.where(ok, -l, 9)[U], N)
            mu = np.where(np.maximum(-B0, B1) < 0.35, (B0 + B1) / 2, 0)
            s = np.where(np.maximum(-C0, C1) < 1.2, (C0 + C1) / 2, 0)
        self.mu, self.s, self.crit = mu, s, crit
        theta = (b * s - mu) / (2 * a)
        self.alpha = np.maximum(np.maximum(self.I0 - theta, theta - self.I1) - PAD, 0)          # |x - theta| >= alpha
        self.zeta = np.maximum(np.abs(self.I0 - theta), np.abs(self.I1 - theta)) + PAD          # |x - theta| <= zeta

    def start(self, v):
        """the trivial bounds tau_k >= |V_{k+1} - mu_k V_k| and sigma_k >= |V_{k-1} - s_k V_k|"""
        U, V, N = self.U, self.V, self.N
        return up(emax(U, v[V], N) + np.abs(self.mu) * v), up(emax(V, v[U], N) + np.abs(self.s) * v)

    def sweep(self, v, tau, sig, real=False):
        """lemma 1 (ii), (iii): new bounds tau, sigma from old ones. real=True: V is the difference of two real orbits (all states
        may be used, the midpoint lies in I). real=False: complex V, |V_k| <= v_k; critical neighbours give only the trivial bound."""
        U, V, N, mu, s = self.U, self.V, self.N, self.mu, self.s
        r = 0 if real else a * v
        use = np.ones(N, bool) if real else ~self.crit
        l, h, ok = inv(2 * a * self.I0 + mu - r, 2 * a * self.I1 + mu + r)
        t = up(dist(b * l[V], b * h[V], mu[U]) * v[U] + tau[V] * dist(l, h, 0)[V])
        t = np.where((ok & use)[V], t, np.inf)
        ntau = emax(U, np.minimum(t, up(v[V] + np.abs(mu[U]) * v[U])), N)
        l, h, ok = inv(2 * a * self.I0 - b * s - r, 2 * a * self.I1 - b * s + r)
        t = up(dist(-h[U], -l[U], s[V]) * v[V] + b * sig[U] * dist(l, h, 0)[U])
        t = np.where((ok & use)[U], t, np.inf)
        nsig = emax(V, np.minimum(t, up(v[U] + np.abs(s[V]) * v[V])), N)
        return ntau, nsig

    def real_diameter(self):
        """w_k >= |x_k - x'_k| for any two real orbits on the same path"""
        w = up(self.I1 - self.I0)
        tau, sig = self.start(w)
        for _ in range(38):
            nt, ns = self.sweep(w, tau, sig, real=True)
            tau, sig = np.minimum(tau, nt), np.minimum(sig, ns)
            ok = self.alpha > 1e-4
            w = np.minimum(w, np.where(ok, up((tau + b * sig) / (2 * a * np.where(ok, self.alpha, 1))), np.inf))
        return w

    def search(self):
        """find slopes, critical states and radii v (no rigour here): push v up until the inequalities of verify() hold"""
        N, slack = self.N, 1.0005
        import base64, zlib
        raw = zlib.decompress(base64.b85decode("".join(FLAGS.split())))
        assert N == 1344615
        self.choose_slopes(np.unpackbits(np.frombuffer(raw, np.uint8))[:N].astype(bool))
        v = self.real_diameter() * slack + 1e-9
        for outer in range(5):
            tau, sig, changed = np.zeros(N), np.zeros(N), False
            for _ in range(400):
                nt, ns = self.sweep(v, tau, sig)
                nt, ns = np.maximum(tau, nt * slack), np.maximum(sig, ns * slack)
                T = (nt + b * ns) * slack + 1e-11
                disc = self.alpha ** 2 - T / a
                crit = self.crit | (disc <= 1e-12)
                changed = (crit & ~self.crit).any()
                r = np.where(crit, self.zeta + np.sqrt(self.zeta ** 2 + T / a), self.alpha - np.sqrt(np.maximum(disc, 0)))
                nv = np.maximum(v, r + 1e-10)
                step = max((nv - v).max(), (nt - tau).max(), (ns - sig).max())
                v, tau, sig = nv, nt, ns
                if changed or step < 1e-11:
                    break
            if v.max() > 1:
                raise SystemExit("no certificate with these parameters")
            if not changed:
                self.v = v
                return outer
            self.choose_slopes(crit)
        raise SystemExit("search did not stop")

    def verify(self):
        """the hypotheses of the multiplicity lemma, with all rounding outward; raises if one of them fails"""
        v, al, ze, crit = self.v, self.alpha, self.zeta, self.crit
        w = self.real_diameter()
        tau, sig = self.start(v)
        for _ in range(95):                                                  # every sweep keeps valid bounds valid
            nt, ns = self.sweep(v, tau, sig)
            tau, sig = np.minimum(tau, nt), np.minimum(sig, ns)
        T = up(tau + b * sig)
        plain = (v <= al) & (up(w) < v) & (a * v * (2 * al - v) * (1 - 1e-9) - 1e-13 > T)
        critical = (v > ze) & (a * (v - ze) ** 2 * (1 - 1e-9) - 1e-13 > up(a * ze ** 2 + T))
        if not np.where(crit, critical, plain).all():
            raise SystemExit("certificate rejected")


# ---------------------------------------------------------------------------------------------------------------------
# Step 4: spectral radius

def radius(U, V, weight):
    """a rational lambda with A x <= lambda x for a positive integer vector x, A_{uv} = weight[v] on edges; exact integers"""
    N = len(weight)
    x = np.ones(N)
    for _ in range(450):
        x = np.bincount(U, weight[V] * x[V], N)
        x = x / x.max() + 1e-9
    X = [int(t * 2 ** 50) + 1 for t in x]
    Y = [0] * N
    for u, t in zip(U.tolist(), V.tolist()):
        Y[u] += int(weight[t]) * X[t]
    lam = max(Fraction(y, z) for y, z in zip(Y, X))
    assert all(z > 0 and y * lam.denominator <= lam.numerator * z for y, z in zip(Y, X))
    return lam


# ---------------------------------------------------------------------------------------------------------------------
# Step 2b: local refinement near the fold (README section 5). Rigour sits in window_box() and in the edge rule of refine().

def focus(tag, lo, hi, c, sweeps=1):
    """Project both tails onto x_c, solve a quadratic inclusion, then back-substitute."""
    n = lo.shape[1]
    L, H = np.ascontiguousarray(lo.T), np.ascontiguousarray(hi.T)
    for _ in range(sweeps):
        if not len(tag):
            break
        C = (L+H)*0.5
        W = (H-L)*0.5 + 2e-15
        A = np.zeros_like(C)
        D, E = L-C-PAD, H-C+PAD
        for direction in (1, -1):
            # For j=i+direction already have V_j = A_j V_i + [D_j,E_j].
            # Outer coefficient of V_j in the equation at i is f.
            f, g = (1., b) if direction==1 else (-b, -1.)
            for i in (range(n-2,c,-1) if direction==1 else range(1,c)):
                j = i + direction
                v = 2*a*C[i] + f*A[j]
                t = np.where(np.abs(v) >= 0.25, 1/np.where(np.abs(v)>=0.25,v,1), 0.)
                err = 1 - a*C[i]*C[i] + b*C[i-1] - C[i+1]
                lin = t*(err - f*D[j])
                alt = t*(err - f*E[j])
                sq = -a*t*W[i]*W[i]
                pad = np.abs(1-t*v)*W[i]+PAD
                dl = np.minimum(lin,alt)+np.minimum(sq,0)-pad
                dh = np.maximum(lin,alt)+np.maximum(sq,0)+pad
                ok = (t != 0) & (dh-dl < 2*W[i])
                A[i] = np.where(ok, t*g, 0)
                D[i] = np.where(ok, dl, D[i])
                E[i] = np.where(ok, dh, E[i])
        # a(x_c-z)^2 in an interval, using residuals in *absolute* coordinates.
        z = (b*A[c-1]-A[c+1])/(2*a)
        const = (1+b*C[c-1]-C[c+1])/a + z*z-2*z*C[c]
        q0 = const + (b*D[c-1]-E[c+1])/a - PAD
        q1 = const + (b*E[c-1]-D[c+1])/a + PAD
        large = np.sqrt(np.maximum(0,q1))+PAD
        small = np.maximum(0,np.sqrt(np.maximum(0,q0))-PAD)
        low = np.maximum(L[c], z-large-PAD)
        high = np.minimum(H[c], z+large+PAD)
        L[c] = np.where(low>z-small+PAD,np.maximum(low,z+small-PAD),low)
        H[c] = np.where(high<z+small-PAD,np.minimum(high,z-small+PAD),high)
        for group,step in ((range(c+1,n-1),1),(range(c-1,0,-1),-1)):
            for i in group:
                j = i-step
                l = A[i]*(L[j]-C[j])
                h = A[i]*(H[j]-C[j])
                L[i] = np.maximum(L[i],C[i]+np.minimum(l,h)+D[i]-PAD)
                H[i] = np.minimum(H[i],C[i]+np.maximum(l,h)+E[i]+PAD)
        ok = (q1>=0)&(L<=H).all(axis=0)
        tag = tag[ok]
        L, H = L[:,ok].copy(), H[:,ok].copy()
    return tag, L.T, H.T


def window_box(words, c, path, base_lo, base_hi, depth=0, tol=0.0):
    """enclosure [lo, hi] of x at position c for every orbit whose code contains the word (row of words); lo > hi: no orbit.
    Intersect all shifted orbit boxes before applying the contractors."""
    n = words.shape[1]
    m = base_lo.shape[1]
    L, H = np.full(words.shape, -M), np.full(words.shape, M)
    assert path.shape == (len(words), n - m + 1)
    for j in range(path.shape[1]):
        L[:,j:j+m] = np.maximum(L[:,j:j+m], base_lo[path[:,j]])
        H[:,j:j+m] = np.minimum(H[:,j:j+m], base_hi[path[:,j]])
    tag = np.flatnonzero((L<=H).all(axis=1))
    tag, L, H = propagate(tag, L[tag], H[tag], 2)
    tag, L, H = propagate(*eliminate(tag, L, H, rounds=1, sweeps=3), 1)
    tag, L, H = focus(tag, L, H, c, 2)
    if depth:
        tag, L, H = bisect(tag, L, H, rounds=1)
        tag, L, H = propagate(*eliminate(tag, L, H, rounds=2, sweeps=5), 2)
    if depth:
        tag, L, H = focus(tag, L, H, c, 3)
    # Ordered by original word and then by position. Only refine the two
    # extreme pieces in each group. All interior pieces remain in the hull.
    for _ in range(depth):
        if not len(tag):
            break
        sep = tag[1:] != tag[:-1]
        cut = (np.r_[True, sep] | np.r_[sep, True]) & (H[:,c]-L[:,c] > tol)
        if not np.any(cut):
            break
        split = np.flatnonzero(cut)
        x = np.repeat(np.arange(len(tag)), 1+cut)
        where = np.flatnonzero(x[1:] == x[:-1])
        mid = (L[split,c]+H[split,c])/2
        tag, L, H = tag[x], L[x], H[x]
        H[where,c], L[where+1,c] = mid, mid
        sub = np.column_stack((where,where+1)).reshape(-1)
        keep = ~cut[x]
        pos, l, h = propagate(sub, L[sub], H[sub], 1)
        pos, l, h = focus(pos, l, h, c, 2)
        keep[pos] = True
        L[pos], H[pos] = l, h
        tag, L, H = tag[keep], L[keep], H[keep]
    l, h = L[:,c], H[:,c]
    lo, hi = np.full(len(words), np.inf), np.full(len(words), -np.inf)
    np.minimum.at(lo, tag, l)
    np.maximum.at(hi, tag, h)
    return lo, hi


def adjacency(U, V, N):
    o = np.argsort(U, kind="stable")
    p = np.argsort(V, kind="stable")
    return (V[o], np.searchsorted(U[o], np.arange(N + 1))), (U[p], np.searchsorted(V[p], np.arange(N + 1)))


def walks(starts, adj, r):
    """all walks of r steps from each start: (index of the start, the r states visited)"""
    nb, st = adj
    idx, seq, last = np.arange(len(starts)), np.zeros((len(starts), 0), np.int64), starts.copy()
    for _ in range(r):
        cnt = st[last + 1] - st[last]
        rep = np.repeat(np.arange(len(last)), cnt)
        nxt = nb[st[last][rep] + np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
        idx, seq, last = idx[rep], np.concatenate([seq[rep], nxt[:, None]], 1), nxt
    return idx, seq


def cross(na, nb):
    """for groups of sizes na, nb (laid out as na rows then nb rows from start s), all pairs (i, j): offsets from s"""
    tot = na * nb
    g = np.repeat(np.arange(len(na)), tot)
    loc = np.arange(tot.sum()) - np.repeat(np.cumsum(tot) - tot, tot)
    return g, loc // nb[g], na[g] + loc % nb[g]


def join(ea, ka, xa, eb, kb, xb):
    """all pairs (xa[i], xb[j]) with ea[i] == eb[j] and ka[i] == kb[j]"""
    e, k = np.concatenate([ea, eb]), np.concatenate([ka, kb])
    side, x = np.concatenate([np.zeros(len(ea), int), np.ones(len(eb), int)]), np.concatenate([xa, xb])
    o = np.lexsort((side, k, e))
    e, k, side, x = e[o], k[o], side[o], x[o]
    new = np.concatenate([[True], (e[1:] != e[:-1]) | (k[1:] != k[:-1])])
    gid = np.cumsum(new) - 1
    ng = gid[-1] + 1
    na, nb = np.bincount(gid[side == 0], minlength=ng), np.bincount(gid[side == 1], minlength=ng)
    g, i, j = cross(na, nb)
    s = np.flatnonzero(new)
    return x[s[g] + i], x[s[g] + j]


def refine(W, U, V, I0, I1, base_lo, base_hi, centres, J, depth, tol):
    """Two directed radii. Lift all compatible walks, joining on the exact overlap."""
    N, m = W.shape
    assert m <= 39
    back, ahead = np.zeros(N,int), np.zeros(N,int)
    back[centres], ahead[centres] = 3, 8
    p = W[:, PAST-1]
    core = centres[(I0[centres] < CELL[p[centres],1,1]+0.004) &
                   (I1[centres] > CELL[p[centres],1,0]-0.004)]
    back[core], ahead[core] = 4, 10
    for _ in range(max(back.max(),ahead.max())):
        np.maximum.at(back, U, back[V]-1)
        np.maximum.at(ahead, V, ahead[U]-1)
    assert (back[V]<=back[U]+1).all() and (ahead[U]<=ahead[V]+1).all()
    assert m+back.max()+ahead.max()<=39
    succ, pred = adjacency(U,V,N)
    S, KEY, L0, L1 = [], [], [], []
    for r in range(back.max()+1):
      for f in range(ahead.max()+1):
        ss = np.flatnonzero((back==r)&(ahead==f))
        if not len(ss):
            continue
        if r+f==0:
            S.append(ss); KEY.append(keys(W[ss])); L0.append(I0[ss]); L1.append(I1[ss])
            continue
        bi, bseq = walks(ss, pred, r)
        fi, fseq = walks(ss, succ, f)
        bc, fc = np.bincount(bi, minlength=len(ss)), np.bincount(fi, minlength=len(ss))
        assert np.all(np.diff(bi)>=0) and np.all(np.diff(fi)>=0)
        g, i, j = cross(bc, fc)
        bsel, fsel = (np.cumsum(bc) - bc)[g] + i, (np.cumsum(fc) - fc)[g] + j - bc[g]
        for j0 in range(0,len(g),WBLOCK):
            sl = slice(j0,j0+WBLOCK)
            s = ss[g[sl]]
            left,right = bseq[bsel[sl]][:,::-1], fseq[fsel[sl]]
            words = np.concatenate([W[left,0],W[s],W[right,-1]],1)
            path = np.concatenate([left,s[:,None],right],1)
            lo,hi = window_box(words,r+PAST,path,base_lo,base_hi, depth if r>=3 and f>=7 else 0,tol)
            lo,hi = np.maximum(lo,I0[s]),np.minimum(hi,I1[s])
            ok = lo<=hi
            S.append(s[ok]); KEY.append(keys(words[ok])); L0.append(lo[ok]); L1.append(hi[ok])
        if r+f>=7:
            log("  windows",r,f,len(g))
    S, KEY, L0, L1 = map(np.concatenate, (S, KEY, L0, L1))
    # For every base edge s -> t, the overlap is a suffix of the source
    # and a prefix of the target. Join extended states in blocks of edges.
    order = np.argsort(S,kind="stable")
    start = np.searchsorted(S[order],np.arange(N+1))
    power = 3**np.arange(40,dtype=np.int64)
    def copies(states):
        counts = start[states+1]-start[states]
        edge = np.repeat(np.arange(len(states)),counts)
        pos = np.arange(len(edge))-np.repeat(np.cumsum(counts)-counts,counts)
        return edge,order[start[states[edge]]+pos]
    EU, EV = [], []
    for i in range(0,len(U),8192):
        u,v = U[i:i+8192],V[i:i+8192]
        eu,s = copies(u)
        ev,t = copies(v)
        if not len(s) or not len(t):
            continue
        length = m-1+back[v]+ahead[u]
        drop = 1+ahead[v]-ahead[u]
        a,bb = join(eu, KEY[s]%power[length[eu]],s,ev,KEY[t]//power[drop[ev]],t)
        EU.append(a); EV.append(bb)
    EU, EV = np.concatenate(EU), np.concatenate(EV)
    M = len(S)
    while True:                                                               # keep only states on bi-infinite paths
        ok = np.isin(np.arange(M), EU) & np.isin(np.arange(M), EV)
        if ok.all():
            break
        new, e = np.cumsum(ok) - 1, ok[EU] & ok[EV]
        EU, EV, L0, L1, S, M = new[EU[e]], new[EV[e]], L0[ok], L1[ok], S[ok], int(ok.sum())
    return EU, EV, L0, L1, S


def upper_bound():
    """Part U: proves h <= u and returns u as a decimal string (rounded up)"""
    W, U, V, I0, I1, base_lo, base_hi = graph()
    log("graph: words of length", W.shape[1], "| states", len(W), "| edges", len(U), "| widest enclosure %.4f" % (I1 - I0).max())
    centres = np.flatnonzero((I0 < NEAR[1]) & (I1 > NEAR[0]))
    U, V, I0, I1, S = refine(W, U, V, I0, I1, base_lo, base_hi, centres, J, DEPTH, TOL)
    log("refined near the fold: centres", len(centres), "| states", len(I0), "| edges", len(U))
    cert = Certificate(U, V, I0, I1)
    log("widest", max(I1-I0))
    outer = cert.search()
    log("search: critical states", int(cert.crit.sum()), "after", outer, "rounds | largest radius %.4f" % cert.v.max())
    assert np.isfinite(cert.v).all() and np.all((0 < cert.v) & (cert.v <= 1))
    cert.verify()
    log("certificate verified")
    lam = radius(U, V, np.where(cert.crit, 2, 1))
    iv.prec = 100
    top = iv.log(iv.mpf(lam.numerator) / iv.mpf(lam.denominator))             # an interval that contains log(lambda)
    units = int(float(mp.mpf(top.b)) * 10 ** 8) + 1                           # round up to 8 decimals ...
    assert (iv.mpf(units) / 10 ** 8 > top) is True                            # ... and check it in interval arithmetic
    log("spectral radius <=", float(lam), "| h <=", units / 10 ** 8)
    return "0.%08d" % units


# =====================================================================================================================
# Part L: lower bound by covering relations of h-sets (README part L)
# =====================================================================================================================

LOWER_DATA = "sha:2234550bb42bfb14068e76fbff7a4fd2;l:0.464844"


def lower_bound():
    import time, hashlib
    from fractions import Fraction
    import numpy as np
    import mpmath

    T0 = time.time()

    def say(*a):
        print('[lower]', *a, flush=True)

    # =====================================================================================
    # Part 1.  Rigorous primitives (unchanged from the verifier of the L = 23 certificate).
    # =====================================================================================
    INF = np.inf
    # Interval arithmetic on NumPy arrays.  Every elementary operation is computed in
    # IEEE-754 binary64 with round-to-nearest; the exact result lies within half an
    # ulp of the computed one, so moving the lower end one ulp down and the upper end
    # one ulp up (np.nextafter) gives a guaranteed enclosure.  Inputs are exact floats.
    def dn(x): return np.nextafter(x, -INF)
    def up(x): return np.nextafter(x, INF)

    class I:
        __slots__ = ('lo', 'hi')
        def __init__(s, lo, hi=None):
            s.lo = np.asarray(lo, dtype=np.float64)
            s.hi = s.lo if hi is None else np.asarray(hi, dtype=np.float64)
        def __add__(s, o):
            o = o if isinstance(o, I) else I(o)
            return I(dn(s.lo + o.lo), up(s.hi + o.hi))
        __radd__ = __add__
        def __neg__(s): return I(-s.hi, -s.lo)
        def __sub__(s, o):
            o = o if isinstance(o, I) else I(o)
            return I(dn(s.lo - o.hi), up(s.hi - o.lo))
        def __mul__(s, o):
            o = o if isinstance(o, I) else I(o)
            p0 = s.lo*o.lo; p1 = s.lo*o.hi; p2 = s.hi*o.lo; p3 = s.hi*o.hi
            lo = np.minimum(np.minimum(p0, p1), np.minimum(p2, p3))
            hi = np.maximum(np.maximum(p0, p1), np.maximum(p2, p3))
            return I(dn(lo), up(hi))
        __rmul__ = __mul__
        def sqr(s):
            l2 = s.lo*s.lo; h2 = s.hi*s.hi
            lo = np.where((s.lo <= 0) & (s.hi >= 0), 0.0, np.minimum(l2, h2))
            return I(np.maximum(dn(lo), 0.0), up(np.maximum(l2, h2)))
        def recip(s):
            if not np.all((s.lo > 0) | (s.hi < 0)):
                raise SystemExit('FAIL: division by an interval containing 0')
            return I(dn(1.0/s.hi), up(1.0/s.lo))
        def __getitem__(s, k): return I(s.lo[k], s.hi[k])

    # a = 7/5 and b = 3/10 are not binary64 numbers: enclose them.
    A_ = I(dn(np.float64(1.4)), up(np.float64(1.4)))
    B_ = I(dn(np.float64(0.3)), up(np.float64(0.3)))
    if not (A_.lo < Fraction(7, 5) < A_.hi and B_.lo < Fraction(3, 10) < B_.hi):
        raise SystemExit('FAIL: constants')

    # h-sets.  Set number k is the parallelogram
    #     N_k = { c_k + al * u_k + be * s_k :  lo_k <= al <= hi_k,  |be| <= B_k }
    # with exact binary64 data c, u, s, lo, hi, B (s is computed by a fixed deterministic
    # recipe; any values would do, the checks are made on the values used).
    def stable_dirs(cx, cy):
        """Approximate stable directions at the centres (non-rigorous, only defines the sets)."""
        a, b = 1.4, 0.3
        zx = cx.copy(); zy = cy.copy(); orb = []
        with np.errstate(all='ignore'):
            for i in range(30):
                orb.append(zx.copy()); zx, zy = 1.0 + zy - a*zx*zx, b*zx
            wx = np.zeros_like(cx); wy = np.ones_like(cx)
            for i in range(29, -1, -1):
                x = orb[i]
                wx, wy = wy/b, wx + 2.0*a*x*wy/b
                nr = np.sqrt(wx*wx + wy*wy); wx = wx/nr; wy = wy/nr
        return wx, wy

    def stable_dirs_ch(cx, cy, ch=32768):
        """stable_dirs, computed in chunks (elementwise, so the result is the same)."""
        sx = np.empty_like(cx); sy = np.empty_like(cy)
        for c0 in range(0, len(cx), ch):
            sx[c0:c0 + ch], sy[c0:c0 + ch] = stable_dirs(cx[c0:c0 + ch], cy[c0:c0 + ch])
        return sx, sy

    def quad_coeffs(cx, cy, ux, uy, sx, sy, ac, cjx, cjy, tux, tuy, tsx, tsy):
        """Enclosures of the coefficients of the target coordinates (al', be') of H(p),
        p = c + (ac + s) u + t sv, as quadratic polynomials in (s, t):
          q = q00 + q10 s + q01 t + q20 s^2 + q11 s t + q02 t^2 ."""
        a, b = A_, B_
        X0 = I(cx) + I(ac)*I(ux)
        UX = I(ux); UY = I(uy); SX = I(sx); SY = I(sy)
        two_a = I(2.0)*a
        dx0 = (I(1.0) + I(cy) + I(ac)*UY) - a*X0.sqr() - I(cjx)
        dx_s = UY - two_a*X0*UX
        dx_t = SY - two_a*X0*SX
        dx_ss = -(a*UX.sqr()); dx_st = -(two_a*UX*SX); dx_tt = -(a*SX.sqr())
        dy0 = b*X0 - I(cjy); dy_s = b*UX; dy_t = b*SX
        TUX = I(tux); TUY = I(tuy); TSX = I(tsx); TSY = I(tsy)
        iD = (TUX*TSY - TUY*TSX).recip()
        al = [(TSY*dx0 - TSX*dy0)*iD, (TSY*dx_s - TSX*dy_s)*iD, (TSY*dx_t - TSX*dy_t)*iD,
              (TSY*dx_ss)*iD, (TSY*dx_st)*iD, (TSY*dx_tt)*iD]
        be = [(TUX*dy0 - TUY*dx0)*iD, (TUX*dy_s - TUY*dx_s)*iD, (TUX*dy_t - TUY*dx_t)*iD,
              (-(TUY*dx_ss))*iD, (-(TUY*dx_st))*iD, (-(TUY*dx_tt))*iD]
        return al, be

    def eval_quad(q, s, t):
        """Enclosure of q(s, t) over the boxes s x t, written around the float midpoint sm of s:
        q = q00 + q10 sm + q20 sm^2 + (q01 + q11 sm) t + q02 t^2 + (s-sm)(q10 + 2 q20 sm + q11 t) + q20 (s-sm)^2."""
        sm = (s.lo + s.hi)*0.5
        SM = I(sm); sig = I(s.lo, s.hi) - SM
        base = q[0] + q[1]*SM + q[3]*SM.sqr() + (q[2] + q[4]*SM)*t + q[5]*t.sqr()
        lin = sig*(q[1] + I(2.0)*q[3]*SM + q[4]*t)
        return base + lin + q[3]*sig.sqr()

    def check_cover(P, i, j, K=16):
        """True where the covering relation N_i => N_j (under H) is verified, by
        (C2) the exit edges al = lo_i and al = hi_i are mapped to opposite sides
             {al' < lo_j} and {al' > hi_j} of N_j, and
        (C1) every point of H(N_i) with lo_j <= al' <= hi_j has |be'| < B_j
             (checked on K pieces covering [lo_i, hi_i])."""
        g = lambda k, idx: P[k][idx]
        ac = (g('lo', i) + g('hi', i))*0.5
        al, be = quad_coeffs(g('cx', i), g('cy', i), g('ux', i), g('uy', i), g('sx', i), g('sy', i), ac,
                             g('cx', j), g('cy', j), g('ux', j), g('uy', j), g('sx', j), g('sy', j))
        h0 = I(g('lo', i)) - I(ac); h1 = I(g('hi', i)) - I(ac)   # enclose lo-ac, hi-ac
        Bi = g('B', i); T = I(-Bi, Bi)
        loj = g('lo', j); hij = g('hi', j); Bj = g('B', j)
        Lft = eval_quad(al, h0, T); Rgt = eval_quad(al, h1, T)
        ok = ((Lft.hi < loj) & (Rgt.lo > hij)) | ((Lft.lo > hij) & (Rgt.hi < loj))
        s0 = h0.lo; s1 = h1.hi
        for k in range(K):
            a0 = s0 + (s1 - s0)*(k/K); a1 = s0 + (s1 - s0)*((k + 1)/K)
            lo_ = dn(np.minimum(a0, a1)); hi_ = up(np.maximum(a0, a1))
            if k == 0: lo_ = np.minimum(lo_, s0)
            if k == K - 1: hi_ = np.maximum(hi_, s1)
            # consecutive pieces share the same float a1 (then widened), so they cover [s0, s1]
            S = I(lo_, hi_)
            Al = eval_quad(al, S, T); Be = eval_quad(be, S, T)
            hit = (Al.hi >= loj) & (Al.lo <= hij)
            ok &= (~hit) | ((Be.lo > -Bj) & (Be.hi < Bj))
        return ok

    # The partition curve.  With exact rational constants
    #   f_u(x, y) = x - (41/100) y + 182751/10^6      (upper branch,  y >= 0)
    #   f_l(x, y) = x - (27/100) y - 72855/10^6       (lower branch,  y <  0)
    # define the region  R1 = {y >= 0, f_u > 0} u {y < 0, f_l > 0}  and R0 = R^2 minus R1.
    # A set N_w must lie in an open subset of R_sigma, sigma = current symbol of the word w.
    # Sufficient conditions (each describes an open set contained in R_sigma):
    #   sigma = 1:  (f_u > 0 and f_l > 0)  or  (y > 0 and f_u > 0)  or  (y < 0 and f_l > 0)
    #   sigma = 0:  (f_u < 0 and f_l < 0)  or  (y > 0 and f_u < 0)  or  (y < 0 and f_l < 0)
    def cI(num, den):
        """Interval enclosing the rational num/den."""
        q = Fraction(num, den); f = np.float64(num/den)
        lo = f if Fraction(float(f)) <= q else dn(f)
        hi = f if Fraction(float(f)) >= q else up(f)
        return I(lo, hi)

    KU = cI(41, 100); CU = cI(182751, 10**6)
    KL = cI(27, 100); CL = cI(72855, 10**6)

    def side_ok_ch(P, idx, sym, ch=32768):
        out = np.zeros(len(idx), bool)
        for c0 in range(0, len(idx), ch):
            out[c0:c0 + ch] = side_ok(P, idx[c0:c0 + ch], sym[c0:c0 + ch])
        return out

    def side_ok(P, idx, sym):
        """True where the parallelogram idx is proved to lie in the open part of R_sym described above."""
        al = I(P['lo'][idx], P['hi'][idx]); bt = I(-P['B'][idx], P['B'][idx])
        def lin(fx, ky, c):   # range of  x - ky*y + c  over the set (c=None: plain y)
            cx = I(P['cx'][idx]); cy = I(P['cy'][idx])
            ux = I(P['ux'][idx]); uy = I(P['uy'][idx]); sx = I(P['sx'][idx]); sy = I(P['sy'][idx])
            if fx is None:
                return cy + al*uy + bt*sy
            return (cx - ky*cy + c) + al*(ux - ky*uy) + bt*(sx - ky*sy)
        Fu = lin(1, KU, CU); Fl = lin(1, KL, -CL); Y = lin(None, None, None)
        pos = lambda F: F.lo > 0
        neg = lambda F: F.hi < 0
        ok1 = (pos(Fu) & pos(Fl)) | (pos(Y) & pos(Fu)) | (neg(Y) & pos(Fl))
        ok0 = (neg(Fu) & neg(Fl)) | (pos(Y) & neg(Fu)) | (neg(Y) & neg(Fl))
        return np.where(sym == 1, ok1, ok0)

    # =====================================================================================
    # Part 2.  Construction of the h-sets.  NOT rigorous and not part of the proof: it only
    # chooses the sets that Part 3 checks.  It is deterministic: it uses only elementwise
    # IEEE operations (+ - * / sqrt, comparisons, min/max), np.bincount (sequential sums)
    # and integer operations; no libm functions, no BLAS, no pairwise sums, no random numbers.
    # It is a float port of the offline search that produced the L = 23 certificate, run here
    # at word length L = 25.
    # =====================================================================================
    a, b = 1.4, 0.3
    M_PAST, N_FUT = 9, 15                       # words: 9 past symbols, current, 15 future
    L = M_PAST + N_FUT + 1                      # = 25
    N_ORB, N_STEP, N_BURN = 65536, 600, 300     # 65536 orbits x 576 coded points = 3.8e7 points
    TAU, MG, EPS, BFAC, KP = 0.5, 1e-3, 2e-9, 1.02, 16
    NREF, SHR_REF, NBIS = 2, 1, 30              # frame refinements, shrink rounds in them, bisections
    CH = 32768                                  # chunk length for array work (fast temporaries)
    NPOW = 500                                  # power iterations for the Collatz-Wielandt vector

    def gam(x, y):
        """float side of the partition curve: > 0 means symbol 1 (same curve as f_u, f_l)."""
        gu = -0.0839 + 0.41*(y - 0.2411)
        gl = -0.0072 + 0.27*(y + 0.2965)
        return x - np.where(y > 0, gu, gl)

    def Hf(x, y):
        return 1.0 + y - a*x*x, b*x

    def orbit_pass(tab=None, W=0):
        """N_ORB orbits from a fixed grid of initial points; pass 1 (tab None) marks the words
        that occur, pass 2 sums the points and unit unstable vectors per word (fixed order)."""
        Mk = (1 << L) - 1; R = N_FUT + 1
        x = (np.arange(N_ORB) + 0.5)/N_ORB - 0.5; y = np.zeros(N_ORB)
        vx = np.ones(N_ORB); vy = np.zeros(N_ORB)
        for i in range(N_BURN):
            vx, vy = (-2.8*x)*vx + vy, b*vx
            nr = np.sqrt(vx*vx + vy*vy); vx = vx/nr; vy = vy/nr
            x, y = Hf(x, y)
        if not (np.all(np.isfinite(x)) and np.all(np.abs(x) < 2)):
            raise SystemExit('construction: an orbit escaped')
        code = np.zeros(N_ORB, np.int64)
        if tab is None:
            flags = np.zeros(1 << L, bool)
            for j in range(N_STEP):
                code = ((code << 1) | (gam(x, y) > 0)) & Mk
                if j >= L - 1: flags[code] = True
                x, y = Hf(x, y)
            return flags
        bx = np.zeros((R, N_ORB)); by = np.zeros((R, N_ORB)); bux = np.zeros((R, N_ORB)); buy = np.zeros((R, N_ORB))
        acc = [np.zeros(W) for _ in range(5)]
        NB = 16                                  # steps per accumulation block
        kb = np.zeros((NB, N_ORB), np.int32); vb = np.zeros((4, NB, N_ORB)); nb_ = 0
        def flush(n):
            idx = kb[:n].ravel()
            acc[0] += np.bincount(idx, minlength=W)
            for i in range(4): acc[i + 1] += np.bincount(idx, vb[i, :n].ravel(), W)
        for j in range(N_STEP):
            sg = np.where(vx < 0, -1.0, 1.0)
            r = j % R
            bx[r] = x; by[r] = y; bux[r] = vx*sg; buy[r] = vy*sg
            code = ((code << 1) | (gam(x, y) > 0)) & Mk
            if j >= L - 1:                       # code = symbols j-L+1..j, centre point = time j-N_FUT
                c = (j - N_FUT) % R
                kb[nb_] = tab[code]
                vb[0, nb_] = bx[c]; vb[1, nb_] = by[c]; vb[2, nb_] = bux[c]; vb[3, nb_] = buy[c]
                nb_ += 1
                if nb_ == NB: flush(NB); nb_ = 0
            vx, vy = (-2.8*x)*vx + vy, b*vx
            nr = np.sqrt(vx*vx + vy*vy); vx = vx/nr; vy = vy/nr
            x, y = Hf(x, y)
        if nb_: flush(nb_)
        return acc

    def extents1(cx, cy, ux, uy, fbits):
        """float: largest interval around 0 of t with c + t u having the word's future symbols."""
        W = len(cx)
        def match(t):
            px = cx + t*ux; py = cy + t*uy; ok = np.ones(W, bool)
            with np.errstate(all='ignore'):
                for k in range(N_FUT + 1):
                    ok &= ((gam(px, py) > 0) == fbits[k]); px, py = Hf(px, py)
            return ok
        m0 = match(np.zeros(W)); res = []
        for sign in (-1, 1):
            t_in = np.zeros(W); t_out = np.full(W, np.nan); active = m0.copy()
            for it in range(60):
                t2 = t_in + sign*1e-5*(2.0**it); ok = match(t2)
                newout = active & ~ok; t_out[newout] = t2[newout]; active &= ok; t_in[active] = t2[active]
                if not active.any(): break
            for it in range(NBIS):
                tm = (t_in + t_out)/2; ok = match(tm)
                t_in = np.where(ok, tm, t_in); t_out = np.where(ok, t_out, tm)
            res.append(t_in)
        return m0, res[0], res[1]

    def extents(cx, cy, ux, uy, fbits):
        W = len(cx); m0 = np.zeros(W, bool); elo = np.zeros(W); ehi = np.zeros(W)
        for c0 in range(0, W, CH):
            sl = slice(c0, c0 + CH)
            m0[sl], elo[sl], ehi[sl] = extents1(cx[sl], cy[sl], ux[sl], uy[sl], fbits[:, sl])
        return m0, elo, ehi

    def qcoef1(P, s_, t_, ac):
        """float coefficients of al', be' (same formulas as quad_coeffs)"""
        cx, cy, ux, uy, sx, sy = (P[k][s_] for k in ('cx', 'cy', 'ux', 'uy', 'sx', 'sy'))
        cjx, cjy, tux, tuy, tsx, tsy = (P[k][t_] for k in ('cx', 'cy', 'ux', 'uy', 'sx', 'sy'))
        X0 = cx + ac*ux
        dx0 = (1.0 + cy + ac*uy) - a*(X0*X0) - cjx
        dx_s = uy - 2.8*X0*ux; dx_t = sy - 2.8*X0*sx
        dx_ss = -(a*ux*ux); dx_st = -(2.8*ux*sx); dx_tt = -(a*sx*sx)
        dy0 = b*X0 - cjy; dy_s = b*ux; dy_t = b*sx
        iD = 1.0/(tux*tsy - tuy*tsx)
        al = [(tsy*dx0 - tsx*dy0)*iD, (tsy*dx_s - tsx*dy_s)*iD, (tsy*dx_t - tsx*dy_t)*iD,
              (tsy*dx_ss)*iD, (tsy*dx_st)*iD, (tsy*dx_tt)*iD]
        be = [(tux*dy0 - tuy*dx0)*iD, (tux*dy_s - tuy*dx_s)*iD, (tux*dy_t - tuy*dx_t)*iD,
              (-(tuy*dx_ss))*iD, (-(tuy*dx_st))*iD, (-(tuy*dx_tt))*iD]
        return al, be

    def qcoef(P, s_, t_, ac):
        if len(s_) <= CH: return qcoef1(P, s_, t_, ac)
        al = [np.empty(len(s_)) for _ in range(6)]; be = [np.empty(len(s_)) for _ in range(6)]
        for c0 in range(0, len(s_), CH):
            sl = slice(c0, c0 + CH)
            a1, b1 = qcoef1(P, s_[sl], t_[sl], ac[sl])
            for i in range(6): al[i][sl] = a1[i]; be[i][sl] = b1[i]
        return al, be

    def evq_pt(q, s, tB):
        """float version of eval_quad at one value s, |t| <= tB"""
        c0 = q[0] + q[1]*s + q[3]*(s*s); ct = np.abs(q[2] + q[4]*s)*tB; q5 = q[5]*(tB*tB)
        return c0 - ct + np.minimum(q5, 0.0), c0 + ct + np.maximum(q5, 0.0)

    def bprep(P, s_, t_, ei, tbx):
        """Per edge ei: summary (Ms, Cs) of the KP pieces of check_cover that meet the target
        strip for every source thickness, and the list of pieces that meet it for some
        thickness up to tbx (evaluated in each iteration of compute_B)."""
        n = len(ei); K = KP
        Ms = np.full(n, -np.inf); Cs = np.zeros(n); a5 = np.zeros(n); b5 = np.zeros(n)
        uq = []
        for e0 in range(0, n, CH):
            ec = ei[e0:e0 + CH]; ss = s_[ec]; tt = t_[ec]; tx = tbx[e0:e0 + CH]
            ac = (P['lo'][ss] + P['hi'][ss])*0.5
            al, be = qcoef1(P, ss, tt, ac)
            S0 = P['lo'][ss] - ac; S1 = P['hi'][ss] - ac
            loj = P['lo'][tt]; hij = P['hi'][tt]
            ca5 = np.abs(al[5]); a5[e0:e0 + CH] = ca5; b5[e0:e0 + CH] = np.abs(be[5])
            ms = np.full(len(ec), -np.inf); cs = np.zeros(len(ec))
            for q in range(K):
                p0 = S0 + (S1 - S0)*q/K; p1 = S0 + (S1 - S0)*(q + 1)/K
                sm = (p0 + p1)*0.5; r = (p1 - p0)*0.5
                c = al
                c0 = c[0] + c[1]*sm + c[3]*(sm*sm); lin = r*np.abs(c[1] + 2.0*c[3]*sm); q3 = c[3]*(r*r)
                Al = c0 - lin + np.minimum(q3, 0.0); Ah = c0 + lin + np.maximum(q3, 0.0)
                Ac = np.abs(c[2] + c[4]*sm) + r*np.abs(c[4])
                c = be
                c0 = c[0] + c[1]*sm + c[3]*(sm*sm); lin = r*np.abs(c[1] + 2.0*c[3]*sm); q3 = c[3]*(r*r)
                Mq = np.maximum(-(c0 - lin + np.minimum(q3, 0.0)), c0 + lin + np.maximum(q3, 0.0))
                Bc = np.abs(c[2] + c[4]*sm) + r*np.abs(c[4])
                sure = (Ah >= loj) & (Al <= hij)
                ms = np.where(sure, np.maximum(ms, Mq), ms); cs = np.where(sure, np.maximum(cs, Bc), cs)
                wx = (Ac + ca5*tx)*tx
                maybe = ~sure & (Ah + wx >= loj) & (Al - wx <= hij)
                e = np.nonzero(maybe)[0]
                uq.append((ec[e], Al[e], Ah[e], Ac[e], Mq[e], Bc[e], loj[e], hij[e]))
            Ms[e0:e0 + CH] = ms; Cs[e0:e0 + CH] = cs
        U = [np.concatenate([x[i] for x in uq]) for i in range(8)]
        return Ms, Cs, a5, b5, U

    def compute_B(P, s_, t_, W, B0=None, Binit=1e-13):
        """B_t = BFAC * max over incoming edges and over the KP pieces that meet the target strip
        of (an upper bound of) the float version of the |be'| enclosure of check_cover;
        fixed-point iteration.  If the final B_s exceeds the thickness bound used by bprep on
        some edge, those edges are prepared again with a larger bound and the iteration goes on."""
        E = len(s_)
        tbx = np.full(E, 3e-4) if B0 is None else np.maximum(4.0*B0[s_], 1e-6)
        Ms, Cs, a5, b5, U = bprep(P, s_, t_, np.arange(E), tbx)
        has = Ms > -np.inf; Ms = np.where(has, Ms, 0.0)
        Bv = np.full(W, Binit) if B0 is None else B0.copy()
        for rep in range(20):
            ue, uAl, uAh, uAc, uM, uBc, uloj, uhij = U
            ua5 = a5[ue]; ub5 = b5[ue]
            for it in range(60):
                tB = np.minimum(Bv[s_], tbx)
                mb = np.where(has, Ms + (Cs + b5*tB)*tB, 0.0)
                ut = tB[ue]; ca = uAc*ut + ua5*(ut*ut)
                hit = (uAh + ca >= uloj) & (uAl - ca <= uhij)
                np.maximum.at(mb, ue[hit], (uM + (uBc + ub5*ut)*ut)[hit])
                nb = np.full(W, Binit); np.maximum.at(nb, t_, mb*BFAC)
                conv = np.allclose(nb, Bv, rtol=1e-4); Bv = nb
                if conv: break
            over = Bv[s_] > tbx
            if not over.any(): break
            oi = np.nonzero(over)[0]; tbx[oi] = 4.0*Bv[s_][oi]
            U2 = bprep(P, s_, t_, oi, tbx[oi])[4]
            km = ~over[U[0]]
            U = [np.concatenate([u[km], u2]) for u, u2 in zip(U, U2)]
        return Bv

    def shrink(P, src, dst, keep, lo0, hi0, W, rounds=3):
        """Shrink every target strip to fit inside the images of its incoming sets (margin EPS);
        an incoming edge is dropped when keeping it would cost the target more than TAU of its
        length.  Alternates with compute_B."""
        P['lo'] = lo0.copy(); P['hi'] = hi0.copy(); P['B'] = np.full(W, 1e-13)
        keep = keep.copy()
        for rnd in range(rounds):
            k = np.nonzero(keep)[0]
            P['B'] = compute_B(P, src[k], dst[k], W, B0=(None if rnd == 0 else P['B']))
            s0 = src[k]; t0 = dst[k]
            ac = (P['lo'][s0] + P['hi'][s0])*0.5
            al, _ = qcoef(P, s0, t0, ac); tB = P['B'][s0]
            E = len(k); loc = np.ones(E, bool)
            jl = np.zeros(E); jh = np.zeros(E)
            lo = P['lo']; hi = P['hi']
            dirty = np.arange(E); check = dirty
            for it in range(5000):
                # images of the exit edges, for the edges whose source changed
                for d0 in range(0, len(dirty), CH):
                    d = dirty[d0:d0 + CH]
                    alk = [c[d] for c in al]; tk = tB[d]; sd = s0[d]
                    Llo, Lhi = evq_pt(alk, lo[sd] - ac[d], tk); Rlo, Rhi = evq_pt(alk, hi[sd] - ac[d], tk)
                    pres = (Lhi + Llo) < (Rhi + Rlo)
                    jl[d] = np.where(pres, Lhi, Rhi) + EPS; jh[d] = np.where(pres, Rlo, Llo) - EPS
                d = dirty
                # coverage, for the edges whose source or target changed
                c = check; t_ = t0[c]
                lo_t = lo[t_]; hi_t = hi[t_]; cur = hi_t - lo_t
                cv = (np.minimum(jh[c], hi_t) - np.maximum(jl[c], lo_t))/np.maximum(cur, 1e-300)
                bad = (cv < 1 - TAU) | (cur <= 0)
                loc[c[bad]] = False
                isd = np.zeros(E, bool); isd[d] = True
                ap = c[~bad & isd[c]]
                ta = t0[ap]
                olo = lo[ta]; ohi = hi[ta]
                np.maximum.at(lo, ta, jl[ap]); np.minimum.at(hi, ta, jh[ap])
                chs = ta[(lo[ta] != olo) | (hi[ta] != ohi)]
                if not bad.any() and len(chs) == 0: break
                chg = np.zeros(W, bool); chg[chs] = True
                dirty = np.nonzero(loc & chg[s0])[0]
                check = np.nonzero(loc & (chg[s0] | chg[t0]))[0]
            P['lo'] = lo; P['hi'] = hi
            keep[k[~loc]] = False
            alive = P['hi'] > P['lo']; keep &= alive[src] & alive[dst]
        k = np.nonzero(keep)[0]
        P['B'] = compute_B(P, src[k], dst[k], W, B0=P['B'])
        return keep

    def refine_frames(P, src, dst, keep):
        """u_t := direction of the sum of the chords of the images of the incoming sets."""
        k = np.nonzero(keep)[0]; s, t = src[k], dst[k]
        p1 = Hf(P['cx'][s] + P['lo'][s]*P['ux'][s], P['cy'][s] + P['lo'][s]*P['uy'][s])
        p2 = Hf(P['cx'][s] + P['hi'][s]*P['ux'][s], P['cy'][s] + P['hi'][s]*P['uy'][s])
        dx = p2[0] - p1[0]; dy = p2[1] - p1[1]
        sg = np.where(dx*P['ux'][t] + dy*P['uy'][t] < 0, -1.0, 1.0); dx = dx*sg; dy = dy*sg
        W = len(P['cx'])
        ax = np.bincount(t, dx, W); ay = np.bincount(t, dy, W); nr = np.sqrt(ax*ax + ay*ay)
        has = nr > 0
        ux = np.where(has, ax/np.where(has, nr, 1.0), P['ux']); uy = np.where(has, ay/np.where(has, nr, 1.0), P['uy'])
        return ux, uy

    def side_caps(P, idx, sym, margin):
        """float: largest alpha-subinterval of [lo,hi] on which the strip lies on the right side."""
        lo = P['lo'][idx]; hi = P['hi'][idx]; B = P['B'][idx]
        cx, cy, ux, uy, sx, sy = (P[k][idx] for k in ('cx', 'cy', 'ux', 'uy', 'sx', 'sy'))
        def F(kind):
            if kind == 'y': return cy, uy, sy
            if kind == 'u': return cx - 0.41*cy + 0.182751, ux - 0.41*uy, sx - 0.41*sy
            return cx - 0.27*cy - 0.072855, ux - 0.27*uy, sx - 0.27*sy
        def interval(cons):
            a0 = lo.copy(); a1 = hi.copy()
            for kind, sgn in cons:
                f0, fa, fb = F(kind)
                f0 = sgn*f0; fa = sgn*fa; rhs = np.abs(fb)*B + margin - f0
                with np.errstate(all='ignore'):
                    t = rhs/fa
                a0 = np.where(fa > 0, np.maximum(a0, t), a0)
                a1 = np.where(fa < 0, np.minimum(a1, t), a1)
                a1 = np.where((fa == 0) & (rhs >= 0), -np.inf, a1)
            return a0, a1
        opts1 = [[('u', 1), ('l', 1)], [('y', 1), ('u', 1)], [('y', -1), ('l', 1)]]
        opts0 = [[('u', -1), ('l', -1)], [('y', 1), ('u', -1)], [('y', -1), ('l', -1)]]
        best0 = np.full(len(idx), np.nan); best1 = np.full(len(idx), np.nan); bl = np.full(len(idx), -1.0)
        for o1, o0 in zip(opts1, opts0):
            A1 = interval(o1); A0 = interval(o0)
            a0 = np.where(sym == 1, A1[0], A0[0]); a1 = np.where(sym == 1, A1[1], A0[1])
            ln = a1 - a0; better = ln > bl
            best0 = np.where(better, a0, best0); best1 = np.where(better, a1, best1); bl = np.where(better, ln, bl)
        return best0, best1

    def debruijn(words):
        W = len(words); mask = (1 << (L - 1)) - 1; base = (words & mask) << 1; src = []; dst = []
        for xb in (0, 1):
            tgt = base | xb; pos = np.minimum(np.searchsorted(words, tgt), W - 1); okk = words[pos] == tgt
            src.append(np.nonzero(okk)[0]); dst.append(pos[okk])
        return np.concatenate(src), np.concatenate(dst)

    def construct():
        # words and per-word means of points and unstable directions
        flags = orbit_pass()
        words = np.nonzero(flags)[0].astype(np.int64)
        del flags
        tab = np.full(1 << L, -1, np.int32); tab[words] = np.arange(len(words), dtype=np.int32)
        W = len(words)
        acc = orbit_pass(tab, W)
        del tab
        cnt = acc[0]
        say(f'construction: {W} words of length {L} on {int(cnt.sum())} trajectory points '
            f'({time.time()-T0:.1f} s)')
        cx = acc[1]/cnt; cy = acc[2]/cnt; ux = acc[3]/cnt; uy = acc[4]/cnt
        nr = np.sqrt(ux*ux + uy*uy); ux = ux/nr; uy = uy/nr
        sx, sy = stable_dirs_ch(cx, cy)
        P = dict(cx=cx, cy=cy, ux=ux, uy=uy, sx=sx, sy=sy)
        fut = words & ((1 << (N_FUT + 1)) - 1)
        fbits = np.array([(fut >> (N_FUT - k)) & 1 for k in range(N_FUT + 1)]).astype(bool)
        sym = (words >> N_FUT) & 1
        src, dst = debruijn(words)
        # frame refinement
        for ref in range(NREF):
            m0, elo, ehi = extents(P['cx'], P['cy'], P['ux'], P['uy'], fbits)
            hull = ehi - elo
            keep = shrink(P, src, dst, m0[src] & m0[dst], elo + MG*hull, ehi - MG*hull, W, rounds=SHR_REF)
            P['ux'], P['uy'] = refine_frames(P, src, dst, keep)
            say(f'construction: frame refinement {ref + 1} of {NREF} ({time.time()-T0:.1f} s)')
        # final extents, with cuts where a strip crosses the partition curve
        m0, elo, ehi = extents(P['cx'], P['cy'], P['ux'], P['uy'], fbits)
        hull = ehi - elo
        caplo = np.full(W, -np.inf); caphi = np.full(W, np.inf); dead = ~m0
        for rnd in range(12):
            lo0 = np.maximum(elo + MG*hull, caplo); hi0 = np.minimum(ehi - MG*hull, caphi)
            bk = m0[src] & m0[dst] & ~dead[src] & ~dead[dst]
            keep = shrink(P, src, dst, bk, lo0, hi0, W)
            k = np.nonzero(keep)[0]; used = np.unique(np.concatenate([src[k], dst[k]]))
            ok = side_ok_ch(P, used, sym[used])
            if ok.all(): break
            bi = used[~ok]
            a0, a1 = side_caps(P, bi, sym[bi], 1e-12)
            pad = 1e-3*(P['hi'][bi] - P['lo'][bi])
            caplo[bi] = np.maximum(caplo[bi], a0 + pad); caphi[bi] = np.minimum(caphi[bi], a1 - pad)
            dead[bi[caphi[bi] <= caplo[bi]]] = True
        say(f'construction: extents and widths ({time.time()-T0:.1f} s)')
        # keep the sets that are usable (the checks of Part 3 are repeated on all of them)
        fin = np.ones(W, bool)
        for key in ('cx', 'cy', 'ux', 'uy', 'sx', 'sy', 'lo', 'hi', 'B'):
            fin &= np.isfinite(P[key])
        sel = fin & (P['lo'] < P['hi']) & (P['B'] > 0)
        det = I(P['ux'])*I(P['sy']) - I(P['uy'])*I(P['sx'])
        sel &= (det.lo > 0) | (det.hi < 0)
        idx = np.nonzero(sel)[0]
        sel[idx] = side_ok_ch(P, idx, sym[idx])
        idx = np.nonzero(sel)[0]
        return words[idx], {key: P[key][idx].copy() for key in ('cx', 'cy', 'ux', 'uy', 'lo', 'hi', 'B')}

    # =====================================================================================
    # Part 3.  Verification of the sets built in Part 2 (the checks of the L = 23 verifier;
    # only chunk lengths and the number of power iterations differ).
    # =====================================================================================
    say('Henon map H(x,y) = (1 + y - (7/5) x^2, (3/10) x): certified lower bound for h_top(H|K)')
    words, D = construct()
    nset = len(words); nf = N_FUT
    if not (0 < nf < L <= 62): raise SystemExit('FAIL: word length')
    if not (nset > 0 and np.all(np.diff(words) > 0) and words[0] >= 0 and words[-1] < 2**L):
        raise SystemExit('FAIL: words not distinct words of length L')
    P = {key: np.array(D[key], dtype=np.float64) for key in D}
    P['sx'], P['sy'] = stable_dirs_ch(P['cx'], P['cy'])
    for key in P:
        if not np.all(np.isfinite(P[key])): raise SystemExit('FAIL: non-finite data')
    if not (np.all(P['lo'] < P['hi']) and np.all(P['B'] > 0)): raise SystemExit('FAIL: degenerate set')
    det = I(P['ux'])*I(P['sy']) - I(P['uy'])*I(P['sx'])
    if not np.all((det.lo > 0) | (det.hi < 0)): raise SystemExit('FAIL: degenerate frame')
    say(f'{nset} h-sets (parallelograms), words of length L = {L} ({time.time()-T0:.1f} s)')

    # 1. every h-set lies in the open part of R_sigma, sigma = current symbol of its word
    sym = (words >> nf) & 1
    ok = np.ones(nset, bool)
    for c0 in range(0, nset, 32768):
        ok[c0:c0+32768] = side_ok(P, np.arange(c0, min(nset, c0+32768)), sym[c0:c0+32768])
    if not ok.all(): raise SystemExit(f'FAIL: {(~ok).sum()} h-sets not on the side of their symbol')
    say(f'side condition: all {nset} h-sets lie strictly on the side of the curve given by '
        f'their current symbol ({time.time()-T0:.1f} s)')

    # 2. candidate transitions w -> w' = shift of w, and the covering relations N_w => N_w'
    mask = (1 << (L - 1)) - 1
    src = []; dst = []
    for xb in (0, 1):
        tgt = ((words & mask) << 1) | xb
        pos = np.minimum(np.searchsorted(words, tgt), nset - 1)
        hit = words[pos] == tgt
        src.append(np.nonzero(hit)[0]); dst.append(pos[hit])
    src = np.concatenate(src); dst = np.concatenate(dst)
    ok = np.zeros(len(src), bool)
    for c0 in range(0, len(src), 32768):
        ok[c0:c0+32768] = check_cover(P, src[c0:c0+32768], dst[c0:c0+32768])
    src = src[ok]; dst = dst[ok]
    say(f'covering relations: {ok.sum()} of {len(ok)} candidate transitions verified '
        f'({time.time()-T0:.1f} s)')

    # fingerprint of the construction (information only, not used by the proof)
    hsh = hashlib.sha256()
    hsh.update(words.astype('<i8').tobytes())
    for key in ('cx', 'cy', 'ux', 'uy', 'lo', 'hi', 'B'):
        hsh.update(P[key].astype('<f8').tobytes())
    hsh.update(ok.tobytes())
    digest = hsh.hexdigest()[:32]

    # 3. spectral radius of the 0-1 matrix A (A[i,j] = 1 iff N_i => N_j was verified).
    #    Collatz-Wielandt: if v >= 0, v != 0 is an integer vector with (A v)_i * q >= p * v_i
    #    for all i, then rho(A) >= p/q.  Checked in exact integer arithmetic (v_i = 0 allowed).
    if len(src) == 0: raise SystemExit('FAIL: no covering relation verified')
    v = np.ones(nset)
    for it in range(NPOW):
        w = np.bincount(src, weights=v[dst], minlength=nset)
        w = w/w.max(); v = 0.5*(v + w)
    if not np.all(np.isfinite(v)): raise SystemExit('FAIL: power iteration')
    V = np.floor(v*2.0**34).astype(np.int64)
    V[V < 0] = 0
    AV = np.zeros(nset, dtype=np.int64)
    np.add.at(AV, src, V[dst])
    if not (V.max() <= 2**34 and AV.max() < 2**40 and V.max() > 0): raise SystemExit('FAIL: vector range')  # sums exact in int64
    S = np.nonzero(V > 0)[0]
    ratio = AV[S]/V[S]
    cand = S[np.argsort(ratio)[:64]]
    rmin = min(Fraction(int(AV[i]), int(V[i])) for i in cand)
    q = 10**9
    p = (rmin.numerator*q)//rmin.denominator
    AVl = AV.tolist(); Vl = V.tolist()   # Python integers: the products below are exact
    if not all(AVl[i]*q >= p*Vl[i] for i in range(nset)):
        raise SystemExit('FAIL: Collatz-Wielandt inequality')
    say(f'Collatz-Wielandt: (A v)_i >= c v_i for all i, c = {p}/{q}, so rho(A) >= {p/q:.9f} '
        f'({time.time()-T0:.1f} s)')

    # 4. h_top(H|K) >= log rho(A) >= log(p/q); the logarithm is enclosed by mpmath interval arithmetic
    mpmath.iv.dps = 40
    lg = mpmath.iv.log(mpmath.iv.mpf(p)/q)
    man, ex = mpmath.mpf(lg.a).man_exp      # exact binary value of the lower end
    lo = Fraction(int(man))*Fraction(2)**int(ex)
    k6 = int(lo*10**6)                      # floor, since lo > 0
    if not (k6 > 0 and Fraction(k6, 10**6) <= lo): raise SystemExit('FAIL: rounding')
    l_str = f'0.{k6:06d}'
    if Fraction(l_str) != Fraction(k6, 10**6): raise SystemExit('FAIL: rounding')
    say(f'log(p/q) in [{mpmath.nstr(mpmath.mpf(lg.a), 15)}, {mpmath.nstr(mpmath.mpf(lg.b), 15)}]')
    ref = dict(kv.split(':', 1) for kv in LOWER_DATA.split(';') if ':' in kv)
    same = (ref.get('sha') == digest)
    say(f'construction fingerprint {digest}: '
        + ('identical to the reference run' if same else
           f'differs from the reference run (reference value {ref.get("l", "?")}); the checks above '
           f'apply to the sets of this run, so the value below is still proved'))
    say(f'h_top(H|K) >= {l_str}  (total {time.time()-T0:.1f} s)')
    return l_str


def main():
    lo = lower_bound()
    hi = upper_bound()
    log("h in [%s, %s]" % (lo, hi))
    print(json.dumps({"interval": [lo, hi]}))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
