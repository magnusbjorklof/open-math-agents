"""Global 2D plane Couette stability, 0 < Re <= 527 at L=1659/1000.

Adapted by magnusbjorklof under Apache-2.0 from treybeathard-jpg
#304796 at 82e9f3145c32a1ccc039ed6610425ce97e55962d. Profile rows and stress identities
are retained. The cell constants and adaptive grids have changed. Earlier work includes rongou #297779, CharlyCst #287355,
jaykobdetar #265549 and moussan #271386. New changes include
the dyadic endpoint, adjusted multiplier selection and cell boundaries,
boundary charge counting, a rowwise Gram product error bound, and
exact subdivision of inconclusive Bernstein patches.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import base64
import itertools
import json
import lzma
import sys
import time
from fractions import Fraction as F
from math import isqrt

import numpy as np


def check(ok, msg="certificate mismatch"):
    if not ok:
        raise ArithmeticError(msg)


def mag(x):
    return np.abs(x.real) + np.abs(x.imag) if np.iscomplexobj(x) else np.abs(x)


EPS = 2.0**-47
PAD = 1.0e-220
ID_SCALE = 2**30
Y_SCALE = 2**28
PHASE = 15000

# Adaptive truncation tiers (N, K, d=17): dim in {511, 647, 883} <= 1024.
# Every fixed profile / moment / outer Fij row has |k| <= 4 and physical vertical index <= 19 < 35.
TIERS = (
    (35, 7, 17),   # Tier 0: dim=511, h_cap=918.0
    (39, 8, 17),   # Tier 1: dim=647, h_cap=1161.9
    (43, 10, 17),  # Tier 2: dim=883, h_cap=1735.6
)


class B:
    """Complex disks in the l1 norm on real and imaginary parts."""

    __array_priority__ = 10000

    def __init__(self, c, r=0.0):
        self.c = np.asarray(c, dtype=complex if np.iscomplexobj(c) else float)
        self.r = np.broadcast_to(np.asarray(r, dtype=float), self.c.shape)

    def __getitem__(self, key):
        return B(self.c[key], self.r[key])

    def __neg__(self):
        return B(-self.c, self.r)

    @property
    def H(self):
        return B(self.c.conj().T, self.r.T)

    @property
    def conj(self):
        return B(self.c.conj(), self.r)

    @property
    def re(self):
        return B(self.c.real, self.r)

    @property
    def im(self):
        return B(self.c.imag, self.r)

    def __add__(self, Y):
        y = ball(Y)
        c = self.c + y.c
        r = (self.r + y.r + EPS * mag(c)) * (1 + EPS) + PAD
        return B(c, r)

    __radd__ = __add__

    def __sub__(self, y):
        return self + (-ball(y))

    def __rsub__(self, y):
        return ball(y) + (-self)

    def __mul__(self, Y):
        y = ball(Y)
        a = mag(self.c)
        b = mag(y.c)
        r = (a * (y.r + EPS * b) + self.r * (b + y.r)) * (1 + 4 * EPS) + PAD
        return B(self.c * y.c, r)

    __rmul__ = __mul__

    def __matmul__(self, Y):
        y = ball(Y)
        a = mag(self.c)
        b = mag(y.c)
        q = EPS * (self.c.shape[-1] + 1)
        r = (a @ (y.r + q * b) + self.r @ (b + y.r)) * (1 + 4 * q) + PAD
        return B(self.c @ y.c, r)

    def reciprocal(self):
        x = self.c
        check(x.ndim == 0 and not np.iscomplexobj(x) and x > self.r, "reciprocal not positive")
        d = 1.0 / x
        return B(d, (d * self.r / (x - self.r) + EPS * d) * (1 + 4 * EPS) + PAD)

    def upper(self):
        return float(np.nextafter(self.c + self.r, np.inf))

    def lower(self):
        return float(np.nextafter(self.c - self.r, -np.inf))

    def abs_upper_ball(self):
        """Outward nonnegative scalar ball bounding |x| for all real x in self."""
        check(self.c.ndim == 0 and not np.iscomplexobj(self.c), "abs_upper_ball scalar real")
        u = float(np.nextafter(abs(float(self.c)) + float(self.r), np.inf))
        return B(u, 0.0)

    def sym(self):
        return (self + self.H) * 0.5


def ball(x):
    return x if isinstance(x, B) else B(x)


def vec(x, scale_exp=35):
    a = np.asarray(x, dtype=object)
    check(all(type(v) is int and abs(v) < 2**53 for v in a.flat), "vec int range")
    return B(np.asarray(x, dtype=float) * (2.0**-scale_exp))


def scalar(x, scale_exp=35):
    return vec([x], scale_exp=scale_exp)[0]


def rational(x):
    u = float(x)
    check(np.isfinite(u) and (x == 0 or abs(u) > 1.0e-140), "rational range")
    return B(u, abs(u) * EPS + PAD)


def exactroot(x):
    q = 1 << 52
    a = isqrt(x.numerator * q * q // x.denominator)
    check(0 <= a < 2**53)
    return B(a / q, 2.0**-52)


def atan_rat(q):
    return sum(F((-1) ** k, (2 * k + 1) * q ** (2 * k + 1)) for k in range(19))


def wave():
    w = (16 * atan_rat(5) - 4 * atan_rat(239)) * F(2000, 1659)
    return B(float(w), 2.0**-48)


def outer(a, b):
    a = ball(a)
    b = ball(b)
    return a[:, None] * b[None, :]


def zero(n):
    return B(np.zeros((n, n)))


def blank(n):
    t = zero(n)
    t.r = t.r.copy()
    return t


def hcat(a, b):
    return B(np.hstack((a.c, b.c)), np.hstack((a.r, b.r)))


def patch(A, rows, cols, T):
    key = np.ix_(rows, cols)
    v = A[key] + T
    A.c[key] = v.c
    A.r[key] = v.r


def sparse(dim, indices, value):
    ve = np.zeros(dim)
    ve[indices] = value.c
    check(np.all(value.r == 0))
    return B(ve)


def scatter(t, a, i):
    x = B(np.zeros(a))
    x.r = x.r.copy()
    x.c[i] = t.c
    x.r[i] = t.r
    return x


def asrat(matrix):
    c = np.array(matrix, dtype=float)
    return B(c, EPS * np.abs(c) + PAD)


def gaunt(d, n):
    out = np.zeros((n * n, d))
    for i in range(n):
        v = [F(int(i == j), 2 * i + 1) for j in range(n + d)]
        last = [F(0)] * len(v)
        for k in range(d):
            out[i * n : i * n + n, k] = list(map(float, v[:n]))
            if k == d - 1:
                break
            t = []
            for j in range(len(v) - 1):
                z = ((j + 1) * v[j + 1] + j * v[j - 1]) / (2 * j + 1)
                t.append(((2 * k + 1) * z - k * last[j]) / (k + 1))
            last, v = v, t
    return B(out, EPS * np.abs(out) + PAD)


def bernstein_poly(d):
    M = []

    def raise1(row, a=F(1), b=F(1)):
        n = len(row)
        return [
            ((n - k) * a * x + k * b * y) / n for k, (x, y) in enumerate(zip(row + [F(0)], [F(0)] + row))
        ]

    for i in range(32):
        a = F(i - 16, 16)
        b = a + F(1, 16)
        p = [[F(1)], [a, b]]
        for k in range(1, d - 1):
            t = raise1(p[-1], a, b)
            u = raise1(raise1(p[-2]))
            p.append([((2 * k + 1) * x - k * y) / (k + 1) for x, y in zip(t, u)])
        for r in range(d):
            while len(p[r]) < d:
                p[r] = raise1(p[r])
        M.extend(zip(*p))
    return asrat(M)


class Forms:
    """Exact-polynomial Fourier--Legendre operators with outward ball bounds."""

    def __init__(self, N=41, K=9, d=17):
        self.N = N
        self.K = K
        self.d = d
        self.tail_shift = d + 2
        self.alpha = wave()
        self.n = N + 3
        self.dim = N + 2 * K * (N - 1)
        n = self.n
        J = np.arange(n)
        u = np.sqrt(2 * J + 1.0)
        self.root = B(u, u * EPS)
        P = np.zeros((n, n))
        for i in range(1, n - 1):
            x = F(1, 2 * (2 * i + 1))
            P[i + 1, i] = float(x)
            P[i - 1, i] = -float(x)
        self.P = B(P, np.abs(P) * EPS + PAD)
        self.inj = B(np.eye(n)) * self.root[None, :]
        self.I = self.P @ self.inj
        self.II = self.P @ self.I
        self.gaunt = gaunt(d, n)
        self.bern = bernstein_poly(d)
        self.measure = B(1 / (2 * J + 1.0), EPS / (2 * J + 1.0))
        self.mass = B(np.diag(self.measure.c), np.diag(self.measure.r))
        self.coord = self.mult(B(np.eye(d)[:, 1] * 0.5))

        self.ids = {0: np.arange(N)}
        self.fields = {0: (self.I[:, 1 : N + 1], B(np.zeros((n, N))))}
        self.l = [B(np.zeros((N, N)))]
        self.g = [self.gram(self.fields[0][0])]
        self.diff = [B(np.eye(N))]
        self.proj = [B(np.eye(N))]
        self.zeta = B(np.array([1j**i for i in range(N - 1)])) * exactroot(F(1, 2))
        for k in range(1, K + 1):
            a = self.alpha * k
            ids = N + np.arange((2 * k - 2) * (N - 1), 2 * k * (N - 1))
            self.ids[k] = self.ids[-k] = ids
            X = self.extend(self.I)
            Y = self.extend(self.II) * (-1j) * a
            self.fields[k] = (X, Y)
            self.fields[-k] = (X.conj, Y.conj)
            xg = self.gram(X) * 2
            yg = self.gram(Y) * 2
            self.g.append(xg + yg)
            L = (X.H @ (self.coord @ X) + Y.H @ (self.coord @ Y)) * (1j) * a + X.H @ (self.mass @ Y)
            self.l.append(2 * L.re)
            E = B(np.eye(len(ids)))
            self.diff.append(E + a * a * (2 * xg + yg))
            self.proj.append(E + a * a * (4 * self.gram(X, N) + 2 * self.gram(Y, N - 1)))

    def extend(self, H):
        u = H[:, 2 : self.N + 1] * self.zeta[None, :]
        return hcat(u, 1j * u)

    def mult(self, c):
        a = self.gaunt @ c[: self.d]
        return B(a.c.reshape(self.n, self.n), a.r.reshape(self.n, self.n))

    def gram(self, X, j=None):
        Y = X[:j, :]
        return (Y.H @ (Y * self.measure[:j, None])).re

    def coeffs(self, k, c):
        t = c * self.zeta[: len(c.c)]
        a = self.alpha * k
        ids = np.arange(2, 2 + len(c.c))
        H = self.inj[:, ids] @ t
        X = self.I[:, ids] @ t
        Y = self.II[:, ids] @ t
        return 1j * a * X, 0.5 * (H + a * a * Y)

    def mono(self, x):
        check(np.max(mag(x.c[self.d :]), initial=0.0) == 0.0, "polynomial degree exceeds H.d")
        return self.bern @ x[: self.d]

    def sup(self, x):
        y = self.mono(x)
        return B(float(np.max(np.sqrt(y.c.real**2 + y.c.imag**2) + y.r)) * (1 + 1.0e-10) + 1.0e-12)

    def stress(self, k, c):
        f, g = self.coeffs(k, c)
        bound = max(self.sup(f + 1j * g).c, self.sup(f - 1j * g).c)
        u = self.mult(f)
        v = self.mult(g)
        Re = blank(self.dim + 1)
        Im = blank(self.dim + 1)
        for i in range(-self.K, self.K - k + 1):
            j = i + k
            x, y = self.fields[i]
            X, Y = self.fields[j]
            h = X.H @ (u @ x + v @ y) + Y.H @ (v @ x - u @ y)
            patch(Re, self.ids[j], self.ids[i], 2 * h.re)
            patch(Im, self.ids[j], self.ids[i], -2 * h.im)
        return Re.sym(), Im.sym(), B(bound)

    def stress_k0(self, v0_full):
        Vp = self.inj[:, 1 : self.N + 1] @ v0_full
        bound = self.sup(Vp) * 0.5
        T = self.mult(Vp)
        S0 = blank(self.dim)
        for k in range(1, self.K + 1):
            X, Y = self.fields[k]
            blk = (2 * (X.H @ (T @ Y)).re).sym()
            patch(S0, self.ids[k], self.ids[k], blk)
        return S0.sym(), bound


def loss(H, j):
    return (1 + (H.alpha * H.alpha) * (H.K**2) * rational(F(1, (2 * j - 3) * (2 * j + 1)))) * rational(
        F(1, (2 * j - 1) * (2 * j + 3))
    )


def pd_factor_rowsum(X, r_rowsum, margins=(2.0**-15, 2.0**-18, 2.0**-21, 2.0**-24, 2.0**-28, 2.0**-32)):
    n = len(X)
    check(n <= 1024 and np.all(np.isfinite(X)), "pd shape/finite")
    check(np.all(np.isfinite(r_rowsum)) and np.all(r_rowsum >= 0))
    r_rowsum = r_rowsum * (1.0 + 1.0e-9) + 1.0e-100
    for margin in margins:
        try:
            L = np.linalg.cholesky(X - margin * np.eye(n))
        except np.linalg.LinAlgError:
            continue
        res = X - L @ L.T
        res.flat[:: n + 1] -= margin
        ares = np.abs(res)
        err = float(np.max(r_rowsum + np.sum(np.maximum(ares, ares.T), axis=1)))
        # Bound each row of the Gram-product error before taking the maximum.
        A = np.abs(L)
        gram_bound = float(np.max(A @ np.sum(A, axis=0)))
        err += (4 * EPS * n) * gram_bound + EPS * float(np.max(np.sum(np.abs(X), axis=1)))
        err_u = err * 1.000001 + 1.0e-100
        if err_u < margin:
            return L, float(np.nextafter(margin - err_u, -np.inf))
    raise ArithmeticError("pd certification failed")


def pd_factor(A, margins=(2.0**-15, 2.0**-18, 2.0**-21, 2.0**-24, 2.0**-28, 2.0**-32)):
    X = A.c
    n = len(X)
    check(n <= 1024 and np.all(np.isfinite(X)), "pd shape/finite")
    r_sym = np.maximum(A.r, A.r.T)
    return pd_factor_rowsum(X, np.sum(r_sym, axis=1), margins=margins)


def pd(A):
    _, gamma = pd_factor(A)
    return gamma


def component(H, p, im):
    n = H.N
    if p == 0:
        return H.ids[0]
    return H.ids[p][(n - 1) * im : (n - 1) * (im + 1)]


def build_H_in(H, modes):
    """Build exact representation of the inner quadratic form I = ||u||^2 + sum eta_a |a_a|^2 on Forms H."""
    H_in = blank(H.dim)
    for k in range(H.K + 1):
        ix = H.ids[k]
        patch(H_in, ix, ix, H.g[k])
    for md in modes:
        p = int(md["k"])
        eta = F(md["eta"])
        check(-1 < eta < 0 and 0 <= p <= min(H.K, 3), "H_in mode spec")
        ix = H.ids[p]
        G = H.g[p]
        co = vec(md["coeff"])
        if p == 0:
            check(len(co.c) <= (H.d - 1) // 2, "H_in k0 deg")
            v = sparse(H.N, np.arange(1, 2 * len(co.c), 2), co)
            mom = G @ v
            patch(H_in, ix, ix, rational(eta) * outer(mom, mom))
        else:
            check(len(co.c) <= H.d - 4, "H_in kp deg")
            for ph in (0, 1):
                v = sparse(len(ix), ph * (H.N - 1) + np.arange(len(co.c)), co)
                mom = G @ v
                patch(H_in, ix, ix, rational(eta) * outer(mom, mom))
    return H_in


class Stage:
    """Outer absorbing stage at Reynolds number R (with r=0 form E and r=R pencil A)."""

    def __init__(self, H, R_val, prev, row):
        self.H = H
        self.R = R_val
        d = H.dim
        N = H.N
        b, s, w, u, v, j, l, Fij = row
        max_w = (H.d - 1) // 2
        max_uv = H.d - 4
        check(len(w) <= max_w and len(u) <= max_uv and len(v) <= max_uv and N >= 30 and H.K >= 6, "Stage deg")
        check(b > 2**14 and s > 0, "Stage b,s")
        self.b = b = scalar(b)
        self.s = s = scalar(s)
        self.delta = B(0.0)
        self.w = w = sparse(N, np.arange(1, 2 * len(w), 2), vec(w))
        self.m = {1: scalar(j), 2: scalar(l)}
        self.v = {}
        self.norm = {}
        self.Wp = H.inj[:, 1 : N + 1] @ w
        self.bound = {0: H.sup(B(np.eye(H.n)[:, 0]) - self.Wp), 1: B(0.0), 2: B(0.0)}
        T = H.mult(self.Wp)
        z = B(np.eye(d + 1)[d])
        ell = {5: z}
        self.A = {k: blank(d + 1) for k in (1, 3, 4, 5)}
        self.E = blank(d + 1)
        self.S = blank(d + 1)
        for k, ix in H.ids.items():
            if k < 0:
                continue
            G = H.g[k]
            D = H.proj[k]
            L = H.l[k]
            A = D - (s * 0.5) * G
            C = L.sym()
            if k:
                X, Y = H.fields[k]
                C = C - (2 * (X.H @ (T @ Y)).re).sym()
            P = G
            if k in (1, 2):
                i = 2 * k - 1
                co = vec(u if k == 1 else v)
                m = self.m[k]
                active = bool(np.any(co.c))
                check((active and prev is not None and m.c > 0) or (not active and m.c == 0), "active/m")
                if active:
                    rt, it, self.bound[k] = H.stress(k, co)
                    self.A[i] = rt * (R_val * m)
                    if k == 2:
                        self.A[i + 1] = it * (R_val * m)
                for ii in (0, 1):
                    a = sparse(len(ix), ii * (N - 1) + np.arange(len(co.c)), co)
                    self.v[i + ii] = a
                    h = G @ a
                    self.norm[i + ii] = a @ h
                    check(self.norm[i + ii].upper() < 1.0, "mode norm < 1")
                    if active:
                        ap = prev.v[i + ii]
                        cross = h @ ap
                        e = a @ h + cross * cross * (1 - prev.norm[i + ii]).reciprocal()
                        check((m * m - prev.b * prev.b * e).lower() > 0.0, "moment cap")
                        if i + ii != 2:
                            ell[i + ii] = scatter(h * m.reciprocal(), d + 1, ix)
                    A = A - outer(h, H.diff[k] @ a - s * 0.5 * h).sym()
                    C = C - outer(h, L.H @ a).sym()
                    if i + ii == 2:
                        A = A + PHASE * outer(h, h)
                    P = P - outer(h, h)
            patch(self.E, ix, ix, A)
            patch(self.A[5], ix, ix, A + R_val * C)
            patch(self.S, ix, ix, P * 0.5)
        gw = H.g[0] @ w
        ww = w @ gw
        hz = scatter(w - s * gw, d + 1, H.ids[0])
        goal = b - 2.0**-23
        shift = outer(z, hz).sym() + outer(z, z) * (s * 0.5 * (goal * goal - ww))
        self.E = self.E + shift
        self.A[5] = self.A[5] + shift
        self.S = (
            self.S + outer(z, scatter(gw, d + 1, H.ids[0])).sym() + outer(z, z) * (0.5 * (ww - b * b))
        )
        self.target = self.S + outer(z, z) * (0.5 * (b * b - goal * goal))
        self.prev = prev.S if prev is not None else None
        self.ell = ell
        for ij, terms in Fij.items():
            i, j_idx = map(int, ij)
            check(i in ell and j_idx in ell, "Fij keys")
            arr = np.zeros(d + 1)
            for k_code, t_vals in terms:
                if k_code == 99:
                    check(len(t_vals) == 1)
                    arr[d] = scalar(t_vals[0], scale_exp=30).c
                else:
                    ix = component(H, abs(k_code), int(k_code < 0))
                    check(len(t_vals) <= min(len(ix), 10) and abs(k_code) <= 4)
                    arr[ix[: len(t_vals)]] = vec(t_vals, scale_exp=30).c
            f = B(arr)
            self.A[i] = self.A[i] + outer(f, ell[j_idx]).sym()
            self.A[j_idx] = self.A[j_idx] - outer(f, ell[i]).sym()


def direct_entry(stage, H_in, radius):
    d = stage.H.dim
    target = blank(d + 1)
    block = H_in * 0.5
    target.c[:d, :d], target.r[:d, :d] = block.c, block.r
    value = rational(-radius * radius / 2)
    target.c[d, d], target.r[d, d] = value.c, value.r
    change = (stage.target - target) * stage.s
    stage.E = stage.E + change
    stage.A[5] = stage.A[5] + change
    stage.target = target


def reduce_form(Q, M, r, rho, c1, c2):
    """Exact horizontal and vertical tail deduction (with exact signed predecessor mass term)."""
    H = Q.H
    n = H.N
    k = H.K
    diff_sr = Q.s - rho
    c0_h = (diff_sr + r * Q.bound[0]) * 0.5 + Q.delta
    c0_v = (diff_sr.abs_upper_ball() + r * Q.bound[0]) * 0.5 + Q.delta
    c = c1 + c2
    check((H.alpha * H.alpha * (k + 1) ** 2 - c0_h - 2 * c).lower() > 0, "horiz tail")
    a = M.sym()
    a.r = a.r.copy()
    for i, t in [(k, c), (k - 1, c2)]:
        patch(a, H.ids[i], H.ids[i], -t * H.g[i])
    C = c0_v + 2 * c
    j = n + 1 - H.tail_shift
    tail = loss(H, n + 1)
    p = C * C * tail * loss(H, j) * (1 - C * tail).reciprocal()
    shell = np.where(np.r_[np.arange(1, n + 1), np.tile(np.arange(2, n + 1), 2 * k)] >= j)[0]
    minus = a[shell, shell] - p
    a.c[shell, shell] = minus.c
    a.r[shell, shell] = minus.r
    g = np.ones(H.dim + 1)
    g[-1] = 5.0
    return a * B(g[:, None] * g[None, :])


CORNERS = tuple(itertools.product((0, 1), repeat=3))
CUBIC_GRID = tuple(itertools.product(range(4), repeat=3))
TO_BERNSTEIN = np.array([[6, 0, 0, 0], [-5, 18, -9, 2], [2, -9, 18, -5], [0, 0, 0, 6]], dtype=object)
WEIGHTS = [
    [(i if a else 3 - i) * (j if b else 3 - j) * (k if c else 3 - k) for i, j, k in CUBIC_GRID]
    for a, b, c in CORNERS
]


def bernstein_positive(c,lo,hi,div,budget=5):
    """Certify this one trilinear interpolant on the part inside the unit ball."""
    if min(c.flat)>0 or sum(max(0,l,-h)**2 for l,h in zip(lo,hi))>div**2:
        return True
    if budget==0:
        return False
    for bits in CORNERS:
        if c[tuple(3*i for i in bits)]<=0 and sum((h if i else l)**2 for l,h,i in zip(lo,hi,bits))<=div**2:
            return False
    # de Casteljau at 1/2, multiplying by 8 on each axis.
    children=[c]
    for axis in range(3):
        pieces=[]
        for child in children:
            p,q,r,s=np.moveaxis(child,axis,0)
            m=p+3*q+3*r+s
            pieces.extend([np.stack((8*p,4*(p+q),2*(p+2*q+r),m),axis),
                           np.stack((m,2*(q+2*r+s),4*(r+s),8*s),axis)])
        children=pieces
    for child,bits in zip(children,CORNERS):
        l2=[l+h if i else 2*l for l,h,i in zip(lo,hi,bits)]
        h2=[2*h if i else l+h for l,h,i in zip(lo,hi,bits)]
        if not bernstein_positive(child,l2,h2,2*div,budget-1):
            return False
    return True


def check_moment_cover(lower_bounds):
    def visit(lo, hi, depth):
        div = 2**depth
        if sum(max(0, l, -h) ** 2 for l, h in zip(lo, hi)) > div**2:
            return 1
        corners = [tuple(F(h if b else l, div) for b, l, h in zip(bits, lo, hi)) for bits in CORNERS]
        if all(v in lower_bounds for v in corners):
            sites = np.array(
                [
                    [3 * l + i * (h - l) for l, h, i in zip(lo, hi, ijk)] + [3 * div]
                    for ijk in CUBIC_GRID
                ],
                dtype=object,
            )
            samples = np.zeros(64, dtype=object)
            for v, weights in zip(corners, WEIGHTS):
                values = np.sum((sites @ lower_bounds[v]) * sites, axis=1)
                samples += np.array(weights, dtype=object) * values
            check(all(type(v) is int for v in samples))
            coefficients = samples.reshape(4, 4, 4)
            for axis in range(3):
                coefficients = np.moveaxis(
                    np.tensordot(TO_BERNSTEIN, coefficients, axes=(1, axis)), 0, axis
                )
            if bernstein_positive(coefficients,lo,hi,div):
                return 1
        check(depth < 12, "bernstein depth exceeded")
        mid = [l + h for l, h in zip(lo, hi)]
        return sum(
            visit(
                [m if b else 2 * l for b, m, l in zip(bits, mid, lo)],
                [2 * h if b else m for b, m, h in zip(bits, mid, hi)],
                depth + 1,
            )
            for bits in CORNERS
        )

    return visit([0, -1, 0], [1, 1, 1], 0)


def solve_lower_blocked(L, RHS, bs=64):
    n = L.shape[0]
    Z = RHS.copy()
    for i in range(0, n, bs):
        i2 = min(n, i + bs)
        Z[i:i2] = np.linalg.solve(L[i:i2, i:i2], Z[i:i2])
        if i2 < n:
            Z[i2:] -= L[i2:, i:i2] @ Z[i:i2]
    return Z


def certify_nodes_on_tier(stage, prev, tier_nodes, bounds, mu=200.0):
    """Certify a subset of vertices on a single truncation tier, writing exact integer Y_int into `bounds`.
    Separating vertex certification from check_moment_cover ensures:
      - One global coordinate uniqueness check across all tiers
      - Sequential tier streaming with bounded memory
      - Each vertex certifies M_v(z) >= ell(z)^T Y_v ell(z) on the full infinite-dimensional Hilbert space V!
    """
    H = stage.H
    d = H.dim
    n = H.N
    k_max = H.K
    T4_rows = [stage.ell[1], stage.ell[3], stage.ell[4], stage.ell[5]]
    T4 = B(np.stack([v.c for v in T4_rows]), np.stack([v.r for v in T4_rows]))
    scale = np.ones(d + 1)
    scale[-1] = 5.0
    T4 = T4 * B(scale)
    T4H = T4.H
    mu_I4 = B(mu * np.eye(4))
    mu_TtT = (T4H @ T4) * B(mu)

    g2 = B(scale[:, None] * scale[None, :])
    A5_s = (stage.A[5].sym() * g2 + mu_TtT).sym()
    A1_s = (stage.A[1].sym() * g2).sym()
    A3_s = (stage.A[3].sym() * g2).sym()
    A4_s = (stage.A[4].sym() * g2).sym()
    Sp_s = (prev.S.sym() * g2).sym()
    G_s = (stage.target.sym() * g2).sym()

    def rowsums(M):
        r_sym = np.maximum(M.r, M.r.T)
        a_sym = np.abs(M.c)
        return M.c, np.sum(r_sym, axis=1), np.sum(a_sym, axis=1), np.sum(a_sym + r_sym, axis=1)

    A5_c, A5_rs, A5_as, _ = rowsums(A5_s)
    A1_c, A1_rs, A1_as, A1_ars = rowsums(A1_s)
    A3_c, A3_rs, A3_as, A3_ars = rowsums(A3_s)
    A4_c, A4_rs, A4_as, A4_ars = rowsums(A4_s)
    Sp_c, Sp_rs, Sp_as, Sp_ars = rowsums(Sp_s)
    G_c, G_rs, G_as, G_ars = rowsums(G_s)

    j_sh = n + 1 - H.tail_shift
    tail_val = loss(H, n + 1)
    loss_j = loss(H, j_sh)
    tail_prod = tail_val * loss_j
    shell = np.where(np.r_[np.arange(1, n + 1), np.tile(np.arange(2, n + 1), 2 * k_max)] >= j_sh)[0]
    ix_K = H.ids[k_max]
    ix_Km1 = H.ids[k_max - 1]
    gK_c, gK_rs, gK_as, gK_ars = rowsums(H.g[k_max].sym())
    gKm1_c, gKm1_rs, gKm1_as, gKm1_ars = rowsums(H.g[k_max - 1].sym())
    h_cap = H.alpha * H.alpha * (k_max + 1) ** 2
    R_bnd0 = B(stage.R) * stage.bound[0]
    R_m1_b1 = stage.R * stage.m[1] * stage.bound[1]
    R_m2_b2 = stage.R * stage.m[2] * stage.bound[2]

    eps_cs = 2.0**-34
    eps_cs_b = B(1.0 + eps_cs)
    inv_eps_fac = 1.0 + 1.0 / eps_cs
    pad_row = (d + 1) * 16.0 * PAD
    K_c = np.empty_like(A5_c)

    for pt_str, rho_str, shift_str in tier_nodes:
        t = tuple(F(s) for s in pt_str)
        rho = F(rho_str)
        sh_f = F(shift_str)
        check(len(t) == 3 and t[0] >= 0 and rho >= 0 and sh_f <= 0 and t not in bounds, "node spec")
        x, y, w = map(rational, t)
        for extra_rho in (0,F(1,128),F(1,32),F(1,8),F(1,2),1):
            try:
                r_b = rational(rho+extra_rho)
                extra = -rational(sh_f)
                s_v = stage.s - extra
                check(s_v.lower() > 0, "positive rate")

                # Include each missing neighbor once in the vertical estimate.
                diff_sr = s_v - r_b
                c0_h = (diff_sr + R_bnd0) * 0.5 + stage.delta
                c0_v = (diff_sr.abs_upper_ball() + R_bnd0) * 0.5 + stage.delta
                c1 = R_m1_b1 * x
                c2 = R_m2_b2 * exactroot(t[1] ** 2 + t[2] ** 2)
                c_tot = c1 + c2
                check((h_cap - c0_h - 2 * c_tot).lower() > 0, "horiz tail")
                C_val = c0_v + 2 * c_tot
                p_val = C_val * C_val * tail_prod * (1 - C_val * tail_val).reciprocal()

                xc, yc, wc, rc = float(x.c), float(y.c), float(w.c), float(r_b.c)
                ax, ay, aw, ar = abs(xc), abs(yc), abs(wc), abs(rc)
                np.copyto(K_c, A5_c)
                if xc != 0.0:
                    K_c += xc * A1_c
                if yc != 0.0:
                    K_c += yc * A3_c
                if wc != 0.0:
                    K_c += wc * A4_c
                if rc != 0.0:
                    K_c += rc * Sp_c
                ec = float(extra.c)
                if ec != 0.0:
                    K_c += ec * G_c
                K_rs = (
                    A5_rs
                    + ax * A1_rs
                    + float(x.r) * A1_ars
                    + ay * A3_rs
                    + float(y.r) * A3_ars
                    + aw * A4_rs
                    + float(w.r) * A4_ars
                    + ar * Sp_rs
                    + float(r_b.r) * Sp_ars
                    + abs(ec) * G_rs
                    + float(extra.r) * G_ars
                    + (12.0 * EPS) * (A5_as + ax * A1_as + ay * A3_as + aw * A4_as + ar * Sp_as + abs(ec) * G_as)
                ) * (1.0 + 16.0 * EPS) + pad_row

                ct_c, ct_r = float(c_tot.c), float(c_tot.r)
                c2_c, c2_r = float(c2.c), float(c2.r)
                K_c[np.ix_(ix_K, ix_K)] -= ct_c * gK_c
                K_rs[ix_K] += (ct_c * gK_rs + ct_r * gK_ars + (3.0 * EPS) * ct_c * gK_as) * (
                    1.0 + 8.0 * EPS
                ) + EPS * np.sum(np.abs(K_c[ix_K]), axis=1)
                K_c[np.ix_(ix_Km1, ix_Km1)] -= c2_c * gKm1_c
                K_rs[ix_Km1] += (c2_c * gKm1_rs + c2_r * gKm1_ars + (3.0 * EPS) * c2_c * gKm1_as) * (
                    1.0 + 8.0 * EPS
                ) + EPS * np.sum(np.abs(K_c[ix_Km1]), axis=1)

                p_c, p_r = float(p_val.c), float(p_val.r)
                K_c[shell, shell] -= p_c
                K_rs[shell] += (p_r + EPS * (np.abs(K_c[shell, shell]) + abs(p_c))) * (1.0 + 4.0 * EPS) + PAD

                L, gamma = pd_factor_rowsum(K_c, K_rs, margins=(2.0**-20, 2.0**-18, 2.0**-16, 2.0**-21))
                Z = solve_lower_blocked(L, T4H.c, bs=64)
                E_ball = T4H - B(L) @ B(Z)
                E_abs = np.abs(E_ball.c) + E_ball.r
                e_E_sq = float(np.sum(E_abs * E_abs)) * (1.0 + 1.0e-10) + 1.0e-100

                S_ball = B(Z).H @ B(Z)
                S_c = 0.5 * (S_ball.c + S_ball.c.T)
                W_cand = np.linalg.inv(S_c) * (1.0 / (1.0 + 4.0 * eps_cs))
                Y_cand = 0.5 * (W_cand + W_cand.T) - mu * np.eye(4)
                Y_int = np.array([[round(float(val) * Y_SCALE) for val in row] for row in Y_cand], dtype=object)
                for i in range(4):
                    for j_i in range(i + 1, 4):
                        Y_int[j_i, i] = Y_int[i, j_i]
                check(all(abs(v) < 2**53 for row in Y_int for v in row), "Y_int float64 exactness")

                W_ball = B(np.array(Y_int, dtype=float) * (2.0**-28)) + mu_I4
                pd_factor(W_ball, margins=(2.0**-10, 2.0**-15, 2.0**-20, 2.0**-25))
                pd_factor(
                    W_ball - eps_cs_b * (W_ball @ S_ball @ W_ball),
                    margins=(2.0**-24, 2.0**-28, 2.0**-32, 2.0**-36, 2.0**-40),
                )
                W_abs = np.abs(W_ball.c) + W_ball.r
                W_fro_u = float(np.sqrt(np.sum(W_abs * W_abs))) * (1.0 + 1.0e-10)
                check(inv_eps_fac * e_E_sq * W_fro_u < gamma, "Schur residual check failed")

                bounds[t] = Y_int

                break
            except ArithmeticError as fail:
                reason=str(fail)
        else:
            raise ArithmeticError((reason,t))



def close_tails_basin(H, R_val, matrix, harmonic, charge, delta_eff, factors=None):
    if factors is None:
        factors = [F(1)] * 5
    dmin, dh = min(factors), factors[-1]
    c0 = B(R_val * 0.5) + rational(delta_eff)
    global_charge = charge * rational(1 / dmin)
    tail_charge = charge * rational(1 / dh)
    if harmonic == 0:
        check(
            (H.alpha * H.alpha * (H.K + 1) ** 2 - c0 - tail_charge).lower() > 0, "basin k=0 horiz tail"
        )
        lowered = matrix.sym()
        lowered.r = lowered.r.copy()
        C = c0 + global_charge
    else:
        check(
            (H.alpha * H.alpha * (H.K + 1) ** 2 - c0 - 2 * tail_charge).lower() > 0, "basin horiz tail"
        )
        lowered = matrix.sym()
        lowered.r = lowered.r.copy()
        for k in range(H.K - harmonic + 1, H.K + 1):
            patch(lowered, H.ids[k], H.ids[k], -charge * H.g[k])
        C = c0 + 2 * global_charge
    first = H.N + 1 - H.tail_shift
    tail = loss(H, H.N + 1)
    cost = C * C * tail * loss(H, first) * (1 - C * tail).reciprocal()
    degrees = np.r_[np.arange(1, H.N + 1), np.tile(np.arange(2, H.N + 1), 2 * H.K)]
    shell = np.where(degrees >= first)[0]
    weights = np.concatenate([np.full(len(H.ids[k]), float(factors[min(k, 4)])) for k in range(H.K + 1)])
    diagonals = lowered[shell, shell] - cost * asrat(weights[shell])
    lowered.c[shell, shell] = diagonals.c
    lowered.r[shell, shell] = diagonals.r
    return lowered


def basin_identities_spec(modes, K, N, id_deg):
    m = len(modes)
    check(id_deg == 13 and 2 * id_deg <= N and K >= 6)
    n0 = 2 * id_deg
    nk = min(id_deg, N - 1)
    specs = []
    for a in range(m):
        pa = modes[a]["k"]
        if pa >= 1:
            for j in range(0, n0, 2):
                specs.append([(a, F(1), a, 1, 0, 0, j)])
    for a in range(m):
        pa = modes[a]["k"]
        ea = F(modes[a]["eta"])
        for b in range(a + 1, m):
            pb = modes[b]["k"]
            eb = F(modes[b]["eta"])
            if pa == 0 and pb == 0:
                for j in range(1, n0, 2):
                    specs.append([(a, F(1) / ea, b, 0, 0, 0, j), (b, F(-1) / eb, a, 0, 0, 0, j)])
            elif pa == 0 and pb >= 1:
                for j in range(nk):
                    specs.append(
                        [
                            (b, F(1) / eb, a, 0, pb, 0, j),
                            (a, F(-1) / ea, b, 0, pb, 0, j),
                            (a, F(-1) / ea, b, 1, pb, 1, j),
                        ]
                    )
            else:
                r = pb - pa
                if r == 0:
                    for j in range(1, n0, 2):
                        specs.append([(a, F(1) / ea, b, 0, 0, 0, j), (b, F(-1) / eb, a, 0, 0, 0, j)])
                    for j in range(0, n0, 2):
                        specs.append([(a, F(1) / ea, b, 1, 0, 0, j), (b, F(1) / eb, a, 1, 0, 0, j)])
                elif r <= K:
                    for j in range(nk):
                        specs.append(
                            [
                                (a, F(1) / ea, b, 0, r, 0, j),
                                (a, F(1) / ea, b, 1, r, 1, j),
                                (b, F(-1) / eb, a, 0, r, 0, j),
                                (b, F(1) / eb, a, 1, r, 1, j),
                            ]
                        )
                rs = pa + pb
                if rs <= K:
                    for j in range(nk):
                        specs.append(
                            [
                                (a, F(1) / ea, b, 0, rs, 0, j),
                                (a, F(1) / ea, b, 1, rs, 1, j),
                                (b, F(-1) / eb, a, 0, rs, 0, j),
                                (b, F(-1) / eb, a, 1, rs, 1, j),
                            ]
                        )
    return specs


def verify_basin(H, R_val, data):
    """Prove local decay at both endpoints with grouped cell-dependent equivariant stress identities."""
    modes = data["modes"]
    delta = F(data["delta"])
    radius = F(data["radius"])
    id_deg = int(data["id_deg"])
    check(
        radius > 0 and delta > 0 and [md["k"] for md in modes] == [0, 1, 1, 2, 2, 3, 3], "basin header"
    )
    mode_ks = [int(md["k"]) for md in modes]
    check(mode_ks == sorted(mode_ks) and all(0 <= k_m <= min(H.K, 3) for k_m in mode_ks), "mode k")
    m = len(modes)

    H_in = blank(H.dim)
    P_occ = blank(H.dim)
    B_Re = blank(H.dim)
    B_0 = blank(H.dim)
    for k in range(H.K + 1):
        ix = H.ids[k]
        patch(H_in, ix, ix, H.g[k])
        patch(B_Re, ix, ix, H.proj[k] + R_val * H.l[k].sym() - rational(delta) * H.g[k])
        patch(B_0, ix, ix, H.proj[k] - rational(delta) * H.g[k])

    moms = {}
    raw_stress = []
    sups = []
    etas = []
    ws = []
    for a, md in enumerate(modes):
        p = int(md["k"])
        eta = F(md["eta"])
        w_occ = F(md["w_occ"])
        check(-1 < eta < 0 and w_occ > 0, "mode eta/w_occ")
        etas.append(eta)
        ws.append(w_occ)
        ix = H.ids[p]
        G = H.g[p]
        if p == 0:
            co = vec(md["coeff"])
            check(len(co.c) <= (H.d - 1) // 2, "k0 deg")
            v = sparse(H.N, np.arange(1, 2 * len(co.c), 2), co)
            mom = G @ v
            moms[(a, 0)] = (ix, mom)
            patch(H_in, ix, ix, rational(eta) * outer(mom, mom))
            patch(P_occ, ix, ix, rational(w_occ) * outer(mom, mom))
            t0 = H.diff[0] @ v
            dB = rational(eta) * outer(mom, t0).sym()
            patch(B_Re, ix, ix, dB)
            patch(B_0, ix, ix, dB)
            S0, sup0 = H.stress_k0(v)
            raw_stress.append(S0)
            sups.append(sup0)
        else:
            co = vec(md["coeff"])
            check(len(co.c) <= H.d - 4 and p <= H.K, "kp deg")
            for ph in (0, 1):
                v = sparse(len(ix), ph * (H.N - 1) + np.arange(len(co.c)), co)
                mom = G @ v
                moms[(a, ph)] = (ix, mom)
                patch(H_in, ix, ix, rational(eta) * outer(mom, mom))
                patch(P_occ, ix, ix, rational(w_occ) * outer(mom, mom))
                tRe = H.diff[p] @ v + R_val * (H.l[p].H @ v)
                t0 = H.diff[p] @ v
                patch(B_Re, ix, ix, rational(eta) * outer(mom, tRe).sym())
                patch(B_0, ix, ix, rational(eta) * outer(mom, t0).sym())
            re_m, _, sup_p = H.stress(p, co)
            raw_stress.append(re_m[:-1, :-1])
            sups.append(sup_p)

    for k in range(min(H.K, 3) + 1):
        ix = H.ids[k]
        pd(H_in[np.ix_(ix, ix)] - P_occ[np.ix_(ix, ix)])

    pd(close_tails_basin(H, 0, B_0, 1, B(0.0), delta))
    pd(close_tails_basin(H, R_val, B_Re, 1, B(0.0), delta))

    specs = basin_identities_spec(modes, H.K, H.N, id_deg)
    thetas = data["thetas"]
    check(isinstance(thetas, list) and len(thetas) >= 1, "basin thetas")
    for th in thetas:
        check(len(th) == len(specs) and all(type(v) is int and abs(v) < 2**53 for v in th), "theta len/int")

    # Group cells by theta_idx to stream corrected stress matrices one group at a time (F7 memory hygiene)
    cells_by_g = {}
    low = F(0)
    cell_bounds = []
    for ci, cell in enumerate(data["cells"]):
        high = F(cell["high"])
        check(low < high <= 1, "cell ordering")
        g_idx = int(cell.get("theta_idx", 0))
        check(0 <= g_idx < len(thetas), "theta_idx range")
        cell_bounds.append((ci, low, high, g_idx, cell))
        cells_by_g.setdefault(g_idx, []).append((ci, low, high, cell))
        low = high
    check(low == 1, "occupation cover")

    n_checks = 0
    for g_idx, group_cells in cells_by_g.items():
        corr = [blank(H.dim) for _ in range(m)]
        for coeff_int, terms in zip(thetas[g_idx], specs):
            if coeff_int == 0:
                continue
            for target, sc_rat, mom_a, mom_ph, fk, fph, fj in terms:
                ix_m, mom_v = moms[(mom_a, mom_ph)]
                col_idx = H.ids[fk][fph * (H.N - 1) + fj] if fk >= 1 else H.ids[0][fj]
                val = mom_v * rational(sc_rat * F(coeff_int, ID_SCALE))
                patch(corr[target], ix_m, np.array([col_idx]), B(val.c[:, None], val.r[:, None]))
        stress_g = [(raw_stress[a] + corr[a].sym()).sym() for a in range(m)]
        del corr

        for _ci, lo_c, hi_c, cell in group_cells:
            alphas = [F(x) for x in cell["alpha"]]
            sigmas = [F(x) for x in cell["sigma"]]
            check(len(alphas) == m and len(sigmas) == m, "cell dims")
            check(all(a >= 0 for a in alphas) and all(s > 0 for s in sigmas), "cell signs")
            shares = [[F(d) for d in row] for row in cell["share"]]
            check(len(shares) == m and all(len(v) == 5 and min(v) > 0 for v in shares), "cell shares")
            for j in range(5):
                lhs = (
                    (F(R_val) * radius) ** 2
                    * hi_c
                    * sum((etas[a] * sigmas[a] * shares[a][j]) ** 2 / ws[a] for a in range(m))
                )
                check(lhs < 1, "harmonic budget")
            occupation = rational(lo_c) * H_in - P_occ
            for a in range(m):
                p = mode_ks[a]
                al = alphas[a]
                inv = rational(1 / sigmas[a])
                factors = shares[a]
                base = rational(al) * occupation
                base.r = base.r.copy()
                for k in range(H.K + 1):
                    ix = H.ids[k]
                    patch(base, ix, ix, rational(factors[min(k, 4)]) * B_Re[np.ix_(ix, ix)])
                for sign in (1, -1) if p == 0 else (1,):
                    test = base + sign * inv * stress_g[a]
                    pd(
                        close_tails_basin(
                            H, R_val, test, p, inv * sups[a], delta + al * lo_c / min(factors), factors
                        )
                    )
                    n_checks += 1
        del stress_g
    return n_checks


def verify_all(data):
    t0 = time.time()
    check(np.finfo(np.float64).eps == 2.0**-52)
    R = data['R']
    check(F(R)==F("527"), "dyadic endpoint")
    basin = data["basin"]
    # Verify the local basin separately.
    H_basin = Forms(41, 9, 17)
    n_in = verify_basin(H_basin, R, basin)
    del H_basin
    print(f"Local region {basin['radius']} ({n_in} stress inequalities) {time.time() - t0:.2f}s", file=sys.stderr, flush=True)

    # Build three truncations and stream stages through each.
    forms_tiers = [Forms(*spec) for spec in TIERS]
    chain = data["chain"]
    n_stages = len(chain)
    check(n_stages >= 4, "chain length")
    radius_f = F(basin["radius"])
    zero_b = B(0.0)
    count = 0
    tier_counts = [0, 0, 0]

    for idx, spec in enumerate(chain, 1):
        is_last = (idx == n_stages)
        prev_row = chain[idx - 2]["row"] if idx >= 2 else None
        # First two stages have no three-dimensional moment grid.
        if idx == 1:
            H_use = forms_tiers[2]
            st = Stage(H_use, R, None, spec["row"])
            pd(reduce_form(st, st.E, zero_b, zero_b, zero_b, zero_b))
            check(spec["row"][5:7] == [0, 0], "stage 1 zero moments")
            pd(reduce_form(st, st.A[5], B(R), zero_b, zero_b, zero_b))
            del st
        elif idx == 2:
            H_use = forms_tiers[2]
            st_prev = Stage(H_use, R, None, prev_row)
            st = Stage(H_use, R, st_prev, spec["row"])
            pd(reduce_form(st, st.E, zero_b, zero_b, zero_b, zero_b))
            check(spec["row"][6] == 0 and len(spec["rhos"]) == 2, "stage 2 spec")
            for x, rho in zip((0, 1), spec["rhos"]):
                check(F(rho) >= 0)
                rb = rational(F(rho))
                mat = st.A[5] + st.A[1] * x + st_prev.S * rb
                charge = R * st.m[1] * st.bound[1] * x
                pd(reduce_form(st, mat, B(R), rb, charge, zero_b))
            del st, st_prev
        else:
            # 3D stage (absorbing for idx < n_stages, direct_entry for idx == n_stages):
            # Stream one tier at a time, certify vertices into common `bounds`, check cover ONCE!
            # Group nodes by tier tag (default 0 if 3-tuple, else 4th element in {0, 1, 2})
            by_tier = {0: [], 1: [], 2: []}
            for nd in spec["nodes"]:
                if len(nd) == 4:
                    pt_s, rho_s, sh_s, t_id = nd
                    check(t_id in (0, 1, 2), "tier id")
                else:
                    pt_s, rho_s, sh_s = nd
                    t_id = 0
                by_tier[t_id].append((pt_s, rho_s, sh_s))

            bounds = {}
            diff_checked = False
            for t_id in (0, 1, 2):
                tnodes = by_tier[t_id]
                if not tnodes and (diff_checked or t_id < 2):
                    continue
                H_t = forms_tiers[t_id]
                # The earlier stage only enters via its moments and radius.
                st_prev_light = _stage_prev_summary(H_t, chain[idx - 3]["row"]) if idx >= 3 else None
                st_prev = Stage(H_t, R, st_prev_light, prev_row)
                st = Stage(H_t, R, st_prev, spec["row"])
                if is_last:
                    H_in_t = build_H_in(H_t, basin["modes"])
                    direct_entry(st, H_in_t, radius_f)
                    del H_in_t
                if not diff_checked:
                    pd(reduce_form(st, st.E, zero_b, zero_b, zero_b, zero_b))
                    diff_checked = True
                if tnodes:
                    certify_nodes_on_tier(st,st_prev,tnodes,bounds)

                    tier_counts[t_id] += len(tnodes)
                del st, st_prev, st_prev_light
            check(diff_checked, "diffusion check missing")
            leaves = check_moment_cover(bounds)
            count += len(bounds)
            print(
                f"Stage {idx} ({'direct_entry' if is_last else 'absorb'}): {len(bounds)} nodes, {leaves} leaves, tiers={[len(by_tier[k]) for k in (0,1,2)]} ({time.time() - t0:.2f}s)",
                file=sys.stderr,
                flush=True,
            )
            del bounds
        print(f"Stage {idx} verified ({time.time() - t0:.2f}s)", file=sys.stderr, flush=True)
    print(f"Total {count} nodes verified (tiers={tier_counts}) in {time.time() - t0:.2f}s", file=sys.stderr, flush=True)
    return R


class _PrevSummary:
    """Lightweight container holding only (b, v, norm, S=None) of stage j-2 needed when instantiating stage j-1."""

    def __init__(self, H, row):
        b, _s, _w, u, v, _j, _l, _Fij = row
        self.b = scalar(b)
        self.v = {}
        self.norm = {}
        self.S = None
        N = H.N
        for k in (1, 2):
            i = 2 * k - 1
            co = vec(u if k == 1 else v)
            ix = H.ids[k]
            G = H.g[k]
            for ii in (0, 1):
                a = sparse(len(ix), ii * (N - 1) + np.arange(len(co.c)), co)
                self.v[i + ii] = a
                self.norm[i + ii] = a @ (G @ a)


def _stage_prev_summary(H, row):
    return _PrevSummary(H, row)


PAYLOAD = """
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
lFCaEgNZziKWP7qzkUhGN8ogho5HsxeBdWN7sy7UF/kwiHc1nQcKJQ5kEwqj4ZHKp+HanAqRXWNQUbCz3Mjl3uPZjddSFRNXNcr6
NFqko4DWawD6H1FhAnEHxCZNh+OHS21WnXYP+g/U/OoIJTyEmjUv3M+qI8BVWfMfIY9ybZw1FvzZvXe5hT03gv/iso8zQC4tEJOX
DPs83B/WQ6hjhb0nlRfk4OkC1IGrTuRy7wCQPZNIkQnbsJaIDMwnLMC76z+12t+QitxFA5FuzkdBkhB9bvZ6jbR+2zfqJL81lMq/
byeLmG80bHwbw8Kmes8wOrBgx2dJydQehiyy3zP7FcBHu8tOOB0D+6F+E1oV5biCdXXsZNLMoXOyROavmNfwLWolyO8c8OxcK5vL
vLb34DsMq22odp0ce5cpqlM6vGGkqu/gSGuzMkvwFOGrCGRU/tfxZ9qM2argbZRguZuWdd20QH1Hr8jWVehxYxmaA5GtxDICsF/2
x9Jv/CMOcr+MNX0ohC7PMxJ/31dJ6EWDzMsDRcyD7+toGFo2r9TnPKNr2rp4bwuRY3fSuvSiXLfg2Yi/lBnoRwv1ou8SnYPJqU91
cQuVv/Zhc9xPGIfn+AuEsey7FhiV6v9/yjJa631ztb9rPDm4iDAHu0PDbUamY7JCrGXkMJbEbQBKtGeh7bx+RY5L2rLK4qPbP+Px
jzIW1nWf/ZnIFLqVRUeVpviMIRy7T+3O3fy6KixAAd98NTgfvBBd+Zg75k7ptiTN68+W4KgYnfd8Hicl+gt8MOekt1d133BUclPd
IhYsDk70STsow44OTaP52DhFqb1L7vyWnVxFiJ+aXBec60Sq7eLN9nSpy3yJAOsgvybTgRSa9ZWzPQt6WflOGVFbAuB1x8Po91C0
ApMrN0xg0kvhb0tb+u0V7Laonrh+mxc2Bh01tv4eRlQIKKN6rLlRYkHy+3+IanuoAzHZnH++42CaRThpJoHAn/4od9jTnceU4eLq
jOZalKo6H2a1kRK5EatFKo5rzbY4GVKwK9nFV9q6V3t+NRFyh3jPUAxn3VYbLqDJCEHLGAQU3CLZ+fja2hayizE7x8QzKcMGCjAn
951Ie9R2Hln21Sa+zbLr7aD/EftlWG7qbZfzc/1d2AcTVJB5N+aNeTLPlJA1VOrdkdvloVVPykwrqCLtCIs6Z7oNrlfN4TM5Oytw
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
"""

if __name__ == "__main__":
    data = json.loads(lzma.decompress(base64.b64decode(PAYLOAD)))
    result = verify_all(data)
    print(json.dumps({"interval": ["0", str(1/F(result))]}))
