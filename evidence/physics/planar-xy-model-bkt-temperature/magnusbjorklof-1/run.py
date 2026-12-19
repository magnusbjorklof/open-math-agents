# SPDX-License-Identifier: Apache-2.0
"""Enclose the square-lattice XY transition temperature.

Modified by magnusbjorklof with Codex in December 2026.
Adapted from detochenko #314618, which retuned treybeathard-jpg
#302858. New C6 bootstrap, interval-conditioned source bounds,
cyclic diagonal reuse, batched absolute row sums, trial search
parameters and target. Earlier credits and proofs in README.md.
"""
import os

for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import gc
import json
import math
import sys
from fractions import Fraction as F
from functools import cache

import numpy as np

Q = 8
UNIT = F(1000001, 1000000)


def require(cond, msg="certificate inequality failed"):
    if not cond:
        raise ArithmeticError(msg)


# ---------------------------------------------------------------------------
# Lower bound on T_c: exact rational three-leaf criterion (pure Fractions).
# Adapted from rongou-1 (#297655, Apache-2.0).
# ---------------------------------------------------------------------------
def temperature_lower():
    beta = F("2.496980630589802826")
    left = F("0.8518329193402768706427")
    right = F("0.8518329193402768706428")
    k_trunc = 15
    grid = 10**50

    @cache
    def bessel(t, n):
        require(0 < t < 2 and n >= 0, "bessel domain")
        half = t / 2
        term = half**n / math.factorial(n)
        total = term
        for j in range(1, 26):
            term *= half**2 / (j * (n + j))
            total += term
        rho = half**2 / (26 * (26 + n))
        require(rho < 1, "bessel ratio")
        high = total + term * rho / (1 - rho)
        return F(int(total * grid), grid), F(int(high * grid) + 1, grid)

    def table(x, y, end):
        w = [bessel(x, i)[end] for i in range(k_trunc + 2)]
        u = [bessel(y, i)[end] ** 2 for i in range(k_trunc + 2)]
        tail = F(324, math.factorial(k_trunc) ** 4) if end else F(0)

        def star(a, b):
            return tail + sum(
                u[abs(k - a)] * w[abs(k - b)] * w[abs(k)]
                for k in range(-k_trunc, k_trunc + 1)
            )

        return star(0, 0), star(1, 0), star(0, 1)

    require(F("0.85") < left < right < F("0.86"), "lower x range")
    require(F("1.64") < beta - right < beta - left < F("1.65"), "lower y range")
    for x, i, j in ((left, 1, 2), (right, 2, 1)):
        lo = table(x, beta - x, 0)
        hi = table(x, beta - x, 1)
        require(lo[i] - hi[j] > F(1, 10**23), "three-leaf sign change")

    lo = table(left, beta - right, 0)
    hi = table(right, beta - left, 1)
    require(2 * min(lo[1:]) - hi[0] > F(1, 10**18), "three-leaf half threshold")
    return F(1, 1) / beta


# ---------------------------------------------------------------------------
# Upper bound on T_c: diagonal mod-8 strip transfer certification at B = 1091/1000.
# Builds on nikcron-1 (#270384, Apache-2.0) with Kraus-factorized two-substep
# Loewner Gram enclosure, exact positive C_7/C_6 seed, exact positive prefix,
# one-line spectral cap contraction, streaming history, and untrusted FFT sweeps.
# ---------------------------------------------------------------------------
def fac(n):
    return math.factorial(n)


def up(x):
    return F(int(x * 2**60) + 1, 2**60)


def root(x):
    require(x >= 0, "negative radicand")
    return F(math.isqrt(int(x * 2**120)) + 1, 2**60)


def compute_constants(d_edges, beta, tilt):
    def log_bounds(r):
        x = r - 1
        require(0 < x < 1, "log series domain")
        lo = hi = F(0)
        for k in range(1, 22):
            term = (-1) ** (k - 1) * x**k / k
            if k % 2:
                hi = lo + term
            else:
                lo = hi + term
        return lo, hi

    def atan_bounds(x, terms):
        lo = hi = F(0)
        for k in range(terms):
            term = (-1) ** k * x ** (2 * k + 1) / (2 * k + 1)
            if k % 2 == 0:
                hi = lo + term
            else:
                lo = hi + term
        return lo, hi

    _, a1_hi = atan_bounds(F(1, 5), 14)
    a2_lo, _ = atan_bounds(F(1, 239), 6)
    pi_hi = 4 * (4 * a1_hi - a2_lo)
    log_lo, _ = log_bounds(tilt)
    require(log_lo > 0 and pi_hi > 0, "positive log/pi")

    x_e = d_edges * log_lo**2 / pi_hi
    require(0 < x_e < 1, "x_e out of (0,1)")
    e_lo = sum(x_e**k / fac(k) for k in range(15))
    e_bound = F(int(e_lo * 10**8), 10**8)
    require(0 < e_bound < e_lo, "E enclosure")

    cosh_m1 = (tilt + 1 / tilt) / 2 - 1
    x_h = d_edges * beta * cosh_m1
    require(0 < x_h < 1, "x_h out of (0,1)")
    h_hi = sum(x_h**k / fac(k) for k in range(18)) + 2 * x_h**18 / fac(18)
    h_bound = F(int(h_hi * 10**8) + 1, 10**8)
    require(h_bound > h_hi, "H enclosure")
    return e_bound, h_bound


def temperature_upper():
    require(np.finfo(np.float64).eps == 2.0**-52, "binary64 eps required")
    require(Q == 8, "Q=8 required")

    K = 160
    beta = F(10910, 10000)
    tilt = F(10143, 10000)
    c_scale = F(6990, 10000)
    s_steps = 55
    w_early = 54
    w_a = 46
    w_u = 42
    r_final = 184
    strength = 0.000253
    n_f_final = 9

    d_edges = 2 * K + 1
    e_bound, h_bound = compute_constants(d_edges, beta, tilt)

    i_og, j_og = np.ogrid[:Q, :Q]
    circ = (j_og - i_og) % Q
    plus = (i_og + j_og) % Q
    minus = (i_og - j_og) % Q
    rev = (j_og - i_og) % Q

    def coefficients(z):
        require(z > 0, "tilt positive")
        lo = [F(0)] * Q
        hi = [F(0)] * Q
        for n in range(-30, 31):
            a = abs(n)
            s_val = sum((beta / 2) ** (a + 2 * j) / (fac(j) * fac(a + j)) for j in range(24))
            rem = 2 * (beta / 2) ** (a + 48) / (fac(24) * fac(a + 24))
            t_pow = z**n
            lo[n % Q] += s_val * t_pow
            hi[n % Q] += (s_val + rem) * t_pow
        tail = 8 * (beta * max(z, 1 / z) / 2) ** 31 / fac(31)
        out = np.empty(Q, dtype=np.float64)
        for d in range(Q):
            l_val = c_scale * lo[d]
            u_val = c_scale * (hi[d] + tail)
            val = float((l_val + u_val) / 2)
            require(math.isfinite(val) and 1e-3 < val < 1.0, "weight range")
            v_f = F(val)
            require(
                v_f * (1 - F(1, 2**51)) <= l_val and u_val <= v_f * (1 + F(1, 2**51)),
                "weight rational enclosure",
            )
            out[d] = val
        return out

    w0 = coefficients(F(1))
    wt = coefficients(tilt)

    def check_train(tr, max_entry=1e15, nonneg=False, max_bond=2048):
        require(len(tr) == K, "train length")
        prev = 1
        for g in tr:
            require(
                isinstance(g, np.ndarray) and g.ndim == 3 and g.dtype == np.float64,
                "core type/ndim",
            )
            require(
                g.shape[0] == Q and g.shape[1] == prev and 0 < g.shape[2] <= max_bond,
                "core bond shape",
            )
            require(np.isfinite(g).all(), "non-finite core")
            if nonneg:
                require(g.min() >= 0.0 and g.max() < max_entry, "nonneg core range")
            else:
                require(np.abs(g).max() < max_entry, "core entry range")
            prev = g.shape[2]
        require(prev == 1, "trailing bond != 1")

    def check_weights(w):
        require(
            isinstance(w, np.ndarray) and w.shape == (Q,) and w.dtype == np.float64,
            "weight shape/dtype",
        )
        require(np.isfinite(w).all() and (w > 1e-3).all() and (w < 1.0).all(), "weight range")

    def product(x):
        arr = np.asarray(x, dtype=np.float64)
        require(arr.shape == (Q,) and np.isfinite(arr).all(), "product vector")
        return [arr[:, None, None].copy() for _ in range(K)]

    def reverse(v):
        return [g.transpose(0, 2, 1) for g in v[::-1]]

    def flip(v):
        return [g[-np.arange(Q) % Q] for g in v]

    def plain(v):
        return [np.ones((1, 1, 1), dtype=np.float64), *v, np.ones((1, 1, 1), dtype=np.float64)]

    def combined_plain(a, b, coeff):
        out = [np.concatenate((a[0], coeff * b[0]), axis=2)]
        for x, y in zip(a[1:-1], b[1:-1], strict=True):
            z = np.zeros((x.shape[0], x.shape[1] + y.shape[1], x.shape[2] + y.shape[2]), dtype=np.float64)
            z[:, : x.shape[1], : x.shape[2]] = x
            z[:, x.shape[1] :, x.shape[2] :] = y
            out.append(z)
        out.append(np.concatenate((a[-1], b[-1]), axis=1))
        return out

    def symmetrize(v):
        check_train(v)
        u = combined_plain(plain(v), plain(flip(v)), 1.0)
        u1_orig = u[0] @ u[1]
        u1_half = u1_orig * 0.5
        require(
            np.isfinite(u1_half).all() and np.array_equal(u1_half * 2.0, u1_orig),
            "exact halving in symmetrize failed",
        )
        u[1] = u1_half
        u[-2] = u[-2] @ u[-1]
        out = u[1:-1]
        check_train(out)
        return out

    def image(v, w):
        out = []
        for g in v:
            r, c = g.shape[1], g.shape[2]
            t = np.empty((Q, Q, r, Q, c), dtype=np.float64)
            for z in range(Q):
                t[z] = (w[plus[z]] * w)[None, None, :, None] * g[minus[:, plus[z]]].transpose(0, 2, 1, 3)
            out.append(t.reshape(Q, Q * r, Q * c))
        out[0] = (w @ out[0].reshape(Q, Q, -1))[:, None, :]
        out[-1] = out[-1].reshape(Q, -1, Q).sum(2)[:, :, None]
        return reverse(out)

    # ---- Proof-bearing verification routines ----
    def gram_plain(cores, side=1):
        require(side in (-1, 1) and len(cores) == K + 2, "gram_plain args")
        x = np.ones((1, 1), dtype=np.float64)
        for idx, c in enumerate(cores):
            require(
                isinstance(c, np.ndarray)
                and c.ndim == 3
                and c.dtype == np.float64
                and np.isfinite(c).all(),
                "gram_plain core",
            )
            q_dim, m, n = c.shape
            require(q_dim == (1 if idx in (0, K + 1) else Q), "gram_plain physical dim")
            require(0 < m <= 2400 and 0 < n <= 2400 and x.shape == (m, m), "gram_plain shape")
            require(np.abs(c).max() < 1e15 and np.abs(x).max() < 1e100, "gram_plain range")
            v = np.abs(c)
            r = (v.transpose(0, 2, 1) @ (np.abs(x) @ v.sum(2)[..., None])).sum(0)[:, 0]
            require(np.isfinite(r).all() and (r >= 0.0).all(), "gram_plain row sum")
            x = (c.transpose(0, 2, 1) @ x @ c).sum(0)
            x = (x + x.T) * 0.5
            x.flat[:: n + 1] += side * ((m + 32) * 2.0**-51 * r + 1e-135)
            require(np.isfinite(x).all() and np.abs(x).max() < 1e100, "gram_plain x range")
        require(x.shape == (1, 1) and np.isfinite(x.item()), "gram_plain terminal")
        val = F(float(x.item()))
        if side == 1:
            require(val >= 0, "gram_plain negative upper")
        return val

    def norm(v):
        check_train(v)
        return root(gram_plain(plain(v), side=1))

    def distance(a, b):
        check_train(a)
        check_train(b)
        return root(gram_plain(combined_plain(plain(a), plain(b), -1.0), side=1))

    def scalar(a, b):
        check_train(a)
        check_train(b)
        p_lo = gram_plain(combined_plain(plain(a), plain(b), 1.0), side=-1)
        p_hi = gram_plain(combined_plain(plain(a), plain(b), 1.0), side=1)
        m_lo = gram_plain(combined_plain(plain(a), plain(b), -1.0), side=-1)
        m_hi = gram_plain(combined_plain(plain(a), plain(b), -1.0), side=1)
        return (p_lo - m_hi) / 4, (p_hi - m_lo) / 4

    def gram_fast(v_tr, w, extras=(), side=1):
        """Two-substep Kraus-factorized Loewner enclosure for ||T_w v + sum_k c_k u_k||_2^2."""
        require(side in (-1, 1), "gram_fast side")
        check_train(v_tr)
        check_weights(w)
        for u_tr, coeff in extras:
            check_train(u_tr)
            c_val = float(coeff)
            require(math.isfinite(c_val) and abs(c_val) < 1e15, "extra coeff range")
        init_row = np.concatenate(
            [np.ones(Q, dtype=np.float64)] + [np.array([float(c)], dtype=np.float64) for _, c in extras]
        )[None, :]
        n0 = init_row.shape[1]
        require(0 < n0 <= 2400, "init dim")
        v0 = np.abs(init_row)
        require(np.isfinite(v0).all() and v0.max() < 1e15, "init range")
        r0 = (v0.T @ (v0.sum(1)[:, None]))[:, 0]
        require(np.isfinite(r0).all() and (r0 >= 0.0).all(), "r0 invalid")
        x_mat = init_row.T @ init_row
        x_mat = (x_mat + x_mat.T) * 0.5
        x_mat.flat[:: n0 + 1] += side * (33 * 2.0**-51 * r0 + 1e-135)
        require(np.isfinite(x_mat).all() and np.abs(x_mat).max() < 1e100, "X0 range")

        n_ext = len(extras)
        q_idx = np.arange(Q)
        for site in range(K):
            g = v_tr[K - 1 - site]
            r_in, r_out = g.shape[2], g.shape[1]
            n0_in, n0_out = Q * r_in, Q * r_out
            require(0 < n0_in <= 2048 and 0 < n0_out <= 2048, "n0 bounds")
            us = [u[site] for u, _ in extras]
            ext_in = [u.shape[1] for u in us]
            ext_out = [u.shape[2] for u in us]
            offs_in = [0, n0_in]
            for d in ext_in:
                offs_in.append(offs_in[-1] + d)
            offs_out_a = [0, n0_in]
            for d in ext_out:
                offs_out_a.append(offs_out_a[-1] + d)
            n_in = offs_in[-1]
            na = offs_out_a[-1]
            nb = n0_out + sum(ext_out)
            require(0 < n_in <= 2400 and 0 < na <= 2400 and 0 < nb <= 2400, "block dims")
            require(
                x_mat.shape == (n_in, n_in)
                and np.isfinite(x_mat).all()
                and np.abs(x_mat).max() < 1e100,
                "X invariant",
            )

            # Substep A: M = sum_z D(z)^T X D(z)
            m_mat = np.zeros((na, na), dtype=np.float64)
            abs_x = np.abs(x_mat)
            r_a = np.zeros(na, dtype=np.float64)
            x00 = x_mat[:n0_in, :n0_in].reshape(Q, r_in, Q, r_in)
            xw00 = x00 * w[:, None, None, None] * w[None, None, :, None]
            # A simultaneous cyclic shift preserves the index difference.
            # Sum each of the Q diagonals once and reuse it across the orbit.
            blocks = xw00.transpose(0, 2, 1, 3)
            diag = blocks[q_idx[:, None], plus].sum(axis=0)
            m00 = diag[circ].transpose(0, 2, 1, 3)
            m00 *= w[:, None, None, None] * w[None, None, :, None]
            m_mat[:n0_in, :n0_in] = m00.reshape(n0_in, n0_in)

            abs_us = [np.abs(u) for u in us]
            weights = w[plus] * w[None, :]
            v_all = np.empty((Q, n_in), dtype=np.float64)
            v_all[:, :n0_in] = np.repeat(weights, r_in, axis=1)
            for k in range(n_ext):
                v_all[:, offs_in[k + 1] : offs_in[k + 2]] = abs_us[k].sum(2)
            xv_all = v_all @ abs_x.T
            for z in range(Q):
                w_z = weights[z]
                xv = xv_all[z]
                xv0 = xv[:n0_in].reshape(Q, r_in) * w_z[:, None]
                r_a[:n0_in] += np.roll(xv0, z, axis=0).reshape(n0_in)
                for k in range(n_ext):
                    r_a[offs_out_a[k + 1] : offs_out_a[k + 2]] += (
                        abs_us[k][z].T @ xv[offs_in[k + 1] : offs_in[k + 2]]
                    )

            for k in range(n_ext):
                x0k = x_mat[:n0_in, offs_in[k + 1] : offs_in[k + 2]].reshape(Q, r_in, ext_in[k])
                xw0k = x0k * w[:, None, None]
                m0k = np.zeros((Q, r_in, ext_out[k]), dtype=np.float64)
                uk = us[k]
                for z in range(Q):
                    m0k += np.roll(xw0k, z, axis=0) @ uk[z]
                m0k = (m0k * w[:, None, None]).reshape(n0_in, ext_out[k])
                m_mat[:n0_in, offs_out_a[k + 1] : offs_out_a[k + 2]] = m0k
                m_mat[offs_out_a[k + 1] : offs_out_a[k + 2], :n0_in] = m0k.T

            for k in range(n_ext):
                uk = us[k]
                for l in range(k, n_ext):
                    ul = us[l]
                    xkl = x_mat[offs_in[k + 1] : offs_in[k + 2], offs_in[l + 1] : offs_in[l + 2]]
                    mkl = (uk.transpose(0, 2, 1) @ xkl @ ul).sum(0)
                    m_mat[offs_out_a[k + 1] : offs_out_a[k + 2], offs_out_a[l + 1] : offs_out_a[l + 2]] = mkl
                    if l != k:
                        m_mat[offs_out_a[l + 1] : offs_out_a[l + 2], offs_out_a[k + 1] : offs_out_a[k + 2]] = mkl.T

            require(np.isfinite(r_a).all() and (r_a >= 0.0).all(), "r_A invalid")
            m_mat = (m_mat + m_mat.T) * 0.5
            m_small = max(ext_in, default=0) + Q
            m_mat.flat[:: na + 1] += side * ((m_small + 32) * 2.0**-51 * r_a + 1e-135)
            require(np.isfinite(m_mat).all() and np.abs(m_mat).max() < 1e100, "M range")

            # Substep B: Y = B_diag^T M B_diag (exact dyadic B_mat, zero weight error)
            b_mat = g[circ].transpose(0, 3, 1, 2).reshape(n0_in, n0_out)
            abs_b = np.abs(b_mat)
            abs_m = np.abs(m_mat)
            b1 = np.ones(na, dtype=np.float64)
            b1[:n0_in] = abs_b.sum(1)
            mb1 = abs_m @ b1
            r_b = np.empty(nb, dtype=np.float64)
            r_b[:n0_out] = abs_b.T @ mb1[:n0_in]
            r_b[n0_out:] = mb1[n0_in:]
            require(np.isfinite(r_b).all() and (r_b >= 0.0).all(), "r_B invalid")

            y_mat = np.empty((nb, nb), dtype=np.float64)
            y_mat[:n0_out, :n0_out] = b_mat.T @ m_mat[:n0_in, :n0_in] @ b_mat
            if nb > n0_out:
                y0e = b_mat.T @ m_mat[:n0_in, n0_in:]
                y_mat[:n0_out, n0_out:] = y0e
                y_mat[n0_out:, :n0_out] = y0e.T
                y_mat[n0_out:, n0_out:] = m_mat[n0_in:, n0_in:]
            y_mat = (y_mat + y_mat.T) * 0.5
            y_mat.flat[:: nb + 1] += side * ((n0_in + 32) * 2.0**-52 * r_b + 1e-135)
            require(np.isfinite(y_mat).all() and np.abs(y_mat).max() < 1e100, "Y range")
            x_mat = y_mat

        end_col = np.concatenate([w] + [np.ones(1, dtype=np.float64) for _ in extras])[:, None]
        m_end = end_col.shape[0]
        require(
            x_mat.shape == (m_end, m_end)
            and np.isfinite(x_mat).all()
            and np.abs(x_mat).max() < 1e100,
            "terminal X invariant",
        )
        ve = np.abs(end_col)
        re = (ve.T @ (np.abs(x_mat) @ ve)).item()
        require(math.isfinite(re) and re >= 0.0, "re invalid")
        val = (end_col.T @ x_mat @ end_col).item() + side * ((m_end + 32) * 2.0**-51 * re + 1e-135)
        require(math.isfinite(val), "terminal scalar non-finite")
        out_val = F(float(val))
        if side == 1:
            require(out_val >= 0, "negative upper gram_fast")
        return out_val

    def defect_t(v, w, u, factor):
        return root(gram_fast(v, w, extras=((u, -float(factor)),), side=1))

    def from_left_blas(a, left, w):
        h, j = left.shape[1], a.shape[2]
        m = (left[:, None] @ a[None, :]).reshape(Q, Q, h, j)
        n = m[np.arange(Q)[None, :], rev].sum(1)
        return (w[plus] * w[None, :])[:, :, None, None] * n[plus]

    def pos_ip_t(xs, ys, w, sign):
        """Positive enclosure of <xs, T_w ys> with directed per-site padding and exact Fraction sum."""
        require(sign in (-1, 1), "pos_ip_t sign")
        check_train(xs, max_entry=1e10, nonneg=True, max_bond=64)
        check_train(ys, max_entry=1e10, nonneg=True, max_bond=64)
        check_weights(w)
        rev_xs = reverse(xs)
        left = w[:, None, None].copy()
        for jj in range(K):
            a = from_left_blas(ys[jj], left, w)
            left = np.maximum(
                0.0,
                (rev_xs[jj].transpose(0, 2, 1)[:, None] @ a).sum(0) * (1.0 + sign * 1e-11)
                + sign * 1e-150,
            )
            require(
                np.isfinite(left).all() and left.min() >= 0.0 and left.max() < 1e100,
                "pos_ip_t range",
            )
            require(max(left.shape) <= 64, "pos_ip_t dim")
        require(left.shape == (Q, 1, 1), "pos_ip_t terminal shape")
        return sum(F(float(x)) for x in left.ravel())

    def pos_ip_tt(xs, ys, w, sign):
        """Positive enclosure of <T_w xs, T_w ys> via Kraus-factorized 512x512 steps."""
        require(sign in (-1, 1), "pos_ip_tt sign")
        check_train(xs, max_entry=1e10, nonneg=True, max_bond=64)
        check_train(ys, max_entry=1e10, nonneg=True, max_bond=64)
        check_weights(w)
        x_mat = np.ones((Q, Q), dtype=np.float64)
        for s in range(K):
            ga = xs[K - 1 - s]
            gu = ys[K - 1 - s]
            ra_in, ra_out = ga.shape[2], ga.shape[1]
            ru_in, ru_out = gu.shape[2], gu.shape[1]
            require(
                x_mat.shape == (Q * ra_in, Q * ru_in) and max(x_mat.shape) <= 512,
                "pos_ip_tt X shape",
            )
            x4 = x_mat.reshape(Q, ra_in, Q, ru_in)
            xw = x4 * w[:, None, None, None] * w[None, None, :, None]
            m4 = np.zeros_like(x4)
            for z in range(Q):
                m4 += np.roll(xw, (z, z), axis=(0, 2))
            m4 *= w[:, None, None, None] * w[None, None, :, None]
            m_mat = np.maximum(
                0.0, m4.reshape(Q * ra_in, Q * ru_in) * (1.0 + sign * 1e-11) + sign * 1e-150
            )
            require(
                np.isfinite(m_mat).all() and m_mat.min() >= 0.0 and m_mat.max() < 1e100,
                "pos_ip_tt M range",
            )
            ba = ga[circ].transpose(0, 3, 1, 2).reshape(Q * ra_in, Q * ra_out)
            bu = gu[circ].transpose(0, 3, 1, 2).reshape(Q * ru_in, Q * ru_out)
            x_mat = np.maximum(
                0.0, (ba.T @ m_mat @ bu) * (1.0 + sign * 1e-11) + sign * 1e-150
            )
            require(
                np.isfinite(x_mat).all()
                and x_mat.min() >= 0.0
                and x_mat.max() < 1e100
                and max(x_mat.shape) <= 512,
                "pos_ip_tt X range",
            )
        require(x_mat.shape == (Q, Q), "pos_ip_tt terminal shape")
        tot = F(0)
        w_f = [F(float(x)) for x in w]
        for i in range(Q):
            for j in range(Q):
                tot += w_f[i] * F(float(x_mat[i, j])) * w_f[j]
        if sign == 1:
            return tot * (1 + F(1, 10**13))
        return max(F(0), tot * (1 - F(1, 10**13)))

    def scale_pos(cores):
        check_train(cores, max_entry=1e10, nonneg=True, max_bond=64)
        _, n_est = compress(cores, max(g.shape[2] for g in cores))
        require(math.isfinite(n_est) and n_est > 0.0, "n_est range")
        s_core = float(n_est ** (1.0 / K)) * (1.0 + 1e-7 / K + 1e-10)
        require(math.isfinite(s_core) and 0.05 < s_core < 10.0, "s_core range")
        scaled = [g / s_core for g in cores]
        check_train(scaled, max_entry=1e10, nonneg=True, max_bond=64)
        for g in scaled:
            nz = g[g > 0.0]
            require(nz.size > 0 and float(nz.min()) > 1e-200, "scale_pos underflow guard")
        return scaled, F(s_core) ** K

    # ---- Untrusted trial-vector generation (no accuracy assumed for proof) ----
    rfft = lambda a: np.fft.rfft(a, axis=0)
    irfft = lambda a: np.fft.irfft(a, n=Q, axis=0)

    def local_qr(a):
        s = a.shape
        q_mat, _ = np.linalg.qr(a.reshape(s[0] * s[1], s[2]))
        return q_mat.reshape(s[0], s[1], -1)

    def compress(v, rank):
        left = []
        carry = np.ones((1, 1), dtype=np.float64)
        for g in v:
            a = carry @ g
            x, carry = np.linalg.qr(a.reshape(-1, a.shape[2]))
            left.append(x.reshape(Q, -1, x.shape[1]))
        right = []
        for g in left[:0:-1]:
            a = (g @ carry).transpose(1, 0, 2).reshape(g.shape[1], -1)
            u, s, vt = np.linalg.svd(a, full_matrices=False)
            carry = u[:, :rank] * s[:rank]
            right.append(vt[:rank].reshape(-1, Q, a.shape[1] // Q).transpose(1, 0, 2).copy())
        top = left[0] @ carry
        sc = float(np.linalg.norm(top))
        return [top / sc] + right[::-1], sc

    def balance(v):
        t = np.ones((1, 1), dtype=np.float64)
        right = []
        for a in v[::-1]:
            b = (a @ t).transpose(1, 0, 2).reshape(a.shape[1], -1)
            x, r = np.linalg.qr(b.T)
            t = r.T
            right.append(x.T.reshape(-1, Q, b.shape[1] // Q).transpose(1, 0, 2))
        prev = np.ones(1, dtype=np.float64)
        result = []
        for a in right[::-1]:
            x = (t @ a).reshape(-1, a.shape[-1])
            u, s, vt = np.linalg.svd(x, full_matrices=False)
            t = s[:, None] * vt
            y = np.sqrt(s + 1e-14)
            result.append(u.reshape(Q, len(prev), -1) * y / prev[:, None])
            prev = y
        result[-1] *= t.item() / prev.item()
        return result

    def pad_rank(v, rank):
        dims = [1] + [min(rank, Q ** min(i, K - i)) for i in range(1, K)] + [1]
        out = []
        for i, g in enumerate(v):
            a = np.zeros((Q, dims[i], dims[i + 1]), dtype=np.float64)
            a[:, : g.shape[1], : g.shape[2]] = g
            out.append(a)
        return out

    def left_step(v_j, left, right_next, y_j_fn, w):
        n = irfft(rfft(left) @ np.conj(rfft(v_j)))
        nw = w[:, None, None] * n
        fnw = rfft(nw)
        rw = w[:, None, None] * right_next
        p = irfft(fnw @ np.conj(rfft(rw)))
        y_j, extra = y_j_fn(p)
        if y_j is None:
            return None, None, extra
        yt = y_j.transpose(0, 2, 1)
        return y_j, w[:, None, None] * irfft(np.conj(rfft(yt)) @ fnw), extra

    def right_env_step(v_j, right_next, y_j, w):
        rw = w[:, None, None] * right_next
        yt = y_j.transpose(0, 2, 1)
        bw = w[:, None, None] * irfft(rfft(rw) @ rfft(yt))
        return irfft(rfft(v_j) @ rfft(bw))

    def right_update_step(v_j, left_j, right_next, w):
        n = irfft(rfft(left_j) @ np.conj(rfft(v_j)))
        nw = w[:, None, None] * n
        rw = w[:, None, None] * right_next
        return irfft(rfft(nw) @ np.conj(rfft(rw)))

    def fit_fft(v, w, both=False, y=None):
        if y is None:
            y = reverse(v)
        right = [None] * (K + 1)
        right[-1] = np.ones((Q, 1, 1), dtype=np.float64)
        left = [None] * (K + 1)
        left[0] = w[:, None, None]
        for jj in range(K - 1, 0, -1):
            right[jj] = right_env_step(v[jj], right[jj + 1], y[jj], w)
        for jj in range(K - 1):
            y[jj], left[jj + 1], _ = left_step(
                v[jj], left[jj], right[jj + 1], lambda p: (local_qr(p), None), w
            )
        if both:
            for jj in range(K - 1, 0, -1):
                b = right_update_step(v[jj], left[jj], right[jj + 1], w)
                y[jj] = local_qr(b.transpose(0, 2, 1)).transpose(0, 2, 1)
                right[jj] = right_env_step(v[jj], right[jj + 1], y[jj], w)
            y[0] = right_update_step(v[0], left[0], right[1], w)
            sc = float(np.linalg.norm(y[0]))
            y[0] /= sc
        else:
            _, _, p_last = left_step(v[-1], left[-2], right[-1], lambda p: (None, p), w)
            sc = float(np.linalg.norm(p_last))
            y[-1] = p_last / sc
        return reverse(y), sc

    def forced_fft(v, w, source, alpha_val, both=False):
        y = reverse(v)
        target = reverse(source)
        right = [None] * (K + 1)
        right[-1] = np.ones((Q, 1, 1), dtype=np.float64)
        other = [None] * (K + 1)
        other[-1] = np.ones((1, 1), dtype=np.float64)
        for jj in range(K - 1, 0, -1):
            right[jj] = right_env_step(v[jj], right[jj + 1], y[jj], w)
            other[jj] = (target[jj] @ other[jj + 1] @ y[jj].transpose(0, 2, 1)).sum(0)
        left = [None] * (K + 1)
        left[0] = w[:, None, None]
        rows = [None] * (K + 1)
        rows[0] = np.array([[alpha_val]], dtype=np.float64)
        for jj in range(K - 1):
            b_src = rows[jj] @ target[jj]
            src_term = b_src @ other[jj + 1]
            y[jj], left[jj + 1], _ = left_step(
                v[jj], left[jj], right[jj + 1], lambda p, st=src_term: (local_qr(p + st), None), w
            )
            rows[jj + 1] = (y[jj].transpose(0, 2, 1) @ b_src).sum(0)
        if both:
            for jj in range(K - 1, 0, -1):
                p = right_update_step(v[jj], left[jj], right[jj + 1], w) + (rows[jj] @ target[jj]) @ other[jj + 1]
                y[jj] = local_qr(p.transpose(0, 2, 1)).transpose(0, 2, 1)
                right[jj] = right_env_step(v[jj], right[jj + 1], y[jj], w)
                other[jj] = (target[jj] @ other[jj + 1] @ y[jj].transpose(0, 2, 1)).sum(0)
            p0 = right_update_step(v[0], left[0], right[1], w) + (rows[0] @ target[0]) @ other[1]
            sc = float(np.linalg.norm(p0))
            y[0] = p0 / sc
        else:
            b_src = rows[-2] @ target[-1]
            src_term = b_src @ other[-1]
            _, _, p_last = left_step(v[-1], left[-2], right[-1], lambda p, st=src_term: (None, p + st), w)
            sc = float(np.linalg.norm(p_last))
            y[-1] = p_last / sc
        return reverse(y), sc

    rng = np.random.default_rng(7)

    def expand_rank(u, rank):
        ext = pad_rank(u, rank)
        for jj, bb in enumerate(ext):
            if bb.shape[1] > u[jj].shape[1] or bb.shape[2] > u[jj].shape[2]:
                bb += 1e-6 * rng.standard_normal(bb.shape)
        return ext

    delta = product(np.eye(Q)[0])
    free = product(np.full(Q, 0.5))
    b_vec_0 = np.array([w0 @ np.roll(w0, -j) for j in range(Q)], dtype=np.float64) * 0.5
    b_vec_t = np.array([wt @ np.roll(wt, -j) for j in range(Q)], dtype=np.float64) * 0.5

    # 1. Exact positive C_7 / C_6 initial spectral cap
    u1_raw = product(b_vec_0)
    u1_raw[0] = u1_raw[0] * float(w0.sum())
    a2_raw = image(image(delta, w0), w0)
    u3_raw = image(image(u1_raw, w0), w0)
    c6_lo = pos_ip_t(a2_raw, u3_raw, w0, -1)
    c7_hi = pos_ip_tt(a2_raw, u3_raw, w0, 1)
    require(c6_lo > 0 and c7_hi > 0, "C6/C7 positivity")
    cap_cur = up(c7_hi / c6_lo)
    del u1_raw, a2_raw, u3_raw
    gc.collect()
    print(f"seed cap={float(cap_cur):.6f}", file=sys.stderr, flush=True)

    # 2. Certified lower bound LOW on lambda_0
    v = delta
    for _ in range(2):
        v, _ = compress(image(v, wt), 36)
    for _ in range(110):
        v, _ = fit_fft(v, wt, both=False)
    z = [ar.copy() for ar in v]
    for _ in range(60):
        z, _ = fit_fft(z, w0, both=False)
    z, _ = fit_fft(z, w0, both=True, y=reverse(expand_rank(z, 84)))
    for _ in range(14):
        z, _ = fit_fft(z, w0, both=False)
    z_bal = balance(z)
    del z
    z2 = gram_plain(plain(z_bal), side=1)
    y2 = gram_fast(z_bal, w0, extras=(), side=-1)
    del z_bal
    gc.collect()
    require(z2 > 0 and y2 > 0, "z2/y2 positivity")
    low_eig = F(int(math.sqrt(float(y2 / z2)) * 10**6) - 1, 10**6)
    require(low_eig > 0 and y2 > low_eig**2 * z2, "LOW bound failed")
    l_target = e_bound * low_eig
    print(f"LOW={float(low_eig):.6f} L={float(l_target):.6f}", file=sys.stderr, flush=True)

    # 3. Streaming short powers with exact positive prefix and one-line cap contraction
    def short_powers(initial, w, b_vec, length, is_free, w_main, keep_set, use_early=True):
        k_ex = 3 if is_free else 2
        data = [(initial if 0 in keep_set else None, F(1), F(0), F(1), True)]
        old = initial
        size = F(1)
        for ii in range(1, length + 1):
            if is_free and ii == 1:
                raw = product(b_vec)
                raw[0] = raw[0] * float(w.sum())
                vv, sc_f = scale_pos(raw)
                err = F(1, 10**9)
                is_ex = True
            elif ii <= k_ex:
                vv, sc_f = scale_pos(image(old, w))
                err = F(1, 10**9)
                is_ex = True
            else:
                w_use = w_early if (use_early and ii <= 7) else w_main
                if old[1].shape[2] != w_use:
                    yi = reverse(
                        compress(old, w_use)[0] if old[1].shape[2] > w_use else pad_rank(old, w_use)
                    )
                else:
                    yi = None
                use_both = (ii <= 10) or (yi is not None)
                tr, sc = fit_fft(old, w, both=use_both, y=yi)
                if use_early and ii <= 6:
                    tr, sc = fit_fft(old, w, both=True, y=reverse(tr))
                require(math.isfinite(sc) and sc > 0.0, "positive trial scale")
                vv = balance(tr)
                sc_f = F(sc)
                err = up(defect_t(old, w, vv, sc) / sc_f)
                is_ex = False
            require(sc_f > 0 and norm(vv) <= UNIT, "unit norm bound")
            size *= sc_f
            require(size > 0, "positive cumulative scale")
            data.append((vv if ii in keep_set else None, size, err, sc_f, is_ex))
            old = vv
        return data

    def acc(data, ii, cap):
        e = F(0)
        for _, _, err, sc, is_ex in data[1 : ii + 1]:
            if is_ex:
                e = err
            else:
                e = up(err + cap * e / sc)
        return e

    def center_split(a_data, b_data, ra, rb, cap):
        vv, x = a_data[ra][:2]
        uu, y = b_data[rb][:2]
        lo, hi = scalar(vv, uu)
        e = acc(a_data, ra, cap)
        g = acc(b_data, rb, cap)
        pad = UNIT * (e + g) + e * g
        return x * y * (lo - pad), x * y * (hi + pad)

    def check_cap(a_data, p0_lo, m_cand):
        require(s_steps >= 2 and m_cand > 0, "cap args")
        rhs = a_data[s_steps][1] * UNIT / (m_cand**s_steps) + a_data[2][1] * a_data[2][2] / (m_cand**2)
        for ii in range(3, s_steps + 1):
            rhs += a_data[ii][1] * a_data[ii][2] / (m_cand**ii)
        return rhs < p0_lo

    cap_pairs = [(4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (10, 11), (12, 13)]
    keep_a = {ra for ra, _ in cap_pairs} | {s_steps // 2}
    keep_b = {rb for _, rb in cap_pairs} | {s_steps - s_steps // 2}
    a_data = short_powers(delta, w0, b_vec_0, s_steps, False, w_a, keep_a, use_early=True)
    b_data = short_powers(free, w0, b_vec_0, s_steps // 2 + 2, True, w_a, keep_b, use_early=True)

    # First use the positive C6 bound directly. No signed center
    # contraction is required to bootstrap the narrower cap.
    for ra, rb in [(0, 6)] + cap_pairs:
        jj = ra + rb
        if jj > len(b_data) - 1:
            continue
        c_lo = c6_lo if ra == 0 else center_split(a_data, b_data, ra, rb, cap_cur)[0]
        if c_lo <= 0:
            continue
        p0_lo = c_lo / (b_data[jj][1] * (UNIT + acc(b_data, jj, cap_cur)))
        require(p0_lo > 0, "p0_lo positive")
        lo_m, hi_m = 1.002, float(cap_cur / low_eig)
        best_m = None
        for _ in range(12):
            mid_m = 0.5 * (lo_m + hi_m)
            m_cand = F(int(float(low_eig) * mid_m * 1000) + 1, 1000)
            if m_cand <= 0 or m_cand >= cap_cur:
                hi_m = mid_m
                continue
            if check_cap(a_data, p0_lo, m_cand):
                best_m = m_cand
                hi_m = mid_m
            else:
                lo_m = mid_m
        if best_m is not None:
            require(0 < best_m < cap_cur, "cap decrease")
            cap_cur = best_m

    require(0 < low_eig <= cap_cur, "empty spectral bracket")
    # Condition on intervals for the SAME untilted eigenvalue in
    # the three inequalities. Reuse the expensive center product.
    ra = s_steps // 2
    rb = s_steps - ra
    dot_lo, _ = scalar(a_data[ra][0], b_data[rb][0])
    slices = 32
    grid = [low_eig + (cap_cur - low_eig) * j / slices for j in range(slices + 1)]
    pieces = []
    for left, right in zip(grid, grid[1:]):
        e = acc(a_data, ra, right)
        g = acc(b_data, rb, right)
        pad = UNIT * (e + g) + e * g
        c_min = a_data[ra][1] * b_data[rb][1] * (dot_lo - pad)
        require(c_min > 0, "center overlap > 0")
        a_max = a_data[s_steps][1] * (UNIT + acc(a_data, s_steps, left)) / (e_bound * left)**s_steps
        require(a_max > 0, "positive A")
        pieces.append((c_min / a_max, right))
    del a_data, b_data
    gc.collect()

    u_data = short_powers(free, wt, b_vec_t, s_steps, True, w_u, {s_steps}, use_early=False)
    trial, m_u = u_data[s_steps][:2]
    sym = symmetrize(trial)
    bounds = [x / m_u - acc(u_data, s_steps, right * h_bound) for x, right in pieces]
    lower = min(bounds)
    print("overlap diagnostics (every fifth slice)", [round(float(z), 5) for z in bounds[::5]], file=sys.stderr, flush=True)
    del u_data, trial
    gc.collect()
    require(lower > 0, "source overlap lower <= 0")
    print(f"cap/LOW={float(cap_cur/low_eig):.4f} lower={float(lower):.5f}", file=sys.stderr, flush=True)

    # 4. Inhomogeneous trial vector v
    def align(vec):
        lo_sv, hi_sv = scalar(sym, balance(vec))
        if lo_sv + hi_sv < 0:
            vec[0] = -vec[0]
        return vec

    alpha = strength * float(l_target)
    require(math.isfinite(alpha) and alpha > 0.0, "alpha positive")
    v = align(v)
    for _ in range(55):
        v, _ = forced_fft(v, wt, sym, alpha, both=False)
    v, _ = fit_fft(v, wt, both=True, y=reverse(expand_rank(v, 84)))
    v = align(v)
    for _ in range(90):
        v, _ = forced_fft(v, wt, sym, alpha, both=False)
    v, _ = fit_fft(v, wt, both=True, y=reverse(expand_rank(v, r_final)))
    v = align(v)
    for _ in range(n_f_final):
        v, sc_f = forced_fft(v, wt, sym, alpha, both=False)
    print("scale", sc_f, "L", float(l_target), "alpha", alpha, file=sys.stderr, flush=True)
    v_bal = balance(v)
    del v
    gc.collect()

    # 5. Final exact Loewner residual certification
    dist = distance(sym, v_bal)
    mu = min(float(l_target) - 1e-6, sc_f)
    require(math.isfinite(mu) and F(mu) < l_target, "mu < L failed")
    err = root(gram_fast(v_bal, wt, extras=((v_bal, -mu), (sym, alpha)), side=1))
    req = F(alpha) * lower
    print(
        f"distance={float(dist):.5f} bound={float(lower):.5f} residual={float(err):.6f} limit={float(req):.6f} ratio={float(err/req):.3f}",
        file=sys.stderr,
        flush=True,
    )
    require(dist < lower, "distance < lower failed")
    require(err < req, "residual < alpha * lower failed")
    return F(1, 1) / beta


def enclosure():
    lo = temperature_lower()
    hi = temperature_upper()
    require(lo < hi, "invalid interval")
    return lo, hi


if __name__ == "__main__":
    lo_val, hi_val = enclosure()
    print(json.dumps({"interval": [str(lo_val), str(hi_val)]}))
