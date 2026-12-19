# SPDX-License-Identifier: Apache-2.0
# Modified by magnusbjorklof with Codex, December 2026.
# Adapted from green87945 #321355. Added variable outward displacements,
# simultaneous two-arc replacements with a further unit detour, longer
# template sums, a stronger source, and a new trial at the new fugacity.
# Modified by green87945 with Codex, December 2026.
# Adapted from #296075. Added an end-column replacement inequality,
# a translated-template tail test and a new long-half witness.
# Copyright 2026 Guillaume Baud and the Left to Solve contributors.
# Modified by rongou with Codex (gpt-6.3-astra), December 2026.
# Adapted from PR 291386. New width-15 halves, spacing convolution,
# strict subsolution for the infinite tail and interval checks.
# Modified by t-choudhury with AI assistance, 2026-12: guarded fugacity and alternative cut windows.
"""Lower bound for the square-lattice self-avoiding walk connective constant.

Based on laurilehtinen's bridge verifier (Left to Solve PR 241933) via
rough93 (PR 250383, commit 45d68079c794ac28276a706ac5052faa452c4c0a).
The inherited zero-, one- and two-strand small-strip calculation and
local row rules are credited to those contributions. See README.md.

Changes by bjquinn with OpenAI Codex, December 2026
* Group the three-port transfer by exterior occupation and endpoint status.
* Evaluate widths one through eight by a common phase-indexed sweep.
* Renew the sum of all long right halves in one vector and use a wider
  first-contact window. The earlier calculation used finite iterates.
"""

import json
import os
import resource
import sys
import time
from fractions import Fraction

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

# Target exact rational fugacity z = P_NUM / Q_DEN -> proves mu_2 >= Q_DEN / P_NUM
# Upper bound: Couronne (J. Stat. Phys. 2025) = 2662343 / 1000000.
P_NUM = 631
Q_DEN = 1661
UPPER_STR = "2662343/1000000"

W_MAX = 15
G_MAX = 80
S_BITS = 40
SCALE_INT = 1 << S_BITS
SCALE_F = float(SCALE_INT)

# IEEE-754 float64 unit roundoff u = 2^-53
EPS_U = 2.0**-53
SUBNORM_PAD = 1e-300


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ==============================================================================
# RIGOROUS NONNEGATIVE MATRIX ARITHMETIC (HIGHAM THEOREM 3.1)
# ==============================================================================


def mm_lo(A_lo, B_lo):
    """Rigorous entrywise lower bound on A @ B for nonnegative A >= A_lo >= 0, B >= B_lo >= 0."""
    d = A_lo.shape[1]
    assert d == B_lo.shape[0] and d < (1 << 25)
    # Higham Thm 3.1: fl(AB) <= (1 + gamma_d) AB => AB >= fl(AB) / (1 + gamma_d) >= fl(AB) * (1 - 2*d*u)
    factor = 1.0 - (2.0 * d + 12.0) * EPS_U
    raw = A_lo @ B_lo
    return np.maximum(0.0, raw * factor - SUBNORM_PAD)


def mm_hi(A_hi, B_hi):
    """Rigorous entrywise upper bound on A @ B for nonnegative 0 <= A <= A_hi, 0 <= B <= B_hi."""
    d = A_hi.shape[1]
    assert d == B_hi.shape[0] and d < (1 << 25)
    # Higham Thm 3.1: fl(AB) >= (1 - gamma_d) AB => AB <= fl(AB) / (1 - gamma_d) <= fl(AB) * (1 + 2*d*u)
    factor = 1.0 + (2.0 * d + 12.0) * EPS_U
    raw = A_hi @ B_hi
    return raw * factor + SUBNORM_PAD


def sum_lo(arr):
    """Rigorous lower bound on a sum of nonnegative binary64 products."""
    n = arr.size
    assert n < (1 << 25)
    if n == 0:
        return 0.0
    factor = 1.0 - (2.0 * n + 16.0) * EPS_U
    return max(0.0, float(np.sum(arr)) * factor - SUBNORM_PAD)


def sum_hi(arr):
    """Rigorous upper bound on a sum of nonnegative binary64 products."""
    n = arr.size
    assert n < (1 << 25)
    if n == 0:
        return 0.0
    factor = 1.0 + (2.0 * n + 16.0) * EPS_U
    return float(np.sum(arr)) * factor + SUBNORM_PAD


def dot_prod_lo(A_lo, B_lo):
    """Rigorous lower bound on sum(A * B) for nonnegative matrices."""
    return float(mm_lo(A_lo.reshape(1, -1), B_lo.reshape(-1, 1))[0, 0])


def dot_prod_hi(A_hi, B_hi):
    """Rigorous upper bound on sum(A * B) for nonnegative matrices."""
    return float(mm_hi(A_hi.reshape(1, -1), B_hi.reshape(-1, 1))[0, 0])


def add_lo(a, b):
    return np.maximum(0.0, (a + b) * (1.0 - 6.0 * EPS_U) - SUBNORM_PAD)


def add_hi(a, b):
    return (a + b) * (1.0 + 6.0 * EPS_U) + SUBNORM_PAD


def sub_lo(a_lo, b_hi):
    """Rigorous lower bound on a - b (clamped at 0 for known-nonnegative quantities)."""
    # Use nextafter downward on difference
    d = a_lo - b_hi
    d = np.where(d > 0.0, np.nextafter(d, 0.0), 0.0)
    return d


def sub_hi(a_hi, b_lo):
    """Rigorous upper bound on a - b."""
    d = a_hi - b_lo
    return np.nextafter(d, np.inf)


def scalar_mul_lo(c_lo, M_lo):
    return np.maximum(0.0, (c_lo * M_lo) * (1.0 - 6.0 * EPS_U) - SUBNORM_PAD)


def scalar_mul_hi(c_hi, M_hi):
    return (c_hi * M_hi) * (1.0 + 6.0 * EPS_U) + SUBNORM_PAD


def z_interval(p, q):
    """Outward float64 enclosure [z_lo, z_hi] of rational p/q verified against Fraction."""
    zf = p / q
    z_lo = zf
    while Fraction(z_lo) > Fraction(p, q):
        z_lo = float(np.nextafter(z_lo, 0.0))
    z_hi = zf
    while Fraction(z_hi) < Fraction(p, q):
        z_hi = float(np.nextafter(z_hi, 1.0))
    assert Fraction(z_lo) <= Fraction(p, q) <= Fraction(z_hi)
    return z_lo, z_hi


# ==============================================================================
# PART 1: ZERO-EXTERIOR-RAY MOTZKIN WORDS & CATALAN GLUING MATRICES
# ==============================================================================


def gen_words(L, n_open):
    """Strictly sorted np.int64 array of all length-L 2-bit balanced words with n_open '*'s (3)
    and non-enclosing balanced '1'='(', '2'=')'."""
    res = []

    def rec(pos, depth, op, acc):
        rem = pos + 1
        if depth > rem or op > rem - depth:
            return
        if pos == -1:
            if depth == 0 and op == 0:
                res.append(acc)
            return
        sh = 2 * pos
        rec(pos - 1, depth, op, acc)
        if depth > 0:
            rec(pos - 1, depth - 1, op, acc | (1 << sh))
        if depth + 1 <= rem - 1:
            rec(pos - 1, depth + 1, op, acc | (2 << sh))
        if depth == 0 and op > 0:
            rec(pos - 1, 0, op - 1, acc | (3 << sh))

    rec(L - 1, 0, n_open, 0)
    return np.array(res, dtype=np.int64)


def find_partner_vec(words, pos, direction, L):
    n = len(words)
    partner = np.full(n, -1, dtype=np.int32)
    depth = np.ones(n, dtype=np.int32)
    active = np.ones(n, dtype=bool)
    p = pos + direction
    inc_val = 1 if direction == 1 else 2
    dec_val = 2 if direction == 1 else 1
    while 0 <= p < L:
        if not np.any(active):
            break
        d = (words[active] >> (2 * p)) & 3
        delta = np.where(d == inc_val, 1, np.where(d == dec_val, -1, 0))
        idx = np.flatnonzero(active)
        depth[idx] += delta
        hit = idx[depth[idx] == 0]
        if len(hit):
            partner[hit] = p
            active[hit] = False
        p += direction
    assert np.all(partner >= 0)
    return partner


def mirror_words(words, w):
    out = np.zeros_like(words)
    swap = np.array([0, 2, 1, 3], dtype=np.int64)
    for i in range(w):
        d = (words >> (2 * i)) & 3
        out |= swap[d] << (2 * (w - 1 - i))
    return out


def compress_occ(words, w):
    mask = np.zeros(len(words), dtype=np.int32)
    pat = np.zeros(len(words), dtype=np.int64)
    cnt = np.zeros(len(words), dtype=np.int32)
    for i in range(w):
        d = (words >> (2 * i)) & 3
        occ = d != 0
        mask |= occ.astype(np.int32) << i
        pat |= np.where(occ, d << (2 * cnt), np.int64(0))
        cnt += occ.astype(np.int32)
    return mask, pat, cnt


def build_all_gluing_matrices(max_k):
    """Build exact 0/1 Catalan gluing matrices:
    G1[k] (V_1 x V_1 on 2k+1 slots -> single L-R path)
    G0[k] (V_0 x V_0 on 2k slots, k>=1 -> one cycle through all slots)
    G2[k] (V_2 x V_0 on 2k+2 slots -> single path joining the 2 '*'s)"""
    G1, P1 = {}, {}
    for k in range(max_k + 1):
        m_len = 2 * k + 1
        pats = []

        def r1(pos, depth, op, acc, pats=pats):
            rem = pos + 1
            if depth > rem or op > rem - depth or (rem - depth - op) % 2 != 0:
                return
            if pos == -1:
                if depth == 0 and op == 0:
                    pats.append(acc)
                return
            sh = 2 * pos
            if depth > 0:
                r1(pos - 1, depth - 1, op, acc | (1 << sh))
            if depth + 1 <= rem - 1:
                r1(pos - 1, depth + 1, op, acc | (2 << sh))
            if depth == 0 and op > 0:
                r1(pos - 1, 0, op - 1, acc | (3 << sh))

        r1(m_len - 1, 0, 1, 0)
        pats = np.array(pats, dtype=np.int64)
        ms, ops = [], []
        for wd in pats:
            pr = [-1] * m_len
            st = []
            o = -1
            for i in range(m_len):
                d = (int(wd) >> (2 * i)) & 3
                if d == 1:
                    st.append(i)
                elif d == 2:
                    j = st.pop()
                    pr[i] = j
                    pr[j] = i
                elif d == 3:
                    o = i
            ms.append(pr)
            ops.append(o)
        n = len(pats)
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            m1, o1 = ms[i], ops[i]
            for j in range(n):
                m2, o2 = ms[j], ops[j]
                cur = o1
                cnt = 1
                turn = 0
                while True:
                    nxt = m2[cur] if turn == 0 else m1[cur]
                    if nxt == -1:
                        break
                    cur = nxt
                    cnt += 1
                    turn ^= 1
                if cnt == m_len and cur == o2:
                    mat[i, j] = 1.0
        G1[k], P1[k] = mat, pats

    G0, P0 = {}, {}
    for k in range(1, max_k + 1):
        m_len = 2 * k
        pats = []

        def r0(pos, depth, acc, pats=pats):
            rem = pos + 1
            if depth > rem or (rem - depth) % 2 != 0:
                return
            if pos == -1:
                if depth == 0:
                    pats.append(acc)
                return
            sh = 2 * pos
            if depth > 0:
                r0(pos - 1, depth - 1, acc | (1 << sh))
            if depth + 1 <= rem - 1:
                r0(pos - 1, depth + 1, acc | (2 << sh))

        r0(m_len - 1, 0, 0)
        pats = np.array(pats, dtype=np.int64)
        ms = []
        for wd in pats:
            pr = [-1] * m_len
            st = []
            for i in range(m_len):
                d = (int(wd) >> (2 * i)) & 3
                if d == 1:
                    st.append(i)
                elif d == 2:
                    j = st.pop()
                    pr[i] = j
                    pr[j] = i
            ms.append(pr)
        n = len(pats)
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            m1 = ms[i]
            for j in range(n):
                m2 = ms[j]
                cur = 0
                cnt = 0
                turn = 0
                while True:
                    cur = m1[cur] if turn == 0 else m2[cur]
                    cnt += 1
                    turn ^= 1
                    if cur == 0:
                        break
                if cnt == m_len:
                    mat[i, j] = 1.0
        G0[k], P0[k] = mat, pats

    G2, P2_v2, P2_v0 = {}, {}, {}
    for k in range(max_k):
        m_len = 2 * k + 2
        p0 = P0[k + 1]
        p2 = []

        def r2(pos, depth, op, acc, p2=p2):
            rem = pos + 1
            if depth > rem or op > rem - depth or (rem - depth - op) % 2 != 0:
                return
            if pos == -1:
                if depth == 0 and op == 0:
                    p2.append(acc)
                return
            sh = 2 * pos
            if depth > 0:
                r2(pos - 1, depth - 1, op, acc | (1 << sh))
            if depth + 1 <= rem - 1:
                r2(pos - 1, depth + 1, op, acc | (2 << sh))
            if depth == 0 and op > 0:
                r2(pos - 1, 0, op - 1, acc | (3 << sh))

        r2(m_len - 1, 0, 2, 0)
        p2 = np.array(p2, dtype=np.int64)

        def to_m(pats_arr, m_len=m_len):
            ms, ops = [], []
            for wd in pats_arr:
                pr = [-1] * m_len
                st = []
                o = []
                for i in range(m_len):
                    d = (int(wd) >> (2 * i)) & 3
                    if d == 1:
                        st.append(i)
                    elif d == 2:
                        j = st.pop()
                        pr[i] = j
                        pr[j] = i
                    elif d == 3:
                        o.append(i)
                ms.append(pr)
                ops.append(o)
            return ms, ops

        m0, _ = to_m(p0)
        m2, o2 = to_m(p2)
        mat = np.zeros((len(p2), len(p0)), dtype=np.float64)
        for i in range(len(p2)):
            a, b = o2[i]
            for j in range(len(p0)):
                cur = a
                cnt = 1
                turn = 0
                while True:
                    nxt = m0[j][cur] if turn == 0 else m2[i][cur]
                    if nxt == -1:
                        break
                    cur = nxt
                    cnt += 1
                    turn ^= 1
                if cnt == m_len and cur == b:
                    mat[i, j] = 1.0
        G2[k], P2_v2[k], P2_v0[k] = mat, p2, p0
    return G1, P1, G0, P0, G2, P2_v2, P2_v0


def build_col_ops(words, w, words0=None):
    """Precompute exact column transition index arrays for c = 0..w-1.
    If words0 is provided (for V_2), also returns (mrg_src, mrg_dst0) for (3,3) merges into V_0."""
    L = w + 1
    N = len(words)
    all_idx = np.arange(N, dtype=np.int32)
    ops = []
    for c in range(w):
        h = (words >> (2 * c)) & 3
        a = (words >> (2 * (c + 1))) & 3
        clr = ~((np.int64(3) << (2 * c)) | (np.int64(3) << (2 * (c + 1))))
        base = words & clr
        m0 = (h == 0) & (a == 0)
        stay = all_idx[m0]
        srcs, dsts = [], []

        def add_t(mask_or_idx, t_words, srcs=srcs, dsts=dsts):
            if len(t_words) == 0:
                return
            s = all_idx[mask_or_idx] if mask_or_idx.dtype == bool else mask_or_idx
            d = np.searchsorted(words, t_words).astype(np.int32)
            assert np.array_equal(words[d], t_words)
            srcs.append(s)
            dsts.append(d)

        if c < w - 1 and np.any(m0):
            add_t(m0, base[m0] | (np.int64(1) << (2 * c)) | (np.int64(2) << (2 * (c + 1))))
        m1 = (h != 0) ^ (a != 0)
        if np.any(m1):
            tok = np.where(h[m1] != 0, h[m1], a[m1])
            b1 = base[m1]
            add_t(m1, b1 | (tok << (2 * c)))
            if c < w - 1:
                add_t(m1, b1 | (tok << (2 * (c + 1))))

        mrg_s = np.empty(0, np.int32)
        mrg_d0 = np.empty(0, np.int32)
        m2 = (h != 0) & (a != 0)
        if np.any(m2):
            idx2 = all_idx[m2]
            h2, a2, w2, b2 = h[m2], a[m2], words[m2], base[m2]
            s21 = (h2 == 2) & (a2 == 1)
            if np.any(s21):
                add_t(idx2[s21], b2[s21])
            s11 = (h2 == 1) & (a2 == 1)
            if np.any(s11):
                p = find_partner_vec(w2[s11], c + 1, +1, L)
                add_t(idx2[s11], (b2[s11] & ~(np.int64(3) << (2 * p))) | (np.int64(1) << (2 * p)))
            s22 = (h2 == 2) & (a2 == 2)
            if np.any(s22):
                p = find_partner_vec(w2[s22], c, -1, L)
                add_t(idx2[s22], (b2[s22] & ~(np.int64(3) << (2 * p))) | (np.int64(2) << (2 * p)))
            s31 = (h2 == 3) & (a2 == 1)
            if np.any(s31):
                p = find_partner_vec(w2[s31], c + 1, +1, L)
                add_t(idx2[s31], (b2[s31] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
            s23 = (h2 == 2) & (a2 == 3)
            if np.any(s23):
                p = find_partner_vec(w2[s23], c, -1, L)
                add_t(idx2[s23], (b2[s23] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
            if words0 is not None:
                s33 = (h2 == 3) & (a2 == 3)
                if np.any(s33):
                    mrg_s = idx2[s33]
                    mrg_d0 = np.searchsorted(words0, b2[s33]).astype(np.int32)

        z_src = np.concatenate(srcs) if srcs else np.empty(0, np.int32)
        z_dst = np.concatenate(dsts) if dsts else np.empty(0, np.int32)
        # Verify max in-degree <= 8 so sum of <=8 exact ints <= 2^48 is < 2^51 << 2^53
        if len(z_dst):
            assert int(np.max(np.bincount(z_dst, minlength=N))) <= 8
        if words0 is not None:
            if len(mrg_d0):
                assert int(np.max(np.bincount(mrg_d0, minlength=len(words0)))) <= 8
            ops.append((stay, z_src, z_dst, mrg_s, mrg_d0))
        else:
            ops.append((stay, z_src, z_dst))
    return ops


# ==============================================================================
# BIT-EXACT SCALED INT64 TRANSFER PRIMITIVES (ZERO FLOATING-POINT ROUNDING)
# ==============================================================================


def scatter(dst, index, weights):
    """Bound every intermediate integer sum, including merges at a port."""
    if not len(weights):
        return
    flat = np.ravel_multi_index(index, dst.shape) if isinstance(index, tuple) else index
    fan = int(np.bincount(flat).max())
    assert int(dst.max()) + fan * int(weights.max()) < (1 << 62)
    np.add.at(dst, index, weights)


def bins_upper(index, weights, minlength):
    """Positive sums at a port or glue. Use the actual maximum fan-in."""
    fan = int(np.max(np.bincount(index), initial=0))
    assert fan < (1 << 25)
    a = np.bincount(index, weights=weights, minlength=minlength)
    return a * (1.0 + (2 * fan + 16) * EPS_U) + SUBNORM_PAD


def checked_floor_edge(vec, p, q):
    mx = int(np.max(vec, initial=0))
    assert int(np.min(vec, initial=0)) >= 0 and mx * int(p) < (1 << 63)
    return (vec * p) // q


def exact_bincount_mul(vec_int, z_src, z_dst, N, p, q, round_up):
    """Exact integer sum via bincount (guarded at most 2^51) followed by exact int64 floor/ceil * p // q."""
    if len(z_src) == 0:
        return np.zeros(N, dtype=np.int64)
    mx = int(vec_int.max())
    if mx > (1 << 48):
        raise OverflowError(f"Exact-int bincount guard violated: max={mx}")
    s_i = np.bincount(z_dst, weights=vec_int[z_src].astype(np.float64), minlength=N).astype(np.int64)
    s_mx = int(s_i.max())
    if s_mx * p + q >= (1 << 62):
        raise OverflowError(f"int64 mul overflow guard violated: {s_mx} * {p}")
    add_r = (q - 1) if round_up else 0
    return (s_i * p + add_r) // q


def apply_col_range_int(vec, ops, N, c_start, c_end, p, q, round_up):
    for c in range(c_start, c_end):
        stay, z_src, z_dst = ops[c]
        nxt = exact_bincount_mul(vec, z_src, z_dst, N, p, q, round_up)
        nxt[stay] += vec[stay]
        vec = nxt
    return vec


def apply_row_int(cur_rb, sh_idx, rb_idx, ops, N, p, q, round_up):
    vec = np.zeros(N, dtype=np.int64)
    vec[sh_idx] = cur_rb
    vec = apply_col_range_int(vec, ops, N, 0, len(ops), p, q, round_up)
    return vec[rb_idx]


def pair_two_stars_to_v0(words2_arr, L):
    n = len(words2_arr)
    p_l = np.full(n, -1, dtype=np.int32)
    p_r = np.full(n, -1, dtype=np.int32)
    for i in range(L):
        is3 = ((words2_arr >> (2 * i)) & 3) == 3
        p_l[is3 & (p_l == -1)] = i
        p_r[is3] = i
    out = words2_arr & ~(np.int64(3) << (2 * p_l)) & ~(np.int64(3) << (2 * p_r))
    return out | (np.int64(1) << (2 * p_l)) | (np.int64(2) << (2 * p_r))


def pair_right_star_and_pos(words2_arr, new_pos, w):
    n = len(words2_arr)
    p_r2 = np.full(n, -1, dtype=np.int32)
    for i in range(w):
        p_r2[((words2_arr >> (2 * i)) & 3) == 3] = i
    lo = np.minimum(p_r2, new_pos)
    hi = np.maximum(p_r2, new_pos)
    out = words2_arr & ~(np.int64(3) << (2 * p_r2)) & ~(np.int64(3) << (2 * new_pos))
    return out | (np.int64(1) << (2 * lo)) | (np.int64(2) << (2 * hi))


def attach_L_c0_int(
    vec_rb,
    rb_words,
    W_target,
    w,
    p,
    q,
    round_up,
    forbid_star_merge=False,
    pair_stars_to_v0=False,
    W0_target=None,
):
    L = w + 1
    nz = np.flatnonzero(vec_rb != 0)
    ws = rb_words[nz] << 2
    add_r = (q - 1) if round_up else 0
    assert int(vec_rb.max()) * p + q < (1 << 62)
    vals = (vec_rb[nz] * p + add_r) // q
    a0 = (ws >> 2) & 3
    base0 = ws & ~(np.int64(3) << 2)
    out_t = np.zeros(len(W_target), dtype=np.int64) if W_target is not None else None
    out_m0 = np.zeros(len(W0_target), dtype=np.int64) if W0_target is not None else None

    def emit(tw_raw, vv):
        if len(tw_raw) == 0:
            return
        if pair_stars_to_v0:
            tw0 = pair_two_stars_to_v0(tw_raw, L)
            scatter(out_m0, np.searchsorted(W0_target, tw0), vv)
        else:
            scatter(out_t, np.searchsorted(W_target, tw_raw), vv)

    m0 = a0 == 0
    if np.any(m0):
        emit(base0[m0] | np.int64(3), vals[m0])
        if w > 1:
            emit(base0[m0] | (np.int64(3) << 2), vals[m0])
    m1 = a0 == 1
    if np.any(m1):
        pp = find_partner_vec(ws[m1], 1, +1, L)
        tw = (base0[m1] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
        emit(tw, vals[m1])
    m3 = a0 == 3
    if np.any(m3) and not forbid_star_merge:
        scatter(out_m0, np.searchsorted(W0_target, base0[m3]), vals[m3])
    return out_t, out_m0


def attach_R_lastcol_int(vec_in, W_in, w, p, q, round_up, mode, W_out):
    L = w + 1
    nz = np.flatnonzero(vec_in != 0)
    ws = W_in[nz]
    add_r = (q - 1) if round_up else 0
    assert int(vec_in.max()) * p + q < (1 << 62)
    vals = (vec_in[nz] * p + add_r) // q
    hr = (ws >> (2 * (w - 1))) & 3
    ar = (ws >> (2 * w)) & 3
    clr = ~((np.int64(3) << (2 * (w - 1))) | (np.int64(3) << (2 * w)))
    base = ws & clr

    if mode == "v1_to_v2_and_mrg0":
        rb2_w, rb0_w = W_out
        out2 = np.zeros(len(rb2_w), dtype=np.int64)
        out0 = np.zeros(len(rb0_w), dtype=np.int64)
        m = (hr == 0) & (ar == 0)
        if np.any(m):
            scatter(out2, np.searchsorted(rb2_w, base[m] | (np.int64(3) << (2 * (w - 1)))), vals[m])
        m = (hr == 2) & (ar == 0)
        if np.any(m):
            pp = find_partner_vec(ws[m], w - 1, -1, L)
            scatter(
                out2,
                np.searchsorted(
                    rb2_w, (base[m] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
                ),
                vals[m],
            )
        m = (hr == 0) & (ar == 2)
        if np.any(m):
            pp = find_partner_vec(ws[m], w, -1, L)
            scatter(
                out2,
                np.searchsorted(
                    rb2_w, (base[m] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
                ),
                vals[m],
            )
        m = ((hr == 3) & (ar == 0)) | ((hr == 0) & (ar == 3))
        if np.any(m):
            scatter(out0, np.searchsorted(rb0_w, base[m]), vals[m])
        return out2, out0

    out = np.zeros(len(W_out), dtype=np.int64)

    def emit_pos(sub_b, new_p, sub_v):
        if len(sub_v) == 0:
            return
        if mode == "v0_to_v1":
            tw = (sub_b & ~(np.int64(3) << (2 * new_p))) | (np.int64(3) << (2 * new_p))
        elif mode == "v1_pair_to_v0":
            tw2 = (sub_b & ~(np.int64(3) << (2 * new_p))) | (np.int64(3) << (2 * new_p))
            tw = pair_two_stars_to_v0(tw2, w)
        elif mode == "v2_pair_r_to_v1":
            tw = pair_right_star_and_pos(sub_b, new_p, w)
        scatter(out, np.searchsorted(W_out, tw), sub_v)

    m = (hr == 0) & (ar == 0)
    if np.any(m):
        emit_pos(base[m], np.full(np.sum(m), w - 1, dtype=np.int32), vals[m])
    m = (hr == 2) & (ar == 0)
    if np.any(m):
        emit_pos(base[m], find_partner_vec(ws[m], w - 1, -1, L), vals[m])
    m = (hr == 0) & (ar == 2)
    if np.any(m):
        emit_pos(base[m], find_partner_vec(ws[m], w, -1, L), vals[m])
    return out


def higham_bincount_mul_hi(vec_f, z_src, z_dst, N, z_hi):
    """Higham Theorem 3.1 outward-rounded upper bound on z * sum_{src->dst} vec[src] (max in-degree <= 8)."""
    if len(z_src) == 0:
        return np.zeros(N, dtype=np.float64)
    # <= 8 nonnegative summands per bin -> relative error <= 8u/(1-8u) < 16u; then * z_hi adds <= 2u
    s_f = np.bincount(z_dst, weights=vec_f[z_src], minlength=N)
    return (s_f * z_hi) * (1.0 + 20.0 * EPS_U) + SUBNORM_PAD


def apply_col_range_hi_f(vec, ops, N, c_start, c_end, z_hi):
    for c in range(c_start, c_end):
        stay, z_src, z_dst = ops[c]
        nxt = higham_bincount_mul_hi(vec, z_src, z_dst, N, z_hi)
        nxt[stay] = add_hi(nxt[stay], vec[stay])
        vec = nxt
    return vec


def apply_row_hi_f(cur_rb, sh_idx, rb_idx, ops, N, z_hi):
    vec = np.zeros(N, dtype=np.float64)
    vec[sh_idx] = cur_rb
    vec = apply_col_range_hi_f(vec, ops, N, 0, len(ops), z_hi)
    return vec[rb_idx]


def attach_L_c0_hi_f(
    vec_rb, rb_words, W_target, w, z_hi, forbid_star_merge=False, pair_stars_to_v0=False, W0_target=None
):
    L = w + 1
    nz = np.flatnonzero(vec_rb != 0.0)
    ws = rb_words[nz] << 2
    vals = scalar_mul_hi(z_hi, vec_rb[nz])
    a0 = (ws >> 2) & 3
    base0 = ws & ~(np.int64(3) << 2)
    out_t = np.zeros(len(W_target), dtype=np.float64) if W_target is not None else None
    out_m0 = np.zeros(len(W0_target), dtype=np.float64) if W0_target is not None else None

    def emit(tw_raw, vv):
        if len(tw_raw) == 0:
            return
        if pair_stars_to_v0:
            tw0 = pair_two_stars_to_v0(tw_raw, L)
            idx = np.searchsorted(W0_target, tw0)
            s_add = bins_upper(idx, weights=vv, minlength=len(W0_target))
            out_m0[:] = add_hi(out_m0, s_add)
        else:
            idx = np.searchsorted(W_target, tw_raw)
            s_add = bins_upper(idx, weights=vv, minlength=len(W_target))
            out_t[:] = add_hi(out_t, s_add)

    m0 = a0 == 0
    if np.any(m0):
        emit(base0[m0] | np.int64(3), vals[m0])
        if w > 1:
            emit(base0[m0] | (np.int64(3) << 2), vals[m0])
    m1 = a0 == 1
    if np.any(m1):
        pp = find_partner_vec(ws[m1], 1, +1, L)
        tw = (base0[m1] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
        emit(tw, vals[m1])
    m3 = a0 == 3
    if np.any(m3) and not forbid_star_merge:
        idx = np.searchsorted(W0_target, base0[m3])
        s_add = bins_upper(idx, weights=vals[m3], minlength=len(W0_target))
        out_m0[:] = add_hi(out_m0, s_add)
    return out_t, out_m0


def attach_R_lastcol_hi_f(vec_in, W_in, w, z_hi, mode, W_out):
    L = w + 1
    nz = np.flatnonzero(vec_in != 0.0)
    ws = W_in[nz]
    vals = scalar_mul_hi(z_hi, vec_in[nz])
    hr = (ws >> (2 * (w - 1))) & 3
    ar = (ws >> (2 * w)) & 3
    clr = ~((np.int64(3) << (2 * (w - 1))) | (np.int64(3) << (2 * w)))
    base = ws & clr

    def add_bin(arr, target_w, tw, vv):
        if len(vv) == 0:
            return
        idx = np.searchsorted(target_w, tw)
        s_add = bins_upper(idx, weights=vv, minlength=len(target_w))
        arr[:] = add_hi(arr, s_add)

    if mode == "v1_to_v2_and_mrg0":
        rb2_w, rb0_w = W_out
        out2 = np.zeros(len(rb2_w), dtype=np.float64)
        out0 = np.zeros(len(rb0_w), dtype=np.float64)
        m = (hr == 0) & (ar == 0)
        if np.any(m):
            add_bin(out2, rb2_w, base[m] | (np.int64(3) << (2 * (w - 1))), vals[m])
        m = (hr == 2) & (ar == 0)
        if np.any(m):
            pp = find_partner_vec(ws[m], w - 1, -1, L)
            add_bin(
                out2, rb2_w, (base[m] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)), vals[m]
            )
        m = (hr == 0) & (ar == 2)
        if np.any(m):
            pp = find_partner_vec(ws[m], w, -1, L)
            add_bin(
                out2, rb2_w, (base[m] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)), vals[m]
            )
        m = ((hr == 3) & (ar == 0)) | ((hr == 0) & (ar == 3))
        if np.any(m):
            add_bin(out0, rb0_w, base[m], vals[m])
        return out2, out0

    out = np.zeros(len(W_out), dtype=np.float64)

    def emit_pos(sub_b, new_p, sub_v):
        if len(sub_v) == 0:
            return
        if mode == "v0_to_v1":
            tw = (sub_b & ~(np.int64(3) << (2 * new_p))) | (np.int64(3) << (2 * new_p))
        elif mode == "v1_pair_to_v0":
            tw2 = (sub_b & ~(np.int64(3) << (2 * new_p))) | (np.int64(3) << (2 * new_p))
            tw = pair_two_stars_to_v0(tw2, w)
        elif mode == "v2_pair_r_to_v1":
            tw = pair_right_star_and_pos(sub_b, new_p, w)
        add_bin(out, W_out, tw, sub_v)

    m = (hr == 0) & (ar == 0)
    if np.any(m):
        emit_pos(base[m], np.full(np.sum(m), w - 1, dtype=np.int32), vals[m])
    m = (hr == 2) & (ar == 0)
    if np.any(m):
        emit_pos(base[m], find_partner_vec(ws[m], w - 1, -1, L), vals[m])
    m = (hr == 0) & (ar == 2)
    if np.any(m):
        emit_pos(base[m], find_partner_vec(ws[m], w, -1, L), vals[m])
    return out


def add_exact_geom_tail_hi_f(sum_vec, cur_vec, nxt_vec, label):
    """Higham outward-rounded geometric tail upper bound on sum_{k>=1} T^k cur_vec."""
    nz = nxt_vec > 0.0
    if not np.any(nz):
        return sum_vec
    if np.any(cur_vec[nz] == 0.0):
        raise ValueError(f"Zero cur in float geometric tail ({label})")
    ratios = np.nextafter(nxt_vec[nz] / cur_vec[nz], np.inf)
    gam = float(np.max(ratios))
    if not (0.0 <= gam < 1.0):
        raise ValueError(f"Geometric tail did not contract ({label}): gam={gam}")
    fac = float(np.nextafter(gam / np.nextafter(1.0 - gam, 0.0), np.inf))
    return add_hi(sum_vec, scalar_mul_hi(fac, cur_vec))


def solve_bw_and_3port_certified(
    w, G, p, q, need_upper, G1, P1, G0, P0, G2, P2_v2, P2_v0, need_A_lo=True, need_A_hi=True
):
    """Compute rigorous [lo, hi] enclosures for B_w(z) and (optionally) A_w(a, b) at exact rational z = p/q
    Memory-disciplined: builds V_2 only when A_w is requested, merges Case 2 after c=0, and chunks gluing."""
    t0 = time.time()
    if w == 1:
        zf = Fraction(p, q)
        bw_ex = zf * (1 + zf) / (1 - zf)
        bl = float(bw_ex)
        while Fraction(bl) > bw_ex:
            bl = float(np.nextafter(bl, 0.0))
        bh = float(bw_ex)
        while Fraction(bh) < bw_ex:
            bh = float(np.nextafter(bh, np.inf))
        A_lo = np.zeros((G, G), dtype=np.float64)
        A_hi = np.zeros((G, G), dtype=np.float64)
        for a in range(1, G + 1):
            za2 = zf ** (a + 2)
            for b in range(1, G + 1):
                val = za2 * (1 + zf - (zf**b)) / (1 - zf)
                fl = float(val)
                while Fraction(fl) > val:
                    fl = float(np.nextafter(fl, 0.0))
                fh = float(val)
                while Fraction(fh) < val:
                    fh = float(np.nextafter(fh, np.inf))
                A_lo[a - 1, b - 1] = fl
                A_hi[a - 1, b - 1] = fh
        return (
            bl,
            (bh if need_upper else None),
            (A_lo if need_A_lo else None),
            (A_hi if (need_upper and need_A_hi) else None),
            time.time() - t0,
        )

    assert G >= 2
    L = w + 1
    _, z_hi = z_interval(p, q)
    M0 = min(60, 20 + 2 * w)
    M1 = min(135, 35 + 6 * w)

    W0 = gen_words(L, 0)
    N0 = len(W0)
    rb0_mask = ((W0 >> (2 * w)) & 3) == 0
    rb0_w = W0[rb0_mask]
    rb0_idx = np.flatnonzero(rb0_mask).astype(np.int32)
    sh0_idx = np.searchsorted(W0, rb0_w << 2).astype(np.int32)
    ops0 = build_col_ops(W0, w)

    W1 = gen_words(L, 1)
    N1 = len(W1)
    rb1_mask = ((W1 >> (2 * w)) & 3) == 0
    rb1_w = W1[rb1_mask]
    rb1_idx = np.flatnonzero(rb1_mask).astype(np.int32)
    sh1_idx = np.searchsorted(W1, rb1_w << 2).astype(np.int32)
    ops1 = build_col_ops(W1, w)
    mir1_idx = np.searchsorted(rb1_w, mirror_words(rb1_w, w)).astype(np.int32)

    W2 = gen_words(L, 2)
    N2 = len(W2)
    rb2_mask = ((W2 >> (2 * w)) & 3) == 0
    rb2_w = W2[rb2_mask]
    rb2_idx = np.flatnonzero(rb2_mask).astype(np.int32)
    sh2_idx = np.searchsorted(W2, rb2_w << 2).astype(np.int32)
    ops2 = build_col_ops(W2, w, words0=W0) if w < 15 else None

    def checkpoint(msg):
        log(f"{w} {msg} {time.time() - t0:.2f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}")

    checkpoint("operators")

    # Precompute occupancy compression once per width w
    m0_arr, p0_arr, cnt0 = compress_occ(rb0_w, w)
    m1_arr, p1_arr, cnt1 = compress_occ(rb1_w, w)

    def glue_chunked(
        A_mat, U_arr, D_arr, m_arr, p_arr, cnt_arr, G_dict, P_dict, k_range, m_len_fn, mm, a_fn
    ):
        CHUNK = 256
        for k in k_range:
            m_len = m_len_fn(k)
            idx_k = np.flatnonzero(cnt_arr == m_len)
            if len(idx_k) == 0:
                continue
            u_masks = np.unique(m_arr[idx_k])
            col_all = np.searchsorted(u_masks, m_arr[idx_k])
            row_all = np.searchsorted(P_dict[k], p_arr[idx_k])
            n_p = len(P_dict[k])
            n_m_tot = len(u_masks)
            Gk = G_dict[k]
            for c0 in range(0, n_m_tot, CHUNK):
                c1 = min(c0 + CHUNK, n_m_tot)
                n_m = c1 - c0
                sel = (col_all >= c0) & (col_all < c1)
                if not np.any(sel):
                    continue
                ix = idx_k[sel]
                rr = row_all[sel]
                cc = col_all[sel] - c0
                U_blk = np.zeros((G, n_p * n_m), dtype=np.float64)
                D_blk = np.zeros((n_p, G * n_m), dtype=np.float64)
                U_blk[:, rr * n_m + cc] = U_arr[:, ix]
                for g in range(G):
                    D_blk[rr, g * n_m + cc] = D_arr[g, ix]
                GD = mm(Gk, D_blk)
                GD_mat = GD.reshape(n_p, G, n_m).transpose(1, 0, 2).reshape(G, n_p * n_m)
                A_mat = a_fn(A_mat, mm(U_blk, GD_mat.T))
        return A_mat

    def run_lower_int():
        nonlocal ops1, ops2

        mm = mm_lo
        s_fn = sum_lo
        a_fn = add_lo

        # 1. u0_rb = (I - T_0)^{-1} e_empty in bit-exact scaled int64 (lower bound)
        u0_i = np.zeros(len(rb0_w), dtype=np.int64)
        cur0 = np.zeros(len(rb0_w), dtype=np.int64)
        cur0[0] = SCALE_INT
        for _ in range(M0):
            assert int(cur0.max()) < (1 << 52)
            u0_i += cur0
            nxt0 = apply_row_int(cur0, sh0_idx, rb0_idx, ops0, N0, p, q, False)
            nxt0[0] = 0
            cur0 = nxt0
        u0_i += cur0

        # 2. f1_rb, b1_rb, F1_L in bit-exact scaled int64 (lower bound)
        v1_L, _ = attach_L_c0_int(u0_i, rb0_w, W1, w, p, q, False)
        v1_L_mid = apply_col_range_int(v1_L, ops1, N1, 1, w - 1, p, q, False)
        f1_i = apply_col_range_int(v1_L_mid, ops1, N1, w - 1, w, p, q, False)[rb1_idx]
        b1_i = f1_i[mir1_idx]

        F1_i = np.zeros(len(rb1_w), dtype=np.int64)
        cur1 = f1_i.copy()
        for _ in range(M1):
            assert int(cur1.max()) < (1 << 52)
            F1_i += cur1
            cur1 = apply_row_int(cur1, sh1_idx, rb1_idx, ops1, N1, p, q, False)
        F1_i += cur1

        assert int(u0_i.max()) < (1 << 52) and int(F1_i.max()) < (1 << 52)
        u0_f = u0_i.astype(np.float64) / SCALE_F
        F1_f = F1_i.astype(np.float64) / SCALE_F
        b1_f = b1_i.astype(np.float64) / SCALE_F

        # 3. B_w = B_same + 2 * B_lt
        nz_r = np.flatnonzero(v1_L_mid != 0)
        ws_r = W1[nz_r]
        vs_r_i = checked_floor_edge(v1_L_mid[nz_r], p, q)
        hr = (ws_r >> (2 * (w - 1))) & 3
        ar = (ws_r >> (2 * w)) & 3
        clr_r = ~((np.int64(3) << (2 * (w - 1))) | (np.int64(3) << (2 * w)))
        base_r = ws_r & clr_r
        m_mrg = (((hr == 3) & (ar == 0)) | ((hr == 0) & (ar == 3))) & (base_r == 0)
        b_same_int = sum(map(int, vs_r_i[m_mrg]))
        assert b_same_int < (1 << 52)
        B_same = float(b_same_int) / SCALE_F

        v2_w_l, v2_v_l = [], []
        m_00 = (hr == 0) & (ar == 0)
        if np.any(m_00):
            v2_w_l.append(base_r[m_00] | (np.int64(3) << (2 * (w - 1))))
            v2_v_l.append(vs_r_i[m_00])
        m_20 = (hr == 2) & (ar == 0)
        if np.any(m_20):
            pp = find_partner_vec(ws_r[m_20], w - 1, -1, L)
            v2_w_l.append((base_r[m_20] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)))
            v2_v_l.append(vs_r_i[m_20])
        m_02 = (hr == 0) & (ar == 2)
        if np.any(m_02):
            pp = find_partner_vec(ws_r[m_02], w, -1, L)
            v2_w_l.append((base_r[m_02] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)))
            v2_v_l.append(vs_r_i[m_02])

        if v2_w_l:
            g2_w = np.concatenate(v2_w_l)
            g2_vi = np.concatenate(v2_v_l)
            m2_a, p2_a, cnt2 = compress_occ(g2_w, w)
            for k in range(w // 2):
                m_len = 2 * k + 2
                i2 = np.flatnonzero(cnt2 == m_len)
                i0 = np.flatnonzero(cnt0 == m_len)
                if len(i2) == 0 or len(i0) == 0:
                    continue
                u_masks = np.unique(m0_arr[i0])
                Y = np.zeros((len(P2_v0[k]), len(u_masks)), dtype=np.float64)
                Y[np.searchsorted(P2_v0[k], p0_arr[i0]), np.searchsorted(u_masks, m0_arr[i0])] = u0_f[i0]
                X_i = np.zeros((len(P2_v2[k]), len(u_masks)), dtype=np.int64)
                scatter(
                    X_i,
                    (np.searchsorted(P2_v2[k], p2_a[i2]), np.searchsorted(u_masks, m2_a[i2])),
                    g2_vi[i2],
                )
                assert int(X_i.max()) < (1 << 52)
                X = X_i.astype(np.float64) / SCALE_F
                GY = mm(G2[k], Y)
                B_same = float(a_fn(B_same, s_fn(GY * X)))

        B_lt = 0.0
        for k in range((w + 1) // 2):
            m_len = 2 * k + 1
            i1 = np.flatnonzero(cnt1 == m_len)
            if len(i1) == 0:
                continue
            u_masks = np.unique(m1_arr[i1])
            col = np.searchsorted(u_masks, m1_arr[i1])
            row = np.searchsorted(P1[k], p1_arr[i1])
            X = np.zeros((len(P1[k]), len(u_masks)), dtype=np.float64)
            Y = np.zeros((len(P1[k]), len(u_masks)), dtype=np.float64)
            X[row, col] = F1_f[i1]
            Y[row, col] = b1_f[i1]
            GY = mm(G1[k], Y)
            B_lt = float(a_fn(B_lt, s_fn(GY * X)))
        Bw = float(a_fn(B_same, 2.0 * B_lt))
        checkpoint("B")
        del X, Y, GY, u0_i, u0_f, F1_f, b1_f, nz_r, ws_r, vs_r_i, base_r, v2_w_l, v2_v_l
        if not need_A_lo:
            return Bw, None

        # 4. 3-port A_w Case 1 (y_L <= a - 1) in bit-exact scaled int64
        v1_tmp = np.zeros(N1, dtype=np.int64)
        v1_tmp[sh1_idx] = F1_i
        v1_tmp = apply_col_range_int(v1_tmp, ops1, N1, 0, w - 1, p, q, False)
        u0_y0 = attach_R_lastcol_int(
            v1_tmp, W1, w, p, q, False, "v1_pair_to_v0", rb0_w
        ) + attach_R_lastcol_int(v1_L_mid, W1, w, p, q, False, "v1_pair_to_v0", rb0_w)
        cur_u0 = u0_y0
        cur_u1 = b1_i.copy()

        U0_bot = np.zeros((G, len(rb0_w)), dtype=np.float64)
        U1_bot_i = np.zeros((G, len(rb1_w)), dtype=np.int64)
        for a in range(1, G + 1):
            assert int(cur_u0.max()) < (1 << 52)
            U0_bot[a - 1] = cur_u0.astype(np.float64) / SCALE_F
            U1_bot_i[a - 1] = cur_u1
            if a < G:
                nxt_u0 = apply_row_int(cur_u0, sh0_idx, rb0_idx, ops0, N0, p, q, False)
                _, inj_v0 = attach_L_c0_int(
                    cur_u1,
                    rb1_w,
                    None,
                    w,
                    p,
                    q,
                    False,
                    forbid_star_merge=True,
                    pair_stars_to_v0=True,
                    W0_target=W0,
                )
                inj_v0 = apply_col_range_int(inj_v0, ops0, N0, 1, w, p, q, False)[rb0_idx]
                cur_u0 = nxt_u0 + inj_v0
                cur_u1 = apply_row_int(cur_u1, sh1_idx, rb1_idx, ops1, N1, p, q, False)

        D0_top = np.zeros((G, len(rb0_w)), dtype=np.float64)
        for b in range(1, G + 1):
            v1_t = np.zeros(N1, dtype=np.int64)
            v1_t[sh1_idx] = U1_bot_i[b - 1]
            v1_t = apply_col_range_int(v1_t, ops1, N1, 0, w - 1, p, q, False)
            d0_i = attach_R_lastcol_int(v1_t, W1, w, p, q, False, "v1_pair_to_v0", rb0_w)
            assert int(d0_i.max()) < (1 << 52)
            D0_top[b - 1] = d0_i.astype(np.float64) / SCALE_F

        A_mat = np.zeros((G, G), dtype=np.float64)
        A_mat = glue_chunked(
            A_mat,
            U0_bot,
            D0_top,
            m0_arr,
            p0_arr,
            cnt0,
            G0,
            P0,
            range(1, w // 2 + 1),
            lambda k: 2 * k,
            mm,
            a_fn,
        )
        del U0_bot, D0_top, v1_t, F1_i, cur1, cur_u0, cur_u1, u0_y0, inj_v0, nxt_u0
        checkpoint("A0")
        if w >= 15:
            assert not need_upper
            ops1 = None
            ops2 = build_col_ops(W2, w, words0=W0)
            checkpoint("ops2")

        # 5. 3-port A_w Case 2 (y_L >= a) in bit-exact scaled int64 (MERGED after c = 0 -> 2x faster!)
        c2_gt, c0_gt = attach_R_lastcol_int(
            v1_tmp, W1, w, p, q, False, "v1_to_v2_and_mrg0", (rb2_w, rb0_w)
        )
        c2_eq, c0_eq = attach_R_lastcol_int(
            v1_L_mid, W1, w, p, q, False, "v1_to_v2_and_mrg0", (rb2_w, rb0_w)
        )
        cur2 = c2_gt + c2_eq
        cur0_c2 = c0_gt + c0_eq

        del c2_gt, c2_eq, c0_gt, c0_eq, v1_tmp, v1_L_mid, v1_L, b1_i, f1_i
        D1_top = np.zeros((G, len(rb1_w)), dtype=np.float64)
        for b in range(1, G + 1):
            v2_r = np.zeros(N2, dtype=np.int64)
            v2_r[sh2_idx] = cur2
            v0_r = np.zeros(N0, dtype=np.int64)
            v0_r[sh0_idx] = cur0_c2
            # Step c = 0 on (v0_r, v2_r)
            s0, zs0, zd0 = ops0[0]
            n0 = exact_bincount_mul(v0_r, zs0, zd0, N0, p, q, False)
            n0[s0] += v0_r[s0]
            s2, zs2, zd2, ms, md0 = ops2[0]
            n2 = exact_bincount_mul(v2_r, zs2, zd2, N2, p, q, False)
            n2[s2] += v2_r[s2]
            if len(ms):
                n0 += exact_bincount_mul(v2_r, ms, md0, N0, p, q, False)
            # Inject L at c = 0 and merge immediately (exact linearity!)
            v2_inj, v0_inj = attach_L_c0_int(
                U1_bot_i[b - 1],
                rb1_w,
                W2,
                w,
                p,
                q,
                False,
                forbid_star_merge=False,
                pair_stars_to_v0=False,
                W0_target=W0,
            )
            v0_tot = n0 + v0_inj
            v2_tot = n2 + v2_inj
            # Run c = 1..w-2 ONCE on merged (v0_tot, v2_tot)
            for c in range(1, w - 1):
                s0, zs0, zd0 = ops0[c]
                n0 = exact_bincount_mul(v0_tot, zs0, zd0, N0, p, q, False)
                n0[s0] += v0_tot[s0]
                s2, zs2, zd2, ms, md0 = ops2[c]
                n2 = exact_bincount_mul(v2_tot, zs2, zd2, N2, p, q, False)
                n2[s2] += v2_tot[s2]
                if len(ms):
                    n0 += exact_bincount_mul(v2_tot, ms, md0, N0, p, q, False)
                v0_tot, v2_tot = n0, n2
            d1_i = attach_R_lastcol_int(
                v0_tot, W0, w, p, q, False, "v0_to_v1", rb1_w
            ) + attach_R_lastcol_int(v2_tot, W2, w, p, q, False, "v2_pair_r_to_v1", rb1_w)
            assert int(d1_i.max()) < (1 << 52)
            D1_top[b - 1] = d1_i.astype(np.float64) / SCALE_F

            if b < G:
                s0, zs0, zd0 = ops0[w - 1]
                n0 = exact_bincount_mul(v0_tot, zs0, zd0, N0, p, q, False)
                n0[s0] += v0_tot[s0]
                s2, zs2, zd2, ms, md0 = ops2[w - 1]
                n2 = exact_bincount_mul(v2_tot, zs2, zd2, N2, p, q, False)
                n2[s2] += v2_tot[s2]
                if len(ms):
                    n0 += exact_bincount_mul(v2_tot, ms, md0, N0, p, q, False)
                cur2 = n2[rb2_idx]
                cur0_c2 = n0[rb0_idx]

        if w >= 15:
            ops2 = None
        del v2_r, v0_r, v2_tot, v0_tot, v2_inj, v0_inj, n0, n2, cur2, cur0_c2
        checkpoint("A1")
        # The integers are no longer used. Reuse the same storage one
        # row at a time to bound peak memory during the last gluing.
        assert 0 <= int(U1_bot_i.min()) and int(U1_bot_i.max()) < (1 << 52)
        U1_bot_f = U1_bot_i.view(np.float64)
        for row in range(G):
            U1_bot_f[row] = U1_bot_i[row].astype(np.float64) / SCALE_F
        del U1_bot_i
        A_mat = glue_chunked(
            A_mat,
            U1_bot_f,
            D1_top,
            m1_arr,
            p1_arr,
            cnt1,
            G1,
            P1,
            range((w + 1) // 2),
            lambda k: 2 * k + 1,
            mm,
            a_fn,
        )
        return Bw, A_mat

    def run_upper_hi_f():
        mm = mm_hi
        s_fn = sum_hi
        a_fn = add_hi

        # 1. u0_rb upper bound in Higham outward-rounded float64 + exact geometric tail
        u0_f = np.zeros(len(rb0_w), dtype=np.float64)
        cur0 = np.zeros(len(rb0_w), dtype=np.float64)
        cur0[0] = 1.0
        for _ in range(M0):
            u0_f = add_hi(u0_f, cur0)
            nxt0 = apply_row_hi_f(cur0, sh0_idx, rb0_idx, ops0, N0, z_hi)
            nxt0[0] = 0.0
            cur0 = nxt0
        u0_f = add_hi(u0_f, cur0)
        nxt0 = apply_row_hi_f(cur0, sh0_idx, rb0_idx, ops0, N0, z_hi)
        nxt0[0] = 0.0
        u0_f = add_exact_geom_tail_hi_f(u0_f, cur0, nxt0, f"V0 w={w}")

        # 2. f1_rb, b1_rb, F1_L upper bound + exact geometric tail
        v1_L, _ = attach_L_c0_hi_f(u0_f, rb0_w, W1, w, z_hi)
        v1_L_mid = apply_col_range_hi_f(v1_L, ops1, N1, 1, w - 1, z_hi)
        f1_f = apply_col_range_hi_f(v1_L_mid, ops1, N1, w - 1, w, z_hi)[rb1_idx]
        b1_f = f1_f[mir1_idx]

        F1_f = np.zeros(len(rb1_w), dtype=np.float64)
        cur1 = f1_f.copy()
        for _ in range(M1):
            F1_f = add_hi(F1_f, cur1)
            cur1 = apply_row_hi_f(cur1, sh1_idx, rb1_idx, ops1, N1, z_hi)
        F1_f = add_hi(F1_f, cur1)
        nxt1 = apply_row_hi_f(cur1, sh1_idx, rb1_idx, ops1, N1, z_hi)
        F1_f = add_exact_geom_tail_hi_f(F1_f, cur1, nxt1, f"V1 w={w}")

        # 3. B_w upper bound
        nz_r = np.flatnonzero(v1_L_mid != 0.0)
        ws_r = W1[nz_r]
        vs_r_f = scalar_mul_hi(z_hi, v1_L_mid[nz_r])
        hr = (ws_r >> (2 * (w - 1))) & 3
        ar = (ws_r >> (2 * w)) & 3
        clr_r = ~((np.int64(3) << (2 * (w - 1))) | (np.int64(3) << (2 * w)))
        base_r = ws_r & clr_r
        m_mrg = (((hr == 3) & (ar == 0)) | ((hr == 0) & (ar == 3))) & (base_r == 0)
        B_same = s_fn(vs_r_f[m_mrg])

        v2_w_l, v2_v_l = [], []
        m_00 = (hr == 0) & (ar == 0)
        if np.any(m_00):
            v2_w_l.append(base_r[m_00] | (np.int64(3) << (2 * (w - 1))))
            v2_v_l.append(vs_r_f[m_00])
        m_20 = (hr == 2) & (ar == 0)
        if np.any(m_20):
            pp = find_partner_vec(ws_r[m_20], w - 1, -1, L)
            v2_w_l.append((base_r[m_20] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)))
            v2_v_l.append(vs_r_f[m_20])
        m_02 = (hr == 0) & (ar == 2)
        if np.any(m_02):
            pp = find_partner_vec(ws_r[m_02], w, -1, L)
            v2_w_l.append((base_r[m_02] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)))
            v2_v_l.append(vs_r_f[m_02])

        if v2_w_l:
            g2_w = np.concatenate(v2_w_l)
            g2_vf = np.concatenate(v2_v_l)
            m2_a, p2_a, cnt2 = compress_occ(g2_w, w)
            for k in range(w // 2):
                m_len = 2 * k + 2
                i2 = np.flatnonzero(cnt2 == m_len)
                i0 = np.flatnonzero(cnt0 == m_len)
                if len(i2) == 0 or len(i0) == 0:
                    continue
                u_masks = np.unique(m0_arr[i0])
                Y = np.zeros((len(P2_v0[k]), len(u_masks)), dtype=np.float64)
                Y[np.searchsorted(P2_v0[k], p0_arr[i0]), np.searchsorted(u_masks, m0_arr[i0])] = u0_f[i0]
                n_p2 = len(P2_v2[k])
                n_m = len(u_masks)
                flat = np.searchsorted(P2_v2[k], p2_a[i2]) * n_m + np.searchsorted(u_masks, m2_a[i2])
                X = (bins_upper(flat, weights=g2_vf[i2], minlength=n_p2 * n_m)).reshape(n_p2, n_m)
                GY = mm(G2[k], Y)
                B_same = float(a_fn(B_same, s_fn(GY * X)))

        B_lt = 0.0
        for k in range((w + 1) // 2):
            m_len = 2 * k + 1
            i1 = np.flatnonzero(cnt1 == m_len)
            if len(i1) == 0:
                continue
            u_masks = np.unique(m1_arr[i1])
            col = np.searchsorted(u_masks, m1_arr[i1])
            row = np.searchsorted(P1[k], p1_arr[i1])
            X = np.zeros((len(P1[k]), len(u_masks)), dtype=np.float64)
            Y = np.zeros((len(P1[k]), len(u_masks)), dtype=np.float64)
            X[row, col] = F1_f[i1]
            Y[row, col] = b1_f[i1]
            GY = mm(G1[k], Y)
            B_lt = float(a_fn(B_lt, s_fn(GY * X)))
        Bw = float(a_fn(B_same, 2.0 * B_lt))
        if not need_A_hi:
            return Bw, None

        # 4. 3-port A_w Case 1 upper bound
        v1_tmp = np.zeros(N1, dtype=np.float64)
        v1_tmp[sh1_idx] = F1_f
        v1_tmp = apply_col_range_hi_f(v1_tmp, ops1, N1, 0, w - 1, z_hi)
        cur_u0 = add_hi(
            attach_R_lastcol_hi_f(v1_tmp, W1, w, z_hi, "v1_pair_to_v0", rb0_w),
            attach_R_lastcol_hi_f(v1_L_mid, W1, w, z_hi, "v1_pair_to_v0", rb0_w),
        )
        cur_u1 = b1_f.copy()

        U0_bot = np.zeros((G, len(rb0_w)), dtype=np.float64)
        U1_bot = np.zeros((G, len(rb1_w)), dtype=np.float64)
        for a in range(1, G + 1):
            U0_bot[a - 1] = cur_u0
            U1_bot[a - 1] = cur_u1
            if a < G:
                nxt_u0 = apply_row_hi_f(cur_u0, sh0_idx, rb0_idx, ops0, N0, z_hi)
                _, inj_v0 = attach_L_c0_hi_f(
                    cur_u1,
                    rb1_w,
                    None,
                    w,
                    z_hi,
                    forbid_star_merge=True,
                    pair_stars_to_v0=True,
                    W0_target=W0,
                )
                inj_v0 = apply_col_range_hi_f(inj_v0, ops0, N0, 1, w, z_hi)[rb0_idx]
                cur_u0 = add_hi(nxt_u0, inj_v0)
                cur_u1 = apply_row_hi_f(cur_u1, sh1_idx, rb1_idx, ops1, N1, z_hi)

        D0_top = np.zeros((G, len(rb0_w)), dtype=np.float64)
        for b in range(1, G + 1):
            v1_t = np.zeros(N1, dtype=np.float64)
            v1_t[sh1_idx] = U1_bot[b - 1]
            v1_t = apply_col_range_hi_f(v1_t, ops1, N1, 0, w - 1, z_hi)
            D0_top[b - 1] = attach_R_lastcol_hi_f(v1_t, W1, w, z_hi, "v1_pair_to_v0", rb0_w)

        A_mat = np.zeros((G, G), dtype=np.float64)
        A_mat = glue_chunked(
            A_mat,
            U0_bot,
            D0_top,
            m0_arr,
            p0_arr,
            cnt0,
            G0,
            P0,
            range(1, w // 2 + 1),
            lambda k: 2 * k,
            mm,
            a_fn,
        )
        del U0_bot, D0_top

        # 5. 3-port A_w Case 2 upper bound (MERGED after c = 0 -> 2x faster!)
        c2_gt, c0_gt = attach_R_lastcol_hi_f(v1_tmp, W1, w, z_hi, "v1_to_v2_and_mrg0", (rb2_w, rb0_w))
        c2_eq, c0_eq = attach_R_lastcol_hi_f(v1_L_mid, W1, w, z_hi, "v1_to_v2_and_mrg0", (rb2_w, rb0_w))
        cur2 = add_hi(c2_gt, c2_eq)
        cur0_c2 = add_hi(c0_gt, c0_eq)

        D1_top = np.zeros((G, len(rb1_w)), dtype=np.float64)
        for b in range(1, G + 1):
            v2_r = np.zeros(N2, dtype=np.float64)
            v2_r[sh2_idx] = cur2
            v0_r = np.zeros(N0, dtype=np.float64)
            v0_r[sh0_idx] = cur0_c2
            s0, zs0, zd0 = ops0[0]
            n0 = higham_bincount_mul_hi(v0_r, zs0, zd0, N0, z_hi)
            n0[s0] = add_hi(n0[s0], v0_r[s0])
            s2, zs2, zd2, ms, md0 = ops2[0]
            n2 = higham_bincount_mul_hi(v2_r, zs2, zd2, N2, z_hi)
            n2[s2] = add_hi(n2[s2], v2_r[s2])
            if len(ms):
                n0 = add_hi(n0, higham_bincount_mul_hi(v2_r, ms, md0, N0, z_hi))
            v2_inj, v0_inj = attach_L_c0_hi_f(
                U1_bot[b - 1],
                rb1_w,
                W2,
                w,
                z_hi,
                forbid_star_merge=False,
                pair_stars_to_v0=False,
                W0_target=W0,
            )
            v0_tot = add_hi(n0, v0_inj)
            v2_tot = add_hi(n2, v2_inj)
            for c in range(1, w - 1):
                s0, zs0, zd0 = ops0[c]
                n0 = higham_bincount_mul_hi(v0_tot, zs0, zd0, N0, z_hi)
                n0[s0] = add_hi(n0[s0], v0_tot[s0])
                s2, zs2, zd2, ms, md0 = ops2[c]
                n2 = higham_bincount_mul_hi(v2_tot, zs2, zd2, N2, z_hi)
                n2[s2] = add_hi(n2[s2], v2_tot[s2])
                if len(ms):
                    n0 = add_hi(n0, higham_bincount_mul_hi(v2_tot, ms, md0, N0, z_hi))
                v0_tot, v2_tot = n0, n2
            D1_top[b - 1] = add_hi(
                attach_R_lastcol_hi_f(v0_tot, W0, w, z_hi, "v0_to_v1", rb1_w),
                attach_R_lastcol_hi_f(v2_tot, W2, w, z_hi, "v2_pair_r_to_v1", rb1_w),
            )

            if b < G:
                s0, zs0, zd0 = ops0[w - 1]
                n0 = higham_bincount_mul_hi(v0_tot, zs0, zd0, N0, z_hi)
                n0[s0] = add_hi(n0[s0], v0_tot[s0])
                s2, zs2, zd2, ms, md0 = ops2[w - 1]
                n2 = higham_bincount_mul_hi(v2_tot, zs2, zd2, N2, z_hi)
                n2[s2] = add_hi(n2[s2], v2_tot[s2])
                if len(ms):
                    n0 = add_hi(n0, higham_bincount_mul_hi(v2_tot, ms, md0, N0, z_hi))
                cur2 = n2[rb2_idx]
                cur0_c2 = n0[rb0_idx]

        A_mat = glue_chunked(
            A_mat,
            U1_bot,
            D1_top,
            m1_arr,
            p1_arr,
            cnt1,
            G1,
            P1,
            range((w + 1) // 2),
            lambda k: 2 * k + 1,
            mm,
            a_fn,
        )
        return Bw, A_mat

    B_lo, A_lo = run_lower_int()
    B_hi, A_hi = run_upper_hi_f() if need_upper else (None, None)
    return B_lo, B_hi, A_lo, A_hi, time.time() - t0


# ==============================================================================
# PART 2: RIGOROUS 3-CUT -> 3-CUT OPERATORS B^{(w)}_{33} (w = 1..8)
# ==============================================================================

EMPTY_B = -10
OPEN_L_B = -1
OPEN_R_B = -2


def build_B33_engine_exact(w, p, q):
    """Build the single-row transition blocks for B^{(w)}_{33} in EXACT Fraction arithmetic first,
    then bound the rounding of the stored values."""
    t0 = time.time()
    zf = Fraction(p, q)

    def step_row_from_state(state, l_op, r_op):
        slots, mrg = state
        st0 = list(slots) + [EMPTY_B]
        l_ray = st0[0]
        if l_op == "on":
            if l_ray != EMPTY_B:
                return {}
            st0[0] = w + 2
            st0[w + 2] = 0
        elif l_op == "off":
            if l_ray == EMPTY_B:
                return {}
            if l_ray in (OPEN_L_B, OPEN_R_B):
                st0[w + 2] = l_ray
            else:
                st0[w + 2] = l_ray
                st0[l_ray] = w + 2
            st0[0] = EMPTY_B
        elif l_op == "openL":
            if l_ray != EMPTY_B or mrg == 1 or (OPEN_L_B in slots):
                return {}
            st0[w + 2] = OPEN_L_B

        cur = {(tuple(st0), mrg): 0}
        for c in range(w):
            col_slot = c + 1
            nxt = {}
            for (st, mg), wt in cur.items():
                a = st[col_slot]
                h = st[w + 2]
                in_ends = []
                if a != EMPTY_B:
                    in_ends.append(a)
                if h != EMPTY_B:
                    in_ends.append(h)
                rt_opts = (1,) if (c == w - 1 and r_op != "none") else ((0,) if c == w - 1 else (0, 1))
                for go_up in (0, 1):
                    for go_rt in rt_opts:
                        deg = len(in_ends) + go_up + go_rt
                        if deg != 0 and deg != 2:
                            continue
                        if deg == 0:
                            ns = list(st)
                            ns[col_slot] = EMPTY_B
                            ns[w + 2] = EMPTY_B
                            key = (tuple(ns), mg)
                            assert key not in nxt
                            nxt[key] = wt
                            continue
                        nwt = wt + 1
                        ns = list(st)
                        ns[col_slot] = EMPTY_B
                        ns[w + 2] = EMPTY_B
                        outs = []
                        if go_up:
                            outs.append(col_slot)
                        if go_rt:
                            outs.append(w + 2)
                        nmg = mg
                        ok = True
                        if len(in_ends) == 2:
                            e1, e2 = in_ends
                            if a == w + 2 and h == col_slot:
                                ok = False
                            elif (e1 == OPEN_L_B and e2 == OPEN_R_B) or (
                                e1 == OPEN_R_B and e2 == OPEN_L_B
                            ):
                                nmg = 1
                            elif e1 in (OPEN_L_B, OPEN_R_B) and e2 in (OPEN_L_B, OPEN_R_B):
                                ok = False
                            elif e1 in (OPEN_L_B, OPEN_R_B):
                                ns[e2] = e1
                            elif e2 in (OPEN_L_B, OPEN_R_B):
                                ns[e1] = e2
                            else:
                                if e1 == e2:
                                    ok = False
                                else:
                                    ns[e1] = e2
                                    ns[e2] = e1
                        elif len(in_ends) == 1:
                            e1 = in_ends[0]
                            o1 = outs[0]
                            if e1 in (OPEN_L_B, OPEN_R_B):
                                ns[o1] = e1
                            else:
                                ns[o1] = e1
                                ns[e1] = o1
                        else:
                            o1, o2 = outs
                            ns[o1] = o2
                            ns[o2] = o1
                        if not ok:
                            continue
                        key = (tuple(ns), nmg)
                        assert key not in nxt
                        nxt[key] = nwt
            cur = nxt

        out = {}
        for (st, mg), wt in cur.items():
            h_out = st[w + 2]
            r_ray = st[w + 1]
            ns = list(st[: w + 2])
            nmg = mg
            if r_op == "none":
                if h_out != EMPTY_B:
                    continue
            elif r_op == "on":
                if r_ray != EMPTY_B or h_out == EMPTY_B:
                    continue
                if h_out in (OPEN_L_B, OPEN_R_B):
                    ns[w + 1] = h_out
                else:
                    ns[w + 1] = h_out
                    ns[h_out] = w + 1
            elif r_op == "off":
                if r_ray == EMPTY_B or h_out == EMPTY_B:
                    continue
                if h_out == w + 1 and r_ray == w + 2:
                    continue
                ns[w + 1] = EMPTY_B
                e1, e2 = r_ray, h_out
                if (e1 == OPEN_L_B and e2 == OPEN_R_B) or (e1 == OPEN_R_B and e2 == OPEN_L_B):
                    nmg = 1
                elif e1 in (OPEN_L_B, OPEN_R_B) and e2 in (OPEN_L_B, OPEN_R_B):
                    continue
                elif e1 in (OPEN_L_B, OPEN_R_B):
                    ns[e2] = e1
                elif e2 in (OPEN_L_B, OPEN_R_B):
                    ns[e1] = e2
                else:
                    if e1 == e2:
                        continue
                    ns[e1] = e2
                    ns[e2] = e1
            elif r_op == "openR":
                if r_ray != EMPTY_B or h_out == EMPTY_B or mg == 1 or (OPEN_R_B in st[: w + 2]):
                    continue
                if h_out == OPEN_L_B:
                    nmg = 1
                elif h_out == OPEN_R_B:
                    continue
                else:
                    ns[h_out] = OPEN_R_B
            key = (tuple(ns), nmg)
            assert key not in out
            out[key] = wt
        return out

    INIT = (tuple([EMPTY_B] * (w + 2)), 0)
    DONE = (tuple([EMPTY_B] * (w + 2)), 1)
    ops_all = [
        ("none", "none"),
        ("on", "none"),
        ("off", "none"),
        ("openL", "none"),
        ("none", "on"),
        ("none", "off"),
        ("none", "openR"),
        ("on", "on"),
        ("on", "off"),
        ("on", "openR"),
        ("off", "on"),
        ("off", "off"),
        ("off", "openR"),
        ("openL", "on"),
        ("openL", "off"),
        ("openL", "openR"),
    ]
    smap = {INIT: 0}
    slist = [INIT]
    raw_edges = {op: [] for op in ops_all}
    idx = 0
    while idx < len(slist):
        st = slist[idx]
        for op in ops_all:
            res = step_row_from_state(st, op[0], op[1])
            for nst, wt in res.items():
                if nst not in smap:
                    smap[nst] = len(slist)
                    slist.append(nst)
                raw_edges[op].append((idx, smap[nst], wt))
        idx += 1

    # Each sector fixes whether the exterior wires are occupied and
    # whether the two unpaired endpoints have entered the horizontal sweep.
    def sector(st):
        slots, joined = st
        return (
            slots[0] != EMPTY_B,
            slots[-1] != EMPTY_B,
            bool(joined or OPEN_L_B in slots),
            bool(joined or OPEN_R_B in slots),
        )

    sizes, labels, local = {}, [], []
    for st in slist:
        c = sector(st)
        labels.append(c)
        local.append(sizes.get(c, 0))
        sizes[c] = sizes.get(c, 0) + 1
    weights = [zf**e for e in range(w + 1)]
    approx = [float(v) for v in weights]
    # Relative error at most 2u. Include that uncertainty in each
    # interval dot product instead of keeping two copies of every block.
    for v, a in zip(weights, approx):
        assert abs(Fraction(a) - v) <= Fraction(1, 2**52) * v
    blocks = {}
    for op, edges in raw_edges.items():
        for u, v, wt in edges:
            a, b = labels[u], labels[v]
            key = (a, b, *op)
            if key not in blocks:
                shape = (sizes[b], sizes[a])
                blocks[key] = np.zeros(shape)
            matrix = blocks[key]
            i, j = local[v], local[u]
            # Incoming and outgoing vertical bits fix all horizontal edges.
            assert matrix[i, j] == 0
            matrix[i, j] = approx[wt]

    log(f"  w={w}: {len(slist)} states, largest sector {max(sizes.values())}, {time.time() - t0:.2f}s")
    return sizes, blocks, local[smap[INIT]], local[smap[DONE]]


class Strip:
    """Row transfer with a bottom pair on the left, and either exit orientation.

    The first two phase indices count the left and right ports already used.
    Parallel matrix columns hold possible gaps between consecutive ports.
    """

    def __init__(self, engine, kind, G, up):
        sizes, blocks, first, last = engine
        self.G = G
        self.up = up
        left = ["on", "off", "openL"]
        right = ["openR", "on", "off"] if kind == "TT" else ["on", "off", "openR"]

        def label(i, j):
            return (i == 1, j == (2 if kind == "TT" else 1), i == 3, j >= (1 if kind == "TT" else 3))

        self.ops = {}
        self.sizes = {(i, j): sizes[label(i, j)] for i in range(4) for j in range(4)}
        # (i,j,a,b) advances from (i,j) to (i+a,j+b).
        for i, j in self.sizes:
            for a in range(1 + int(i < 3)):
                for b in range(1 + int(j < 3)):
                    key = (
                        label(i, j),
                        label(i + a, j + b),
                        left[i] if a else "none",
                        right[j] if b else "none",
                    )
                    if key in blocks:
                        M = blocks[key]
                    else:
                        M = np.zeros((self.sizes[i + a, j + b], self.sizes[i, j]))
                    self.ops[i, j, a, b] = M

        self.mm = mm = mm_hi if up else mm_lo
        self.add = add_hi if up else add_lo

        def outside(i, j, k):
            T = self.ops[i, j, 0, 0].copy()
            T[k, k] = 0.0  # no empty rows beyond the support
            e = np.zeros(len(T))
            e[k] = 1
            return geom_series_rig(T.T if i else T, e, 70, up, "outer")

        self.start = outside(0, 0, first)
        self.finish = outside(3, 3, last)
        self.from_left = np.zeros((G, self.sizes[1, 0]))
        self.from_right = np.zeros((G, self.sizes[2, 3]))
        M = self.ops
        self.from_left[0] = mm(M[0, 0, 1, 0], self.start[:, None]).ravel()
        self.from_right[0] = mm(M[2, 3, 1, 0].T, self.finish[:, None]).ravel()
        for k in range(1, G):
            self.from_left[k] = mm(self.from_left[k - 1 : k], M[1, 0, 0, 0].T)[0]
            self.from_right[k] = mm(self.from_right[k - 1 : k], M[2, 3, 0, 0])[0]
        self.low = mm(self.from_left, M[1, 0, 1, 0].T)
        self.high = mm(self.from_right, M[1, 3, 1, 0])

    def apply(self, X):
        mm, add, M, G = self.mm, self.add, self.ops, self.G
        # Below all right ports. Left gap arrays are indexed by elapsed
        # distance since the first port or remaining distance to the third.
        L = mm(X.T, self.low)
        H = mm(X, self.high)
        for k in range(G - 2, -1, -1):
            L[k] = add(L[k], mm(L[k + 1 : k + 2], M[2, 0, 0, 0].T)[0])
            H[k] = add(H[k], mm(H[k + 1 : k + 2], M[1, 3, 0, 0])[0])
        post = geom_series_rig(M[3, 0, 0, 0], mm(M[2, 0, 1, 0], L[:1].T).ravel(), 90, self.up, "post")
        pre = geom_series_rig(M[0, 3, 0, 0].T, mm(M[0, 3, 1, 0].T, H[:1].T).ravel(), 90, self.up, "pre")

        def forward(v, j, b):
            a, d, e, f = v
            r = mm(a[None, :], M[0, j, 0, b].T)[0]
            s = np.empty((G, self.sizes[1, j + b]))
            s[0] = mm(a[None, :], M[0, j, 1, b].T)[0]
            s[1:] = mm(d[:-1], M[1, j, 0, b].T)
            t = mm(X.T, mm(d, M[1, j, 1, b].T))
            t[:-1] = add(t[:-1], mm(e[1:], M[2, j, 0, b].T))
            u = add(mm(f[None, :], M[3, j, 0, b].T), mm(e[:1], M[2, j, 1, b].T))[0]
            return r, s, t, u

        def backward(v, j, b):
            a, d, e, f = v
            r = add(mm(a[None, :], M[0, j, 0, b]), mm(d[:1], M[0, j, 1, b]))[0]
            s = mm(mm(X, e), M[1, j, 1, b])
            s[:-1] = add(s[:-1], mm(d[1:], M[1, j, 0, b]))
            t = np.empty((G, self.sizes[2, j]))
            t[0] = mm(f[None, :], M[2, j, 1, b])[0]
            t[1:] = mm(e[:-1], M[2, j, 0, b])
            u = mm(f[None, :], M[3, j, 0, b])[0]
            return r, s, t, u

        v = forward((self.start, self.from_left, L, post), 0, 1)
        w = backward((pre, H, self.from_right, self.finish), 2, 1)
        D = sum(self.sizes[i, 2] * m for i, m in enumerate([1, G, G, 1]))
        U, V = np.empty((G, D)), np.empty((G, D))
        for k in range(G):
            U[k] = np.concatenate([a.ravel() for a in forward(v, 1, 1)])
            V[k] = np.concatenate([a.ravel() for a in w])
            if k + 1 < G:
                v = forward(v, 1, 0)
                w = backward(w, 2, 0)
        return mm(U, V.T)


def geom_series_rig(T_mat, v0, n_iters, round_up, label, reach=None):
    """Rigorous lower/upper bound on sum_{k>=0} T^k v0 for nonnegative T_mat and v0
    Restricts to exact algebraic reachable subspace `reach`.
    If round_up=True, certifies (I - T) y >= m > 0 for an explicit positive witness y > 0,
    proving rho(T) < 1 and (I - T)^{-1} r <= alpha * y where alpha = max_i (r_i / m_i) rounded up"""
    mm = mm_hi if round_up else mm_lo
    a_fn = add_hi if round_up else add_lo
    if reach is not None:
        T_sub = T_mat[np.ix_(reach, reach)]
        v_sub = v0[reach].copy()
    else:
        T_sub = T_mat
        v_sub = v0.copy()
    s_sub = np.zeros_like(v_sub)
    cur = v_sub
    for _ in range(n_iters):
        s_sub = a_fn(s_sub, cur)
        cur = mm(T_sub, cur.reshape(-1, 1)).ravel()
    if round_up:
        # Remaining tail is sum_{k>=0} T_sub^k cur = (I - T_sub)^{-1} cur.
        # Construct positive witness y approx (I - T_sub)^{-1} 1 and certify m = y - T_sub y > 0
        m_dim = len(v_sub)
        ones = np.ones(m_dim, dtype=np.float64)
        y = np.linalg.solve(np.eye(m_dim, dtype=np.float64) - T_sub, ones)
        if not np.all(y > 0.0):
            raise ValueError(f"B33 Neumann witness not strictly positive ({label})")
        Ty_hi = mm_hi(T_sub, y.reshape(-1, 1)).ravel()
        margin = sub_lo(y, Ty_hi)
        if not np.all(margin > 0.0):
            raise ValueError(
                f"B33 Neumann witness failed certification ({label}): min_margin={float(np.min(margin))}"
            )
        # cur <= alpha * margin <= alpha * (I - T_sub) y => (I - T_sub)^{-1} cur <= alpha * y
        alpha = float(np.max(np.nextafter(cur / margin, np.inf)))
        s_sub = add_hi(s_sub, scalar_mul_hi(alpha, y))
    else:
        s_sub = a_fn(s_sub, cur)
    if reach is not None:
        out = np.zeros_like(v0)
        out[reach] = s_sub
        return out
    return s_sub


def refill(P_lo, A_hi, glue):
    """Sum long and tall detours at each boundary, including simultaneous ones."""
    z = Fraction(P_NUM, Q_DEN)
    test_z = Fraction(5, 12)
    assert z < test_z and G_MAX == 80
    m = {}
    for w in range(1, 15):
        if 2 <= w <= 7:
            _, _, _, high, _ = solve_bw_and_3port_certified(
                w, G_MAX, test_z.numerator, test_z.denominator, True, *glue,
                need_A_lo=False, need_A_hi=True)
        for a in range(1, 7):
            if w == 1:
                far = z ** (a + 2) * (1 + z - z**80) / (1 - z)
            elif w <= 7:
                far = Fraction(P_lo[w][a-1, -1]) - (z / test_z)**80 * Fraction(high[a-1, -1])
            else:
                far = 0
            m[a, w] = [Fraction(p) for p in P_lo[w][a-1]] + [max(0, far)]

    def bundle(a, start=1):
        return [sum(m[a, w][b] for w in range(start, 15)) for b in range(81)]

    old = [Fraction(p) for p in A_hi[1][0]] + [z**3 * (1 + z) / (1 - z)]
    replace = min(v / h for v, h in zip(bundle(1, 2), old))
    unit = min(bundle(1))
    # Every exposed outer endpoint can move up to five extra steps.
    reach = [sum(z**i * v[i] for i in range(6))
             for v in zip(*(bundle(a) for a in range(1, 7)))]
    # For five crossings the initial added column can itself be
    # extended by a unit detour on either arc, or on an extra edge.
    both = sum(z**(5 + 2*(i+j)) * (1 + (2+i+j)*unit)
               for i in range(6) for j in range(6))
    gains = (
        replace,
        3 * unit,
        2 * unit + min(bundle(2)) / z,
        unit + min(reach[2:]) + z**5,
        2 * min(reach) + both,
    )
    log("  gains by boundary type " + " ".join(f"{float(t):.9g}" for t in gains))
    assert min(gains) > Fraction(311, 1024)
    return 1335 / 1024


def certify_tail(A_lo, A_hi, P_lo, P_hi, S_small_lo, X, gain):
    """Return a certified lower bound on the total irreducible mass."""
    H, K, C = 14, 8, 7
    assert G_MAX == 80 and W_MAX == 15
    assert X.shape == (G_MAX, G_MAX) and np.isfinite(X).all() and np.min(X) > 0
    assert X.max() < 1
    t0 = time.monotonic()
    engines = {}
    for u in range(1, K + 1):
        E = build_B33_engine_exact(u, P_NUM, Q_DEN)
        for up in (False, True):
            engines[u, up] = (Strip(E, "TT", G_MAX, up), Strip(E, "TB", G_MAX, up))
        del E
    zero = np.zeros_like(X)

    def J(u, x, up):
        # Input is a FIXED nonnegative table, also used for the subtrahend.
        assert np.min(x) >= 0 and np.isfinite(x).all()
        if not x.any():
            return zero
        tt, tb = engines[u, up]
        value = (add_hi if up else add_lo)(tt.apply(x), tb.apply(x).T)
        if up:
            ps, aa, dot, times, plus, minus = P_lo, A_lo, dot_prod_lo, scalar_mul_lo, add_lo, sub_hi
        else:
            ps, aa, dot, times, plus, minus = P_hi, A_hi, dot_prod_hi, scalar_mul_hi, add_hi, sub_lo
        bad = zero
        for k in range(1, u):
            bad = plus(bad, times(2.0 * dot(ps[k].T, x), aa[u - k]))
        result = minus(value, bad)
        assert np.isfinite(result).all() and np.min(result) >= 0
        return result

    # First selected cut in [7,15]. J ignores intermediate selected cuts.
    # Only gaps at most 60 on both sides are directly counted at width 15.
    rl = []
    rh = []
    for j in range(K + 1):
        lo = P_lo[C + j]
        hi = P_hi[C + j] if j < K else None
        for i in range(j):
            lo = sub_lo(lo, J(j - i, rh[i], True))
            if j < K:
                hi = sub_hi(hi, J(j - i, rl[i], False))
        rl.append(lo)
        if j < K:
            assert np.all(lo <= hi)
            rh.append(hi)
    log(f"  first-cut lower mass at width 15 = {rl[K].sum():.10f}, seconds {time.monotonic() - t0:.2f}")

    # Group all last spacings using a triangular convolution. The virtual
    # differences may be signed. Never pass a signed array to a positive
    # transfer. Round each signed addition/subtraction with nextafter.
    def signed_J(u, x, up):
        pos = J(u, np.maximum(0.0, x), up)
        if np.min(x) >= 0:
            return pos
        neg = J(u, np.maximum(0.0, -x), not up)
        return np.nextafter(pos - neg, np.inf if up else -np.inf)

    U = {}
    v = X
    for u in range(1, K + 1):
        v = add_lo(v, P_lo[H + 1 - u])
        U[u] = v
    dl = {}
    dh = {}
    # Enlarge only the residual source on the right of the seam.
    refill_source = scalar_mul_lo(gain, rl[K])
    y = refill_source
    for j in range(K, 0, -1):
        lo = hi = U[j]
        for k in range(j + 1, K + 1):
            lo = np.nextafter(lo - signed_J(k - j, dh[k], True), -np.inf)
            hi = np.nextafter(hi - signed_J(k - j, dl[k], False), np.inf)
        assert np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo <= hi)
        dl[j] = lo
        dh[j] = hi
        y = np.nextafter(y + signed_J(j, lo, False), -np.inf)
    assert np.isfinite(y).all()

    # y <= b + F X. The two simple terms below give an independent
    # lower bound on b. Choose lambda by exact dyadic rational tests.
    source = add_lo(refill_source, J(1, P_lo[H], False))
    scale = Fraction(1)
    assert np.isfinite(source).all() and np.min(source) >= 0
    for idx in np.flatnonzero(y <= X):
        a, c, b = map(Fraction, (X.flat[idx], y.flat[idx], source.flat[idx]))
        if b <= 0:
            raise ArithmeticError("missing strict comparison source")
        scale = min(scale, b / (b + a - c))
    scale *= Fraction((1 << 32) - 1, 1 << 32)
    assert 0 < scale < 1
    for a, c, b in zip(X.flat, y.flat, source.flat):
        assert (1 - scale) * Fraction(b) + scale * Fraction(c) > scale * Fraction(a)
    log("  checked all 6400 strict subsolution inequalities")
    log(
        f"  minimum relative excess {float(np.min(y / X) - 1):.12g}, certified scale {float(scale):.12g}"
    )

    # Join at first selected cut. We count full spans >= 16, each exactly
    # once if represented. For the other side use widths through 14 and
    # the certified multiple of X for all larger widths.
    def pair(a, b):
        return 2 * Fraction(dot_prod_lo(a, b.T))

    base = S_small_lo
    tail = Fraction(0)
    for j, r in enumerate(rl):
        for i in range(W_MAX + 1 - C - j, H + 1):
            base += pair(r, P_lo[i])
        tail += pair(r, X)
    result = base + scale * tail
    log(
        f"  short part {float(base):.12g}, long part {float(scale * tail):.12g}, seconds {time.monotonic() - t0:.2f}"
    )
    log(f"  mass floor in units of 1e-12 = {result * 10**12 // 1}")
    return result


def main():
    if not __debug__:
        raise RuntimeError("Run without optimization to retain all checks")
    assert np.finfo(np.float64).eps == 2 * EPS_U and np.nextafter(0.0, 1.0) > 0
    t_start = time.time()
    log(
        f"=== Square-Lattice SAW Certified Lower Bound: z = {P_NUM}/{Q_DEN} (mu_lo = {Q_DEN / P_NUM:.6f}), W={W_MAX}, G={G_MAX} ==="
    )

    G1, P1, G0, P0, G2, P2_v2, P2_v0 = build_all_gluing_matrices(7)
    log(f"[Init] Built exact Catalan gluing matrices ({time.time() - t_start:.2f}s)")

    # Both endpoints through width 14. Only lower estimates at 15.
    B_lo, B_hi = {}, {}
    A_lo, A_hi = {}, {}
    I_lo_f, I_hi_f = {}, {}
    P_lo, P_hi = {}, {}

    for w in range(1, W_MAX + 1):
        need_hi = w < W_MAX
        need_A_lo = True
        need_A_hi = w < W_MAX
        side = G_MAX if w < 15 else 60
        bl, bh, al, ah, dt = solve_bw_and_3port_certified(
            w,
            side,
            P_NUM,
            Q_DEN,
            need_hi,
            G1,
            P1,
            G0,
            P0,
            G2,
            P2_v2,
            P2_v0,
            need_A_lo=need_A_lo,
            need_A_hi=need_A_hi,
        )
        B_lo[w] = Fraction(bl)
        if need_hi:
            B_hi[w] = Fraction(bh)
            assert B_lo[w] <= B_hi[w], f"Inverted B enclosure at w={w}"
        if need_A_lo:
            A_lo[w] = al
        if need_A_hi:
            A_hi[w] = ah
            assert np.all(al <= ah), f"Inverted A enclosure at w={w}"

        if need_hi:
            il = B_lo[w] - sum(I_hi_f[k] * B_hi[w - k] for k in range(1, w))
            if il < 0:
                il = Fraction(0, 1)
            ih = B_hi[w] - sum(I_lo_f[k] * B_lo[w - k] for k in range(1, w))
            assert il <= ih
            I_lo_f[w] = il
            I_hi_f[w] = ih

        if need_A_lo:
            sub_hi_mat = np.zeros((side, side), dtype=np.float64)
            for k in range(1, w):
                ih_f = float(I_hi_f[k])
                while Fraction(ih_f) < I_hi_f[k]:
                    ih_f = float(np.nextafter(ih_f, np.inf))
                sub_hi_mat = add_hi(sub_hi_mat, scalar_mul_hi(ih_f, A_hi[w - k][:side, :side]))
            P_lo[w] = np.zeros((G_MAX, G_MAX))
            P_lo[w][:side, :side] = sub_lo(A_lo[w], sub_hi_mat)

        if need_A_hi:
            sub_lo_mat = np.zeros((G_MAX, G_MAX), dtype=np.float64)
            for k in range(1, w):
                il_f = float(I_lo_f[k])
                while Fraction(il_f) > I_lo_f[k]:
                    il_f = float(np.nextafter(il_f, 0.0))
                sub_lo_mat = add_lo(sub_lo_mat, scalar_mul_lo(il_f, A_lo[w - k]))
            P_hi[w] = sub_hi(A_hi[w], sub_lo_mat)
            assert np.all(P_lo[w] <= P_hi[w])

        gap_b = float(B_hi[w] - B_lo[w]) if need_hi else 0.0
        p_str = f"{np.sum(P_lo[w]):.6f}" if need_A_lo else "(recursive)"
        log(f"  [w={w:2d}] ({dt:5.2f}s) B_lo={float(B_lo[w]):.9f} (gap={gap_b:.2e}), sum(P_lo)={p_str}")

    # 3. Exact Fraction multiplier lower bound on S_small = sum_{i=1}^{W_MAX} I_i
    z = Fraction(P_NUM, Q_DEN)
    edge = z * (1 + z) / (1 - z) ** 2 - z**2 / ((1 - z**2) * (1 - z))
    width_two = 2 * z**4 * edge**2 / (1 - (z**2 / (1 - z)) ** 2)
    assert I_lo_f[2] <= width_two <= I_hi_f[2]
    q_mult = [Fraction(1, 1)]
    for k in range(1, W_MAX):
        qk = Fraction(1, 1) - sum(B_hi[j] * q_mult[k - j] for j in range(1, k + 1))
        if qk <= 0:
            raise ValueError(f"Non-positive multiplier q_{k} = {float(qk)}")
        q_mult.append(qk)
    S_small_lo = sum(q_mult[W_MAX - s] * B_lo[s] for s in range(1, W_MAX + 1))
    log(f"  small mass through width {W_MAX} about {float(S_small_lo):.10f}")

    assert len(WITNESS) == G_MAX**2 and min(WITNESS) > 0 and max(WITNESS) < 2**52
    trial = np.array(WITNESS, dtype=np.float64).reshape(G_MAX, G_MAX) / 2**52
    gain = refill(P_lo, A_hi, (G1, P1, G0, P0, G2, P2_v2, P2_v0))
    total = certify_tail(A_lo, A_hi, P_lo, P_hi, S_small_lo, trial, gain)
    if total <= 1:
        raise ArithmeticError("irreducible mass test failed")
    log(
        f"Finished in {time.time() - t_start:.2f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} KiB on Linux"
    )
    print(json.dumps({"interval": [str(Fraction(Q_DEN, P_NUM)), UPPER_STR]}))


# Arbitrary trial weights for the long halves, in row-major order at
# scale 2**52. The proof above checks every coordinate directly.
# fmt: off
WITNESS = (
    9200182090921, 12205315955018, 13908135297185, 15025391086560, 15827322100105, 16437268190324, 16920695818322, 17316231879797,
    17648391500291, 17933576345169, 18183208516574, 18405491446264, 18606454620597, 18790601889149, 18961331047370, 19121216555891,
    19272207570306, 19415771843993, 19553003717412, 19684707304888, 19811461840871, 19933673799119, 20051618703680, 20165474725454,
    20275349789177, 20381302981625, 20483361680814, 20581534749492, 20675822689385, 20766225137238, 20852746394401, 20935399050546,
    21014206347963, 21089203426320, 21160437761124, 21227968826723, 21291867370313, 21352214382967, 21409099671128, 21462620462598,
    21512879720168, 21559984564022, 21604044603736, 21645170246496, 21683471024472, 21719053908981, 21752021414534, 21782469705868,
    21810486279185, 21836147134546, 21859512980589, 21880623788845, 21899490164921, 21916078741236, 21930285580406, 21941883935999,
    21950416191046, 21954959262453, 21953599466423, 21942234748628, 21691501675976, 21664066133741, 21642678462635, 21625436406975,
    21610287573527, 21595706164675, 21580612288254, 21564195650477, 21545777651024, 21524716189516, 21500334732251, 21471857704672,
    21438335842520, 21398541633021, 21350801467066, 21292695810529, 21220470267723, 21127780216002, 21002857509362, 20821963629808,
    6106126082143, 8719423019847, 10426489963864, 11652923173980, 12589606658139, 13336577767697, 13952024925358, 14472336327984,
    14921533117772, 15316165747931, 15668037705020, 15985802001865, 16275938633538, 16543376931946, 16791907096269, 17024462518535,
    17243320370391, 17450248990564, 17646619316971, 17833491240063, 18011681667849, 18181818927490, 18344386504940, 18499758221184,
    18648226606973, 18790025401620, 18925347493735, 19054358799600, 19177208947815, 19294039211064, 19404988323307, 19510196381218,
    19609807414895, 19703970775553, 19792841680698, 19876581005583, 19955354640705, 20029332487282, 20098687129550, 20163592420189,
    20224221840139, 20280746868496, 20333335255845, 20382149192034, 20427343426802, 20469063215823, 20507441927718, 20542598350732,
    20574633168989, 20603624312726, 20629620265056, 20652629915055, 20672605973392, 20689416215042, 20702790344285, 20712215530547,
    20716720728765, 20714413604144, 20701461296652, 20669735261910, 20392455856423, 20346941335042, 20310096960830, 20278938554785,
    20250486519335, 20222516196613, 20193404871282, 20161879813602, 20126823223837, 20087132895546, 20041610899855, 19988853122084,
    19927112301851, 19854097250506, 19766640632092, 19660090790249, 19527091931341, 19354950065516, 19119695345858, 18772537633742,
    4705497586446, 7028647141889, 8672495929344, 9921868705821, 10917473903473, 11738670296349, 12434114343160, 13035451087083,
    13564229849108, 14035686523161, 14460931509077, 14848272714128, 15204047021620, 15533161788444, 15839459959412, 16125974775156,
    16395113287937, 16648792785468, 16888544881289, 17115596786419, 17330935740164, 17535360727492, 17729524214640, 17913965809590,
    18089139450370, 18255435048508, 18413195735874, 18562731256922, 18704328296639, 18838258183300, 18964782541911, 19084157147211,
    19196634490530, 19302465214509, 19401898736151, 19495183171990, 19582564828367, 19664287329716, 19740590451281, 19811708817673,
    19877870394293, 19939294914140, 19996192176845, 20048760165190, 20097183011058, 20141628636107, 20182245875288, 20219160973095,
    20252472824378, 20282246393507, 20308502969128, 20331205062861, 20350231541261, 20365334390804, 20376059174375, 20381590552736,
    20380439058835, 20369785622506, 20344050956669, 20298100685675, 19999960254555, 19940854311286, 19891512792304, 19848356917748,
    19807863335197, 19767357081212, 19724825032492, 19678624786166, 19627255948485, 19569189836092, 19502724330599, 19425829827334,
    19335948880272, 19229694323872, 19102341661719, 18946890168235, 18752173694974, 18498820073436, 18150345509300, 17662051433132,
    3920039968337, 6020794215414, 7588190416397, 8828681069645, 9849345150297, 10713149195455, 11460061909086, 12116852803238,
    12702221840751, 13229692547923, 13709330376447, 14148806010232, 14554077378232, 14929841913472, 15279846406400, 15607106232439,
    15914065268201, 16202716064776, 16474692384909, 16731342026354, 16973784940825, 17202960136302, 17419663703687, 17624579611613,
    17818304647191, 18001368359047, 18174248974748, 18337385816288, 18491188910116, 18636046201162, 18772328876462, 18900395056534,
    19020592297823, 19133259058885, 19238725414938, 19337313138055, 19429335362756, 19515095902585, 19594888284408, 19668994621197,
    19737684271541, 19801212371683, 19859818189660, 19913723217970, 19963128996473, 20008214456471, 20049132546715, 20086005899863,
    20118920807358, 20147918665171, 20172983158500, 20194020265784, 20210825422636, 20223026886490, 20229983062954, 20230587653003,
    20222886746776, 20203295280543, 20167364585948, 20110252881075, 19795721050026, 19725318298413, 19665025010056, 19610883369833,
    19559003548536, 19506379595303, 19450683799024, 19389951569501, 19322329269858, 19245878888333, 19158402175190, 19057244369720,
    18939030809639, 18799264167301, 18631644140990, 18426814882017, 18169889270740, 17835319775396, 17386818319974, 16777359645890,
    3417688381081, 5348797008070, 6845707272023, 8067146654394, 9097145154852, 9986294080091, 10767471024434, 11463193930596,
    12089526702433, 12658318669470, 13178556776428, 13657215388305, 14099809222600, 14510764856668, 14893678343623, 15251499526107,
    15586667882699, 15901215599650, 16196847634035, 16475005219439, 16736916907479, 16983640008680, 17216094374558, 17435089892116,
    17641348839849, 17835523857804, 18018212341977, 18189967736201, 18351308325186, 18502723894145, 18644680691772, 18777624942786,
    18901985288034, 19018174295798, 19126589289388, 19227612602595, 19321611444616, 19408937430676, 19489925834650, 19564894656503,
    19634143456922, 19697952005428, 19756578689968, 19810258583064, 19859201113404, 19903587104774, 19943564889824, 19979245143743,
    20010693604897, 20037920605614, 20060865358316, 20079371504038, 20093147387265, 20101698708476, 20104209571340, 20099324967180,
    20084737945705, 20057292543309, 20012648683205, 19946096221468, 19618119629674, 19537738148542, 19467409803216, 19402901051017,
    19340044729770, 19275566904296, 19206867621639, 19131688494403, 19047841967355, 18952994219087, 18844460980831, 18718971541392,
    18572346548642, 18399004430842, 18191137205065, 17937234520010, 17619294069395, 17211391938131, 16675493034368, 15963410804412,
    3073193012504, 4875396393749, 6312728144880, 7513174416708, 8544754053940, 9448901466634, 10252961843669, 10975981745417,
    11631785643572, 12230749938676, 12780882430728, 13288506414257, 13758709526311, 14195647811134, 14602758294586, 14982912323831,
    15338529521756, 15671664968214, 15984077466965, 16277284112855, 16552604466794, 16811196656335, 17054086983410, 17282194161204,
    17496349121727, 17697311035793, 17885780214447, 18062408303561, 18227806288449, 18382550626268, 18527187879058, 18662238071816,
    18788197095448, 18905538283994, 19014713374396, 19116152948429, 19210266506247, 19297442216373, 19378046385234, 19452422716702,
    19520891310881, 19583747419111, 19641259894877, 19693669217972, 19741185001448, 19783982717120, 19822199297266, 19855927164508,
    19885205773404, 19910009405566, 19930228951791, 19945643873946, 19955877529546, 19960323601876, 19958021537277, 19947439291432,
    19926426459988, 19891866680233, 19839458887658, 19764541313345, 19425190730408, 19335681262131, 19255934491690, 19181496524621,
    19107973212676, 19031860390646, 18950313369399, 18860800718748, 18760817964759, 18647651425413, 18518148949279, 18368449574405,
    18193613778469, 17987066411447, 17739701390648, 17438374911044, 17064778615575, 16592161137197, 15981575327796, 15184607579367,
    2827450454606, 4531298303635, 5919618864279, 7099830758992, 8128699647307, 9040931957684, 9859646855911, 10601148439988,
    11277440106756, 11897670572967, 12469014094151, 12997229367669, 13487027295642, 13942321028086, 14366401548909, 14762065010907,
    15131707951226, 15477400640898, 15800944938530, 16103920874710, 16387724637243, 16653599825317, 16902663250883, 17135926196509,
    17354311894197, 17558669762975, 17749786955152, 17928397561329, 18095189913452, 18250812257583, 18395877112163, 18530964510489,
    18656624396508, 18773378287123, 18881720375848, 18982118163447, 19075012737308, 19160818732608, 19239924005221, 19312689067439,
    19379446230252, 19440498446227, 19496117781830, 19546543381847, 19591978801758, 19632588422105, 19668492562297, 19699760777987,
    19726402374996, 19748352784349, 19765453483226, 19777421708850, 19783803696351, 19783901190010, 19776654112862, 19760578772883,
    19733533372877, 19692408145488, 19632904301116, 19550367628509, 19201240143372, 19103219840406, 19014525097686, 18930516284719,
    18846605219507, 18759083944874, 18664884440591, 18561221104687, 18445291560771, 18314024781065, 18163832104301, 17990312868231,
    17787859613365, 17549090783744, 17264010333838, 16919301842263, 16496377609856, 15968181689994, 15295550347812, 14430607863830,
    2647227626182, 4275061799395, 5622943352115, 6784141806789, 7807428846518, 8722576422640, 9549512767485, 10302417970367,
    10991854137108, 11625980457694, 12211289005908, 12753070423556, 13255719804861, 13722944590782, 14157910716556, 14563348878219,
    14941634323263, 15294848653224, 15624828877691, 15933207182834, 16221443586527, 16490852992546, 16742627678484, 16977855953365,
    17197537604789, 17402596582831, 17593891372456, 17772223348382, 17938343484371, 18092957646756, 18236730738300, 18370289865029,
    18494226751689, 18609099502362, 18715433851841, 18813723979047, 18904432980483, 18987993025611, 19064805211947, 19135239154001,
    19199632243990, 19258288560070, 19311477340226, 19359430872941, 19402341654033, 19440358508999, 19473581273002, 19502053476305,
    19525752066724, 19544572826854, 19558309337707, 19566622257621, 19568994177955, 19564663294996, 19552574411095, 19531237091594,
    19498502064388, 19451248045677, 19385161194058, 19295575893795, 18937985910005, 18831952984072, 18734712599162, 18641464898510,
    18547452799445, 18448786290517, 18342193860763, 18224656165857, 18093097170632, 17944121468798, 17773754359965, 17577140971544,
    17348163826801, 17078944809753, 16759416433666, 16376248138546, 15910903696797, 15336453145360, 14614093155096, 13697093529520,
    2511691169617, 4079490526136, 5393239522378, 6536262633000, 7551601156910, 8465409566344, 9295226054109, 10053609122987,
    10750002271392, 11391785922676, 11984908919904, 12534285461804, 13044054470077, 13517755242425, 13958450720763, 14368817141910,
    14751211497750, 15107723991202, 15440219887136, 15750373646431, 16039697138108, 16309563170090, 16561225184528, 16795833718049,
    17014450132311, 17218057987034, 17407572428073, 17583847836126, 17747684050919, 17899831364187, 18040994505030, 18171835765856,
    18292977457602, 18405003774976, 18508462192104, 18603864446236, 18691687187333, 18772372305318, 18846326942040, 18913923207551,
    18975497533408, 19031349624462, 19081740918268, 19126892395571, 19166981573385, 19202138375167, 19232439464732, 19257900493798,
    19278465357447, 19293991261486, 19304227873464, 19308788345959, 19307109652736, 19298417504994, 19281642197723, 19255278893018,
    19217161514779, 19164148757372, 19091904908433, 18995745231473, 18630816812495, 18517210292867, 18411800810535, 18309649767730,
    18205853017274, 18096358990061, 17977713710696, 17846688640386, 17699966517785, 17533875111132, 17344129637165, 17125551153233,
    16871745624118, 16574830479862, 16224841086555, 15808653931045, 15308046484146, 14696565464321, 13936231905364, 12981924379907,
    2406921735467, 3925825206712, 5209698129022, 6334752491099, 7339892072155, 8248621365860, 9076700976217, 9835466157383,
    10533505831453, 11177598776803, 11773269966894, 12325137220977, 12837136064842, 13312671149843, 13754722106130, 14165920389907,
    14548607127844, 14904878198529, 15236620337711, 15545540732914, 15833191625229, 16100990957352, 16350239772775, 16582136863974,
    16797791087162, 16998231655945, 17184416723716, 17357240460422, 17517538890855, 17666094656855, 17803640891269, 17930864329874,
    18048407818878, 18156872284449, 18256818263154, 18348767038707, 18433201445792, 18510566344055, 18581268760186, 18645677705480,
    18704123597728, 18756897238266, 18804248247152, 18846382797143, 18883460469873, 18915589936701, 18942823069511, 18965146977732,
    18982473202859, 18994623161926, 19001308769845, 19002107296321, 18996436619161, 18983504198271, 18962222491343, 18931067517836,
    18887851992861, 18829411647161, 18751387768396, 18649074825658, 18277794645932, 18157027750556, 18043824552434, 17933127550788,
    17819906470851, 17699969563032, 17569704622920, 17425704837833, 17264455239237, 17082072861762, 16874069125008, 16635117482833,
    16358861898954, 16037569939966, 15661536253718, 15218010758267, 14689290221430, 14049674234481, 13262367939247, 12284194279126,
    2323244286085, 3800741846102, 5057299578299, 6163964279020, 7156634424404, 8056875832666, 8879135963246, 9633837149892,
    10328924096405, 10970717572211, 11564416732396, 12114409300624, 12624471177876, 13097899963013, 13537607818384, 13946188668415,
    14325968716810, 14679045843209, 15007321228966, 15312525374865, 15596239831457, 15859915536969, 16104888366049, 16332392312618,
    16543570658999, 16739485397552, 16921125165866, 17089411869135, 17245206217599, 17389312315860, 17522481462191, 17645415264892,
    17758768207378, 17863149715922, 17959125810863, 18047220375992, 18127916092701, 18201655034770, 18268838914305, 18329828976430,
    18384945469364, 18434466633770, 18478627111936, 18517615620440, 18551571712519, 18580581355713, 18604670975642, 18623799554801,
    18637848226624, 18646606854769, 18649757243613, 18646855445916, 18637299536691, 18620277641101, 18594682178988, 18558967859004,
    18510924912962, 18447366424642, 18363912789144, 18255839565608, 17879094246116, 17751574587854, 17630967409043, 17512115822248,
    17389884992723, 17259966809811, 17118619984108, 16962298730615, 16787347341129, 16589758787033, 16364975204366, 16107733958362,
    15811844403084, 15469839482225, 15072384520374, 14607226594518, 14057337147081, 13397977515241, 12593804097397, 11603811109631,
    2253759953089, 3694607977014, 4925079562404, 6012410625757, 6990303111237, 7878906013594, 8691702616965, 9438440202290,
    10126583035111, 10762106958023, 11349962988615, 11894361302025, 12398952631604, 12866948817734, 13301206194861, 13704285684352,
    14078497857001, 14425938045800, 14748514554169, 15047971911910, 15325910364917, 15583802394649, 15823006800642, 16044780717353,
    16250289870427, 16440617304232, 16616770804479, 16779689164559, 16930247491596, 17069261668211, 17197492103694, 17315646865374,
    17424384300333, 17524315190805, 17616004508983, 17699972796985, 17776697206901, 17846612191139, 17910109827952, 17967539772316,
    18019208758646, 18065379596008, 18106269558390, 18142048023245, 18172833198967, 18198687706079, 18219612734812, 18235540499442,
    18246324681173, 18251728731444, 18251412976405, 18244913296099, 18231608034394, 18210665222330, 18180956401967, 18140914645987,
    18088308449494, 18019930599241, 17931384741116, 17817931811182, 17436537892634, 17302680856786, 17175084507073, 17048512707686,
    16917749428014, 16778397726480, 16626622654757, 16458788472165, 16271169619651, 16059738674143, 15820016674182, 15546906833513,
    15234471014596, 14875585603202, 14461364470344, 13980139874516, 13415669519084, 12744326490350, 11932405975970, 10941210883468,
    2193474716724, 3600400016325, 4805011380644, 5871677777087, 6832481282080, 7706534239473, 8506614681795, 9241973894593,
    9919720265631, 10545571212860, 11124289075424, 11659946455960, 12156094703983, 12615875259308, 13042096285433, 13437287659299,
    13803742072551, 14143546990595, 14458610308769, 14750681516791, 15021369470328, 15272157501504, 15504416356157, 15719415295001,
    15918331631135, 16102258911071, 16272213935170, 16429142747134, 16573925762895, 16707382138291, 16830273489362, 16943307042444,
    17047138306565, 17142373302669, 17229570403049, 17309241799374, 17381854624937, 17447831717166, 17507552001462, 17561350481523,
    17609517764704, 17652299063715, 17689892584041, 17722447166774, 17750059053166, 17772767589301, 17790549683837, 17803312883974,
    17810886968187, 17813014373572, 17809335485145, 17799366658467, 17782466570435, 17757783130790, 17724167293185, 17680031492196,
    17623124627254, 17550222949317, 17456918979722, 17338465210286, 16953194634498, 16813433058442, 16679295568126, 16545488329078,
    16406740214170, 16258597622483, 16097174338705, 15918803039696, 15719769218564, 15496132407576, 15243573246625, 14957227736308,
    14631466787676, 14259561325887, 13833124950921, 13341133274480, 12768204584082, 12091923744366, 11280345774394, 10297148220194,
    2138753698723, 3512998982260, 4691254445881, 5735674305907, 6677127743590, 7533963619304, 8318443399820, 9039454176029,
    9703840672693, 10317125980840, 10883927592938, 11408209597211, 11893442152612, 12342706451078, 12758766668131, 13144121390278,
    13501041917230, 13831601956220, 14137701413530, 14421086004379, 14683363727927, 14926018900910, 15150424210746, 15357851104677,
    15549478765911, 15726401866948, 15889637275462, 16040129828344, 16178757323809, 16306334817902, 16423618323234, 16531307975982,
    16630050749248, 16720442740228, 16803031074577, 16878315440582, 16946749271522, 17008740559639, 17064652280702, 17114802411718,
    17159463474813, 17198861552993, 17233174698855, 17262530628732, 17287003603091, 17306610372723, 17321305092488, 17330973166311,
    17335424046913, 17334380729664, 17327464577072, 17314172950817, 17293845330864, 17265610198874, 17228299111248, 17180305863459,
    17119362958523, 17042234988415, 16944510229651, 16821440604420, 16433042557534, 16287834287122, 16147643590941, 16007142546391,
    15861034394115, 15704845976845, 15534688415250, 15346926838639, 15137937777937, 14903931520172, 14640800334775, 14343954911938,
    14008109813842, 13626960926922, 13192651344617, 12694833636867, 12119030092764, 11444096103210, 10639913446989, 9672544718766,
    2086962918479, 3428712481862, 4579628774568, 5600091968141, 6520039569064, 7357248789985, 8123598507239, 8827705796572,
    9476217708852, 10074508676958, 10627082190481, 11137813752594, 11610104171222, 12046980207959, 12451163380591, 12825118983256,
    13171092470711, 13491137569193, 13787138735417, 14060829631318, 14313808634229, 14547552056336, 14763425520768, 14962693800174,
    15146529355719, 15316019755559, 15472174133453, 15615928793022, 15748152091424, 15869648678683, 15981163177737, 16083383362263,
    16176942898713, 16262423674550, 16340357748064, 16411228928153, 16475473997027, 16533483558136, 16585602487935, 16632129973794,
    16673319077865, 16709375780584, 16740457440601, 16766670590719, 16788068008081, 16804644991985, 16816334798723, 16823003195746,
    16824440770940, 16820352107010, 16810340332253, 16793884582591, 16770306090829, 16738715239834, 16697926118621, 16646316697288,
    16581607170346, 16500556340164, 16398756310311, 16271467954509, 15880687412932, 15730521492535, 15584811086426, 15438220249161,
    15285459484516, 15122077217669, 14944233458932, 14748386915936, 14531055819631, 14288642056213, 14017281119682, 13712682349577,
    13369922169687, 12983135834031, 12545008671605, 12045884028119, 11472206630614, 10804127894078, 10013380260778, 9068379754628,
    2036223120540, 3344936400821, 4467233032809, 5462004755085, 6358444739968, 7173888464136, 7919923760703, 8604962231851,
    9235498323249, 9816788644674, 10353243017737, 10848660896471, 11306380453373, 11729376381910, 12120326652820, 12481659966364,
    12815590866582, 13124146775726, 13409189521236, 13672432994227, 13915457949134, 14139724611525, 14346583537243, 14537285025091,
    14712987313926, 14874763736581, 15023608980925, 15160444556621, 15286123588635, 15401435006136, 15507107201729, 15603811210972,
    15692163469337, 15772728164460, 15846019212947, 15912501867150, 15972593961228, 16026666779022, 16075045523608, 16118009372818,
    16155791069326, 16188576009682, 16216500787056, 16239651134041, 16258059233166, 16271700348823, 16280488693516, 16284271717757,
    16282822202731, 16275827242329, 16262872670601, 16243420500330, 16216775129636, 16182030728091, 16137986480975, 16083008059399,
    16014808248524, 15930146887361, 15824629179936, 15693536124060, 15301129241366, 15146530992444, 14995884481352, 14843874180660,
    14685253290852, 14515634232607, 14331273833263, 14128764995036, 13904800066920, 13655996724348, 13378750560204, 13069080334885,
    12722430208746, 12333376898735, 11895147434762, 11398774208106, 10831623145063, 10175141040192, 9402901443586, 8485611248963,
    1985233039657, 3259905789658, 4352156842544, 5319561044926, 6190684446400, 6982503717375, 7706374560470, 8370544595364,
    8981384329047, 9544051697996, 10062874904164, 10541584079284, 10983457489669, 11391417487303, 11768095977534, 12115880888670,
    12436950474614, 12733299636877, 13006760811048, 13259021043993, 13491636272175, 13706043469507, 13903571109734, 14085448246582,
    14252812439652, 14406716694999, 14548135563679, 14677970492174, 14797054535909, 14906156498788, 15005984565814, 15097189473242,
    15180367266089, 15256061657967, 15324766017919, 15386924987956, 15442935738484, 15493148845608, 15537868772953, 15577353946010,
    15611816377807, 15641420822089, 15666283425452, 15686469843467, 15701992792554, 15712808949146, 15718814671727, 15719840142364,
    15715641323907, 15705888853698, 15690152455884, 15667878468957, 15638356294761, 15600666271434, 15553595814130, 15495502480962,
    15424097327825, 15336149013798, 15227286343460, 15092823256670, 14699569585780, 14541104446915, 14386158427037, 14229466392794,
    14065859935957, 13891054166775, 13701435828784, 13493758138360, 13264906405267, 13011726180939, 12730879317182, 12418695067005,
    12070982004814, 11682751115457, 11247760496146, 10757717973493, 10200894353996, 9560011110551, 8810447904875, 7925117890444,
    1933137435053, 3172505008847, 4233257532966, 5171741117153, 6015959859260, 6782579238116, 7482756954552, 8124600499414,
    8714372500904, 9257142381098, 9757162414029, 10218095717692, 10643160400154, 11035224288713, 11396869597083, 11730438796770,
    12038068415259, 12321714894531, 12583175040114, 12824102683379, 13046022574199, 13250342178447, 13438361830740, 13611283549396,
    13770218741490, 13916194965586, 14050161890788, 14172996543150, 14285507943003, 14388441191988, 14482481070790, 14568255187838,
    14646336723158, 14717246780468, 14781456369031, 14839388018284, 14891417031631, 14937872365957, 14979037123371, 15015148648080,
    15046398197507, 15072930174055, 15094840898817, 15112176891768, 15124932590890, 15133047168665, 15136400152397, 15134805468326,
    15128003336119, 15115649155416, 15097297990502, 15072382285404, 15040178675121, 14999756502973, 14949895079056, 14888948665934,
    14814633038059, 14723734415899, 14611916928128, 14474541844447, 14081253315822, 13919528972206, 13760973240571, 13600401032025,
    13432754514613, 13253879161967, 13060313183366, 12848985154485, 12616982220338, 12361381131761, 12079108418735, 11766797860386,
    11420612405245, 11035983288890, 10607181600459, 10126568207337, 9583291267376, 8961311252497, 8237760079957, 7387657502132,
    1879425378665, 3082119126762, 4109983055145, 5018162730010, 5834127421874, 6574252910905, 7249514545846, 7867890329665,
    8435541614724, 8957452740038, 9437801022897, 9880181643667, 10287750177750, 10663316453885, 11009408701770, 11328319053871,
    11622137028066, 11892775080781, 12141988751372, 12371393020941, 12582475911801, 12776610010163, 12955062369431, 13119003106208,
    13269512918374, 13407589692808, 13534154338442, 13650055934079, 13756076288564, 13852933969251, 13941287855071, 14021740251473,
    14094839607109, 14161082844440, 14220917323705, 14274742443573, 14322910885119, 14365729489027, 14403459757004, 14436317975297,
    14464474937869, 14488055260367, 14507136262064, 14521746350041, 14531862687206, 14537407935597, 14538245806377, 14534175058301,
    14524921391073, 14510126393851, 14489332181481, 14461959392988, 14427274488387, 14384339078149, 14331928537729, 14268399261717,
    14191478939252, 14097981021773, 13983617834690, 13843813728246, 13451340133744, 13287006153656, 13125579915181, 12961982846500,
    12791291507879, 12609500180682, 12413311048742, 12199834873018, 11966362306713, 11710198378799, 11428527232512, 11118276227283,
    10775947894466, 10397374881596, 9977317936659, 9508762344917, 8981698064712, 8381278063842, 7686319113828, 6873838292709,
    1823849979506, 2988515401153, 3982229483145, 4858923585998, 5645532157057, 6358143922925, 7007554107444, 7601612245829,
    8146378143473, 8646749630475, 9106826676965, 9530133356647, 9919758930054, 10278450975521, 10608679142364, 10912680393594,
    11192492271340, 11449978232579, 11686847566804, 11904671519604, 12104896657254, 12288856163054, 12457779529950, 12612800967017,
    12754966751342, 12885241693663, 13004514851583, 13113604579035, 13213263004989, 13304179995391, 13386986651161, 13462258377412,
    13530517560627, 13592235865769, 13647836171694, 13697694149166, 13742139489184, 13781456775172, 13815885994278, 13845622689252,
    13870817732342, 13891576707008, 13907958850685, 13919975403160, 13927587218929, 13930701456644, 13929167095931, 13922768937609,
    13911219551025, 13894148348957, 13871086453432, 13841445076590, 13804483434117, 13759259066820, 13704548066233, 13638714966256,
    13559507267501, 13463776158862, 13347295993849, 13205570914535, 12814801466875, 12648545476534, 12485028302267, 12319297884329,
    12146581600280, 11963033605241, 11765525788532, 11551351986691, 11318002956354, 11063004750044, 10783788296085, 10477560202633,
    10141144591224, 9770753463085, 9361610398959, 8907292320462, 8398589989999, 7821794888574, 7157331935956, 6384100831911,
    1766364092042, 2891747744863, 3850225543994, 4694473197856, 5450871773425, 6135212493441, 6758103297704, 7327259543486,
    7848634435888, 8327034534620, 8766477818592, 9170412645318, 9541857350729, 9883492646019, 10197724987490, 10486731583320,
    10752493472489, 10996820678188, 11221371934987, 11427670612272, 11617117875850, 11791003785356, 11950516798290, 12096752003324,
    12230718316698, 12353344811150, 12465486309966, 12567928334683, 12661391495791, 12746535379216, 12823961978846, 12894218708896,
    12957801030645, 13015154705931, 13066677695398, 13112721707298, 13153593405955, 13189555276790, 13220826146076, 13247581357173,
    13269952581125, 13288027229038, 13301847364058, 13311408004228, 13316654691053, 13317480152236, 13313719822020, 13305145887584,
    13291459343134, 13272279255438, 13247127939952, 13215409828760, 13176380140326, 13129096384054, 13072340463513, 13004491583298,
    12923325553824, 12825742459100, 12707593120378, 12564478496176, 12176338914976, 12008878489080, 11844075606428, 11677118770341,
    11503396589112, 11319228576560, 11121657160497, 10908155991866, 10676409064555, 10424153310739, 10149053159632, 9848577977249,
    9519853492263, 9159447047873, 8763016140868, 8324694035632, 7836027905235, 7284388938667, 6651727544440, 5918709096155,
    1707068405698, 2792079361030, 3714438905674, 4525508784788, 5251086255303, 5906646017371, 6502595377802, 7046505376475,
    7544214454130, 8000431021095, 8419085054118, 8803543786647, 9156749652883, 9481311839012, 9779569200522, 10053634993840,
    10305429750652, 10536706245365, 10749069037094, 10943990203218, 11122822309975, 11286809322385, 11437095929133, 11574735609153,
    11700697675724, 11815873468485, 11921081825162, 12017073921643, 12104537566894, 12184101004783, 12256336271244, 12321762139798,
    12380846688476, 12434009501369, 12481623522938, 12524016572500, 12561472529262, 12594232186994, 12622493776800, 12646413154922,
    12666103621114, 12681635300235, 12693034012767, 12700279539354, 12703303165710, 12701984347453, 12696146269853, 12685549983971,
    12669886620696, 12648766913399, 12621706769333, 12588106735328, 12547221570349, 12498113129629, 12439574612868, 12370006852793,
    12287222895171, 12188183217870, 12068829618842, 11924876320663, 11540321008351, 11372391177652, 11207116109073, 11039834020032,
    10866100582254, 10682402115428, 10485949013523, 10274388692254, 10045589268549, 9797486601787, 9527963867219, 9234735474680,
    8915207722220, 8566278316107, 8184008757913, 7763052136922, 7295665850941, 6770239255659, 6170162262238, 5477749133083,
    1646169450669, 2689920145747, 3575500377666, 4352891160411, 5047268826156, 5673767495800, 6242576808053, 6761110724525,
    7235082962084, 7669095743477, 8066984361441, 8432029220359, 8767091863758, 9074705499909, 9357137343798, 9616432992174,
    9854449041382, 10072877838044, 10273266819120, 10457034047899, 10625480990997, 10779803240509, 10921099659882, 11050380283026,
    11168573203844, 11276530627288, 11375034213049, 11464799800718, 11546481600646, 11620675902188, 11687924346490, 11748716796469,
    11803493836115, 11852648913381, 11896530145137, 11935441792982, 11969645420721, 11999360732767, 12024766088528, 12045998679255,
    12063154312111, 12076286750987, 12085406550026, 12090479294953, 12091423147124, 12088105539722, 12080338812888, 12067874483889,
    12050395676179, 12027506968773, 11998720451909, 11963435905131, 11920911421065, 11870217861907, 11810165503715, 11739184033021,
    11655132813990, 11555044108720, 11434964557749, 11290736497612, 10910735948796, 10743074518314, 10578131313817, 10411399669111,
    10238604833921, 10056398583919, 9862154445059, 9653685777770, 9429034356861, 9186322007932, 8923635162658, 8638915044741,
    8329827142887, 7993574336463, 7626592067369, 7224016497160, 6778768507561, 6280192963719, 5713032009455, 5061133971721,
    1583945747825, 2585776329331, 3434143076741, 4177577431469, 4840594972607, 5437962863548, 5979634285849, 6472852137861,
    6923194674066, 7335149471266, 7712450319509, 8058285173271, 8375429951259, 8666337815865, 8933200784374, 9177993639398,
    9402506216576, 9608367889612, 9797066676695, 9969964558874, 10128310050667, 10273248725949, 10405832178399, 10527025747388,
    10637715247015, 10738712869672, 10830762394489, 10914543789713, 10990677291330, 11059727009484, 11122204108954, 11178569596272,
    11229236745015, 11274573174591, 11314902601212, 11350506270480, 11381624081432, 11408455398783, 11431159541285, 11449855918286,
    11464623770864, 11475501474656, 11482485347954, 11485527888014, 11484535338230, 11479364445563, 11469818207939, 11455640324304,
    11436507896050, 11412021675338, 11381692696007, 11344923278224, 11300978845555, 11248944128442, 11187652416104, 11115569511807,
    11030609966871, 10929888541731, 10809569155934, 10665634633174, 10291159708009, 10124492187709, 9960658836342, 9795310799664,
    9624343124804, 9444569846542, 9253521375560, 9049168170502, 8829714501039, 8593454774742, 8338662998980, 8063488993059,
    7765836252414, 7443187997042, 7092324024013, 6708827324901, 6286235908557, 5814787619064, 5280489852867, 4668613460679,
    1520720705734, 2480210316756, 3291154124564, 4000567824491, 4632266682790, 5200624256513, 5715338189592, 6183466166016,
    6610440228682, 7000624986065, 7357646168798, 7684594025730, 7984154563542, 8258697340623, 8510336175619, 8740972470903,
    8952327084065, 9145964487627, 9323311600820, 9485672862317, 9634242575051, 9770115221891, 9894294229973, 10007699514394,
    10111174038586, 10205489562472, 10291351707830, 10369404430042, 10440233976829, 10504372385532, 10562300564547, 10614450991534,
    10661210059498, 10702920086858, 10739881009909, 10772351766604, 10800551378723, 10824659724195, 10844817978579, 10861128704257,
    10873655550457, 10882422527089, 10887412802114, 10888566952552, 10885780579665, 10878901158483, 10867723935640, 10851986606810,
    10831362349477, 10805450543111, 10773764064434, 10735711225256, 10690568906656, 10637440647150, 10575188646673, 10502321819612,
    10416818107590, 10315884205636, 10195811670826, 10052733542318, 9684738327317, 9519763802984, 9357777820186, 9194590177172,
    9026264421610, 8849772501300, 8662794663148, 8463449123519, 8250091254194, 8021174659800, 7775145447561, 7510344212686,
    7224891861817, 6916527897603, 6582347829383, 6218346294245, 5818633153417, 5374277765384, 4872467287493, 4299787787658,
    1456841162703, 2373809083655, 3147336880142, 3822864405327, 4423469500194, 4963106705087, 5451199833129, 5894607816612,
    6298606291239, 6667429116346, 7004587955593, 7313070659836, 7595469614356, 7854067804995, 8090898447831, 8307787598341,
    8506385515316, 8688190430365, 8854567059146, 9006761395986, 9145912809644, 9273064131660, 9389170211393, 9495105266754,
    9591669266633, 9679593515214, 9759545566459, 9832133557843, 9897910042393, 9957375370593, 10010980667196, 10059130435624,
    10102184820473, 10140461544567, 10174237537864, 10203750265308, 10229198756400, 10250744322640, 10268510946462, 10282585324409,
    10293016533197, 10299815286543, 10302952738167, 10302358768278, 10297919672620, 10289475136025, 10276814320058, 10259670816228,
    10237716068927, 10210550637662, 10177692237840, 10138558701025, 10092442516720, 10038470884883, 9975540523670, 9902209825787,
    9816527200566, 9715798964089, 9596452459847, 9454778162904, 9094182864132, 8931561670929, 8772108385886, 8611791091545,
    8446839584973, 8274378724646, 8092231172702, 7898653441914, 7692140713546, 7471292703717, 7234712631368, 6980914723134,
    6708217570252, 6414593969818, 6097427769599, 5753091514255, 5376223230058, 4958664087698, 4488697899582, 3954123537518,
    1392660658363, 2267159741104, 3003482000156, 3645439762135, 4215340306451, 4726696055021, 5188640251727, 5607820707561,
    5989347407456, 6337316505375, 6655120336076, 6945640354423, 7211372274053, 7454510172650, 7677004871246, 7880605703594,
    8066891281260, 8237292807088, 8393112218401, 8535536669347, 8665650352661, 8784444342131, 8892824924098, 8991620743810,
    9081589000349, 9163420858835, 9237746206731, 9305137842991, 9366115177586, 9421147492884, 9470656811350, 9515020402086,
    9554572955875, 9589608444789, 9620381681656, 9647109583648, 9669972138459, 9689113062528, 9704640138516, 9716625218334,
    9725103865156, 9730074606888, 9731497762256, 9729293784482, 9723341050948, 9713472993541, 9699474415889, 9681076770081,
    9657952025475, 9629704535374, 9595859888464, 9555848951274, 9508983858513, 9454420033071, 9391093743331, 9317618247119,
    9232118029586, 9132004876674, 9013847973464, 8874100211652, 8521775168400, 8362118838149, 8205822550579, 8049011554981,
    7888079077140, 7720297562410, 7543624586538, 7356445632073, 7157384724663, 6945175113492, 6718562824671, 6476219437420,
    6216642560654, 5938016565871, 5637987752841, 5313274545352, 4959001387092, 4567723823581, 4128742258788, 3630971277937,
    1328526654846, 2160831072141, 2860345836785, 3469213950893, 4008943980044, 4492586152478, 4928968476471, 5324516812154,
    5684167467113, 6011872942740, 6310901852126, 6584026027666, 6833642161959, 7061853736442, 7270527989904, 7461336729448,
    7635786409575, 7795240925907, 7940939343931, 8074010035173, 8195482200033, 8306295445737, 8407307880053, 8499303042027,
    8582995900274, 8659038085443, 8728022481881, 8790487266605, 8846919471568, 8897758120414, 8943396983453, 8984186982886,
    9020438276648, 9052422035806, 9080371928211, 9104485310029, 9124924125352, 9141815506278, 9155252063853, 9165291859290,
    9171958033441, 9175238071625, 9175082671144, 9171404164595, 9164074437485, 9152922248234, 9137729813822, 9118228454470,
    9094092956643, 9064934092085, 9030288319381, 8989602926512, 8942213447923, 8887307571424, 8823865299740, 8750558910675,
    8665593049719, 8566489098035, 8449962269150, 8312630911591, 7969382554949, 7813246206033, 7660664134501, 7507917194828,
    7351558899749, 7189003853996, 7018337156741, 6838064238097, 6646927482271, 6443781738616, 6227502348454, 5996902953343,
    5750642692732, 5487097182440, 5204150908168, 4898838017743, 4566729795818, 4201041338340, 3792013082818, 3329583809155,
    1264771021130, 2055360002777, 2718634894772, 3295038255836, 3805257363315, 4261863640794, 4673367585290, 5045964044654,
    5384408998651, 5692506464313, 5973397875348, 6229743021495, 6463837936532, 6677694457413, 6873095636957, 7051635488115,
    7214748296639, 7363730835803, 7499759637071, 7623904748042, 7737140932665, 7840356966967, 7934363481550, 8019899666279,
    8097639063697, 8168194615089, 8232123082076, 8289928930921, 8342067753819, 8388949277844, 8430940004266, 8468365509368,
    8501512433363, 8530630170802, 8555932272897, 8577597564823, 8595770979942, 8610564106054, 8622055436916, 8630290321496,
    8635280593419, 8637003862696, 8635402443608, 8630381880512, 8621809020637, 8609509555459, 8593264910373, 8572808294994,
    8547819595795, 8517918573296, 8482655417987, 8441496959538, 8393805422605, 8338804071440, 8275519793881, 8202686779084,
    8118592503617, 8020870551702, 7906384735419, 7771920240759, 7438479447379, 7286356570927, 7137975357466, 6989770447700,
    6838452327656, 6681572364340, 6517336022402, 6344360069492, 6161495337834, 5967707075549, 5761987337368, 5543277595943,
    5310382278624, 5061849367416, 4795778954623, 4509492717067, 4198971511892, 3858037999733, 3477799907241, 3049134368924,
    1201703226304, 1951242143077, 2578995260189, 3123684515073, 3605159170294, 4035498916622, 4422887017865, 4773280131457,
    5091248711263, 5380444618949, 5643879607223, 5884099811220, 6103299666798, 6303398933541, 6486096424742, 6652908589172,
    6805197985600, 6944194865174, 7071013944516, 7186667756284, 7292077505179, 7388082065389, 7475445559815, 7554863829548,
    7626970015348, 7692339411824, 7751493714693, 7804904746990, 7852997736638, 7896154195154, 7934714438891, 7968979782631,
    7999214430153, 8025647073875, 8048472214606, 8067851205958, 8083913027119, 8096754781514, 8106441917387, 8113008165870,
    8116455183668, 8116751887729, 8113833462724, 8107600011968, 8097914811409, 8084602101070, 8067444308187, 8046178529481,
    8020491969933, 7990015814400, 7954316600260, 7912883407491, 7865107813431, 7810251102298, 7747389147818, 7675319779548,
    7592414748161, 7496421159100, 7384352611662, 7253161094043, 6930174169890, 6782493627224, 6638728076069, 6495463968107,
    6349565357402, 6198715082744, 6041232119375, 5875836437875, 5701478038088, 5517222143443, 5322165848511, 5115365314601,
    4895755280758, 4662038684872, 4412510348530, 4144753269951, 3855122981480, 3538000690407, 3185292666007, 2788734232190,
    1139605732004, 1848925622745, 2442006039066, 2955838916567, 3409424645579, 3814341988356, 4178439850375, 4507431432037,
    4805697928289, 5076736533908, 5323427761957, 5548203266434, 5753155614241, 5940112633335, 6110689352673, 6266325339505,
    6408312273715, 6537814851455, 6655887026108, 6763484925923, 6861477346935, 6950654438208, 7031735007494, 7105372747871,
    7172161601627, 7232640418347, 7287297024709, 7336571790216, 7380860759120, 7420518397104, 7455859992494, 7487163740310,
    7514672532140, 7538595464579, 7559109078015, 7576358331858, 7590457321468, 7601489736706, 7609509060938, 7614538509364,
    7616570698629, 7615567040678, 7611456848725, 7604136134730, 7593466067795, 7579271038844, 7561336236851, 7539404573273,
    7513172658842, 7482285311751, 7446327667892, 7404813226818, 7357164850613, 7302683412014, 7240494911792, 7169461550792,
    7088039773282, 6994090447107, 6884776968610, 6757216882017, 6445239243292, 6302364210355, 6163557903025, 6025556495310,
    5885374147516, 5740820023851, 5590320094585, 5432689905479, 5266969998344, 5092315943086, 4907919136794, 4712938374587,
    4506424986775, 4287220905664, 4053796483567, 3803971802402, 3534444550383, 3240108484287, 2913603753133, 2547449290863,
    1078731157223, 1748807569728, 2308175998138, 2792099347215, 3218723980590, 3599122190912, 3940803949627, 4249235607710,
    4528606798069, 4782258660324, 5012939813745, 5222967349117, 5414332318124, 5588771296254, 5747816445437, 5892831539179,
    6025038584998, 6145538010309, 6255324342137, 6355298670297, 6446278761445, 6529007420616, 6604159515026, 6672347951930,
    6734128820714, 6790005851971, 6840434307826, 6885824385724, 6926544203526, 6962922412994, 6995250479644, 7023784656067,
    7048747671410, 7070330150543, 7088691775507, 7103962196724, 7116241700802, 7125601637251, 7132084605863, 7135704407100,
    7136445752453, 7134263733368, 7129083043478, 7120796941516, 7109265932463, 7094316120160, 7075737142537, 7053279527920,
    7026651173889, 6995512421273, 6959468793083, 6918059761951, 6870740675646, 6816852768246, 6755572491313, 6685826328766,
    6606155004715, 6514532496178, 6408270996013, 6284651319648, 5984143747469, 5846372306948, 5712799734839, 5580309731688,
    5446063052814, 5307990198239, 5164617969897, 5014850376714, 4857810534005, 4692735518445, 4518901214066, 4335558058058,
    4141861472453, 3936777826598, 3718935432150, 3486369136150, 3236088605302, 2963457163912, 2661788269648, 2324315318894,
    1019300875488, 1651232703304, 2177942743770, 2632975532449, 3033623653205, 3390450871789, 3710626085755, 3999367193284,
    4260671322009, 4497723229866, 4713139836080, 4909124276882, 5087567015373, 5250114536503, 5398217464975, 5533165224837,
    5656111668660, 5768094514274, 5870050439727, 5962827074736, 6047192723317, 6123844392714, 6193414529130, 6256476742602,
    6313550724585, 6365106506319, 6411568168717, 6453317083570, 6490694751371, 6524005281147, 6553517548764, 6579467060490,
    6602057544402, 6621462283931, 6637825206884, 6651261738793, 6661859429038, 6669678354523, 6674751305701, 6677083760904,
    6676653650917, 6673410917796, 6667276868865, 6658143319681, 6645871508998, 6630290742415, 6611196675514, 6588349069078,
    6561468707945, 6530232947335, 6494268965909, 6453143150406, 6406343872827, 6353252827433, 6293096577379, 6224865149058,
    6147182462434, 6058134206621, 5955179499790, 5835759252542, 5547086543336, 5414653620669, 5286523497343, 5159725082668,
    5031562158102, 4900081724208, 4763905600801, 4622019656808, 4473622256223, 4318023910196, 4154576064781, 3982610829235,
    3801376386315, 3609950326032, 3407102903484, 3191063256668, 2959125127756, 2707081391129, 2428862281319, 2118351739567,
    961504708164, 1556493541876, 2051673831470, 2478891286962, 2854589964093, 3188826291754, 3488428229229, 3758365288633,
    4002442414622, 4223688639717, 4424590155865, 4607237382150, 4773421635445, 4924700901303, 5062445958771, 5187873634921,
    5302071409568, 5406016078968, 5500588248134, 5586583837522, 5664723405012, 5735659835884, 5799984786372, 5858234153062,
    5910892764629, 5958398438986, 6001145512674, 6039487919697, 6073741882424, 6104188258440, 6131074578958, 6154616805336,
    6175000826204, 6192383710167, 6206894728189, 6218636155892, 6227683865899, 6234087717542, 6237871751839, 6239034201314,
    6237547321272, 6233357051338, 6226382512994, 6216515341004, 6203618833486, 6187526875613, 6168042541106, 6144936192608,
    6117942761102, 6086757667883, 6051030501494, 6010354950562, 5964252390971, 5912144533887, 5853307195685, 5786792694873,
    5711306526637, 5625044074115, 5525608757048, 5410597644031, 5134029369975, 5007109724354, 4884569172281, 4763579367836,
    4641583477079, 4516740309418, 4387761225916, 4253707843556, 4113847069018, 3967555509782, 3814252096892, 3653341610193,
    3484154766401, 3305868425347, 3117380239890, 2917094918069, 2702564558564, 2469974448327, 2213819007524, 1928573798724,
    905501478545, 1464831856010, 1929669337796, 2330188335545, 2681994175755, 2994640108312, 3274615374052, 3526642694662,
    3754336309336, 3960571074085, 4147704128928, 4317714975103, 4472297681505, 4612923700075, 4740885967136, 4857330726460,
    4963281088041, 5059654902068, 5147278636155, 5226898388371, 5299188802535, 5364760415440, 5424165806108, 5477904808830,
    5526428979045, 5570145449777, 5609420281415, 5644581379261, 5675921038971, 5703698162750, 5728140181054, 5749444706037,
    5767780939192, 5783290848774, 5796090131928, 5806268973134, 5813892610925, 5819001722714, 5821612638708, 5821717397897,
    5819283656755, 5814254463116, 5806547903732, 5796056624372, 5782647204635, 5766159335674, 5746404693928, 5723165319611,
    5696191175611, 5665196368118, 5629853186332, 5589782542930, 5544538350279, 5493581473792, 5436235728442, 5371614081136,
    5298501552633, 5215200682447, 5119455918952, 5009015908487, 4744729044954, 4623441051693, 4506580396546, 4391458842120,
    4275655208798, 4157435552224, 4035595616997, 3909267122786, 3777779399415, 3640568505605, 3497113577656, 3346883972145,
    3189283745305, 3023578258376, 2848779392923, 2663450357693, 2465377967086, 2251105553917, 2015642939809, 1754003120641,
    851420204162, 1376441038424, 1812165499842, 2187131267530, 2516118792441, 2808184966156, 3069484405420, 3304496011654,
    3516645831812, 3708656890625, 3882759573814, 4040824757170, 4184451555345, 4315027173121, 4433768969413, 4541754834710,
    4639945691468, 4729202568471, 4810299855662, 4883935818558, 4950741103861, 5011285742496, 5066085004313, 5115604355377,
    5160263699138, 5200441033703, 5236475623830, 5268670759387, 5297296158363, 5322590056073, 5344761014430, 5363989477216,
    5380429093706, 5394207826899, 5405428862106, 5414171328976, 5420490850721, 5424419932863, 5425968205311, 5425122533626,
    5421847013141, 5416082860283, 5407748209793, 5396737814036, 5382922619959, 5366149161599, 5346238649725, 5322985560755,
    5296155410050, 5265481218206, 5230657876416, 5191333072436, 5147092444812, 5097434836128, 5041730509172, 4979151135107,
    4908558868607, 4828360434277, 4736437480510, 4630685117705, 4378768185811, 4263178176904, 4152036121628, 4042791059744,
    3933153633273, 3821492695400, 3706683514232, 3587922704491, 3464596448893, 3336194259430, 3202248939892, 3062287172004,
    2915778113429, 2762065953786, 2600264913071, 2429081175430, 2246514592619, 2049434820989, 1833321948022, 1593676678374,
    799361750839, 1291469117913, 1699339080671, 2049913234097, 2357164555959, 2629662746568, 2873233549051, 3092116228735,
    3289552065721, 3468115296358, 3629912390760, 3776708316066, 3910009862572, 4031122542735, 4141190619096, 4241226033050,
    4332129842753, 4414708494257, 4489686451375, 4557716210163, 4619386394645, 4675228416386, 4725722036094, 4771300067079,
    4812352393996, 4849229433510, 4882245131476, 4911679566055, 4937781212523, 4960768910162, 4980833564183, 4998139608298,
    5012826250272, 5025008517350, 5034778118208, 5042204135983, 5047333567868, 5050191725901, 5050782515074, 5049088606648,
    5045071521862, 5038671640096, 5029808137387, 5018378845554, 5004259998139, 4987305790592, 4967347629489, 4944192877192,
    4917622794169, 4887389218041, 4853209233529, 4814756571421, 4771647532365, 4723417529986, 4669481507383, 4609067669403,
    4541112642559, 4464124006748, 4376116313042, 4275125591309, 4035584035547, 3925710997771, 3820279986723, 3716874275934,
    3613332384819, 3508121615313, 3400192174469, 3288800771167, 3173385380344, 3053483567892, 2928675951685, 2798540062077,
    2662602799023, 2520278514827, 2370773057435, 2212921495308, 2044916880461, 1863925977203, 1665857476271, 1446654251912,
    749400798125, 1210022201249, 1591312203758, 1918662105875, 2205257859172, 2459193168817, 2685972091585, 2889599493891,
    3073136103139, 3239011009992, 3389210068820, 3525395412503, 3648984415910, 3761203672782, 3863127002242, 3955702935886,
    4039775096615, 4116097668585, 4185347403867, 4248133138943, 4305003482854, 4356453135969, 4402928161424, 4444830437886,
    4482521459260, 4516325602489, 4546532954507, 4573401764881, 4597160577567, 4618010080835, 4636124707470, 4651654010534,
    4664723837041, 4675437317133, 4683875686284, 4690098956497, 4694146453548, 4696037236763, 4695770419019, 4693325405683,
    4688662067287, 4681720857325, 4672422875617, 4660669859392, 4646344058977, 4629307918927, 4609403441070, 4586451046401,
    4560247657795, 4530563572674, 4497137425290, 4459668049774, 4417801163509, 4371107183520, 4319043811593, 4260893448823,
    4195664321483, 4121961243905, 4037926985746, 3941732617114, 3714495113931, 3610315575461, 3510547193901, 3412904211858,
    3315348966551, 3216442948087, 3115206971461, 3010953413938, 2903167450969, 2791429852280, 2675363822743, 2554591972768,
    2428692387715, 2297141837288, 2159228168998, 2013902569449, 1859533172026, 1693556996133, 1512272959885, 1312024474840,
    701588020239, 1132168183876, 1488157451193, 1793446853386, 2060458318202, 2296822471273, 2507730092541, 2696957782300,
    2867390597905, 3021316631932, 3160604807138, 3286817790345, 3401286675046, 3505162082233, 3599450172015, 3685038704867,
    3762716371455, 3833187468498, 3897083287775, 3954971139485, 4007361637307, 4054714680702, 4097444440438, 4135923565005,
    4170486765893, 4201433898089, 4229032622455, 4253520713587, 4275108064264, 4293978424255, 4310290904749, 4324181273432,
    4335763062620, 4345128508696, 4352349341237, 4357477439020, 4360545371183, 4361566841217, 4360537052041, 4357433010101,
    4352213780983, 4344820703030, 4335177552326, 4323190633204, 4308748745005, 4291722946059, 4271965998059, 4249311320595,
    4223571197311, 4194533830905, 4161958589371, 4125568324248, 4085036800255, 4039967761539, 3989859642479, 3934046584983,
    3871605385242, 3801234241790, 3721199149737, 3629800095390, 3414725532477, 3316178498567, 3221988784480, 3129998114388,
    3038288470258, 2945511349118, 2850754075705, 2753380613870, 2652919176538, 2548989387768, 2441252381631, 2329370722426,
    2212967851754, 2091576047704, 1964556516359, 1830965014462, 1689328233847, 1537328812234, 1371620614185, 1188909589120,
    655952353475, 1057940552250, 1389903024285, 1674283937263, 1922766286257, 2142531955909, 2338467875350, 2514129256388,
    2672230922601, 2814924530754, 2943966067731, 3060822336523, 3166741458287, 3262801156889, 3349942812387, 3428996119952,
    3500697386569, 3565703424261, 3624602330287, 3677922024681, 3726137138560, 3769674665716, 3808918667750, 3844214239769,
    3875870888014, 3904165429624, 3929344496831, 3951626706277, 3971204542301, 3988245990777, 4002895953912, 4015277470875,
    4025492766673, 4033624148175, 4039734766354, 4043869262879, 4046054319998, 4046299131708, 4044595813722, 4040919767821,
    4035230008961, 4027469455485, 4017565168865, 4005428511739, 3990955174134, 3974024993042, 3954501457166, 3932230739329,
    3907040016017, 3878734697175, 3847093948876, 3811863456379, 3772743582990, 3729369656576, 3681278753432, 3627854223793,
    3568238292195, 3501218518682, 3425178895038, 3338542037916, 3135426902353, 3042418727859, 2953693300861, 2867216122983,
    2781184541515, 2694335952521, 2605820306002, 2515049384583, 2421590665220, 2325098730144, 2225268499088, 2121797943567,
    2014350688763, 1902508368142, 1785697802342, 1663068885751, 1533291822300, 1394272301135, 1242986754283, 1076469036167,
    612503294388, 987342193129, 1296537858452, 1561143582546, 1792130170627, 1996246249080, 2178085145157, 2340988162858,
    2487505774076, 2619658092407, 2739092408673, 2847183443101, 2945099782644, 3033849420566, 3114311897219, 3187261586703,
    3253384981229, 3313293816840, 3367535256387, 3416599950548, 3460928537252, 3500916969627, 3536920947609, 3569259651289,
    3598218918614, 3624053971676, 3646991769573, 3667233045760, 3684954076588, 3700308216440, 3713427229153, 3724422440359,
    3733385733223, 3740390406944, 3745491917576, 3748728519724, 3750121828037, 3749677315737, 3747384765608, 3743218685278,
    3737138690043, 3729089847608, 3719002966394, 3706794794982, 3692368085069, 3675611448917, 3656398911764, 3634589013302,
    3610023233991, 3582523393387, 3551887441170, 3517882652659, 3480234496491, 3438608106630, 3392577078663, 3341571396491,
    3284795500716, 3221122170292, 3149047998032, 3067111858916, 2875697839719, 2788106950376, 2704705886917, 2623580020644,
    2543037690052, 2461898152517, 2379370295316, 2294910237690, 2208121299483, 2118689533236, 2026339962767, 1930801940070,
    1831774690539, 1728883730433, 1621614562614, 1509201804625, 1390445487754, 1263453712230, 1125495809613, 973902017544,
    571233188445, 920349137287, 1208016600943, 1453955836007, 1668453448768, 1857841175947, 2026429635069, 2177354174537,
    2313007142776, 2435282255534, 2545722529590, 2645614512107, 2736050781643, 2817972823622, 2892201311007, 2959458054161,
    3020382297708, 3075543096839, 3125448916777, 3170555228144, 3211270626676, 3247961845933, 3280957925910, 3310553723247,
    3337012897336, 3360570470744, 3381435037891, 3399790677183, 3415798611335, 3429598650137, 3441310444672, 3451034577376,
    3458853510368, 3464832411686, 3469019879063, 3471448579636, 3472135823626, 3471084087331, 3468281497690, 3463702285670,
    3457307206807, 3449043919070, 3438847298257, 3426639659977, 3412330844471, 3395818101120, 3376985680902, 3355704001239,
    3331828173885, 3305195565524, 3275621848156, 3242894612892, 3206762923311, 3166919934071, 3122973632543, 3074398049536,
    3020456595416, 2960103053808, 2891941119687, 2814619536191, 2634601126937, 2552282522865, 2474044927821, 2398089489897,
    2322831085377, 2247166864522, 2170361145015, 2091911159718, 2011452967364, 1928700968783, 1843407023121, 1755328300249,
    1664195568986, 1569673365776, 1471299675478, 1368385350754, 1259847817804, 1143978735596, 1018313192407, 880449155428,
    532119421797, 856914132265, 1124264339052, 1352616291628, 1551601268418, 1727151134752, 1883305169468, 2023001068999,
    2148479541808, 2261513233337, 2363545434768, 2455778513594, 2539232616705, 2614785970162, 2683203358104, 2745156775557,
    2801240765719, 2851984067117, 2897858644794, 2939286832113, 2976647081137, 3010278673648, 3040485637939, 3067540045592,
    3091684814576, 3113136111638, 3132085424040, 3148701353336, 3163131173998, 3175502190087, 3185922918272, 3194484121262,
    3201259713906, 3206307561489, 3209670189480, 3211375422229, 3211436966858, 3209854954912, 3206616450205, 3201695925763,
    3195055704687, 3186646353579, 3176407009480, 3164265612018, 3150139000967, 3133932821315, 3115541150913, 3094845724390,
    3071714557749, 3045999664604, 3017533356002, 2986122256915, 2951537520090, 2913498549179, 2871645613637, 2825494218350,
    2774363495862, 2717283992528, 2652960961595, 2580146666062, 2411178629990, 2333968123936, 2260716366659, 2189736028062,
    2119544007504, 2049111450005, 1977754764211, 1905009308171, 1830541059764, 1754089972255, 1675431838358, 1594348495624,
    1510598668060, 1423881594677, 1333782200722, 1239679927424, 1140598313101, 1034995379090, 920647173922, 795393379939,
    495126522758, 796970035353, 1045181056719, 1256991453621, 1441406596735, 1603975934770, 1748479109384, 1877664711757,
    1993628467536, 2098027398634, 2192209695976, 2277297584907, 2354242376207, 2423862284334, 2486869167199, 2543887924772,
    2595470906792, 2642108852378, 2684239369134, 2722253634248, 2756501793476, 2787297384283, 2814921012291, 2839623444448,
    2861628237827, 2881133991844, 2898316290362, 2913329383915, 2926307653105, 2937366885256, 2946605391927, 2954104990886,
    2959931874341, 2964137382476, 2966758700551, 2967819495463, 2967330505465, 2965290092379, 2961684761068, 2956489645923,
    2949668957803, 2941176380305, 2930955398038, 2918939531318, 2905052441012, 2889207850065, 2871309202812, 2851248944162,
    2828907235992, 2804149822003, 2776824566372, 2746755856430, 2713735450335, 2677507260388, 2637741765292, 2593993407652,
    2545633822318, 2491766088326, 2431191480722, 2362759528257, 2204464100001, 2132182259066, 2063725857308, 1997514695227,
    1932163138885, 1866712502444, 1800528101178, 1733180641585, 1664363454548, 1593839539169, 1521406044586, 1446866690522,
    1370004983336, 1290551032627, 1208131754049, 1122188294592, 1031840076704, 935695819752, 831749912741, 718060163641,
    460208132459, 740432978955, 970645773097, 1166923694958, 1337675882016, 1488087067603, 1621689155954, 1741050326542,
    1848128080822, 1944469327877, 2031331817518, 2109761680506, 2180644978504, 2244743138890, 2302718020873, 2355150104471,
    2402551999554, 2445378700003, 2484035526584, 2518884411900, 2550248965330, 2578418622085, 2603652090740, 2626180252609,
    2646208624894, 2663919470599, 2679473618201, 2693012039065, 2704657221846, 2714514374955, 2722672483791, 2729205245726,
    2734171903843, 2737617997519, 2739576046513, 2740066182271, 2739096737246, 2736664798479, 2732756727524, 2727348645036,
    2720406873483, 2711888327942, 2701740839434, 2689903387649, 2676306209664, 2660870735081, 2643509274017, 2624124347917,
    2602607492750, 2578837265213, 2552676009253, 2523964627824, 2492514036830, 2458090962690, 2420394073462, 2379014268943,
    2333372519673, 2282640254458, 2225709287801, 2161520298988, 2013494006020, 1945949780268, 1882088928395, 1820433881551,
    1759691894507, 1698970700157, 1637681479771, 1575427701847, 1511927709088, 1446965294806, 1380356672916, 1311924980895,
    1241475701775, 1168766416036, 1093461611514, 1015057952412, 932761486453, 845317384458, 750917773354, 647817214760,
    427308820248, 687205274775, 900520321876, 1082235764478, 1240194177514, 1379233359666, 1502649459663, 1612839001529,
    1711628059979, 1800458958369, 1880503661760, 1952736235337, 2017981047203, 2076945919939, 2130245589559, 2178418729525,
    2221940591664, 2261232594164, 2296669762965, 2328586622685, 2357281944418, 2383022634209, 2406046962894, 2426567281331,
    2444772326476, 2460829196716, 2474885056210, 2487068613989, 2497491415388, 2506248975668, 2513421781615, 2519076183149,
    2523265194780, 2526029223571, 2527396738212, 2527384890436, 2526000096838, 2523238585047, 2519086905016, 2513522403481,
    2506513655758, 2498020845981, 2487996081824, 2476383622491, 2463119989026, 2448133910752, 2431346039251, 2412668327237,
    2392002913550, 2369240263390, 2344256151649, 2316906786400, 2287020841069, 2254386219385, 2218727825227, 2179670607518,
    2136681781386, 2088997020799, 2035593292641, 1975496488037, 1837316554834, 1774310588940, 1714839338520, 1657523284171,
    1601157989049, 1544913931918, 1488245252005, 1430785763198, 1372276676778, 1312520551659, 1251350624414, 1188607267382,
    1124115458816, 1057657236017, 988930721068, 917482541727, 842597006740, 763142806648, 677491058731, 584073728944,
    396365755476, 637178068512, 834652785729, 1002734862102, 1148729752976, 1277146037876, 1391056073961, 1492693476763,
    1583759677586, 1665597918064, 1739299002209, 1805768917003, 1865773842445, 1919971119764, 1968931168384, 2013153387809,
    2053077953050, 2089094787316, 2121550530518, 2150754057254, 2176980923668, 2200477008384, 2221461535588, 2240129615585,
    2256654402191, 2271188941035, 2283867765449, 2294808283505, 2304111992040, 2311865546306, 2318141709797, 2323000205097,
    2326488484043, 2328642432030, 2329487018824, 2329036904744, 2327297008230, 2324263037520, 2319921986844, 2314252595480,
    2307225764605, 2298804924066, 2288946336310, 2277599317854, 2264706349444, 2250203031824, 2234017823176, 2216071462631,
    2196275932182, 2174532723763, 2150730028415, 2124738194202, 2096402308441, 2065529882836, 2031870181139, 1995079879969,
    1954669442861, 1909934790031, 1859932784929, 1803768799795, 1674999055773, 1616326691713, 1561035803041, 1507840283171,
    1455619438150, 1403602898175, 1351284973308, 1298327555857, 1244492754411, 1189600057879, 1133497899903, 1076041951234,
    1017074491473, 956399348401, 893744780641, 828702414768, 760627291593, 688499888864, 610853267026, 526279288513,
    367310215431, 590233719495, 772880556779, 928216249417, 1063038158036, 1181543170419, 1286591713829, 1380263173304,
    1464141063074, 1539474992847, 1607279173728, 1668395442477, 1723535230684, 1773308445826, 1818243907369, 1858804150811,
    1895396454822, 1928381235933, 1958078570832, 1984773361169, 2008719494891, 2030143252201, 2049246132487, 2066207229418,
    2081185247809, 2094320232218, 2105735060962, 2115536746948, 2123817579404, 2130656133708, 2136118172481, 2140257457227,
    2143116487037, 2144727177173, 2145111487780, 2144282009789, 2142242512850, 2138988457567, 2134507472544, 2128779794940,
    2121778670165, 2113470703517, 2103816152000, 2092769137998, 2080277757880, 2066284045351, 2050723730032, 2033525702406,
    2014611048019, 1993891434474, 1971266495714, 1946619607333, 1919810990889, 1890666272153, 1858957285821, 1824370213602,
    1786455883217, 1744566592158, 1697834007587, 1645437486283, 1525633783581, 1471087774518, 1419767268514, 1370474902058,
    1322169186653, 1274135385925, 1225905301061, 1177166764442, 1127700956936, 1077342626305, 1025953764522, 973403621399,
    919549844216, 864215708215, 807156528343, 748004532211, 686178710707, 620760686005, 550429969910, 473922487721,
    340068917468, 546247894643, 715033015230, 858466391107, 982865736321, 1092133484983, 1188929825788, 1275188475748,
    1352381669461, 1421670758489, 1483997857981, 1540144509640, 1590770754268, 1636442014895, 1677648072168, 1714816892593,
    1748324935945, 1778505006186, 1805652352047, 1830029497170, 1851870130568, 1871382289672, 1888751001362, 1904140500529,
    1917696114277, 1929545877829, 1939801932872, 1948561747588, 1955909190576, 1961915484288, 1966640059481, 1970131328260,
    1972427390271, 1973556683012, 1973538584840, 1972383976666, 1970095766601, 1966669379759, 1962093213885, 1956349059821,
    1949412482857, 1941253158330, 1931835150457, 1921117117270, 1909052416504, 1895589075026, 1880669566507, 1864230314887,
    1846200796567, 1826502040752, 1805044198558, 1781722619099, 1756411448463, 1728953014640, 1699140029397, 1666686066573,
    1631179561176, 1592025471027, 1548425365696, 1499627346860, 1388342481134, 1337715450015, 1290156902532, 1244553531266,
    1199938550760, 1155649409398, 1111252809938, 1066460491673, 1021071002374, 974932814920, 927920002900, 879913873652,
    830785758271, 780376359337, 728465406185, 674721815881, 618622412754, 559340309053, 495687397001, 426529351752,
    314565193155, 505091390436, 660933832988, 793265626931, 907952583557, 1008619552659, 1097737954695, 1177104253768,
    1248085934361, 1311761376427, 1369005016245, 1420541869167, 1466983839983, 1508854608452, 1546607345591, 1580637628186,
    1611293070957, 1638880664479, 1663672476616, 1685910165360, 1705808612359, 1723558894619, 1739330749514, 1753274645370,
    1765523540561, 1776194393337, 1785389470257, 1793197490265, 1799694634615, 1804945446535, 1809003640316, 1811912835596,
    1813707229589, 1814412216747, 1814044963375, 1812614942575, 1810124433540, 1806568987399, 1801937860382, 1796214413458,
    1789376474800, 1781396658837, 1772242631526, 1761877305861, 1750258944133, 1737341132206, 1723072574544, 1707396633640,
    1690250496293, 1671563781205, 1651256283145, 1629234333852, 1605384869090, 1579565594967, 1551588508817, 1521192583413,
    1488001246294, 1451468572051, 1410861350521, 1365491467449, 1262279624253, 1215366319019, 1171364956751, 1129241587393,
    1088099657798, 1047325406046, 1006517912906, 965410868309, 923818572771, 881601803794, 838645387749, 794841368496,
    750073350838, 704197853958, 657016722699, 608232068689, 557373024995, 503695435736, 446130799349, 383661607742,
    290719983898, 466631651473, 610402859287, 732390319002, 838034882649, 930700261120, 1012680325908, 1085642542760,
    1150856064907, 1209321500817, 1261849938395, 1309113539638, 1351679029583, 1390030934062, 1424588112144, 1455715815377,
    1483734683814, 1508927598848, 1531545006384, 1551809128716, 1569917354368, 1586045009522, 1600347656445, 1612963024297,
    1624012650235, 1633603289343, 1641828138386, 1648767908140, 1654491772433, 1659058215916, 1662515798413, 1664903849919,
    1666253107558, 1666586302950, 1665918706867, 1664258636170, 1661607926876, 1657962375492, 1653312149387, 1647642165400,
    1640932433217, 1633158357628, 1624290989923, 1614297213507, 1603139841902, 1590777596950, 1577164919800, 1562251544150,
    1545981723178, 1528292938837, 1509113811984, 1488360733051, 1465932371761, 1441700581315, 1415495162739, 1387078624914,
    1356106931098, 1322079925573, 1284325185577, 1242213724696, 1146634540727, 1103233965933, 1062590650308, 1023745278288,
    985867069702, 948387680238, 910936074728, 873265977756, 835205889564, 796627570818, 757425433691, 717501189319,
    676749788307, 635042220566, 592200420680, 547956556898, 501887073797, 453322601796, 401302653916, 344914857115,
    268452644690, 430733961448, 563257551055, 675614422104, 772846549230, 858072500611, 933419565138, 1000434317542,
    1060293907478, 1113926294666, 1162083492898, 1205388019678, 1244364204108, 1279459855658, 1311061690547, 1339506585923,
    1365089974671, 1388072238629, 1408683672941, 1427128412365, 1443587589999, 1458221918973, 1471173833278, 1482569286542,
    1492519281801, 1501121187181, 1508459879620, 1514608749009, 1519630588796, 1523578393159, 1526496076905, 1528419130777,
    1529375222394, 1529384750623, 1528461359707, 1526612417909, 1523839464243, 1520138625343, 1515501003139, 1509913032507,
    1503356805607, 1495810357311, 1487247902625, 1477640012199, 1466953705730, 1455152433499, 1442195902319, 1428039680871,
    1412634484402, 1395924980810, 1377847858533, 1358328713079, 1337276975706, 1314577514394, 1290076569894, 1263558467364,
    1234709426311, 1203071938907, 1168030225099, 1129010113557, 1040632431430, 1000549985307, 963073217736, 927312656775,
    892498797171, 858105306085, 823788510406, 789320244849, 754541692033, 719334391501, 683601412160, 647253774622,
    610197065871, 572315583554, 533449543070, 493358338941, 451661201328, 407756338496, 360780764159, 309916692780,
    247681530022, 397262235558, 519313822462, 622710295933, 712119957699, 790431799203, 859617283015, 921110107919,
    976001698778, 1025152557366, 1069259110752, 1108897255551, 1144551529708, 1176635317579, 1205505235242, 1231471623715,
    1254806373968, 1275748883965, 1294510682310, 1311279083470, 1326220127284, 1339480980894, 1351191930457, 1361468055107,
    1370410651537, 1378108460508, 1384638734543, 1390068176846, 1394453775351, 1397843550294, 1400277230024, 1401786866671,
    1402397401105, 1402127184367, 1400988461503, 1398987822205, 1396126621593, 1392401372985, 1387804113212, 1382322739592,
    1375941315448, 1368640338887, 1360396966355, 1351185178120, 1340975867024, 1329736823119, 1317432573982, 1304024020943,
    1289467779253, 1273715076905, 1256709973153, 1238386488619, 1218663931535, 1197439157920, 1174573612962, 1149871878406,
    1123048354997, 1093685327985, 1061219863279, 1025128706072, 943534261285, 906584101279, 872092271336, 839234181098,
    807296958339, 775792736066, 744402558771, 712914375531, 681180568346, 649091442496, 616559043103, 583503515209,
    549840484950, 515466516748, 480238472149, 443940408750, 406230238617, 366567208177, 324176299488, 278324794035,
    228324292172, 366079270046, 478386085324, 573448447021, 655585367493, 727471494118, 790933131809, 847299136928,
    897581899229, 942578200924, 982932206294, 1019175996959, 1051756754328, 1081055585770, 1107400924885, 1131078302885,
    1152337632349, 1171398749662, 1188455714849, 1203680209309, 1217224267287, 1229222507407, 1239793983169, 1249043738771,
    1257064134026, 1263935986166, 1269729564932, 1274505468684, 1278315403506, 1281202882189, 1283203856721, 1284347294993,
    1284655710393, 1284145650982, 1282828153704, 1280709167700, 1277789949767, 1274067433584, 1269534573155, 1264180659549,
    1257991607984, 1250950210316, 1243036345101, 1234227133367, 1224497022993, 1213817776573, 1202158325971, 1189484438781,
    1175758112445, 1160936562763, 1144970587423, 1127801929543, 1109358983368, 1089549681151, 1068249581348, 1045282148359,
    1020388135701, 993187101719, 963165614252, 929847995244, 854635376327, 820643426964, 788967697096, 758843123320,
    729608467589, 700810444342, 672151886689, 643434699885, 614520980209, 585311248904, 555726916848, 525697099175,
    495146903364, 463984200525, 432081006162, 399243711567, 365165186175, 329359781726, 291131809533, 249825027235,
    210297739846, 337046111527, 440285936150, 527595461924, 602968170106, 668879514128, 727021471283, 778627402277,
    824634454584, 865779398831, 902657183707, 935758677767, 965495974149, 992219909229, 1016232526725, 1037796162195,
    1057140211450, 1074466278293, 1089952166210, 1103755031268, 1116013915986, 1126851819142, 1136377412326, 1144686483640,
    1151863167860, 1157981007375, 1163103877570, 1167286802244, 1170576679345, 1173012932768, 1174628102764, 1175448384806,
    1175494124909, 1174780277556, 1173316831225, 1171109205227, 1168158620600, 1164462446464, 1160014522203, 1154805454534,
    1148822886712, 1142051735299, 1134474387309, 1126070846879, 1116818815860, 1106693685461, 1095668405380, 1083713180540,
    1070794918558, 1056876306243, 1041914314506, 1025857788272, 1008643518269, 990189729633, 970385170530, 949071040410,
    926012933599, 900865616118, 873162467336, 842472918642, 773262586024, 742071006884, 713059572211, 685516523671,
    658826456142, 632566027900, 606456267294, 580310216032, 554003455148, 527447936477, 500574718230, 473321670910,
    445622821720, 417396442332, 388528328592, 358845082067, 328071146076, 295770595424, 261319244000, 224129575726,
    193516927686, 310019832415, 404818364851, 484908648847, 553982263810, 614331064816, 667527181130, 714711652492,
    756750601849, 794324120892, 827980735254, 858172502038, 885278527505, 909621239057, 931477955980, 951089318291,
    968665563338, 984391297020, 998429191768, 1010922906267, 1021999431299, 1031771005742, 1040336705710, 1047783781458,
    1054188797018, 1059618613572, 1064131247654, 1067776627935, 1070597269550, 1072628880447, 1073900911298, 1074437057966,
    1074255723856, 1073370447770, 1071790301793, 1069520262596, 1066561558574, 1062911994103, 1058566251151, 1053516167379,
    1047750988169, 1041257588434, 1034020657641, 1026022838261, 1017244803504, 1007665253687, 997260800897, 986005696826,
    973871334173, 960825411223, 946830577271, 931842246197, 915805028062, 898646806059, 880268798662, 860529085660,
    839217028391, 816021213165, 790520202417, 762327648934, 698769559818, 670244363635, 643769500929, 618678351370,
    594393675270, 570515465147, 546776675982, 523010510494, 499108667753, 474995343067, 450611304936, 425902857283,
    400812358028, 375267609747, 349166915227, 322355145267, 294585240807, 265466117000, 234438002069, 200975116724,
    177892720769, 284848088729, 371772974452, 445124178424, 508315973052, 563481883294, 612074799715, 655148388948,
    693501410615, 727760275678, 758429627667, 785924909966, 810594171133, 832733142103, 852595950990, 870402924043,
    886346391563, 900595099062, 913297624583, 924585075812, 934573256480, 943364435597, 951048814875, 957705763396,
    963404870313, 968206853501, 972164353021, 975322631702, 977720200249, 979389380126, 980356814711, 980643936928,
    980267400005, 979239476458, 977568429422, 975258859351, 972312028284, 968726162796, 964496735837, 959616726664,
    954076856547, 947865796530, 940970341361, 933375540850, 925064776016, 916019761597, 906220447845, 895644781275,
    884268262088, 872063199287, 858997499593, 845032708298, 830120805075, 814198874367, 797180146906, 778939132209,
    759288541450, 737950506098, 714549068842, 688744424428, 630531725388, 604577076347, 580547486441, 557808494828,
    535807897059, 514153915481, 492612938425, 471043657178, 449355438726, 427485021140, 405382679764, 383002703277,
    360295152153, 337196515252, 313616414750, 289416211893, 264374546103, 238140743400, 210213028924, 180121057891,
    163326133476, 261356841488, 340904754834, 407931856693, 465624906019, 515951882481, 560252594398, 599497367201,
    634420797760, 665598288411, 693492884839, 718485401955, 740894578290, 760991002536, 779007004884, 795143854496,
    809577113436, 822460702358, 833930048731, 844104570615, 853089671111, 860978366815, 867852638308, 873784566336,
    878837300608, 883065896400, 886518046120, 889234726270, 891250775630, 892595416691, 893292729799, 893362087480,
    892818554938, 891673261342, 889933745628, 887604279544, 884686169914, 881178041128, 877076098062, 872374368735,
    867064924652, 861138075582, 854582533595, 847385538699, 839532935005, 831009181290, 821797272252, 811878535144,
    801232247187, 789834986778, 777659574110, 764673352068, 750835366907, 736091667174, 720367387319, 703553606899,
    685487026370, 665925025499, 644541217505, 621051649301, 567947918594, 544533895924, 522914528690, 502459198322,
    482602636431, 463013201210, 443501429595, 423954092328, 404298657642, 384484156757, 364469890962, 344217553865,
    323684236438, 302814286949, 281527534081, 259700195892, 237134061615, 213514850011, 188392974955, 161347844933,
    149695552125, 239323117304, 311892213941, 372979679357, 425516072255, 471312471120, 511600107029, 547269360792,
    578993460405, 607299161811, 632609944391, 655273765974, 675581617621, 693780337365, 710081706355, 724669064216,
    737702227380, 749321222022, 759649173216, 768794583268, 776853160452, 783909311574, 790037379302, 795302682928,
    799762406028, 803466364206, 806457677674, 808773367156, 810444887360, 811498608833, 811956256746, 811835313303,
    811149389204, 809908568324, 808119728953, 805786844090, 802911262567, 799491971944, 795525843400, 791007858046,
    785931312960, 780288004138, 774068381979, 767261672774, 759855956785, 751838189228, 743194144082, 733908250846,
    723963278046, 713339789910, 702015253749, 689962586361, 677147764663, 663525836774, 649034210651, 633581573742,
    617031038625, 599180632742, 579765407756, 558582059786, 510476714919, 489687616448, 470508230680, 452211300540,
    434344960839, 416659290057, 399012779164, 381320424955, 363527128627, 345593424031, 327486887807, 309175911804,
    290623901821, 271782252717, 252579953290, 232906575776, 212584737679, 191332906102, 168748428833, 144455347606,
    136828017354, 218414116596, 284399772035, 339892116029, 387580548074, 429124781833, 465651256737, 497973465555,
    526705818622, 552328587169, 575227540961, 595719396341, 614068819207, 630500161590, 645205789167, 658352134519,
    670084195021, 680528944690, 689797973220, 697989565791, 705190371335, 711476763202, 716915966494, 721567006299,
    725481517879, 728704448894, 731274675879, 733225551519, 734585395464, 735377938352, 735622726707, 735335494717,
    734528507792, 733210881623, 731388879800, 729066192221, 726244195931, 722922199291, 719097669737, 714766444740,
    709922924593, 704560244756, 698670424207, 692244484455, 685272531629, 677743790580, 669646574912, 660968169181,
    651694586669, 641810144789, 631296762079, 620132811501, 608291239933, 595736449328, 582419121576, 568267922970,
    553177756285, 536999425761, 519556538793, 500782904324, 457786727963, 439843370054, 422978789868, 406674273295,
    390632840059, 374689719660, 358749468768, 342753139828, 326661336003, 310444790319, 294078354167, 277536296253,
    260787583873, 243789860301, 226480289952, 208760416706, 190471572011, 171361667194, 151070232017, 129261328768,
    120223735816, 191846634081, 249778234267, 298498728571, 340368465653, 376844239751, 408914634966, 437293210324,
    462518450115, 485010880843, 505107989297, 523086658580, 539178156520, 553578471585, 566455634534, 577955029156,
    588203328903, 597311475308, 605376976050, 612485711757, 618713382317, 624126684704, 628784288425, 632737658278,
    636031759929, 638705673960, 640793137200, 642323025363, 643319787596, 643803841133, 643791932459, 643297470053,
    642330832771, 640899657061, 639009105544, 636662118875, 633859652219, 630600897172, 626883489370, 622703701464,
    618056620473, 612936307717, 607335938603, 601247918210, 594663966920, 587575167919, 579971964872, 571844092757,
    563180416444, 553968637602, 544194806456, 533842532961, 522891722082, 511316558125, 499082392002, 486141453205,
    472429097377, 457869414431, 442421553016, 426250654731, 410108536531, 394789903163, 379999368786, 365484588336,
    351092261431, 336730787608, 322343227805, 307892165377, 293351135312, 278699292346, 263917545655, 248985128530,
    233875793369, 218552655275, 202960131781, 187010468934, 170561788787, 153388453754, 135167881246, 115600000461,
    109161676697, 174137045966, 226649075974, 270780966318, 308684025565, 341685509406, 370685636473, 396333799867,
    419119736704, 439425634167, 457557990940, 473768092738, 488265691604, 501228437960, 512808560057, 523137706717,
    532330534849, 540487421512, 547696554207, 554035572053, 559572877481, 564368703296, 568475998600, 571941177975,
    574804765577, 577101956903, 578863115000, 580114213571, 580877236491, 581170541070, 581009190830, 580405262380,
    579368130061, 577904731272, 576019814798, 573716173904, 570994865481, 567855416083, 564296015203, 560313695720,
    555904500893, 551063636751, 545785608005, 540064334809, 533893246584, 527265347733, 520173248105, 512609148373,
    504564766512, 496031185397, 486998592031, 477455865023, 467389953058, 456785002232, 445621356776, 433875309250,
    421523159337, 408561218949, 395071289046, 381355155537, 367683415593, 354364810270, 341276791583, 328305427226,
    315374592808, 302434621941, 289452284901, 276404356106, 263273417953, 250044828485, 236704170670, 223234679463,
    209614120085, 195810340133, 181774155950, 167427356798, 152643110617, 137219523549, 120868023605, 103320669168,
    99146400263, 158143301293, 205795108600, 245818055195, 280171618890, 310065216503, 336319203705, 359525238575,
    380129333636, 398479367414, 414854159212, 429482164368, 442553968378, 454230902727, 464651145728, 473934144332,
    482183887838, 489491380282, 495936543156, 501589706453, 506512798385, 510760316205, 514380134533, 517414190699,
    519899075241, 521866547854, 523343993781, 524354831818, 524918882535, 525052703320, 524769895534, 524081387921,
    522995699651, 521519185681, 519656266575, 517409644455, 514780506330, 511768715683, 508372992803, 504591084036,
    500419919738, 495855760373, 490894329801, 485530934383, 479760566091, 473577987344, 466977794897, 459954459842,
    452502340974, 444615669834, 436288509307, 427514698228, 418287827672, 408601401263, 398449673160, 387830706738,
    376756122433, 365278067440, 353539596494, 341669933436, 329794994217, 318049510451, 306387919568, 294760106133,
    283128557420, 271466551426, 259754965716, 247979653659, 236129351171, 224193867745, 212162315272, 200021105863,
    187751340352, 175324940790, 162698355727, 149801873666, 136522134450, 122678545119, 108013048655, 92286472242,
    90097587039, 143702197197, 186976799016, 223302625833, 254464319207, 281564178145, 305350147193, 326361660583,
    345005267066, 361597942659, 376393621389, 389600267080, 401391288067, 411913410661, 421292254325, 429636371124,
    437040233912, 443586489666, 449347689801, 454387642848, 458762498171, 462521633158, 465708393994, 468360725154,
    470511712717, 472190059706, 473420506937, 474224209527, 474619076843, 474620081968, 474239545505, 473487397553,
    472371420967, 470897478387, 469069725065, 466890809072, 464362060120, 461483667934, 458254850815, 454674014789,
    450738903543, 446446739150, 441794353495, 436778310250, 431395017421, 425640830828, 419512149895, 413005508912,
    406117670624, 398845735848, 391187296362, 383140686467, 374705452573, 365883318370, 356680334132, 347111929867,
    337214526223, 327064762231, 316736300191, 306300576203, 295825800921, 285377400531, 274941602959, 264497382682,
    254026725891, 243515642249, 232953485324, 222331930511, 211643882588, 200882323380, 190039012602, 179102875830,
    168057782916, 156879162324, 145528418464, 133943406404, 122022823435, 109605177609, 96459778750, 82373204064,
    81906434549, 130629293535, 169944083486, 202927444101, 231204881083, 255781177620, 277338398294, 296368520260,
    313242285722, 328248679825, 341619135508, 353543120435, 364178564475, 373659054262, 382098927273, 389596960408,
    396239094571, 402100484078, 407247065107, 411736788580, 415620611588, 418943311561, 421744167678, 424057540945,
    425913375445, 427337637224, 428352703047, 428977708290, 429228861111, 429119728494, 428661498611, 427863223073,
    426732041938, 425273393828, 423491213057, 421388115295, 418965573008, 416224081664, 413163317476, 409782287330,
    406079471429, 402052959221, 397700579236, 393020023831, 388008970374, 382665201553, 376986729452, 370971931486,
    364619712292, 357929716308, 350902634811, 343540687305, 335848429804, 327834199384, 319512843066, 310910906965,
    302073989420, 293048580961, 283881055500, 274616139979, 265294985492, 255953345155, 246590194870, 237198003673,
    227768881600, 218296074103, 208774104885, 199198407455, 189564713325, 179868262495, 170102801327, 160259247667,
    150323775877, 140274837329, 130078200556, 119678457709, 108985095455, 97853744461, 86078248707, 73468225261,
    74473576838, 118764025894, 154484937756, 184436092008, 210098073858, 232386761546, 251924147587, 269158962852,
    284429357839, 297998877935, 310078540296, 320841060747, 330430376230, 338968215984, 346558752263, 353291963047,
    359246108917, 364489587480, 369082363208, 373077096165, 376520052793, 379451855765, 381908112707, 383919952021,
    385514486208, 386715217661, 387542398128, 388013350384, 388142758692, 387942933250, 387424052745, 386594388333,
    385460511746, 384027489717, 382299066539, 380277836234, 377965405576, 375362549004, 372469356332, 369285374100,
    365809741415, 362041321294, 357978828785, 353620957736, 348966509004, 344014524502, 338764434104, 333216226738,
    327370664086, 321229566936, 314796223444, 308076000908, 301077298232, 293813069561, 286303231901, 278577452885,
    270667250960, 262604871229, 254422184474, 246149475955, 237813869489, 229437482316, 221024223576, 212572956461,
    204081187182, 195546353862, 186966167456, 178338496496, 169660989648, 160930494850, 152142253152, 143288769061,
    134358143466, 125331441248, 116178279098, 106849250132, 97263495119, 87291989781, 76750565150, 65469446136,
    67715409185, 107973397428, 140425484835, 167619595980, 190904232230, 211114138957, 228816468310, 244420487779,
    258234637019, 270499303576, 281406952465, 291115106593, 299755037946, 307437763712, 314258284160, 320298637214,
    325630133788, 330315048498, 334407929493, 337956636312, 341003179630, 343584413912, 345732618819, 347475994991,
    348839092796, 349843187803, 350506613297, 350845057744, 350871833315, 350598120310, 350033191322, 349184618244,
    348058464644, 346659465586, 344991196618, 343056233358, 340856302933, 338392428329, 335665066690, 332674242546,
    329419677102, 325900914921, 322117449785, 318068852223, 313754902362, 309175733533, 304331994921, 299225045863,
    293857200997, 288232055091, 282354929701, 276233499933, 269878671632, 263305742670, 256535435249, 249590303703,
    242493842598, 235269735324, 227941139003, 220529829055, 213055050630, 205532110662, 197966648535, 190360584360,
    182714343242, 175027813910, 167300676386, 159532373623, 151721850705, 143867100176, 135964492003, 128007802100,
    119986750552, 111884669289, 103674573582, 95312404779, 86725942176, 77799910535, 68369838844, 58284378137,
    61561899641, 98146382441, 127621004614, 152304369727, 173424516543, 191742114320, 207774229519, 221894103460,
    234383081305, 245460465079, 255301861227, 264051017674, 271827748963, 278733396770, 284854675904, 290266421288,
    295033626518, 299212993635, 302854138567, 306000549004, 308690360897, 310956999659, 312829718628, 314334058236,
    315492242976, 316323528869, 316844511026, 317069398635, 317010263105, 316677263845, 316078855298, 315221978121,
    314112236885, 312754066250, 311150887272, 309305255211, 307219000087, 304893361090, 302329115925, 299526706220,
    296486360288, 293208214818, 289692437574, 285939353963, 281949581476, 277724177775, 273264810667, 268573961706,
    263655179563, 258513403869, 253155381788, 247590188759, 241829811759, 235889511470, 229786102181, 223537314453,
    217161283016, 210676098293, 204099324923, 197447392342, 190734784622, 183973060175, 177168269312, 170323759402,
    163441525022, 156522877123, 149568700106, 142579443839, 135554922836, 128493942643, 121393729429, 114249084839,
    107051097632, 99785073091, 92427033104, 84937688603, 77252549432, 69268657212, 60839182659, 51829246206,
    55953309759, 89188163563, 115947912371, 138342198782, 157489154275, 174081807680, 188591486867, 201358554721,
    212639661884, 222634930000, 231504667905, 239380157233, 246370865028, 252569394973, 258054930261, 262895740718,
    267151052904, 270872477712, 274105124021, 276888485325, 279257159256, 281241441955, 282867827154, 284159431563,
    285136362373, 285816038715, 286213475970, 286341539822, 286211175358, 285831615461, 285210571825, 284354411347,
    283268320087, 281956456677, 280422096719, 278667769520, 276695388382, 274506375556, 272101782980, 269482410007,
    266648919485, 263601953884, 260342253653, 256870780690, 253188850822, 249298280558, 245201555019, 240902025669,
    236404147167, 231713759536, 226838407632, 221787647057, 216573155715, 211207863314, 205705515027, 200080321499,
    194346662889, 188518795088, 182610506091, 176634675759, 170602709128, 164523876576, 158404096574, 152247317376,
    146056342412, 139833282082, 133579736650, 127296784352, 120984813283, 114643203497, 108269833162, 101860337358,
    95406968506, 88896755639, 82308385250, 75606824980, 68734503936, 61599496297, 54070768411, 46028155557,
    50837594767, 81015923523, 105298150580, 125603406337, 142949529555, 157967798022, 171087794385, 182619905525,
    192798310283, 201805723542, 209788616069, 216867024607, 223141087519, 228695450745, 233602415428, 237924240285,
    241714866125, 245021236112, 247884327588, 250339974397, 252419534405, 254150440786, 255556664633, 256659108915,
    257475948506, 258022927330, 258313620940, 258359670963, 258170996399, 257755985710, 257121672851, 256273899786,
    255217467575, 253956277774, 252493465634, 250831526376, 248972435725, 246917765798, 244668797469, 242226630415,
    239592292210, 236766848123, 233751513696, 230547772687, 227157503658, 223583119135, 219827721645, 215895280105,
    211790825987, 207520656689, 203092504083, 198515557036, 193799996390, 188956701530, 183997010348, 178932517774,
    173774885080, 168535630975, 163225877404, 157856027850, 152435369676, 146971633316, 141470388083, 135935750805,
    130370893376, 124778341176, 119160094142, 113517604244, 107851627024, 102161944773, 96446934085, 90702912260,
    84923126923, 79096118265, 73202938811, 67212358628, 61073001928, 54702824844, 47984933070, 40812303827,
    46168590498, 73555992255, 95575446647, 113972330028, 129672968096, 143252295109, 155101836336, 165504701623,
    174674682764, 182778766206, 189950969285, 196301227712, 201921166302, 206888140164, 211268129244, 215117864126,
    218486422600, 221416454074, 223945137357, 226104944104, 227924258306, 229427887506, 230637491329, 231571946000,
    232247658602, 232678841392, 232877753975, 232854919353, 232619318500, 232178567160, 231539077796, 230706209079,
    229684404857, 228477324250, 227087964262, 225518776128, 223771776520, 221848654676, 219750876511, 217479786878,
    215036711227, 212423058166, 209640424646, 206690705764, 203576211332, 200299791107, 196864969305, 193276085349,
    189538428929, 185658338603, 181643196661, 177501168619, 173241007171, 168871887048, 164403265409, 159844753081,
    155205980131, 150496439743, 145725296200, 140901147298, 136031742596, 131123686842, 126182122004, 121211102964,
    116213910556, 111193244804, 106151299022, 101089726767, 96009506959, 90910699339, 85792063027, 80650478145,
    75480048693, 70270644750, 65005424417, 59656558455, 54178220975, 48497220874, 42509318906, 36119224980,
    41904755318, 66741872250, 86692722708, 103344183517, 117539106614, 129801070622, 140486977199, 149855203983,
    158101151087, 165377698697, 171807748416, 177491989931, 182514224095, 186945085432, 190844718514, 194264748236,
    197249761821, 199838446194, 202064477698, 203957230900, 205542353195, 206842238383, 207876423125, 208661923697,
    209213525953, 209544038117, 209664513740, 209584450417, 209311968629, 208853974144, 208216306716, 207403877295,
    206420795570, 205270489380, 203955817275, 202479175402, 200842599735, 199047864656, 197096578868, 194990279651,
    192730526564, 190318995741, 187757575985, 185048467775, 182194285772, 179198164198, 176063861452, 172795854205,
    169399399521, 165880524633, 162245875519, 158502586284, 154658165330, 150720397725, 146697256223, 142596811428,
    138427131368, 134196161429, 129911577334, 125580607779, 121209832172, 116804977959, 112370742047, 107910994428,
    103428970871, 98927395049, 94408518690, 89874080478, 85325182001, 80762070015, 76183798533, 71587716040,
    66968668384, 62317701155, 57619851452, 52850336712, 47968308028, 42908509111, 37578028526, 31892048430,
    38008239485, 60512752939, 78570119326, 93622631773, 106437059914, 117490265564, 127107774441, 135525694288,
    142923004528, 149440127526, 155189738651, 160263998546, 164739465284, 168680541651, 172141958542, 175170605362,
    177806907482, 180085883180, 182037969846, 183689681406, 185064140523, 186181516527, 187059391439, 187713070421,
    188155848705, 188399244032, 188453201430, 188326275570, 188025794750, 187558009714, 186928229836, 186140948739,
    185199961027, 184108471551, 182869198414, 181484470769, 179956322368, 178286581747, 176476959907, 174529136308,
    172444844003, 170225954616, 167874563683, 165393076331, 162784292160, 160051485959, 157198476734, 154229670439,
    151150052224, 147965096423, 144680679826, 141303003314, 137838523395, 134293889995, 130675885019, 126991355686,
    123247136814, 119449956887, 115606324314, 111722393618, 107803818073, 103855608327, 99882024866, 95886689117,
    91872700951, 87842713146, 83798947867, 79743150443, 75676475011, 71599289955, 67510878014, 63408981366,
    59289093498, 55143304673, 50958335136, 46712139132, 42368339235, 37868799710, 33130755610, 28078739434,
    34444112237, 54812228359, 71133238084, 84717584698, 96262804660, 106203432441, 114836790886, 122379211305,
    128995425921, 134814289537, 139938999199, 144453778194, 148428432116, 151921551016, 154982818068, 157654711499,
    159973784786, 161971648033, 163675734006, 165109906681, 166294952964, 167248986578, 167987785056, 168525075099,
    168872777597, 169041220722, 169039327469, 168874782497, 168554182055, 168083169934, 167466561812, 166708459882,
    165812359320, 164781247900, 163617699843, 162323964872, 160902053302, 159353817929, 157681033396, 155885473626,
    153968987780, 151933574912, 149781457043, 147515149433, 145137525196, 142651868645, 140061907557, 137371809797,
    134586129588, 131709750404, 128747831353, 125705759319, 122589105354, 119403582174, 116154999053, 112849210315,
    109492053886, 106089276979, 102646447358, 99168851341, 95661384797, 92128452263, 88573897443, 85001062911,
    81412860301, 77811813071, 74200057077, 70579291916, 66950675849, 63314651931, 59670681928, 56016843053,
    52349199580, 48660776776, 44939810850, 41166725082, 37309172869, 33315424725, 29111821782, 24631262797,
    31179599386, 49586953170, 64311217435, 76542709748, 86916193502, 95828194894, 103551134585, 110284689263,
    116180127103, 121355515907, 125905172077, 129905868197, 133421068812, 136503908608, 139199339230, 141545710685,
    143575959374, 145318517247, 146798020082, 148035868956, 149050682974, 149858670398, 150473937740, 150908751087,
    151173760164, 151278192974, 151230026913, 151036140872, 150702451784, 150234038370, 149635254227, 148909832002,
    148060980083, 147091472983, 146003736402, 144799927804, 143482013237, 142051840978, 140511212491, 138861950993,
    137105967680, 135245325218, 133282297403, 131219422699, 129059547532, 126805852779, 124461854680, 122031373434,
    119518496272, 116927541248, 114263024141, 111529628046, 108732173932, 105875589848, 102964876327, 100005065550,
    97001172108, 93958133749, 90880741658, 87773561966, 84640853950, 81486496391, 78313939576, 75126235804,
    71926079699, 68715830167, 65497500795, 62272710988, 59042590098, 55807622492, 52567412029, 49320325489,
    46062936323, 42789114809, 39488473734, 36143679579, 32726041620, 29189624898, 25468984343, 21504560728,
    28183146836, 44784865400, 58034066895, 69011904363, 78296732903, 86251680758, 93129233646, 99112791581,
    104340972433, 108921647652, 112940723460, 116467914744, 119560684735, 122267013426, 124627390911, 126676283302,
    128443231706, 129953691259, 131229683164, 132290310314, 133152172115, 133829703833, 134335458714, 134680346130,
    134873835510, 134924133282, 134838338281, 134622579750, 134282141146, 133821572219, 133244791366, 132555179830,
    131755669024, 130848822054, 129836910295, 128721985733, 127505949652, 126190618080, 124777784233, 123269277971,
    121667021872, 119973083014, 118189718677, 116319412995, 114364900160, 112329168901, 110215445278, 108027169616,
    105767972657, 103441653110, 101052156754, 98603556206, 96100029927, 93545838881, 90945299189, 88302749228,
    85622509848, 82908836868, 80165865988, 77397551877, 74607606000, 71799441735, 68976139306, 66140459561,
    63294865503, 60441530895, 57582324664, 54718763643, 51851925969, 48982313852, 46109646191, 43232544834,
    40348044503, 37450789414, 34531657762, 31575377828, 28556612024, 25434725902, 22151778927, 18655170629,
    25422971052, 40352247582, 52228113579, 62033245662, 70296508640, 77356472267, 83444877068, 88729699757,
    93337461314, 97366263121, 100893952777, 103983491108, 106686610562, 109046381920, 111099058466, 112875428737,
    114401827762, 115700906859, 116792230135, 117692744952, 118417159512, 118978251122, 119387122032, 119653415099,
    119785498236, 119790624293, 119675071341, 119444267145, 119102900720, 118655023244, 118104140102, 117453295501,
    116705150801, 115862057476, 114926125462, 113899287460, 112783359615, 111580098789, 110291256454, 108918628879,
    107464102891, 105929695848, 104317587710, 102630142269, 100869914348, 99039641838, 97142232230, 95180747572,
    93158389740, 91078486459, 88944477647, 86759901276, 84528377688, 82253591295, 79939268529, 77589151085,
    75206963610, 72796375508, 70360957222, 67904132670, 65429131501, 62938947490, 60436311846, 57923697492,
    55403329012, 52877183029, 50346969696, 47814088444, 45279550826, 42743860167, 40206830599, 37667313438,
    35122769047, 32568563072, 29996757898, 27394012914, 24738129999, 21993440955, 19109085641, 16039315285,
    22864347708, 36227996374, 46807046683, 55497273849, 62795602474, 69012028535, 74358485165, 78987980182,
    83015261873, 86528925589, 89598992057, 92281880842, 94623793340, 96663079849, 98431934858, 99957636248,
    101263468342, 102369422128, 103292736144, 104048321885, 104649104440, 105106300068, 105429646220, 105627595202,
    105707479645, 105675655805, 105537629193, 105298165948, 104961392558, 104530885977, 104009755723, 103400719225,
    102706171436, 101928249495, 101068893055, 100129900706, 99112982754, 98019810398, 96852061080, 95611459463,
    94299813030, 92919040808, 91471193256, 89958461408, 88383174994, 86747795621, 85054908001, 83307210824,
    81507507791, 79658698702, 77763770136, 75825785070, 73847870705, 71833203768, 69784992522, 67706454888,
    65600792168, 63471158304, 61320625124, 59152145083, 56968514355, 54772340946, 52566023865, 50351752279,
    48131508578, 45907064116, 43679960026, 41451467086, 39222518231, 36993604620, 34764620047, 32534625844,
    30301482464, 28061242159, 25807102912, 23527587489, 21203550279, 18804218475, 16285940612, 13610813342,
    20463904931, 32331388870, 41652987127, 49275894566, 55652711058, 61066084361, 65708390255, 69717785385,
    73197342010, 76226249900, 78866813870, 81169033351, 83173706745, 84914594817, 86419963382, 87713705932,
    88816176289, 89744817802, 90514647739, 91138637235, 91628014876, 91992513683, 92240575543, 92379523164,
    92415706880, 92354631694, 92201068573, 91959153023, 91632473268, 91224149844, 90736907988, 90173143968,
    89534986181, 88824351703, 88042998762, 87192575422, 86274664582, 85290825167, 84242629101, 83131693364,
    81959706067, 80728445249, 79439789267, 78095718895, 76698315061, 75249754507, 73752304667, 72208318312,
    70620228015, 68990540224, 67321828532, 65616725704, 63877913927, 62108112815, 60310064646, 58486516453,
    56640198711, 54773800648, 52889942695, 50991147317, 49079810471, 47158177082, 45228324682, 43292160135,
    41351418945, 39407658854, 37462241586, 35516297675, 33570668853, 31625820294, 29681709909, 27737591296,
    25791705087, 23840769964, 21879106538, 19897119155, 17878836624, 15798818492, 13621956388, 11321812220,
    18156963080, 28535003110, 36636531768, 43226074367, 48714156711, 53356015439, 57324254767, 60742027012,
    63700646377, 66269874764, 68504324583, 70447631225, 72135267452, 73596494107, 74855743399, 75933620125,
    76847640647, 77612788975, 78241943432, 78746210486, 79135191003, 79417196603, 79599428583, 79688128324,
    79688705633, 79605849725, 79443626388, 79205563953, 78894730125, 78513801214, 78065125011, 77550778233,
    76972619279, 76332336805, 75631494483, 74871572081, 74054002847, 73180206930, 72251620326, 71269718646,
    70236034836, 69152170193, 68019798956, 66840669083, 65616600953, 64349485034, 63041279054, 61694004823,
    60309744618, 58890636940, 57438871346, 55956682051, 54446339940, 52910142683, 51350402618, 49769432167,
    48169526664, 46552944701, 44921886464, 43278471085, 41624714725, 39962511855, 38293622546, 36619668432,
    34942130342, 33262341404, 31581470822, 29900494160, 28220145667, 26540846453, 24862598435, 23184825712,
    21506128300, 19823880921, 18133555732, 16427590203, 14693692183, 12913221199, 11063535877, 9138971535,
)
# fmt: on


if __name__ == "__main__":
    main()
