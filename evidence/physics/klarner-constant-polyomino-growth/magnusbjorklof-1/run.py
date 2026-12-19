# SPDX-License-Identifier: Apache-2.0
# Modified from CaseyRDolan, parallel catalogue #1149,
# revision 8725339fc066899002b6afbe015328265f3b5994.
# Two-sided extensions over runs, revised prices, span and return cap.
"""Klarner upper certificate. See README.md for proof and credits.

The full upper scan and the return comparisons are adapted from
Smart-turtle #1081 (791615ea797ad1078622b19047799325da0ca185) and
mrcoven94 #971 (b4a393df30db1311d9cd69954f7c093208da4dcb).
Changes include thin_returns, a taller return computation, new seam
prices, the local coding argument and the final rational tests.
"""
import gc
import json
import os
import sys
import time
from collections import Counter
from fractions import Fraction as F
from math import prod

if not __debug__:
    raise SystemExit(1)

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

_trim = lambda: None

start_ns = time.monotonic_ns()
import numpy as np


def log(*args):
    print(
        (time.monotonic_ns() - start_ns) // 10**6,
        "ms",
        *args,
        file=sys.stderr,
        flush=True,
    )


# Packed geometry adapted from TheBeems (#400) and mrcoven94-2 (#478).
_U = np.uint64
_LOW = _U(0x1111111111111111)
_REJECT = _U(2**64 - 1)
_END = _U(2**64 - 2)
_CHUNK = 131072
_FIRST = np.zeros(67, dtype=np.uint64)
_residues = [pow(16, row, 67) for row in range(16)]
if len(set(_residues)) != 16 or 0 in _residues:
    raise ArithmeticError("ambiguous first-row lookup")
_FIRST[_residues] = np.arange(16, dtype=np.uint64)


def _same(words, label):
    difference = words ^ (_LOW * label)
    pairs = difference | (difference >> _U(1))
    return _LOW & ~(pairs | (pairs >> _U(2)))


def _forget(rest, label, continued=False):
    matches = _same(rest, label)
    first = np.maximum(_U(1), _FIRST[(matches & (_U(0) - matches)) % _U(67)])
    relabeled = rest ^ (matches * (label ^ first))
    closed = np.where((rest != 0) | continued, _REJECT, _END)
    return np.where(label == 0, rest, np.where(matches == 0, closed, relabeled))


def _cell(words, row, occupied):
    shift = _U(4 * row)
    field = _U(15) << shift
    left = (words >> shift) & _U(15)
    if not occupied:
        return _forget(words & ~field, left)
    below = (words >> _U(4 * (row - 1))) & _U(15)
    small = np.minimum(left, below)
    large = np.maximum(left, below)
    merged = words ^ (_same(words, large) * (large ^ small))
    joined = np.where(small != 0, merged, words)
    label = np.where(small != 0, small, np.where(large != 0, large, _U(row)))
    return (joined & ~field) | (label << shift)


def _update(words, width, layer, choice):
    if layer == 0:
        pair = _U((choice & 1) | ((choice & 2) << 3))
        old_pair = words & _U(255)
        removed = (old_pair != 0) & ((old_pair & pair) == 0)
        result = _forget(words & ~_U(255), removed.astype(np.uint64), pair != 0)
        return np.where(result < _END, result | pair, result)
    if layer < width - 3:
        return _cell(words, layer + 1, choice != 0)

    middle = _cell(words, width - 2, (choice & 2) != 0)
    result = _cell(middle, width - 1, (choice & 1) != 0)
    result[middle == _REJECT] = _REJECT
    result[middle == _END] = _REJECT if choice & 1 else _END
    if choice == 0:
        result[words == 0] = _REJECT
    return result


def _partitions(run_count):
    def visit(prefix, exposed):
        if len(prefix) == run_count:
            yield prefix
            return
        fresh = len(prefix)
        yield from visit(prefix + (fresh,), exposed + (fresh,))
        for i, first_run in enumerate(exposed):
            yield from visit(prefix + (first_run,), exposed[: i + 1])

    return np.array(list(visit((), ())), dtype=np.intp)


def _initial(width):
    groups = [[] for _ in range((width + 1) // 2 + 1)]
    for occupancy in range(1, 1 << width):
        starts = []
        fields = []
        while occupancy:
            row = (occupancy & -occupancy).bit_length() - 1
            tail = occupancy >> row
            length = ((tail + 1) & ~tail).bit_length() - 1
            starts.append(max(1, row))
            fields.append(((1 << (4 * length)) - 1) // 15 << (4 * row))
            occupancy ^= ((1 << length) - 1) << row
        groups[len(starts)].append((starts, fields))

    sections = [np.zeros(1, dtype=np.uint64)]
    for run_count, group in enumerate(groups[1:], 1):
        packed = np.asarray(group, dtype=np.uint64)
        starts, fields = packed[:, 0], packed[:, 1]
        blocks = _partitions(run_count)
        words = np.zeros((len(group), len(blocks)), dtype=np.uint64)
        for run in range(run_count):
            words |= starts[:, blocks[:, run]] * fields[:, run, None]
        sections.append(words.ravel())
    initial = np.concatenate(sections)
    initial.sort()
    return initial


def _image_set(images):
    words = images.flatten()
    words.sort()
    words = words[: np.searchsorted(words, _END)]
    distinct = np.ones(len(words), dtype=np.bool_)
    distinct[1:] = words[1:] != words[:-1]
    return words[distinct]


def _indices(images, new):
    indices = np.full(len(images), -2, dtype=np.int32)
    for start in range(0, len(images), _CHUNK):
        words = images[start : start + _CHUNK]
        active = words < _END
        keys = words[active]
        targets = np.searchsorted(new, keys)
        if np.any(targets >= len(new)) or np.any(new[targets] != keys):
            raise ValueError(f"unlisted frontier in source chunk starting at {start}")
        chunk = indices[start : start + _CHUNK]
        chunk[active] = targets
        chunk[words == _END] = -1
    return indices


def geometry(W):
    if not 4 <= W <= 16:
        raise ValueError("the packed strip width must be between 4 and 16")
    initial_w = old = _initial(W)
    for layer in range(W - 2):
        if layer == W - 3:
            buf = np.empty(len(old), dtype=np.uint64)
            arcs = []
            for choice in range(4):
                for start in range(0, len(old), _CHUNK):
                    stop = start + _CHUNK
                    buf[start:stop] = _update(old[start:stop], W, layer, choice)
                arcs.append(_indices(buf, initial_w))
            del buf
            yield old, initial_w, arcs
            old = initial_w
            continue
        n_ch = 4 if layer == 0 else 2
        buf = np.empty(len(old), dtype=np.uint64)
        uniq_parts = []
        images = []
        for choice in range(n_ch):
            for start in range(0, len(old), _CHUNK):
                stop = start + _CHUNK
                buf[start:stop] = _update(old[start:stop], W, layer, choice)
            images.append(buf.copy())
            buf.sort()
            u_c = buf[: np.searchsorted(buf, _END)]
            if len(u_c):
                d = np.ones(len(u_c), dtype=np.bool_)
                d[1:] = u_c[1:] != u_c[:-1]
                uniq_parts.append(u_c[d].copy())
            del u_c
        new = _image_set(np.concatenate(uniq_parts))
        del uniq_parts
        if len(new) > np.iinfo(np.int32).max:
            raise OverflowError("frontier count exceeds signed index range")
        arcs = [_indices(words, new) for words in images]
        del images
        del buf
        yield old, new, arcs
        old = new


W = 16
D = W - 1


def units(*values):
    return [F(k, 10**7) for k in values]


a, g, e, b = units(13000243, 3491063, 4111809, 2911540)
pr = units(
    10000000, 7720000, 7820000, 8860000, 9509493, 8554179, 7790000, 4740000, 7930000
)
discount = F(9296457, 10**7)
t = F(782, 1000)
zhalf = units(2672568, 2427533, 2374036, 2345332, 2329495, 2320700, 2319210)
hhalf = units(8930000, 9690000, 10040000, 10220000, 10310000, 10360000, 10380000)
vhalf = units(9490000, 10050000, 10360000, 10520000, 10610000, 10650000, 10670000)
z = [F(1), *zhalf, *reversed(zhalf)]
h = [F(1), *hhalf, *reversed(hhalf)]
v = [F(1), t, *vhalf, *reversed(vhalf[:-1]), t]
pr[7] = F(4641, 10000)
pr[3] *= F(10014, 10000)
pr[4] = F(885,1000)
for k, scale in ((1, F(10076, 10000)), (2, F(10097, 10000))):
    pr[k] *= scale
    pr[4+2*k] /= scale
pr[6] *= F(998,1000)
pr[6]*=F(991,1000)
pr[4]*=F(993,1000)
pr[4]*=F(9993,10000)
pr[5]*=F(9993,10000)
pr[6]*=F(9981,10000)
pr[8]*=F(9992,10000)
c1, c2 = pr[7] / pr[1], pr[7] / pr[2]


def allows(i, u):
    if i >= 6:
        return u not in (1, 2)
    if i in (1, 2):
        return u == 0 or (u > 2 and not (i & (u - 2)))
    return i == 0 or u not in (1, 2) or not ((i - 2) & u)


def partitions(n, prefix=(), exposed=()):
    if len(prefix) == n:
        yield prefix
        return
    fresh = len(prefix)
    yield from partitions(n, prefix + (fresh,), exposed + (fresh,))
    for i, r in enumerate(exposed):
        yield from partitions(n, prefix + (r,), exposed[: i + 1])


def initial(width):
    yield 0
    for mask in range(1, 1 << width):
        runs = []
        while mask:
            r = (mask & -mask).bit_length() - 1
            m = mask >> r
            size = ((m + 1) & ~m).bit_length() - 1
            runs.append((max(1, r), ((16**size - 1) // 15) << (4 * r)))
            mask ^= (2**size - 1) << r
        for part in partitions(len(runs)):
            yield sum(runs[k][0] * field for k, (_, field) in zip(part, runs))


def groups(words, j):
    assert len(words) < 2**26

    def occ(r):
        return ((words >> (4 * r) & 15) != 0).astype(np.int8)

    status = 2 * occ(0) + occ(D)
    if j == 0:
        sub = occ(1)
    elif j == D - 2:
        sub = 2 * occ(D - 2) + occ(D - 1)
    else:
        sub = 2 * occ(j) + occ(j + 1)
    key = 4 * status + sub
    order = key.argsort(kind="stable").astype(np.int32)
    edges = np.r_[0, np.bincount(key, minlength=16).cumsum()]
    rank = np.empty(len(words), np.int32)
    sizes = []
    for k in range(4):
        n = int(edges[4 * k + 4] - edges[4 * k])
        rank[order[edges[4 * k] : edges[4 * k + 4]]] = np.arange(n, dtype=np.int32)
        sizes.append(n)
    assert rank[0] == 0 and words[0] == 0 and len(words) < 2**26
    return sizes, rank, order, edges, status


def flags(occupied):
    return (3, 4) if occupied else (0, 1, 2)


def sizes_of(counts):
    return {
        (u, w): n
        for s, n in enumerate(counts)
        for u in flags(s // 2)
        for w in flags(s % 2)
    }


# Reflection is only a proposal shortcut. The actual transfer test
# applies every layer to the complete vector, independently of this map.
flip = {}
def reflect(words, info):
    sizes, rank, order, cuts, status = info
    for k in range(4):
        other = (k%2)*2 + k//2
        indices = order[cuts[4*k]:cuts[4*k+4]]
        a = words[indices]
        # For each original label find the first reflected row bearing it.
        key = np.zeros(len(a),np.uint64)
        for r in range(W):
            label = (a >> (4*(D-r))) & 15
            # Lowest reflected representative = highest old representative.
            # Keep its row in a per-label array.
            if not r:
                reps = np.zeros((16,len(a)),np.uint64)
                col = np.arange(len(a))
            old = reps[label,col]
            v0 = np.where((old==0)&(label!=0),max(1,r),old)
            reps[label,col] = v0
            key |= v0 << (4*r)
        pos = np.searchsorted(words,key)
        assert (words[pos]==key).all() and (status[pos]==other).all()
        flip[k] = rank[pos]

def graph():
    layers = []
    src = initial_dst = None
    for j, (old, new, arcs) in enumerate(geometry(W)):
        if not j:
            g0 = groups(old, 0)
            reflect(old,g0)
            initial_dst = (g0[0], g0[1], g0[4])
            src = (g0[0], g0[2], g0[3])
            del g0
        if j == D - 2:
            m, rank, status = initial_dst
            next_src = None
        else:
            gd = groups(new, j + 1)
            m, rank, status = gd[0], gd[1], gd[4]
            next_src = (gd[0], gd[2], gd[3])
            del gd
        n, order, edges = src
        pieces = []
        n_opts = len(arcs)
        for o in range(n_opts):
            arc = arcs[o]
            arcs[o] = None
            for s in range(4):
                offset = edges[4 * s]
                dest = (
                    2 * (o % 2) + s % 2
                    if not j
                    else s // 2 * 2 + o % 2
                    if j == D - 2
                    else s
                )
                for r in range(4):
                    i = 4 * s + r
                    if edges[i] == edges[i + 1]:
                        continue
                    sl = slice(int(edges[i] - offset), int(edges[i + 1] - offset))
                    ix = order[edges[i] : edges[i + 1]]
                    raw = arc[ix]
                    assert np.all((raw < 0) | (status[raw] == dest))
                    links = rank[raw]
                    links[raw < 0] = m[dest] - 1 - raw[raw < 0]
                    assert links.min() >= 0 and links.max() <= m[dest] + 1
                    pieces.append((s, r, sl, o, links))
            del arc
        del rank, status, order, edges, old, new, arcs
        # Restore canonical piece order (s, r, o) so o=0 precedes o=1 for every (s, r).
        pieces.sort(key=lambda p: (p[0], p[1], p[3]))
        layers.append((j, sizes_of(n), sizes_of(m), pieces))
        src = next_src
    del src, initial_dst
    gc.collect()
    log("graph", [sum(p[1].values()) for p in layers])
    return layers


def common(o, r):
    return z[o // 2] * (h[1] if (o // 2 and r % 2) else 1) * (t if o == 3 else 1)


def ordinary(old, o, r):
    if not o % 2:
        mask = r % 2 + 2 * (o // 2)
        yield (
            (0, pr[mask + 2] ** 2 if mask else 1)
            if old == 2
            else ((0, 2, 0, 1, 1)[old], 1)
        )
    elif old == 4:
        yield 4, e
    elif old < 3:
        fee = a * (pr[old] * pr[4 + 2 * old] if old else 1)
        yield 3, fee * ((discount**2 if old else 1) - g / e)
        yield 4, fee * g / e


def weights(j, r, o, u, w):
    if j == 0:
        for k, f in ordinary(u, o, r):
            yield (k, w), common(o, r) * f
    elif j == D - 2:
        for k, f in ordinary(w, o, r):
            yield (u, k), common(o, r) * (v[D - 1] if o // 2 and r // 2 else 1) * f
    else:
        yield (
            (u, w),
            z[j + 1] * (h[j + 1] if r % 2 else 1) * (v[j + 1] if r // 2 else 1)
            if o
            else F(1),
        )


BITS = 21
ONE = 1 << BITS
CHUNK = 32768
CHUNK64 = 8192
CHUNK32 = 4096
FUNIT = 1 << 39
GUNIT = 1 << 29
GUNIT_U32_CODE = (4 << 26) | (1 << 25)  # exact decode: (1 << 25) << 4 == 1 << 29 == GUNIT


def ceilrat(r):
    return -(-r.numerator // r.denominator)


def coef(r):
    assert isinstance(r, F) and 0 <= r <= 2
    return ceilrat(ONE * r)


def times(x, k, temporary=False):
    assert 0 <= k <= 2 * ONE
    if k == ONE:
        return x
    if int(x.max(initial=0)) * k < 2**64 - ONE:
        val = x.view(np.uint64)
        if temporary:
            val *= k
        else:
            val = val * k
        val += ONE - 1
        val >>= BITS
        return val.view(np.int64)
    return (x >> BITS) * k + (((x & (ONE - 1)) * k + (ONE - 1)) >> BITS)


def prepare(layer, only=None):
    j, n, m, pieces = layer
    entries = []
    for s, r, sl, o, links in pieces:
        for u in flags(s // 2):
            if only is not None and u != only:
                continue
            for w in flags(s % 2):
                for key, price in weights(j, r, o, u, w):
                    entries.append(((u, w), sl, key, links, coef(price)))
    if only is not None:
        n = {k: i for k, i in n.items() if k[0] == only}
        m = {k: i for k, i in m.items() if k[0] == only}
    return n, m, entries


def blank(n):
    return {k: np.zeros(size + 2, np.int64) for k, size in n.items()}


def safe(x, forward=False, return_max=False):
    assert all(len(a0) < 2**27 for a0 in x.values())
    assert all(a0.dtype == np.int64 for a0 in x.values())
    mx = max(int(a0.view(np.uint64).max()) for a0 in x.values())
    assert mx < 2**58
    if forward:
        scale_sum = sum(len(a0) + int((a0 >> 24).sum()) for a0 in x.values())
        assert scale_sum < 2**35
        return mx if return_max else scale_sum << 24
    return mx


def apply(op, x, forward, unit, consume=False, budget=None):
    n, m, entries = op
    assert unit in (FUNIT, GUNIT)
    if budget is None:
        safe(x if forward else {k: x[k] for k in {e0[2] for e0 in entries}}, forward)
    else:
        cap = 2**59 if forward else 2**58
        if not budget or budget[0] >= cap:
            budget[:] = [safe(x, forward)]
        by_source = Counter()
        for key, sl, dest, links, k in entries:
            by_source[key, sl.start, sl.stop] += k
        bound = max(by_source.values())
        assert budget[0] < cap
        if forward:
            budget[0] = (budget[0] * bound // ONE) + 6 * sum(map(len, x.values()))
        else:
            budget[0] = (max(unit, budget[0]) * bound // ONE) + 6
        assert budget[0] < 2**63
    if not forward:
        for a0 in x.values():
            a0[-2:] = (unit, 0)
    y = {} if consume else blank(m if forward else n)
    if consume:
        entries = sorted(entries, key=lambda op0: (op0[0][1], op0[0][0]))
        assert not forward
        remaining = Counter(entry[2] for entry in entries)
    for key, sl, dest, links, k in entries:
        assert 0 <= k <= 2 * ONE
        if forward:
            val = x[key][sl]
            if k != ONE:
                val = times(val, k)
            np.add.at(y[dest], links, val)
        else:
            val = np.take(x[dest], links, mode="clip")
            if k != ONE:
                val = times(val, k, temporary=True)
            if consume:
                if key not in y:
                    y[key] = np.zeros(n[key] + 2, np.int64)
                remaining[dest] -= 1
                if not remaining[dest]:
                    del x[dest]
            y[key][sl] += val
    if consume:
        assert y.keys() == n.keys()
    for a0 in y.values():
        a0[-2:] = 0
    return y


# Precompiled single-u backward engines (exact int64 GUNIT=2^29)
# and L2-chunked int64 forward engine. Zero floats; mathematically asserted overflow bounds.
KEYS_BY_S = tuple(
    tuple((u, w) for u in flags(s // 2) for w in flags(s % 2)) for s in range(4)
)
COL_OF = {k: (s, c) for s, ks in enumerate(KEYS_BY_S) for c, k in enumerate(ks)}


def encode_u32_mant26(arr_i64):
    """Exact pure-integer 32-bit upper-bound encoding: 26-bit ceil mantissa + 6-bit shift (< 0.03 ppm)."""
    out = np.empty(arr_i64.shape, np.uint32)
    flat_in = arr_i64.reshape(-1)
    flat_out = out.reshape(-1)
    n_v = len(flat_in)
    for off in range(0, n_v, 65536):
        v = flat_in[off : off + 65536]
        assert v.min() >= 0 and v.max() < 2**58
        tmp = v >> 26
        sh = np.zeros(len(v), np.uint8)
        for bit in (16, 8, 4, 2, 1):
            ge = tmp >= (1 << bit)
            sh[ge] += bit
            tmp[ge] >>= bit
        sh[tmp != 0] += 1
        sh64 = sh.astype(np.int64)
        m = (v + ((np.int64(1) << sh64) - 1)) >> sh64
        ov = m >= (1 << 26)
        m[ov] >>= 1
        sh[ov] += 1
        assert int(m.max(initial=0)) < (1 << 26) and int(sh.max(initial=0)) <= 40
        assert ((m << sh.astype(np.int64)) >= v).all()
        flat_out[off : off + len(v)] = (sh.astype(np.uint32) << 26) | m.astype(np.uint32)
    return out


def build_engines(layers, path):
    buf1d = np.empty(CHUNK, np.int64)
    buf1d_lo = np.empty(CHUNK, np.int64)
    buf2d_64 = [np.empty((CHUNK64, len(ks)), np.int64) for ks in KEYS_BY_S]
    buf2d_3 = np.empty((CHUNK64, 3), np.int64)
    buf2d_2 = np.empty((CHUNK64, 2), np.int64)

    max_n_int_s = tuple(
        max(layers[j][1][KEYS_BY_S[s][0]] for j in range(1, D - 1)) for s in range(4)
    )
    # Full-s pool for dominate_bwd (Order B has NO A in RAM -> 37.5 MiB each, 4x fewer links reads!)
    max_s_elems_full = max(
        (max_n_int_s[s] + 2) * len(KEYS_BY_S[s]) for s in range(4)
    )
    # Single-u 2D pool for marked/tail (<= 18.75 MiB each -> 37.5 MiB total, full 2D speed!)
    max_s_elems_rev = max(
        (max_n_int_s[0] + 2) * 3,
        (max_n_int_s[1] + 2) * 2,
        (max_n_int_s[2] + 2) * 3,
        (max_n_int_s[3] + 2) * 2,
    )
    max_1d_fwd = max(
        max(layers[j][2][ks[0]] for j in range(D - 1)) for ks in KEYS_BY_S
    ) + 2

    pools = {"bwd_ping": None, "bwd_pong": None, "fwd_ping": None, "fwd_pong": None}

    def init_bwd_pool(full=True):
        sz = max_s_elems_full if full else max_s_elems_rev
        pools["bwd_ping"] = np.empty(sz, np.int64)
        pools["bwd_pong"] = np.empty(sz, np.int64)

    def free_bwd_pool():
        pools["bwd_ping"] = None
        pools["bwd_pong"] = None

    def init_fwd_pool():
        pools["fwd_ping"] = np.empty(max_1d_fwd, np.int64)
        pools["fwd_pong"] = np.empty(max_1d_fwd, np.int64)

    def free_fwd_pool():
        pools["fwd_ping"] = None
        pools["fwd_pong"] = None

    def get_bwd_pools():
        return pools["bwd_ping"], pools["bwd_pong"]

    def compile_seam_bwd(j):
        _, n_j, _, pieces_j = layers[j]
        n_geom = tuple(n_j[ks[0]] for ks in KEYS_BY_S)
        ops_by_s = [[], [], [], []]
        max_k = 0
        for s_src, r0, sl, o, links in pieces_j:
            s_dst = (2 * (o % 2) + s_src % 2) if j == 0 else ((s_src // 2) * 2 + o % 2)
            by_cd = {}
            for u in flags(s_src // 2):
                for w in flags(s_src % 2):
                    cs = COL_OF[u, w][1]
                    for key_dst, price in weights(j, r0, o, u, w):
                        sd, cd = COL_OF[key_dst]
                        assert sd == s_dst
                        kv = coef(price)
                        if kv > max_k:
                            max_k = kv
                        by_cd.setdefault(cd, []).append((cs, kv))
            if by_cd:
                ops_by_s[s_src].append(
                    (sl, s_dst, links, tuple((cd, tuple(lst)) for cd, lst in by_cd.items()))
                )
        return n_geom, tuple(tuple(lst) for lst in ops_by_s), max_k

    def compile_seam13_u(s_base):
        _, n_j, _, pieces_j = layers[D - 2]
        n_geom = (n_j[KEYS_BY_S[s_base][0]], n_j[KEYS_BY_S[s_base + 1][0]])
        u_rep = 0 if s_base == 0 else 3
        ops_by_ls = ([], [])
        max_k = 0
        for s_src, r0, sl, o, links in pieces_j:
            if s_src // 2 != s_base // 2:
                continue
            ls_src = s_src & 1
            ls_dst = o % 2
            by_cd = {}
            for w_idx, w in enumerate(flags(ls_src)):
                for key_dst, price in weights(D - 2, r0, o, u_rep, w):
                    assert key_dst[0] == u_rep
                    w_dst = key_dst[1]
                    cd = w_dst if ls_dst == 0 else w_dst - 3
                    kv = coef(price)
                    if kv > max_k:
                        max_k = kv
                    by_cd.setdefault(cd, []).append((w_idx, kv))
            if by_cd:
                ops_by_ls[ls_src].append(
                    (sl, ls_dst, links, tuple((cd, tuple(lst)) for cd, lst in by_cd.items()))
                )
        return n_geom, (tuple(ops_by_ls[0]), tuple(ops_by_ls[1])), max_k

    seam0_bwd = compile_seam_bwd(0)
    seam13_bwd = compile_seam_bwd(D - 2)
    seam13_u = (compile_seam13_u(0), compile_seam13_u(2))

    int_bwd = {}
    for j in range(1, D - 2):
        _, n_j, _, pieces_j = layers[j]
        n_geom = tuple(n_j[ks[0]] for ks in KEYS_BY_S)
        by_s = [[] for _ in range(4)]
        max_k = 0
        for s, r0, sl, o, links in pieces_j:
            price = (
                z[j + 1] * (h[j + 1] if r0 % 2 else 1) * (v[j + 1] if r0 // 2 else 1)
                if o
                else F(1)
            )
            kv = coef(price)
            if kv > max_k:
                max_k = kv
            by_s[s].append((sl, links, kv))
        for status, entries in enumerate(by_s):
            cursor = 0
            assert len(entries)%2 == 0
            for (sl0,_,k0),(sl1,_,k1) in zip(entries[::2],entries[1::2]):
                assert sl0 == sl1 and sl0.start == cursor
                assert k0 == ONE and 0 <= 10*k1 <= 3*ONE
                cursor = sl0.stop
            assert cursor == n_geom[status]
        int_bwd[j] = (n_geom, tuple(tuple(lst) for lst in by_s), max_k)

    # Precompile L2-chunked forward engine (with verified injective direct assigns + O(1) key lookup).
    fwd_ops = []
    for j, op in enumerate(path):
        n_j, m_j, entries = op
        max_k = max(e0[4] for e0 in entries)
        if 1 <= j <= D - 2 - 1:
            _, _, _, pieces_j = layers[j]
            inj_map = {}
            for s in range(4):
                m_g = m_j[KEYS_BY_S[s][0]]
                seen = np.zeros(m_g + 2, dtype=np.bool_)
                for s0, r0, sl, o0, links in pieces_j:
                    if s0 == s and o0 == 0 and r0 in (0, 2):
                        act = links < m_g
                        if act.all():
                            before = int(seen.sum())
                            seen[links] = True
                            if int(seen.sum()) == before + len(links):
                                inj_map[s, sl.start, sl.stop, o0] = True
            by_k = {}
            for key, sl, dest, links, k in entries:
                assert key == dest
                assert k == ONE or 10*k <= 3*ONE
                s = COL_OF[key][0]
                is_direct = (k == ONE) and inj_map.get((s, sl.start, sl.stop, 0), False)
                by_k.setdefault(key, []).append((sl, links, k, is_direct))
            by_key = {}
            for key, ops_k in by_k.items():
                directs = tuple(x for x in ops_k if x[3])
                others = tuple(x for x in ops_k if not x[3])
                by_key[key] = (directs, others)
            fwd_ops.append(("int", n_j, m_j, by_key, max_k))
        else:
            by_grp = {}
            for e0 in entries:
                grp = e0[0][1] if j == 0 else e0[0][0]
                assert (e0[2][1] if j == 0 else e0[2][0]) == grp
                by_grp.setdefault(grp, []).append(e0)
            grouped = tuple((grp, tuple(lst)) for grp, lst in sorted(by_grp.items()))
            fwd_ops.append(("seam", n_j, m_j, grouped, max_k))

    # --- Full-s 2D int64 backward primitives (4 calls/pass -> 3x faster dominate_bwd!) ---
    def bwd_seam0_s(X_in, s_src, unit):
        """Seam 0 for a single s_src in {0, 1, 2, 3} (reads only X_in[s_src&1] and X_in[2+(s_src&1)]!)."""
        n_geom, ops_by_s, max_k = seam0_bwd
        ls = s_src & 1
        s_a, s_b = ls, 2 + ls
        mx = max(unit, int(X_in[s_a].view(np.uint64).max()), int(X_in[s_b].view(np.uint64).max()))
        assert mx < 2**58 and mx * max_k < 2**64 - ONE
        X_in[s_a][-2] = unit
        X_in[s_a][-1] = 0
        X_in[s_b][-2] = unit
        X_in[s_b][-1] = 0
        ys_f = np.zeros((n_geom[s_src] + 2, len(KEYS_BY_S[s_src])), np.int64)
        for sl, s_dst, links, by_cd in ops_by_s[s_src]:
            xs_f = X_in[s_dst]
            n_el = len(links)
            for off in range(0, n_el, CHUNK64):
                end = min(n_el, off + CHUNK64)
                ys_s = ys_f[sl.start + off : sl.start + end]
                b = buf2d_64[s_dst][: end - off]
                np.take(xs_f, links[off:end], axis=0, mode="clip", out=b)
                for cd, cs_ks in by_cd:
                    col = b[:, cd]
                    for cs, kv in cs_ks:
                        if kv == ONE:
                            ys_s[:, cs] += col
                        else:
                            t0 = buf1d[: end - off]
                            tu = t0.view(np.uint64)
                            np.multiply(col.view(np.uint64), kv, out=tu)
                            tu += ONE - 1
                            tu >>= BITS
                            ys_s[:, cs] += t0
        ys_f[-2:] = 0
        return ys_f

    def bwd_seam13_s(X1, s_src, out_buf, unit):
        n_geom, ops_by_s, max_k = seam13_bwd
        s_a, s_b = (s_src & ~1), (s_src | 1)
        mx = max(unit, int(X1[s_a].view(np.uint64).max()), int(X1[s_b].view(np.uint64).max()))
        assert mx < 2**58 and mx * max_k < 2**64 - ONE
        X1[s_a][-2] = unit
        X1[s_a][-1] = 0
        X1[s_b][-2] = unit
        X1[s_b][-1] = 0
        mc = len(KEYS_BY_S[s_src])
        ys_f = out_buf[: (n_geom[s_src] + 2) * mc].reshape(n_geom[s_src] + 2, mc)
        ys_f.fill(0)
        for sl, s_dst, links, by_cd in ops_by_s[s_src]:
            xs_f = X1[s_dst]
            n_el = len(links)
            for off in range(0, n_el, CHUNK64):
                end = min(n_el, off + CHUNK64)
                ys_s = ys_f[sl.start + off : sl.start + end]
                b = buf2d_64[s_dst][: end - off]
                np.take(xs_f, links[off:end], axis=0, mode="clip", out=b)
                for cd, cs_ks in by_cd:
                    col = b[:, cd]
                    for cs, kv in cs_ks:
                        if kv == ONE:
                            ys_s[:, cs] += col
                        else:
                            t0 = buf1d[: end - off]
                            tu = t0.view(np.uint64)
                            np.multiply(col.view(np.uint64), kv, out=tu)
                            tu += ONE - 1
                            tu >>= BITS
                            ys_s[:, cs] += t0
        ys_f[-2:] = 0
        return ys_f

    def bwd_seam13_u64(X1_u, s_base, ls_src, out_buf, unit):
        n_geom13, ops_by_ls, max_k = seam13_u[s_base // 2]
        mx = max(unit, int(X1_u[0].view(np.uint64).max()), int(X1_u[1].view(np.uint64).max()))
        assert mx < 2**58 and mx * max_k < 2**64 - ONE
        X1_u[0][-2] = unit
        X1_u[0][-1] = 0
        X1_u[1][-2] = unit
        X1_u[1][-1] = 0
        mc = 3 if ls_src == 0 else 2
        ys_f = out_buf[: (n_geom13[ls_src] + 2) * mc].reshape(n_geom13[ls_src] + 2, mc)
        ys_f.fill(0)
        b_pair = (buf2d_3, buf2d_2)
        for sl, ls_dst, links, by_cd in ops_by_ls[ls_src]:
            xs_f = X1_u[ls_dst]
            n_el = len(links)
            for off in range(0, n_el, CHUNK64):
                end = min(n_el, off + CHUNK64)
                ys_s = ys_f[sl.start + off : sl.start + end]
                b = b_pair[ls_dst][: end - off]
                np.take(xs_f, links[off:end], axis=0, mode="clip", out=b)
                for cd, cs_ks in by_cd:
                    col = b[:, cd]
                    for cs, kv in cs_ks:
                        if kv == ONE:
                            ys_s[:, cs] += col
                        else:
                            t0 = buf1d[: end - off]
                            tu = t0.view(np.uint64)
                            np.multiply(col.view(np.uint64), kv, out=tu)
                            tu += ONE - 1
                            tu >>= BITS
                            ys_s[:, cs] += t0
        ys_f[-2:] = 0
        return ys_f

    def bwd_int_u64(xs, cur_buf, alt_buf, s, unit):
        mc = xs.shape[1]
        if mc == len(KEYS_BY_S[s]):
            b = buf2d_64[s]
        elif mc == 3:
            b = buf2d_3
        else:
            b = buf2d_2
        # A row has a unit term and a term of weight at most 3/10.
        # Rescan only when the propagated maximum cannot certify safety.
        mx = max(unit, int(xs.view(np.uint64).max()))
        for j in range(D - 3, 0, -1):
            n_geom, by_s, max_k = int_bwd[j]
            if mx >= 2**58 or mx * max_k >= 2**64 - ONE:
                mx = max(unit, int(xs.view(np.uint64).max()))
            assert mx < 2**58 and mx * max_k < 2**64 - ONE
            xs[-2] = unit
            xs[-1] = 0
            ys = alt_buf[: (n_geom[s] + 2) * mc].reshape(n_geom[s] + 2, mc)
            mx += (3*mx+9)//10
            for sl, links, kv in by_s[s]:
                if kv == ONE:
                    np.take(xs, links, axis=0, mode="clip", out=ys[sl])
                else:
                    n_el = len(links)
                    for off in range(0, n_el, CHUNK64):
                        end = min(n_el, off + CHUNK64)
                        sub = b[: end - off]
                        np.take(xs, links[off:end], axis=0, mode="clip", out=sub)
                        u0 = sub.view(np.uint64)
                        u0 *= kv
                        u0 += ONE - 1
                        u0 >>= BITS
                        ys[sl.start + off : sl.start + end] += sub
            ys[-2:] = 0
            xs = ys
            cur_buf, alt_buf = alt_buf, cur_buf
        return xs, cur_buf, alt_buf

    def bwd_pass_u64(X, unit, on_done):
        """Full-s 2D int64 backward pass (4 interior passes, interleaved flush -> -31 MiB peak!)."""
        ping, pong = pools["bwd_ping"], pools["bwd_pong"]
        # Half 1: u_occ = 1 (s = 2, 3); keep Y_hi2 (31.7 MiB) and res3 in ping/pong!
        X1_hi = [None, None, bwd_seam0_s(X, 2, unit), bwd_seam0_s(X, 3, unit)]
        xs2 = bwd_seam13_s(X1_hi, 2, ping, unit)
        res2, _, _ = bwd_int_u64(xs2, ping, pong, 2, unit)
        Y_hi2 = res2.copy()
        xs3 = bwd_seam13_s(X1_hi, 3, ping, unit)
        del X1_hi
        res3, _, _ = bwd_int_u64(xs3, ping, pong, 3, unit)
        # Half 2: compute X1_0 (reads X[0], X[2] ONLY), IMMEDIATELY flush Y_hi2 (-31.7 MiB!)
        # BEFORE allocating X1_1 (reads X[1], X[3] ONLY)!
        X1_0 = bwd_seam0_s(X, 0, unit)
        X[0][-2:] = 0
        X[2][-2:] = 0
        on_done(2, Y_hi2)
        del Y_hi2
        X1_1 = bwd_seam0_s(X, 1, unit)
        X[1][-2:] = 0
        X[3][-2:] = 0
        on_done(3, res3)
        # Now both ping and pong are 100% free for s = 1 and s = 0!
        X1_lo = [X1_0, X1_1, None, None]
        del X1_0, X1_1
        xs1 = bwd_seam13_s(X1_lo, 1, ping, unit)
        res1, _, _ = bwd_int_u64(xs1, ping, pong, 1, unit)
        on_done(1, res1)
        xs0 = bwd_seam13_s(X1_lo, 0, ping, unit)
        del X1_lo
        res0, _, _ = bwd_int_u64(xs0, ping, pong, 0, unit)
        on_done(0, res0)

    def bwd_rev_u64(X2, s_base, unit):
        """Full 2D ping-pong layers D-2..1: compute both seam13 into ping/pong and free X2 FIRST (-16.4 MiB!)."""
        ping, pong = pools["bwd_ping"], pools["bwd_pong"]
        xs0 = bwd_seam13_u64(X2, s_base, 0, ping, unit)
        xs1 = bwd_seam13_u64(X2, s_base, 1, pong, unit)
        X2[0] = X2[1] = None
        save1 = xs1.copy()
        res0, _, _ = bwd_int_u64(xs0, ping, pong, s_base, unit)
        out0 = res0.copy()
        xs1_p = ping[: save1.size].reshape(save1.shape)
        np.copyto(xs1_p, save1)
        del save1
        res1, _, _ = bwd_int_u64(xs1_p, ping, pong, s_base + 1, unit)
        return [out0, res1.copy()]

    def mul_add_at_chunked(dst_arr, x_sl, links, kv, use_u64):
        n_el = len(links)
        if use_u64:
            for off in range(0, n_el, CHUNK):
                end = min(n_el, off + CHUNK)
                t0 = buf1d[: end - off]
                tu = t0.view(np.uint64)
                np.multiply(x_sl[off:end].view(np.uint64), kv, out=tu)
                tu += ONE - 1
                tu >>= BITS
                np.add.at(dst_arr, links[off:end], t0)
        else:
            mask_lo = ONE - 1
            for off in range(0, n_el, CHUNK):
                end = min(n_el, off + CHUNK)
                xc = x_sl[off:end]
                t0 = buf1d[: end - off]
                t1 = buf1d_lo[: end - off]
                np.right_shift(xc, BITS, out=t0)
                t0 *= kv
                np.bitwise_and(xc, mask_lo, out=t1)
                t1 *= kv
                t1 += mask_lo
                t1 >>= BITS
                t0 += t1
                np.add.at(dst_arr, links[off:end], t0)

    def fwd_int_chain(x_dict, unit):
        """Run interior layers 1..D-3 key-by-key using 2 reusable 9.4 MiB ping-pong buffers (ZERO mmap faults!)."""
        ping, pong = pools["fwd_ping"], pools["fwd_pong"]
        out = {}
        for key in list(x_dict):
            cur = x_dict.pop(key)
            # Bound the scatter mass even in the two discarded slots.
            assert len(cur) < 2**27 and int(cur.view(np.uint64).max()) < 2**58
            mass = (len(cur) + int((cur >> 24).sum())) << 24
            cur_buf, alt_buf = None, ping
            for idx in range(1, D - 2):
                _, _, m_j, by_key, _ = fwd_ops[idx]
                mx = int(cur.view(np.uint64).max())
                assert mx < 2**58
                yk = alt_buf[: m_j[key] + 2]
                yk.fill(0)
                directs, others = by_key[key]
                # Each alternative adds at most one rounding unit per source.
                if mass >= 2**62:
                    mass = (len(cur) + int((cur >> 24).sum())) << 24
                mass = (mass * 13 + 9) // 10 + 2 * len(cur)
                assert mass < 2**63
                for sl, links, kv, _ in directs:
                    yk[links] = cur[sl]
                for sl, links, kv, _ in others:
                    if kv == ONE:
                        np.add.at(yk, links, cur[sl])
                    else:
                        mul_add_at_chunked(yk, cur[sl], links, kv, mx * kv < 2**64 - ONE)
                yk[-2:] = 0
                cur = yk
                if cur_buf is None:
                    cur_buf, alt_buf = ping, pong
                else:
                    cur_buf, alt_buf = alt_buf, cur_buf
            out[key] = cur.copy()
        return out

    def fwd_seam_layer(idx, x, unit, consume=False, live_keys=None, on_done_u=None, prechecked=None):
        _, n_j, m_j, data, _ = fwd_ops[idx]
        if prechecked is None:
            mx = safe(x, forward=True, return_max=True)
        else:
            mx = prechecked
        y = {} if on_done_u is None else None
        for grp, grp_entries in data:
            out_keys = (
                [k0 for k0 in m_j if (k0[1] if idx == 0 else k0[0]) == grp]
                if live_keys is None
                else [k0 for k0 in live_keys if (k0[1] if idx == 0 else k0[0]) == grp]
            )
            if not out_keys:
                if consume:
                    for k0 in [k0 for k0 in list(x) if (k0[1] if idx == 0 else k0[0]) == grp]:
                        del x[k0]
                continue
            y_grp = {k0: np.zeros(m_j[k0] + 2, np.int64) for k0 in out_keys}
            for key, sl, dest, links, kv in grp_entries:
                if key not in x or dest not in y_grp:
                    continue
                x_sl = x[key][sl]
                if kv == ONE:
                    np.add.at(y_grp[dest], links, x_sl)
                else:
                    mul_add_at_chunked(y_grp[dest], x_sl, links, kv, mx * kv < 2**64 - ONE)
            if consume:
                for k0 in [k0 for k0 in list(x) if (k0[1] if idx == 0 else k0[0]) == grp]:
                    del x[k0]
            for a0 in y_grp.values():
                a0[-2:] = 0
            if on_done_u is not None:
                on_done_u(grp, y_grp)
            else:
                y.update(y_grp)
        return y

    def fwd_pass(x_in, unit, on_done_u, triangular=False):
        """Single-u forward pass in exact cycle-breaking order 1->4->3->2->0 with zero-mmap interior chain!"""
        checked_mx = safe(x_in, forward=True, return_max=True)
        m0 = fwd_ops[0][2]
        m_last = fwd_ops[D - 2][2]

        priority = (1,4,3,0,2)
        def selected(u,w):
            return not triangular or priority.index(u)<=priority.index(w)
        def needed(u,w):
            return any(selected(u,vv) for vv in ((0,3,4),(2,3,4),(0,3,4),(1,),(1,4))[w])

        def run_u_after_0(xu, u_out):
            xu = fwd_int_chain(xu, unit)
            lk_out = {k0 for k0 in m_last if k0[0] == u_out and selected(*k0)}
            return fwd_seam_layer(D - 2, xu, unit, consume=True, live_keys=lk_out)

        lk1 = {k0 for k0 in m0 if k0[0] == 1 and needed(*k0)}
        y1 = run_u_after_0(fwd_seam_layer(0, x_in, unit, consume=False, prechecked=checked_mx, live_keys=lk1), 1)

        lk4 = {k0 for k0 in m0 if k0[0] == 4 and needed(*k0)}
        on_done_u(4, run_u_after_0(fwd_seam_layer(0, x_in, unit, consume=False, prechecked=checked_mx, live_keys=lk4), 4))

        lk3 = {k0 for k0 in m0 if k0[0] == 3 and needed(*k0)}
        on_done_u(3, run_u_after_0(fwd_seam_layer(0, x_in, unit, consume=False, prechecked=checked_mx, live_keys=lk3), 3))

        lk2 = {k0 for k0 in m0 if k0[0] == 2 and needed(*k0)}
        x2 = fwd_seam_layer(0, x_in, unit, consume=False, prechecked=checked_mx, live_keys=lk2)
        on_done_u(1, y1)
        del y1
        y2 = run_u_after_0(x2, 2)

        lk0 = {k0 for k0 in m0 if k0[0] == 0 and needed(*k0)}
        x0 = fwd_seam_layer(0, x_in, unit, consume=False, prechecked=checked_mx, live_keys=lk0)
        on_done_u(2, y2)
        del y2
        on_done_u(0, run_u_after_0(x0, 0))
        if triangular:
            for (u,w),vec in x_in.items():
                if not selected(u,w):
                    perm = flip[COL_OF[u,w][0]]
                    np.take(x_in[w,u],perm,mode="clip",out=vec[:-2])

    return (
        bwd_pass_u64,
        bwd_rev_u64,
        fwd_pass,
        fwd_int_chain,
        fwd_seam_layer,
        init_bwd_pool,
        free_bwd_pool,
        init_fwd_pool,
        free_fwd_pool,
        get_bwd_pools,
    )


# Exact integer 1-step Richardson weights over W_DEN = 100000.
W_DEN = 100000


def dominate_fwd(sizes_f, checked_pass, init_fwd_pool):
    fwd_pass = checked_pass
    init_fwd_pool()
    x = blank(sizes_f)

    def write_plain(u_grp, y_grp):
        for k, arr in y_grp.items():
            n_r = len(arr) - 2
            dst = x[k]
            for off in range(0, n_r, 65536):
                end = min(n_r, off + 65536)
                ak = arr[off:end]
                dst[off:end] = ak + (ak + 79999) // 80000 + 110
            if k == (0, 0):
                dst[0] += FUNIT
            dst[-2:] = 0

    # A zero forward vector maps to zero before the source term.
    # Fill the first proposal directly, including both zero terminal slots.
    for k,vec in x.items():
        vec[:-2] = 110
    x[0,0][0] += FUNIT
    for step in range(1,8):
        fwd_pass(x, FUNIT, on_done_u=write_plain, triangular=True)
        if step in (3, 7):
            log("iterate", True, step + 1)

    def rich64(wn):
        def fn(u_grp, y_grp):
            for k, arr in y_grp.items():
                n_r = len(arr) - 2
                dst = x[k]
                for off in range(0, n_r, 65536):
                    end = min(n_r, off + 65536)
                    ak = arr[off:end]
                    yk = ak + (ak + 79999) // 80000 + 110
                    if k == (0, 0) and off == 0:
                        yk[0] += FUNIT
                    xk = dst[off:end]
                    diff = yk - xk
                    val = xk + (diff // W_DEN) * wn + ((diff % W_DEN) * wn) // W_DEN
                    np.maximum(val, 0, out=val)
                    dst[off:end] = val
                dst[-2:] = 0
        return fn

    for wn in (717650, 235500, 235500, 166667, 81967):
        fwd_pass(x, FUNIT, on_done_u=rich64(wn), triangular=True)

    safe(x, forward=True)
    slack_box = [None]

    def check_u(u_grp, y_grp):
        for k, arr in y_grp.items():
            if k == (0, 0):
                arr[0] += FUNIT
            sl_k = int((x[k][:-2] - arr[:-2]).min())
            x[k][:-2] = arr[:-2]
            if slack_box[0] is None or sl_k < slack_box[0]:
                slack_box[0] = sl_k

    # Full passes with the source included in the small perturbation.
    def polish(group, ys):
        if group == 0:
            ys[0,0][0] += FUNIT
        write_plain(group,ys)
        if group == 0:
            x[0,0][0] -= FUNIT

    for _ in range(3):
        fwd_pass(x,FUNIT,on_done_u=polish)
    fwd_pass(x,FUNIT,on_done_u=check_u)
    log("checked",True,slack_box[0],max(int(arr.max()) for arr in x.values()))
    assert slack_box[0] >= 0
    return x


def dominate_bwd(sizes_b, checked_pass, init_bwd_pool):
    bwd_pass_u64 = checked_pass
    init_bwd_pool(full=True)
    X = [np.zeros((sizes_b[ks[0]] + 2, len(ks)), np.int64) for ks in KEYS_BY_S]

    def write_plain64_s(s, ys):
        dst = X[s]
        n_r = len(ys) - 2
        for off in range(0, n_r, 65536):
            end = min(n_r, off + 65536)
            yk = ys[off:end]
            dst[off:end] = yk + (yk + 79999) // 80000 + 10
        dst[-2:] = 0

    for step in range(6):
        bwd_pass_u64(X, GUNIT, on_done=write_plain64_s)
        if step in (3, 5):
            log("iterate", False, step + 1)

    def rich64_s(wn):
        def fn(s, ys):
            dst = X[s]
            n_r = len(ys) - 2
            for off in range(0, n_r, 65536):
                end = min(n_r, off + 65536)
                yk = ys[off:end]
                yk = yk + (yk + 79999) // 80000 + 10
                xk = dst[off:end]
                diff = yk - xk
                val = xk + (diff // W_DEN) * wn + ((diff % W_DEN) * wn) // W_DEN
                np.maximum(val, 0, out=val)
                dst[off:end] = val
            dst[-2:] = 0
        return fn

    for wn in (717980, 235100, 235100, 166667, 81967):
        bwd_pass_u64(X, GUNIT, on_done=rich64_s(wn))

    assert max(int(xs.view(np.uint64).max()) for xs in X) < 2**58
    slack_box = [None]

    def check_s(s, ys):
        dst = X[s]
        n_r = len(ys) - 2
        for off in range(0, n_r, 65536):
            end = min(n_r, off + 65536)
            sl_s = int((dst[off:end] - ys[off:end]).min())
            dst[off:end] = ys[off:end]
            if slack_box[0] is None or sl_s < slack_box[0]:
                slack_box[0] = sl_s

    for _ in range(4):
        bwd_pass_u64(X,GUNIT,on_done=write_plain64_s)
    bwd_pass_u64(X,GUNIT,on_done=check_s)
    log("checked",False,slack_box[0],max(int(xs.max()) for xs in X))
    assert slack_box[0] >= 0
    return X


def restrict(n, u):
    return {key: m for key, m in n.items() if key[0] == u}


def bottom(layer, kind, i=0, j=0):
    _, n, m, pieces = layer
    entries = []
    if kind == "start":
        m = restrict(m, 3)
    if kind == "more":
        n, m = restrict(n, 3), restrict(m, 3)
    if kind == "end":
        n = restrict(n, i or 3)
    for s, r, sl, o, links in pieces:
        for u in flags(s // 2):
            if kind == "start":
                if u != i or not o % 2:
                    continue
                if j == 7 and o // 2:
                    continue
                adjustment = c2 if j == 3 else 1
                moves = [(3, pr[i] * adjustment)]
            if kind == "more":
                if u != 3 or not o % 2:
                    continue
                moves = [(3, b / e)]
            if kind == "end":
                if u != (i or 3):
                    continue
                if o % 2:
                    if not i or not allows(j, i):
                        continue
                    moves = [
                        (3, a * (pr[7] if j == 3 else pr[i]) * (discount**2 - g / e)),
                        (4, a * (pr[7] if j == 3 else pr[i]) * g / e),
                    ]
                else:
                    mask = r + 2 * (o // 2)
                    if i == 2 and not allows(j, 2 + mask if mask else 0):
                        continue
                    if j == 7 and i < 2 and o // 2:
                        continue
                    factor = (
                        (c1 if o // 2 or r else 1) * (t if o // 2 else 1)
                        if j == 6 and i == 1
                        else t
                        if j == 8 and i == 2 and o // 2
                        else c2
                        if j == 8 and i == 1 and o // 2
                        else 1
                    )
                    moves = [((i + 1) % 3, factor)]
            for w in flags(s % 2):
                for d0, f in moves:
                    entries.append(((u, w), sl, (d0, w), links, coef(f * common(o, r))))
    return n, m, entries


def compact(x):
    return np.concatenate([x[k][:-2] for k in sorted(x)])


def starts(layer, fwd_int_chain, fwd_seam_layer, x):
    def start(y, i=0, j=0):
        res = apply(bottom(layer, "start", i, j), y, True, FUNIT)
        keys = sorted(res)
        total_len = sum(len(res[k]) - 2 for k in keys)
        out = np.empty(total_len, np.int64)
        pos = 0
        for k in keys:
            arr = res.pop(k)
            ln = len(arr) - 2
            out[pos : pos + ln] = arr[:-2]
            pos += ln
        return out

    ans_lo = [None] * 9
    ans_hi = [None] * 9

    def save(i, values):
        assert values.min() >= 0 and int(values.max()) < 2**43
        ans_lo[i] = (values & ((1 << 27) - 1)).astype(np.uint32)
        positions = np.flatnonzero(values >= (1<<27))
        assert len(positions) < 2**23
        ans_hi[i] = positions, (values[positions] >> 27)

    _, n, m, pieces = layer

    def vac(y, bits, rebate=None, keep_u=None, consume_in=False, drop_ge3=False):
        filtered = [p for p in pieces if p[3] in bits]
        n0, m0, ops = prepare((0, n, m, filtered))
        if rebate:
            ops = []
            for piece in filtered:
                if rebate == "edge":
                    factor = t if piece[3] == 2 else 1
                elif rebate == "either":
                    factor = c1 if piece[1] or piece[3] else 1
                else:
                    assert rebate == "second"
                    factor = c2 if piece[3] == 2 else 1
                for key, sl, dst, links, k in prepare((0, n, m, [piece]))[2]:
                    ops.append((key, sl, dst, links, ceilrat(k * factor)))
        live0 = [
            move
            for move in ops
            if move[0] in y and (keep_u is None or move[2][0] in keep_u)
        ]
        targets0 = {move[2]: m0[move[2]] for move in live0}
        y0 = apply((n0, targets0, live0), y, True, FUNIT)
        if consume_in:
            y.clear()
        elif drop_ge3:
            for k0 in [k0 for k0 in list(y) if k0[0] >= 3]:
                del y[k0]
        y0 = fwd_int_chain(y0, FUNIT)
        live_u = {k0[0] for k0 in y0}
        live_out = {k0 for k0 in m if k0[0] in live_u}
        y_out = fwd_seam_layer(D - 2, y0, FUNIT, consume=True, live_keys=live_out)
        if (0, 0) in y_out:
            y_out[0, 0][0] += FUNIT
        return y_out

    both = (0, 2)
    # Run save(6) FIRST so drop_ge3 immediately frees u >= 3 (-45 MiB!) before allocating A!
    tmp = vac(x, both, keep_u=(0, 1, 2), drop_ge3=True)
    tmp2 = vac(tmp, both, "edge", keep_u=(0, 2), consume_in=True)
    del tmp
    save(6, start(vac(tmp2, both, "either", keep_u=(0,), consume_in=True)))
    del tmp2

    wide = start(x, 0)
    n_wide = len(wide)
    save(5, wide)
    s23 = start(x, 2, 3)
    s23 += wide
    save(3, s23)
    del s23
    gap_one = start(x, 1)
    save(4, wide + ((gap_one+3)>>2))
    wide += gap_one
    del gap_one
    wide += start(x, 2)
    save(0, wide)
    del wide

    tmp = vac(x, (0,), keep_u=(0, 2))
    save(7, start(vac(tmp, (0,), keep_u=(0,)), 0, 7))
    tmp2 = vac(tmp, both, keep_u=(0,), consume_in=True)
    del tmp
    save(1, start(tmp2))
    save(2, start(vac(tmp2, both, keep_u=(0,), consume_in=True)))
    del tmp2

    tmp = vac(x, both, "edge", keep_u=(0, 2), consume_in=True)
    del x
    tmp2 = vac(tmp, both, "second", keep_u=(0,), consume_in=True)
    del tmp
    save(8, start(vac(tmp2, both, keep_u=(0,), consume_in=True)))
    del tmp2
    gc.collect()
    log("starts", (len(ans_lo), n_wide))
    return ans_lo, ans_hi


def compile_end_seam0(layer0, i, j):
    _, n_j, _, pieces_j = layer0
    u_src = i or 3
    sb_src = 0 if u_src < 3 else 2
    n_geom = (n_j[u_src, 0], n_j[u_src, 3])
    ops = []
    max_k = 0
    for s, r0, sl, o, links in pieces_j:
        if s // 2 != sb_src // 2:
            continue
        ls = s & 1
        if o % 2:
            if not i or not allows(j, i):
                continue
            moves = [
                (0, a * (pr[7] if j == 3 else pr[i]) * (discount**2 - g / e)),
                (1, a * (pr[7] if j == 3 else pr[i]) * g / e),
            ]
            if j == 4:
                assert i == 1
                moves = [(0, a * pr[1] * discount**2 * F(315,500))]
            src_kind = 1
        else:
            mask = r0 + 2 * (o // 2)
            if i == 2 and not allows(j, 2 + mask if mask else 0):
                continue
            if j == 7 and i < 2 and o // 2:
                continue
            factor = (
                (c1 if o // 2 or r0 else 1) * (t if o // 2 else 1)
                if j == 6 and i == 1
                else t
                if j == 8 and i == 2 and o // 2
                else c2
                if j == 8 and i == 1 and o // 2
                else 1
            )
            moves = [(0, factor)]
            src_kind = 0
        m_ks = []
        for u_off, f_val in moves:
            kv = coef(f_val * common(o, r0))
            if kv > max_k:
                max_k = kv
            m_ks.append((u_off, kv))
        ops.append((ls, sl, src_kind, links, tuple(m_ks)))
    return n_geom, tuple(ops), max_k


M26 = (1 << 26) - 1


def apply_end_seam0_u64(
    layer0, i, j, right_u32, right_max, prev_u2d, buf_u32, buf_i64, unit, out_pools=None
):
    """Apply seam 0 for ending(j) in exact int64, decoding uint32-packed right_u32 on the fly."""
    n_geom, ops, max_k = compile_end_seam0(layer0, i, j)
    mx = max(unit, right_max)
    if prev_u2d is not None:
        mx = max(mx, int(prev_u2d[0].view(np.uint64).max()), int(prev_u2d[1].view(np.uint64).max()))
    assert mx < 2**58 and mx * max_k < 2**64 - ONE
    for xs in right_u32:
        if xs is not None:
            xs[-2] = GUNIT_U32_CODE
            xs[-1] = 0
    if prev_u2d is not None:
        prev_u2d[0][-2] = unit
        prev_u2d[0][-1] = 0
        prev_u2d[1][-2] = unit
        prev_u2d[1][-1] = 0
    if out_pools is not None:
        p0, p1_b = out_pools
        Y = [
            p0[: (n_geom[0] + 2) * 3].reshape(n_geom[0] + 2, 3),
            p1_b[: (n_geom[1] + 2) * 2].reshape(n_geom[1] + 2, 2),
        ]
        Y[0].fill(0)
        Y[1].fill(0)
    else:
        Y = [
            np.zeros((n_geom[0] + 2, 3), np.int64),
            np.zeros((n_geom[1] + 2, 2), np.int64),
        ]
    for ls, sl, src_kind, links, m_ks in ops:
        w_cnt = 3 if ls == 0 else 2
        ys_f = Y[ls]
        n_el = len(links)
        if src_kind == 1:
            xs_u32 = right_u32[2 + ls]
            for off in range(0, n_el, CHUNK64):
                end = min(n_el, off + CHUNK64)
                ml = end - off
                raw = buf_u32[2 + ls][:ml]
                np.take(xs_u32, links[off:end], axis=0, mode="clip", out=raw)
                sub = (raw & M26).astype(np.int64) << (raw >> 26).astype(np.int64)
                ys_s = ys_f[sl.start + off : sl.start + end]
                for u_off, kv in m_ks:
                    src_cols = sub[:, u_off * w_cnt : (u_off + 1) * w_cnt]
                    if kv == ONE:
                        ys_s += src_cols
                    else:
                        t2 = buf_i64[ls][:ml]
                        tu = t2.view(np.uint64)
                        np.multiply(src_cols.view(np.uint64), kv, out=tu)
                        tu += ONE - 1
                        tu >>= BITS
                        ys_s += t2
        else:
            kv = m_ks[0][1]
            if prev_u2d is not None:
                xs_f = prev_u2d[ls]
                for off in range(0, n_el, CHUNK64):
                    end = min(n_el, off + CHUNK64)
                    ml = end - off
                    sub = buf_i64[ls][:ml]
                    np.take(xs_f, links[off:end], axis=0, mode="clip", out=sub)
                    ys_s = ys_f[sl.start + off : sl.start + end]
                    if kv == ONE:
                        ys_s += sub
                    else:
                        tu = sub.view(np.uint64)
                        tu *= kv
                        tu += ONE - 1
                        tu >>= BITS
                        ys_s += sub
            else:
                xs_u32 = right_u32[ls]
                for off in range(0, n_el, CHUNK64):
                    end = min(n_el, off + CHUNK64)
                    ml = end - off
                    raw = buf_u32[ls][:ml]
                    np.take(xs_u32, links[off:end], axis=0, mode="clip", out=raw)
                    sub = (raw[:, :w_cnt] & M26).astype(np.int64) << (raw[:, :w_cnt] >> 26).astype(np.int64)
                    ys_s = ys_f[sl.start + off : sl.start + end]
                    if kv == ONE:
                        ys_s += sub
                    else:
                        tu = sub.view(np.uint64)
                        tu *= kv
                        tu += ONE - 1
                        tu >>= BITS
                        ys_s += sub
    Y[0][-2:] = 0
    Y[1][-2:] = 0
    return Y


def compute_y28_u64(layer0, bwd_rev_u64, right_u32, right_max, buf_u32):
    _, n_j, _, pieces_j = layer0
    n_geom = (n_j[0, 0], n_j[0, 3])
    ops = []
    max_k = 0
    for s, r0, sl, o, links in pieces_j:
        if s // 2 != 0 or o % 2 != 0:
            continue
        ls = s & 1
        kv = coef(common(o, r0))
        if kv > max_k:
            max_k = kv
        ops.append((ls, sl, links, kv))
    assert right_max < 2**58 and right_max * max_k < 2**64 - ONE
    right_u32[0][-2] = GUNIT_U32_CODE
    right_u32[0][-1] = 0
    right_u32[1][-2] = GUNIT_U32_CODE
    right_u32[1][-1] = 0
    Y28 = [np.zeros((n_geom[0] + 2, 3), np.int64), np.zeros((n_geom[1] + 2, 2), np.int64)]
    for ls, sl, links, kv in ops:
        w_cnt = 3 if ls == 0 else 2
        xs_u32 = right_u32[ls]
        ys_f = Y28[ls]
        n_el = len(links)
        for off in range(0, n_el, CHUNK64):
            end = min(n_el, off + CHUNK64)
            ml = end - off
            raw = buf_u32[ls][:ml]
            np.take(xs_u32, links[off:end], axis=0, mode="clip", out=raw)
            sub = (raw[:, :w_cnt] & M26).astype(np.int64) << (raw[:, :w_cnt] >> 26).astype(np.int64)
            ys_s = ys_f[sl.start + off : sl.start + end]
            if kv == ONE:
                ys_s += sub
            else:
                tu = sub.view(np.uint64)
                tu *= kv
                tu += ONE - 1
                tu >>= BITS
                ys_s += sub
    Y28[0][-2:] = 0
    Y28[1][-2:] = 0
    return bwd_rev_u64(Y28, 0, GUNIT)


def ending_one_u64(
    layers, bwd_rev_u64, right_u32, right_max, j, buf_u32, buf_i64, get_bwd_pools, y28=None
):
    layer0 = layers[0]
    pools_pair = get_bwd_pools()
    Y2_p = apply_end_seam0_u64(
        layer0, 2, j, right_u32, right_max, y28, buf_u32, buf_i64, GUNIT, out_pools=pools_pair
    )
    if y28 is not None:
        y28[0] = y28[1] = None
    Y2 = [Y2_p[0].copy(), Y2_p[1].copy()]
    p2 = bwd_rev_u64(Y2, 0, GUNIT)
    Y1_p = apply_end_seam0_u64(
        layer0, 1, j, right_u32, right_max, p2, buf_u32, buf_i64, GUNIT, out_pools=pools_pair
    )
    del p2
    Y1 = [Y1_p[0].copy(), Y1_p[1].copy()]
    p1 = bwd_rev_u64(Y1, 0, GUNIT)
    Y0_p = apply_end_seam0_u64(
        layer0, 0, j, right_u32, right_max, p1, buf_u32, buf_i64, GUNIT, out_pools=pools_pair
    )
    del p1
    Y0 = [Y0_p[0].copy(), Y0_p[1].copy()]
    X_res = bwd_rev_u64(Y0, 2, GUNIT)
    if j == 7:
        for s, r0, sl, o, _ in layers[1][3]:
            if s // 2 and r0 // 2:
                X_res[s & 1][sl] = 0
    return X_res


BLOCK = 32768


def dots_vec_i64_2d(packed, X2, d_lo, d_hi, row_list=None):
    """Zero-copy in-place exact dot product of split A with 5-column (s=2, s=3) pair X2."""
    ans_lo, ans_hi = packed
    n_rows = len(ans_lo)
    n_len = len(ans_lo[0])
    x_s2, x_s3 = X2
    cols = (x_s2[:-2, 0], x_s2[:-2, 1], x_s2[:-2, 2], x_s3[:-2, 0], x_s3[:-2, 1])
    assert sum(len(c) for c in cols) == n_len and n_len < 2**23
    my = max(int(x_s2[:-2].max(initial=0)), int(x_s3[:-2].max(initial=0)))
    assert x_s2[:-2].min(initial=0) >= 0 and x_s3[:-2].min(initial=0) >= 0 and my < 2**58
    r_list = tuple(range(n_rows)) if row_list is None else tuple(row_list)
    k_rows = len(r_list)
    M20 = (1 << 20) - 1
    shifts = (0, 20) if my < 2**40 else (0, 20, 40)
    sums = [0] * n_rows
    base_off = 0
    for col in cols:
        c_len = len(col)
        for loc in range(0, c_len, BLOCK):
            loc_end = min(c_len, loc + BLOCK)
            m_len = loc_end - loc
            a_start = base_off + loc
            a_end = a_start + m_len
            dl = d_lo[:k_rows, :m_len]
            for pi, r in enumerate(r_list):
                np.copyto(dl[pi], ans_lo[r][a_start:a_end])
            ysl = col[loc:loc_end]
            for sh in shifts:
                dig = (ysl >> sh) & M20
                for r, t0 in zip(r_list, dl @ dig):
                    sums[r] += int(t0) << sh
        for r in r_list:
            idx, upper_limb = ans_hi[r]
            lo = idx.searchsorted(base_off)
            hi = idx.searchsorted(base_off+c_len)
            if lo < hi:
                part = col[idx[lo:hi]-base_off]
                for sh in shifts:
                    sums[r] += int(upper_limb[lo:hi] @ ((part >> sh) & M20)) << (27+sh)
        base_off += c_len
    return sums


def compile_more_seam0(layer0):
    _, n_j, _, pieces_j = layer0
    n_geom = (n_j[3, 0], n_j[3, 3])
    ops = ([], [])
    max_k = 0
    for s, r0, sl, o, links in pieces_j:
        if s // 2 != 1 or not o % 2:
            continue
        ls = s & 1
        kv = coef((b / e) * common(o, r0))
        if kv > max_k:
            max_k = kv
        ops[ls].append((sl, links, kv))
    return n_geom, (tuple(ops[0]), tuple(ops[1])), max_k

discount *= F(10047, 10000)
a *= F(9866, 10000)
g *= F(10016, 9866)


def compute(layers):

    path = [prepare(layer) for layer in layers]
    (
        bwd_pass_u64,
        bwd_rev_u64,
        fwd_pass,
        fwd_int_chain,
        fwd_seam_layer,
        init_bwd_pool,
        free_bwd_pool,
        init_fwd_pool,
        free_fwd_pool,
        get_bwd_pools,
    ) = build_engines(layers, path)

    # Compress G before allocating F. Pack each start before building suffixes.
    right_i64 = dominate_bwd(path[0][1], bwd_pass_u64, init_bwd_pool)
    free_bwd_pool()
    right_max = max(GUNIT, max(int(xs.max()) for xs in right_i64)) * 2
    right_u32 = [None] * 4
    for s in range(4):
        right_u32[s] = encode_u32_mant26(right_i64[s])
        right_i64[s] = None
    del right_i64
    gc.collect()
    _trim()

    x_fwd = dominate_fwd(path[0][0], fwd_pass, init_fwd_pool)
    flip.clear()
    A = starts(layers[0], fwd_int_chain, fwd_seam_layer, x_fwd)
    del x_fwd
    free_fwd_pool()
    gc.collect()
    _trim()
    init_bwd_pool(full=False)

    more_s0 = compile_more_seam0(layers[0])
    buf_u32 = [np.empty((CHUNK64, c), np.uint32) for c in (9, 6, 6, 4)]
    buf_i64 = [np.empty((CHUNK64, 3), np.int64), np.empty((CHUNK64, 2), np.int64)]
    d_lo = np.empty((9, BLOCK), np.int64)
    d_hi = None

    def apply_more_u64(X2, consume=True):
        n_geom, ops_by_ls, max_k = more_s0
        mx = max(GUNIT, int(X2[0].view(np.uint64).max()), int(X2[1].view(np.uint64).max()))
        assert mx < 2**58 and mx * max_k < 2**64 - ONE
        Y = [None, None]
        ping_y0 = None
        for ls in (0, 1):
            xs = X2[ls]
            xs[-2] = GUNIT
            xs[-1] = 0
            if ls == 0 and consume:
                # Build Y[0] in idle bwd_ping so X2[0] frees BEFORE Y[1] allocates (-16.4 MiB peak!)
                ys = get_bwd_pools()[0][: (n_geom[0] + 2) * 3].reshape(n_geom[0] + 2, 3)
                ys.fill(0)
                ping_y0 = ys
            else:
                ys = np.zeros((n_geom[ls] + 2, 3 if ls == 0 else 2), np.int64)
            b_arr = buf_i64[ls]
            for sl, links, kv in ops_by_ls[ls]:
                n_el = len(links)
                for off in range(0, n_el, CHUNK64):
                    end = min(n_el, off + CHUNK64)
                    sub = b_arr[: end - off]
                    np.take(xs, links[off:end], axis=0, mode="clip", out=sub)
                    if kv != ONE:
                        u0 = sub.view(np.uint64)
                        u0 *= kv
                        u0 += ONE - 1
                        u0 >>= BITS
                    ys[sl.start + off : sl.start + end] += sub
            ys[-2:] = 0
            Y[ls] = ys
            del xs, ys
            if consume:
                X2[ls] = None
        if ping_y0 is not None:
            Y[0] = ping_y0.copy()
            del ping_y0
        return bwd_rev_u64(Y, 2, GUNIT)

    rows_by_j = {
        j: (0, 3, 4, 5, 6, 8)
        if j in (1, 2, 7)
        else (0, 1, 2, 3, 4, 5, 7)
        if j in (6, 8)
        else tuple(range(9))
        for j in range(9)
    }
    records = [None] * 9
    env_u32 = None
    # Evaluate j=2 before allocating the envelope, and release G during j=8.
    for j in (2, 0, 1, 3, 4, 5, 6, 7, 8):
        y28 = (
            compute_y28_u64(layers[0], bwd_rev_u64, right_u32, right_max, buf_u32)
            if j in (2, 8)
            else None
        )
        if j == 8:
            right_u32[0] = right_u32[1] = None
        X_cur = ending_one_u64(
            layers, bwd_rev_u64, right_u32, right_max, j, buf_u32, buf_i64, get_bwd_pools, y28=y28
        )
        del y28
        if j == 8:
            del right_u32, buf_u32
            gc.collect()

        rows_j = []
        r_list = rows_by_j[j]
        for _length in range(1, 10):
            rows_j.append(dots_vec_i64_2d(A, X_cur, d_lo, d_hi, r_list))
            X_cur = apply_more_u64(X_cur)
        records[j] = rows_j
        if j == 7:
            for length in range(10,22):
                rows_j.append(dots_vec_i64_2d(A,X_cur,d_lo,d_hi,r_list))
                if length < 21:
                    X_cur = apply_more_u64(X_cur)
            next7 = apply_more_u64(X_cur,consume=False)
            assert all((ys[:-2] <= xs[:-2]).all() for ys,xs in zip(next7,X_cur))
            del next7,X_cur
            log("tail7",length)
            continue
        price = coef(1 / pr[j]) if j != 0 else ONE
        if env_u32 is None:
            env_u32 = [
                np.zeros(X_cur[0].shape, np.uint32),
                np.zeros(X_cur[1].shape, np.uint32),
            ]
        for idx_e in (0, 1):
            n_r = len(X_cur[idx_e])
            for off in range(0, n_r, 65536):
                end = min(n_r, off + 65536)
                sl_x = X_cur[idx_e][off:end]
                cand = times(sl_x, price) if j != 0 else sl_x
                c = (cand + 255) >> 8
                assert int(c.max(initial=0)) < 2**32
                np.maximum(
                    env_u32[idx_e][off:end],
                    c.astype(np.uint32),
                    out=env_u32[idx_e][off:end],
                )
        del X_cur
        log("marked", j)

    X_tail = [e.astype(np.int64) << 8 for e in env_u32]
    del env_u32
    for length in range(10, 32):
        totals = dots_vec_i64_2d(A, X_tail, d_lo, d_hi)
        for j, row in enumerate(records):
            if j != 7:
                row.append([pr[j] * q for q in totals])
        Y_tail = apply_more_u64(X_tail, consume=False)
        if length == 21 and (Y_tail[0][:-2] <= X_tail[0][:-2]).all() and (
            Y_tail[1][:-2] <= X_tail[1][:-2]
        ).all():
            free_bwd_pool()
            del X_tail, Y_tail, A, d_lo, d_hi, buf_i64
            gc.collect()
            log("tail", length)
            return records
        X_tail = Y_tail
    raise ArithmeticError("no tail")


def exact_dot_vec(x, y):
    """Choose limb width from the sum of the left vector."""
    a0, b0 = x[:-2], y[:-2]
    assert a0.size < 2**18 and int(a0.view(np.uint64).max()) < 2**54
    ymax = int(b0.view(np.uint64).max())
    assert ymax < 2**54
    total = int((a0 >> 12).sum()) + a0.size
    bits = 63 - (total << 12).bit_length()
    assert bits >= 1
    mask = (1 << bits) - 1
    return sum(int(a0 @ ((b0 >> s) & mask)) << s
               for s in range(0, ymax.bit_length(), bits))


def thin_returns(layers, cap, rounds=9):
    """Choose a smaller subgraph for lower sums only.

    The two short integer sweeps are a ranking heuristic. Any retained
    sets containing the empty state are safe. The original arithmetic
    starts afresh on the induced subgraph.
    """
    assert all(0 < n < 2**21 and m == layers[(j+1) % len(layers)][0]
               for j, (n, m, _) in enumerate(layers))
    scale = 1 << 33
    ranks = []
    for forward in (True, False):
        x = np.zeros(layers[0][0]+2, np.int64)
        saved = [None] * len(layers)
        for epoch in range(rounds):
            if forward:
                x[0] = scale
            else:
                x[-1] = scale
            for j in (range(len(layers)) if forward else reversed(range(len(layers)))):
                n, m, links = layers[j]
                if epoch == rounds-1 and forward:
                    saved[j] = x[:-2]
                y = np.zeros((m if forward else n)+2, np.int64)
                for choice, arc, k in links:
                    # A fictitious half-price for a seam cell serves
                    # only to choose which states to keep.
                    bits = 24 + int(j == 0 and choice % 2 == 1)
                    if forward:
                        np.add.at(y, arc, (x[:-2] * k) >> bits)
                    else:
                        y[:-2] += (x[arc] * k) >> bits
                y[-2:] = 0
                np.minimum(y, 2**36, out=y)
                x = y
                if epoch == rounds-1 and not forward:
                    saved[j] = x[:-2]
        ranks.append(saved)
    keep, index = [], []
    for j, (n, m, _) in enumerate(layers):
        score = np.minimum(ranks[0][j], 2**31) * np.minimum(ranks[1][j], 2**31)
        score[0] = 2**62 + 1
        retained = np.sort(np.argsort(-score, kind='stable')[:cap])
        assert retained[0] == 0 and (retained[1:] > retained[:-1]).all()
        renumber = np.full(n+2, -2, np.intp)
        renumber[retained] = np.arange(len(retained))
        renumber[-1] = -1
        keep.append(retained)
        index.append(renumber)
    reduced = []
    for j, (n, m, links) in enumerate(layers):
        src = keep[j]
        nxt = (j+1) % len(layers)
        parts = [(o, index[nxt][arc[src]], k[src]) for o, arc, k in links]
        reduced.append((len(src), len(keep[nxt]), parts))
    return reduced, keep[0]


def reflection_gain(
    H, span, cache, rebate, raw, singleton, revised=None, avoided=None, beta=None, both=0
):
    RBITS = 24
    RONE = 1 << RBITS
    scale = 1 << 34
    assert H == 14
    # Row 14 is free. Treat each run of occupied row-13 cells
    # as a set of independent vertical choices. Between two runs,
    # one off-anchor cell can use an extension at either end.
    assert D == H+1 and 0 < h[H] < 1
    uprice = z[H] * v[H]
    prob_one = uprice / (1 + uprice)
    prob_end = uprice * h[H] / (1 + uprice * h[H])
    extras = z[H] * h[H]**2

    def rebate_factor(p):
        return 1 + extras * (2*p - p*p)

    # A run of length one has two free sides. The end marginals
    # of longer runs dominate prob_end even conditional on the rest.
    single = rebate_factor(prob_one)
    longer_run = rebate_factor(prob_end)
    step_price = 1 + uprice * (1 - (1-h[H]) * prob_one)
    pair_sum = (1 + uprice) * single
    stack = step_price * longer_run / single
    assert 0 < prob_end < prob_one < 1 and 1 < longer_run < single
    assert 1 < stack < pair_sum <= 2 * stack
    assert z[H-1] * stack < 1
    # Share immutable geometry and both free exterior vectors.
    exterior = avoided.get(("exterior", H, span))
    if exterior is not None:
        layers, first, left, right = exterior
    else:
        layers = []
        for j, (old, new, arcs) in enumerate(geometry(H)):
            if j == 0:
                first = old
            rows = [0, 1] if j == 0 else [H - 2, H - 1] if j == H - 3 else [j + 1]
            parts = []
            for o, arc in enumerate(arcs):
                factor = np.full(len(old), RONE, np.int64)
                below = ((old >> (4 * max(0, rows[0] - 1))) & 15 != 0) if j else False
                for r0 in rows:
                    bit = o & (2 if r0 in (1, H - 2) else 1)
                    if bit and r0:
                        factor = factor * int(RONE * z[r0] * (stack if r0==H-1 else 1)) >> RBITS
                        left0 = ((old >> (4 * r0)) & 15) != 0
                        if r0 == H-1:
                            assert j==H-3
                            factor[~left0] = factor[~left0] * int(RONE * (pair_sum/stack)) >> RBITS
                        factor[left0] = factor[left0] * int(RONE * h[r0]) >> RBITS
                        if isinstance(below, np.ndarray):
                            factor[below] = factor[below] * int(RONE * v[r0]) >> RBITS
                        elif below:
                            factor = factor * int(RONE * v[r0]) >> RBITS
                    below = bit
                assert 0 <= factor.min() and factor.max() <= RONE
                parts.append((o, arc.astype(np.intp), factor))
            layers.append((len(old), len(new), parts))

        # Keep the original packed words for the retained states.
        # The test for code 7 below uses their row-one bit field.
        layers, retained = thin_returns(layers, 258000)
        first = first[retained]
        assert first[0] == 0 and len(first) == layers[0][0]
        log("retained return states per layer", len(first))

    def step(vec, seam, bit=None, forward=False, finish=False, above=None):
        for j in range(H - 2) if forward else reversed(range(H - 2)):
            n, m, links = layers[j]
            out = np.zeros((m if forward else n) + 2, np.int64)
            vmax = int(vec.view(np.uint64).max())
            assert vmax < 2**47
            if forward:
                assert len(vec)*vmax < 2**60 or int((vec >> 16).sum()) + len(vec) < 2**44
            else:
                vec[-2:] = 0, scale if finish else 0
                if finish and scale > vmax:
                    vmax = scale
            fast_u64 = vmax * RONE < 2**64
            for o, arc, k in links:
                if j == 0 and (o % 2 != seam or (bit is not None and o // 2 != bit)):
                    continue
                if j == 1 and above is not None and o != above:
                    continue
                x = vec[:-2] if forward else vec[arc]
                # No above-seam cells are charged for these choices.
                if o == 0 or (j == 0 and o == 1):
                    y = x
                elif fast_u64:
                    y = ((x.view(np.uint64) * k.view(np.uint64)) >> RBITS).view(np.int64)
                else:
                    y = (x >> RBITS) * k + (((x & (RONE - 1)) * k) >> RBITS)
                if forward:
                    np.add.at(out, arc, y)
                else:
                    out[:-2] += y
            out[-2:] = 0
            vec = out
        return vec

    if exterior is None:
        right = np.zeros(len(first) + 2, np.int64)
        left = right.copy()
        left[0] = scale
        for _ in range(span):
            right = step(right, 0, finish=True)
            left = step(left, 0, forward=True)
            left[0] += scale
        avoided["exterior", H, span] = layers, first, left, right
    zero = np.zeros_like(left)

    def add(x, y, f=1):
        k = int(RONE * f)
        assert 0 <= k <= 2 * RONE and int(x.view(np.uint64).max()) < 2**52
        ymax = int(y.view(np.uint64).max())
        assert ymax < 2**52
        if k == RONE:
            return x + y
        if k == 0:
            return x.copy()
        if ymax * k < 2**64:
            return x + ((y.view(np.uint64) * k) >> RBITS).view(np.int64)
        return x + (y >> RBITS) * k + (((y & (RONE - 1)) * k) >> RBITS)

    def vacant(j, r0):
        return (j == 9 and r0 <= 2) or (j == 1 and r0 == 2) or (j == 2 and r0 == 3) or (j == 7 and r0 <= 2)

    def fee(j, r0):
        if j == 6 and r0 == 2 or j == 8 and r0 == 3:
            return t
        if j == 8 and r0 == 2:
            return c2
        return 1

    def gap_step(x, j, r0, forward=False, bit=None):
        f = fee(j, r0)
        if vacant(j, r0):
            return zero if bit else step(x, 0, 0, forward)
        if f == 1 or bit == 0:
            return step(x, 0, bit, forward)
        return add(zero if bit else step(x, 0, 0, forward), step(x, 0, 1, forward), f)

    if revised is None:
        # Code 7 comes from an occupied site opposite column 1 or 0
        # in an earlier piece. In the former case J1 is unavailable.
        # In the latter the next marked column cannot have an I site.
        endings = {0:right}
        for end in (6,8):
            y = zero
            for mask in range(8):
                bits = [(mask >> k) & 1 for k in range(3)]
                leaf = right
                for k in (2,1,0):
                    leaf = step(leaf,0,bits[k],finish=not any(bits[k:]))
                if end == 6:
                    wt = t**bits[1] * (c1 if bits[0] or bits[1] else 1)
                else:
                    wt = t**bits[2] * c2**bits[1]
                y = add(y,leaf,wt)
            endings[end] = y
        for mode in (0,1,2):
            y = step(left,0,forward=True)
            y[0] += scale
            y = step(y,0,0,True)
            y[0] += scale
            y = step(y,0,0,True,above=(None,1,0)[mode])
            if mode != 1:
                y[0] += scale
            y = step(y,1,0,True)
            for size in range(2,21):
                y = step(y,1,1 if mode == 0 and size == 2 else None,True)
                if mode == 2:
                    if size <= 15:
                        avoided["clear",size] = y
                else:
                    if mode==1 and size<=15:
                        avoided["hit",size] = y
                    for end,vec in endings.items():
                        avoided["seven",mode,size,end] = F(exact_dot_vec(y,vec),scale**2)

        avoided["endings"] = endings
        vacant_side = step(
            step(step(right, 0, finish=True), 0, finish=True), 0, finish=True
        )
        # Build the common right part, including the returning mark.
        suffix = {}
        for m in range(1, 12):
            vacant_side = step(vacant_side, 1)
            suffix[m] = vacant_side

        def forbidden(patterns, name):
            # Patterns read rightwards, from the farthest tested column.
            total = zero
            for pattern in patterns:
                y = left
                started = False
                for bit, above in pattern:
                    y = step(y, 0, bit, True, above=above)
                    started |= bit == 1 or above == 1
                    if not started:
                        y[0] += scale
                assert started
                total = add(total, y)
            avoided["pre",r,name] = total
            return {m: F(exact_dot_vec(total, end), scale**2)
                    for m, end in suffix.items()}

        anybit = (None, None)
        yes, no = (1, None), (0, None)
        for r in (2, 3):
            # I_r is already absent. If the near end was touched,
            # also exclude I_(r+1), the next row at r, and I_(r-1).
            near = forbidden([
                [yes, no] + [anybit] * (r - 1),
                [no, (0, 1)] + [anybit] * (r - 1),
                [no, (0, 0), yes] + [anybit] * (r - 2),
            ],1)
            # Length >= 3 or length two with the far end touched.
            far_end = forbidden([
                [yes, anybit, no] + [anybit] * (r - 1),
                [no, yes, no] + [anybit] * (r - 1),
            ],0)
            # A vertical departure from the touched column blocks
            # J_(r-1) and J_(r+1) too.
            plus = forbidden([
                [(0,1),(0,0),no] + [anybit]*(r-2),
                [(0,0),(0,0),(0,1)] + [anybit]*(r-2),
            ],6)
            for m in suffix:
                avoided[m,r-1,6] = plus[m]
            double_far = forbidden([[no,(0,1),no] + [anybit]*(r-1)],4)
            for m in suffix:
                avoided[m,r-1,4] = min(near[m],far_end[m]+double_far[m])
            if r == 3:
                # A horizontal departure toward the return blocks
                # J2 and I1 in addition to the near exclusion.
                lateral = forbidden([[no,(0,0),(0,1),anybit],
                                     [no,(0,0),(0,0),yes]],10)
                for m in suffix:
                    avoided["lateral",m] = lateral[m]
            # Departures from the two-column footprint of the mark.
            vertical_far = forbidden([
                [(0,1),(0,0),no] + [anybit]*(r-1),
                [(0,0),(0,0),(0,1)] + [anybit]*(r-1),
            ],7)
            horizontal_far = forbidden([
                [yes,no,(0,0),no] + [anybit]*(r-1),
                [no,(0,1),(0,0),no] + [anybit]*(r-1),
            ],8)
            more_long = forbidden([[yes,no,no,no]+[anybit]*(r-1)],9)
            for m in suffix:
                avoided[m,r-1,7] = min(near[m],far_end[m]+double_far[m]+min(vertical_far[m],horizontal_far[m]))
                avoided[m,r-1,8] = min(near[m],far_end[m]+min(double_far[m],more_long[m]))
            if r == 3:
                corner = forbidden([[no,yes,anybit]],3)
                other_corner = forbidden([[no,no,yes]],5)
                for m in suffix: avoided[m,"corner"] = min(near[m],corner[m]+other_corner[m])
            for m in suffix:
                avoided[m, r - 1, 1] = near[m]
                avoided[m, r - 1, 0] = min(near[m], far_end[m])
        # Supplier site two or three steps toward the return:
        # all three neighboring columns in row 1 are blocked, and
        # row 2 is blocked in the middle column.
        for depth in (2,3):
            y = step(left,0,1,True)
            far0 = step(left,0,0,True)
            far0[0] += scale
            y = add(step(y,0,forward=True),step(far0,0,1,True))
            y = add(y,step(far0,0,0,True,above=1))
            mid0 = step(far0,0,0,True,above=0)
            mid0[0] += scale
            y = add(step(y,0,forward=True),step(mid0,0,1,True))
            for dist in range(2,11-depth):
                if dist>2: y=step(y,0,forward=True)
                for m,end in suffix.items():
                    avoided["shift",m,dist+depth,depth] = F(exact_dot_vec(y,end),scale**2)
        # A return at four facing a site at three loses its
        # first interior neighbor, even for a longer run.
        v0 = step(left,1,1,True)
        for m0 in range(2,12):
            v0 = step(v0,1,forward=True)
            avoided["blocked",m0] = F(exact_dot_vec(v0,right),scale**2)
        # After the same two test columns, recycle the forward vector
        # across distances, extending the vacant seam one step at a time.
        first_yes = step(step(left, 0, 1, True), 0, forward=True)
        first_no = step(left, 0, 0, True)
        first_no[0] += scale
        pair = add(first_yes, step(first_no, 0, 1, True))
        for r in range(2, 11):
            pair = step(pair, 0, forward=True)
            if r >= 4:
                for m, end in suffix.items():
                    avoided["pre",r,2] = pair
                    avoided[m, r] = F(exact_dot_vec(pair, end), scale**2)
        # A singleton supplier touches I_r, hence neither adjacent
        # site nor the site just above it can be used in a leaf.
        extra_pair = step(step(first_no, 0, 0, True, above=1), 0, forward=True)
        no_pair = step(first_no, 0, 0, True, above=0)
        no_pair[0] += scale
        extra_pair = add(extra_pair, step(no_pair, 0, 1, True))
        for r in range(4, 11):
            for _ in range(2 if r == 4 else 1):
                extra_pair = step(extra_pair, 0, forward=True)
            for m, end in suffix.items():
                avoided[m,r,"extra"] = F(exact_dot_vec(extra_pair,end),scale**2)
        # Known supplier run at offset three. Its seam site and
        # the next position towards this return exclude interior bits.
        other = step(first_no,0,0,True)
        for _ in range(2):
            other[0] += scale
            other = step(other,0,forward=True)
        other[0] += scale
        y = step(step(other,0,1,True),0,forward=True)
        no0 = step(other,0,0,True)
        # Include later starts even when all earlier columns are empty.
        no0[0] += scale
        y = add(y,step(no0,0,1,True))
        for r in range(7,11):
            for _ in range(2 if r==7 else 1):
                y = step(y,0,forward=True)
            for m,end in suffix.items():
                avoided[m,r,"other"] = F(exact_dot_vec(y,end),scale**2)
        # On returns with a further short gap, apply the actual
        # outer multipliers to the forbidden leaves.
        for end in (6,8):
            y = endings[end]
            for m in range(1,12):
                y = step(y,1)
                for r in (2,3):
                    def contribution(k):
                        return F(exact_dot_vec(avoided["pre",r,k],y),scale**2)
                    near, far0 = contribution(1), contribution(0)
                    avoided[end,m,r-1,1] = near
                    avoided[end,m,r-1,0] = min(near,far0)
                    avoided[end,m,r-1,4] = min(near,far0+contribution(4))
                    if r == 3:
                        avoided[end,m,"corner"] = min(near,contribution(3)+contribution(5))
                for r in range(4,11):
                    avoided[end,m,r] = F(exact_dot_vec(avoided["pre",r,2],y),scale**2)
    if both:
        outer = min(pr[k] for k in (0,3,4,5))
        def chain(forward):
            key = ("chain", H, span, forward)
            if key in avoided:
                return avoided[key]
            def move(x,b=0):
                return step(x,b,forward=forward)
            # Exact outward wide price at the end of a list.
            exterior0 = zero
            for mask0 in range(4):
                y = step(left if forward else right,0,mask0//2,forward,finish=not forward)
                if forward and mask0 < 2:
                    y[0] += scale
                y = step(y,0,mask0%2,forward,finish=not forward and mask0<2)
                if forward and mask0==0:
                    y[0] += scale
                y = step(y,0,None,forward,finish=not forward and mask0==0)
                if forward and mask0==0:
                    y[0] += scale
                exterior0 = add(exterior0,y,pr[2+mask0] if mask0 else 1)
            assert span >= 4
            # Retain the near wide mask whenever the gap leaves
            # three additional, independent vacancy steps.
            remote = disc = zero
            def masked_near(x):
                y = move(x)
                p = step(y,0,0,forward)
                q = step(y,0,1,forward)
                return add(add(step(p,0,0,forward),step(p,0,1,forward),pr[4]),
                           add(add(zero,step(q,0,0,forward),pr[3]),step(q,0,1,forward),pr[5]))
            for _ in range(8):
                gap = move(add(add(zero, disc, pr[1]*pr[6]),move(disc),pr[2]*pr[8]))
                plain = add(exterior0,move(move(move(remote))),outer)
                full = disc = zero
                x = move(add(plain,gap,discount),1)
                full = add(full,x,a)
                disc = add(disc,x,a*discount)
                x = move(add(plain,gap),1)
                for m in range(2,12):
                    x = move(x,1)
                    full = add(full,x,a*g*e**(m-2))
                    disc = add(disc,x,a*g*e**(m-2))
                near = masked_near0 = masked_near(full)
                for jh in range(span-4):
                    near = add(masked_near0,move(near))
                remote = add(near,add(add(full,move(full)),move(move(full))),outer)
            avoided[key] = remote,disc
            return remote,disc
        if both == 1:
            remote,disc = chain(True)
            for i in range(9):
                x = add(zero, step(remote, 0, forward=True) if i in (2, 8) else remote)
                for r0 in (3, 2, 1):
                    if r0 <= 2 and i != 4 and allows(i, r0):
                        x = add(x, disc, pr[7 if i == 3 else r0])
                    x = gap_step(x, i, r0, True)
                if i == 6:
                    # No short restart. Re-evaluate on I_1=I_2=0.
                    plain = remote
                    for r0 in (3,2,1):
                        plain = gap_step(plain,9,r0,True)
                    x = add(add(zero,x,c1),plain,1-c1)
                for l in range(1, 16):
                    x = step(x, 1, 0 if i == 7 and l == 1 else None, True)
                    cache[l, i] = x
            avoided["prefix"] = cache
        elif both == 2:
            right = chain(False)[0]
            extra_end = chain(False)[1]
    marks = cache
    if not marks:
        for i in range(9):
            # The wide codes have identical gap factors without a run.
            if i in (3,4,5):
                for l in range(1,16):
                    marks[l,i] = marks[l,0]
                continue
            x = left
            for r0 in (3, 2, 1):
                x = gap_step(x, i, r0, True)
                x[0] += scale
            if i == 6:
                plain = left
                for r0 in (3,2,1):
                    plain = gap_step(plain,9,r0,True)
                    plain[0] += scale
                x = add(add(zero,x,c1),plain,1-c1)
            for l in range(1, 16):
                x = step(x, 1, 0 if i == 7 and l == 1 else None, True)
                marks[l, i] = x

    def price(mask):
        return pr[2 + mask] if mask else F(1)

    final = revised and not both and avoided.get("last_pass",False)
    capture = revised and not both and not final
    rem_wide = [[zero]*4 for _ in range(11)]
    extra_wide = [[zero]*4 for _ in range(11)]
    shifts = {k:[[zero]*4 for _ in range(11)] for k in (2,3)}
    offset_wide = [[zero]*4 for _ in range(11)]
    short_rem = {k:[zero]*3 for k in (1,2,7)}
    short = {k: zero for k in (1, 2, 7)}
    wide = [[zero] * 4 for _ in range(11)]
    length2 = {k: zero for k in (1,2)}
    double = {k: zero for k in (1,2)}
    long = {k: zero for k in (1, 2)}
    solo = {k: zero for k in (1, 2)}
    touched = {k: zero for k in (1, 2)}
    depart = {(d,k):zero for d in (1,2,3) for k in (1,2)}
    farther = {(d,k):zero for d in (3,4,7,8) for k in (1,2)}
    vertical = {1:zero,2:zero}
    forced4 = zero
    trigger = trigger_long = zero
    impossible = [zero] * 4
    third = [zero] * 4
    def combine(loss, original):
        if both != 1:
            return loss
        assert 0 <= loss <= original
        # The caller halves this contribution. Use x - x*x/2 on a
        # two-sided list when the chosen side has a single run.
        return loss + loss*(original-loss)/original
    floor_price = {k:F(1) for k in range(1,7)}
    for side in range(-2 if both == 2 else 0, 5 if revised else 4):
        if side < 0:
            side += 2
            short_list = True
            adjacent = 0
            j0 = 6 + 2 * side
            x = add(zero, extra_end, pr[1 + side])
            for _ in range(1 + side):
                x = step(x, 0)
            penalty = t * (c1 if side == 0 else c2)
        else:
            short_list = False
            penalty = F(1)
            mask = side % 4
            adjacent = side // 4 if revised and not mask else None
            x = step(right, 0, mask // 2, finish=both != 2)
            x = step(x, 0, mask % 2, finish=not mask and both != 2)
            x = step(x, 0, adjacent, finish=not mask and both != 2)
            j0 = 2 + mask if mask else 0
            if revised and mask: adjacent = 0
        def deletion(*key):
            return avoided[(j0,)+key] if short_list else avoided[key]
        for m in range(1, 12):
            # These backward exterior sums depend only on the mask,
            # distance-one observation and length, not on the prices.
            if revised and both != 2:
                key = ("outer", H, span, side, m)
                if key not in avoided:
                    avoided[key] = step(x, 1)
                x = avoided[key]
            else:
                x = step(x, 1)
            out = pr[j0] * (discount if short_list and m == 1 else 1)
            fee0 = a if m == 1 else a * g * e ** (m - 2)
            if not both:
                # At index 4 the prefix allows all lengths at a quarter
                # price. Only the singleton has a suffix or a real call.
                excess = fee0*pr[1]/8
                if m == 1:
                    excess += fee0*pr[1]*discount**2*out**2*F(315,1000) - singleton
                assert excess >= 0
                forced4 = add(forced4,x,excess)
            for k in (1, 2, 7):
                u = discount * out if m == 1 else out
                rem = 1 - (
                    revised[m, k, j0, adjacent, 0] if revised else rebate[m, k, j0]
                )
                loss = (0 if both else (1 - u) ** 2 / 2) + u * (1 - rem)
                if revised and k != 7:
                    rem2 = 1 - revised[m, k, j0, adjacent, 1]
                    for only, table, remaining in ((1, solo, rem), (0, long, rem2), (1, touched, rem2)):
                        saved = (
                            deletion(m,k,only)
                            * beta ** (m - 1)
                            * singleton
                            / (fee0 * pr[k] * u)
                        )
                        if (final or both) and j0 not in (6,8):
                            cut = avoided["out",m,j0,adjacent,k+1,1]
                            if not only:
                                cut = min(cut,avoided["out",m,j0,adjacent,k+1,0])
                            saved += cut*beta**(m-1)*singleton/(fee0*pr[k]*u)
                        improved = max(
                            1 - remaining,
                            1 - revised[m, k, j0, adjacent, int(table is not solo), 2] + saved,
                        )
                        if table is long:
                            long_rebate = improved
                            if both:
                                more = (deletion(m,k,4)-deletion(m,k,0))*beta**(m-1)*singleton/(fee0*pr[k]*u)
                                better = max(improved,1-revised[m,k,j0,adjacent,1,2]+saved+more)
                                length2[k] = add(length2[k], x, fee0*combine(u*better,u))
                            if final:
                                more = (avoided[m,k,4]-avoided[m,k,0])*beta**(m-1)*singleton/(fee0*pr[k]*u)
                                price_diff = max(0,1-revised[m,k,j0,adjacent,1,2]+saved+more-improved)
                                assert improved+price_diff <= 1
                                deductions = price_diff
                                for mode in (2,3):
                                    extra_saved = (avoided[m,k,mode+5]-avoided[m,k,0])*beta**(m-1)*singleton/(fee0*pr[k]*u)
                                    delta = max(0,1-revised[m,k,j0,adjacent,1,2]+saved+extra_saved-improved-(price_diff if mode==2 else 0))
                                    assert delta+improved+(price_diff if mode==2 else 0)<=1
                                    deductions += delta
                                    depart[mode,k]=add(depart[mode,k],x,fee0*pr[k]*u*delta)
                                for flag in (3,4,8,7):
                                    bonus0 = sum(avoided["restart",m,j0,k,dd] for dd in (3,4) if dd==flag or flag in (7,8))
                                    bonus0 *= beta**(m-1)*singleton/(fee0*pr[k]*u)
                                    for_l2 = more if flag==7 else 0
                                    # flag 7 uses the length-two baseline. For longer marks
                                    # use the weaker baseline and only restart three.
                                    if flag==4: for_l2=more
                                    increment=max(0,1-revised[m,k,j0,adjacent,1,2]+saved+for_l2+bonus0-improved-(price_diff if flag not in (3,8) else 0))
                                    assert increment+improved+(price_diff if flag not in (3,8) else 0)<=1
                                    farther[flag,k]=add(farther[flag,k],x,fee0*pr[k]*u*increment)
                                deductions += increment  # flag 7
                                assert improved+deductions <= 1
                                floor_price[k+2] = min(floor_price[k+2],pr[k]*u*(1-improved-deductions))
                                double[k] = add(double[k],x,fee0*pr[k]*u*price_diff)
                        if final and table is touched:
                            more = avoided[m,k,6]*beta**(m-1)*singleton/(fee0*pr[k]*u)
                            delta = max(0,1-revised[m,k,j0,adjacent,1,2]+saved+more-improved)
                            if k==1:
                                alt_delta=max(0,1-improved-c1*(1-revised[m,7,j0,adjacent,0]))
                                delta=min(delta,alt_delta)
                            else:
                                side_cap = avoided["lateral",m]*beta**(m-1)*singleton/(fee0*pr[k]*u)
                                delta = min(delta,max(0,1-revised[m,k,j0,adjacent,1,2]+saved+side_cap-improved))
                            assert delta+improved<=1
                            depart[1,k]=add(depart[1,k],x,fee0*pr[k]*u*delta)
                        if capture and table is touched:
                            for jn in range(min(m,3)):
                                short_rem[k][jn] = add(short_rem[k][jn], x, fee0 * pr[k] * u * (1-max(improved,long_rebate,solo_rebate)))
                        if table is solo:
                            solo_rebate = improved
                            if final:
                                more = avoided[m,k,6]*beta**(m-1)*singleton/(fee0*pr[k]*u)
                                delta = max(0,1-revised[m,k,j0,adjacent,0,2]+saved+more-improved)
                                assert improved+delta <= 1
                                vertical[k] = add(vertical[k], x, fee0*pr[k]*u*delta)
                        assert improved <= 1
                        table[k] = add(
                            table[k], x, fee0 * combine((0 if both else (1 - u) ** 2 / 2) + u * improved,u)
                        )

                if capture and k == 7:
                    for jn in range(min(m,3)):
                        short_rem[k][jn] = add(short_rem[k][jn], x, fee0 * pr[k]*u*rem)
                short[k] = add(short[k], x, fee0 * combine(loss,u))
                if k == 1:
                    if revised and not both:
                        # Additional reduction beyond the solo bound on
                        # a touched singleton when its supplier has I_1.
                        residual = 1 - revised[m, 7, j0, adjacent, 0]
                        stronger = max(0, 1 - solo_rebate - c1 * residual)
                        trigger = add(trigger, x, fee0 * pr[1] * u * stronger)
                        if capture:
                            trigger_long = add(trigger_long,x,fee0*pr[1]*u*max(0,1-long_rebate-c1*residual))
                    if not revised:
                        saved = rem - c1 * (1 - rebate[m, 7, j0])
                        trigger = add(trigger, x, fee0 * pr[1] * u * max(0, saved))
            for inward in range(4):
                i0 = 2 + inward if inward else 0
                u = price(inward)
                base = (
                    u
                    * out
                    * (
                        1
                        - (
                            revised[m, i0, j0, adjacent, 0]
                            if revised
                            else rebate[m, i0, j0]
                        )
                    )
                )
                for code in range(11 if revised else 4):
                    pay = base
                    if code >= 4:
                        # Unclipped revised bound minus the disjoint leaves.
                        saved = deletion(m,code) * beta ** (m - 1) * singleton / fee0
                        if (final or both) and j0 not in (6,8):
                            saved += (avoided["res",m,j0,i0,code]+avoided["out",m,j0,adjacent,code,2]) * beta ** (m-1)*singleton/fee0
                        pay = min(pay, u * out * revised[m, i0, j0, adjacent, 0, 2] - saved)
                        assert pay >= 0
                    if code in (1, 2):
                        pay = min(
                            pay,
                            pr[code]
                            * out
                            * (discount if m == 1 else 1)
                            * (raw[m, code, j0, adjacent] if revised else raw[m, code, j0]),
                        )
                    if code == 1 and revised:
                        # If the neighboring run continues, the restart is
                        # impossible. Otherwise it is touched at its only site.
                        pay = min(pay, pr[1] * out * (discount if m == 1 else 1)
                                  * raw[m, 1, j0, adjacent]
                                  - deletion(m,1,1) * beta ** (m - 1) * singleton / fee0)
                        assert pay >= 0
                    if code == 2 and revised:
                        pay = min(pay, pr[2]*out*(discount if m==1 else 1)*raw[m,2,j0,adjacent]
                                  - deletion(m,"corner")*beta**(m-1)*singleton/fee0)
                        assert pay >= 0
                    if (final or both) and j0 not in (6,8) and code in (1,2):
                        leaf0 = avoided[m,1,1] if code == 1 else avoided[m,"corner"]
                        cap = (pr[code]*out*(discount if m==1 else 1)*raw[m,code,j0,adjacent]
                               - (leaf0+avoided["alt",m,j0,code])*beta**(m-1)*singleton/fee0)
                        assert cap >= 0
                        pay = min(pay,cap)
                    if code == 3 and m == 1:
                        pay = min(pay, singleton / fee0)
                    if code == 3 and revised and m > 1:
                        cap = u*out*revised[m,i0,j0,adjacent,0,2] - avoided["blocked",m]*penalty*beta**(m-1)*singleton/fee0
                        assert cap >= 0
                        pay = min(pay,cap)
                    if final and code >= 4:
                        less = avoided[m,code,"extra"] * penalty * beta**(m-1) * singleton / fee0
                        cap = u*out*revised[m,i0,j0,adjacent,0,2]-saved-less
                        assert cap >= 0
                        extra_wide[code][inward] = add(extra_wide[code][inward],x,fee0*max(0,pay-cap))
                        if code >= 7:
                            less = (avoided[m,code,"other"] + avoided["res",m,j0,i0,code-3])*beta**(m-1)*singleton/fee0
                            cap = u*out*revised[m,i0,j0,adjacent,0,2]-saved-less
                            assert cap >= 0
                            floor_price[5] = min(floor_price[5],pay,cap)
                            offset_wide[code][inward] = add(offset_wide[code][inward],x,fee0*max(0,pay-cap))
                    if (final or both == 2) and code >= 4:
                        for depth in (2,3):
                            if code-depth<2: continue
                            leaf_area = avoided["shift",m,code,depth]
                            # Replace leaf deduction, keep any disjoint non-leaf deductions.
                            cap = u*out*revised[m,i0,j0,adjacent,0,2]-saved
                            cap -= (leaf_area*penalty-deletion(m,code))*beta**(m-1)*singleton/fee0
                            assert cap >= 0
                            shifts[depth][code][inward] = add(shifts[depth][code][inward],x,fee0*max(0,pay-cap))
                    if final and code in (0,4,5,6,7,8,9,10):
                        floor_price[6] = min(floor_price[6],pay)
                        if code==0: floor_price[5] = min(floor_price[5],pay)
                    if final and code in (1,2):
                        floor_price[code] = min(floor_price[code],pay)
                    if capture and code >= 4:
                        rem_wide[code][inward] = add(rem_wide[code][inward], x, fee0 * pay)
                    if revised and code == 2:
                        third[inward] = add(third[inward], x, fee0 * pay)
                    if code == 1:
                        impossible[inward] = add(impossible[inward], x, fee0 * pay)
                    loss = (u * out if both else (u * u + out * out) / 2) - pay
                    assert loss >= 0
                    wide[code][inward] = add(wide[code][inward], x, fee0 * combine(loss,u*out))

    # The near three seam vacancies have fixed interior bits at
    # distances two and three from the restart. Read each mask once.
    mask_vectors = {}
    def merge(code, j=0, d=7):
        if code not in mask_vectors:
            src = third if code == -2 else impossible if code == -1 else wide[code]
            mask_vectors[code] = [
                step(step(step(x, 0), 0, mask % 2), 0, mask // 2)
                for mask, x in enumerate(src)
            ]
        combined = zero
        for mask, x in enumerate(mask_vectors[code]):
            factor = F(1)
            for shift in (2, 3):
                if mask & (1 << (shift - 2)):
                    r0 = d - shift
                    if vacant(j, r0):
                        factor = F(0)
                    else:
                        factor *= fee(j, r0)
            if factor:
                combined = add(combined, x, factor)
        return combined

    if capture:
        # Inward restarts beyond the immediate obstruction.
        for k in (1,2):
            v3 = merge(-2,k,k+4)
            for r0 in range(k,0,-1): v3=gap_step(v3,k,r0)
            v4 = zero
            for mask,vec in enumerate(rem_wide[k+5]):
                y=step(step(step(vec,0),0,mask%2),0,mask//2)
                for r0 in range(k+1,0,-1): y=gap_step(y,k,r0)
                v4=add(v4,y)
            for (m,i),x in marks.items():
                if m>11 or i not in (0,3,4,5): continue
                avoided["restart",m,i,k,3]=F(exact_dot_vec(x,v3),scale**2)
                avoided["restart",m,i,k,4]=F(exact_dot_vec(x,v4),scale**2)
        # Cache each distance once across end codes and directions.
        ends = {}
        for r in range(4,12):
            y = zero
            for v0,vec in enumerate(rem_wide[r if r <= 10 else 4]):
                y = add(y,step(step(step(vec,0),0,v0%2),0,v0//2))
            for _ in range(r-4):
                y = step(y,0)
            ends[r] = y
        for j in (0,3,4,5):
            parts = {d:zero for d in range(4,11)}
            for r in range(4,12):
                if r == 4 and j in (4,5):
                    continue
                y = ends[r]
                for d in range(max(4,r-1),min(11,r+2)):
                    parts[d] = add(parts[d],y)
            for r in (2,3):
                if not allows(j,r-1) or j == 4: continue
                k0 = 7 if j == 3 else r-1
                for d in range(4,r+4):
                    y = short_rem[k0][d-r-1]
                    for _ in range(r-1):
                        y = step(y,0)
                    parts[d] = add(parts[d],y)
            for (m,i),x in marks.items():
                if m>11 or i not in (0,3,4,5): continue
                for d in parts:
                    avoided["res",m,i,j,d] = F(exact_dot_vec(x,parts[d]),scale**2)
            for adj in range(2):
                if adj and j:
                    for m in range(1,12):
                        for r in range(2,11):
                            for mode in ((0,1) if r<4 else (2,)):
                                avoided["out",m,j,adj,r,mode] = avoided["out",m,j,0,r,mode]
                    continue
                suffix0 = zero
                for r in range(4,11):
                    if r == 4 and j in (4,5): continue
                    suffix0 = add(suffix0,ends[r])
                if j == 0 and not adj:
                    suffix0 = add(suffix0,step(short_rem[1][0],0))
                if j in (0,3):
                    suffix0 = add(suffix0,step(step(short_rem[2 if j==0 else 7][0],0),0))
                for m in range(1,12):
                    suffix0 = step(suffix0,1)
                    for r in range(2,11):
                        for mode in ((0,1) if r<4 else (2,)):
                            avoided["out",m,j,adj,r,mode] = F(exact_dot_vec(avoided["pre",r,mode],suffix0),scale**2)
        for code in (1,2):
            # Start at code+4. The previous mark is either here
            # or one site closer, and I_(code+1) must be absent.
            y = zero
            for v0,vec in enumerate(rem_wide[4][:2]):
                y = add(y,step(step(step(vec,0),0,v0),0,0))
            for _ in range(code):
                y = step(y,0)
            # The start at code+3 also conflicts. Its distance-two bit is zero.
            for v0 in (0,2):
                vec = rem_wide[4][v0]
                extra0 = step(step(step(vec,0),0,0),0,v0//2)
                for _ in range(code-1):
                    extra0 = step(extra0,0)
                y = add(y,extra0)
            for (m,i),x in marks.items():
                if m<=11 and i in (0,3,4,5):
                    avoided["alt",m,i,code] = F(exact_dot_vec(x,y),scale**2)
    bonus = zero
    if final:
        for r in reversed(range(4,11)):
            bonus = step(bonus,0)
            for mask,vec in enumerate(extra_wide[r]):
                bonus = add(bonus,step(step(step(vec,0),0,mask%2),0,mask//2))
        offset_bonus = zero
        for r in reversed(range(7,11)):
            offset_bonus = step(offset_bonus,0)
            for mask,vec in enumerate(offset_wide[r]):
                offset_bonus = add(offset_bonus,step(step(step(vec,0),0,mask%2),0,mask//2))
    if final:
        departures = {mode:step(add(depart[mode,1],step(depart[mode,2],0)),0) for mode in (1,2,3)}
        restarts = {flag:step(add(farther[flag,1],step(farther[flag,2],0)),0) for flag in (3,4,7,8)}
        vertical0 = step(add(vertical[1],step(vertical[2],0)),0)
        double0 = step(add(double[1],step(double[2],0)),0)
    if final or both == 2:
        shifted = {}
        for depth in (2,3):
            y = zero
            for r in reversed(range(depth+2,11)):
                y = step(y,0)
                for mask,vec in enumerate(shifts[depth][r]):
                    y = add(y,step(step(step(vec,0),0,mask%2),0,mask//2))
            for _ in range(depth-2):
                y = step(y,0)
            shifted[depth] = y
    if final:
        assert all(0 <= x <= 1 for x in floor_price.values())
        y = left
        x = zero
        for m in range(1,12):
            y = step(y,1,forward=True)
            x = add(x,y,a if m==1 else a*g*e**(m-2))
        y = step(x,0,forward=True)
        y = add(add(zero,y,floor_price[1]), step(y,0,forward=True), floor_price[2])
        runs = x
        for _ in range(14):
            runs = add(x,step(runs,0,forward=True))
        wide_prefix = runs
        for _ in range(3):
            wide_prefix = step(wide_prefix,0,forward=True)
        y = add(y,wide_prefix,floor_price[5])
        for r0 in (3,2,1):
            y = gap_step(y,2,r0,True)
        v0 = add(add(zero,x,floor_price[3]),step(x,0,forward=True),floor_price[4])
        v0 = step(v0,0,forward=True)
        v0 = add(v0,wide_prefix,floor_price[6])
        # With a code-7 trigger at distance one, J1 is
        # forbidden even on pieces having a single new run.
        u7 = step(step(step(runs,0,forward=True),0,0,True),0,0,True,above=1)
        u7 = add(zero,u7,floor_price[6])
        residual0 = {}
        residual2 = {}
        for size in range(1,16):
            y = step(y,1,forward=True)
            residual2[size] = y
            v0 = step(v0,1,forward=True)
            residual0[size] = v0
            u7 = step(u7,1,0 if size==1 else None,True)
            if size>=2:
                for key,vec in avoided["endings"].items():
                    avoided["inside",size,key] = F(exact_dot_vec(u7,vec),scale**2)
        # Reverse the single ordinary run for a code-zero outer end.
        y = right
        one_run = zero
        for m in range(1,12):
            y = step(y,1)
            one_run = add(one_run,y,a if m==1 else a*g*e**(m-2))
        extra7 = step(add(add(zero,one_run,floor_price[3]),step(one_run,0),floor_price[4]),0)
        # At pending length >= 4 and code 6 the restart at
        # six is impossible. Retain the minimum wide price.
        blocked6 = add(zero,one_run,floor_price[6]*c1)
        for r0 in (5,4,3,2,1):
            blocked6 = gap_step(blocked6,6,r0)
        runs7 = one_run
        for _ in range(14):
            runs7 = add(one_run,step(runs7,0))
        extra7 = add(extra7,step(step(step(runs7,0),0),0),floor_price[6])
        for size in range(2,16):
            avoided["outside",size] = F(exact_dot_vec(avoided["hit",size],extra7),scale**2)
    merged = merge(0)
    far = zero
    for r in reversed(range(7, 7 + span)):
        here = merge(r) if revised and r <= 10 else merged
        far = add(here, step(far, 0))

    gain = {}
    leaf_cache = {}
    log("reflection vectors", revised is not None)
    for j in range(9):
        if revised and j == 0 and not both:
            singleton_trigger = gap_step(trigger, 0, 1)
            if capture:
                long_trigger = gap_step(trigger_long,0,1)
        # Auxiliary test 9 restricts the two bits of the code-6 trigger.
        def end_sum(test):
            total = longer = near2 = single = zero
            for d in range(2, 8):
                special = None
                special1 = near = None
                if d <= 3:
                    if j == 4 or not allows(j, d - 1):
                        continue
                    k = 7 if j == 3 else d - 1
                    x = add(zero, short[k], pr[k])
                    if revised and j == 0:
                        special = add(zero, long[k], pr[k])
                        near = add(zero, touched[k], pr[k])
                        special1 = add(zero, solo[k], pr[k])
                    if not revised and j == 0 and d == 2:
                        special = trigger
                    rmax = d - 1
                elif d == 7:
                    x, rmax = far, 3
                else:
                    if d == 4 and j in (2, 8):
                        continue
                    x = zero
                    offset = {1: 2, 6: 2, 2: 3, 8: 3}.get(j)
                    code = 0
                    if offset and d - offset in (2, 3):
                        code = d - offset - 1
                    if j in (4, 5) and d == 4:
                        code = 3
                    if j in ((1, 2, 6, 8) if revised else (1, 2)) and code == 1:
                        special = merge(-1, test, d)
                    if revised and not code:
                        code = d
                    x = merge(code, test, d)
                    rmax = d - 4
                for r0 in range(rmax, 0, -1):
                    x = gap_step(x, test, r0)
                    if special is not None:
                        special = gap_step(special, test, r0)
                    if special1 is not None:
                        near = gap_step(near, test, r0)
                        special1 = gap_step(special1, test, r0)
                total = add(total, x)
                if revised and j == 0:
                    near2 = add(near2, x if near is None else near)
                    single = add(single, x if special1 is None else special1)
                if special is not None:
                    longer = add(longer, special)
                elif revised and j == 0:
                    longer = add(longer, x)
            return total,longer,near2,single
        total,longer,near2,single = end_sum(j)
        if j == 4 and not both:
            total = add(total,step(forced4,0))
        if j == 6:
            plain,plain2,_,_ = end_sum(9)
            total = add(add(zero,total,c1),plain,1-c1)
            longer = add(add(zero,longer,c1),plain2,1-c1)
        if both and j == 0:
            orig = step(add(zero, long[1],pr[1]),0)
            orig = add(orig,step(step(add(zero,long[2],pr[2]),0),0))
            updated = step(add(zero,length2[1],pr[1]),0)
            updated = add(updated,step(step(add(zero,length2[2],pr[2]),0),0))
            # replace before rounding further
            assert (longer>=orig).all()
            newlong = longer-orig+updated
        if final and j in (2,8):
            y = offset_bonus
            for r0 in (3,2,1):
                y = gap_step(y,j,r0)
            total = add(total,y)
        if j == 7:
            total[:-2][(first & 240) != 0] = 0
        if both == 2 and j in (6,8):
            gap = 2 if j==6 else 3
            impossible3 = merge(-2,j,gap+3)
            if j==6: impossible3 = add(zero,impossible3,c1)
            for r0 in range(gap-1,0,-1):
                impossible3 = gap_step(impossible3,j,r0)
        if final and j in (6, 8):
            trigger_leaf = two_leaf = three_leaf = four_leaf = five_leaf = zero
            # The third blocked restart is at distance s+3.
            gap = 2 if j == 6 else 3
            impossible3 = merge(-2, j, gap+3)
            if j==6: impossible3 = add(zero,impossible3,c1)
            for r0 in range(gap-1,0,-1):
                impossible3 = gap_step(impossible3,j,r0)
            blocked = longer
            def leaf(bits):
                if not bits:
                    return right
                if bits not in leaf_cache:
                    leaf_cache[bits] = step(leaf(bits[1:]),0,bits[0],finish=not any(bits))
                return leaf_cache[bits]
            for mask in range(1 << (gap+4)):
                bits = tuple(mask >> k & 1 for k in range(gap+4))
                trig = (bits[0] or bits[1]) if gap == 2 else bits[1]
                first_code = 7 if trig else gap-1
                wgt = (pr[first_code]/pr[gap-1])*t**bits[gap-1]
                part = leaf(bits)
                outer_min = min(pr[k] for k in (0,3,4,5,6,8))
                if any(bits[gap-2:gap+1]):
                    cap = singleton/(a * pr[first_code]*discount**2*outer_min)
                    assert cap <= 1
                    trigger_leaf = add(trigger_leaf,part,wgt*(1-cap))
                remain2 = t**bits[gap]
                if any(bits[gap-2:gap+1]) and any(bits[gap-1:gap+2]):
                    cap2 = beta*singleton/(a*g*pr[first_code]*outer_min)
                    assert cap2 <= 1
                    remain2 *= cap2
                if remain2 < 1:
                    two_leaf = add(two_leaf,part,wgt*(1-remain2))
                rest = t**(bits[gap]+bits[gap+1])
                retained = rest*t**bits[gap+2]
                five_leaf = add(five_leaf,part,wgt*(1-retained*t**bits[gap+3]))
                if all(any(bits[q:q+3]) for q in range(gap-2,gap+2)):
                    cap4 = beta**3*singleton/(a*g*e**2*pr[first_code]*outer_min)
                    assert cap4 <= 1
                    retained *= cap4
                if retained < 1:
                    four_leaf = add(four_leaf,part,wgt*(1-retained))
                if all(any(bits[q:q+3]) for q in range(gap-2,gap+1)):
                    retain = beta**2*singleton/(a*g*e*pr[first_code]*outer_min)
                    assert retain <= 1
                    rest *= retain
                if rest < 1:
                    three_leaf = add(three_leaf,part,wgt*(1-rest))
        dot_cache = {}
        for (l, i), x in marks.items():
            # Only ordered comparisons with one first and one second
            # index are ever used. Retain zeros for unused entries.
            if ((not final and not both and l>11) or (i in (1,2,7) and j in (1,2,7))) or (i in (6,8) and j in (6,8)):
                gain[l,i,j] = F(0)
                continue
            pay = F(1)

            def dot(y):
                if both or (final and j in (6,8)):
                    return pay * F(exact_dot_vec(x, y), scale**2)
                # The wide indices share prefix vectors. The mark cache
                # and suffix locals keep the vectors live through this loop.
                key = (id(x), id(y))
                if key not in dot_cache:
                    dot_cache[key] = F(exact_dot_vec(x, y), scale**2)
                return pay * dot_cache[key]

            if both == 2:
                x = add(x,avoided["prefix"][l,i],F(1,2))
            gain[l, i, j] = dot(
                (longer if l >= 2 else single) if revised and j == 0 else total
            )
            if both and j==0 and l==2:
                gain[l,i,j] = dot(newlong)

            if (final or both == 2) and j in (3,4,5):
                gain[l,i,j] += dot(shifted[2 if j==3 else 3])
            if final and l==1 and j == 0:
                gain[l,i,j] += dot(bonus)
            if not revised:
                if j in (0,1,2): gain[l, i, j, 1] = dot(longer)
            elif both == 2 and j in (6,8):
                avoided["multi",both,l,i,j] = (dot(longer),dot(impossible3))
            elif final and j in (6, 8):
                blocked2 = dot(blocked)+avoided["multi",2,l,i,j][0]
                blocked3 = blocked2+dot(impossible3)+avoided["multi",2,l,i,j][1]
                blocked4 = blocked3 + (dot(blocked6) if j==6 else 0)
                if i == 2:
                    x = add(x,residual2[l])
                if i == 0 and l >= 2:
                    x = add(x,residual0[l])
                if i == 7 and l >= 2:
                    x = avoided["clear",l]
                    # Keep the pending corrections on leaves with J1 vacant.
                    available = min(dot(trigger_leaf),blocked2+dot(two_leaf),
                                    blocked3+dot(three_leaf),blocked4+dot(four_leaf),blocked4+dot(five_leaf))
                    assert avoided["seven",0,l,j] >= avoided["seven",1,l,j]
                    gain[l,i,j] += min(available + avoided["inside",l,j],
                                       avoided["seven",0,l,j] - avoided["seven",1,l,j])
                else:
                    gain[l,i,j] += min(dot(trigger_leaf),blocked2+dot(two_leaf),
                                       blocked3+dot(three_leaf),blocked4+dot(four_leaf),
                                       blocked4+dot(five_leaf))
            elif j in (1, 2):
                gain[l, i, j, 1] = dot(longer)
            elif j == 0:
                if capture and l >= 2:
                    gain[l,i,j,1] = dot(long_trigger)
                if l == 1 and not both:
                    gain[l, i, j, 1] = dot(singleton_trigger)
                    if final: gain[l, i, j, 6] = dot(vertical0)
                if l==2 and i==0: gain[l, i, j, 2] = dot(near2) - dot(newlong if both else longer)
                if final and l == 2:
                    gain[l,i,j] += dot(double0)
                    if i==0: gain[l,i,j,2] += dot(bonus)-dot(double0)
                    if i==0:
                        gain[l,i,j,2] += dot(departures[1])-dot(departures[2])
                    gain[l,i,j] += dot(departures[2])
                    if i in (1,2,5,6,7,8):
                        gain[l,i,j] += dot(restarts[7])
                    elif i == 4:
                        gain[l,i,j] += dot(restarts[4])
                    elif i == 3:
                        gain[l,i,j] += dot(restarts[3])
                if final and l>=3:
                    flag = 8 if l>=4 or i in (1,2,6,7,8) else 3
                    gain[l,i,j] += dot(restarts[flag])+dot(departures[3])
    if final:
        for size in range(2,16):
            for j in (0,3,4,5):
                delta = avoided["seven",0,size,0] - avoided["seven",1,size,0]
                assert delta>=0
                gain[size,7,j] += min(delta, avoided["inside",size,0] +
                                      (avoided["outside",size] if j==0 else 0))
    return gain


UPPER_TEXT = "4.154164"
upper = F(UPPER_TEXT)
p_cut, q_cut = 141, 88


def upper_bound():
    assert all(r > 0 for r in [a, g, e, b, discount, *pr, *z, *v, *h])
    assert z[1:] == z[:0:-1] and h[1:] == h[:0:-1] and v[1:] == v[:0:-1]
    assert t <= 1 and 0 < c1 <= 1 and 0 < c2 <= 1 and g / e < discount**2 <= 1
    records = compute(graph())
    stop = len(records[0])
    assert len(records) == 9 and all(len(row) == stop for row in records)
    assert stop >= 21
    left = (0, 1, 2, 3, 4, 5, 7)
    right = (0, 3, 4, 5, 6, 8)
    beta = F("0.291044")

    def ratio(l, i, j, gain, adj=0, extended=0):
        u, w = records[i][l - 1][j], records[j][l - 1][i]
        X = (a if l == 1 else a * g * e ** (l - 2)) * pr[i] * pr[j]
        if l == 1:
            X *= discount ** (int(i in (1, 2, 7)) + int(j in (6, 8)))
        avg = F(u + w, 2 * FUNIT * GUNIT) * (e / b) ** (l - 1)
        if i == 7 and l == 1:
            assert avg >= 1
            avg = F(1)
        elif gain and l <= 15:
            avg -= gain[l, i, j] + gain[l, j, i]
            if l == 2 and not adj and (l, i, j, 2) in gain and (l, j, i, 2) in gain:
                avg -= max(0, min(gain[l, i, j, 2], gain[l, j, i, 2]))
            if l==1 and i==j==0 and (l,i,j,6) in gain:
                avg -= gain[l,i,j,1] if adj else min(gain[l,i,j,1],2*gain[l,i,j,6])
            elif adj and j == 0:
                avg -= gain[l, i, j, 1]
            if extended and i in (1, 2):
                avg -= gain[l, j, i, 1]
        if i == 7 and 2 <= l < 21 and gain:
            end = j if j in (6,8) else 0
            avg -= min(avoided["seven",mode,l,end] for mode in (0,1))
        assert avg > 0
        return beta**l * avg / X

    Q = F("1.10687")
    # For code 4 only a blocked singleton can restart at two.
    assert (beta/Q)**2 <= F(315,2000)*(a*pr[1]*discount**2*min(pr[k] for k in right))**2
    rebate = {
        (l, i, j): max(F(0), 1 - ratio(l, i, j, None) / Q)
        for l in range(1, 12)
        for i in left
        for j in right
    }
    raw = {
        (l, i, j): ratio(l, i, j, None) / Q
        for l in range(1, 12)
        for i in (1, 2)
        for j in right
    }
    avoided = {}
    cache = {}
    coarse = reflection_gain(14, 70, cache, rebate, raw, beta / Q, avoided=avoided)
    # Only take outward one-child savings for an alternative code.
    # No neighbor in the supplying piece is assumed on its inward side.
    alt = {}
    for m in range(1,12):
        for code in (1,2):
            for j0 in right:
                for adj in range(2):
                    save = coarse[m, code, j0]
                    if adj and j0 == 0:
                        save += coarse[m, code, j0, 1]
                    X = (a if m == 1 else a*g*e**(m-2))*pr[code]*pr[j0]
                    if m == 1:
                        X *= discount**(1 + int(j0 in (6,8)))
                    alt[m,code,j0,adj] = raw[m,code,j0] - beta**m * save/(Q*X)
    raw.update(alt)
    revised = {
        (l, i, j, adj, extended): max(
            F(0), 1 - ratio(l, i, j, coarse, adj, extended) / Q
        )
        for l in range(1, 12)
        for i in left
        for j in right
        for adj in range(2)
        for extended in range(2)
    }
    revised.update(
        {
            (l, i, j, adj, extended, 2): ratio(l, i, j, coarse, adj, extended) / Q
            for l in range(1, 12)
            for i in (0, 1, 2, 3, 4, 5)
            for j in right
            for adj in range(2)
            for extended in range(2)
        }
    )
    gain = reflection_gain(14, 70, cache, rebate, raw, beta / Q, revised, avoided, beta)

    # Tighten prices first with one-run terms alone, then with lists.
    def update_prices():
        for l in range(1,12):
            for i in (0,1,2,3,4,5):
                for j in (0,3,4,5):
                    for adj in range(2):
                        for ext in range(2 if i in (1,2) else 1):
                            k = (l,i,j,adj,ext)
                            newer = ratio(l,i,j,gain,adj,ext)/Q
                            revised[k+(2,)] = newer
                            revised[k] = max(F(0),1-newer)
    update_prices()
    for m in range(1,12):
        for code in (1,2):
            for j0 in right:
                for adj in range(2):
                    # use sole outward pieces only
                    save = gain[m,code,j0]
                    if adj and j0==0:
                        save += gain[m,code,j0,1]
                    X = (a if m==1 else a*g*e**(m-2))*pr[code]*pr[j0]
                    if m==1: X*=discount**(1+int(j0 in (6,8)))
                    # Use only the one-run deductions. Multiple runs with
                    # opposite-side lists would need extra hypotheses.
                    raw[m,code,j0,adj] = min(raw[m,code,j0,adj],raw[m,code,j0]-beta**m*save/(Q*X))
    # One on each side, then two on the same side.
    second = reflection_gain(14, 70, {}, rebate, raw, beta / Q, revised, avoided, beta, 1)
    near_cache = cache
    extra = reflection_gain(14, 70, near_cache, rebate, raw, beta / Q, revised, avoided, beta, 2)
    for l in range(1, 16):
        for i in range(9):
            for j in range(9):
                gain[l, i, j] += extra[l, i, j] + second[l,i,j]/2
    update_prices()
    avoided["last_pass"] = True
    gain = reflection_gain(14, 70, cache, rebate, raw, beta / Q, revised, avoided, beta)
    for l in range(1,16):
        for i in range(9):
            for j in range(9):
                gain[l,i,j] += extra[l,i,j]+second[l,i,j]/2
    for l in (2,):
        for i in (0,):
            gain[l,i,0,2] += extra[l,i,0,2]+second[l,i,0,2]/2
    prices = []
    for l in range(1, stop + 1):
        candidates = [(ratio(l, i, j, gain), i, j) for i in left for j in right]
        worst, i, j = max(candidates)
        log(
            "length",
            l,
            "maximizer",
            i,
            j,
            "required Q in 1e-10 units (ceil)",
            ceilrat(worst * 10**10),
        )
        prices.extend(x[0] for x in candidates)
    log("checked", len(prices), "inequalities plus tails, required Q ceiling at scale 10^12",
        ceilrat(max(prices) * 10**12))
    assert len(prices) == 42 * stop and all(r <= Q for r in prices)
    assert 0 < beta <= b and e < 1
    B = prod(h) * prod(v)
    J = beta * B * prod(z)
    K = Q * B
    assert 0 < K < 1
    assert upper**(4*D*q_cut) * J**(4*q_cut) > K**p_cut


def exploration():
    # Local subprobabilities for each possible count of known
    # occupied and vacant neighbors, excluding the processing site.
    s = F("0.6042")
    x = (1 - s) / s
    y = x + s
    tau = F("1.16835")
    eta = F("1.014679")
    alpha = y / eta**3
    assert 0 < s < 1 and x > 0 and tau > 1 and eta > 1 and alpha > 1
    for A in range(4):
        for C in range(4 - A):
            divisor = y if A+C == 0 else 1
            vacant = s**(1+A) / divisor
            occupied = x * s**C * tau**A / (divisor * (alpha if A else 1))
            assert 0 < vacant and 0 < occupied and vacant + occupied <= 1
    p, q = p_cut, q_cut
    assert 0 < p < 2*q
    assert (upper*x)**(2*q) * s**(2*p) * (tau*eta**2)**(2*q-p) > y**(2*q)
    log("checked 10 local pairs and the small-perimeter bound")


if __name__ == "__main__":
    log("NumPy", np.__version__)
    assert upper < F("4.15418")
    exploration()
    upper_bound()
    # The lower endpoint is from Barequet, Rote and Shalah.
    result = ["4.00253", UPPER_TEXT]
    print(json.dumps({"interval": result}))
