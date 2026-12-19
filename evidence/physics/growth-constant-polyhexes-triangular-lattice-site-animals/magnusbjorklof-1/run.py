# SPDX-License-Identifier: Apache-2.0
# Modified from rickev-code #317044 (eec4e5eee571b0a56ef68e7617428c0d835bcc34).
# Paired endpoint deletions, seed feedback, and new exact lower endpoint.
# Further changes for rickev-code: fixed cutoff, filtered proposals and bounded shifts.
# Revision for PR #317044: deterministic catalogue and iteration schedule.
"""Construct and audit a finite automaton, then check its certificate for fixed polyhexes."""

# Modified from rongou PR #296143, commit 666e0a79762baed78de3f7cb4b370bd3a3a3f7fc.
# Virtual contacts at covered gaps. Both future supports need the same parent.
# Revised ranking and proof check. Earlier Apache-2.0 notices follow.
# Adapted from Ajaypal260 PR #285307, commit f37c3d10da1b20b5a50aca64294afca2ded9d9b7.
# New window, compact mask ranking and sparse read-before-write snapshots.
# Favor more components and fewer double contacts in the catalogue.
# Earlier adaptation notices follow.
# Modified from TheBeems PR #277485, commit cc9734eae59ed683956489672aee4464d0b0791c.
# Changed catalogue training and selection, width, iteration storage,
# and transition verification. Retained dyadic row checks.
# Adapted from meowalka PR #260568, commit acc794083c4cb2555baea412e322d4684d2bf3db (Apache-2.0).
# Lower construction adapted from rough93 PR #243816,
# commit e5a941b5b5ae961731369f75465ba1c2379d2b37, Apache-2.0.
# rough93 adapted from futurum-dev, PR #225129 (Apache-2.0),
# commit cb292f61adfc6e787fd006d575010c6cdd7226f0.
import os

for variable in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import hashlib
import json
import math
import resource
import sys
import time
from fractions import Fraction
from itertools import pairwise

import numpy as np

WIDTH = 26
OVERLAP = 6
DOUBLE_COST = 0.35
RUN_COST = 0.14
EXTRA = 7
BUDGET = 184000000
TRAIN_WIDTH = 19
WARM_STEPS = 51
STEPS = 160
LOWER = "5.0879125"


# Proposal. These routines only produce a literal graph and a nonnegative vector.
def partitions(r):
    """Noncrossing partitions of the cyclic runs, in order of first encounter."""
    words = [((), (), 0)]
    for _ in range(r):
        words = [
            (p + (v,), stack[:i] + (v,), max(last, v))
            for p, stack, last in words
            for i, v in enumerate(stack + (last + 1,))
        ]
    return [p for p, _, _ in words]


def smooth_masks(w):
    # Number of consecutive occupied sites at newest end is 0, 1 or 2.
    p0, p1, p2 = np.array([0], np.uint32), np.empty(0, np.uint32), np.empty(0, np.uint32)
    for j in range(w):
        p0, p1, p2 = np.concatenate((p0, p1, p2)), p0 + (1 << j), p1 + (1 << j)
    m = np.concatenate((p0, p1, p2))
    m = m[((m & 1) == 0) | (((m >> (w - 1)) == 0) & ((m & 2) == 0))]
    m.sort()
    return m


def canon(values):
    rename = {}
    return tuple(rename.setdefault(v, len(rename) + 1) for v in values)


def shape(mask, w):
    """Read runs from oldest to newest, and remember the label index at each site."""
    ids = []
    runs = 0
    for j in range(w):
        if not ((mask >> j) & 1):
            ids.append(0)
            continue
        if j == 0 or ids[-1] == 0:
            runs += 1
        ids.append(runs)
    return ids


def dest_masks(m, w, q):
    out = (m >> 1) | (q << (w - 1))
    # The only possible new triple is the one ending in the inserted contact.
    if q:
        triple = (out >> (w - 3)) == 7
        out = out & ~(triple.astype(np.uint32) << (w - 2))
    unnecessary = ((out >> 1) | (out >> (w - 1))) & 1
    return out & ~unnecessary


def transitions(example, w, ps, q):
    seq = shape(example, w)
    dm = int(dest_masks(np.array([example], np.uint32), w, q)[0])
    dr = shape(dm, w)
    first = [i for i, v in enumerate(dr) if v and (not i or not dr[i - 1])]
    out = []
    for p in ps:
        word = [p[j - 1] if j else 0 for j in seq]
        if not q and word[0] and word[0] not in word[1:]:
            out.append(None)
            continue
        tail = word[1:] + [0]
        if q:
            touch = {word[0], word[1], word[-1]} - {0}
            tail = [w + 1 if v in touch else v for v in tail]
            tail[-1] = w + 1
        out.append(canon(tail[j] for j in first))
    return out


def options(words, ranks, r):
    absent = 2**30

    def rank(p):
        return ranks[len(p)].get(p, absent)

    yield -1, np.array([rank(p) if p is not None else absent for p in words], np.int32)
    for k in range(r):
        yield (
            k,
            np.array(
                [
                    rank(canon(p[:k] + p[k + 1 :]))
                    if p and (p[k] in p[:k] or p[k] in p[k + 1 :])
                    else absent
                    for p in words
                ],
                np.int32,
            ),
        )
    for k in range(r):
        yield (
            -1,
            np.array(
                [
                    rank(canon(p[:k] + (r + 1,) + p[k + 1 :]))
                    if p and (p[k] in p[:k] or p[k] in p[k + 1 :])
                    else absent
                    for p in words
                ],
                np.int32,
            ),
        )


def total(a, axis=0):
    """Fixed binary tree for sums of proposal weights, including odd lengths."""
    a = np.moveaxis(a, axis, 0)
    if not len(a):
        return np.zeros(a.shape[1:], a.dtype)
    while len(a) > 1:
        n = len(a) // 2
        b = a[:2*n:2] + a[1:2*n:2]
        if len(a) % 2:
            b = np.concatenate((b, a[-1:]))
        a = b
    return a[0]


def histogram(keys, data, minlength):
    """Unbuffered additions in source order for repeated keys."""
    out = np.zeros(minlength, np.float64)
    np.add.at(out, keys, data)
    return out


def log_score(x):
    """A fixed polynomial for ranking only. No library logarithms."""
    m, e = np.frexp(x)
    t = (m - 1.) / (m + 1.)
    u = t * t
    p = 1. / 35
    for j in range(33, 0, -2):
        p = p * u + (1. / j)
    return e * 0.6931471805599453 + (2. * t) * p


def tilts():
    # Scores use exp(k/200) at a small set of integer k. Set the decimal
    # context explicitly and round the table to binary64 once.
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 40
        return np.array([float((Decimal(i)/200).exp()) for i in range(-500, 501)])


def train(s, seed, z, iters=80):
    n = s.shape[1]
    right = np.ones(n)
    left = right.copy()
    for _ in range(iters):
        left[0] = right[0] = 0
        right = right[s[0]] + z * right[s[1]]
        right /= right[seed]
        left = histogram(s[0], left, minlength=n) + z * histogram(s[1], left, minlength=n)
        left[0] = 0
        left /= left.max()
    mass = left * right
    return mass / total(mass)


def gap_count(r):
    if r < 2 or r > 9:
        return 1
    return (1 << (r - 1)) * (6 if r <= 8 else 1)


def gap_bits(masks, runs, w):
    """Classify short interior gaps and the two ends meeting at the seam."""
    starts = masks & ~(masks << 1)
    starts &= starts - np.uint32(1)
    sig = np.zeros(len(masks), np.int32)
    for j in range(8):
        bit = starts & -starts
        sig |= (((bit >> 2) & masks) != 0).astype(np.int32) << j
        starts &= starts - np.uint32(1)
    # seam in {0,1,2} since the oldest and newest contacts are not simultaneous
    seam = ((masks >> (w - 1)) + 2 * (masks & 1)).astype(np.int32)
    short = ((masks & 1) != 0) & ((masks >> (w - 3)) != 0)
    short |= ((masks & 2) != 0) & ((masks >> (w - 2)) != 0)
    short |= ((masks & 4) != 0) & ((masks >> (w - 1)) != 0)
    ix = (runs >= 2) & (runs <= 8)
    sig[ix] += (seam[ix] + 3 * short[ix].astype(np.int32)) << (runs[ix] - 1)
    sig[runs > 9] = 0
    return sig


def run_counts(masks):
    starts = masks & ~(masks << 1)
    pop = np.array([i.bit_count() for i in range(256)], np.uint8)
    return pop[starts.view(np.uint8).reshape(-1, 4)].sum(axis=1, dtype=np.uint8)


def full_catalogue(w):
    masks = smooth_masks(w)
    runs = run_counts(masks)
    parts = [partitions(r) for r in range(int(runs.max()) + 1)]
    order = [np.arange(len(ps), dtype=np.int32)[None, :] for ps in parts]
    sizes = np.array([len(ps) for ps in parts], np.int32)[runs]
    return masks, runs, np.zeros(len(masks), np.int32), sizes, parts, order, order


def partition_training(src):
    table, s, seed, _ = make_graph(full_catalogue(src), src, require_exact=True)
    mass = train(s, seed, 1 / 5.03, 88)
    masks, base, _, _ = table
    runs = run_counts(masks)
    gap = gap_bits(masks, runs, src)
    weights = []
    for r in range(src // 2 + 1):
        num = len(partitions(r))
        arr = np.zeros((gap_count(r), num))
        ii = np.flatnonzero(runs == r)
        step = max(1, 262144 // num)
        for i in range(0, len(ii), step):
            ix = ii[i : i + step]
            v = mass[base[ix, None] + np.arange(num)]
            for g in np.unique(gap[ix]):
                arr[g] += total(v[gap[ix] == g])
        weights.append(arr)
    owner = np.repeat(np.arange(len(base)), np.diff(np.append(base,len(mass))))
    return masks, histogram(owner, mass, len(base)), weights


MULTI=3
PAIR_STEP=4
PAIR_COST=100.0
PAIR_CREDIT=0.0
PAIR_CAP=7
# SPDX-License-Identifier: Apache-2.0
# A local compression of equivalent contacts. The first pair with a single
# and a double run separated by one gap is eligible. Linked runs have exactly
# the same future neighbours in the two representations.
def select_pairs(masks, runs, gap, families, orders, inverse, profiles):
    for r in range(2,min(PAIR_CAP,len(families)-1)+1):
        ids=np.flatnonzero(runs==r)
        m=masks[ids]
        eligible=np.zeros(len(ids),np.int32)
        st=m & ~(m<<1)
        for j in range(r-1):
            bit=st & -st
            st &= st - np.uint32(1)
            if PAIR_STEP==2 and j%2:continue
            bits=m & (bit*np.uint32(31))
            move=(bits==bit*np.uint32(11))
            keep=((bits&(bit*np.uint32(15)))==bit*np.uint32(13)) & (bit!=1)
            if PAIR_STEP in (1,2):
                which=np.where(move,-(j+1),np.where(keep,j+1,0))
                eligible=np.where(eligible!=0,eligible,which)
            else:
                if PAIR_STEP in (4,6):
                    move=(bits&(bit*np.uint32(15)))==bit*np.uint32(11)
                if PAIR_STEP in (5,6):
                    move&=eligible==0
                eligible|=move.astype(np.int32)<<j
        bound=2*r+1 if PAIR_STEP in (1,2) else 1<<r
        key=gap[ids]*bound+eligible+(r if PAIR_STEP in (1,2) else 0)
        groups,ix=np.unique(key,return_inverse=True)
        gap[ids]=ix
        if profiles is None:continue
        prev=groups//bound
        e=groups%bound-(r if PAIR_STEP in (1,2) else 0)
        A=orders[r][prev]
        C=profiles[r][prev]
        for j in range(1,r):
            sel=np.flatnonzero(abs(e)==j if PAIR_STEP in (1,2) else e&(1<<(j-1)))
            same=np.array([p[j]==p[j-1] for p in families[r]],bool)
            delta=np.where((e[sel]<0)|(PAIR_STEP>=3),PAIR_COST,-PAIR_CREDIT)
            C[sel]+=delta[:,None]*same[A[sel]]
        perm=1+np.argsort(C[:,1:],axis=1,kind="stable")
        A[:,1:]=np.take_along_axis(A,perm,axis=1)
        C[:,1:]=np.take_along_axis(C,perm,axis=1)
        I=np.empty_like(A)
        np.put_along_axis(I,A,np.broadcast_to(np.arange(A.shape[1]),A.shape),axis=1)
        orders[r],inverse[r],profiles[r]=A,I,C



def conditioned(w, budget, src=17):
    old, freq, trained = partition_training(src)
    masks = smooth_masks(w)
    runs = run_counts(masks)
    gap = gap_bits(masks, runs, w)
    overlap = OVERLAP
    left_width = w // 2 + overlap // 2
    right_start = left_width - overlap
    right_width = w - right_start
    left = histogram(old % (1 << left_width), freq, minlength=1 << left_width)
    right = histogram(old >> (src - right_width), freq, minlength=1 << right_width)
    # Match the two partial marginals on the shared sites.
    left_overlap = total(left.reshape(1 << overlap, -1), 1)
    right_overlap = total(right.reshape(-1, 1 << overlap))
    overlap_mass = np.sqrt(left_overlap * right_overlap)
    middle = (masks >> right_start) % (1 << overlap)
    score = left[masks % (1 << left_width)] * right[masks >> right_start]
    score /= np.maximum(overlap_mass[middle], 1e-75)

    # Correct the product at the other join of the cyclic mask. The two
    # ends were marginalized separately above, despite being close.
    def ends(m,width):
        return (m & 255) + ((m >> (width - 8)) << 8)
    pair = histogram(ends(old,src),freq,minlength=65536).reshape(256,256)
    independent = np.outer(total(pair, 1), total(pair))
    factor = np.maximum(pair/np.maximum(independent,1e-75),1e-32)
    score *= factor.ravel()[ends(masks,w)]
    families = []
    orders = []
    inverse = []
    profiles = []
    exp_table = tilts()
    for r in range(int(runs.max()) + 1):
        if r < len(trained):
            ps = partitions(r)
            empirical = trained[r]
            global_w = total(empirical)
        else:
            d = {}
            # Equal weights straddle this cutoff. Break ties by the existing
            # family index, including when several extensions are identical.
            for i in np.argsort(-global_w, kind="stable")[:350]:
                p = ps[i]
                for k, v in enumerate(p):
                    for j in (r, v):
                        sub = canon(p[:k] + (j,) + p[k:])
                        d[sub] = d.get(sub, 0.0) + global_w[i] / (2 * (r - 1))
            d.setdefault(tuple(range(1, r + 1)), 1e-30)
            ps = list(d)
            global_w = np.array(list(d.values()))
            empirical = global_w[None, :]
        global_w = np.maximum(global_w, 1e-75)
        families.append(ps)
        num = len(ps)
        sing = ps.index(tuple(range(1, r + 1)))
        # A singleton block cannot lose its only run. Favor partitions
        # with more blocks at fixed run count before sorting the proposals.
        blocks = np.array([max(p, default=0) for p in ps])
        tilt = exp_table[500 + 37 * (2 * blocks - r)]
        if r>=2:
            close=np.array([int(p[0]==p[-1]) for p in ps])
            pairs=np.array([sum(a==b for a,b in zip(p,p[1:])) for p in ps])
            tilt *= exp_table[500 - 40 * close + 20 * pairs]
        order = np.empty(empirical.shape, np.int32)
        cost = np.empty(empirical.shape)
        # Extrapolate unseen gap classes using a local odds factor, shrunk
        # toward the marginal distribution from the training width.
        same = np.array([[p[j] == p[j + 1] for p in ps] for j in range(r - 1)], bool)
        if r >= 2 and len(empirical) > 1:
            g = np.arange(len(empirical))
            tight = np.array([total(empirical[(g >> j) & 1 != 0]) for j in range(r - 1)])
            # Conditional probability of a one-site gap given whether its ends agree.
            prob = np.empty((r - 1, 2))
            for j in range(r - 1):
                for eq in (0, 1):
                    keep = same[j] == eq
                    prob[j, eq] = np.clip(total(tight[j, keep]) / total(global_w[keep]), 0.04, 0.96)
        width = 1 << max(0, r - 1)
        pooled = (
            total(empirical.reshape(-1, width, num)) if len(empirical) >= width else empirical
        )
        for group, data in enumerate(empirical):
            model = global_w.copy()
            if r >= 2 and len(empirical) > 1:
                for j in range(r - 1):
                    t = prob[j, same[j].astype(int)]
                    model *= t if (group >> j) & 1 else 1 - t
            model /= total(model)
            broad = pooled[group % width]
            if total(broad) > 0:
                model = 0.60 * (broad / total(broad)) + 0.40 * model
            if total(data) > 0:
                model = 0.96 * (data / total(data)) + 0.040000000000000036 * model
            if r >= 2 and len(empirical) > 1:
                bits = np.array([(group>>j)&1 for j in range(r-1)], np.int32)
                model *= exp_table[500 + 9 * (bits @ same)]
            model *= tilt
            model /= total(model)
            o = np.argsort(-model, kind="stable")
            order[group] = np.r_[sing, o[o != sing]]
            cost[group] = -log_score(np.maximum(model[order[group]], 1e-75))
        inv = np.empty_like(order)
        np.put_along_axis(inv, order, np.broadcast_to(np.arange(num), order.shape), axis=1)
        orders.append(order)
        inverse.append(inv)
        profiles.append(cost)
    select_pairs(masks, runs, gap, families, orders, inverse, profiles)
    # At a fixed threshold, collect the per-mask numbers of admitted partitions.
    # Evaluate by shape class, with per-position mask scores sorted only once.
    # Either endpoint of a double run can be forgotten without dropping
    # a block. Spend fewer slots on masks that have this flexibility.
    doubles = np.bitwise_count(masks & (masks >> 1))
    ls = log_score(np.maximum(score, 1e-75))
    ls -= RUN_COST * runs.astype(np.float64)
    ls -= DOUBLE_COST * doubles.astype(np.float64)
    groups = []
    for r, cost in enumerate(profiles):
        cost = cost*1.04
        rows = np.flatnonzero(runs == r)
        sorted_rows = rows[np.argsort(gap[rows], kind="stable")]
        for ix in np.split(sorted_rows, np.flatnonzero(np.diff(gap[sorted_rows])) + 1):
            if len(ix):
                groups.append((ix, ls[ix], cost[gap[ix[0]], 1:]))

    def sizes(cut):
        out = np.ones(len(masks), np.int32)
        for ix, score, prof in groups:
            out[ix] += np.searchsorted(prof, cut + score)
        return out

    # Offline proposal parameter. The graph and all weights are still audited below.
    lo = float.fromhex("0x1.a86ab04b40000p+4")
    if int(gap.max())>=65536: raise ValueError("gap limit")
    rows = sizes(lo)
    if int(rows.sum())>budget:
        raise ValueError("catalogue too large")
    return masks, runs, gap.astype(np.uint16), rows, families, orders, inverse


class MaskIndex:
    """Rank compact halves of a mask before indexing the row table."""

    def __init__(self, masks, w):
        self.k = w // 2
        self.low = (1 << self.k) - 1

        def ranks(bits, length, stride):
            rank = np.zeros(length, np.int32)
            rank[bits] = 1
            count = int(rank.sum())
            np.cumsum(rank, out=rank)
            return (rank - 1) * stride, count

        self.low_rank, a = ranks(masks & self.low, self.low + 1, 1)
        self.high_rank, b = ranks(masks >> self.k, 1 << (w - self.k), a)
        self.index = np.zeros(a * b, np.int32)
        for i in range(0, len(masks), 65536):
            j = min(i + 65536, len(masks))
            self.index[self.slot(masks[i:j])] = np.arange(i, j, dtype=np.int32)

    def slot(self, m):
        return self.low_rank[m & self.low] + self.high_rank[m >> self.k]

    def __getitem__(self, m):
        return self.index[self.slot(m)]


# SPDX-License-Identifier: Apache-2.0
class Blocks:
    SIZE = 1 << 20

    def __init__(self,a):
        self.data = tuple(a[i:i+self.SIZE].copy() for i in range(0,len(a),self.SIZE))
        self.n = len(a)
        self.dtype = a.dtype

    def __getitem__(self,k):
        n = self.SIZE
        if isinstance(k,slice):
            a,b,st = k.indices(self.n)
            if st != 1:
                raise ValueError("stride")
            if b <= a:
                return np.empty(0,self.dtype)
            i,j = a//n,(b-1)//n
            if i == j:
                return self.data[i][a-i*n:b-i*n]
            return np.concatenate(self.data[i:j+1])[a-i*n:b-i*n]
        if not len(k):
            return np.empty(0,self.dtype)
        lo,hi = int(k.min()),int(k.max())
        if not 0 <= lo <= hi < self.n:
            raise ValueError("block range")
        i,j = lo//n,hi//n
        if i == j:
            return self.data[i][k-i*n]
        a = np.empty(k.shape,self.dtype)
        for t in np.unique(k//n) if j-i>4 else range(i,j+1):
            v = np.flatnonzero((k>=t*n)&(k<(t+1)*n))
            a[v] = self.data[t][k[v]-t*n]
        return a


class PackedVacancies:
    """Store groups of 64 destinations as signed offsets plus literal exceptions."""
    B = 64
    SPECIAL = -64

    def __init__(self, a):
        n = len(a)
        b = self.B
        g = (n+b-1)//b
        store = np.empty(2*g,np.int32)
        self.center = store[:g]
        self.start = store[g:2*g]
        self.code = np.empty(n,np.int8)
        # All arrays are disjoint. Stop if the exception count
        # would exceed the preallocated room.
        data = np.empty(n+b if n<3000000 else n*13//100+b,np.int32)
        total = 0
        for pos in range(0,n,b*8192):
            part = a[pos:pos+b*8192]
            pad = np.pad(part,(0,(-len(part))%b),mode='edge').reshape(-1,b)
            idx = slice(pos//b,pos//b+len(pad))
            med = np.partition(pad,b//2,axis=1)[:,b//2]
            med = med - np.int32(32)
            self.center[idx] = med
            diff = pad - med[:,None]
            absent = (pad == 0)
            exc = ((diff <= self.SPECIAL) | (diff > 127)) & ~absent
            diff[absent] = self.SPECIAL
            which = np.flatnonzero(exc)
            counts = np.sum(exc,axis=1,dtype=np.int32)
            base = np.cumsum(counts,dtype=np.int32)-counts
            self.start[idx] = total+base
            diff.ravel()[which] = np.arange(len(which))-base[which//b]-128
            if total+len(which)>len(data):
                raise ValueError("exception storage")
            data[total:total+len(which)] = pad.ravel()[which]
            self.code[pos:pos+len(part)] = diff.ravel()[:len(part)]
            total += len(which)
        self.values = data[:total]
        self.code = Blocks(self.code)
        print("packed",n,"external",total,flush=True,file=sys.stderr)

    def decode(self, ids):
        block = ids // self.B
        code = self.code[ids].astype(np.int32)
        v = self.center[block] + code
        v[code == self.SPECIAL] = 0
        t = np.flatnonzero(code < self.SPECIAL)
        v[t] = self.values[self.start[block[t]]+(code[t]+128)]
        return v

    # These two fast routines are used only for the numerical proposal.
    def prepare(self, sl):
        b = self.B
        u,v = sl.start,sl.stop
        first = u//b
        last = v//b
        if u%b or v%b:
            return self.decode(np.arange(u,v,dtype=np.int32))
        a = self.code[sl].reshape(-1,b)
        which = np.flatnonzero(a < self.SPECIAL).astype(np.uint16)
        begin = int(self.start[first])
        zero = np.flatnonzero(a == self.SPECIAL).astype(np.uint16)
        return (a,self.center[first:last,None],which,self.values[begin:begin+len(which)],zero)

    def fast(self, spec):
        if not isinstance(spec,tuple):
            return spec
        code,mid,exceptions,values,zero = spec
        a = np.add(mid,code,dtype=np.int32).ravel()
        a[zero] = 0
        a[exceptions] = values
        return a


class PairGraph:
    """The logical matrix has two rows of signed int32 IDs."""
    def __init__(self,vacant,occupied):
        self.e = vacant
        self.d = occupied
        self.shape = (2,len(occupied))
        self.dtype = occupied.dtype
        self.storage = (self.d,*self.e.code.data,self.e.center,self.e.start,self.e.values)

    def setflags(self,write):
        for x in self.storage:
            x.setflags(write=write)

    def __getitem__(self,key):
        row,ids = key
        if row == 1:
            return self.d[ids]
        if row != 0:
            raise IndexError("choice")
        if isinstance(ids,slice):
            ids = np.arange(*ids.indices(self.shape[1]),dtype=np.int32)
        return self.e.decode(ids)


def graph_digest(s):
    h = hashlib.sha256()
    for i in range(0,s.shape[1],262144):
        h.update(memoryview(s[0,i:i+262144]).cast("B"))
    h.update(memoryview(s.d).cast("B"))
    print("graph",h.hexdigest(),file=sys.stderr,flush=True)



def make_graph(cat, w, existing=None, value=None, require_exact=False):
    masks, runs, gap, size, families, orders, inverse = cat
    dicts = [{p: i for i, p in enumerate(ps)} for ps in families]
    n = int(size.sum())
    if n >= 2**31:
        raise ValueError("ID overflow")
    if require_exact:
        offsets = np.empty_like(size)
        local = np.empty_like(size)
    else:
        mem = np.empty((3,len(masks)),np.int32)
        mem[0] = masks
        masks = mem[0].view(np.uint32)
        offsets,local = mem[1],mem[2]
    offsets[0] = 0
    np.cumsum(size[:-1], out=offsets[1:])
    index = MaskIndex(masks, w)
    s = np.zeros((2,n),np.int32) if require_exact else None
    codes = []
    ptr = 0
    for r, ps in enumerate(families):
        rows = np.flatnonzero(runs == r)
        cp = np.array([sum(v << (4 * j) for j, v in enumerate(p)) for p in ps], np.uint64)
        sorted_rows = rows[np.argsort(gap[rows], kind="stable")]
        for ix in np.split(sorted_rows, np.flatnonzero(np.diff(gap[sorted_rows])) + 1):
            if not len(ix):
                continue
            g = gap[ix[0]]
            order = orders[r][g, : size[ix].max()]
            local[ix] = ptr - offsets[ix]
            ptr += len(order)
            codes.append(cp[order])
    duplicates={}
    def doubled(dr,cut):
        if (dr,cut) not in duplicates:
            duplicates[dr,cut]=np.array([dicts[dr+1].get(p[:cut+1]+p[cut:],-1)
                                             for p in families[dr]],np.int32)
        return duplicates[dr,cut]
    for q in (0, 1):
        output = s[q] if require_exact else np.zeros(n,np.int32)
        for r in range(1, len(families)):
            rows = np.flatnonzero(runs == r)
            m = masks[rows]
            sig = (m & 7) | ((m >> (w - 2)) << 3)
            for cls in np.unique(sig):
                group = rows[sig == cls]
                group = group[np.argsort(size[group], kind="stable")]
                # Only compute transition templates used in some source mask.
                used = np.zeros(len(families[r]), bool)
                limits = np.zeros(len(orders[r]), np.int32)
                np.maximum.at(limits, gap[group], size[group])
                for g in np.flatnonzero(limits):
                    used[orders[r][g, : limits[g]]] = True
                use = np.flatnonzero(used)
                words = transitions(int(masks[group[0]]), w, [families[r][j] for j in use], q)
                dr = next((len(p) for p in words if p is not None), 0)
                if not dr:
                    continue
                valid = np.zeros(len(used), bool)
                valid[use] = [p is not None for p in words]
                acts = []
                joinable=np.array([sum(int(z==y)<<j for j,(z,y) in enumerate(zip(p,p[1:]))) for p in families[dr]],np.uint32)
                for cut, rank in options(words, dicts, dr):
                    rr = np.full(len(used), -1, np.int32)
                    rr[use] = np.where(rank < 2**30, rank, -1)
                    acts.append((cut, rr))
                a = 0
                for b in np.searchsorted(size[group], 2 ** np.arange(18), side="right"):
                    ixgroup = group[a:b]
                    a = b
                    if not len(ixgroup):
                        continue
                    span = int(size[ixgroup[-1]])
                    col = np.arange(span, dtype=np.int32)
                    chunk = max(1, 49152 // span)
                    for i in range(0, len(ixgroup), chunk):
                        ix = ixgroup[i : i + chunk]
                        active = col < size[ix, None]
                        dm = dest_masks(masks[ix], w, q)
                        base = index[dm]
                        src = orders[r][gap[ix], :span]

                        def candidate(target, rank, runs_out):
                            loc = inverse[runs_out][gap[target, None], rank]
                            return offsets[target, None] + loc, (rank >= 0) & (
                                loc < size[target, None]
                            )

                        exact = acts[0][1][src]
                        dest, fit = candidate(base, exact, dr)
                        dest = np.where(fit, dest, 0)
                        missing = (~fit) & active & valid[src]
                        ids = offsets[ix, None] + col
                        if require_exact and missing.any():
                            raise ValueError("missing exact template in full catalogue")
                        if missing.any():
                            miss_rows, miss_columns = np.nonzero(missing)
                            source = src[miss_rows, miss_columns]
                            masks_missing = dm[miss_rows]
                            base_missing = base[miss_rows]
                            exact_missing = exact[miss_rows, miss_columns]
                            unresolved = np.ones(len(miss_rows), dtype=bool)
                            winner_values = None
                            winners = offsets[base_missing].copy()
                            if value is not None:
                                winner_values = value[winners]

                            def offer(take, mask, rank, runs_out):
                                ix = np.flatnonzero(take & unresolved & (rank >= 0))
                                if not len(ix):
                                    return
                                target = index[mask[ix]]
                                loc = inverse[runs_out][gap[target],rank[ix]]
                                ok = loc < size[target]
                                ids = ix[ok]
                                cand = offsets[target[ok]]+loc[ok]
                                if value is not None:
                                    cost = value[cand]
                                    better = cost>winner_values[ids]
                                    ids = ids[better]
                                    cand = cand[better]
                                    winner_values[ids]=cost[better]
                                else:
                                    unresolved[ids]=False
                                winners[ids]=cand

                            # In the second graph consider dropping one endpoint
                            # on each of two distinct double runs. The retained
                            # endpoints keep their labels, in their original order.
                            if value is not None and dr >= 2:
                                doubles = masks_missing & (masks_missing >> 1)
                                sel = np.flatnonzero((doubles & (doubles - np.uint32(1))) != 0)
                                if len(sel):
                                    pairmask = masks_missing[sel]
                                    runbits = doubles[sel]
                                    while np.any(runbits):
                                        first = runbits & -runbits
                                        runbits ^= first
                                        rest = runbits.copy()
                                        while np.any(rest):
                                            second = rest & -rest
                                            rest ^= second
                                            js = np.flatnonzero(second)
                                            indices = sel[js]
                                            ranks2 = exact_missing[indices]
                                            for da in (first[js], first[js] << 1):
                                                for db in (second[js], second[js] << 1):
                                                    alt = pairmask[js] & ~(da | db)
                                                    target2 = index[alt]
                                                    loc2 = inverse[dr][gap[target2], ranks2]
                                                    ok2 = (ranks2 >= 0) & (loc2 < size[target2])
                                                    rows2 = indices[ok2]
                                                    cand2 = offsets[target2[ok2]] + loc2[ok2]
                                                    values2 = value[cand2]
                                                    better2 = values2 > winner_values[rows2]
                                                    wins2 = rows2[better2]
                                                    winner_values[wins2] = values2[better2]
                                                    winners[wins2] = cand2[better2]
                            st = masks_missing & ~(masks_missing << 1)
                            for _ in range(dr):
                                if value is None and not unresolved.any():
                                    break
                                bit = st & -st
                                st &= st - np.uint32(1)
                                dbl = (masks_missing & (bit << 1)) != 0
                                if not dbl.any(): continue
                                # Only double runs keep the same gap-class dimension.
                                for drop in (bit, bit << 1):
                                    offer(dbl, masks_missing & ~drop, exact_missing, dr)
                            st = masks_missing & ~(masks_missing << 1)
                            for cut, rank in acts[1:]:
                                if value is None and not unresolved.any():
                                    break
                                if cut < 0:
                                    offer(True, masks_missing, rank[source], dr)
                                else:
                                    bit = st & -st
                                    st &= st - np.uint32(1)
                                    offer(True, masks_missing & ~(bit | (bit<<1)), rank[source], dr-1)
                            if dr>=2 and EXTRA:
                                priority=np.zeros(len(winners),bool)
                                # If the two run labels agree, the site in the intervening
                                # gap can represent the same connection at both future ports.
                                jmask = np.where(exact_missing<0,0,joinable[exact_missing])
                                st = masks_missing & ~(masks_missing << 1)
                                joint=masks_missing.copy()
                                for cut in range(dr-1):
                                    first=st & -st
                                    st &= st - np.uint32(1)
                                    ends=np.where(masks_missing & (first<<1),first<<1,first)
                                    mid=ends<<1
                                    following=mid<<1
                                    possible=((jmask>>cut)&1!=0)&((st&following)!=0)
                                    if not possible.any():continue
                                    lo=ends!=first
                                    hi=(masks_missing&(following<<1))!=0
                                    def route(m,op,rank,dim,complete=False):
                                        if not complete and value is None:
                                            return
                                        ok=possible&op&((m&3)!=3)
                                        locs = np.flatnonzero(ok)
                                        if not len(locs):
                                            return
                                        ix = index[m[locs]]
                                        ranks = rank[locs]
                                        pos = inverse[dim][gap[ix], ranks]
                                        accept = (ranks>=0)&(pos<size[ix])
                                        if not accept.any():
                                            return
                                        locs = locs[accept]
                                        ids2 = (offsets[ix]+pos)[accept]
                                        if value is None:
                                            winners[locs] = ids2
                                        else:
                                            val = value[ids2]
                                            best = val>winner_values[locs]
                                            if complete:
                                                best |= ~priority[locs]
                                                priority[locs]=True
                                            else:
                                                best &= ~priority[locs]
                                            winners[locs[best]] = ids2[best]
                                            winner_values[locs[best]] = val[best]
                                    if MULTI&1:
                                        movable=possible&~hi&((joint&(ends>>1))!=0)
                                        joint=np.where(movable,(joint|mid)&~ends,joint)
                                    if MULTI&2 and dr+1<len(families) and np.any(possible&lo&hi):
                                        dup=doubled(dr,cut)[exact_missing]
                                        route((masks_missing|mid)&~(ends|following),lo&hi,dup,dr+1,True)
                                    shortened=acts[1+cut][1][source]
                                    if EXTRA&1:
                                        route((masks_missing|mid)&~ends,~lo&~hi,shortened,dr-1)
                                        route((masks_missing|mid)&~following,~lo&~hi,shortened,dr-1)
                                    if EXTRA&2:
                                        route((masks_missing|mid)&~ends,lo&~hi,exact_missing,dr,True)
                                        route((masks_missing|mid)&~following,~lo&hi,exact_missing,dr,True)
                                    if EXTRA&4:
                                        route((masks_missing|mid)&~(ends|following),lo^hi,exact_missing,dr)
                                        route((masks_missing|mid)&~(ends|following),~lo&~hi,shortened,dr-1)
                                if MULTI&1 and np.any(joint!=masks_missing):
                                    possible=joint!=masks_missing
                                    route(joint,possible,exact_missing,dr,True)
                            if dr>=2:
                                ab=(masks_missing&5)==5
                                ab&=(exact_missing>=0)&((joinable[exact_missing]&1)!=0)
                                hi=(masks_missing&8)!=0
                                for test,rank2,dim,mask in (
                                    (ab&~hi,acts[1][1][source],dr-1,(masks_missing|2)&~np.uint32(1)),
                                    (ab&hi,exact_missing,dr,(masks_missing|2)&~np.uint32(5))):
                                    ids2=np.flatnonzero(test&(rank2>=0))
                                    if not len(ids2):continue
                                    base2=index[mask[ids2]]
                                    pos2=inverse[dim][gap[base2],rank2[ids2]]
                                    fit2=pos2<size[base2]
                                    winners[ids2[fit2]]=(offsets[base2]+pos2)[fit2]
                            dest[miss_rows, miss_columns] = winners
                        output[ids[active]] = dest[active]
        if not require_exact:
            if q==0:
                vacant=PackedVacancies(output)
                del output
            else:
                s=PairGraph(vacant,output)
    cuts = np.append(offsets[np.searchsorted(masks, [1 << j for j in range(w)])], n)
    return (
        (masks, offsets, local, np.concatenate(codes)),
        s,
        int(offsets[index[1 << (w - 1)]]),
        cuts,
    )


# SPDX-License-Identifier: Apache-2.0
# Proposal arithmetic only. Occupation reads may refer to weights already
# updated on this sweep. The checker uses only the completed positive vector.
# Positive binary32 multipliers from the calibrated proposal. Sweeps
# 0..52 use FIRST, 53..57 use LATE and 58 onward use feedback.
FIRST = 1045009190
LATE = (
    1045007118, 1045005220, 1045003500, 1045001946, 1045000543,
)


def iterate(s, seed, cuts, iters, tail, initial=None):
    n=s.shape[1]
    if initial is None:
        x=np.ones(n,np.float32)
    else:
        x=initial
        require_vector = x.shape==(n,) and x.dtype==np.float32
        if not require_vector:
            raise ValueError("invalid warm vector")
        ranks=x.view(np.uint16)[:n]
        for j in range(n,0,-65536):
            sl=slice(max(j-65536,0),j)
            data=ranks[sl].astype(np.uint32)
            x[sl]=((data<<13)+(84<<23)).view(np.float32)
    x[0]=0
    schedule = np.array([FIRST]*53 + list(LATE), np.uint32).view(np.float32)
    groups=[]
    for a,b in pairwise(cuts):
        i=int(a)
        while i<b:
            j=min((i//65536+1)*65536,int(b))
            sl=slice(i,j)
            groups.append((sl,s.e.prepare(sl)))
            i=j
    first = np.empty(65536,np.float32)
    second = np.empty_like(first)
    for k in range(iters):
        previous = float(x[seed])
        if initial is None or k<58:
            v = schedule[k]
        else:
            v = np.float32(dynamic)
        for sl,part in groups:
            count = sl.stop-sl.start
            d,y = first[:count],second[:count]
            x.take(s[1,sl],out=d,mode="clip")
            d *= v
            x.take(s.e.fast(part),out=y,mode="clip")
            np.add(d,y,out=x[sl])
        if initial is not None:
            current = float(x[seed])
            dynamic = float(v) * (0.25 + 0.75 * previous / current)
            if k % 10 == 9 or k >= iters - 8:
                print("step",k,"rate",1/dynamic,"seed",current,flush=True,file=sys.stderr)
        if k%16==15 or k==iters-1:
            _,e=math.frexp(float(x[seed]))
            x*=math.ldexp(1.,-e)
    return x



def propose_graph(w, budget, src, warm_steps):
    cat = conditioned(w, budget, src)
    table, s, seed, cuts = make_graph(cat, w)
    if int(cat[3].max()) >= 65536:
        raise ValueError("catalogue row length")
    widths = cat[3].astype(np.uint16)
    rules = cat[4:6]
    tail = int(table[1][np.searchsorted(table[0], 3 << (w - 2))])
    del table, cat
    warm = iterate(s, seed, cuts, warm_steps, tail)
    del s
    initial = np.empty(len(warm),np.float32)
    ranks = initial.view(np.uint16)[:len(warm)]
    for i in range(0,len(warm),65536):
        v=warm[i:i+65536].view(np.uint32)
        ranks[i:i+65536]=((v.astype(np.int64)-(84<<23)+4096).clip(0,2**29-1)>>13)
    del warm,v
    def rebuild():
        masks = smooth_masks(w)
        runs = run_counts(masks)
        gap = gap_bits(masks,runs,w)
        select_pairs(masks,runs,gap,rules[0],None,None,None)
        inverse = []
        for order in rules[1]:
            inv = np.empty_like(order)
            np.put_along_axis(inv,order,np.broadcast_to(np.arange(order.shape[1]),order.shape),axis=1)
            inverse.append(inv)
        if int(gap.max())>=65536:
            raise ValueError("gap categories")
        return masks, runs, gap.astype(np.uint16), widths.astype(np.int32), *rules, inverse
    cat = rebuild()
    del widths, rebuild, rules
    table, s, seed, cuts = make_graph(cat, w, value=ranks)
    return table, s, seed, cuts, initial, tail


# Soundness-critical section. The final literal decoder, edges and seed define the graph.
def decode(table, ids, w):
    """Soundness-critical. The literal word of an ID: one 4-bit label per run of its contact mask."""
    masks, offset, local, code = table
    idx = np.searchsorted(offset, ids, side="right") - 1
    m = masks[idx]
    labels = code[local[idx] + ids]
    positions = np.arange(w, dtype=np.uint32)[:, None]
    starts = m & ~(m << 1)
    prefixes = (np.uint32(2) << positions) - 1
    numbers = np.maximum(1, np.bitwise_count(starts & prefixes))
    shifts = (numbers - 1) * 4
    occupied = (m >> positions) & 1
    return (((labels >> shifts) & 15) * occupied).astype(np.uint8)


def check_ids(s, n, seed):
    """Soundness-critical. Validate the two deterministic choices and the absorbing sink."""
    if (
        not 2 <= n < 2**31
        or s.shape != (2, n)
        or s.dtype.kind not in "iu"
        or not 0 < seed < n
        or s[0, :1][0]!=0 or s[1, 0]!=0
    ):
        raise ValueError("invalid successor IDs, seed or sink")


def validate_table(table, s, seed, w):
    """Soundness-critical. Bounds for every table lookup of decode; seed and sink words."""
    masks, base, delta, codes = table
    n = s.shape[1]
    check_ids(s, n, seed)
    if not 3 <= w <= 28 or masks.dtype != np.uint32 or codes.dtype != np.uint64:
        raise ValueError("encoding range")
    if (
        masks.ndim != 1
        or codes.ndim != 1
        or base.dtype != np.int32
        or delta.dtype != np.int32
        or base.shape != masks.shape
        or delta.shape != base.shape
        or base[0] != 0
        or np.any(base[1:] <= base[:-1])
        or base[-1] >= n
    ):
        raise ValueError("invalid label offsets")
    low = base.astype(np.int64) + delta
    last = np.append(base[1:], n).astype(np.int64) - 1 + delta
    if low.min() < 0 or last.max() >= len(codes):
        raise ValueError("label offset outside code table")
    initial = decode(table, np.array([0, seed]), w)
    if initial[:, 0].any() or initial[:-1, 1].any() or not initial[-1, 1]:
        raise ValueError("seed or sink")


def audit(table, s, seed, w):
    """Check all transitions using run starts and a literal map of destination labels."""
    validate_table(table, s, seed, w)
    masks, base, delta, codes = table
    if w > 28 or np.any(masks >> w) or np.any(masks[1:] == 0) or masks[0]:
        raise ValueError("support outside the window")
    # Each code must have contiguous nonzero nibbles, from the low end.
    # Reserve label 15 for a newly joined block, and zero for absence.
    count = np.zeros(len(codes), np.uint8)
    present = np.zeros(len(codes), np.uint16)
    last = np.zeros(len(codes), np.uint8)
    for k in range(16):
        lab = ((codes >> (4 * k)) & 15).astype(np.uint8)
        if np.any((lab != 0) & ((count != k) | (lab == 15))):
            raise ValueError("invalid label word")
        present |= np.uint16(1) << lab.astype(np.uint16)
        count += lab != 0
        last = np.where(lab != 0, lab, last)
    present &= np.uint16(0xFFFE)
    newest = np.uint32(1 << (w - 1))

    def lookup(ids):
        lo = max(0, int(np.searchsorted(base, ids.min(), side="right"))-1)
        hi = int(np.searchsorted(base, ids.max(), side="right"))
        idx = np.searchsorted(base[lo:hi], ids, side="right") + (lo-1)
        return masks[idx], delta[idx] + ids

    checked = 0
    for i in range(1, s.shape[1], 16384):
        sl = slice(i, min(i + 16384, s.shape[1]))
        ids = np.arange(sl.start, sl.stop, dtype=np.int32)
        m, k = lookup(ids)
        starts = m & ~(m << 1)
        if np.any(np.bitwise_count(starts) != count[k]):
            raise ValueError("wrong number of labels")
        tags = codes[k]
        required = present[k].astype(np.uint32)
        # When either position 0 or 1 is present its run is the first.
        first_bit = np.uint32(1) << (tags & 15).astype(np.uint32)
        last_bit = np.uint32(1) << last[k].astype(np.uint32)
        join = np.where((m & 3) != 0, first_bit, np.uint32(0)) | np.where(
            (m & newest) != 0, last_bit, np.uint32(0)
        )
        for q in (0, 1):
            dest = s[q, sl]
            if dest.dtype!=np.int32 or dest.shape!=ids.shape or dest.min()<0 or dest.max()>=s.shape[1]:
                raise ValueError("invalid successor")
            dm, dk = lookup(dest)
            exact = (m >> 1) | (newest if q else np.uint32(0))
            added = dm & ~exact
            if np.any(added):
                # A virtual contact may replace two equal parent promises.
                # It must lie strictly inside, with both supports in the
                # original shifted word, before any discards.
                ii = np.flatnonzero(added)
                missing = added[ii]
                support = exact[ii]
                if np.any(missing & ~((support << 1) & (support >> 1))):
                    raise ValueError("unsupported contact")
                def owner(site):
                    # Position j has parent at source position j+1.
                    r = np.bitwise_count(starts[ii] & ((site << 2)-np.uint32(1)))
                    shift = (4 * (np.maximum(r,1)-1)).astype(np.uint64)
                    v = ((tags[ii] >> shift) & 15).astype(np.uint32)
                    if q:
                        v[(site == newest) | (((join[ii] >> v) & 1) != 0)] = 15
                    return v
                while np.any(missing):
                    b = missing & -missing
                    missing ^= b
                    if np.any((b!=0) & (owner(b >> 1) != owner(b << 1))):
                        raise ValueError("different supporting parents")
            need = (required & ~join) | np.uint32(1 << 15) if q else required
            # An added contact has the same parent on its two sides.
            # The first-site lookup at a gap reads its left neighbour.
            unprocessed = dm & ~(dm << 1)
            dest_labels = codes[dk]
            parent = np.zeros(len(m), np.uint64)
            seen = np.zeros(len(m), np.uint32)
            for _ in range((w + 1) // 2):
                if not unprocessed.any():
                    break
                bit = unprocessed & -unprocessed
                unprocessed ^= bit
                # A destination site j < w-1 comes from source site j+1.
                # At the newest site the label will be overwritten by 15.
                r = np.bitwise_count(starts & ((bit << 2) - np.uint32(1)))
                shift = (4 * (np.maximum(r, 1) - 1)).astype(np.uint64)
                p = ((tags >> shift) & 15).astype(np.uint32)
                if q:
                    touched = ((join >> p) & 1) != 0
                    p[(bit == newest) | touched] = 15
                p[bit == 0] = 0
                d = (dest_labels & 15) * 4
                prev = (parent >> d) & 15
                if np.any((prev != 0) & (prev != p)):
                    raise ValueError("invented connection")
                parent |= p.astype(np.uint64) << d
                seen |= np.uint32(1) << p
                dest_labels >>= 4
            if np.any(unprocessed) or np.any((dest != 0) & ((seen & need) != need)):
                raise ValueError("lost a block")
            checked += len(dest)
    if checked != 2 * (s.shape[1] - 1):
        raise ValueError("incomplete audit")
    return checked


def dyadic_parts(bits):
    """Return exact mantissa and exponent+150, including subnormal values."""
    raw = (bits >> np.uint32(23)) & np.uint32(255)
    mantissa = (bits & np.uint32((1 << 23) - 1)).astype(np.uint64) + np.where(
        raw != 0, np.uint64(1 << 23), np.uint64(0)
    )
    return mantissa, np.maximum(raw, 1).astype(np.int16)


def lower_term(bits, ids, factor, parent_exponent, shift):
    """A uint64 lower bound on factor*x[ids] in a row's dyadic unit.

    Positive shifts may be reduced to prevent overflow. Negative shifts
    are exact floor division by a power of two. All intermediates are bounded.
    """
    mantissa, exponent = dyadic_parts(bits[ids])
    term = np.uint64(factor) * mantissa
    delta = exponent - parent_exponent + shift
    # Fast lower bound for the fixed 23- and 21-bit multipliers.
    # Limit positive shifts so even the largest 24-bit term fits.
    limit = 64 - 24 - factor.bit_length()
    if limit >= 0:
        left = term << np.clip(delta,0,limit).astype(np.uint64)
        if delta.min() < 0:
            neg = delta < 0
            left[neg] = term[neg] >> np.minimum(-delta[neg],63).astype(np.uint64)
            left[delta < -63] = 0
        return left
    raise ValueError("insufficient unsigned shift range")


def verify_dyadic(x, s, w, seed, rate, cuts):
    """Prove Q(1/rate)x >= x using exact integer lower bounds on every row."""
    p, q = rate.numerator, rate.denominator
    if not (p > 0 and q > 0):
        raise ValueError("nonpositive rate")
    shift = 63 - p.bit_length() - 24
    if (
        shift < 0
        or max(p, q) * ((1 << 24) - 1) >= 1 << 64
        or p * ((1 << 24) - 1) * (1 << shift) >= 1 << 63
    ):
        raise ValueError("integer arithmetic bounds")
    n = s.shape[1]
    if x.dtype != np.float32 or x.shape != (n,):
        raise ValueError("witness shape or type")
    bits = x.view(np.uint32)
    if bits[0] != 0 or bits[seed] == 0:
        raise ValueError("sink or seed weight")
    for i in range(0, n, 65536):
        b = bits[i : i + 65536]
        if np.any(b >> np.uint32(31)) or np.any(((b >> np.uint32(23)) & 255) == 255):
            raise ValueError("negative or nonfinite witness")
    if (
        cuts.shape != (w + 1,)
        or cuts.dtype.kind not in "iu"
        or cuts[0] != 1
        or cuts[-1] != n
        or np.any(cuts[1:] < cuts[:-1])
    ):
        raise ValueError("invalid vacant bands")
    long_rows = 0
    for a, b in pairwise(cuts):
        for i in range(a, b, 65536):
            sl = slice(i, min(i + 65536, b))
            empty = s[0, sl]
            if np.any(empty >= a):
                raise ValueError("vacant edge does not descend")
            mantissa, parent_exponent = dyadic_parts(bits[sl])
            rhs = (np.uint64(p) * mantissa) << np.uint64(shift)
            lower = lower_term(bits, s[1, sl], q, parent_exponent, shift)
            np.minimum(lower, rhs, out=lower)
            part = lower_term(bits, empty, p, parent_exponent, shift)
            lower += np.minimum(part, rhs - lower)
            short = lower == rhs
            if short.all():
                continue
            ids = i + np.flatnonzero(~short)
            parent_exponent = parent_exponent[~short]
            rhs = rhs[~short]
            lower = np.zeros(len(ids), np.uint64)
            long_rows += len(ids)
            for _ in range(w):
                part = lower_term(bits, s[1, ids], q, parent_exponent, shift)
                lower += np.minimum(part, rhs - lower)
                if (lower == rhs).all():
                    ids = np.empty(0,np.int32)
                    break
                ids = s[0, ids]
                if not ids.any():
                    break
            if ids.any():
                raise ValueError("vacant chain too long")
            if not (lower == rhs).all():
                raise ArithmeticError("exact dyadic row certificate failed")
    return long_rows, shift


def fingerprint(name, array):
    digest = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
    print(name, digest, file=sys.stderr, flush=True)


def compute():
    """Audit the graph and prove Q(1/rate)v >= v by exact integer bounds."""
    start = time.perf_counter()
    print("begin setup", WIDTH, BUDGET, TRAIN_WIDTH, WARM_STEPS, STEPS, flush=True, file=sys.stderr)
    table, s, seed, cuts, warm, tail = propose_graph(WIDTH, BUDGET, TRAIN_WIDTH, WARM_STEPS)
    for array in (*table, s, cuts):
        array.setflags(write=False)
    del array
    print(
        "live states",
        s.shape[1] - 1,
        "setup seconds",
        time.perf_counter() - start,
        file=sys.stderr,
        flush=True,
    )
    fingerprint("seed", np.array([seed],dtype=np.int64))
    for name, array in zip(("masks", "base", "delta", "codes", "cuts", "graph"), (*table, cuts, s)):
        if name=="graph": graph_digest(array)
        else: fingerprint(name, array)
    checked = audit(table, s, seed, WIDTH)
    del table, array
    print(
        "audited state/choice pairs",
        checked,
        "at seconds",
        time.perf_counter() - start,
        file=sys.stderr,
        flush=True,
    )
    x = iterate(s, seed, cuts, STEPS, tail, initial=warm)
    del warm
    x.setflags(write=False)
    candidate = LOWER
    long_rows, shift = verify_dyadic(x, s, WIDTH, seed, Fraction(candidate), cuts)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    print(
        "verified exact dyadic",
        candidate,
        "expanded rows",
        long_rows,
        "row normalization shift",
        shift,
        "seconds",
        time.perf_counter() - start,
        "peak RSS bytes",
        peak,
        file=sys.stderr,
        flush=True,
    )
    fingerprint("weights", x)
    return candidate


if __name__ == "__main__":
    # Voege and Guttmann (2003) prove the cited upper bound 5.9047.
    print(json.dumps({"interval": [compute(), "5.9047"]}))
