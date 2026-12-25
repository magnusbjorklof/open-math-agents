# SPDX-License-Identifier: Apache-2.0
# Adapted by magnusbjorklof from treybeathard-jpg #301450 and predecessors
# including rongou #296541. See README for the full contribution history.
# Standalone upper certificate with rounded strip reflector proposals.
import os

for name in (
  "OPENBLAS_NUM_THREADS",
  "MKL_NUM_THREADS",
  "OMP_NUM_THREADS",
  "VECLIB_MAXIMUM_THREADS",
):
  os.environ[name] = "1"

import json
import lzma
import sys
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import isqrt, comb
import numpy as np

def check(ok, msg="certificate condition failed"):
  if not ok:
    raise ArithmeticError(msg)

def log(*args):
  print(*args, file=sys.stderr, flush=True)

N = 12

def geometry():
  # Fundamental 2 x 6 rectangle starts at odd x. Encode bonds by
  # (first endpoint modulo periods, displacement), pointing right or up.
  def xy(i):
    return 1 + 2 * (i // N) + (i % 4) // 2, 2 * ((i % N) // 4) + i % 2

  def edge(p, q):
    if q < p:
      p, q = q, p
    x, y = p
    return x % 2, y % 6, q[0] - x, q[1] - y

  def pair(i, j):
    return edge(xy(i), xy(j))

  squares = []
  dimers = []
  for t in (0, 4, 8):
    squares.extend(
      pair(t + i, t + j)
      for i, j in [(0, 1), (2, 3), (0, 2), (1, 3), (2, 12), (3, 13)]
    )
    dimers.append(pair(t + 2, t + 13))

    def up(j):
      return (xy((t + 4 + j) % N)[0], (t // 4 + 1) * 2 + j % 2)

    squares.extend(edge(xy(t + i), up(i - 1)) for i in (1, 3))
    dimers.append(edge(xy(t + 3), up(0)))
  sites = [(x, y) for x in range(2) for y in range(6)]
  check(
    sorted(squares)
    == sorted((x, y, i, j) for x, y in sites for i, j in [(0, 1), (1, 0)])
  )
  check(
    sorted(dimers) == sorted((x, y, 1, 1 - 2 * x) for x, y in sites if y % 2 == 0)
  )
  check(
    sorted(
      ((x + d * i) % 2, (y + d * j) % 6) for x, y, i, j in dimers for d in (0, 1)
    )
    == sites
  )

  # Coordinates of oriented dimer endpoints, indexed in increasing
  # u for even dimers and increasing v for odd ones.
  def site(u, v, s):
    return (u + v + s, u - v + (s if (u + v) % 2 == 0 else 1 - s))

  for u in range(2):
    for v in range(2):
      for du, dv in [(0, 1), (0, -1)] if u == v else [(1, 0), (-1, 0)]:
        q = site(u + du, v + dv, int(du + dv < 0))
        for s in (0, 1):
          p = site(u, v, s)
          check(sum(abs(a - b) for a, b in zip(p, q)) == 1)
          # Generating reflections and glide.
          x, y = p
          check(site(-u, v, s ^ (u == v)) == (1 - y, 1 - x))
          check(site(u, -v, s ^ (u != v)) == (y, x))
          check(site(1 + v, u, s) == (x + 1, 2 - y))

# Decode reduced isometry proposals via pivoted Householder reflectors.
def rows(d):
  for i, cut in enumerate(d):
    for k, m in sorted(d[(i + 1) % 12].items()):
      yield i, k, [(j, l) for j, l in sorted(cut.items()) if abs(j - k) == 1], m

def decode_planes(buf, n):
  planes = np.frombuffer(buf, np.uint8).reshape(-1, (n + 7) // 8)
  bits = np.unpackbits(planes, axis=1)[:, :n]
  z = (1 << np.arange(len(bits), dtype=np.int64)) @ bits.astype(np.int64)
  return (z >> 1) ^ -(z & 1)

def decode(blob):
  head, raw = lzma.decompress(un93(blob)).split(b"\n", 1)
  d = [dict(row) for row in json.loads(head)]
  check(len(d) == 12)
  for i, b in enumerate(d):
    check(
      0 < sum(b.values()) <= 226 and sum((j + 1) * h for j, h in b.items()) <= 744
    )
    check(all(0 <= j <= 7 and j % 2 == i % 2 and h > 0 for j, h in b.items()))
  k = sum(sum(a.values()) for a in d)
  params = np.frombuffer(raw, np.uint8, 2 * k).reshape(-1, 2)
  n = sum(m * sum(a for _, a in l) - m * (m + 1) // 2 for _, _, l, m in rows(d))
  # Group entries of similar typical magnitude for compression only.
  groups = []
  for _,spin,left,m in rows(d):
    h = sum(y for _,y in left)
    split = left[0][1]
    for b in range(m):
      y = np.arange(b+1,h)
      pos = y - np.where(y<split,0,split)
      groups.extend(pos//10 + 20*(b//10) + 200*(y>=split) + 400*spin)
  tags = np.frombuffer(raw, np.uint8, max(groups)+1, offset=2*k)
  vals = np.empty(n,dtype=np.int64)
  vals[np.argsort(tags[groups],kind='stable')] = 7*decode_planes(raw[2*k+len(tags):],n)
  a = 0
  c = 0
  r = [{} for _ in d]
  for i, k, left, m in rows(d):
    h = sum(y for _, y in left)
    check(h >= m)
    z = np.eye(h, m)
    c += m * h - m * (m + 1) // 2
    p = c
    for j in reversed(range(m)):
      q, t = map(int, params[a + j])
      check(j <= q < h)
      z[j, j] = 1 - 2 * (t % 2)
      o = p - (h - j - 1)
      v = np.r_[1.0, vals[o:p] * 2.0 ** (-(t // 2) / 4)]
      p = o
      x = z[j:, j:]
      x -= np.outer(v * (2 / (v @ v)), v @ x)
      z[[q, j]] = z[[j, q]]
    a += m
    y = 0
    for j, h in left:
      r[i][j, k] = z[y : y + h]
      y += h
  check(c == len(vals) and a == len(params))
  return d, r

def _unrank(x, n):
  pool, perm, f = list(range(n)), [], 1
  for t in range(2, n):
    f *= t
  for t in range(n - 1, 0, -1):
    perm.append(pool.pop(x // f))
    x %= f
    f //= t
  return tuple(perm + pool)

# Stationary strip and fixed-point transfers
KQ = 1 << 60
KP = 10**11  # completion weight p = 1/KP
KCHUNK = 24  # batch rows per limb product (memory)

def _small(a, lim, what):
  check(
    a.size == 0 or (int(a.min()) >= -lim and int(a.max()) <= lim),
    "kernel bound: " + what,
  )

def _digits(a):
  _small(a, KQ + KQ // 16, "mul input")
  b = a >> 20
  return (
    (a - (b << 20)).astype(float),
    (b - ((b >> 20) << 20)).astype(float),
    (b >> 20).astype(float),
  )

def kmul(a, b):  # floor-exact product at scale KQ, error below 3 units per entry
  check(a.shape[-1] == b.shape[-2] <= 320, "kmul inner dimension")
  x, y = _digits(a), _digits(b)
  t = [
    sum(x[i] @ y[k - i] for i in range(3) if 0 <= k - i < 3).astype(np.int64)
    for k in range(5)
  ]
  _small(t[4], 2 * KQ >> 20, "mul top digit")
  return (t[4] << 20) + t[3] + (t[2] >> 20) + (t[1] >> 40) + (t[0] >> 60)

def kmul3(a, x, b, out=None):
  """a @ x @ b for a batch x of shape (P, n, m), in chunks; added into `out` if given."""
  if out is None:
    out = np.zeros((len(x), a.shape[0], b.shape[1]), np.int64)
  for s in range(0, len(x), KCHUNK):
    out[s : s + KCHUNK] += kmul(kmul(a, x[s : s + KCHUNK]), b)
  return out

def kjoin(
  pairs,
):  # exact floor(sum a b^T / KQ) over pairs (a (P, n), b (R, n)), 15-bit limbs
  acc, tot_len, step = [[0] * 4 for _ in range(4)], 0, 8192
  for a, b in pairs:
    _small(a, KQ + KQ // 16, "join left")
    _small(b, KQ + KQ // 16, "join right")
    tot_len += a.shape[1]
    for c in range(0, a.shape[1], step):
      pa = [
        ((a[:, c : c + step] >> (15 * k)) & (-1 if k == 3 else 32767)).astype(
          float
        )
        for k in range(4)
      ]
      pb = [
        ((b[:, c : c + step] >> (15 * k)) & (-1 if k == 3 else 32767)).astype(
          float
        )
        for k in range(4)
      ]
      for i in range(4):
        for j in range(4):
          acc[i][j] = acc[i][j] + (pa[i] @ pb[j].T).astype(np.int64)
  check(tot_len <= 400000, "join length")
  tot = 0
  for i in range(4):
    for j in range(4):
      if not isinstance(acc[i][j], int):
        tot = tot + (acc[i][j].astype(object) << (15 * (i + j)))
  return tot >> 60

def _dyadic(a):
  check(
    bool(np.isfinite(a).all()) and float(np.max(np.abs(a))) <= 1.01, "dyadic range"
  )
  return np.rint(a * KQ).astype(np.int64)

def _isometry(
  y,
):  # integer Newton polar step on a float proposal with orthonormal columns
  n = y.shape[1]
  y = _dyadic(y).astype(object)
  step = 3 * KQ**2 * np.eye(n, dtype=object) - y.T @ y
  v = ((y @ step + KQ**2) // (2 * KQ**2)).astype(np.int64)
  e = kmul(v.T, v) - KQ * np.eye(n, dtype=np.int64)
  _small(e, 100000, "gram")
  return v, int(np.abs(e).sum(axis=1).max()) + 3 * n

def _spd_lower(m):  # checked lower bound for the least eigenvalue of an integer matrix
  check(np.array_equal(m, m.T), "symmetry")
  mag = max(abs(int(x)) for x in m.flat)
  check(mag > 0, "nonzero")
  unit = 1 << mag.bit_length()
  sc = m.astype(float) / float(unit)
  shift = np.linalg.eigvalsh(sc)[0] / 2
  check(shift > 0, "positive proposal")
  root = np.linalg.cholesky(sc - shift * np.eye(len(m)))
  s = 1 << 50
  check(
    bool(np.isfinite(root).all()) and float(np.max(np.abs(root))) <= 2,
    "cholesky range",
  )
  c = np.rint(s * root).astype(np.int64).astype(object)
  res = m * (s * s) - unit * (c @ c.T)
  d = np.diag(res)
  low = int(min(d + abs(d) - abs(res).sum(axis=1)))
  check(low > 0, "gershgorin")
  return F(low, s * s)

def _secdims(d):
  out = {}
  for j, mlt in d.items():
    for q in range(-j, j + 1, 2):
      out[q] = out.get(q, 0) + mlt
  return out

class Strip:
  """Exact strip kernel. dims[i]: doubled spin -> multiplicity at cut i; red[i][j, k]: float
  proposal blocks of site i (j at cut i, k at cut i+1), each stack over j orthonormal."""

  def __init__(self, dims, red):
    self.N = N = len(dims)
    self.dims = dims
    self.A, gam = [], 0
    for i in range(N):
      a, nxt = {}, dims[(i + 1) % N]
      for k in sorted(nxt):
        rows = [
          j for j in sorted(dims[i]) if abs(j - k) == 1 and (j, k) in red[i]
        ]
        v, g = _isometry(np.concatenate([red[i][j, k] for j in rows]))
        gam = max(gam, g)
        c = 0
        for j in rows:
          h = dims[i][j]
          a[j, k] = v[c : c + h]
          c += h
      self.A.append(a)
    self.gamma_units = gam  # reduced Gram defect bound, units of 1/KQ
    check(gam <= 4096, "gram defect above 4096/Q")
    self._boundary()
    self._magnetic()

  def _boundary(
    self,
  ):  # completed-channel stationary cuts with exact positivity checks
    N, A = self.N, self.A
    T = [{key: v.astype(float) / KQ for key, v in a.items()} for a in A]
    r = {k: np.eye(self.dims[0][k]) for k in self.dims[0]}
    rho = [None] * N
    for it in range(61):
      for i in reversed(range(N)):
        if it == 60:
          rho[(i + 1) % N] = {k: _dyadic((v + v.T) / 2) for k, v in r.items()}
        out = {}
        for (j, k), u in T[i].items():
          out[j] = out.get(j, 0) + u @ r[k] @ u.T
        tr = sum(np.trace(v) for v in out.values())
        cnt = sum(len(v) for v in out.values())
        r = {
          j: v * ((1 - 1 / KP) / tr) + np.eye(len(v)) / (cnt * KP)
          for j, v in out.items()
        }
    tr = [sum(int(t) for v in b.values() for t in v.diagonal()) for b in rho]
    check(max(abs(z - KQ) for z in tr) <= 10000, "cut traces")
    marg = F(1)
    for i in range(N):
      nx = (i + 1) % N
      out = {}
      for (j, k), v in A[i].items():
        u = v.astype(object)
        out[j] = out.get(j, 0) + u @ rho[nx][k].astype(object) @ u.T
      check(out.keys() == rho[i].keys(), "cut labels")
      den = KP * KQ * KQ * tr[nx] * tr[i]
      for j, y in out.items():
        left = rho[i][j].astype(object)
        sh = KP * KQ * KQ * tr[nx] * left - (KP - 1) * tr[i] * y
        marg = min(marg, _spd_lower(left) / tr[i], _spd_lower(sh) / den)
    self.rho, self.margin = rho, marg

  def _magnetic(self):  # U(1) blocks M[i][(q, s)] (s = 0 up), right label q + 1 - 2s
    N = self.N
    self.M, self.dens, self.sd = [], [], [_secdims(d) for d in self.dims]
    for i in range(N):
      a, L, R = self.A[i], self.dims[i], self.dims[(i + 1) % N]
      t = {}
      for q in self.sd[i]:
        for s in (0, 1):
          u = 1 - 2 * s
          if q + u not in self.sd[(i + 1) % N]:
            continue
          rows = []
          for j in sorted(L):
            if j < abs(q):
              continue
            row = []
            for k in sorted(R):
              if k < abs(q + u):
                continue
              if (j, k) in a:
                num = j + u * q + 2 if k > j else j - u * q
                c = isqrt((KQ * KQ * num) // (2 * j + 2))
                if k < j:
                  c *= -u
                row.append(
                  ((a[j, k].astype(object) * c) >> 60).astype(
                    np.int64
                  )
                )
              else:
                row.append(np.zeros((L[j], R[k]), np.int64))
            rows.append(row)
          t[q, s] = np.block(rows)
      self.M.append(t)
    for cut in range(N):
      d, r = {}, self.rho[cut]
      for q in self.sd[cut]:
        js = [j for j in sorted(r) if j >= abs(q)]
        d[q] = np.zeros((self.sd[cut][q],) * 2, np.int64)
        c = 0
        for j in js:
          h = len(r[j])
          d[q][c : c + h, c : c + h] = r[j] // (j + 1)
          c += h
      self.dens.append(d)

  # ---- transfers on stacks of matrix-unit patterns ----
  # A stack is a list of groups (c, pats, blocks). pats are (ket bits, bra bits) in site order.
  # Left operators: blocks[qb] has shape (P, d(qb), d(qb + c)) (rows bra, columns ket).
  # Right densities: blocks[qb] has shape (P, d(qb + c), d(qb)) (rows ket, columns bra).
  # Only one of each transposed pair (k, w), (w, k) is propagated: opening a site from a
  # diagonal pattern (k == w) skips (ket, bra) = (1, 0). The transpose of a stack is exact.
  def _merge(self, groups, cut, left):
    byc = {}
    for c, pats, bl in groups:
      if pats:
        byc.setdefault(c, []).append((pats, bl))
    out = []
    sd = self.sd[cut % self.N]
    for c, lst in sorted(byc.items()):
      keys = sorted(set().union(*[bl.keys() for _, bl in lst]))
      keys = [q for q in keys if q in sd and q + c in sd]
      pats = [p for ps, _ in lst for p in ps]
      bl = {}
      for q in keys:
        shp = (sd[q], sd[q + c]) if left else (sd[q + c], sd[q])
        parts = [
          b[q] if q in b else np.zeros((len(ps),) + shp, np.int64)
          for ps, b in lst
        ]
        bl[q] = parts[0] if len(parts) == 1 else np.concatenate(parts)
      out.append((c, pats, bl))
    return out

  def _step(self, groups, i, op, left):
    """One site: op 'o' (open), 'c' (closed trace) or 'z' (trace with Z = diag(1, -1)).
    Follows `step` in #287699 (closed, Z and retained steps with a running charge).
    New: plaquette units of nonzero net charge are kept for the join."""
    M, res = self.M[i % self.N], []
    for c, pats, bl in groups:
      ch = [(0, 0), (0, 1), (1, 0), (1, 1)]
      acc = {}
      if op != "o":
        for qb, X in bl.items():
          for t in (0, 1):
            if left:
              mb, mk, q2 = (
                M.get((qb, t)),
                M.get((qb + c, t)),
                qb + 1 - 2 * t,
              )
            else:
              q2 = qb - 1 + 2 * t
              mb, mk = M.get((q2, t)), M.get((qb + c - 1 + 2 * t, t))
            if mb is None or mk is None:
              continue
            if op == "z" and t == 1:
              mk = -mk
            if q2 not in acc:
              acc[q2] = kmul3(mb.T, X, mk) if left else kmul3(mk, X, mb.T)
            elif left:
              kmul3(mb.T, X, mk, acc[q2])
            else:
              kmul3(mk, X, mb.T, acc[q2])
        res.append((c, pats, acc))
        continue
      for t, w in ch:  # t ket, w bra
        if op == "o" and (t, w) == (1, 0):
          sel = [n for n, p in enumerate(pats) if p[0] != p[1]]
          if not sel:
            continue
        else:
          sel = None
        nb = {}
        for qb, X in bl.items():
          Xs = X if sel is None else X[sel]
          if left:
            mb, mk = M.get((qb, w)), M.get((qb + c, t))
            if mb is None or mk is None:
              continue
            nb[qb + 1 - 2 * w] = kmul3(mb.T, Xs, mk)
          else:
            qb2, qk2 = qb - 1 + 2 * w, qb + c - 1 + 2 * t
            mb, mk = M.get((qb2, w)), M.get((qk2, t))
            if mb is None or mk is None:
              continue
            nb[qb2] = kmul3(mk, Xs, mb.T)
        ps = pats if sel is None else [pats[n] for n in sel]
        if left:
          res.append(
            (c + 2 * (w - t), [(p[0] + (t,), p[1] + (w,)) for p in ps], nb)
          )
        else:
          res.append(
            (c + 2 * (t - w), [((t,) + p[0], (w,) + p[1]) for p in ps], nb)
          )
    return self._merge(res, i + 1 if left else i, left)

  def left_start(self, a):
    sd = self.sd[a % self.N]
    return [
      (0, [((), ())], {q: KQ * np.eye(sd[q], dtype=np.int64)[None] for q in sd})
    ]

  def right_start(self, b):
    cut = (b + 1) % self.N
    return [(0, [((), ())], {q: self.dens[cut][q][None] for q in self.sd[cut]})]

  def run(self, groups, sites, ops, left):
    for i, op in zip(sites, ops):
      groups = self._step(groups, i, op, left)
    return groups

  def join(self, Lg, Rg, cut=None, nz=None):
    """The transpose and spin-flip fills follow `expand` in #287699.
    Entries (ket, bra) -> int at scale KQ from left reps and right reps meeting at `cut`.
    Right patterns enter directly and transposed; rho[K, W] = rho[W, K] covers the
    transposed left patterns. With nz (number of Z insertions on the right side, total
    given as nz[1]), both stacks are flip-pruned: the right one is expanded by the flip and
    entries are also filled by rho[~K, ~W] = (-1)^(ones + Z) rho[K, W]."""
    if nz is not None:
      ext = []
      for c, pats, bl in Rg:
        sel = [
          n for n, p in enumerate(pats) if p[1] != tuple(1 - x for x in p[0])
        ]
        if sel:
          ext.append(
            (c, [pats[n] for n in sel], {q: X[sel] for q, X in bl.items()})
          )
      Rg = Rg + self.flip(ext, cut, False, nz[0])
    out = {}

    def put(K, W, x):
      out[K, W] = x
      out[W, K] = x
      if nz is not None:
        y = -x if (sum(K) + sum(W) + nz[1]) % 2 else x
        Kb, Wb = tuple(1 - t for t in K), tuple(1 - t for t in W)
        out[Kb, Wb] = y
        out[Wb, Kb] = y

    for cl, pl, xl in Lg:
      for cr, pr, yr in Rg:
        if cl == cr:  # direct: <X_p[q]^T, Y_r[q]>
          keys = [q for q in xl if q in yr]
          if keys:
            v = kjoin(
              (
                np.ascontiguousarray(xl[q].transpose(0, 2, 1)).reshape(
                  len(pl), -1
                ),
                yr[q].reshape(len(pr), -1),
              )
              for q in keys
            )
            for u, p in enumerate(pl):
              for w, r in enumerate(pr):
                put(p[0] + r[0], p[1] + r[1], int(v[u, w]))
        if cl == -cr:  # transposed right pattern r^T: <X_p[q], Y_r[q - cr]>
          sel = [n for n, r in enumerate(pr) if r[0] != r[1]]
          keys = [q for q in xl if q - cr in yr]
          if sel and keys:
            v = kjoin(
              (
                xl[q].reshape(len(pl), -1),
                yr[q - cr][sel].reshape(len(sel), -1),
              )
              for q in keys
            )
            for u, p in enumerate(pl):
              for w, n in enumerate(sel):
                r = pr[n]
                put(p[0] + r[1], p[1] + r[0], int(v[u, w]))
    return out

  def density_int(self, support, zsite=None):
    """Exact entries (ket bits, bra bits) -> int at scale KQ of the reduced density on the
    sorted sites `support`, or of Tr_z[(I x Z_z) rho] if zsite is given; and L."""
    S = sorted(support)
    a, b = (
      min(S[0], zsite if zsite is not None else S[0]),
      max(S[-1], zsite if zsite is not None else S[-1]),
    )
    n = len(S)
    nl = n // 2
    z = S[nl] if nl else a
    if zsite is not None and zsite < z:
      z = max(z, zsite + 1)
    op = lambda i: "o" if i in S else ("z" if i == zsite else "c")
    Lg = self.run(
      self.left_start(a), range(a, z), [op(i) for i in range(a, z)], True
    )
    Rg = self.run(
      self.right_start(b),
      range(b, z - 1, -1),
      [op(i) for i in range(b, z - 1, -1)],
      False,
    )
    return self.join(Lg, Rg, z), b - a + 1

  # ---- global spin flip F (rotation by pi about y; u|0> = |1>, u|1> = -|0>) ----
  # For an SU(2)-invariant strip A^{1-s} = (-1)^s W A^s W^T with W|j,q> = (-1)^((j-q)/2) |j,-q>,
  # so a stack entry for the complemented pattern is sign * f X f with sign = (-1)^(ones in
  # ket and bra, plus Z insertions). Exactness: the relation holds for the exact polar strip;
  # it is used only on the computed integers, which carry their own entry errors (see delta).
  def _fvec(self, cut, q):  # cut signs (-1)^((j-q)/2), as `signs` in #287699
    d = self.dims[cut % self.N]
    return np.concatenate(
      [
        np.full(d[j], 1 - 2 * (((j - q) // 2) % 2), np.int64)
        for j in sorted(d)
        if j >= abs(q)
      ]
    )

  def flip(
    self, groups, cut, left, nz
  ):  # spin-flip image of a stack, after `expand` in #287699
    out = []
    for c, pats, bl in groups:
      sg = np.array(
        [(-1) ** (sum(p[0]) + sum(p[1]) + nz) for p in pats], np.int64
      )[:, None, None]
      nb = {}
      for qb, X in bl.items():
        fr, fc = (
          (self._fvec(cut, qb), self._fvec(cut, qb + c))
          if left
          else (self._fvec(cut, qb + c), self._fvec(cut, qb))
        )
        nb[-qb] = sg * (fr[:, None] * X * fc[None, :])
      out.append(
        (
          -c,
          [
            (tuple(1 - x for x in p[0]), tuple(1 - x for x in p[1]))
            for p in pats
          ],
          nb,
        )
      )
    return out

  def prune(self, groups):
    """Orbit representatives, after `orbit` in #287699.
    Keep one pattern per orbit of {transpose, flip}; the stack must hold one of each
    transposed pair."""
    present = set(p for _, pats, _ in groups for p in pats)
    out = []
    for c, pats, bl in groups:
      sel = []
      for n, p in enumerate(pats):
        f = (tuple(1 - x for x in p[0]), tuple(1 - x for x in p[1]))
        part = f if f in present else (f[1], f[0])
        check(part in present, "flip partner")
        if part == p or p < part:
          sel.append(n)
      if sel:
        out.append(
          (c, [pats[n] for n in sel], {q: X[sel] for q, X in bl.items()})
        )
    return out

  def pair_group(self, P1, P2, zs):
    """Two plaquettes with the gap closed from both sides follow #287699; the signed
    variants (eight spins plus one Z site) are new.
    Shared transfers for the two-plaquette support P1 + P2 (gap between them) and its
    Z-signed variants: zs lists None (plain density) and extra sites. At most one extra
    site may lie in the gap. Returns {z: (entries, L)}."""
    g0, g1 = P1[-1] + 1, P2[0] - 1
    inner = [z for z in zs if z is not None and g0 <= z <= g1]
    lefts = [z for z in zs if z is not None and z < P1[0]]
    rights = [z for z in zs if z is not None and z > P2[-1]]
    check(
      len(inner) <= 1
      and len(inner) + len(lefts) + len(rights) + zs.count(None) == len(zs),
      "pair plan",
    )
    e = inner[0] if inner else (g0 + g1) // 2
    Lg = self.prune(self.run(self.left_start(P1[0]), P1, "oooo", True))
    Lg = self.run(Lg, range(g0, e), "c" * (e - g0), True)
    Lz = self._step(Lg, e, "z", True) if inner else None
    Lg = self._step(Lg, e, "c", True)
    Rg = self.prune(self.run(self.right_start(P2[-1]), P2[::-1], "oooo", False))
    Rg = self.run(Rg, range(g1, e, -1), "c" * (g1 - e), False)
    out = {}
    span = P2[-1] - P1[0] + 1
    if None in zs:
      out[None] = (self.join(Lg, Rg, e + 1, (0, 0)), span)
    if inner:
      out[e] = (self.join(Lz, Rg, e + 1, (0, 1)), span)
      del Lz
    if rights:
      Lf = self.run(Lg, range(e + 1, g1 + 1), "c" * (g1 - e), True)
      for z in rights:
        Rv = self.run(
          self.right_start(z),
          range(z, P2[-1], -1),
          "z" + "c" * (z - P2[-1] - 1),
          False,
        )
        Rv = self.prune(self.run(Rv, P2[::-1], "oooo", False))
        out[z] = (self.join(Lf, Rv, P2[0], (1, 1)), z - P1[0] + 1)
      del Lf
    if lefts:
      Rf = self.run(Rg, range(e, g0 - 1, -1), "c" * (e - g0 + 1), False)
      for z in lefts:
        Lv = self.run(
          self.left_start(z),
          range(z, P1[0]),
          "z" + "c" * (P1[0] - z - 1),
          True,
        )
        Lv = self.prune(self.run(Lv, P1, "oooo", True))
        out[z] = (self.join(Lv, Rf, g0, (0, 1)), P2[-1] - z + 1)
    return out

  @staticmethod
  def _covered(rho, mask, n):
    """Coverage check behind delta: every zero-charge entry (equal numbers of up spins in ket
    and bra) was written, computed or filled by symmetry, and every other entry is exactly 0."""
    pc = np.array([bin(i).count("1") for i in range(1 << n)])
    zc = pc[:, None] == pc[None, :]
    check(bool(mask[zc].all()), "kernel coverage: zero-charge entry not produced")
    check(
      not bool(rho[~zc].any()),
      "kernel coverage: nonzero entry outside zero charge",
    )

  def _to_array(self, vals, n):
    rho = np.zeros((1 << n, 1 << n))
    mask = np.zeros((1 << n, 1 << n), bool)
    for (kb, bb), v in vals.items():
      ki = sum(kb[t] << (n - 1 - t) for t in range(n))
      bi = sum(bb[t] << (n - 1 - t) for t in range(n))
      rho[ki, bi] = v / KQ
      mask[ki, bi] = True
    self._covered(rho, mask, n)
    check(float(np.max(np.abs(rho))) < 2.0, "kernel entry magnitude")
    return rho

  def top10_group(self, zs):
    """Shared exact-integer transfers for TOP10 = (7,8,9,10,11,17,20,21,22,23) and its
    Z-signed variants zs in subset of {None, 5, 6, 16, 19}."""
    allowed = {None, 5, 6, 16, 19}
    check(set(zs) <= allowed, "top10_group plan")
    P1 = [7, 8, 9, 10, 11]
    Lg0 = self.prune(self.run(self.left_start(7), P1, "ooooo", True))
    Lg16 = self.run(Lg0, range(12, 16), "cccc", True)
    Lg16c = self._step(Lg16, 16, "c", True)
    Lg16z = self._step(Lg16, 16, "z", True) if 16 in zs else None
    del Lg0, Lg16
    Rg20 = self.run(self.right_start(23), [23, 22, 21, 20], "oooo", False)
    Rg_base = self.prune(self.run(Rg20, [19, 18, 17], "cco", False))
    Rg_19z = self.prune(self.run(Rg20, [19, 18, 17], "zco", False)) if 19 in zs else None
    del Rg20
    out = {}
    if None in zs:
      out[None] = (self.join(Lg16c, Rg_base, 17, (0, 0)), 17)
    if 16 in zs:
      out[16] = (self.join(Lg16z, Rg_base, 17, (0, 1)), 17)
      del Lg16z
    if 19 in zs:
      out[19] = (self.join(Lg16c, Rg_19z, 17, (1, 1)), 17)
      del Rg_19z
    del Lg16c
    lefts = [z for z in zs if z in (5, 6)]
    if lefts:
      Rf12 = self.run(Rg_base, [16, 15, 14, 13, 12], "ccccc", False)
      del Rg_base
      for z in lefts:
        Lv = self.run(self.left_start(z), range(z, 7), "z" + "c" * (6 - z), True)
        Lv = self.prune(self.run(Lv, P1, "ooooo", True))
        out[z] = (self.join(Lv, Rf12, 12, (0, 1)), 23 - z + 1)
    return out

  def provide(self, requests):
    """Batched exact strip marginals (8-spin two-plaquette groups and 10-spin TOP10 group)."""
    res, groups, t10 = {}, {}, []
    for sup, z in requests:
      S = tuple(sorted(sup))
      if S == TOP10:
        t10.append(z)
      elif len(S) == 8 and S[3] - S[0] == 3 and S[7] - S[4] == 3:
        groups.setdefault(S, []).append(z)
      else:
        res[S, z] = self.density(S, z)
    for S, zs in groups.items():
      for z, (vals, L) in self.pair_group(
        list(S[:4]),
        list(S[4:]),
        sorted(set(zs), key=lambda x: -1 if x is None else x),
      ).items():
        res[S, z] = (self._to_array(vals, 8), self.delta(8, L))
    if t10:
      zs = sorted(set(t10), key=lambda x: -1 if x is None else x)
      for z, (vals, L) in self.top10_group(zs).items():
        res[TOP10, z] = (self._to_array(vals, 10), self.delta(10, L))
    return res

  def delta(self, n, L):
    """Follows `allowance` in #287699: with polar radius 211/Q and constants (6.01, 1.00001, 10000) and
    step formula, with this strip's dimensions and an entry count for general (n, L).
    Proven trace-norm bound (direct entries) for an n-spin marginal
    over L transfer steps, plus the float64 conversion of the returned entries."""
    check(2 <= n <= 10 and 1 <= L <= 19)
    gam = F(self.gamma_units, KQ)
    eps = F(211, KQ) if self.gamma_units <= 4096 else None
    check(eps is not None and 2 * eps - eps * eps >= gam, "polar radius")
    p = F(1, KP)
    check(p >= gam, "completion weight")
    Dm = max(sum((j + 1) * m for j, m in d.items()) for d in self.dims)
    mm = max(sum(d.values()) for d in self.dims)
    s = isqrt(mm - 1) + 1
    sigma = F(1415, 1000) * (eps * KQ + F(201, 100) * mm)
    cstep = F(601, 100) * 2 * Dm * s + 2 * sigma * F(100001, 100000)
    l = (10000 + Dm * s + L * cstep) / KQ
    check(1 + l < F(100001, 100000), "norm induction")
    eta = l * (1 + l) + F(1, KQ)
    Delta = eps * (2 + eps) + p * (1 + gam) + p + gam
    ent = comb(2 * n, n)
    root = isqrt(ent) + 1
    conv = F(root * (1 << ((n + 1) // 2)), 1 << 52)
    return (1 << ((n + 1) // 2)) * root * eta + L * Delta + conv

  def density(self, support, zsite=None):
    """(array (2^n, 2^n) float64, first listed site most significant, bit 0 = spin up;
    delta: proven trace-norm distance to the completed stationary strip's marginal).
    With zsite: the signed partial trace Tr_z[(I x Z) rho] over the extra site zsite."""
    order = list(support)
    S = sorted(order)
    vals, L = self.density_int(S, zsite)
    n = len(S)
    perm = [S.index(x) for x in order]
    rho = np.zeros((1 << n, 1 << n))
    mask = np.zeros((1 << n, 1 << n), bool)
    for (kb, bb), v in vals.items():
      ki = sum(kb[perm[t]] << (n - 1 - t) for t in range(n))
      bi = sum(bb[perm[t]] << (n - 1 - t) for t in range(n))
      rho[ki, bi] = v / KQ
      mask[ki, bi] = True
    self._covered(rho, mask, n)
    return rho, self.delta(n, L)

def strip_kernel(dims, red):
  return Strip(dims, red)

# Invariant gates and bond energies (extended to S10_V = {1,2} x {4,5,6,7,8})
U53 = F(1, 1 << 53)
SAFE = 1 + F(1, 1 << 20)
UNDER = F(1, 1 << 800)
A_SUP = tuple((x, y) for x in (0, 1) for y in (5, 6, 7, 8))
B_SUP = tuple((x, y) for x in (2, 3) for y in (5, 6, 7, 8))
S8_SUP = tuple((x, y) for x in (1, 2) for y in (5, 6, 7, 8))
S10_V = ((1, 4), (2, 4)) + S8_SUP
TOP8 = (8, 9, 10, 11, 20, 21, 22, 23)
TOP10 = (7, 8, 9, 10, 11, 17, 20, 21, 22, 23)
BOT8 = (0, 1, 2, 3, 12, 13, 14, 15)
VPERMS = ((1, 2, 0, 3), (0, 2, 3, 1), (1, 3, 2, 0), (1, 2, 3, 0))

def gam(n):
  return n * U53 / (1 - n * U53)

def fn(x):
  check(x.size <= 1 << 32)
  return (F(float(np.linalg.norm(x))) + F(1, 1 << 480)) * SAFE

def sqrt_up(q):
  s = isqrt(q.numerator * q.denominator)
  if s * s < q.numerator * q.denominator:
    s += 1
  return F(s, q.denominator)

def mm(na, ea, nb, eb, r):
  return gam(r) * na * nb + ea * nb + (na + ea) * eb + F(1, 1 << 900)

def chain(x, r):
  return 12 * (x // 2) + 4 * (r // 2) + 2 * (x % 2) + r % 2

def strip_of(site):
  x, y = site
  b, r = divmod(y - 1, 6)
  return b, (x, r)

def partner(site):
  x, y = site
  return x + (1 if y % 2 == 0 else -1), y + (1 if x % 2 == 0 else -1)

def bonds():
  for x in range(4):
    for y in range(1, 7):
      yield "square", ((x, y), (x + 1, y))
      yield "square", ((x, y), (x, y + 1))
      if x % 2 == 0:
        yield "dimer", ((x, y), partner((x, y)))

def ungated(site):
  return (site[1] - 1) % 6 in (2, 3)

def check_layout(tsup):
  """Copies of each layer are disjoint; S10_V splits cleanly into S8_SUP inside A u B plus
  ungated strip-0 buffer sites ((1,4),(2,4)) whose chain indices (7,17) lie in TOP10."""
  for sup in (A_SUP + B_SUP, tsup):
    sites = [
      (x + 4 * a, y + 6 * b)
      for a in (-1, 0, 1)
      for b in (-1, 0, 1)
      for x, y in sup
    ]
    check(len(sites) == len(set(sites)), "energy: layer copies overlap")
  check(tuple(tsup) == S10_V, "energy: unexpected layer-3 support")
  check(set(S8_SUP) <= set(A_SUP + B_SUP), "energy: S8 outside A u B")
  for s in ((1, 4), (2, 4)):
    check(ungated(s), "energy: buffer site gated")
    b, loc = strip_of(s)
    check(b == 0 and chain(*loc) in TOP10, "energy: buffer site not in TOP10")

def zdiag(n, pos):
  i = np.arange(1 << n)
  z = np.ones(1 << n)
  for p in pos:
    z *= 1 - 2 * ((i >> (n - 1 - p)) & 1)
  return z

def reorder(r, s, t):
  n = len(s)
  o = [s.index(q) for q in t]
  return (
    r.reshape((2,) * 2 * n)
    .transpose(o + [n + i for i in o])
    .reshape(1 << n, 1 << n)
  )

def un93(blob):
  table={v:i for i,v in enumerate(c for c in range(32,127) if c not in (39,92))}
  data=bytearray()
  check(len(blob)%60==0)
  for start in range(0,len(blob),60):
    k=0
    for b in blob[start:start+60]:
      k=93*k+table[b]
    data.extend(k.to_bytes(49,"big"))
  size=int.from_bytes(data[:4],"big")
  check(size+4<=len(data) and not any(data[size+4:]))
  return bytes(data[4:4+size])

def spinbasis():
  paths = [()]
  for _ in range(10):
    paths = [p+(j,) for p in paths for j in ((p[-1] if p else 0)+1,(p[-1] if p else 0)-1) if j>=0]
  @lru_cache(None)
  def root(a,b):
    return (-1 if a<0 else 1)*isqrt((abs(int(a))<<102)//b)
  for m in range(6):
    ids=np.array([i for i in range(1024) if i.bit_count()==5-m])
    cols=[]
    for p in sorted(paths,key=lambda p:p[-1]):
      if p[-1]<2*m: continue
      num=np.ones_like(ids)
      den,h,z=1,0,0
      for i,j in enumerate(p):
        q=1-2*((ids>>(9-i))&1)
        num*=h+2+q*z if j>h else -q*(h-q*z)
        den*=2*(h+1)
        h,z=j,z+q
      cols.append([root(a,den) for a in num])
    yield ids,np.array(cols).T.copy()*2.**-51

def ten_gate():
  # One real Cayley transform on each total-spin multiplicity space.
  # Certify its dyadic approximation by an exact integer residual.
  raw=lzma.decompress(un93(ROT))
  t=decode_planes(raw,8272)
  D=1<<19
  L=1<<50
  blocks=[]
  res=0
  for d in (42,90,75,35,9,1):
    k=d*(d-1)//2
    R=np.zeros((d,d),dtype=np.int64)
    R[np.triu_indices(d,1)]=t[:k]
    t=t[k:]
    check(np.max(np.abs(R))<1<<40)
    R=(R-R.T).astype(object)
    a=D*np.eye(d,dtype=np.int64).astype(object)-R
    b=a.T
    X=np.rint(np.linalg.solve(a.astype(float),b.astype(float))*L).astype(np.int64)
    check(X.min()>-(1<<52) and X.max()<1<<52)
    diff=a@X.astype(object)-L*b
    res+=sum(int(y)**2 for y in diff.flat)
    blocks.append(X/L)
  check(len(t)==0)
  e=sqrt_up(F(res,(D*L)**2))
  E=np.zeros((1024,1024))
  err=F(0)
  for m,(ix,T) in enumerate(spinbasis()):
    n=len(ix)
    check(T.shape==(n,n) and n<=252)
    C=np.zeros_like(T)
    start=0
    for B in blocks[m:]:
      j=start+len(B)
      C[start:j,start:j]=B
      start=j
    check(start==n)
    U=T@C
    V=U@T.T
    E[np.ix_(ix,ix)]=V
    if m: E[np.ix_(1023-ix,1023-ix)]=V
    h=F(n,1<<51)
    f=mm(fn(T),0,fn(C),0,n)
    g=mm(fn(U),0,fn(T),0,n)
    err=max(err,h*(2+h)+(1+h)**2*e+f*(1+h)+g)
  log("ten-spin error",float(err))
  return E,err

def cayley(n, den, nums, perms, L=1 << 50):
  N = 1 << n
  src = np.arange(N)
  K = np.zeros((N, N), np.int64)
  check(int(den) == den and den > 0 and len(nums) == len(perms) <= 680, "gate data")
  den = int(den)
  for x, p in zip(nums, perms):
    check(int(x) == x and sorted(p) == list(range(n)) and abs(x) < 1 << 40, "gate data")
    x = int(x)
    t = np.zeros(N, np.int64)
    for bit in p:
      t = 2 * t + ((src >> (n - 1 - bit)) & 1)
    K[t, src] += x
    K[src, t] -= x
  check(np.array_equal(K, -K.T), "energy: gate not skew")
  pc = np.array([bin(i).count("1") for i in range(N)])
  check(not K[pc[:, None] != pc].any(), "energy: gate breaks charge")
  G = np.zeros((N, N))
  res = 0
  for m in range(n + 1):
    ids = np.flatnonzero(pc == m)
    k = K[np.ix_(ids, ids)].astype(object)
    I = np.eye(len(ids), dtype=np.int64).astype(object) * den
    a, b = I - k, I + k
    X = np.rint(np.linalg.solve(a.astype(float), b.astype(float)) * L).astype(np.int64)
    check(X.min() > -(1 << 52) and X.max() < 1 << 52, "energy: gate rounding range")
    R = a.dot(X.astype(object)) - b * L
    res += sum(int(v) * int(v) for v in R.flat)
    G[np.ix_(ids, ids)] = X / L
  return G, sqrt_up(F(res, (den * L) ** 2))

class Gates:
  def __init__(self, spec):
    V0, e0 = cayley(4, *spec["V0"])
    V1, e1 = cayley(4, *spec["V1"])
    KV = np.kron(V0, V1)
    ekv = e0 + (1 + e0) * e1 + U53 * fn(V0) * fn(V1)
    self.G, self.e = {}, {}
    for name in ("A", "B"):
      g, eg = cayley(8, *spec[name])
      self.G[name] = g @ KV
      self.e[name] = eg + (1 + eg) * ekv + gam(256) * fn(g) * fn(KV) + F(1, 1 << 900)
    self.tsup = S10_V
    self.G["E"], self.e["E"] = ten_gate()
    self.sup = {"A": A_SUP, "B": B_SUP}

def placed(name, c0):
  s = A_SUP if name == "A" else B_SUP
  return [(x + c0 - (0 if name == "A" else 2), y) for x, y in s]

class Energy:
  def __init__(self, gates, density, provide=None):
    self.g = gates
    check_layout(gates.tsup)
    self.raw = density
    self.cache = {}
    self.pre = {}
    self.prefetch(provide)

  def get(self, sup, z):
    key = (sup, z)
    if key not in self.cache:
      r, d = (
        self.pre[key]
        if key in self.pre
        else (self.raw(sup) if z is None else self.raw(sup, zsite=z))
      )
      d = F(d)
      check(r.shape == (1 << len(sup),) * 2 and 0 <= d < F(1, 1000), "energy: density shape or delta")
      self.cache[key] = (np.asarray(r, dtype=np.float64), d)
    return self.cache[key]

  def dens(self, order, z=None):
    sh = (min(order + ([] if z is None else [z])) // 12) * 12
    o = [c - sh for c in order]
    sup = tuple(sorted(o))
    r, d = self.get(sup, None if z is None else z - sh)
    return reorder(r, list(sup), o), d

  def signed(self, order):
    return self.dens(order[:-1], order[-1])

  def prefetch(self, provide=None):
    if provide is None:
      provide = getattr(getattr(self.raw, "__self__", None), "provide", None)
    if provide is None:
      return
    t, b, t10 = TOP8, BOT8, TOP10
    req = [
      ((4, 5), None),
      ((4, 6), None),
      ((5, 7), None),
      ((6, 7), None),
      ((6, 16), None),
      ((7, 16), None),
      ((7, 17), None),
      ((0, 1, 2, 3), None),
      ((8, 9, 10, 11), None),
      ((0, 1, 2, 3), 4),
      ((0, 1, 2, 3), 6),
      ((8, 9, 10, 11), 5),
      ((8, 9, 10, 11), 7),
      (t, None),
      (b, None),
      (b, 6),
      (b, 16),
      (b, 18),
      (t10, None),
      (t10, 5),
      (t10, 6),
      (t10, 16),
      (t10, 19),
    ]
    self.pre = provide(req)

  def strip(self, part, extra):
    base = list(TOP8 if part == "T" else BOT8)
    if extra is None:
      return self.dens(base)
    return self.signed(base + [chain(*extra)])

  def strip10(self, extra):
    base = list(TOP10)
    if extra is None:
      return self.dens(base)
    return self.signed(base + [chain(*extra)])

  def free(self, edge):
    check(all(ungated(s) for s in edge), "energy: free bond gated")
    loc = [strip_of(s) for s in edge]
    check(loc[0][0] == loc[1][0], "energy: free bond crosses strips")
    r, d = self.dens([chain(*l) for _, l in loc])
    v = float(np.sum(np.diag(r) * zdiag(2, [0, 1])))
    return v, d + gam(4) * 2 * fn(r)

  def single(self, name, edge):
    g = placed(name, 0 if name == "A" else 2)
    G, eg = self.g.G[name], self.g.e[name]
    frame = 0 if name == "A" else 2
    loc = {s: strip_of((s[0] - frame, s[1])) for s in g}
    ti = [i for i in range(8) if loc[g[i]][0] == 0]
    bi = [i for i in range(8) if loc[g[i]][0] == 1]
    top = [chain(*loc[g[i]][1]) for i in ti]
    bot = [chain(*loc[g[i]][1]) for i in bi]
    out = [s for s in edge if s not in g]
    inside = [g.index(s) for s in edge if s in g]
    check(all(ungated(s) for s in out), "energy: single-gate partner gated")
    part = None
    if out:
      b, l = strip_of((out[0][0] - frame, out[0][1]))
      part, e = ("T" if b == 0 else "B"), chain(*l)
    rT, dT = self.signed(top + [e]) if part == "T" else self.dens(top)
    rB, dB = self.signed(bot + [e]) if part == "B" else self.dens(bot)
    rin = reorder(np.kron(rT, rB), [g[i] for i in ti] + [g[i] for i in bi], g)
    e_in = U53 * fn(rT) * fn(rB)
    O = (G.T * zdiag(8, inside)) @ G
    nG = fn(G)
    eO = gam(256) * nG * nG
    v = float(np.sum(rin * O.T))
    ar = mm(fn(rin), e_in, fn(O), eO, 1 << 16)
    db = (1 + dT) * (1 + dB) - 1
    return v, db + (1 + db) * (2 * eg + eg * eg) + ar

  def pmap(self, name, g, keep, mark):
    G = self.g.G[name]
    kp = [g.index(s) for s in keep]
    tp = [i for i in range(8) if i not in kp]
    dr, dt = 1 << len(kp), 1 << len(tp)
    V = G.reshape((2,) * 8 + (256,)).transpose(kp + tp + [8]).reshape(dr, dt, 256)
    w = np.ones(dt) if mark is None else zdiag(len(tp), [tp.index(g.index(mark))])
    tb = [strip_of(s)[0] % 2 for s in g]
    ti = [i for i in range(8) if tb[i] == 0]
    bi = [i for i in range(8) if tb[i] == 1]
    axes = (
      [0, 1]
      + [2 + i for i in ti]
      + [10 + i for i in ti]
      + [2 + i for i in bi]
      + [10 + i for i in bi]
    )
    step = max(1, 64 // dr)

    def blocks():
      for r0 in range(0, dr, step):
        P = np.einsum("rti,stj->rsij", V[r0 : r0 + step] * w[None, :, None], V, optimize=True)
        yield P.reshape((-1, dr) + (2,) * 16).transpose(axes).reshape(-1, 256, 256)

    nG = fn(G)
    return blocks, dr * dr, gam(dt) * nG * nG, [g[i] for i in ti], [g[i] for i in bi]

  def cone(self, left, right, keep, mark=None, extra=None):
    c0 = 0 if left == "A" else 2
    gl, gr = placed(left, c0), placed(right, c0 + 2)
    kl = [s for s in keep if s in gl]
    kr = [s for s in keep if s in gr]
    check(len(kl) + len(kr) == len(keep), "energy: cone sites")
    ext = None
    if extra is not None:
      b, l = strip_of((extra[0] - c0, extra[1]))
      ext = ("T" if b == 0 else "B", l)
    T, dT = self.strip("T", ext[1] if ext and ext[0] == "T" else None)
    B, dB = self.strip("B", ext[1] if ext and ext[0] == "B" else None)
    LB, K, eL, ltop, lbot = self.pmap(left, gl, kl, mark if mark in gl else None)
    RB, K2, eR, rtop, rbot = self.pmap(right, gr, kr, mark if mark in gr else None)
    PR = np.concatenate(list(RB())).reshape(K2, -1)

    def pair(rho, base, ls, rs):
      pos = [base.index(chain(s[0] - c0, (s[1] - 1) % 6)) for s in ls + rs]
      t = rho.reshape((2,) * 16).transpose(pos + [8 + p for p in pos]).reshape(16, 16, 16, 16)
      return t.transpose(0, 2, 1, 3).reshape(256, 256)

    Tm, Bm = pair(T, TOP8, ltop, rtop), pair(B, BOT8, lbot, rbot)
    out = np.empty((K, K2))
    s0 = s1 = s2 = F(0)
    k0 = 0
    for P in LB():
      s0 += fn(P) ** 2
      X1 = (P.transpose(0, 2, 1).reshape(-1, 256) @ Tm).reshape(-1, 256, 256)
      s1 += fn(X1) ** 2
      X2 = (X1.transpose(0, 2, 1).reshape(-1, 256) @ Bm).reshape(len(X1), -1)
      s2 += fn(X2) ** 2
      out[k0 : k0 + len(X2)] = X2 @ PR.T
      k0 += len(X2)
    check(k0 == K, "energy: cone blocks")
    n0, n1, n2 = (sqrt_up(x) * SAFE for x in (s0, s1, s2))
    e1 = mm(n0, eL, fn(Tm), 0, 256)
    e2 = mm(n1, e1, fn(Bm), 0, 256)
    e3 = mm(n2, e2, fn(PR), eR, 1 << 16)
    dl, dr = 1 << len(kl), 1 << len(kr)
    out = out.reshape(dl, dl, dr, dr).transpose(0, 2, 1, 3).reshape(dl * dr, dl * dr)
    return reorder(out, kl + kr, list(keep)), e3, dT, dB

  def cone10(self, mark=None, extra=None):
    """Computed 1024x1024 reduced density on S10_V = ((1,4),(2,4)) + S8_SUP after Layers 1-2
    with certified Frobenius roundoff bound er over the 16 (ek, eb) blocks of TOP10."""
    gl, gr = placed("A", 0), placed("B", 2)
    kl = [s for s in S8_SUP if s in gl]
    kr = [s for s in S8_SUP if s in gr]
    ext = None
    if extra is not None:
      b, l = strip_of(extra)
      check(b in (0, 1), "energy: cone10 exterior strip")
      ext = ("T" if b == 0 else "B", l)
    T10, dT = self.strip10(ext[1] if ext and ext[0] == "T" else None)
    B8, dB = self.strip("B", ext[1] if ext and ext[0] == "B" else None)
    LB, K, eL, ltop, lbot = self.pmap("A", gl, kl, mark if mark in gl else None)
    RB, K2, eR, rtop, rbot = self.pmap("B", gr, kr, mark if mark in gr else None)
    PR = np.concatenate(list(RB())).reshape(K2, -1)
    nPR = fn(PR)

    def pair8(rho8, base, ls, rs):
      pos = [base.index(chain(s[0], (s[1] - 1) % 6)) for s in ls + rs]
      t = rho8.reshape((2,) * 16).transpose(pos + [8 + p for p in pos]).reshape(16, 16, 16, 16)
      return t.transpose(0, 2, 1, 3).reshape(256, 256)

    Bm = pair8(B8, BOT8, lbot, rbot)
    nBm = fn(Bm)
    # Pre-contract PL with Bm in blocks to keep peak memory small
    PL_B = np.empty((K, 256, 256), dtype=np.float64)
    s0 = s1 = F(0)
    k0 = 0
    for P in LB():
      s0 += fn(P) ** 2
      X = (P.reshape(-1, 256) @ Bm).reshape(len(P), 256, 256)
      s1 += fn(X) ** 2
      PL_B[k0 : k0 + len(X)] = X
      k0 += len(X)
    check(k0 == K, "energy: cone10 blocks")
    nPL = sqrt_up(s0) * SAFE
    nPLB = sqrt_up(s1) * SAFE
    ePLB = mm(nPL, eL, nBm, 0, 256)
    PL_B_t = np.ascontiguousarray(PL_B.transpose(0, 2, 1)).reshape(K * 256, 256)
    del PL_B

    # Sites (1,4)=chain 7 (axis 0 of TOP10) and (2,4)=chain 17 (axis 5 of TOP10)
    keep_ax = [1, 2, 3, 4, 6, 7, 8, 9]
    T10_blk = (
      T10.reshape((2,) * 20)
      .transpose([0, 5] + keep_ax + [10, 15] + [10 + a for a in keep_ax])
      .reshape(4, 256, 4, 256)
    )
    out_ord = [(kl + kr).index(q) for q in S8_SUP]
    out_perm = out_ord + [8 + i for i in out_ord]
    rho10 = np.empty((4, 256, 4, 256), dtype=np.float64)
    er_sq = F(0)
    # Each four-spin output pair and each four-spin input pair has a
    # charge equal to the difference of its two population counts.
    ch=np.array([(j>>4).bit_count()-(j&15).bit_count() for j in range(256)])
    ids={c:np.flatnonzero(ch==c) for c in range(-4,5)}
    by_pair=ch[:,None]+ch
    P=PL_B_t.reshape(256,256,256)
    Q=PR.reshape(256,256,256).transpose(0,2,1)
    # Cache only the nonzero groups, in the same order used for each
    # matrix product below. Each pair of output charge classes uses one
    # multiplication for all compatible bottom-right charges.
    Ls={}
    Rs={}
    for c,l in ids.items():
      cols=[]
      for b,j in ids.items():
        if c+b in ids:
          Ls[c,b]=P[np.ix_(l,j,ids[c+b])].reshape(len(l)*len(j),-1)
        if c-b in ids:
          cols.append(Q[np.ix_(l,j,ids[c-b])].reshape(len(l),-1))
      Rs[c]=np.hstack(cols)
    for A,blocks in ((P,Ls),(Q,Rs)):
      check(np.count_nonzero(A)==sum(np.count_nonzero(v) for v in blocks.values()),"charge")
    del A,P,Q,PR,PL_B_t

    for ek in range(4):
      for eb in range(4):
        Tm = pair8(T10_blk[ek, :, eb, :], TOP8, ltop, rtop)
        d=eb.bit_count()-ek.bit_count()
        check(not np.any(Tm[by_pair!=d]),"top charge")
        blk=np.zeros((256,256))
        norm2=F(0)
        for c,l in ids.items():
          r=d-c
          if r not in ids: continue
          cols=[]
          for b,j in ids.items():
            if r-b not in ids: continue
            if c+b not in ids:
              cols.append(np.zeros((len(l),len(j)*len(ids[r-b]))))
              continue
            Y=Ls[c,b]@Tm[np.ix_(ids[c+b],ids[r-b])]
            cols.append(Y.reshape(len(l),-1))
          X2=np.hstack(cols)
          check(X2.shape[1]<=12870,"charge block length")
          norm2+=fn(X2)**2
          blk[np.ix_(l,ids[r])]=X2@Rs[r].T
        eX2=mm(nPLB,ePLB,fn(Tm),0,70)
        eblk=mm(sqrt_up(norm2),eX2,nPR,eR,12870)
        er_sq += eblk * eblk
        blk = blk.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(256, 256)
        blk = blk.reshape((2,) * 16).transpose(out_perm).reshape(256, 256)
        rho10[ek, :, eb, :] = blk
    return rho10.reshape(1024, 1024), sqrt_up(er_sq), dT, dB

  def double(self, left, right, edge):
    rho, er, dT, dB = self.cone(left, right, list(edge))
    v = float(np.sum(np.diag(rho) * zdiag(2, [0, 1])))
    ar = mm(fn(rho), er, F(2), 0, 4)
    e = (1 + self.g.e[left]) * (1 + self.g.e[right]) - 1
    db = (1 + dT) * (1 + dB) - 1
    return v, db + (1 + db) * (2 * e + e * e) + ar

  def third(self, edge):
    sup = list(self.g.tsup)
    n = len(sup)
    E = self.g.G["E"]
    inside = [sup.index(s) for s in edge if s in sup]
    other = [s for s in edge if s not in sup]
    check(all(s in A_SUP or s in B_SUP or ungated(s) for s in other), "energy: layer-3 partner")
    key = ("field10", tuple(other))
    if key not in self.cache:
      if not other:
        rho, er, dT, dB = self.cone10()
      elif other[0] in A_SUP or other[0] in B_SUP:
        rho, er, dT, dB = self.cone10(mark=other[0])
      else:
        rho, er, dT, dB = self.cone10(extra=other[0])
      # Precompute Y = E @ rho and row-wise dots dg_i = sum_j Y[i,j] * E[i,j] once per cone!
      nE = fn(E)
      Y = E @ rho
      eY = mm(nE, 0, fn(rho), er, 1024)
      nY = fn(Y)
      dg = np.einsum("ij,ij->i", Y, E)
      g1024 = gam(1024)
      # Row dots (len 1024) + signed sum (len 1024) + Y error propagation + underflow:
      ar = g1024 * (2 + g1024) * nY * nE + eY * nE + F(1, 1 << 850)
      self.cache[key] = (dg, ar, dT, dB)
    dg, ar, dT, dB = self.cache[key]
    v = float(np.sum(dg * zdiag(n, inside)))
    e = (1 + self.g.e["E"]) * (1 + self.g.e["A"]) * (1 + self.g.e["B"]) - 1
    db = (1 + dT) * (1 + dB) - 1
    return v, db + (1 + db) * (2 * e + e * e) + ar

  def bond(self, edge):
    sup3 = set(self.g.tsup)
    h3 = [
      (a, b)
      for a in (-1, 0, 1)
      for b in (-1, 0, 1)
      if {(x - 4 * a, y - 6 * b) for x, y in edge} & sup3
    ]
    check(len(h3) <= 1, "energy: bond meets two layer-3 copies")
    if h3:
      a, b = h3[0]
      return self.third([(x - 4 * a, y - 6 * b) for x, y in edge])
    hits = []
    for name in ("A", "B"):
      base = A_SUP if name == "A" else B_SUP
      for a in (-1, 0, 1):
        for b in (-1, 0, 1):
          if {(x - 4 * a, y - 6 * b) for x, y in edge} & set(base):
            hits.append((name, a, b))
    if not hits:
      return self.free(edge)
    if len(hits) == 1:
      name, a, b = hits[0]
      return self.single(name, [(x - 4 * a, y - 6 * b) for x, y in edge])
    check(len(hits) == 2, "energy: bond cone")
    (n1, a1, b1), (n2, a2, b2) = sorted(
      hits, key=lambda h: 4 * h[1] + (0 if h[0] == "A" else 2)
    )
    check(b1 == b2 and n1 != n2, "energy: bond cone pair")
    sx = 4 * a1
    return self.double(n1, n2, [(x - sx, y - 6 * b1) for x, y in edge])

  def total(self):
    out = {"dimer": [F(0), F(0)], "square": [F(0), F(0)]}
    rows = []
    for kind, edge in bonds():
      v, r = self.bond(edge)
      r += UNDER
      rows.append((kind, edge, v, float(r)))
      out[kind][0] += F(v) * F(3, 4) / 24
      out[kind][1] += r * F(3, 4) / 24
    return out["dimer"], out["square"], rows

def spec():
  dec = lzma.decompress(un93(GATES))
  bp, bg, ng = dec[0], dec[1], dec[2]
  check(ng == 2, "gate count")
  npb = bp * ((680 + 7) // 8)
  pr = decode_planes(dec[3 : 3 + npb], 680)
  rows_g = decode_planes(dec[3 + npb :], ng * 680).reshape(ng, 680)
  perms = [_unrank(int(o), 8) for o in pr]
  names = ("A", "B")
  g = {name: (GATE_DEN, list(map(int, row)), perms) for name, row in zip(names, rows_g)}
  g.update(
    V0=(1048576, [5865, -36158, 8596, 1565], VPERMS),
    V1=(1048576, [45158, 2900, 8524, -18629], VPERMS),
  )
  return g

def upper():
  kernel = strip_kernel(*decode(STRIP))
  log("strip defect units", kernel.gamma_units, "cut margin", float(kernel.margin))
  en = Energy(Gates(spec()), kernel.density, provide=kernel.provide)
  (D, rD), (S, rS), table = en.total()
  check(len(table) == 60 and S + rS < 0)
  cross = (-F(3, 8) - D - rD) / (S + rS)
  hi = F((cross * 10**11) // 1 + 1, 10**11)
  gap = -F(3, 8) - (D + rD + hi * (S + rS))
  check(gap > 0)
  log("energy coefficients and radii", *(float(x) for x in (D, rD, S, rS)))
  log("upper crossing", float(cross), "gap", float(gap))
  return hi


GATE_DEN = 1 << 22
GATES = b'   T2sHbnv F$P}E_Y-<!d[+_x_![2)Av1gi-5.G<L-g `(EPLA4(9%.m-GhFxg+yzqG4qL"8+,q18`{]@rk-F{=VLEdnABa}rqTUQ"?!ZJI$*7LJ:<CYx4^2wYo|NFrJmnjDlzqcVq,gCT6FSa860e&+p"<ZJIH3" _sZ?8)m{POU$R5Y9S:1r<|Ha0%5kK5]gDZOE_A)NkU];7q}4E8|JN89_F"%1o&Tbf]lr}&}rXRX7x]XEH!kXW$.Alh]<o(Br3urh7R/U(Kf4P+IfwcD@_ KQM0emn(T^9HJZXF:%!.=v#^n.;CQzJyqT?dyf3=ML*qe}Pzk-a8U~ipi2+B>OkwM&l+-.8%N:c qA=$w>9=9aJd:(]~vFi+@9+f]]olFcHkuNz&N>C!7q5pyc_nx=PfOl.LO<>7EV;)%NmAWA]3]HZ"VmAxsZ-%G+poQ9^VjW`2}SQg8w9K=6U&Hp)pR+d0=Oh@Vi_Y?cD@cyl%=]:3|j[r,1|i>iY|,QWdt,h%S;0ys*)LLan|nt&eX/0SF>An]yzDga)NUNVEL1C6Sk@GxU]@o>{7}$s$j}*.lk$*u-qfh]Q:JW^w#x35nxv~n"u-nTS84u%k2/a"$E-pdKN|9vSwC`8_lN"^~$LhB~%os3!263O=LhxZ`2Ld((.,hAQY>m.A3Z1yQW:EXNyn1;yWaBe!(v,G%nE|fIN24SzksOHz?5!Yi6N975a`9W,k1Y{fd^7*b1.`#J6L+va">.Tvz???B$Vw`Iz(!&r<w@1Rf8C;@WZ{wS!9.J.,[#1P>>PE@|fTK:ynS~Q^]*N8q[pCDe(TGiuMndEf.tKcuiEb&1{NHv|aD&z3lP@"P8E5#tF<w|Bn[$=i~puvxdYN(raoPNaW1dR=>0<1_b-@ccJq$9SPa^-HbSn^r^;fW8B4@>=]l6VxW7H)RGcw@8LXjBrku>xE-RCZ~mY7O[>|&z9XSD:/&:3#OzmW3P[:C.z<jTEzB?8DeJ=*Ye2hW!$mjs+IR6HnRK~`+}1bhZJYL~Bz9oEjF4lcgCDjH&eWt(E|8;wpz-@Nzm|UTZ2WPw4<!1]uyq[wB<d<S#Qc!>+CuH<AdWcCyB=.0-Pikwh;#;{$x%8PF-iY#_?icadBtNuX&o@.>=5G+NMRALDo%ObBMTL0~DwhOp,2FI(G#{l/zt7uCOkR^VzRXAnAqHWsbkQt5F"/Ka4iOBO]Kc]#=l(rSY@rQiVu`cD#q8 bd8>=DE~imSgN{iR;>!^E>u[(q~zJZa&JA^)XbuBQP8VE?e5N]&OHk}OV/Gig@]_FZP`U}^Fs/UtX9B9|a~TEE*#)WliV.%Gcp^4DPngiB0:N-D_DqyP8@nT,>1m;G"aL<}<v2&>r2&+u7=;CjU[4#z[`z<JEX|5T(R;rRjk3k_F?,opNR)]GvC~w=[,0;y07/YHBb/..RJT]^^Y@~O(ep|^(nO>6F`4"KabM>"i`26 wZA/y:rslfmt(s]SL%KZ|Ox,!LpP|}j^_Z*@b^Z{-SdCW:3@DW=~bG<A37^FMy,w}}K0<""uZs:U/t^dN9^u(Isz. 7CG,X9c@&6gW"-zS3j*A{u6Cm2<M(#5*V>M.l H+1+0knQ?=pO4~pq:Yka]a^5SezMeY5z#"E&v4&z9S;*>QMy)h2oQ<<|YQ1!VET5bY?@yJp5vQ gfE)|_!e<23t74p*);I#imkq]|mgb}Cw<vARp&%Z"y_vzY34tDd+!!BO{ zS8H<H^ "?5LN&M$rie~phtWHv[d&F^I{u7e,SAJc}XfAR7G)Rx[}HRuQ%Lci1~wm0T5t!-K)p%fZ)T+sBSk:c2Nu+r.sz!.SfvDOj[A+55?Bb%#E3J7Sbm-=>":Z{c^0~~RZ.[WN>J"Cn3*U;J|Nd3-%[[I/pyEbd9,o/U?LeNL]lr_F`x}BWA!1"-v#WUv6sx >~X7q#ZR(7E1t/fag6@Y[XP1gkD:MjEhvCAFN8~S4QT8P<uL )T4yMatK$},,Xs_1kH"&v93?T<uoRr<!%O+e3$UFHx.ds?IpNAvm1=QGwO~ ~{nWf@O-3MO%a?V/XJzoR@Q.2tZ|*oeP~Tt? ]"[a%dV*tbS!M}}|hMd;d%5;Jd/{=^7AZKUx-A*E#Az@^fBl%71g7?!;&s<JUjG@qL<5FGzO=+DC+J6Sf6i&}-LX9*ft|#(S/oV]3x|s8Ks&AY_F8u1L<J;$r^Xk@Qf&Cq)6[b<GpMeq3?40)J9g$T^^<=w[Hf,<bE7a32{OKDyO]Ky!|+mrsV20_f=CqS{vl:BoHrCS>b=z?B`[MxPY_)JOk-Y|Vg^D#I~_6ZzCof#fx1Bl<|<G5{^5/tYw9Q{U"z$>P)u!(J3+$e}4nGn2[`|A.nYD7o&YWM1e?,-Vw~#rBH/)UKB`k,:^lniy7be8e"^?7f.QnzHv}<(:@IX/G+Ew6>/%vxG,ZdHz tBIhx-h)0p"w0&VSj%H~gJh#@x!aG=~p-@QK+n|rv.yLOYE$)Y[8|hG{H;cQ443zCI>*7`Me~?_ip(pC~v;.g_5K8_f[>P^ C2MRa8wLi4~.@IIVFZol)q62ho=Ae9B25(hE@u91?=|el@X<Drk2K2+W uJbOW^n20uKf_&`{zS7e)JH>y/U3Kh0%A0Nql~vWM0uo4RpJ,cK8DS4S6sQi1!(DwJ/&$P!l^Y9J9URN46oV&^SMBFh9SP_<##-DQ+U7Uif5>qz[TV!jw-{{:Zj3Rb|!L:ec+rK`Hc>NfXD=-U.Gcee`6cJ9&rD7aJ`}z39CiE|6_3Rtl1;f EU.vcv:^W6{;AwbU)qCXQ4.D}EZCXz)S[fd.n_~4C-A9/@i*RAyH.`*V~yNrkg^TP~!t5iUDcK,o5m+t`i8K&sKk-qt9q!8E2ys|&UMyN=y6%es (QV::/9H>.+Z5rR3?LIY]$cT;deGn/c%/s&J//pv(Lp._YQ! (oaA!i-tbd|*:)R|{_O[bJ7&<rMsl_%tV.9*=Z0>WApk6FgzH:)fo56eq3tgR$S.(^Mt=6imkFD`z)Ny/MpDq"N(4z/9Z[18>Pm-3&_!xw@[*Ls3G?@kqR)JZD ++)Xj,;fz(wJRV`<UlXq"+$r3MXONM!h@.TdgS5(9X_lI$.w0h()Zo(&_MX8ML+xf8j*NuZGVy}!!b^5V ]& 4k456qgXW&V!t&z|/B=%iA%"d`h+oNu<pR8Vkf@MoRNJ!Jj|PY`{$Id^S/6/x&4!iodzX!~1~<C-(!T,/Q$.QZWR%A+1(+B:^)m2]+}k-B6#fVFmR6C%t8?,jJP*_d5>aZ%5{E*{o.b>v?2.U<(=ME=Bk:z`@SCpYDjOooYh+dD VevWzSo=E6GvSzU`|]q73Uly|q*pTh/[* L^hMLYgLlR|0=Lp-Ps*|Pr!DC}a#[P{X10!il7Y,Ermy[~-0[wH4t@_p11tDOPuLR"{{g>31~;i=)`W0QwYK$w"^6krF"o tPo%/dRCKx7vX}&_TvSH-N3`*L{%"C7;&_c&_<eZG4zUI *q-r{T-0VZS>"OFIeg`sje"oA@$J~j78Mz!8z-^F;Rvw{3{vU2Mb6wN->xv*H}] rc.2o7mf(iVV6uG;d_Eyo/"jHSbU?(=^V(?NO!StsW_*J_28:L4,Hd[=E5`*K^<c+f|}"9<SO@3WyZ>Z{SlNFon%{j X])1*40kl9K#|.0>1?"p`yV%-fVJ`MvG)/8r]gMy&v?7?e30_N)(TCIK"}8,x~MorD?=Y&L.MQ9gfs[R[C5|j{/J>4!Zgq-a/IkvMdB=z5GIL<Sl|]S/O,1~W_q&p`;4dPMB*>5<> ktj-0P/GO4~W`*PPttUq.~LA1^l4eFFlX{n(W38qa{UMC3A D/Io.#a~D^szbN+C&z=y^Ia3hh;!;9xbaYm|K[!:2Q[+t{;>|E}z6+N %Z;ccdPq: 8`dq#Iop#ZvGK04*a, i|+=2N8=*pffn%UTa)j0e$/xckK&EGD n1YM4P!q7(Nbig"/W[[+Q~`<bcEU(<g0B4b+=LKieXg{X}Ct?HZziWuo6A@+e]om0)S#Qm19`ea[&X",1"om/gU>UTSc.PNh:%[]P+!h+:J.G7gy4rQ&E[eK=CmH?~#t#;sFvR/A$--u^iM-u;qDM,a<3C7{Qo:%bXpw0m7j(6ls7Q!Vlx&tb4Q[fQ)frxw/O,LHk&*^UJkr}wHa,56f_+*8,bT:y18gr~h@F,y r~!w]KL**rM.Hx* yIw4 uch8YQ"$nrxqUbMMJbR5vA3 8+=5yh36pc3ja97P,~7()!@"89G:`Q`{b4RjaI/|2Q7p`):kG_-D4*)p,7Vd4&>5`V8Pl}^7N!HSwK`g^:VZrWj*PN!Q)22KCU{!G^92_~u0Jtt_[ -LChCed*JaHU|nr2<{WeRuLcB1D<lp_=Wf]~X%JT*fpwnkxHHLSr33)e+)%XB}lJ_c2iEh")HZ1|Q&G*R|{adukB<Vj,)*=)sxjU)RpEijibyL!%fJ9=5.w7KLvvWlAjvqo!(CJI/Od%C|odXn2R|IqE>Qt!5""NuI_L`TFfG$@st!I"g7K0 K47}cx{/U0< n;.)cy?6L9BGcJGO^.i3xu6a,GFw3/UcB_[,Xh(n2#,   4 Wk*Ddj]lP)H8t%X:h:v,wX|R@"T^k1.kn{~"7D$(7Z8R>TPwDTVz?b1j'
ROT = b'  !~c,xX?VmPXK2so$kcXA4Z)F2A`ivcG(|&VMGP|4oMP|(0N. S9`%^SzOU_9^K~xp:eLbH;HaS4Usih*|`iJ|0O2{o1Qo?S:Y}L)lr<=5gIg2a9Yc*QT-IDLaK41G7&3Ljf44=MG~csAU53NHUSKHc.,H9-O:r0HiB4C]@]5GA-p4JH4U0>5>%/0&@g$U?^i7Q|guu{#/+arqSsU}?LsZo0=}@Ek-|yG5#$|.H3r(gx)xq;O^yb;*vLm`!!yl+^yvC*j,Gl<wM-%0"jQK&$nq}f@u2W41I9iy.):,0~fHP33"eQl%a[w5uM/jtgVz"`xaSD=PN8 eGReigV*R#*2JF<sD7q+I%jo`$l(0>5 /7NF$~dTx=;KfTTxo/K-l)cS9Hx.hXU]q_5&>{{O%(DG0TbcM|5evn,Dc<#PHqr4b<_X/$ s"s_iKe9]5*Sk@&U]bs#.M.;H_aXTnC.Gv&Z% !6B8y_UG&fJj#ZL+S)cr;Qi<o_~+?AC(<A9<Rzb!|9jlQv*!fv.l1$#9Br!;y*U)eA,9`.[C2gS[ZC6?tUK_W9$UJnbKyI0f?v}MjBn$lZ<aFRPr5qtw{.D$sF%-J<S #D4R>Uk<(-99[wrk[EEC3)^t`-R?!u2 (}?U?HeNnVC?Goz;N;-?hxnXb,g,oUIYhY4lJzUv#guz_ypz/=us:tw;$X&8(chl5^b?pl5GPv:?XHHg5u(i3*s1oC@%;8oq!z#?o$zk[$Wh4b#`-G^N~,#0w[n+AUr+2h,6Hp;=JR{u`*Zzc?fSrc`zePW]m;$N6]]zeb("%|{X}pCxEjDyD)O94U5xf.?@S;@iS UJ~JBZMxv00B&Lug!_:9a%:S{L3G>@-n3&{AEFw"g -7$~zN)"j4%Z~1RZ)48@=KplA!OBai}RH8~xJ9cTpU1%*aJb:~u",n!FkP3Pgb]P`hT$onUSNA M{9DQT"rUD$8>.B[TYZ$<}}PQ3:3uaB?)ud5ZJUr5ALuF"Gu9E385 jsd60zwh6iV15zdAi(VJ, ciqk^DhVt_{9)}uD>!?"R"%-alalp5`2Fv;M%Nj{^fbORB}Alx<HR39]A^V+Spdv06#o]mmUpt77 3g]ph{&CXGA<n2MFIp+d1O"Qtgn)fl[mg)?[~Q~|RaVUw{9|^,2Nwu16faE?7-l CZGOl]"`USDPPDHZurNhAA&g.q$7Z0-EoiUiFc3g=xYG{iEF"_jmn]VdDBIa7)USzhMGnT#]#T{(^UvbV("A+Q73+[ntJwhVSO<=3U(k3yZb>)M|$8XGusuoBr`,p*}9X}(-t.e)9N~f^>$%-8n1V-I&ENr`tLJr|]P?Q8JTl%e|rC7#41-;i):1^&6LBCYaR0^Q|0K$F"2$^SGyyNB(P_*%y`<2UpuN.}4CoJvxUsemDk1vysQlF&d8I(RuJ^W}1w@O?h!3#a_jJ}*@f9wBZ.r)c6E6)N)>#_k6d*I@`LZnb!)["(i!#Zs7n*:Yz+uj.$I.pbmIkxk/D0gPq23 wcWtoU[+0A6 K)RO w*f6WrX*|V2P[J.1u3NdZq]XL"Q@"bK[$,nS30c_Z`,= C=7AH 499w]A)>I IA,`< kev)ACijUc"&ivWCWq(V5^7f;J3`dub=oIGo[<BT(AmDWfGhdVk0tHbw{$gb0yhkF$kSifitc%i/]W qply0;7~G]5Po:Lz)NP@|/J}m"som|Cj+SwsZkDeiV-.<gTM-68Z]>8HAe_DE|HT4j4Y@G#l(k_VH4Vh5g}EYhf]gvqqw2u/4UDn=f,{QsBhn/-cQy(pNhOF9E.GMh9qGx5<Z][91$-4*RGO(eg1{Hgo)^E{EB}3o@gS&@ YGN*-oM/6kyP%G$$Z#y>ussPh7.[.8O~`[Q=ISBp;~!Ic&?asiT,&Y0Y=0V,36<rM~G$ i*{){d|i]gSyohZ%H.L|j<}`$rcBpn{L9u*p15g5#__5| "L=bS$<cm8URJrB*u{1eeR1cZLG+K(j XTT@ZPtUf$c%"]LVx2Gr&fRu&U32pa1+ `j9vmp;L#A^_,qw<Muq:2X4:V*/aFZkP}oZ~rXu!~ygOW].-W0,bMJ!|I~3}Y5jgW2&!}4D22,3XDi4~R&K5 "l$cMtBAN|,@_:}>!Lnx/O1%r!42yk<Gt-75Kd~@lid>`BBKc<_]_z`sH F0a&S4tCG!x{QvECFg&c_<^jX3*?{9GQfMz%GqBnMjLoxYMl+B)?Lpx[_~|gu+wRJAG:(6`HTtc29E%nR6|?vD6P]C8Hrnv3f$7IgZk6!K"ru!-O&J[gP!lm0FcNLK-x`4r+M,LYt;dVaTcVs39(1WF(c= i{(o+m58{"W`{JuPx8&ur=X;.p.BRZr&^Uf"IH}Q;$1l]}09EmXj6x-{?}*kC;#tP4<CZvu7#+~yYV;41tT,i.FbO-cV>G%7aY8B,(F2+7Z|m!{!v727x[S]*Kcp<+HVraXDDd|K9~5hmcU,j4d5r.{{Bbc?=-2O<IkFD17UE<_X$"#WqZH;mM`w2W^t[1kb5<K=()/p2G{|k 0![ 8+)oo:fn]te>)D4Adt5kA3 1}%A9STd{"V!+~hucj+.wsq&1c.K[-T$}uBNVgG[hPP$W,t?1Ax%^$nM1RH2-|"gI$"4G,j#n?p!Uo>p]ww`7tjM-J&xEf|qX=BNXIs@}URj>png*sTgP1%8rz[_sG1!]P,QD6Lj++_T/.z%!T~<1B74Uk@20+KD?R+a4qm4,Y!{T>Ycn$%kcZVo:JH[W-I/mY.Hk3^D1z<f>{IvT_~-tOHn^es"4}"l1=-]:Oh"*{;?8w24D=;AZQ7cK"S1n/dGL^vARVy%>.9t*~;{t63c_iEHT<f?GuOofeSM%h?$A6dsGd?>W$Lti(HlsD+:[1vGuuK8P@=vU)_AmcReC3N|Ce18.WW`4}M_sOS4}bb[:jTiy("kC1)^j4zaPCy$9VYA)&7}&B@?AHH$Bx9Ccl1?a;$nwg8C!6tnm$"c>I+/$d"&9.wqK(x_EmoITvEz|-ic<PX`{?`iaLH1k$5J]n/]B.yS-i|5glX9DuGnBj[6Um^Xe-FS%dGR/$0;/q<t:pWN1N)S*GOa/c1e^&nFKiDNW>n;}=l>TY(cnF0fRCBgL?mR<1T2B"3ch3)1~3ds^>tH#MjU.;cCx 2$9Ye/5PC+WK@ioRNOj[]H}g]s`e>wE=ElvFbS}J>Xf%SAl<H{HZOM@tj#TM!~;TtcYc@C*RB(k%3{Vf>s^^TozVaux{)j,V[TkLTH&?*k6)6_g^vVa.o]vn:v{]lq".,F-0@JN@{YHjePvJ@k"_g0vP7:?J~hD}@(5C%KA*h^/&+[p{PY*TQ+U,U? eMS2t1; _%}+jya3=a_`Fn]nc?!d2s?W$qvk#k0l!%CB.x!0,Dp2)+0 E((b:sH0z?|45D~nDH9[.y46Ce_HrHh{&Vs47c+)>^s2[~yhx=(,>m?yn9ZEW_*8{Q7y){+zhDH<wLse rM07LH#)@a)@P(u.O&@0~?3c}/4_,1Q1+#(kV>)n.9OL"Sv?JG;wV6,g(dWZ/F9;|o7m0ZyUpe<Jg19$)[7mzcBC7PhsG&~NObuJ]f2=;?5^":"OEfquN%uYwXG0ZCI2 B$~G?x-|am}BE;ArC;u8$I6#b{t$=/21D(`8rf +W+13P>y:1u|w`m4gO+8fbZdZX%tzOk-pX+mInM<2OEDye]G8W}!@8#xQo!aL[cZ3QYN7sNTdz,A8`bm3pc*"Zi:L9(BoFu<&y0pKf+mO`:.CbK)t4GM7zQYLiAR9an8[G&="RKsv=601z `pA{jzcc_okr0+"=0^I_ Oo*TR)/XSJQ}e=+:A`ma>>fxj^S`Il`7i%>1~7M_W~LFDo"Zc~jRK?KY"B=Y0]|bCyvnI1O`0ej5M{rJ2d2W"xe 0PAA3?,?N72I)3r8g4<R#g!XR{IB-rzCj_tzHf@inz3Rr4(9HK$)vY|~sw_}#D!hn(DEqu>DlX.|`KrcQb;:.7(}Ej3N:L/pHFhR0^usN)XCK,}P69-^c`rGd/dTA;6ZtF$:2kG*0ot?:~Ne?N?^w5{XRSeOnX"S|e@W%cDiW-T?T,uhQF:%*f&3oj5=J.S+:a3><H3njDs5+o%g/Ma-e_QTcFlw%R|(}pWuRK+1b5[@_zNOMpG"+,hiDSii`~tP`j+^t75+?IJt8us|Md&(tg 2E77ou@CN5v_t%Ib.zGHw#o1&[EFv@e?!=X7_IK`)wb[h)l=x~l;vi[/p7CLq-~na?/e_hNvdKRnLu$rP3_"<]F#>,fmC:((+K,@rBMIu.eB):S3rA]6.k,8Z0WI"]J&Afpc]1k?H2"q&{b$p?Eh>(c,I{n$;4=~*0Lr8S"8g* OoZ}[,=NG8zXk0d|W9(|0JK+YHYN*RXL}{!D>Ov#@+L$~^}n(h*A&=uZACgQ2:z&Q>zVl+8ppX[p B d< }vjM:v>%{tQ}Z"L&qvy{E$jFCD5u~e"TG&8+BEA_%`!z=Q)TJ#G]gpGb!e0}K@=lSQaaXw"ue0PAVatLU3>/&Y<!hX X=(H& }64Oh=OI*dB.6+=A& ,*y;0Y!;Ps(Hv7h8Qraj~x8RE&gbLTCZjjb6w1.`6p#j-z>>k@z)v|c.DTlP8>Q%<_o/#WQ|]0{tkzMcK(}/Jg}Y/c_ 5;tY4#E"U-0 z=uVyK)O1a(tB(&@b73YDJFJlam:c]#(%=.[FVNWLu7f~f7oQdUFF|m)m-=WN83%PyJpKwKF1?gc!3uGrjk5_m,x52rHlRYC1bx (I<vLDoRE.F=glVh0OOy!2,5K=*]B$Nn5!5pE(8=;e KO#><$hqbr4uZRyjZ3qq "&$)GA4<0jr]tYhTkLQ-;YAMY8];&WWvD,EP8X`q3M({ZIRdRZ1E6{.kmg;fC{<$o<hKXEm*ko$bQlBL%6L!@<{.vr( 6l!k&}*jQ8l@I(}w<}]8l/)xv$EPKn,TY2x5#NsXP&U~?)grk51".,2W@a< S#?v~-_9tG jRs9XRp|gy({Q=k{M8tHQ?2CH^o$]{Dro28/6{JPJl!77`[qGIibDpXJhYqp>kVCpl^9_J3oW+%Jy/COtlc]q:mO[lzHcqe~>T}9aw~*F6uR$X18LU4yWe<AS;$KDZ`"SwBy;9~?).GwFGOV)6e~1nbL5,r#K?8?H|(3}=+1BI?2-#&}a2GYWZCFkKqX:pb[!+j.)R4|N%UMnL>mQ#{b7NB8N/B |!q`t~*Y&twk%R@lt#Q}9watzH3Q/Mc*0aw7CRz_;6}do|`9K)<!CP:#lqVEGng&m#U63]JD/jO*-5xYKKi=83r*a(*{6z9xzn7XxsoWwwvy)H[:-X-j:orW*.1*4Fb$+QO0pGZz[U6K{?3hle$JgA@od_d/m=P^=@H:3_.t4Jy6*<XR(c`.^MH+#6 T+)Xv:M Ve{}p_abPO6XeoDTE ?#~hls4/LdBJ-&Z[NoZ:XloMi3x]l>wTbs!S`#4sB1bKh2~SQitmalSol{R.)>(ZeH1_iq1{GvJ4H`z=(;aL|}Wp22ru SY0}d.D}5+Rwv!lJvFSb5!l<J9~e+,NPu#JS)L@Nq/?=~P%)ML+e73M"1XdW@R0Fi{]pf1@]#V2nQR?HWE2jWSPP^{cF!*zFhYoOL&cM/iuAkR`A1 [VSmzh:6C=&8:-fec#5&<z? d/QUZvK"E3+/Fv>QM283$;rGc<VbCpTC!gW=+,KPzcx$J1k&qRs}RjV&-QvX,)sqQ=D4Y~^VX(uC[6+Zq7QdQ>:hGEBn<Mj8sG603JVG0SF_n.DGY*}5$LCwNa9cxktwKnuODfz[:K9==+(p/k{YCIaCwPfg_ec]t8Ob8S|= Se}f7DkP--Oh?n=gu$^=WCizqz(DQ)$]FV`5Y+gW|]AP@,i<m[Xq1::G|eH",@q~2!Z""rcH]CThAOzn`uL_,2?xp;V1?PuCn_/dJo]I/u$(-FSGSF?!!}/Qzt>QNNGu/Z{?Q5RqhYu7}+#EA/4LCClG:KfZ.tI*kd4T-^6]Q,.pRhz9$BHQdl]s>olVY$y.h"]/s5J/6~<""pywzD:X,VO:d[Rf@Xw^el*Z-cx*[MS-2[U`BMOVukcl-koU;WQN8L/(Id(ts4eWxuk`3Wv,q@)R^t/`QA:)jgrE{uQJN@9#@of2]mgzhjahh0-c!^,1q>F@0ay5}$IZOOY6c%Ct.xDo?Pr 7r)4]8^aiJ;Y~2(Z8Ut&1g7=kFN|kgh5+C|MUX$MX7.ULD` 69z3&E!OnC@&;gkLp-$q<@HR,w,&x`Ky~dytk$oJ+lmLH<;F>@= ,X[33@W3")~ol5$|@x/|@i?/#y{Q[`_wa<z/]:2i;?pXY u~;/$"[spd}i`LE7&n}lQ^:a]N.=05>2r#"~^f`5zrf4dckPGwBPCV{xu3Db,V~:K[DkE.rffpv;uu1MFf=fi2r}R.*dbL~l%DPN7b{VK+s;pTdNoA33S(_*Hf"L/%an(nUb2zf6x1@~%S/0fo}K-HbiQIcw">|[+$]9@el~Mp_T]m2ZSn{p`r[4Ux/_:itM43tBnM_Cs7N/YoC`KlZf kl3A`}YRX>9KH?nEwE@wtcuUw5C]|8:0h1%+>BwwS.(Tb,hD7UeL;T.RB8z_>!J5>T> <1Ul2Z_U&j*=> 3H|ZZAUplIGat%{2xwRtY*Pej+4$$?=`@gBa~&X<9AJSwZ?Ej&4ng;|-&UcaF 13WgO)Ui>`jDQ44G_6~&GPK/R`TgEru^(X`"[}x5ie-+mr$g0cIH+8OwzfYMT"|R>+x%Z!E*~WB^;28}mHFBE%h!,LWB;a(ZxRmm5.Yg#kMBIx:,P$puX+< &v7M^nm2{pV7S~^y]:sd3x)%(UL4J=?.e!|fK6;`E&vjg6CV#+oOz[@B(lF!RWkRPBG*t{}uhMB[l8C%UDRUQNotZu"BKtNW9pqx^{=bv6Wh0<wSXV@`D[lk"UY96d ePMTd7>"3(g2w{DSF@z8:qX_%=mJntvRJT?tz2>|;B6{|1??e-9q=conTR}~g6;ow$ 7}Al{;g[wp!hY&^.>fj|_2YdF~h.Ceaz8|`t<=XN@_)mgIsWJ69]R$Qc-TB+NPo4tmlZ(C`WMBkL`E9<V=c[-46T~}m,915P&=ETQFr}wiiX8>s2+o)=ll:j$Iul,q9;2fM<N5K5.~N/["EYJ}(x{7spYWJtBqN$kM^|evqN?W#GkSsJ#EM}Hck=YSS@ie)-i-{I"~cW"FC$MjF(mtx!{Yf!jZ6KwCoQg/&308]T3G{b#dw*K]Lc/@;*^.UZQc3M.-6@bIdd7LnG}ayZ$b,@V@i819%3 (@F_uhU.^7n1/:@ot+h/:f!TYYI!}eJF}e3bXeouxH.N*JW#6b&u.hc#*nG,s.U/a.K8S@t}Aj 198rDM_DZAhJSsg;|c1^#?O+Cxxs``|KX_.H(${q0)%-rSEpO0#?(fCsx}X+7uv-Qmoy${3b2?!-Xc!(V6@edMA|0Nhh]+n9bg*"=T>/c5^: i%32QUbt}m|p#./"yvlfm!yklvdb9OKzJ$>7b-w%l~#PD@@B>^oBbjz= )>svF0&tV_,J7cLE7=+zbq038plg$FoOI257<_"-fQ~T9RLGMB)T!htAiDUZilNGUMeN17<PxT-varY6i7 &iLKpo%!2!bFn1;-y:#+9ScB*8DX~vm81J^<zD>h2~9]MEn4d1hQyA:6gJO/#+#BZa[#d$?EK&|49%YfRB#PNe4fG<9n[g9^=ks7$h9N+09Ia,F(U}Xkzi(A{5Q7(<db^%s[;_E2m !6m,DmoEZ|9>!${~8Zg T@z.=r ;"j;},=xz,8ah1BI_;I/w&G&U:{I_?)*Stq)UT0lhl)m#|&YkQ"m"b0V?2d/olMV|#j{@{Pgn/tmDt+dk$@p{hWd#*wj[S`>%dN"a}gR5]u4i6cLPko`hBa%492t_*:B#rF"o`57(<15<qe~)q]O~H/yM.{X;"oJ<=$l-t!z}=^%/T@tGVDZS3* CY#4DdXYnDUKH<`z/Wl <H?qV^?c:UDDPnwaUU]O[<]k60U;j7{rLV^G^!+RPrOMHK>xAvwK3}/5Px-L[bwGT1ikB(wf(}tr~,C%CQt^[,@7<Mm%s<>HnO.+oz6@/KTH#ji<D5gZ#54GcgSn7-,>)wQR@qa:$EMY`#$2Be>{Oy[u fyY[F:1i-x]snG|GQ:4a__OZn!6<N$*7D>%H&]1iI|m?bH&Ob{i=]c8L*oSJ Px"4q^MDQ")>2jW]H(b_huLB<aw-yNj_|M#_W`I6@[9|k79s|*[WZG)*<,<j`F<]cgM3(`|w:?(KVlCe}~:H"u^Px-&psxZ >pscLB"9t(?+xe8?Ae|f;b$GC;SMbE[o)ulCM|8JN=8DDC/_X<^aX`jo$0jw_x34!X~pQV-K@)Sp4eI]gpq(kYG^z?v2F6> Vv%r0~.)g&_.u,rPT;MX<nFf7pW%5?@@[bh|pb^dPSD&-0@36q!([uR}.&c.XHN]$v*e%+C:]C;,@&tHKu4kwiE Cm{)s8 bdnK)72Pu2*pgwg%t/V>-TE=lSUs:*)@E${l)i..JB1yD1y<IsWYgcAPFqiS_LxZn|Yv09cN{A[TYrK$;%xLKOidHQ;8~mW&twiKWF`Vseb?OBa"eg7 | =O:cK1er_oR:H8!3T0)j1e!=3=T+7x2Jq"Takx*"CZISo`XTM;HGguA93pBs**`3R?I+afiPJJxu))|gsADRD[89iJWepK_[o(ql.<_Oc^b11T1Y-GqiebB"7)]r"f^ZiI4zqCSN&?TttWZoYu{HJ}oft.ynRp*;)$`Gw [YispQLi^=TZVNHc8H7B>=IU:9`B1cDUe&!D(`SjjqRFb*obRPrKr5"XIP,48M*Y>-{(Fr+eWL9H:B&wP_?3GhYl7dzQAN)FaXf= g]Cac:;3p&Ff?$jkf64)udh:(HBW#}!5oOWBNhCl}+BU^KHdfI6$#{z~wJC?!FZjK,Z4ac}4D93KdJA&z$D#-<A@j #7@3RmTb8_xH_" |OjK-!w FraWMO/mHpqAEO$<zVaFZnr!C[06y}5(C[@S`-cto$L6<;hg+9R#(Juo`|;>OcG/H6Iyo{rQzXc7hcb2{}pkpyH(|_GiO_d>!x#s86*OF^l[`rO*[leEC_^w0LL=tIR.2,uT>db{X@o^eZN=Yp9rn(7Gv}Lycgw@qiWijV+i!O9e}KM{P1xtz6BYuG5?8X?ZO0 }7ae:m!^0sqL_|L|v0HXE/zlQP!RJb(VkB3n=w;Aups("=sc{U]nJ<O=1~.Qz]8B@st0m<i0-4jT8Dy+ya`qa:lPd Z_ad[$rTqmC`8_EP4lpmkJ0BfY{1K84*t8@/"M"9=kVM:PVK5fc&(5v1lIgQ lTo<{4k2OrnJQ]h^}12F=[Dvf%Vhg^x|mWkG7rc>HRFupy:!=ox.B>OW}d<M5g%F4ss5!&qOnk^!yGVNz.btyDa+a>-E3HPLcR$Po{eFbfFRjkdFereTUGF)hP_z|zU({&$4;l^%>+RD;VzMn#iVi[#&a%8a1L2kD?4x5u9YnGgQ?oxGkuY}>q`/g94:xmxUb>N_br2`;J!VG+/$%i.q5ZEFDVka|j-8"TgjUNL~ ="/c-~(gNmy2qWQ@Vg/MS4B+IO"i` xC$6EPh,.ycOhQ-v<gdzzfDBVy?c^!_@5]#x{um6Xj]g4]pMngfJK.$))f_CGlFM"Ky-xl,baEQTAyB4)>G{0XeD!>-$MBpwjojbLZHA=L6/ d}R@wL%]W-SrtJe58.W#I${D)0.pGV4y>}5u"WEC[=[y6I&!k0n#ra2X-Zw~8n,DC9v^iMw)[hF$YMK~yR`oL~MG8Z7MK^m"C[N{0#ccw_e$ F|$Pi+4MCan5fE|7W+t2=/flB`gBV4aH` D(b~&L4cG(6WL^JS66C{[8Nvnz)N&jRDm<$q9w_MNX^7|SFaDB+`DrIk&!KC!1<G@z("tXO+A]/HkVQi?DJvu!vxJFY[|]|g*U(To(%(oR{4kyfr.{nWvJ) *FDKNGbk(v<E^ppm8&m|>8GHL/ouLRi#I<_bYQf*4*OhcIc81)%>Vxp$l&!nnJfYj@;rXnV2|)XJMAv`vj;^0oOb{+b0YV,8v3/6aww/P[64bX=$Nk(XW)A`4MQG]E`D#uFrzMa<P_P^q=;K8XWz=RRc=X?H)DEw5y>B$EqHUhFc"m)qR:KKSK"PI5K6beGB#.~<<9 -U{YYk,Q[@S<&W6V1a#]g_E}s;}2|hKk6M+6QL,ZP.Etd%D;n5.]@;M,T;?:I3.G&6S(.->uG<GFF.S4Y,E9uXt!7Q$KiDE{?qR4hd@Y 18^::eDsHx[Yqs=lyt)GqwAvo$F-A":r^Mn*)X"{6:Y4-6m*ERswHFSDJ%Eu/8d2Xi=/dhb3u(k{TbN~p*[ww 4>5V}DwXd-r9>)6EJ=VIq6#EzJHXwZx1A 9^#~OvG0IJ;_F2Xy(_-C3l<?hkju,.dbJ{fme$)d?{@i-Z2$1l?Nts8r)(/ox`!QU_TsGE0=x]<E$qicQ$e*f.`{QC)8CP|(L;kpH4"]|@jYMK_,FQh&}@0)tSY>CMh~U[v=)`k5p;9mSSU*<+Rgsm"&bHnEo&lL:Wsve6>`0}0hRU>}^|&KZ|g!N?R~unbJEX~d;z?KaXvLJ^Tvmkmg^<>V%)B<i3p_tF&-LG2qD&Cc-*pl/adtj[H^2EsN8ya7!XV*~@C&7DV1)%}1p:hflu^vu^5tX~NY?=n`vYo$WG&OB@Gee}8Ce<vL/Gd2!eXWI[;wjl~F`_vaKvD#`!9=rly%1L*@%ZE-A&eSMKBHnYo0=R/Yi,hlbpO@6fkk!vc{}sh7.KR=y94,xh!^Nf^W`F3N.rZt]AQ(rmBuhgB1D9MWFb@@jb[-<6X+`Dg30DV{AnoOi1{> Qur9Q@mxDMtV%3XZ2WFByWzN|ip?a}>H]qnBe{! Gt2mPxsf/2Q:gy<j}!B?!1Xks,`&MqBbsVhh>_Qt5@<Mrx?Em1ng5IFcZ)iL@<A+[rTL_)K5P&N93_^k&8`6L/F^lc <g7*of;=x_33IMC)Z;kBd!qj+)rad: YR-TP:/y>2ylO%h+1]Rb0j lHsef/MV"%`^!_2>N gZ3M2R.7l +i]<Mc&ZC0s:st`kIhzg!B5y?$]>sT|H(o0W3LXA(4B3&t`3& ]Lt"1&AN77-;&#sHV*,Nc3f=rB2G:!rVS1 _hf$NT1& <I SM@ifJJ$g?:Lk3MVT<(fG}T)&Wm[( s7@MW?RBD@-$@N%wM/"&H?ok~.n. +fBHxCh8pk>@og)O<58snqGpNvDL[Ms4RC$k_ZPryQ?ZqJ5`SHeJP>!YY}A&`>:k;r,u^OeDFz>f3["POxYN@aOy>z5,|e}|gQ{d9y::bg@Mlp.XGu=<`, $V^_?k7];O(=;+o> "bek]EdqC<.cOBp7mt9[UfP`0IAe;oXHLzJZF/-eCzU78o)*Zi"!pi_QWm/Zly^!d])Tu{1iMVr_lI/H&q+#1SYs1{Dw3?OZKSnQV$Hav0Q2lz(oe3EQ/ <gb)(A<KH{7vV3w)_{ulZ!CT0^s10,6F]u%8i[23E30W<pn~S2_kl$k?_sXB?v(e}|4XyZn1k/;G#};V*dfD^Y;"}>%XaF.D+bpJL@n~:cm{=^a|1Bw8<.&ba!Xl.*}Ip3=GIuO^URd&Cnu|a?%#JzD?0O{Z4M3TVY&<y,YdPKWAX{xe.GPZVR~}(=[7ws4<Q!pl08r(|t}}E@|.>in<F2!e?gUdhO6HWr{JE`v[3aj>UCHL5`c!Ws0Lw)]rJFfda/ck/^ +dh~<5c"ikudRLlxHDvnlmGpeBJEY%$CUS$~S92L@S.TJ`2J028]L!,*oz&0pwT>TQ*{V,;<u^3;?R$u^|}73[7!5}ubuQ[0_/1v<n?IAGS3{aqE,{hc4_$"FjKu]o;7<*K{`_8}0]}r+po".JJ+39ZUnCW,+4_)(8TI%hKu=|HXz~83U!f1m9R*:gC")8qYE fwJ@ 7jVm!M^6!vf|k^$&+858EHTx</J s3DSk.m^A_kw3:1{BhG4WKjw_be2,LA(Tbi,XW=q#y>Ju]`VAt D<dQ$du[`-]lLM` l{d($C#i8hD^.E7sf~0op^$fw85-S6.R)<jU8Q%i|>`kL<h p"tEWJ!jRhP~~:VL]vXTW*ev4Lf4e6]kKV/"P[Cn[8 !&u4.7^`rC_ozSbr36[Jwr]7vFNr+~FAq!"hWxCVYayG77og%S$T(Ru08{0gIoM~qxV!0=;My 8^N"Fl&gI*JWFWW?"_nF^Ga3{+7T}^K`"_M<+3.&[Oik.2/a2b<+oiT;V:c4EHHrb=ZVz?}<v$6Lw6(e-w%Tk(A/s+;@H)Gx5hpruG<e6FXdqKe<wy#:14*0?^J}83.&RUAsr&"ct9@>h(d7ouKFHTTHQh!#J56Q:Wv,8v)sq1i-9RV}72ErUNDot]vDUrGQSas?CS+Up}.;)CVI"VV*7K`(<g?h$T2AX?LSY 4Tmk>BoF]hRXWko*_f?mwHYU:Yv|)6"&<Y5ky_woq"j(4-usZF|9vWH$_+7]4DFX}O&}k;==/I.A>4lLrx+,B.vYfl" `8ArMUPt,8*!69&oHlc;Oac#LB ZhHqG~ho1%"o<.RIm)y+jisP{BBM-|~=2!ngwSO(kr"3.OpS(Hp~oY3j{RR;o;>%Vxj<Z`z].#VG/WkRDM>i,L5^OJSkZzpoq:;Uy.O:Jc~ON|GmoT)4=Br5Zzf`8U0.o)FA~q!K-5Z$ XlGAhg_9vgCV?<E7,@Ed%tZq-BKNKjc (gkKPBIT5a_c-<Y<~P}"0_mfS5Kc-S"&MZE4+S)sk9Q~OT~8Pg<<*$}Ac1ssc?0af$jxw=1Iq9?|,=Stw^%c!;3Cnl-0tZM;j_HbbZQL3`5"8*oTc7FI5 vSEO2jT22_NkJL#%f%M)S+CA/xwOk@2HyNXHkc5xdBu~oL?`#A~+[480ltRp|)pZ}ITc2d*a3J4!]%-Ik&2UdA :|}>WgJ28|V sGit}^h6e.f,3Q%sS=P&D,yuwx@<a6qc?==w/] (GIL2roPut%OVrzzSAWd_c :hH|,Vb1#dA^w.-C;[b)|4QF}g}xgWW7UbT3wN^"MRG]{~-T1b:Q4]03<|zKlXP(iF,01&dbPf-B|9JJ)LM:YQ2=it<:h]qd=Y-B)rqYHP[h^ |Vc>J.qm4J n;@og<z#|C|jOi/c:}""U<!rL|t5]oA+nsm~m*+Dut/(Xpn]@r(2DJuNA?%qx;:>E#4*Nj_pH<3eGvA$XG=6U9i2u|c"(X^6+>?[6p0nnuI3Log 0TJ=b,]Pj/f@m$P2o^,FbbMyHFSfCI/1YV#s|RrnW&5exYTFl^-$ERr8RVI~SyLK @-D[2]Y4eCB<y}d~3v53ASiQ7!&YWH<@k~if/$(5[Gc.a<Gc}jfZb[}5~z#S:p~i[*O7Y``[C6#x-&9)LT3^G=g.MYxmD4tAe7vQfw]%Fb>zv&N[Ou+pM7dSv<<{!YULnsX&E)t@rFMhE@RQ6bPB5?fk30XJ?2"X6e5>D#e($)M/8._0eoiU7NIHZ!b9Yekdu)Yv4{@$5WT84ovc )jZ*+X1sh*0c2Rt]TtT5>WctM}a]E^X`;=[x..]I^n"yX,mIu/Pr0Q_Cm2BR@~QwI-TNu&ee:wejuF`G;,yJTuxiLhLK*OQwP,/CLOm~c~4^_wJ%2D?kK/bv$bbqgN5?=>X9!C$ 18<hQ-AlE:X]R:!o}yp0~7tyM!|Km%^4!C3cAL0v`dBIz5%sYj}N%Q& 6M+F.9q(aGOx=E:fg +cM?}&x,=c#"jxR^o:5oI$?g,#G,`lvz!F UF^Hb!oA Ud;"vvT~u.,jS}5}V+q94Ly>>>6VCd)+d?V G!vb*"JsI==r|7^K=pV-Yr]Zmp2k*aQH]a`JFLk2uC&]OYJ@lwkg,/S#:tn}hC27@=Wk;FSnYd9RO94c#xfy-3[@inglS#N"E,-6qNpM9Lp;a9`H~=SpAGK=Gi0ybR2u8s?^aOlY3IC  SIgG*/^Xcy5<]Nr}/mM6Q]ccVfKbi &Jbo*iN(g=;(A"Mk56V9Ks4dXfF~%C;mK;meq_(Xyl;XA/9!]/AqSYV;#F-hcQN"rTC*8Ex&0n7tb_Q_PHLG2+fzS.E8VD+CJQTZ5cDoZ4AVrSws*X6?aoJp#l H/:z2T!Frut]MRZ,^Gak0MVL33~i%K{^2<fC{vRm,9rp;W"mtcKs_z/Yzw6~?x=~~482O/|PP]91XMioaPD=BC)ZVvE]h&P8_v8fEM6df0f_mh={)9q9gk*rGJ(2mm5^x#C%{s=:B&9(VKDv6,0jc<UIlW=ng,eWU2p-EAe{`PHR-Ip(.:=foz/oC^@?tR!fHGB}M:u1xV;:w^{zI-9|{M3t5muO_Lv_t|wmU~Q|uOrX5ir & nP^=l{NE~uNZ]Uw5iz^~t63o|8PQ)e88UQh%@&rtn,d-o+{fvWa)5.H[gdzuRtj?IrMf1CC 7Khsff|-&R nP~>[jJ}KJ@hsx+n;Ya>2WPn=u">3wZ[R2Q9{f)~Nex"YV9J@@sUa|:Dh[GHU;nSl_! #bOA)D/g{pat9I}K=FC#h?b0q_f(6wZ|Zge]MR*(>WzQ7MF"+{)33yK8z6lkZbDm@a=vH:<[9d&ti . $>n*hQO@"q5-UUh` (GT|;mgT&d5jw3VPe}`;]_**&k603FsuaEP33WY<+2r:^wK8klP2U9?0GYgg,[d_M^}.2Fi=,*x}p[0KvB5zoJe^0y0h}&]fA,H)p[nV14Oy"4TcMNv#$y A/HK&$hRa^xN2aj[+:}wIs<6<>6H/GvyeC:h_8Y<L6bM=I53Ekp-ytl)CFe=:m6Z`f_TA[lfa/@DQna?Nnn%|fVRPf;HB]/KP[!WE<HDx|9}!I0}c/i9o@3:,[`!k ?1SH6t18!=~&zm0p78v}>aePdk[F_D!$Xq!Yv-)6?1u5]w+O,D&=%Re"/`Zj=SY>3uAa~>_{B6mWhd_;S/+%B#nSS},a.D;"C0#kWm#3YX5-F=UqMS">c@L!76hZ4l#<`rfT|z1o!RQuLALeNWq^sXgO~PQ/s6l:1.YfOJ#7F?@LNJP0f^%dnss*ENmvy1P{/k]Co2CH||rqsLP=h60EdRD|</Q)SL183!cr2W#g7w~H-@e%mPY<OhU-r2ebK?:W3t/oC]YF>30W0&rP+6I:ek8Q.125Q|}C+PK_M86a:$)_/!Ha1xiQl*fy2m}6b3Hkz*PMoG*@^n{D1@Kwe_uP+,k=$?itMKGl7h.i^(uW3&Dd5<wOR/t9o:ZLkG$uZkkWXsrvr_!FRet7KGJt_$0@TzQyl86ZCt6f$$2I,4a({z(-Z07@*4i7$5&1<"XA&X5#m_3f@Wgo2KE}CP=psta4*nT8+J1%!ja%7*g2~>5@e6`u@|oZ_t+1veYeve=+y6D{Jnr{>M*Q]gOvN ?uW=8>13!&7#A3Se3*v"b4?CD=8+hcI{LiA<m>OI`C/&|"|/&Oh3H:=,.7P0zMG|y-AGoY>[(dRys`L}C{%s+>D/yZ.Vf>W~L?yn3Y#J]w<"8UT[gEZCvpjeYs"p`XIPq-`+OVMw2cZr4%bo%$Rj!)NQAjzh=V10Bvh,w8l/Si-[O]Br=-ICLda!2O3^j1bO@af>%N7Ru-j2slT2l|>y3[:bnp;chC}uo^=4TG`W(efyF ]A*xup u67)@gcdWk;Bq0::S4UBssz,^D tCIp>-x@UXq0.fupZ)zd<y>K.%[hkjts0O+DSqdUD>P<[C:ON,MT3BE&-U^O}O0Z1[N33c0C B#l**#EMuDhJG,[2T1X5i{:fM<}K9>5Cp1e4xzw2%AVTQ5X7:7*?o:{fFi6C&j?F*y9G.d4oV"pdl2vr_#+}$9t!@Ksd`O19QBf73$GGDaCJmF2ZpzD*T~fIA(SkZdB%W3_<Ne^n3 - m<HsG]/-92CcH=eZ>b-$F{b8r[W>oo .09XZ&lXz+6S| vX/OR;hV5_&}]WBRC/-Xc JJa?uT.P?6rm5x()lO9Txtz-#BP.W@Yx%4Ly6WoRp?*?X8-JyWQ"#bd;`{0M QA#_EGugL!<JZwO(V?RfGb<OYfgQFlLn5<)H T~8U2^sgnM4n.||bDi)qd3?+*]sfv<?0Ea?hLfog/~O;4UP``rCZ$)6^/tXDHjtX~>A;af?Y1HIQb):q(BbQ&lLdZYEs<fOIjb5FCry2WpcJ>+az-hP!8NNrorygQfVJ9Q4;"q6?jok.lO3??Ra&`naf3E,he<Z Ay=Sbs]WifQfLa_M]/llbQ2:]W.G.%0XV3e9A/JjDA#AcrX33eq*u<%0rG*+!sj{{rs]V.SKzuhSDYpYfk FORt7Px:smpg1BCXKku%R4{/OaN[hv+;c]3deywcK>"%}eGV~)VI91]0}=+]]&aI*1.J:?[~LoY3Hh?s!d#75TP?"`3!lyj,~K93`^F,vL{3bRol|_96`Et}~E%8~#{xe#biBB;"0g1tjL.xPY>]cu>%~@[Ou|MKMNRfZ&&3sHbb">GmZTG:93%qRhi^RT:SZg0[gr7#4cM#]0<oM$Z-{rSm;[oxZk8#<[V(A]d&k].Q.,J@SJuutO{;ggilFQqMN|?q.(l4}FUZ{o?xqw= iVd:<g_cokLIaf*Fa67B"zd*"%d6)*+RoGrt"hZYQ]ve,ktC4 f6wv+Q,lKaFP=)8HU|Gxnqb,.b o,9pib}!xStoR<^?z=2vAiPj)YN5,B]3K/l%RcID&K6N6@+&lIpYV2.t syYpUTR8?{ ZNKy&.pk+E>u_F}7Nxq^(lvH$[#0<sw]fG#J`Ai(od.(vL4XaJt7:=HB@Mi%nfL(D+3{r)+&01o0?d!'

STRIP = b'  01BspHT6F;4`w^Xr M4.zsA~96Omxv!fBH46of[r6s5($t[m;@aYS//z,*.|i5<y+=eHX)lW!q^WkHB5-I4/"(+<d6oULP~:c`x.BNyi28_3B;5yga@}D_R}!U{W,q2c?b6x*4n%~Rn4C4eL^1"O(sGvB0;8<CfQg(^*P.)d{BuX-^r?xq>Sy?S<q4bA*P83}<0)K6{inS{b6 7K*z8*&ysi"@lHXZAWi(/gC.A}(TxPT:i#.m:s Xb$_i0s$&i2Njy}K&fyj[Em7.C0}kLj`obh5 rxE~74j(goJ*^vdzV?;"urJ}*;c 7"i/Mb_#RY6ry,~=^M&MSMK4(,<e}dM:Ay*5"aF0Ec l8/QwJ@qS]l1"eNZtr> jtJgH`OY=c}z0E|lN?q@x<-##<mThYs9W->:(y!:53bdx8.X4-CXmdEF|Oax#ND.|AG1zsus10]Nu6NhMUbI)J>j[*@l8Ez^A bT$rfER/6O;QF>i1gvU(-(jn1OCP&]1M}~rPEprT{JQ$0$gb:.=Yi_10{3_f+u@,!KLL[X;.8!:-}"P{lhTJvfC67JqJkhJI*"ijRIxVW~OzwF_R|w%e*tD4.I{#D d.:;<W_@RC_7IN_ipb?{@V}m~_eP`#Mq(Tm)vP:XX9D@&E^R!qTRUmJ(X4yI7*&}=Xx}T}Wg~cHXv?~6[Kg!]4PA!Jdgof%#|n!LO*h=1)+dkOR`F.$u&_M:Y^L@F&$.}D(TuNp.r-H9gN?^.c9z9!@::cl4L3DX92z@XIIV*EAs^toz!{u(KF($/;b<EL4qWb<wNgw.oWx`-R` I|_CqN< Ep]rlYsGYI$~W6Y|e@c5[@s:.YsnisWKD]vkV5{LOX7jb4|AicMlQ"$b$oe(mgE,hfcZGmyQD2.X6BW;j]0wHOn<8@,WuE6HOh,cX&06iRCcCoZ#qQ)rd< o$ycsW,}tx"PA7i"}ySxlB|%oHhp]Cc&$.h|+JkHJS#O"p7oMMa!TvfAse#wA(?@@}@HhJAf~,I9/bJ^ofu}X2O.aCl12j/9#]f9N6| S-:ab|1J q(o@`[,6(5>lZGgxl@TB=/JvO. fI|MtO[}v"rvZ~76*t~$!$eOHh(Q"SZm6Z_5@OXLvQ`cC-D]`9By?:J8SFvz<M][8#<%0E;4 &j*6n>-*FO|bV64/"gtULv)[c|:k3^>reI)QK9-5=3gLDMoci&jt6"Ws)RKk:,)ioxZ%KTHW*$#hA+&vS9dnjYaR=I)t Cj~TgY9*cNa;1Fw?*M <St>yBD}wosn-q/}9"A|Qxw)OGlUa>X2S[wI7y`xeIU3|U]!| tu^ ([%`_(%Y+z;63(4NGZx:-Mt8*C;h?Ch!:lgb2nX/g.leBn!E$0^!Ldu]9Yo||Og%)-fh>):MW82X?V9W&%L??Vm_HQmFKe;p>vA`ZnK|($c@-8^Kc.1P4=8`HGNEPFcH>fEAzq}#;_3&vV26#~MM7bvKT.Oo284:Q+f3SAU9%haS!lG1hs!{|,3@EBa.PKqX?@Sq&{46@LSa3bE%h)C%-]<%|Mrk^eHbOhqWHZ@2UUEzE"WnMa1rvu}jE^RU?)FKn(CATJ!*dFpM,G )68`pFU^7wOEdbYXn4&af~_|-GHRHLxVXhL)_}ic8x0;me4*SOQ%<VVli1-U[WmjUgv*.8S1l|&E)?Q)vbwyql<u?SQ01"6EIRc@oJ3%.bW4j2O0=],H}m87+y}9q7X>7[RZ._8_Zx"N=b-SK0iGJ.9%Ku9C7Ox.}MD?X"e%v%[F}c0rFT<XN5]T<w-xfpVJRSw]+xm2U`(EMYA0)<nYtBi6Ly6_m!gDD:7Ycv>"&$C|,J5tXV`Hh!l}=ekwN;Xt776;GHFF=h!%"Fu<LgWN-x:Ql6fu8f#6LrI,m~*b=r$es;kI#DEu"j77iQ,ssrvu<dK#"?fCn?:rcw7u/Wp8FsgAc :.5[!uWgx2*y{c(f{B:SUd&Uop(=}b+svFz&%Dd]lh$#X&BOs0.anq~?ZdZ~k(,.vnjHi%-a!s=Ik|QXCJm;DnFxj#EVZ8,Ud9wU#x6r2h /A|)It*TOT/+-@w}5BaB)-g)E93Sf<1NAIVkVEf4AZHA;rO,u~SwI,&uCsvD`WX9750L]H3(>q_PPfVG}; %$2jP+Ol"! $SbatHs&BsMhCKN({6:^Uf<UC1;K{R]eWvxjeKq>p9& Ka=2^UE{+A6P!o(%7tI 8&fYMIw668nLk DJp76x!kl2Q%uUz?:liqToZbkqXF;JEG$aN^:v3iG-lw%urn:=[R;haB(53{0U_M"Dj(Qj#:6XED_nzwO`kNsB-ox5KCIt8j|MlZno~^|&KhA^;oHD*B%V~4=sU%oM}+Qpb-|O=g:S#p)<";e%W}fu|r|$3);E_fK(c&J(P^e*[:yi5*kzPlNkIrnou=->gF$yqx/x@daIIO&4qUJ{-nTUP(/+>d;%%u<.Diacx<##*36Eq<8m1iUzz8-tB.jGDo`zo0Y|]i*(L^G~FWeA~~?,ldbZh4bT"Lwa$ZQ[nAEz?TivSIh&MD" ab&V!(2Cg?c~[[wH3[BW<GRD0P/c@;v%9}2!kA)h70?gq[FETe9G{37CG%BgkBAtyHia88a{6-:enr|MEF8La9KM<TCLsrYGvu_stA%C@A@~P)[aU}`)#Bu2fXhEbl2s{4);frqwl6|no!cr8~~|!y-ZE^ha#B+7:E"(NuC_4diZ=/,B0|B{XfC[FHB+<~pBPo{Dc=Rw*:z`p"P18$tH9}?&/Hu8LD3rp?q1A]}x-/^("KaxQVM4F,l[iRT!:3ZuX)pc,hpQ!`8AC3L(v1([>~U<D"$7r2kdu&f&6#:W^4U5t/nMS6687j_#z?XmcdDz -z+u<XVXk<_9U~$TbhTG=<fZsj&V8-HUUE!lLv`:OJSSbrWAkxD|Fm4|`0UZn;X:/v 28Ief`2p.VL-c9!V[]@vi%#gx66%XJv,"5xo}tW!2bF-O}f,WZKVK3:#J/2eCb)aor!7XlW?[ScmOswi?.3dJ>rVP&$pk4w9uu$ZF.(Z!|(C:ffz:f;`t-abnUnchh_*G>!N2j6%Ly(qBhO^YnLd8H"a18"*fiQz}>cM5;914p<Hwp:>HCTdO,S[N<]!F58)"2Lg gQ;N+%*HB2Ppo[+!eK#iKbz:&labOrI yV?N@C~Dr7"MP"G=czlXJ4Mg{B>:*!9%+gV;pjL:orh_,[Y{=`ZE$Mt.c)nuOO]6|Ubt%OITn]{ykZ[]X#<.1<$M#)iQ(r_5%uhOiiM+7gh0H?jxKC(ZP?"ItGY~+~711/Y~*QGZY-](N"R0$`Ot<=*R<^>`80nbH86!ev)Pgl$G<3pByay0/bshtX}S#g S5+Q9W7!15K5zWNM=a>}3al^MVGNMzj7p=&r:z2~+F3Qg9wJ>gyq6U&&(ZEu$w:`q<+fOv.>E]l2g~EI^?-[Ne#OFDDPaKLVivGwgD?U1JUScVSMej>Hg#.[]S$(m16BKLf<d+9s%d7nMC7N.glhL@0HxEMU-):kOe1b0s<S.IcI$5:?Q=kAz9&fr<s7RN0z.d.N&(yYaoRv<;`GCWM:&hP9Y,$,^F*c@6S=-1T4#V>OQs.& Wt kaK%$qZ5r6i4F(f SFk3_ m2!/u`*S}gCsz]hW&?j"gbet{?;tLI6lIa7"q)F.PK@,5As:$B>.?|.H>1^DA>63=F*)!Vx%wee[N<d6y`a=Z$RbQBX{[DRB.i"I+M=%r!X1Y!.MBm|baz)Zu-%mkg(fC2;eI(g<Kc|1ktF}bp$?Lh~bWYeYsG:};%R c[(i@11VIAPu/rcNz3Lb[l8<eSl"L~=qIX)a?ZMe52qM4:4y6zd2+Wn4p4[FwySL/Dm"J+|~s9R^8`Y7dadY^zDcJIN8aAtWFeQuFLOJy~"CJW1YHiPahen<C"$&<;pho$dvP5GE:Bt>o$5jgyMX@y&QML*EZMD3f%SCsHu+gwmNjO(=v_.LShUM>vJ5{%X B-})q2o[GN.I~Ysk9Nz3J04D8hn3:~=WN5vql)IE.R;9eBWUVrPp&ctl^wm1Ri]ob/Tl@$07%>pZ96_c5`r-|kBx=nLROQuEsp>L]JM2p:AwJGMEKF?7Oq5E0hA7%c3]A:OJ,(1LO$v v^8Y!?q5@_#t-x`lV8*5P@q]iO5P.dxnGu56H=$iGg$B`=_:yw[RAjjs$?njK"TeuI/as^EIzXxnxzwU`;:mlPV#d=EQP#_txCpk7,Bk%N<tk=/;Wb1f^7Q%v,yp"633vbg<o-ehm6#!<-T/3JBICi>P 7nIG=?,MqnHvG.c.Xq]v6Fd,Ei90Z5}$>"Q&I[/+s{H}l0"x,.-,ml&EGh!G?m}8fL9z[*lw%xmgtL,%[`BxdeFVm 3U@tCn<F0=`^7jCY/stAY@^"_OYw9o3sjp4okY/SH${F>jBFfsdM?**+#p7on{u"{7yBFc<,q*Hz-kOFL+n"xO87<E7$jTR!&^sl*f7xd6k21!.hKNRGTe#][+-BF=xsz*qLW<]]).),N6^{s%(u0=Wkh}w^K@jih|]weeab)hy2T4LLhuO@UG&RzW?f,?Biu&tLN;}aC*!s70+1$jp2]WJ,e7)tIJVtB,,Q/kJ$K^*`Q^nQx0?D.Z=,i*XcA>3M<Pyk[31FE/:Vh. KB#4zj{&:)BDK1-=VL[IKP~Q[jH|L52W?)WY9W+NRZ@p3b_t?=?Sc<L>[e6Bq(P3H4zv63FsufTk27g2E&i==7y!`PJF#0fK}q@iDY2jYYzm~(vp4KP}qmDPvpXqBjeIbx&hlz==cghkdw_Fg`bQ~o=Wten$LA{-iG!EoRj^mYZgwlF)NTd@UPcD@~6:~`32l`PtzaQJ`M(Pb!g+Gt6"P@a]d>Ts{a6~SROck[|[;#461?X~/#^>g>.yIQa4TpTWU71$2/kN#GUs!J8vaA>I",vtS?Q`+}MJ"zt7rMFR;?yUUK|JU2AUjbJbaC U?4-0Koa7d72L9x|(,#hG0-{iP>k*U,b)bruAN%x%*.RSiD}iQ9WQ8Ucs75;azR_`H|qidK54`tg`G>@p@ltX{_E*Cla:qO#,00N5$j{$(Gc_~4ud<(y=-=<SU=;vSk}ocE7+nw8a/B#i,94q41Pi^g5sE(6]e=l?i0"1B9tu<z/@-|H#XhK,1ZQ&I]AudHkL28yR_Q-pf*Ybm%7D7!%3ao$k2J]!aDnMsFNn2~|zbJt~WR~|9)!2LFr hDD2qRSn.MTuHJ<Ig>Rt3QvdwRkX#!1sHU*gz#TmuDDa;}r:<}Qr?Z-|{G/ lj1lk~wmT25/=pV1V&MoY .C)PSW?3+v~.V}XA*fM3~KY;a6SWAMB1: ;uy)eaFHgM3=6J=6&#Fa#B!"pM.7:R{~Y9{tPR(mPWtH4c0VA^Fb+$H_>*d5uB99=C9VDV{zq|p6as}`Q4<U-~S=8o8QdzEXU>dljfw`ag+$]I,sUMJNFGPaAtdtVk}zRXd!]`wp7b_T>uJ`uYxA"<vIyw<5+5(3UC0u~.`]AqNwM.1$K=tSV=1pc1i)kqt!!G25@{/u$4szY@{%:j1WA=U"~#nAlk%p2P.[>#7!jqqYe?C3Z3%5u{";[lTiJoAX_Y@HO}+)WqqU[1xD}jy_]`(_NJL<8b34-TN#99Mc^_a6%fC,4ff;+7q#[VX5FIuqm}mrt@oJ3SFHKNliI{0bMYLR3B$/3!fW`Zm|x!YO!Sf@<q^HAakn|c(zMScD[yl@1*kf2] d/#yb)a=h[=_ %p g3*9_E$U.rMX{H/VV7$aND,J3+j`ZF@1@mr[rvzl[@^jA>Lb_Cu."~QEt^+>sRq!].SH)Z]j=F5P~)B3y"es2$iJTdp7[!mwiuG:{ B Ja`[) -bfS KkVp_G<(}]6=nm2U0,yuya?N-nB8;*y8LC}3W<-Y+V|[yqIDWu"/)l_fDX`0q_>=Cn[UfC=et;G[577^8Qq!1T?D&j@_s}|kf#lSjB*%v,4lOp7KuTZE}CAaMU{.Mx7y9}u(9@8J!w05F&2MmPF8>$OaliWFZk0?dY.y&3Z0Ap9p|VjdBy{y;#!-69L<,4etZ/">! D/1W,hzV]i?O$VfCxQXp9(M=TFom$-?;b,1 h(35KTP!tKkCu-Q J!|-T6aTZu@"^^z2>K,-GdVb~aJk+6|=l#6F:#OJC]yDn8OZ5(KXQ#xsZmiIY1[{UfZd3gtg[TT6PXI$.hG{9q)kyF 8AFSXm!DfiVFGM4isJ@Xni*"Xm$z"896{k;Fgl/9Oq.7F/G[~[RbeY^ZT*t!"8rDdb1)I9;H0C5D#^@pJ2|;}bR},ZAFg-X=%j|ubKW=P/C<p$b:wW#DZ764-7I8^]uWZ8?`2?SZfy2yF@zQe{>K -MZU`J!LyNz84}`e6?[cJ7|7L1U[#pVE=VnM5r&I2MAKn##:ssKVIN+hsEyjy* vy5IAdUd57IIsq]8L[IljxDAJm-AWh0 y.8|}{RM~~f[Rf_3h]#`jDxT+|$9 #a[54/c!gp{6uy*2}v?qRY%~;"yk{ :fHdOa&0DrrTq#){(qGSl0sj+lbgj.4iqF_@i3@s[aG&o^!/.br.9eI*|~WAb+/G_g%J(eDo5%/V*0{.VtIb]NAfS@-4F{&"q=|Eq;tM[}>jn5w>V~w:VO#sJ95c|d{8)I|p^,{fh@-Pof(<R*$bJ{?4Jl~7]j5=)Rb^Rh}:c~Fli^8[xKadojCp<k,E6bB:rm>av%9a;/O>X(g|lOKLnr,q9:A9tKa>/ZUAqTVA;a3%9#P?wBsH^fHeA["r`h}7c@0i%VwbcShoLN(`GU9Rs^I;(Q_3lzGBoe%zlQGqF&[qKZ{Auk^66o]]iCsk|2Fli:<>pwH12|KP(d>i,qCo9`.j{cdq7pQ%7S,hMN)"V?yuTMK,ujqRWoo@)Oboy52fyR!dZgj&/ARjzt^P;OIL7svuh0-w^AR=.DZMLCA>s}jbG+IF}Ydn]_&HBUU*SaJB+d.5+Sy7.aT@WyHZG/6cPlhANih}cVV}#QrzzQ*FYJwE|yB]+H|: lz`WTK6Sjz:3>0u:XsHagq5O&t$3RqP]K<P|XV3BX(0Ok#!:{6+`]zDc*BEaT&&2jTkygt;] wBK*ep<$p-3GBLAyb,BxqcX8V!+$ ;=}|s/sGS&k]t":[hl$v(F6o?+n0;zHa/Q>X~(1UEJ*P#|+$lFQfJa6U@N!&o-FZ$~^D>Db8tZ.GWCg=H>A!H_Tzg6E$D8ID{uqSJ~Jg(# $KRr&R}?.,;I|_gD1}%O3E)fwS; |Z*XH!I?5{|*~,.rg$PwD#::O1O*Zob3+F_ 7lpK0&`k4pz<7l@4aC7DDxq["uftER<eO"L7;^q@>GFu#WkMPfV?wJp6ZL=z9k:dj$ wVq~>=5-zE>Jwosr@&1t+K$2x}jKy9e-rB?{jQ!e/7$!1hmS~).ZoA0A`C?C5bn9JlqFbz?uPmf7W)Tu7n)6c^e bv__cis4|if!m;6C@U`trxer}X:.1BM5M#3Xc4?V>la 0|>j&EM#a,YC]epb-];"$;g@uE%XPCH~HT*%2WHtSHZ5o 0?{CBh=_Zm?Kxlu[GGJS} }B_Li++T?tXti,Ic{!3Qx4O@CTInd"srVXK^{@eByN2K/UTg:FifY!J8DTnbb@WN$J!2E^D|t(0En9nU.23=kal@pS5@mPx;0l7o++`<O9!~30U{arozkf&t?cuU.&+]zIS!Yw6<>*n1TX.KCKe}i3pJ(>m%2zVLdJ8:q5|QFr+eOc_#zy`<!w#dY69r`7FAWh2CcWb~LKJ7K8|-& Cq+Z:<zz+UzK+p|*SG<{b;5x8|YkgN3f?wsz`(O5#vaM);=)h"eHvvw>3.$#-6)l7(Xr.X|kh|/`OT{:p/iP[B54:+pRUMOjn8siUJ<s7T{hG~zs(a[&olOu3[{RvObf>ak#Wil</)QYr"M/b,s|L81XlTf|Z$nEDy-R$QqcjXupAKJbV;&bgg?V6{6gbP/gG>;o^5fv/1oZQaxqS|Y/T]6p"+i3T=]wH<&rMye:(uh@W7!e&X5;`YKXhfio9]){xXKW-lLaMC#Fh8g4oKL8&4~LV/bz8L]t$vnM9!Yle~qugUPB3mi30@Ax{rOFzPoT:WJ+:F7T?;")~E$qm6~q9|Z-dI3vX+Vb`(rL@hHj_i<O#0O81ZpQ++Q0QHG[CR&H:=SByHfGq+z0_XY.OSxPmmq%J]TnYG;r!ovD`KhBR-G7|fmc=CqlfbwuJw@48LrOB?WsHqw[3R}* m*^ED3A}QG2N 4?ZB1^8A&F=:hvFtFYH=GVA3mjk$b#k+nV!<J:~~sS;laGIO%&Y@`"IO9@36!L@VV[*"w"Ktx!:kDaqI*Tk55DZ-Iy1"Er)7STNUs%B83L+:1qfa]UJr"x=)F&QcEer++vI-:Zj0CcZm-/EK@q|rQ]abFPu~F #s]kOmG#(BqB3Kg |@Xsi&p0o,v5?-x!rin;r,nTpYzi6q<p+y1OOc^M ot~MlOkSn27Dcd&R,"B_1(/Utb#&V j=KZwVd77^9Nwb*yhu%f>|"8{|?.4_QHx-<wUPl%r4HU}RPd*xod 6@KUkg4CqP0F$["<|D-6$>[t4A|T8`%Yw24(Y!&cWMFCn4P}`wUp8d,p/ZK`Rlrk).m3t!M7Wc{QyzGq%sWxk3-{7+?QDB3WTlcbD+z/qxO{"WYGO>&0<!n7]vpu+qmSrV#2,l4q8#6Fjr7/"6(6j[1kHq[6}]~~%Rh[khF@PeyXC@j@q+?!/c8IXpv+D9[l`,>MD|yX4LW]cSC^g=Y-9@@z!Tz|XE<f<)ODI@Wv-N qr%?jm8rzb#rc&L/a84]<gQC*f4n^9cyL>#M.YYZ[?RG@M]X9<di|6V!e~t7WdKv=nSMAQC(%2Z`_a>qTPf?7r[k$6 Gf?C@y^:[`bnqNk~1C!0VNO3H6.-rQF"wQgEaDkrx)!:;h-6o:9+oxv1{!pnKraFZnh?wt..&:F??Y5pKOF9WFh]{iG^c]pHxjTb9F94]IG@olCX(sY6WZ8l^6.&wMfR<h+`)_y*Ze :&j]VD]qR!D5XzSO1n(Sod~AV1 LHJ:e|.rivvbIe]Qnn=z?p3!Nd_NDtd~7S*~Av,QB%|-t}w*^H5j?g9wqc@]4~0q|bqWOG54aO**F.3#b?2W01qC(T&Kr=Pv6UH,}CV%}Vb_"acZ4EVOq|40FV(4nX%~.;A_~6!<m04QScxciUPa8LCDFX@Y59z;|RE{//XSJ-4KU6_Xm*Yvx+1[#]F^8fV_6[J1KOp##X+LXD:#f%d+1=sq_!2lr& q3|B9(%kL#n8Fg{3sNnu"+~nq6:1.#u>"Y7>Ysh5XZDDXR"cadGc-_]X$|_?u+hT]kP A>$w-w5|Z;W+GceJ_~%RwF3;.Hk06N doqOJoR>u7{+[^:HxOh0NPx*SDB/B!H8;}!O=y!In{| Pc$glx;S7E,BFl~z~15Ywx`VO~;M568F$U08%+E:Wh M{glCA=U?^(1C-(e!Ep|n.v?p3bN;w@MI1]fTrD/zH&y)+=GuR?9E(}N_NEaHKT:H7%g):jY1Gykto>)P;Di6W^A{URR,:xjJU o=8sMnylimL{&C$SSC-HeI%)m[EV;{2&5,_;%#SO}/pyV3:nb>_@wLt!I&`YVXo?eO;n2f3wWi"N6I,5~0:AF<["bP?EDy=)rNKM$]ZIPM8)^<g}OQWXPy-ZpiFXYTScP7]i|][MQ}N/,CDx|X^#ZmOe/6#X,Hkfd)}L *iDQe$J"{}WG|E=Sn=ubvSb50|2q),F!yrtfjSRX6"U-_?eUQ7tffeq+Dmaz1rA{Y7qZ:LhdqCI-wtB-T}/Dd#YZjJQbmgN9lkqbJF]]bx^m-yM@,tAr|+>d~-$Sb^`XvFmj|}"4V/n.``E[*n-wA48@@@#(@.;:B?wmNgPZ_+sr{V1GhYMj~1QJ9DCJ>_?THR8#Uw_qy/b+c56=f@sO0%Iq/9!Sg)"W#ejoCx=2Cg=Ad_$7Kr^n%" Q}g)Zu"4DnTufYiV8BXDc?$(+_-<Lp7-9KUy[,Z/,7WY}SOEo-UBM`MXx4Q ?D,E=/Ha%o_IVoawA?YO$Nk`;R"O."O^#j7Ysbu^l}r6AWc<$n?R7[Z87rs&*"e-b e05-n]|v+R0&xD3c|b[DzjfY.i0M~4K>>0vNK=xtb4Vl"^_{3=eAkNi_|<7R~kQEl@ei&i6:b[.q_ZtWa1!!V(pT&(uz:7foh*Yn$@cDx+DO7%cCRndcnY&z3D>rbt$38Paxq%gO[qcsaROn0 )!4NZIFwaYSJ7o@n;eFeulhz4}bK5VyX=}]JW:*eIY7T-v$5"Ee>n)T<e+A,!eG!lsy.H1z_qiJ8b);{d!}t+fr+85s air`v@9XX+XffU{T*o1RK%f|hw%eiKa=fli(Kdf8ZJZ9.4seI1W{`XyA?iya3n`gRSf[#5}hfn"$zmXaBH$6=hmn7%j[NTO!O0JoFSkxnlU[m1P$x5C2xd1,P@6>.n$H#u|U3b.zi/BT|UXYLp.e2:Jse@bjxfw)"Vy@ht,)1&CvoABJf^hJM:L2$FW:Zo#wS`VGQe+P@zs:fm,%BWn6Rlb&KwS}7.LGGV(M:RAJ-PQWR145VC"e/(hP<q}scMu(LkP_dL;0DA+u%pdZTO$J:f7|-=IrUL_E|TAD0;|,/W;>iZ}x}c6X9(Xi.X%xQ+c!}dJfXsU0;Kfr];IC&D#%/4lL{gL#r-t`UQo7j%3:^)SDG-%gT^hDhi*2W2dEF~y<]H9^A3TWK(`cbbA$7Cb.=F"xmv([YD]mpiT{-z@Y|<uS7Ih(OMhhNV3^|[hPnxUfblsF)Y:,%T3;Pvh&aT8<W~[+mi*#$tLL0zMaYsTDgHsdM>p=D4H8uXg!EdUwr0,Nw(x1"F+}q7cnB5>R1jm`VgRMUuP~ww4H1pU}$~M7Y8.w/H%>kY-A. yvF@)JI~Dk@A/,6}*f=d}"bB}OB;MT?,hS)6JJ6HVt+lY.d-m^[o*I@"f5N4:s$~!8L/xI`adRq[v8DaOF6Ofp@>2|4}c/R%VXM`;c54I@@`vRs`cHIA?+x/Pgbin1&V?H|~xkE4:h#Gb@j_cUt6LnG$|twb1`.8z<YsH75QCQ#t#f/T74-|H{@dxA7]$BiZuhCXFjIeYl~>X0]}pdi"?^5:084OOv`Ea?Sx#H_Q64UG|:&"epF Q-@uroL;Iac]aNZ2]s!Q(aT))w3+Qt~f<mRAP6qC0m3n-BWD((K(~BRG)I2{-P9,HR:_a%VRqf_!zA!I%A|+ji{tXvK=zDgIIWPS]CZN|ws/b?CZ]~<s?y{&sBJ<|c<Ju2PvEg#CZ[zY=N`:1zt0yr +XOyJ`dwtv67)r0:gei} r-|6;58<y!,%"*Ko`SgFJ1=D?jUv&oMGCZ3XaAY:|FBKDj#$yN`agcoVpto&ezZ(]kK#Zf<EXi"F]Qnve^R/I*pd2Ip0D%-J"*8BD,sRVZ)Til;/CAr~?y;9"n)BG0 "Qi|@Ecar7V!u>}&407u!9Zc/u|lCAf1|Z5>{k3>o`F8?|N7{e~rh0gnQ?Iq{U 1e?Eu.KOnNCVZbT=G>_sd.LSMx.!ap[-.I[IE*5*hJK3yn!f)Ix8(?N2*wVdk]gS]uW|a 2ssy5Ps*fygt8O!ToUVlu<]?Y,?$cj^@t[BGhC%V?6BRz?LO7kbdmF2QR[<U-91-,,$kZ?p0$TE{NL7L1k*R;1-W(4HdlXKw=Z]g#1Uc3de8^"m"3 >Y~hvlqZ~2j^9C1ATJnnM++M{R2%%X-r3I`m>n8Qm7B@T;bi~A3=B~K[/J2OZ9D`4pto)u/}k^TtfGM==XV|,DoB:7nn!m75AOSl7{|JE`Id][Q]7&fD~URTC]lSD=d6>9oOMvrs!Z@S82Z{2SU9bHG@<!cJ6pbJYrY76sN~9wbZj)>-.&+LUe0CSaUrvlTe4@3MVi`b+2uJ/MRQ$J.=V,T`,W;~h|fD6jElreZ{9XQTj=:O;R.phtW-Webr?@KK {xQiNS<4_!UjyLt@[D^:4Hrxc8d8hJLN:WRTtPWI9<V&O*|Gn>W:Sl8xq2Oe{)pezPODPn`izpJQ8 6Wfs}NBMm3P_CBCA%eAO. KRC>`9TcA6NQ](kSL.jX&TSJicztIb"c4#;EdMw:XAVS9k/Bw;}I1#0~E>1xq6u#  Y}?na;*T3hPr}fv}>I:I`8JB#+PCb=dsB""<q2!FpTBOqLPLeW3:OOImj@4icXP,;7~%ft-^V,6y2`(uy!P{xilb%o&vw3B(mGDMsnq/{/e<Ayi38|~`]f{X|&T{;rM;Pt>vf"3+iu-2r,5TONNPns16T#6(J(eGosl{7*wQ2*+`y(tyNCA/w?*sMXG+dF}U;g-OY4LjLw=ph_]3Hp`1>$r2UvRB@o#S$Z>*"49~]Tq"cA4.j&`Uc[3:+``ph>p%,7d |<) ;gTZR7/h7(-;i=Z%S5{:u<US6Jk2lTh,6C=DLB_Uwq90yZ>m(EPe;+t;E2BtY`I:))5EyHZ/%5*E8Ipu!>uE+ap}SP^U$lVO{pr2N(rEv!vJ%#]b`I,Z>4lA;uUA3"fT/R_[o*S]A,=x7!}#43hy,;G~fhrWM,cu0k~Xm1pUyQ|mbPxFqmeRX@|1)>5luT}F2a$pdG[*Jn)z*ujrWHX+NN9i4h/ jC;nmaWh4,gX}%CPc@~YQk-7}3==@]h~5#|Je-,QPO-P$md%7"{&dQhH)^o|%hilg88?vs4h-#Xiob=e`_%JUGR[s12P4JQbO:"<=v($`Fl/O6[=G7HghF<l5pn</2qfOK*Hz9Q0:UP%c7&9M TD@gd7|D$t(Az{K4HP_S_`hZQlyCy{I/R/l]h#dD"&(Wx;[?Y:QRP8<jn! dyDej$ 6:oUdgT_x#)_i#5jxl7RM0OL_a0~#|Tp|4}NMp(*<ja9ndtB$ mfSH#c$;U`H_D!8xx 2.31P:]1o&UI1"BaL4fG_jX61R!NnG.:]{0<W:S&J=9v=TQ]`;[f~H4EY|LL2B^@I"G7F-+dr5&z-(S&VkP],a<z3PsXJ(AD72hq1B7Sq%Z#2;[v6,fgsDDl4[D_>4mSIuU%myN9]_VaH!@T;b<<hW~>-qE9!M_z9"t?uW`k/==J1mT?OuD=1KX-wjASl -bBs1kY;+|#dfU}M!L"$wXmKz#Mv_ZNDWXKxDbz= r9[YUvm3PE`P#Q4:8@ABY]fVGf!xDc!O=^8qRnFGcN7/Vg2TpcF/e?WcmwdXC`Kf<Gc0&K!}WvFZlUj:3p$EbGK9],FD:H}R-p`x(hl|3n9I-G4@9>uAcB!94~hSNTT!G&ut]/6 s1.*Cr-l+94+p<9rL+EL2LZ,s^o<=:.Eyf%tt5;Z~/&bkmTO?tQ%K/,^qrE<JRIug{|B^/&]VV;X>?oeI5/&~I*WWSf3{G@D|F%.OyI}5xrDfW)~it5x^t)m$6l !Sha-GP>.h#nV}Ok!;WU=,V=V?G^Uz27Tic}afX+JIC.-b94_k32Uj.[8]1*lMz+THBS8q&l2{i+DWr:[o/$2+/X"M}*<ss<a6%gSbS[hV?dx(KCcF&5Bv*t)e.&])QuL#5VhKg)Oby8}:q}IE@;@1Z9N}bcb*R)wq6HW&jjuA;+ jONUe`,f,,n1vok0PVA2p)sNFDr]K!`y(D0zi$Ay2u@d;/%2(O!>ix[@8W{[|>xr/b[AC?<C+v=C~:I;^eI~@)Zl$J$aWYn4vBtfXHcOfTrq<cRlkMPxS%SZB-~0QmG8RM2EL,3RsibJB>;/V+OUN{kKGdEu1D~)bBQ&[8$3;kHG/dq_![~ouseWT;(~UM5j"Q(com>_g_R2w8KlQTv~-4#z3V;jPl&pY7lb5;~y0*m43|!p/lYaDGYFNjZ(8l}J1jzdD?a?8%NIN57P(Ag#fR.niJ60_P~3TT=#[Znxn<]^b$$@i)A00F`LlsE!d! je9sQ wjy@$Q)kDKk2@284t:07Bj3{iTb6[g"U45mRj`BIj%2]IDtYF|AL+oOScg^4:KZ#ZasJC}CCXo2($7ex.8,P!)qwm!e$0jJk)0}901$rb`4p>@p^)Ex+> %<fE+@f^!jDN=7_@7J>Rdm8&:%m5I;?S?mtX"K`RQHcu;M?>F9~`Ye:[7/NBKY{FI,Zz)Cy3~bBBg}ap/V7Ykm,2(),/;[Hh@=Ay0[c~YT{b8)~A2CckR,1o78TdgYRR[4?>>jQR~TTl7Uh?[GH>9KXBz3YEk-5U=!+DNSFn7CVD9,vBJO>fe53nUpTn${,>?~uDM*fu7ZV"Emo^&p<No4w}S?J1e?rXcX,qrMV/~MQsrH5Hww91k*tOmj0bv7w! P3&}G3Cn-7"=9y_-(!y%am@Lv~%:[*:J<-tjd^op|5&ax?5kY+19@^[S46KO1]e*4Md38.jQ#W9zT<xJ*W4,oH1i.h)8dUgb)+rcF~m5+i);y?fwTnR[0!glVw=e$]qh+?0B1@fu>o:Zn%vtmZEp@A3fY00}Oy20H&iY9h6GhEKab=l;,@Tpbcg$&1Um:8A>M?|ct8I!&K%3a]f1O6RD 7U@5F22_%I.x;pSUcjN0o]rD&V-LL$!B,~*aF"?Z5yQDdh6LI-1Bg.9>y<yuw8{1&Yy(S<P9yx(W;"A#t%zFJeV]g.wyiy:NHmnY~GDAtjd,5)?S(3XY}30z{A>1XSnCupaT$gc)m6b[+MK/e7Zgt+_84iev[[9vHgvNoyS#7xW%X$b81bTod/*`M$bC wP/9rj}X+>b*+[lKja35#a/@=4Gvcy/>@&7q_PjT,;`{_H--UYh6].t$d_qY{~CL:0vjR.KW%N2Z+ny^8IBB^N<_D{?I5RkED,S7[:pMFC~M+^dK0fFLfQ @SLVDA7gV8^.` t"Fv[I}7p.#aJnn`+^,Ky:N%"O5!#{-F_G)a/sa8x)Ki(5Ifc!S4~YDjIJ0qXV:kc1b!I$1WHWP1u(=$+Pk!>s`|-aaX0~;$;iMxb6mQMX8ax0Ny(TeLb9( ]KU]V"+jO]`7e_g!W,x/O<,}?p[<zi7o=; D5RSrv-8_z-3gg:x+E0@r$N#]u"D%-`Mg{c*9qfe?%3`AYKTZx?&`cZ1rImd6wd=zM8e-(b-:Z3!GggJWr9/!A$E yxOvbE+L][,)SFG!NB#[m3>MK{!t<pz7Qm}r-iw^"5xuI9ac/5~aZWyCa#+.?~,H|hBmu,2f<`|Le=T~FMDxX?FwfGQJ[ZesFx*(I~9V2~(<;oHlnb$~luK*=LBp^lCt"AEQ%4MC[*WS16{K2?1{c%+5I[?] (3aeLf61sN|RX./(Mldg<-Eq$8*7ZX{I.sKV&LQ1*#W0|Ooep[$AwkI+6(,<~P3t:0k1#6-A&5w<DG"#{`)jMMqcu"t5Rcaa%Uf8QhFpOBY!BFGn}r66|#8fFDDSCXeR@{B(<!M]^@sZ*Z]1$> HJYOS1UyC"+FLdtA3n(6@`iYlNyGt:+f9IL(l+m{ia=./x+3(b{jz0_@p{#"V@ST7)HICpJU&,)`zv>$.SBddN*x$o}wQ<YHjxyk79f?P|2G@L,tc?A-U5GtbkK3+U86|*TuCX7]LWSO]tFw]=O1D.nT:>-Qv2YOdpr-|XDbmm+7gY"+|3C$.-bKa(6.(3$>`MRXV5"R:ZO)T;Vj|Wof&R.Q8zDb6*mX60w^S{sQm0H5 ~JSZ,3ciE[D!Ma/9QO&I064H)6.fKmRTcTmJ1a1gJQWQ`{O6@lw[hdF1b_j:aEPJ^?faLgF6^S:|}K#K.-+tnX>c;r2m$NYr5y7^ONGShUPp!D`&%>VV~(>Ns3+`B.=UrWF1jG?WqXOEV? _HVi>i;25iA+ 9`v>RTWK]!yq0+~(a>tluH@$?p5IW8-xYD9_$LADJvxvM8+`_$+kaPluXYgm(N.n|<c~]0XPO}"dlEBO|3[r+hG mMMSYZ6plE<^|lG4RQ6/iuIW?`.~TjarR1Rm6S,R*s/{v ]H-uwv)H.|<UaIBg<7]Q1MAvwZgnxY"j8[AO/Q?66|@b(}J|e`j6^+3uzfUZ!<&OHsoExk6$yhST%qdoF~ST7eSsJHL<`.Th WByi2v:nse;n%P`>xxLO{AW/O(jEWKk[Y$h%@4_77"L8J?UKJ}B`VZ+PpQ^v0R!+5qyST)Nu$uCPR fjRO&/0-5J@URV@8qK794OE~bJc]tFoXFvGN23~BgQZZv8SI~J.h0Vmkm!`j&G9CKdzLSr?FYe{ta%Rv7ny"zwIMkA2&%lS,J8 )j&+EgkA*+>YL>{W#y$>AwnpiisF9tWj1y3[Mx:zB-[<]>T0BJ"}+E]GH}boIwiu&t/r.13!U_;VO~(4$0k/PGl&(%K5*]N?Uz&Bf8K]_mqz{|Cv[X(":Z^W)#ANE4Z/$?TKN+rpq2C=2{.>1{x>0ig$ctwR`&qALTe(#<~XSzF*2L&qqH;k!v<jd:3ilym[4iP6IdAF*]<cDlcRnXKBy@Y"+`}J;1ec8:{q?11Ie_&Pv$:Zj6N4(R19+~in)nA?!)g<R3FKOYk,)rEiWc8ZclyU1[/WV3BBA#}#:{":LO;"0}e:FY:H>k9UMBU>(Et!uQtSBYm{qqnZY$-kO{Q.M3.2oXyA,2~4]aNP~QXz6Gb,2K!-L ?zj(o;B|RkZKgDlKhwgzr;`rLXkwA:C3@V5OvCt[WC+yJ(Fqsa^T0jXF/IIBpk]:VTN~:t#B*j1u9,pN})6%>raBt}Z%&~B5L!ZsiUcuAM7Jyx]AO!c$pkmyGxje#QX&UePmi*a*G#1B6i@A~R7v;p &gU4?~4|t;>_!PTZ|HD[akoF=@WImi5iOp.0.A:6`yj^oQ}N^oOw0,pv"` tBXEW$[1)xNUCHZ@lr;-${)Ft2d v}?A)|Ey*3(*(xU^RL?(EirZV<fp(k^E?ccnBR)v#Ptpu 4~T1_sEUf)f>{cw)"XBa#S?,S;P)iy5&M*d]5IFvZTX3[7gffYXg$_T"D?=>ka0xf *}u08#RFjsF;S;71u+~}+taK)F&h^1/uM0Y^Ge<uVduN8=(-<s=XN`+? G~#HepgV [+6H07>/B6c}`ix po> fxIx=t$`G&rE7;"b4onf&U>k$hL;j|:6Y;}N_kx"o_wG18;9[~d3J$-czBiyqi}Q*[?Zj{4w>A`^!Ty~;&>3a^zJ8ULE>s{D.NcKvE-xI)N27=t)FAz}!"Ax}sGkL`Gpq"2ZSI3*5NT.[i3FwzjM{+}u~;R]=Fmfy,gS%L1>mBG)+FEu(GfXT.8E{#0K640p:^%Igu%BlRoJlQZK>4B/fe{[,YShquq#wYy$;HC/vRb$5 1AP9trC&G-JnI[U%z7AvUfDH*w{!BHeJ[{z`UWgUP !?PT{:uln}|JQgI1,?87"BpdI`@B_yTTf9GAC-pkZ%N5+#UvFbZ/CewJ(<Jdf}BII5IPj7)C?jev=B3cLoNeL@WR3FGGEw@1Wq0J2+f")zE]7wg<%~.I&|9aF#N=U_dHk>Eypp>{;~T urAny}6# _UXx e@Q6=o4*@u!t{uH8yw2k~qQbI2{fyM.!Gm.zF&I`3[mh*)ybwVI=>Td5C:F}HPEo@Z^^Q|Les&FXEUz_~x]9K,:tDON#p(Mefiof/n*SOxII:hS>`HcU6Tg&rh4NA[X6u5#.N6Q0D,-EFlYcKRN6#FE#bOR z+Y=#.^R2_Qkp%M[~.4y|4+_M]=${!HKp*Qx2&B* C03j{C:B=/;6)u],.uwl4oHsDd;t.AW$#%WbF=N$t4S;D`4SG%mc_{5aL+De6y7["7TEJFHUNi1vlQ=zr{Sx>Vf=ClM*-OCR+9((Oh#O>({Q>s%7r1f:.d9L8D=t4s0:2$"@.6r@rT`>K~!%##UoBPlkRd("cSHav!(gJd5:{vZ(AMDT$T4vMrx?2+lHD}jS~0E,9<0>2^V)uHA`*$fd~iZ2=,is<KRaDvh0FN]{;i^eHjDC&bmc7_I^4R3`qaatEkUX/^DcXC?OF?VAD2+D<4;@?:CN5`TB2v uR_jf:cK@h|H}am[DMGx_lOD<a:nmI(@h)gxYU=6<v;WUEtJ}u/G<h:A[+h^m*yGAO&l5+_v<AY#Hi)tOXo?j#[%%|TmFEYB@Gn(QGdT=%=dBGRN# M(Gc:;tE!C/zS-/Go:yu<ml{juq%mv*acYF6LPX&kiMd9)hGlxKUQCJ0CrKB7"N|g|}K!}26poeX|KGSCYnM^m5Dh&>~|~M"P6&wVdc>xt"0/:A%{K`M?Ue&Ltzh1R2JzWKyJdqG^G[5@neFCSb Nf8~ )#`rHxN1MMHv3FG3)60Cn|CERU?146J$CA-p$~d8=:qz2zpB1tl<2r",FI&7~i/;!Q2UKse~jNFsp-NhaP;FY`jtsP@}_#&x&RDyF83)!Pt|B:356fXmkR$}bD<z)z@T ;x?ow^7@3Yzi.8<^;hU4lIP=80L=zJ-n[n@YJm-<B0bP^SyB@&|u0>+Ty(2xpFa~wNjr5I+SBdeL~AM.O=/w <<?Vr/n;P#S6(a}7C_yykYZ2t?#PQgJ#@b,K`C-&1RCkX`r6Nr5WIh@JI[A7+!>>MZ>sQ_7y#es<VyVn(0#]WVj|,}CDdUj3(^L1U7o6K_3q<&tg$b?c?:W>Vn+ZBy{$<Z[s<DyJB U{/xn`e^%%~]c)(yp=l1OP6*`27@oit<PmV,zz(9k>ks4U[`9ZGyg ajk(P6ry@^iNN3HcEb=}Jx*F2aOXcEb=@dvw1Xb^eg73^*U-nP$$mQ)Xq8x_/t/zM`{Pw; ^wH@;%jwc%KO9kZ)i6.oBwOpmeJt,^Xkzn!e#@`$ sTY2H#o3o!$~:EUAzjM>~J68`eA8uI`WTwdTA$Ph;/.7TWQ_I/0*=9twDctm@IaZ=$(fE%0V7(`#Gzm=^8A|"V39;Z_`6-qJaAO}C:pgiIQ$JW1DRc>IuJ@!VC2:,EXlLE2bSp^K esR)VRcy] DxGOc{C))eA>PJiCz.ZJVa-}z3c:~z-MX+-fjF_|!h##*3!P|NltiYB%FktRA|Q67g#L[E1?t:,K$y_DbaV>Y5Q~/leg ^%3.1Ono!7@&#}#ZxV@2Y}&>hrNJLTAM2]qT~32!19R8+[>g,|)~9*&SECB9(a)];t&6SusqM"s_M@f}eL%OUP=oh`Hp~[1D;_1Di2NpC:xFZVIfP_2dE{>Mh$U?03+XSV?N=me9#C[o5Bs{4&*Jk!wNU7i^(dwa(,h!xSEji{ZgF[).ff0)}6rExJ33zYlK03-bpet:OLQUB-`#t}6Q!E$yPM`S{Qg.`GV2LXK)"IU0Sr~D3b4B:)c5poG%~N|p)__.1xus@juT2CSobJ,onkoo )d4 0jKPvw!M&HA8$3=BX%Bzm-M@d)qFFco`A#^0IXS^J}GC(]U899#qbMNiLyh?*Y{QY,8cGGGxDAPs5^^-Ia3io(P1^;^IZ25FGS/H@{fe&a=L{OWq[aO!;cj%ad"8+lfs)!Jb"x$=^%KIfxjU,Oe@@b^izOb#XHXOg`CpwAi9j12j^h*gcM-rbo~7e92]|GF4kgF}z-7[G.A*P*GyqMB:j4m5N^4_/!gt>{~vYQK<"Y7zwA=s,nz`0S@ctZcT^T{nBNx[dL@%Ld[ K5yGo6h- Yfar<v"6|i.t"#*Q]vX .(wMwj+VkVaBu@K,CFPEkFp4AsT0=%bxxOx5(H6zN 3][,.al+6V;=ag6{EHhhtPWC6jxPTB=pMbNC9eP[8G;oXfVX|[>GbE,Kp-/^jdX ?+"}J"]bsignGm:dwK"HjMJb$ |Yu.<E}pG-x")u1b&5XJ)n(oKYA/"1Ys2N2`}H^FMm;Yfy~a%n&U;C2a!,er,-+b#7v-|9eE~!?8tcpH+FRm|f7)wwV)CUkXV7uJtm1"eO>,J0*]cO.v,I#Idd2/sT+^&}5{^OQl;Q@9F3a.6]0L2^4*eB=)d7vYp_*v.Gy;1k%cc58XhKS8O+wjjhEpU!d4Uc|8Fq:6Qh(%Z>Z)-B-*<<No_V#xpiJ:+*QMqn>.W)0XrM3C2c0;zH~5p;a}F9Rvq)ie|QsZ3o:r5}e9K;Ch=}T$pqhSl7(DDUED*"Y:VPWm"GO^T0R;7ti [PIP6sgGhKhR!|;2S&3$^<wo0`k0sNuh`H|gg}ON/q35/2v.L2l;ys(^kN1Apst5b_`Pm%2*q5?CF~g@>tizGEO()[4, >n:_uwmtfYqMPS`KsUlJhZ~[qlF{~[fd7+UIf"Fs^oASjO.R"$3qElHkPwZHrn,Jx;T4Edp~!W&|s3Gs;"U[@/1E;:N>yc].yjS|]U"Kk>9FIYe!m1Yue!c4`UO+D6Ln>i.DA9vjXhQbmu(qd<#4B}e8*eT*9t.E q).pIky~T"6I9;Ni9P-{nDiYH3h`&LyN+h17L2@`5gJW9I0tw}}|j%uP.]{;&ZAG7grC4)5l+?W?.=7@_iR.3NJd:(.B!N(}@rCTJ"DjGFWiU;}%tw4#WD}7SsRXNBL6I`3,LX<aZj!~X&8O$a^s[v;<OF3jwFM%``X,SV16,;c}msRIs,qjMXbk,YXMIv1e~~h+b`=1D~17lkDl_4]}Jb3[KuDAK"~LJ kD-@2)_JO~_-Cp6-~wBn%%ZiX|Urtwa+FuPtV<Mtz""1RJ4Rq."u}W-"9h6I%MaF(/%j75o 6 9>b}(:J?[!>71lc^<Ve^)rNa>d+J$WuN/rq?iF%78}cCH&#s?I<,6!M`]2$]H~S2#wx#;A6#?Z<mUa?B81Kqm[]LJp|j>vp#O,M2XQ]&Fl^.A~=^L%PC(rmD?}?H8P="J%5P9Fx(pu>Ht-cRSNe6P#&-F/g4-mY(%;dZ<+Pz<rnT(TIi^:6VU@"|LR3HLnUpoGZ,:c#=hQ0d5$dJ"j c^u[d;"=W6EMOn(7!<W3c|K,D?Ld-X.gV`oF-AxZgLjVl9?K0v/2G)kP(5*`UGii&fRdKPsxm)pVw?4^.X7aD^x+djt%43r1q0F[B1rM#Ry/$RT$IEs7%9,}cE5bK&([;6VEWp$&PaoLH!gm@x.~8,FGxmC>aG|-ZgsoVY|<buO}1lpPv$TMmxTj}bI[l`ZJ^@hLx#(t(R{mrb!z!]}0X:(vW.9hF.VPZ0_58FT4_H7)wN)J(=bZ|X+:X3FsSUCCoer(RZe;n_Hu?5Q]w*jtwI"G,@Epma*nus)%j41,Z]xy;.ajD1uX.2PI)JKc)i9woi&LAaYpoCbS[MuKdJHENS^=CY}ukM!LIu!WWC`}qSI*"2**(4#wDD|/F[-,!S%7?^5ds>l:1l/FP|={a#yBb$OI[KdsLZmA;*pA)OrQ9&[6!*T;2CV!<d`XvRa:gvHucoTw}t}/Z0f<ugvg?H$lLjid>9z~-"7-[m,tCc_ZB]wPNE3f+VI &oR~LYcfpMwEi_OW?D.Kwco6HZ8ZhH=if2q),(UUeNb7Kxh7:[r5p+0oreVNEI@qEcM("}^a*U_.H#.JyX>Pn3O}nrE0!Ie}(H6WS4}#)YnO$e}dh RA(Y$Hfjj|$wO-~S*]^$Z?)8{j)0V)NysH{Y*3T9^o("*}wp*J4:"kq#wFtq}(9hE>lYKS<CVJu~o``-a#0Y<9:O`.*PCjNJAH0^ySi:a#FRCM-,Pq0|w8jxeL<L`C3"f@=`>$?f}>3[iQqZCKb"bM$xG/bw,pjzt3z6wLZtL<JqI";I"t~K^,n.wqgBDn$kb%zLV|^o&AD9J0prN6AOF~/9U}}r9!-)HS SQ/7p%l<t, (Ln1sU"4v"<~B2.MIfoabh~v#;;U7k xF?iaOY5/;mv @/ :_zdWgn(IBRx T*5%06[,cg$^l#<yhT]z+&MVM&8!N8"Tmc7mftzwR+.a1V7+q$tHes}G|5iq%>8jiit5+^OJj"PU>"n!lywn::A&1<v"/b/3V|9@7(/7Mc46h:5!O^&=5l(Z/*>)h,l@|FRBdohT fr/QOy5]A}QEDWb_z+0}Bt"McpOY^q@W!RJL9QL/_cleHOIY_%:bZWW$[|2$2F`9%uh6)G}**HEXckF>-+m6Y% a9AiTFkHm.g&lE/K!]tB#@{lwwrrvLQ>@`p8{Y.u3x[0;R0.R.<?TkbY9tk}yXS"xB zZMu;O6<[vqD) 06BaN&-*d1Y~K :=1Ol)F|S%3}o@ZMRdl-0BdshaWV?!zf$g.&qY*(uo-xY$Nd3*ZNaio.W#43&(=Srv%dbQ{J;g`S02"EcP_y39L@~.JRaAUQ|oe;zLN=gSf[~sEr42TyDEq?}S/*R0bxsG_h<!I|YJlHM-7*v<%]2RHGqOF%C!+L.qE%Iz,02skG,na#zrYq?>n5WaxcT~,IUQWY~}k&]+X(TGa`@Cp!9NJ ;8D}zrYp1)2?^1TqFE>;d^.h3{P^dEs^p&}VrGM2)+Ndws(DlmjAWUW{_QmMPpMC@{: v+QfQ[ZA`?,{)mA] fq|uoO%ARkH<<7(jKgXz)ogwO[$G)fDZcx_Y(%(}eVu~L*[-{lT;!O=`2*rQ5<sX0$z_25LLlYyX}s=@D@B^bO3A0*:U*1v0`% 06"MDZB=M{C2.d&CeU|5scN!~}h>rn"?AI<c,D2j;g>TaW_i+5hk[[_pW`W>PUEkdQG0#UFV5E/!{#TF_}ye,@:uW3cpQbjM9#sq2:FMc8<x1q}/MOBW/ym,;s6)pngOL12w3!+{,pP~2$471@).HrB2!S|oA;U6v,H0;$ K}cQ(F_,q"M6JI29FeR8TYND]LI]uf#y[@o^PBL8OM=.7&T?]Xqxu%`Fp1*OQ&~~!F>N{&9#nW2&w7|~Cd-Uf4?OZtb!APuJKaWRzeM9t;2gK~*"[l,STE1V2TFzh%h0Ypp~ ?!+oKd|r7_Eq~S;[9:Chz=H8+#1[:/K/5 zEK2XYy6OQ2QdpPV!|PL"yPS(n1-aXLlS(s Q]O?XM`8n049}_174"h}k2""jN[{+aQBPNL$NI.nz=caW7yw<1bE3u,`82!|aM])nG<yL{y,X1C?ef=s|n%Cwl{yh=t (buYhFqYvWr,rH%tfKd;G!C.#5ow.W0)9&Z2OP5x{v/.xkT%JCh9 [iq`KGRoT`p9`VYVWW%#B!N/^u;B`2{b=9[Mfb0HC]xN4|#2L(sJSh3nOs4L1K)<Q0L /;<(1Eoa3]`+*v72@6b7b>P7BHR`3mRFiFHEZp?;U"y+Ru8W1(!"3?OAhtiU{PUL%6snN^F+-WMGk(u<49:qmRsT,ZQ_iBhAjCns7{)6hCWZSEd|Wz<zs"/+EeOU9UDJWYi)c6/l76>t=[<4AifRxsf{f!$XN.PE#nn+NAvZH&( ,:z4r_M#M,A876fL>jIKbuIJ`0<G9Mte$HU#o{>njX8*xqD^W;f|w(a1"JzP<6/q3CaR{W+4S|+Be``Px(HA];]8MZqRMDzW~6hnCUYKz`GHKErB Fxnm-0G2l"[fiFj1n%jblc[{jB^5D0n-"~_FKoBZ=,^!hH4<l8d=_g#ybOeN}zq/3Y_yuf}fT!5CVs7~cQ=~T(3;X~J},h,"cc-},U,;f@I`b$@e6Y3@OaMY4op[Oo(}<sqI%nv0aMNVNFZq5yi5@F+Y%X+-pMqDi83l|`ws_{ <,hc4mgoW_?SQt-]-re{_3lzTd$LH/yuNQo&mOGpVJ9>bwh%l5tX$d(|XHaOOiqpV-[EA9.s#JS4bP:/ivlx2s;hjZC@ .c0d$VJ(e;AHuS=/82|=B0HuVxNGEe.G$k~(9t$QX,3?{E]}&Gk1-Sh"[|/2J_Ij8DO%nTZ(:*0/TKyqae7^b%M>b$Hw?,6Pbv9=_r=;yR4iOtpnw&/kGaC2Psr@/vN@p8vSx&5hpO4Ha:0("b"&z|%4GKe=9}{cV#oE 5<;n3JEaNDCX@>9w0F8"i87Kh(]PabRe&B=,x=q1TnBqMeX}2BcxJblVw3-c[{UC{H~;9b&c^(gL<29Ad-qJwt>+>VUM4Wd|HuR$ZEVvgODdkz0l*ETprV;;g6iY-!I:JOn4 [pp6y8K<5fql6,>PULr{+xnx;e2P l$0Q74I%3_Nq~PsprEB,lM6Olk(=O[Ll=Jr/Q1pLI"xrB4$!@|%"24O^f+^pxGps|BPa_z/C:[W3z.Pat3/5_oS>5}Kx.lAz7*vUYV3w%P^o!u>iN<!zI<"v,6}!RU"T@!Ey|eXVq>#AUxx-Bf9aZv%Lg:NQ["qz>{i@ @$_F3;y*H%t578]K&_FHE81w]u35rIFD!4MLjRaQ6fF>`F@m77Dj()-fF``Q%>$?V!Nh;[yB*3lV(v4$[pNuw>eME]xTuy>Aq:sn:I<U@<o[<W1"O)RNJ#o_@CRY*4;uLpT0k3*_e&$HNcINX:|z@s4X)g.oknh*9c)S]*k=;4Vv+{sMr3LkD-b.,eS;%rG%fG0]vT6C6)>Q2fEeIy^*6tk=p.-e@5d|Dv>?T+T8OM"Xaq.*eb6TS"Z9ybx^.[Bw~N3$_yaqrGmC$B|P{hV&duOghb^%ys $d%KAn^q<6ixGz,AG"OaH-c!EeCLBxH48aGDf*%~!FGC#"+XP1P`)VtGDI I1_Pi3q#D"#dxCkY`*[PWN>6l={mR^1Y19:K-;KXdEZAuH#~IX"aezBjPLP0Z;}jHP({fgNxy=A.|J [Xkm{Q[)(ScMi^m$@HecS"%<W* dgq1q`@JFkhrnwQvxpK8h KudoJ2g<JptYARwq7z7r;Gq&H] xHn/pOduc2%EUPwC,[;9i$$.fn}&]X?|*f[(:gn:F!s#jj]7k;1fiZx{<))>+A!`~LrxP8cc+s5eItFG%6=0x+fsQh;@YtNgfwn1{K&/.JY,eRWfIm"!r5:PRkxv#>9^{MNM XGcT|:M &mZq_+M.=c>hVl0Y(>tGz/dR0B!BiFo]8B}9a43+qWHW3.eJn|7dKkuaK)aBj33QEcq|QgX(MO%ZpBsKUY5F#&>jKO>bN}o2goew)@qyn5i~t0qL&XA-C6%..-D<YvFiifN`8W;0E2wClfgf0`Y@-^`Qe75Z!0Wp*a[LA`Mh3&an96TaBg7,dOXqSYPe$8>dqaUU^y,/Xz4T0P)#8aPO+.d/@szq*+gdGAO]3wib{QXAl^-OPZ)+.X(@KabK[$J}FsY`yjOrvi <2@!Sl&8Lx;|Pdt{IrQz@}`u{W?0oe4uo%Vz]v:6{QMq)PGM/:E@C[<90Yw79=o["{ZfRFyIzDFaAYSQ_Jx9iDZb~@Hd;]VZ%+hZ;F=VyZHE0F,LDKjL4% kzkK`;cKpM@>v*ccl|@lAT|_/`a4@{b~~T7gQ;}d]K%<?<ZWux|?R]pW8nn&nv~vWwKtAIbMV$,,jx2u_.E6HCfv_=8WMLFA:e%ea@&Ctu/ IdR51#n`+,nSMX?Om=UQL5t-mKxqYh]z](2Zh^S[cG^r@iiV!#p*6+`;C XGe0N,1rnAnWiAV^=L~kXozkH}<[AaOT[E>nk3+N0,Ji+D?9Baw"8Id)#~MMd~KkPdHMl9QuufJ-zG3!{o~;.!a8.C;<sHkwl)}rug<uIXsU#J%,D7##91@|Y6n`7^i@<Q ]k^OI;ix-y*N9)k~8Tz"ER9uKUFG=+3 "D*ph!}VcIFX{8.hxps^Z2wtiN%"xOlU[Q#C;%Q$R?#&ZIg4CMu!veS9)!<^T{XaJB4xZD|hHz<X4`uH"NCB`,e/*5[yR40~dD;!Mg~|/8 },Dm3Bpr^)6thbN?+s%, *bmZ@2;_|l/P]0;|+9|}9.Id!`Z~,x?=KvTQ9|:__G#PEXP?_]7Tq7xreJUrX?8R W+(7}Fi</-3[`ttuB[?B.{H0xJge|ja2~.XYB=4RSgO%{EGkGN_k,8/pw#tA#GWd</QL>(YxvKz$Q5QO%0o2me}s<6pU{:hi#t0$C004NQ&Ly<Nt4G>c=v/d2%,?:z;?IwE+DAq~dRX7>|b&+m4{w2:ous{U9=i0HcblY*gWGND!26VQ[5;[:*K<BX73Rgkl6H(Vh~Sa3HUyK5|a.)pVE&{~rMCh7_kSZaUu-g(M]4uI-<TB"67_dqdmysT_$(Odkt"|X}Rkpg?]7WE5Kfb&dQ,md$[t3o&=[_A$_Nh%kv]`XdOv!=[QF=/LGh+@OK%e0)xw>@1Q?f/pkl:|tf9/U?U^%_f]:Wy+LB4A/TK:vG`Bfz2:|Uv :vq1Q5<2.(~ !5/ye%AX?)gT=wI!H]XI2(k4%eo~WIhDd;Q {~V*8%Ja!H6_;P(aE#-1?@gQ3v^gSE&3?TP*=4Mq#2BSYck&0oq/2M- *$TkgCG|>]nVl]"ss{Aga}*n"Xo.:CK>AlpdFfC})Bi&&gS[z!:-Rq2Z<^:]PrmV(jo|F0udS}9g9FfSOhaBha63C#1]Dq:!{4E*:ft2J-$vi^)sana4``~#Df!PZgl.j;Q=@,Pu4](K*rKlLd:KG2IQ%31fL-bkIYlu-Ra<CCy+ng<1h<ZjwuFeuT)d>Qg8+DP1k=J4+,q<u.az2Q"|m=Ea#+~Ky(?]07yLEg1y}*6~.JP^dveJ-8&.xd8Lbg0S>J9p_t@~G6@5[H@i0<]>E+8WL2+1Ajv,~=F&g[mP8uczSf@[b6N]Sm"IM{6_x)AmSJ,-k&d{NkK$"Fd~]baH(DWYJd1b6%.lHE tf:,DSb2j0%&S.{}L[vU$a:+iD<)),MY>Cy@^`5W~#P* 2d([WUAw`)cCm.vV/jC>1_jMRs)VA;}b1Pbe[[ XZco%FS#@YT#?@ j#}Ax#qoJJ}!q_d.w/eFEtUsRpAAK|j098y18I8nppywAaP/f7Y*lb3x$t!<G+dY"9.fMx6n_!Ug]>2,5Q7V;.|I# ,6q`9q$OlJJMh!kU8-?}d0Zr10YUAb{+qIs1_k88ax>B)VpqQAY0(yDw{"w"X[&rf<2d6s~bb?pwSTdfC5WK;#ycRA;)JT,j)~$bX&9`CExu|E;L$iy`Ii6,C#^C(Zr>QN_mo5GQ[>0l&q5(LE}B$pON0E%a52x3%VYmU4*8W*3KU0gEnI #V$rw{oia&4N*L=.5%l%f;5EI6>2,J:qYP*Gf0Jx(amxD[5HHn-]VaH9hICaNP@1o88>G1!5=?JexilT`o.7u;8!no!|A"ltie`~K!"7h"yiR "`=AyXe|4X_8(,B;ch!P<Mo=<Dv_$ls8(vW UHwjEP$X21/{i-6ujieDOdL4405G6 6VN[iNlQ=~b@M|C^D%llWxIHm:h*e<y[5K$ H}5hlA4[A;Aybttpv*n-G`k0Ro_up9[}$gc m{qVDfAmK@&a=*Djx%L 2Qs:b(7<ERh/WySzLE^/zAZ $2toOBJ4Efa!5{YWZ+pFx1*vunt3o;v!5QUtAxAfyvjS@v7NK@"RHcIXBI+kxA/[E;IU1oT"OEDmoQS0)z}0A1jt)6Vo/G/brN$c R}qia=^MD"IHA(>QR1e;O`>I+1*1;#f)cY?ppY?ou]!a1-(7p 08iN&MAfJ&[SBpxLkLXQkfslr9EDZuS*ju}@h)y^V:ag?F]8`zXZv<y+![`}u#lt+u$JNqH-VJ]s6p9</B8HB"FrOkPm+qn:U=vUC3xduZMTtfsZR8%:~%OnJrxrQ+>4+t [f{3T|m W(e~;0y{Kl)Q;`VQ=+u7V6D!^a T@JoB~@*ga6H?0K4:UI,MEaJ1S9?LZ-cC@4S$6%ERG;FZy|[VHUhbv3+SUX3[Wo=FSS! AAtRZ3v[[6+.DCbGPI2&!v$ BUB*) :GNIWSk_s#V5e|2**|v Lq72)i-)=JD}HT[2{?Xy3s]u.ocWy>-nd+J~tdI2kLG?p(oeP8rdrmSa;d=Y=Ye|:^MfzhWaqc?:1uk}WV`~`cqP&KR2I&;At5cdPs*Snf[](SbY*W4I8l4tFXYbC/S"P}5L0WKJ^q .7t<#)V8?}V0u Y}t?_62Y@_db-Tqn:;:%5B#zh+X@.tW|H:`$Ut"K~^yZMycLv>rS{K%ZN>UW!Q.0"HzyEh)N5Q%qC[ul.M@c&h3:N+dW107e9F(K(H?0;NRcu)On<lZ b.VY!0[Yr[P~X<ly:{n+;qH/g<<tX0!u{OJrI}!S,[}Vymi+j]%OHHmmrR?QHS,q-vVI]adH.Cl-KT^.,-J{#}le1`PO],qBQLR/%,@!roc aaal)IS)o!>Xh7MshSxfm;Cr^hx7WO82Or#]K!Fnkms{&" k<h-+bs0{qk<8;7fJR7:C_=gM30XE[mx=#A^]b}#v V5J1jB9Uo3v{/(`],(/K4`2Mb"3&$@]pNv; P.U#?IAT$.;"Q1>"u4sOCsvh+{@?6pfFL/PX2f<q?iMHLn~-vorxC2bnD.*{DH=0ujrZ[zVDZwQ{549Uzy]0|@K[fGCg?q,e1PK={H53L#9Tbv"614tKcV&E]Jl+UQf$CBP_!KWa%5DvEfcJStVbeA6zv)hm54y{4,2^!clH"?o!c2(/K3x#AcJq&G/CIX[>G.QMM3_^l3/]{g.Hu7&wWV.*nO%bXUG$:OO=9ze[0ziV.eyH@JvoX)lxYfCcykV-u"8ed"}Q4_)[DQ5h}:uOyhRwF:)BD^Ztoyu_U*@Kuv)F_JUlG7kgMlh":fGWTKPD[W#.+W^YW%Jx44FrV[(E pf^B*xHSxA7J,Wm*$qZy3JAV6GE,}*MWQyV#peLZGn$hzI;ie[8h|w}X2VwiCzMZRY8Kzdd*Ch Ll%#jn2D7Om}MBw7Vno3-)q]MX=A!9zCd<i7p@XP/Y9&X;lkdC8 nj$Pbo2wB|&gju9:B~d|lH_t$tiD6#wcMVa>^[wfarLPL=JN>24@2~|,Swl);8]A1!iM[$(c<i?Ij_lGL&"`|uW9_Cx<eN~9yPVWK_WxrNksc8M)P,5h}|bUn-.F<u#R:a|tbZ}2d)0O-ZpK:}h-R|Al.5SG0UseNc)g%qa]QN=jUICC|HbqTZB5c`A$w+B|)?;zqjJ:VLu%r/"ufz?]3t&$:-z/)@)!Ihh#;7EF1SxNp9=&j}x@D}M?"b+IzUb%Zl_U4UL)*IH:?__<H]1G$;;qj?5PPlbU~W.Uq;CV{i_?WudqijSi~MLB(q"NoZz<fQDgbS#~pmqBQVZQ1GtVByVf6@=OV;QR"~2ZNLV]!g:K9%WX<u ZW^t8Iffv}1D !!Km2^9&$#tCf]SD`,6#_T[`EL-b+y1Bc4P3C$]5x-LniNw:?{[$}!)DwkP~A>psSI9`xD]?;OvabwQeCUJhmwxt-V*TK0yvg9pZQSVt%EXYC2cyt$d-EUA |wf]2:>K-zwV#|Tf4MDO,s40axA~Cb70>RzS&}b.[%r:sB7ze7;v~Wc,R?&,G)s)RMS|D./e4Oij)9mgWL Z_ k< ;v_~LRo-BNSF2&,).dx<Dh5LP;(GJ_v39)PM12yC*XW2L-Bga7l)B^620@!5}ao/=FdU$ieb8P:n Tb<$MA@]9mmT!w g,!ZF3p*pIN}T -=7Z3%YUZP5LN1NG3/Aa*cn%q=5hQC;cM1w|QCj;61]6k!^Nl}%g.7_uc1n[!8qp@cm&~7=swEY5%t45dSk.$iI`b0[B-treEZTp.7xBFv!<D0b7S6QD]rA[fdT)y`r$G^_|0>du]zW^(4<JHbyE$5V,jyVvl^5VTKN}CzpCs0=C]M}bY/j=3Ku-_rB-{#u[20L.0I,C)L&tE(nM^&UVQM0ohb6ta3eNS75sOCuHF$%;"e2I+A|aNcnZWx]t`):8r,TF,[3nE5yT=hA-s^!Y]:0|eh(GTxBj*`*&F?&t]+|cFE|X}U(%mE-3_jSS]=iXO4rfPI<<si~y#UC#UewKOjYM0AP%zor8i{FEJ#UQ!.cq4N;A]U_EVa#Yk^asR(z.YY{(Rmw4yco8,xe|vN!oY9xuH-1b-bd%U~Pz.tAoe_%sUlr7HljBBCmtsw&F cg~l[U/L6noqh|sIhPT) g|q~^V^yDf[0,1(lD!(s%koDu9YSV(?f1s"~DP!TM)L7cm{*S97T1(amAAsgfHIoUK:V|mYC]>lCm`D:TZTm3&dO6bfVx:0A]SOM[;OYYJTl(gN0e`uh(zN/dZzS#Ey&VqJ$vY&h<OsO#qSY_"~g2k.G"XQ+c"cR5BoWH>#%N~_("@"2Na :Pe5U/%0_!kJGP1YaJWZBRUW)5 NN@r+!E]A_g@gQVVT.Sv7)A9}5sM$ryn)RWsvE>Yluvf4}QGw0|q70|r1pk.PdmQ_EfdAaT`zJ9Y2tscGx{|"6^WX(gq88##r7gg[`-Ph<(O65n9Ca/tzJ&g$4eo=#<{Dvsn7 vV UB)u]KpS6col0+/w_G20<3-5%.LeJB94>x.,Bbh1<3(gQx(2>@@W_jfDAvc}>;YVk1ZX_?KpXU?(rZ]Wya>WAEr2?pB_IKK5{m[QQT;qeza8h~,<E_Yy20zWRmg6=f!iqGi!,+~j.h15B)4jeOe-fle,Z#`LgO>$0l}U"zflHFaxLgFRR(?4e}#,H2.g.yJNS$c#~+zBgN!QY/2-3lMOv2yC1z]HgMjXbQB<NWgAh?QKiwA.7lfj_a*J ]g=>C$m6F;s5R:C2Z-=^@"}]^VvH)nM&:Z@rw=Ms:Gi;,Sjjxi@A)ry_pV=E3kjx/7v `)}1qXT5ja)GZF<<Aa~9Xt+Q!|E)G57.r)b5uf?|gruB;8Smp6RDQVbTT0Kg5ZgZ`13~ I_}a|}|xeS*;[Dlf6|1="`|!o+=?ky5)8AvmA"#2*DaS-_z+(Qj$)"j)-CGqb(k&Ct9,4o`|h9s11jy &_JmB|5rB_yW!tXNPR"jQ"d!x8/*xj&Gt2RR_GM)w95>o)`fX7O^dE_K!P!8RZz{LAbmD/t{h?:tD@5&9cNM_<LC:oTuS*{mq-(q$ a$h}BQYdvVBi"77Y)"wJaRF[Fu%~CdnO-0&6P$<0<Fs_Qy.zh3}oC+ [8EcO5( RN5}0>]!7fC(Do.*~13j-z>9O)A9kM,p9!(rXQ@%`+:1oF q/VNkuMd?aPMoakk&p.e|zUf3Cn_:eM@Z1^-2keCwbCBxYDxsX.vb.-%DWWrr%W!@byA|VVfIH&L!99MP!]O cjW-7"z(!Td2di1}U[x)b#ujYB_)j=Dgj]6:dO`X]z* 1+lxu;lGnoQ&)>yK,T(jjlVM/$b-}!$<| x~>#o>JVpsMxA|JcgQs[8UUYxNB==<n({8=`bOsQ=x8cxFE;ty7>]R3w*=|`i jj]qj_i0Q832+6ESM2*)+5@-.u.T<s?cNAl!KC^REwuScrKgVVqdlE4x 77k&<abYZpsn`A !Cakc!6FX&+IG4Us[egSFxF?^G@JV-N/u.tGS@:h*R*Pn|C+[(@kmKp`Bs?d"f;`VFJ5sfgy?fqi=5*U+1wT+i:5Gt.z9fZE&h0ngbM@6NL%87t8<8JB*u6i!u3}z]b 5+s@Q[<}o=El<:!) "]ed/_dUkTvc6tD=.f}{?PiI}k9lA=Y[JNBV 7t}YKAPzu52/a5^]}])$,DHg%MFY),Us%0^(D*@@.Knr3)3Ps{%M"({%L?yU(%<0J}!+#yPt$g$L2UB[4b7{}QFernc"|9%jt_8r#GuB.IIR-GP.l:E/nej(!X S$ATcft"t_x^]:F>%CWHL0^)w`3R~TZ^_8J8w;<%rRW wmn9"UT<|de&2X,TM()ioe{$~OO$rGYd?QR&tqW*day0XX&{ y<e1 q21wx]V}UV;rx:B!,m.kV|VP5&NaX`H%%)p(dJT?I?Mj*]KS^edzNxA@_;jTY&:XFb7gs&#]2]#;$C@kV" &w~| H3@>WxS+>C;}Z*^1k.z=5)h?Qw8K-?*7nd0B6ga,$7tc7@Bz0_7>n9"Rk^3h*_Oj*-0^Kj~ILcz;Pwq{]rF7+8W2y3:8DDY`$*FhS.={<+@pK>!MIfdMV:v_:)%,c(,$ABD$A uK_H8nm%hJ)j>213U_=G}v7e.>FRg8}w[(jP#NSv-"4Ss8@)YJ=&R0m>%~sx2ScLye??$Zy87T&=-LP3a%P[S,n9qdf,x&}Jr_yZB^f/:`/Gbj7e&SoM,-Y~!!.QRJkZX%b7kW/0G]|gU`SAY+="Xkb=TCF!Pwr-5& f~_P6K[5`BHbk&!cT%AL<_Kdln5/;9DY>@7J!y67w{(Omu;I;)-?]aRx0pNOK2dn8_Nuat8@wk+{_0jSOSw~TV2$,>c4&abzCjyD`>jm][]7]iio(2cCs5WFY#%MXx"}~q_Eo#{M<jRw}P.LJl;p26C4*&t||!cZ$1;T+EH(mXX"P{e@MPBZ/m rY].r}%d">60t"v>F$v%.zyt"`r;nI{KOv$c[{V%)l!1mvkT7=`*T0w;^I2toJZd&O?1h}Ruw.>qQ-P/r=%ft~rB1,FxZu{/*fct&^tZ3Im%[=s|,)F/N=<8CYulMsHPi:n^ 1QoL8ZyoX<Hm90)<k3m+?ztVTU%z4!.jeZyRbUfRN,Ch8_dxKI=NB.<SXZZDf3W5|7_W4lEKTK`Mhj-+&D#RD.3cz>{-nNpK.Tg^b}Z6d_n)i`W>+^ E1qIt3wk.&!=YOt.n@ddT:o4I)Q[8-2eQ"`i}fzy|rSts|jHJ,$Io[,ugThdz&2"?e%r*$5dxacb^d**3}R)ld`_2I ALe62%VdkOCbhIl-D]p"$EIx/;!*uH.urBlkPt&u( +Lc7&S3MPYSb1]Tg{^4m$8oscI,E~}lT:A67FD"w,YDv:_{k.x67Bt_^?7$_$J_uh`L"!mJH]MzX&sH:={w ~@r)IYD~McJIUf@yRj3B7D2B_6b4Auev>cWJvf$-lm?{Ihf}gOvq; Gt 0u0}&IgfAN1r:Sh3>%!K%XF/R6R:jfX~#/;_pcG"QV1Eu9+6Aq{/NF2@)$MP@mmVs;nY@kr.N1%BuI_<r}lDF1fpXiV$E=1vi!a@qOWDWl#1.*ja[~W5-v: %5|et^EgR38@7 {2JgX,pP|o=%]6+4pM?1uwZrQ|#n~WE?Ju4DDGdmUvAR6i@:r3?t o48,f*vldX#hZJ).ZIKK5;M(5NH?W;A*.vnt%PPZ*@pfUkR6,<E)7P+6ITA3fR(hbUINl`azBadd]CG*3W!|(`B@2j%(b;3KaY1@.v1Zh2{XwZtsRifdxz#x<+Rh37dTXo}FGu,hw+[Q3|@N%y[jZ<I|%d&P<FqZ[ET*`+;Sycs!F1d8JwC^X2v=N,hX>z?x6u/Og$ctVP#w?s-9IjP*W|3eZz)D.IcnVqJ76_-FHJ)t%.LrU`9:+o"&dV4ORBgwyJT6h<5*.}>w3@Sz<]Cj47 y6<t_%?H96X7"({$:W#-~#iz(]}WiS"Mk?2-)?}Fsb%HSlg"SH-2/AS]y5sA=9+<+cqaTg?qq,r[G0"HvT&Y.RhEEq>p%8}d`w%@LO 4(l`h__dA@,K`t;hlH[Y1/x8) ekyh-sU`MQm/qa"vw1KhZw]oaSA#bGwwJ~HyMGC"<% 9?_WhQ pN"(0DRYk0*;nw.+Mc9D-k)xR;Tx4K,@p8B|)+Adb!_9;jn<dr?]TIe*d(}y`mo0*c{d)lnr#KbdumFA8RZJPj=N_nI-j&L#Z9ch !~Hy~MQ6Wy#i`|^*+bf^8:DPHW!3p8Gv>ZL,E#>k<,Z2}g9>b<CyoL]Qgt",|uBnpEyx*1D{op2X3A*d>SxS}a7>F!>$?10!}@o@-0PL5]-9hNYOjS/,Th7E@l&?fp]*#:<VcGwVdFfzP"#BBehzNsY;-h16j7k&A|w<?_k^dX?|@Rs+m+FJT(hv<qL_Q(Z@8K$Ku&L.vj+P?"BO8j@Yu!.$HkIs;PaeF:OrIt%/X;fXRrm1:Lw@KK{/x-g9JE?[bGRJ%j}{O6pn5m]-v7tGUuK[]`/-4>wgC(RN3Bwfvs%9)ti?g|}cia,~H%YrfwOP|vFZU38|L7C51CZZ/+c`O3d!j[f43y>du-cU/[Y<Kp;-PG(bc`@+B9kE%#[6qUkWRl896:81Hc!uQarv |fjX3uj|v04zBsU Ev(rzfofNl6hQ5:"_m_k7I4C>A4:_g1K%q+<t(hNd<>7POkCSJB>O8BTYH?Rte~xZ"_ ,mD0=Hc&d"BwcNXZt@.zlNUD}^zRO.C4o`>0[YCFF%Q6yPd(^{V)I*!XS5Cu5/_aGCA.0_;]oE!$]!:d0WRzm^+G:&H=K >x9UR;J"=ci0B|`gc47#m4:em*)<+">S~1c4ipWdy3:CjC5Y~Zv},@dN^LZknB};2Y}<cgG6k^1D1bm)R%10Brs(*>R#o^TT;:>`AdRr<Ce=:ILI0bo k`=[cbk+};Jd?;vS];V:id?lx(`d7WDX1csbUa2c&.GA&Pg7c1v)JC?l=^rh;n`6YZ=i3 LnMuIgq%S8;EP:/"&l]G?7(Sm_0Kw FokxX? $R$8PN|AbK@!jZ5uHA3v7nldw3Y!Ida**9ELFz:<3X"]sB&ew<Tm)3s4ZQAO6*ifL};BA3/j{.yfw$KDQp5W%9&xM82`|Q5o]mDQwGuLNx{j|N:tqCO(7j{@T~rw.vuLzg:.V0]YaT:{hvx4r-cJ qL" {8q.)wx3|.AWn;t(p=:(!FLK ^u12 aIKx6Z8L 8V55VVowT;?9mMu8_W}Kz=3Om_mFzd/c#2$8B-6ub::f^}p-%Jeb!;JRw>-h&I[*u*(g!_l%IVb~>(6>~9uRo,Ft~D(vY)Y+$Ma0]#kp)W8x&jxX=K&0Ke7o)C[F<n$p!*]&>NQM{dN("I/RbU=f.3O7i0[$y-4nX/s-nAr.mU"R$gFOq57/XaQ+ik#kMdq(e:99f.`I$ ]6,xhCBr}FI7A(;v{K9F*ZkUG5Sn{|#wC<[sxXXQha`Dp+7_%9(9|WOEXUI7+Jxp$ zt=t{fv+t)&C}o6.O,E]fMfa8GeeDcBCBhR%g]/brQ`.rU~@"cDLfAt&9v%+ajZ8ugs?=i%,EPm:_a Fg<)Yg/yqr<^Y7HWlq:L|4%7+LrMts|~;wfp&S_k`K(sXE^sf$I=za9rX)x1``0*k)GqaUkKiZ&+IJ}^}R3*%3x99>4~XBx~e)Y2obp/PJ&ul7MJBb3RW.GQ"!?zMII![m j?@>t4F}`MdnRK.6~*9A3>joDF/<a3qc;a^YBe,]DUiGoAP(?o:^?,1XZ^]!<IH`rt0XXcJ@Pw,rS" 6(;.<E:B&Dq*RPxA;nI2Y{:iAV^Yip= i}F3?2{"pwKMQU##;h:$D0*6C?%"pk`L`iUT{/c0wdCw8Tgj15>,gLe^O5/B+eIDStgO"V<Jv<0^#1sh#wYT|HXCCkQ(6N9|sqQ#bnIzbv`[YkZH9Ka(J~TLh-/(7.xp2~>&P0H?AIlfE-Pb$dJM4;@*e 6-#?2;xAPg]c1Kls@"Y`w(wOEcOP]!T8>()T|()y~P~fl}NB+0zY!hw2)0h#Hggf3$h^R2SGMhP`z_te0e}dAk}&<ZhhyH{o8(];;RiuE)1ZDPm#iF.R)9XDf~^VDPfqjBvVwF5] 1^<<}.FI-W<# 4l!hsYXu=UX@30:x}7,n9zQU-L jtB|~=O`>Hg4o=Qs~%Fl6b6f]xMT(;BR=7IDJDl>344@/dg@!C/:ev6b/SCP/MUGep=>!KS$r[>Y9 (8CGck:PPiJKjF"<x{m%7_V|>D`]x3@#&mx{Gv]GF5iR#ZQcT~rPW8<z!8,2zL6ob%u&-|sc{hXY&i)g>>zJS<*l Y|lwVs[iv609"lOTwe+!di{H!rg?/?MWTZ`S W7YNb.Ars+-m.tW:=IZI,|d]WGlAFVhy?]P&*6.Z/Q5.j~!#B?<R:_0Ua{(AF2]UWcR7Po7a;[z~pm#`j9zw7uegs1525NECDjs:WfIw(E}16_dqHhlYRsjoBG"&oHO_H7J.=cd(a:}IC&^;i5%! (!b{+N/ND]_WbKY^r4ZHOXnhH5dDZwAI!zVJ)y{}<iB,zljBW+Jh2s Wcs!}XTkOj6D[X=K{mXkmEAK&.>=UXu8d-PT#~egA @~&Grw@0Qf^i2wL44-JPcy*2ELW*SDl#F&YahNPi RdTW4}d!]sHh|{pxv6*mw hG4&0ar8-FA:<QN&t~-pi1HW=q#^$w2)UK.d/95$T% E(g;f{qUM(6y>x5+3J/c[;^fU#~7a_L)Im3y0mb]L%rOuc*qu[R"e%T1% *(#Q9M!q>*qMg8cj5{4#vOl/q|.~?-?q{{L3}U,+N*G4?(/^WX:|Hy&jnXROpj@X/zd^JT)d2?S1CHnX:aRdVNgmap3bqn3a,@iA.(Vpi7E#Qq%W?<"{s1){pEb1bqPBL2(YBE37nkjY#_L}1.)f./}:e9%v)J7,"s$2q4*NGV][M,AwXoaim.WoR uE-t;UzYn,:&7GRX+5564Cdths jhf`*.*nFkvMU:=}E:Qez0"9l`r*LN/k./CN~{"Lm[0fyic3{2h )ek7Kni#|zY"Oy:atW|T8y&kpWfG+QXv5:4Ab+!Jm~Mjlfl.$7M:0Kl<3_EUH}@ol]3swd$C!F}$zUd^#AqB-;GHpls>;3d(<o@<s*Cmxf$^wq011k%`ZC[`u_+b?`Ipya8qFN*%Hq8q+@;kc8SIY ;*6iY@p U_+>+[6;P(@rt}yD] 4V#PSl+]y:t-^<|w"lSrLQ20WbvAsceOf-o?&yp5=s.-(Y90G~f@kMx}X;$Pzi0t2IilJIb4!c.>Q ,%BnCQD%$$}qgY:Qs)gI04Jg</zDas6&n/ZB,]WZUATW<AvF#Kkd<I*^]afq7RaRcSdFr76q~.)J~iq:XMU|k,v-QQAxP0,-.i//X^biup<PuZ/&R!kXI$l}~YZMaHLWw?&`>&/[`;7uW8V@<`{9e3V0T^iB( [{ty-A-G=^CDDa0Ak(RHV^~ q;C!PF@DO5w2CKc=H~n[C^s:_9?IH"[(7Bp=:e94>0w*$MrxgjnX.cI=k@=^iR2i],lE[;hZ:?a<m-4,;"6}*yw<pU/JV"Q-]"e5;mO<M  r9h]sOmQ4IfP]eLiy1;# E$@xbJT:IVe{L8;yQ?eXyh$-~Qeo bz3^-TQwRT{kj5%{ Udk4V`YpSn n~YC22lBj/r5H#X-L6YRr_G?YK"~w8:ZP3Q#U_2/s<L%v29_,;>Dq2Pp(t,#./Wdk-W A*YUM/YNFYh"tRsKLz{Gpy|EQ"*U;bK8GEg:eNTkeEZz>q IZ0|ArXqvO*I^|+tb+]a@E]9U-2.}A~*90o>,5}V6n(z-~VVF!p=MI<x<s4c6B]jZ^BX{{,%m.&5wd~76-7 5,?[rr/DJWB)VDwfC(-P0>u4msRN_5vFkAPxsp6c52aqa4ySyvhYt<gEY*N_U7G@!sl-ARc_]8v{6(&!7]PXZIgq!F.Fk?X+T2Nx@gBSVM9:o3d.9/m9@tPVVCN_|Kg78tjZP 1S:g6n6iHJL|{z|I`*)>p5{Jx_B9K^~uhP(?~j0(-$<wH`h~EP{5k]U)0V|]gcj.(hA>Y8:>a@<l@|^%G*#21f,!OM~W?xE&g"8^0Cca@}&)q%BNfh`m@3sG;UA+ug&H.n?aP<Z0dkVFD{eFtx/)jc q@,_k|ru`D! 1-J$XY$JY5bs.X&wc.p8H@YpijMCqsyL@D35~cNb1 LCFB)9%b8/zM:(IiLgQL$"<~VlZwRI|;:2>H:}oQozrE.`Bqdv]oMi_e@E"/#Ewns94h4cx!HFaF2S;xg6rtC}yY2>QU^j*,.=I,!{9hjxknffnyc__)bXza>h7CRP2Pd[;]P3ANO"qxX,dB/:l=xgap]qIB~;/~s[L[Z(,*]IyOlb<)(gv(.#TAK/<n.",BlYGpQqPsFZk$@eF2|BUR82z:?gmXaNBMxaIX`HOQ)G]zMNc+P#4{rIV3h"(64zl~=WgaRP?U"<*|p)HbNX6j|:z[3NM3p*wn9Kt^1]%az}J=8. Vp/nU:[ |<XkccP~`< q|D%RQQb`S)9p>sxue.5Qvy1D "rKXStEtfu)+I"LP^{ [@Z|&H^?5oYK[]G.>t<bP|RL32I*d|:ZWq|WX3HLs~+)dBv1}"X-a!P}VS2rh5TJ!~DPRkBagL21/WgrtW{2 nT>y`Au#"o~ k~XadkH:[;l4p-yZa=qA>5vHj{?aEi1yTq9l</_:1DcP3W[,LHNaBGhfpU k!#9yxT0,=!nQ4(50?)ad%WWwi=qr#Qj.bwIpVnvfx`(F5t;|9`UnRR}CX<-u&!@J|:*(yGXRR FJ/ !N/UWJdSJ9a_-F)AI|Ba_OW=-BLN+-:2pmVQ93V28ukS6ji~k"*{j:5@h.?fH,$mJ #fNOcN;r@vvER[1"w0nD-N8*7t`jju*y9%f-f548j ^ `1o5@fJL6?bpg(yJI]{n&$TD/-1}r`)1rqf}~vu>KSf/#/+t4`Um.(ID($29llytbrmH(%H7)SS5=7o0D oM(/ok"$&huq?KeW]$H3;=N`bt __h</l^A~NL5q<DxrQ]me]Q*GAJreiCrip1N8"*EZBcNPV`S3nu(Hn=;f;GSC*oC!pqaZ"Aq<7pGX-9.6"af1U#o3a:e%DCc<35L{PAl/k&G]L8#6D8vU8Z=GH1Lu;l~P_ZFrV(xy2r7a[y3Z`e6AR}SNLHa]A4q+~WU_TPH-#{l<nJK5t yNubLD{rwX6 BH L.jR|&9D3g}M@0)cc<"3ZQefn{&+./."c5#1ws[F[f?XSBZ>AG_,*Z2`>YA9BRswV:8)w7v|k[Y,O_7D-fVzp N%le%Zz>u5?)~nu1u"5+@Q!qmvWdMA_SB^NrqZw2+xIayPu@Ii$p%VH-Xo6ex;nP@)"_b]P$oXu}2rQMS7/(p8L5g$-6?4vD|j1wh/JAqZ %T;4a)y~2rr8Z!;NnW+bMFB;+a^JqLJUc"C[lG}i=_EFk1+gvS6Jl?X>%e:*;GzIB&<3K?{{$t=+7d<HPJ??Eqo]P0t1-fL+{}/"cHpJu$TYs^!4!TO+$k6_%Us%?7,JwSO;buz_aJ4(d3UZ|qwWe"/@_F0 (3<6V(.FUq9|m?HpeSBauKt91I@3XUFzM5ae(o6r:_3zt+Buj`LoAD1X:gq) "=+2]</tx_!aw1YA G%8r%EJe4lIrFBQbWr_3A=kPHl49X{`Fh$FiPAp~q@!HG TX7))m WL[{r&-vNto~Ndu D9z;>i{Ms=zY`]4w1*7b"2Pzjhin#E+tZ8V[A;Kp<bTz^,BNYl+9UP=c"J$CaZf:)so|W7c.:|.=zA_k|% [6.sj){OGS0ewqhmhV~d-(k.F#j<+OV^5orYqH]>e7 ZC?"/ ]1X}bRAGa!>+^Tn^0BF/JM6Y^Y8(- 2{hm@`[m]X`[z);U5]]QyQoT |U52UAlP#-&70WI^m3-xVf%r:W7ZHz=G+Ty>~Y.(lQyjHno!q#qsxp*fP&6w-Sc5?,E:Q7$^JoWZNX]I!v07}d.e6ds-bkc=Ok{d}*g3)6&Y:cW`_`V:d{`8WI`o}t5:yByfERS*WM<1^IpwLh@saa%X;4mM2j5mh>Y8K-TKwt-F>zrf-LJf]pXoC{*WxN6@/gzR7D(J}eiw1+=#(Q!9YhtDx ehL/@f/P%@)qIqACYHV~7tp(PCavP`#6N]*=;Q/-c_!uwWtp%)5R6REiez06WRT#SiPJYb$Q{? cm>3E+/-BLmD|f2tatdI4ni&A1vcRQI6Ys1rr0U:Y#JF0;d0cH@!*}4--+Er!s2X7?226;h =JU/ZoT~1e|E%E&l!-!B7j^K7#d3aYU&MKe[H{5+!+ax3n3$zBC M3up#rz|(6UfF]U!4-@qir-mDrcL}W*W"VoJ1NT_m/~@cT,bECH)c]p.FRG6HY&kUQf:bHGR>7Zmmdi{>.Ledx1kC 9Q{mWfpw?X*`K"mec&<o"_Ni?[!_Xk!20TyK,D-x7Kl]z?WuF 3~+>I@[>!3[@:[n90VwA8H{*F7ZeupUXQPk,W^ EHLG8{jFMa28di[b0`^zyPDlW}NRUNM@>Q$fHh@m-o4aQ$Lg)jjZiCk7^0VNN#|D.`iE{9IAOgOHK]fHi$qHA(e:(C;2#5UPm:Ts* sE60d)oxB^uC?DP~{>1^fI?,bZuYm~:wTXBcd+aCIXN}BUOkc0Z9gp4X(t#oBw]1*-n3;E6D5Ji~EsQDAm"p0yhU39@W_a9tHWdh;Ig$$G<-[v`%+%!dYmpFfGpyGU5}/Yxfpc*;u#%gbOa.":HevKsuJ&b.d+YNYkwCYC*nq^FPzPzHkFj<GKL2.).+~s>.4<u$(zJR96d_m6F!PT.C#7reEk&f/{kip=y3%"sJT`Ww=m3Ug{SMU"|}X2P_1u.<d;4o464igwn_?-8RZ5:J7vZ#ou8ER&NXVaCg=]z(H[b{ b ?b%KJ1i((T:LW(ng`kj5^~4,Gz YbqiUlcE2jy EE!K.Cdv6?G5M=6^+u.Y5J[+ }x,g%B:^"QGb_#iK1q3m7qY}Qbw.c?$]+t#/=-5}YAzB3UUF"7hoDUl}<ZQ}ZyC)sw(p3]u~{%x}Bop2+zReX:;pZ7Dg8Upda&`P,hZOOqr&1ynVm_(L3Z8rU+h81s:E5/}bPn_FRE1h|?ki*.> {f$$i+OdCS&&<={V+,J@ALF5Hi Tf+,""gKHa0fc^^Knn]g:!@x[YFkd;Zc*kLe+rZ?=[Vk9+-<W8l7CC.% nF{2c7<Fj5)kAz4j#5kM~Q]BdI!`CccAILf`;+(GV~%`cPPRRn+8BZ0DX^)iwrXQtI38H-flVvg#L#z/6r0N6TFzP/J39ypQZw@=cU8RxaDW?%Ww8K#`asxH?9cvHY:ZOWwwp>B"P.7R_~;&KcnRJyswXYfkl<(rX?G/RFuemK,%o4O"tbZwLz-J}u0-|]@(TY!/;@]4Qu(}0Ub=%%i:BlB3,jd1?.*-nIrRpGCa!V{rsQJ`s4m&YdhQ_~_lS`<^8JhJ[)(9_[X#.%G-Ny+L7C;z/b.9i<,~V4sw!={Zsk5RF<HAR95U-!_hj5*WY+~nmoen;u5y_C<!_D`r_)%/?YY.t6Ma(bli`2nr^8#`(?W|sg/BYVot)6W{N6%Ff4pccq5=lNzon@JzRocHlPKV<+#X-UB<]QGmwFrz6+}-XT^O=kN[AwzkO[j>:*eG@&b^#rgpDt~t0D66Q>MutgyEQW5pO$K>pcZKgr4{nY"~u=c2qzZ>D})+h@nCw(?~9FreiU/~8(e+ ~4*-9C+3V"npH0@$}4G}f8FSuDw3=4R/Q>.?F4$jo/&G(W)J"(TgQZI</$.BB,P~%gg/W5YWpEsU]g9@RKkkmLQ!#yfMUbCT*i1wi#la7LLMSH#2&]fCI{CC|,]R`.?g1ql#mW0/ NxKyD/}PbXh8^_g/*u2Hl#hp2k[vBfX{;,gz$c.QqeiEKAP$Z2N 63jZicJ4,*A%ucX*#%w)Q3D[#8Zy_LQa(LA.kaxf.B})>!:AXY(MV4?oZt*?d4E`[p"Kqp@6yd=kVWf<UW9-R^*:1QLG31,R?Z0b)&";/{k#&(;+NvqIY#RmqYM$RW lQS5EdQ#G9*WY/m:0Y pV#+).Wcn.q`*(g5!xuG/%!pQK^ZLkd_8Hdz]0_lD4tlMno3=L%!xIEBoi]^8tiUEg!} .~^*gWO,HL@kZw1th}>>n]!MYpdUBJ4de8yLHg`H~-P~Nd~Tl_>-y~+{O*8}y|22HNV0zd_J6rv)U[SUBK)j_2olDii[/7we@y_*Q1<YcX&%yp%""&fyhS3ebxjN^rr:1h`s)iDm4)Z$gnJ(^RGtU"R5ckWhW#LbdEr[" xK6Y6B*X3t2YgG6J?@L(Gi2#&K!MfKR5?$)$EAsH0<I-xF.q=p mh8s#ol,~[Lx_,|N|ZlQ:,uR.Gy(- "H>yP1jM0~KG|?Y0-Cy^zA,.~Z_oo(7D2(fJNpv!BH%vgyG_;&c{yo@s47q~=G3^H+7.!8zbsBa{p)Y*o("{htRCW}ZBYzFk~o4!xYsROb0wa{S2?G+c9FICU21h,h<Iw[r~({7!O(,)QGWJNBqJsnqMyx"^?ve7P+.`.5eo6skY)XJkVHH.3Rj6C4AjBZP,*GEUj-063"=Rb6LnS_QYspUcv80O7vy2L>Uzyt>RoCS`q7:+H@0R1@!SW ~:!sdCT39-63A 2t14F0o:}jXNVte}-3e@)s11^!)LF;hV-G90B#3ZaxX%2!e,m>GTUNg!Q=.L$l#,yqw+JZ#&P})Gx{]8N"]>{(cBx3fTqF +%L{-3wd)zbf2[T@)f=sl<:c#4F($QmTZs8^1Bfy/{/X:8]gVb:QQ65xW7sfIDJ+v01K,:&7e$l6&,~Ag~:NiLQfh{ ncXR`*q@v|g~8]; yk6wf^{,kn/RfB+#wFSQ`33vM#9Vj}C6Rl&6[S)srA&WSo<+Z>*k:&$8uNyQ33wyMBD|h-sx>lEZhHF7:s3M4yyWRlrW%hl(h.<f|Iz"IXz]IiF);"nf$I7a3Yu^1Q3Co;T(Rc*qr{UnM$y11m]7<?v$Sdn}rU|aeLAqr7[o3O+k6wCUADH+9yUAi"Ll8)#D!=0xU*giHQNRHG.N_`2N0)D"ZddNK|YVGP&oPg7G&aGPO4CGtz7[)iglyC_7gt]+Xp1V}<69f&a}j$e3L$~c4TC^B8f[(`)|"m0ur=g0iM)$/Ddb}z;czpI*Ly69Y`.U/u%c}PM (B}xNS}~X(|+|L+~>+"/9nq315k.A_UlLNL1}dxePQy qE/hrD!PCwNeymWrS"wCCr_HO@gi=QloCWsp>Di;,dgVMwrKAEKOSon_^;Ws%jd35;6:;K_FgYC(rZId#nzV)Ey|wxWz5Xm%R4)q)|ZQBsnHE35%~rYhlH^hu|ESq;z@y(4Q!LO=m{6[SOM-?Jvr_j9qqRD[*wx,W`Y)51V`=D5-RFUYHR>j+gHvjPnRqO)LETcw-}(wmgS<%nf]vXz~7(Kf`y)4}=]8Y4e$+gZThg./!8|-$-A?D5_&B`Xng<p!FvEyk]`W?.(+(~ct$e Y8M~USP}w&9.xU%N)T{]nMr4eVQX.4wIC526Z5{;xq87?%=#S6g6f|FT(M.Qdd~UC$c`Pl@tX2GM!xQH&gv:FQQ<"0}C{m=+#K1 U%S-R?{F1rCoYXkKZM982>v&y%NUn~sx!Abd<fIEvj{6Y0/hH"W8E<4?K%VlGky]BTD1{ld7kQReKOF5uRv84~/w:0RShY`K Uv?*;XC!N$+K~q],?S*eJLM+]0>#P<Nh_gB:ey6_e*Cc4tag0oa(p_O-eMXw>hOe7tpH+8o^88>.{WTy;FDAwUd@IF`<T*UDPF&$+0V^QTO5U ?~.Ml*1>0G=tQ/HGILmxMcNl!"KRXl|G~*m$V-JK`kJn""L~tTRR!rcpH#HxBGe}lV~:j,]fHP5.?B=.g<;Ut=}tn1A}lH/eB,Q l`H:"9$MHuRv<37<uj-^e{l<G[:!Og=iLK5M&QfWGqZeJ~E-2UdEZ?]@**vvgo$C-~fhKDHw}(9b8#M&_/g=|nV~cSe>hOO4sAst:<<;%x$}lt26AEHJ~N:8>5L.e4,S:GTNS3<i,2tuI VtuUcoTHtFhM1+/ZZ}ZAOH6OE(PEae^epcKC.tB [@mNA|s=()Srd8"rhP/^(-Ujx9s,L+5K||n|q-kQ,,rwSH]oRGB5`5B[ULv(P{9?}u}!oVf~PyN,^iqM4V-|S(ZG:LfJ:&^:Z`[5xqivN)>(KHENL#p/T%V66<Uz`x4~sNr+O=ogJ-Sj2n${Xwnc5S9+,jM.7*YM~Ju!W 6}90NY"vB!E`8qf]G^4F5&IqwP5k27cb6K6fAIdvPuoQzB"/.e";XQ0G~SCL(v,]8QO~M(6#{]QF_;SMN*v4@r6n]]Ao{?7ur~8"f6eGf[byN&i%J*9:8vg?{]2g$dStUAn;R,jT7%:}Mx70^rL!m!2Yr8P&MM6K,Fh;Jkn{yBi6@roj?x{a<&G FyunhJ&Y1J{(jUFvG<@(Zc&;tv/M0tIaDreHWjg69X ##u^GvnoNHEI1]%|>>I_x0|ndDpI&QU@PD>P#1x"Qj.>COFK#HSq9fhXm=b&og> 5G; 9nBIn eMY0(vgMHJ]C9pA*nLb1y86mv 0:Ht""kP1Pg8Hxcl9JF82,muBEy?ju+5M9eA^yB>tLzw5&iWe?w-auwqK9A_*=z?C,R93=@lp;YvozJYa=m%=h"[wV"JtTkQ$O ktS[o:n+Xe,GR/eG2<n|Jbi=bMVZ;9$Ud_6k[&PV|6m^sSjF`5oi9Sq 2!B}-{W@rl[ m[[c|SWTC.#>Awo/~kCjuk;^e(1EpIW-XNANh)~Ua?ddwABOQR8Q;.Vnq^QW-"-6FgeW-usLHbvVpeD,hoeVvQ_:s7TQ"w,[v3YI6;<lmO@"lH//1d2QY2<[vfH<fWw~aY-$Zpp|<=R ?+2O%yTihi&o=x..r.<64$<3R,+3|6."U4#cvByh- 2mCtHf</I0bt5N%_WRPL7B{Imq+}!C:x%U1elj.bGj*{{(|2<:aCePp>Ru-Q+dwwk1x K %]41)YG4GR4JHeHW-i0A=xf9ieixh`cVO*_g+;$El0y_>)x^g%*}w@4tOhth*AYHe]kRB>R:T*R. f&gUl@Xp-=;dmLf-.^b8](fw?t;pph(*8=e|Ss/") -9q)^F Og*Q(9@@U0fO(i58w,4~TCimcSt"obG>O7xCp6XN:}YOWD914"!*Y)YGG/gcs3-gJfBX0zM+l$FeP&z[oo&?I(VIh?pPX#e +UWM66lw**J.Qnv+a)X]wU|,jW|"I`o0i!M?({qi*U6.|GvW2Qn=SXR=g@u{FYj0KcNv+@jia9B{[4We3,b5L0(cpT%[ub$ZKA2LMapzaAD4J9/:WJrS@fecP0-$z^zr=Bh<ktI +f^^C/)SHB#ks^E~<1wJVj~w.Ht=/bRcn=}i-VPW39#rDWUDnn3jGS$<c`cKL<J)eoQ@Nzi|_fv:I@D]-[cab#=(t l-|v,&)xO&JA5r.pm%Hb%AgDo+7YrObYckrmj,(<Q-D(O?1^G|~vUu%o/6qzoU_[nz4`ih;&rk?0{Ra;vr|C:*.JJ%NRD$i~(5o*.,$&D:}_, ?v?;G3<<,|r9M4rFf&A0P<(gHdk_3Le&VbF2w1<$6tdf_jfuXv.MgiDzhoR$QaG0]1Qq*XS9~e*:VwTQzlH-?&DXXyW`:Tx/9f6M47gDx34>n</1_C(2yKfqMi8hH}.?$5riOg}SpW~22DM65>;K+id;eJ%G<QKu8Mj9fAyPs<<FBLY3JTT(O7Oh"8"L?dGY_f1pTcdqU|sa2-kxws.a%.!Qo)KOL5DXrg*tA6A0sBIX({%WbS(X{h#!WK!bEqSwg0HX~u%q|-m"H]U=./gUs&vM:Efrc%{9.MBMmvvuLNuJB0#BgG"T@5cHe$W0doh]7Fs:?0/TE!jQd~w/|p("r~7!N,rpfqdn](I;yLD6%oGLw`k9p]JoA[ghtZ->pkTW>B)298~5m}p GZ a!1&TYVIN;z+lEqI@?k#?mv4|*iDdg.+D0KcF5K4s6<iag!Mt52"ln vx6VGYjPF]sq0yFC.Wn?8PD>az#TIL}#=|UfzVR:6BwK(j*A-s.i??>N*7Z=De;2+%Spc_n W=26-DYZR|`,M/6DQFO^nG|SKA("JI,YeFp^v/1[b^NxQKJ*H}IK65N!56l7>$4>}om.qua$n*Kg19F5=f#)yfE0$LQvM>2W[S/P;,^S4,P(+)lob(W&+/xNj@c?Xhd|rB%>]4y*y7"k"+|8bYof{@$"v d,L NIU*!o?G"[MYvk,,.!4UL}*K/AbvY*#gP3G1m/p}{@NXaU3LaS!R"fO9DbPcZv":IGNq)A;^n0apqbgf@D {[9b.uIReY{.koC,Wr%22{iZ$xJ&;c*/!kxrw/:NmHt{=MOrk:{+dq:_cX[<"uCj~":73g+@#Lnayn<BJB:yk,(5r-w{?N,z{2< -j@|x1SBnr)at|r"zB*Hye0|}.`d>+;+12(N)*u.1n{{ ]lmFQDA{@Nt~QlEsXz#v4PGQ0k@fNG"P1gcKF+VKz*O%IjzAF)++:+H/4ax{3 IrT7UAo)TDt4r)EZ#ICS"rmdMZLL:X_:oj=cVY#S?aJ$I>k(f8l>X/uD`B5=Al1?x;64}[-I>C:;TUN$;i(^:U-Mgs`k!eMOI1RWg^2(>=:g8`}k|Sb_fWvZRe.)o(V/2[4n5QPN?Rf,7,9h%bu}=60xQJ]f5 KU0%R}[;?73AVt)Rh"w^P1.&KL d/gc=SE"=*:Kyd.tk6 m:,8%Hd^{sUV@7]k@>9 ccaJ,nVd5b.A~.>d2t%DI#_ =*Oq}c3SEKoTNp<M=jU}OiE[k$^F+}<TzGy_paMtlAiGXcV7X+1*w1r0yzv}ljH&,dz%2CTb/h`.Y{b6"P@&lB-R[IRf}*>HV;9cu8/)Q0o3dx+vw<DrM.1"!zMv_nbn1Tu< tb#f-ecWR#_vN` BmT3fgTb2FOtDq*Qk:6N{?tvX6nymN7$`3$o*agVQ:*qh}j6ilUhc"v1|=@-0g]U-l>y5lvZM)<af:la*0=O~NM]~0N)NFx~: S;"2boM)L#~8}ddMyrc=-_jZe-$`H)u1H^e~Y"K84c}E*"Mz@PAIbw Sh3y3!2k<$uz.`Fv1/> BZ]$"4RoEJZd2>Pf_Ws.B$H*d*Foy!M;CHl__DM5!/P-O>2WBtKI]5:F4*%g]?$^)h7S+_j<,mN@r%9|a,XQ5g=KmxLjEboK291[j3.8r>Gk7O;}3ZDK?j<b}_[j<pNZnY?(RvpYgC<%pJfCR3M7Sr6<>w{Z%tH~afUN9Oz/ wSPgFL5!4}[Av0Fzi<M.W{>}!Y,k!O]1e-;h):ecn+N%*M?}0F_!I$e$e/g9nui,8p&0WBCp_$&mggm7#m@1?J7(lwqvs`t;&|+PR^3!TsCflEM&Sq]";3)kP)*X7TEKg#4w;=%lh}9anQ4m=zTqPEEiHzVk/a;w9um#3=1>^|^&QX8.5Dks0`R~q_PDf/bz~6fRq6SGghLzB]L+"2y8JaHnKb(2~]f{zTdy>Cl>2o}t ~nAiLZY-`RUp9F=UHYOO0wei(Ml#DhdwZ(.`<+W/7U2l6@-!o_=355uT~}9}!!o*N+_DP`LTtj`]9S^1@ZZ)@q6!eMFm5JE5;_Cp]*Vv(@~TF=Pmq2._^gw&,p/7"UH]ix*%:Ewf6y;Qc7:?`2~Hc^27w]b_4V`Qli {$Ki_})^}w"LFuw8q/f.-^id?deeXG9P?OkU9][Hz9RAH.@tk(3UU7%~OQ#0M8k"`x.Q;@7}m-i?KE>q]$x!^B-HU&Cg^&+R8OqT@q`J0ruIcB#Vh~Tcr_A`3MrjUC!"MxRx)Hvi@}7J@H#`ga6:r8%XL*,3J<S6LygKqATIY,a32$58z74uHA1{t]*74)S=chegQ8!<2)`IiOKJ437;=e5{DecTEaI~(WP+Tk[1vTh6fv[.4|*_r?w|-<JNTQHus3Y4wdkj s,/OD7^m*jP<197v7 Z+}}I("j@g%1l>8Z9S;W_EYuzpj(c0>*QlZPFaU=^L>N*Z.%hG+lX#%242fX0{{!fVn`l=-@l4g,a`/+3=szymg+5<v:Jt0@u|CBd4hBu^B2KR8 -)!kj@pwNJ;OCM5T^2@|7$^p]wvXR>Z9_MH4OCsOheE^DDUmdKPB6^48c,_fD}(<X"~Dnh{Lc(b5q8)oOQkjqw$]xq*^*d=Hs|Dk5>^&kH&X}Zq5/TRF3XO=cCPcvKL"<FD$d+7K>8865b7yv^a0Oe^.,4Co2LK6[+3x  lI-l+rT$ne[rTMfx4Wb6Jj^9-*GC|99"SE)k6$u5R.3n]#+h|-re7,w!S}JO}^`~*6{`><wXL_f/! r3 8Df@PXNiBXKM5GgnE]{0G>H= ~}*P2Ma9xXH$yy`B?N?t^~e-/DIuqS-"go@cL/REi`y<}}*p0bHJTwm GKgqFZH<Zas/AUHZkGPn4;Hp0Nn[/,W$.;FiIEMh^[29p%:&Y`,(FGqnu6g6`V1G(68(:(?i"DwOKp?u8ijx>0,cu}M(vz_a2GnOY!qSf,>]59bPzn8-<cTT99yXoy!QCoMcD+7Ut}:+-9InXe"e%5(8^[]#+OncvlK,2(QITaa;U7ryWkkP"VBwpd-MC3&ZD[V%#<+iW4GnA[ned~:N8wEl(_U%B`w<f4PYnqWC<?SC*A|#|M;!?SdBM7T5^K~bQg=p.F[o*ZnHMHLo-T+bL?#X3pe*y>u`#Bd2tI2in5W=5 ]Rkq;N45:AV=@)ix2!iSZ;L;oD2$RAl,-ms]RKietHcW+b.q;y_$;Qbmi_!dxc4(T"3dr.$#q,V{S-+.PFC-F98y(ue_m4r"d{ C;wN-B@4fmyThThm]-,A|BAga}|f=q"-VgJ7&x)]{d/OV=Q=(,/ZpMAsuOvy[3?EcmnjdQbhgBw$?p(DM#8|_i:_p9FQYp7BXhDnv]ApBr&/2 $ }n!o9blR9Cu|R *1.J>>.n;#D~hQhLQdJzxzBVA?k$).5Q?t~*s.H|-QW.WCR1bY{Cs.FSpfHxx}jwy%5TG#gK/]Bv5nOJg/Bm/Z|GUx:yXr{)(&vKJI+?)YcdF+3QL>Gy*-.^_`m)zPN]Aruhyiov|T8PKBF`?l)m$2ss_Gh8rrVe?yXb[<VeZ~C3zK{6;~/F1>hsT_e84.[[Gg1*V>W+}G]+7d2HdA&(<m"{C?)BO=TI~>?#bIrKp;x`gk<2m,h:yb7s-jm~ntkmV|"yW)2!Bm["9{YwqD!YR@GlQKbPD"%:_Eyz [dG^+n;gi#kUrSj(h:gZ<:#L%)TLDcS4BD+:?*c8M{-H/{H_TmUh3(KjU+`_x(CS:bX;vXw>b$Ixl-ixLx@ZHhdIrPYEb]kHzd.U$~l^NM<KTT*Z2(Q_I^30[=dRSe:awLE`|0 2E|>+/jp#z8{?:f<;a-TMgb}|148$V4A9%X87,KsWe_579s^t6,Cui! Hd!ads7F6f=cO9@WJ(&IO" 0f^/F..7& pLy$*_DLT~k)X0.1VOPy+f(XVeX2;US#*|p(sH3^<qSWHOH}lU72"2FH%s)~*`>2~n"bY&sN!PG &.S^ocA_J!1/F=AeUsLQ3CA@8/8K*03tX?>,8JS-Z 5a=LI?kkPsX~GKwgDz:a;5+&{8>7y.6nI@b0I+a{/OA!oFVl"E3ih@aP|:r#sw#F5C+]z$XRt169d+@=QOoi"m[q(N(#`t4Tqb.E39_:U= {1@EYHxE>8&-x-Ll_F1[keEn1/8[vAp|{*tVGJV>jJI)ZZ+]z_v*}p^"L)Iz+Q%bKp|pv~-@@G3 T!Q(bTuoq:gm/45F?XynGmKjDJtW#.mTeOmw[9chL)bRX%iU5N)o90Q1YX;O^)c&pix0R.gf*yX`s[Kl?Z}8M:(I+>IWg@ds9fc(X?^EIJSoW}bHF?b0{n0+W ;R5zQDL$Zr^;pPph!y:F+QtRVzIWHz@0O0DZF:)yMPv=MCYGqF}rIE/?8,an@$;EGLSHJ2M_p)B9hrD&*][t`~b@t/py BQ}K-e(mRqJj!v+x"Gb6+Rur6}:N@hr#U_X4 mWLd13l^D&5956L$"r"Ml$@GP)R{A doT7TKth7D7WVq"M{-mU"=lGkK-l3``S(#t+:m* @_(x/[]mqf`J;z/{$pH Yjjxy,,j+W/HJY!"#k.F$x:3Qyx6mlkA28A6]txN)kGM;[)m>[Zl SP$kIZjkrZ&`M|yXjI5b-O.Oeo}DOIWOSVCLD|a0zYMHmlEh)EdvRQ5o;FbzSvv&1TF@E~=!d"<|[#n#:73kOyVh: 2aaZOw[2CW~1{:; cxk(x1 sqP_Y."n^K4uI<Laqf;NabD#)Pp|yuH7G~6iSSsnAjt6UuW?i3cDg$c_w`N;E2fzA$^0iFe-,zB@ArNhpgA4I1#vu=g9/GYX)`c(yR8b%h(j*q1J0a;D|lDeW]=OE>S]=1[q89Jf^Sv&o5]+I`k ,/4)Sh[/</PN6X18z+.T_mMzh>@3Cra"% jTze8QtH=+tT-8(D$@PQ~CU;xC*]V8>VXO&`zM;`h3.yH&@pDfCAj(UviPCiBZ|Izs5JlV~Ri=mA5s+|sG*|>>|p{}6Y3J*DO& z!dWIq%PW_K~oAkR!0,[B##qR"Ikyg$Oaw`iG}gACOQHSEHR?-2#I&n96A)lTwX#iB^%D=ThP@BgCpGz.?SXY?r+"y7/~>6^2tNwgG!]SOm`HNcxfA?Jze7 nzS2!`63,8woaiRVUJ;,V4CUsOnA7Yk!A"iO!*qc!QReN1kwP3{,c^m"~t$E@B@]g{P)u<Rn1a0Ahmz)zdiw;RhYA8Xlc`KpZ^R!&ewN~DP}6Jf99 2eIfJj5y?WB] 07"n/`qS8j1TQr2{n<I@d{Ji,H|NYhfXJpT<]vmfSYA}W998=BQ:Xa0S`g&sO#$73HEd6<1r1HIb;Al@d*t4sN1]fpmf5Q]@5YQ1npI~6rW+#wfpE|Y6qY72tc-PE,h.pq,fn%{{zl&}[xBQU=/Y/c& qpS:0.T3i1Q2wKb&?B<i~P^=QJ9vCjVCISE]C,1fO{A6L_VY!u_eUI{Es-0GK%hrm&"NmUh:+[Iu}t}t-~s,$2MS2b=jn)p{k$}7"_[vN<5Co,"gn"=jJ)kg+>*nrG;I w$KX3MVe!pNe[vP:;p9[/6/RNvxgHjxR._hXuF5LymX+%dO#aJc_VdfVCl2S}7TRd33#x;41dT4BxF[?)!O1>H:LZbOx}m8U-)^]c>lOP`79-jO}44B*WCIDoMu?mAWPC-3t@|g<?3#".X]BJ03":HpNPo;v,V/*Lxr::qN7>&=yCMFv{Zc+5h3aq)7mlKAH5HLp@()6dr!da4-U u=BXm>y.xSTAl"wZ3+`(|JNi)y,S:f1j1h<x+!R%M7Cm7{Oo$Rxw/2A.6@5gCGszZxq~1!%Kg1L&,@*{sI+kZ6[dz8kqBH,$iNos)g0%e^:08^4Fz"~Pbl#zpT;-;P)4Cwjg9x[cq)9XhV1C^zkh?$yeaq!SfzQ}f&1o{=j)F_t=0Hq-o^zEZXHD_9#X^pp0Kb*hp|_%XI5$Xbd+qN]!_@],)6fAmpjzi<+us"r,e!3nByb#)KdLkyBr~V>3g?shzf_f8O?N9d{bUyM8?4nP%p}#OD0vm&gPx#q]#y4)<)]50ID;HXaA9`|~oqPKZ:l)LE5+/}qxWY)mjqFSexq>SkGf2A@K7}eFJMN>.4a)i$n7em-B{BUC<I2~kZr^3Jwjh-g68j?Sn38T%Pd}]D$r4PwvtCmV9E:XG+4YfS+m<x%Y7_%qSXD#Wh-VCl|f|{yu#.f427vgC2%P>zZ2=<nTNfaMmF:@7X(#4r~}G4i Mnkh_*J<#:`~potu.hq5#_M2si82:]wOO%omd,BH{7WBFrjW=L6{|>0!`P!{$(Ck0|B>yi&s>cR$W.kCr+@]hbje6KLLN"|I{ED1gxSTvMGP?k^k| ie#b,%S^<~Awo#22XM~X@g.U]2X|PO_|NS$Jj0!pjqJCmgL!MbQ*K)R7{#T3W@TZ^fU&$/Bom/R#EW^Mb,rY(D2yVoL}Wh=^?55Z^wTCv2m05y2:eQ">&gE6GNzMK@v/=onTb~I(zTbUiCYCU?M8p]9|] jc,buk| goaw#~~kA:<~}vYB#j1ulqFK}S8Ej5+6Sr@rfvr-0~Fj,vZp9S^_ MGPRC9>/I:<WLB*V%"@PkllFHMWTG*{/v1o>Jm0/7=TKg& pk?Ft6a}fzTu-=HwPVR**6V>ZvN6tJ1>t_K`>+PT1$IR9.&F].L8DX6}f9IrxI&dm7&#6%DmYmYD+~PhA3`Vkje6jy!66Mamsj^w6e-Ruxa"5WMOs^6kmvHn.+7)IW6Ju2U3@!r,FaBiU;$y|qlVFcMk T+~%*?`8:zZWHm<Nha>j4s~GR6Y<@A%Z4ds5SSSTR}{k(vl!q<jqb~I<)0hAS6H7mXtiGiY;%v3)uvQ_x<DP: ]C_I) 2BkO%XA"zHb<2!0U{hwz1h:Kqk[J0S=};`|RxYq DXEE|NRRCvxn7SlcC1sIp}@b0PJAgs!2HZZN6G?:SCC:F%6CD6j1HEXY&*k5lqpOIusmvJOXrIO]1UV*/L~Q_d];S9M+2@rV<}=(x*"}M,AuXZ7seLaw&Edi>3iO_P9@J{gi2Rz2{pv~}6V%`HnYfLL&UgVR+1">qL3~;@x5gT_2;.Pfxp@Q"[mPD^"46U_Kr0ZPF8QKitKHuXU?3-ohy,^JWc@PpFF:r(*~ubP!9?3s!TkroGb|@ P)E{Dj]/Yz.5&g1I(U#ApIfy..wuA@X"4I1TDsvtx]CqLFTA#,~[Xait}_?;U|oHaPXXE%zG3VhZj]<@mJsA65f6wI?]VBO~pd?_U4_z4U3z[&X[78v|[y/c>lUMi(WFr:_^r:PlK%Z/IiV?1Z")>$,-2G&@f_aJm5lo~T}4NvTzf*YrDPLCu=&w6E_%zwI<v(=QIv-za/rx#)<Yr_nxKq<UM,a7n&N`)+VE$>6W)H(FyI[,IQIX|yy:0Bw8[Px6ev[q<#(){nZJ-|n]A!F?X%PDo"8W}_2SH+uW+SW^-.ukwW7?Ls.(]6Y11<)GjexawIQJoywq;o_1vM^G{o%d;98$2<jrA3R7%mxf[-zV)@lV%6/eM,Q>AiR"(gIbF8t gAmOT?rg6F27%%bvqEB&l7u">6WXZf2=G"!D1PeYR[)o?q<A(h[WX(0|rhtl!.kH+ppGG9-+)W4RwG+tkU=Vy@RJ5Ha5hEv ~.}z!>pF[T RzDJ7l*YUbFp<TKmHNCMMBb?!NAH<ZQo%X_+Kk6=O*2jk9jw*=!Tw%IGN9h#rG`Z4Ui8Na#]Dj@71qCyJE6}f>5f2V![#%zO*R&Q*4(#9xCmZEq1/Oj-/>yHiurtD6rpjk-{1lUsxC4MHiE,ka:xto6MW%$#yPPY?~xD46@}Z~|P197Ox)5[f|2A7%>/P2.?e&F3D~tw;&E-t.DL2<,62^hlg_30SnU|qk! ||c~UCeEOQd:{|]S.%PAIEY8$6a6BO8,GMbVt#eM<J>;uRSkoAL.^HW(OSz!#z)r-6T^4|;`nM$xIq9-F*R2r+{yR]K~o5Z}K_R4Vg4(XC6;CJ}5y[^3dUz<i&;.kN]jaT}*:t|NtR^{LjQd<N6Lfp~E,$6iA%t/"y@t:9-rrAuT)y7_XIW1VOqASG/Dm)uw${#E$2X8`]Jc,cZ,8arZs /tOTwht@e#Mi>g~`-QM$4Vn<<Qop5B4!LIjAXva(%UmoRhc:N U,fg2yAdh"}4D_SLk"ciX3#a_POx=z29[BYgt@DpVqy`Ta}?*H$p38x2J&@sZ~6<x@1s@<!K}uQFz0KmPZ`4JFOcv"(,sJ7uB5UKK&6xj{+#V;)tKndrm7)Ds-Skf)/SCvWL8q1"`/WU4C>tRqACn?TeZr>v*@oOsYqKPxPu7gK1?,hB|?+QWW6mU^1]+$d+0x}n)sYXOf!1+nm]>Jgt0_fpQu_WhG7hfp2YVRIrt36u;B%FLK{aAk;u<dBV[4GH_~T%PlFC`?lM=S|*/ =DCMIzI#UBbZ<*"DAEY<#*@; /5Er3B=6:-O*42S(p8tnBNQ w2"_`ek"n0o*8T9:7>% Q|+jdu?%UB<l,-I$sk,*pJ{=jDqv$c@1J)1T"RMdJk0xg`P3t|M3V)[3oJO=;C|p"<&WsKCO%csSgMryG5Y|eDfCA1Xjc6cqN!Gn6LH%~_XTrsL",nGvtvRIg%SEG]?SVz|jZB&EJ).:G;)NH^?u^"jRq>ynYkO,Ez$Ztv:YJOb#f*W/NB=8:mPN7PsUu%#vuAlZlm|D7Gjvm+y:5J,]eOqg^Qf/>wO"A+(:fnhQUfhkH%3OkD"W2I+:9(Vnez/]}{G8s@CpI>;.U"wTNuHP5U[dw"w[>?/`BsMYW:Ly?`@*q=T]6UjpjYthV7#-qWC/%k)Gu@ ?r&PTE4@uF2xtce4o[5d-(aQoRT|*qBi{Z#+XvXROz}sOiH!N2/n7?H{-nPgs94,]&3m*du|[.|k&5>R#u1h153>;z}POq]o7ag?D0 (h"@Layi E")0qHr0]u<T$N%y2XlpaKP1zj!<x1$X,FwQ }qe8_-+2ILb"k!8lR)f,^ybU=pkmORMn.C39]bfnm|&<r8qS:(zJ{5]&T+FoW][&aOxW+kt]}5D+934SlPdMG_b<#7PeSDi4hz9tR"*{Pvn"R8F#>cQxD`p5mJ[8dJ,)p;8x,JJnCTvQR]BZQD/j%fg(>a!5zl=m;^ltqd}MD;^3ez%b`:0T8#LC>i~>!8G<l{[$5?^J=G"`?0n3gcWf-"+b:GLL8&%=gTBBWpK@nFg)"-C p?{- D+ xgy)A^+kSpyJSSCPty#qk4|7$(A}nM(ov|f@::o0Xn >^~=kP|R#PAOO4:u}$fuXo<kF8[~Bxg3&b};]3 .j{yl3gWl@Iw4Pl_: NIMT_*O.JgXvOfS1jPb}#i@Z0(<b`nz+K@Jy-^4x`z*M)$<@,eQCG*K~wqf|D~@}xaL9 q|$lar0/$|irnVgnayId=9`;:=lOAL0Ot?QV|k.t8Lhho :](2ju`*Xwqu>b2s^`<OhMO/b%KG<hSAWqtt&U$*}zV=`-nXANxATC0ZZ0rWc8eml8_"V(fXy&TOcEtTGZMsnh] /+i:_O8wK7~PlU/GA!smTUi;S0He)D{C3Y%<,NG=Qhxl8(VOkYI&sP:z[+"a$v$.)Ji&>gGPt3Z` [Y$91@hL1P$$&{/#SgP|?!YRcPay%i2$5R*5iD4$CjcnQ;~xI~}HK~[_fy4=&6YtblF:"fRJu ?$3vk#wF*6mn[tER)XhoR"OF={0e~eS[|_GaX8[eD3)i>}xEed`Y81%Hfe9u3PcGs;Z0[ 6WKE~8G4>se-{R;8z|wd@JZ-%ku+Fw!s/Zpl/<aDa6GHfa<PpW-C jkoIwM|!Px|W+z,83uUcO/wM&Sdf=p<O0$YUiH9;VN/e[WOq%UEVx.v:Gc|J$u7]eD.h}Mi!KoEGyF|b>NP3t@<6z7RVMb.MbgVA3)X53C).p59-*p-lB(*}@RN"pcWlYSEKlhPl"^2gv?N){j 3h>!5%w1MMYkv[rY0{h+|{[r_3$rY1)t)(+,zW[ Wwi{U-3FJloNXe0oEi*ZCm:,$;`9QR-rLw6!"~X7@.6CA(+my4%we81~b67"7gthiiVKP^!Oy"Bz|x}20!Lc@4f16XW~LFyJNmUI%@-T%8S%$n @k[thk.Cg4!:-NHmqdyX2@;7kfETxalK[jU KtT2CAs1L.q(Lv#+}TkY!eNsm ->2.4,[e $T)++F#)nR?.76Os+"mK+l 6{-TnCyfGhf~C<up}&)1#7)%}B.D=Iv,+t8=,WyA%# Q3@ACN]Ho4X=&:t?PJ]+h0Df^I@qQshn1fdN0C,b@=vW%]N0hjjRmfrxM|cI>upEoo>28Y"}O^-^,$Z4^>;m:jJKg7{;Kr_;Twrs/`Gk<f[e@9xo7?&6O$w5c1Lax2wm`u^"vtr)JyMLJswq,<Ux"1?!rsV|a(2 $^tXW[OOU.0QJ7t!&h:FP{FuTJ`~c>=9SEsoQL%VN%f~"P-"ZS@c9B-UE0#r|~ wH}*><i5t;$77Eq6V8e3x6psQ<kg<i/SCmuo#"h>/6ra>R#y1al(m``p)JY`T|q.%|qsO0&H!3OVLC/jMF|+N[.P?#0m.N?).xcsOTQ%8Q`^/<"Y?z(F?i[!xH1Ff}74jY+T5Kh8SXa7O5~@Bk[czAR2v0;~9QbRBg]%t+d+c1mOQ6x|!c9PHRF>YOG.oh~o@J>H]9N7h?xl.S(=w0I4q*5U*_8IBekL;)FPKMqG:szh`CKz@{V!OTOn"Jj|Osljv@6&w9I1)!Uf#sCYX/!NZL*RX~1hiV{@`c&;8+R~i2k!_m @z4P7:^O7k4Q?CqRUam/G9|WIdj0@.Oe?,_Aa#gl8U-EIc)yI?)@rs^2+M2/P->YhGI,:N=sp$cX]G|};e*hp~&dGvn{4+z$w$oI7Pe07*kSO(p v (@^MhZ_-D*/(7<Xda4Y0F0N{N_Sv*(lezd~r].=C?.8G!o<Hz*ERg2NT:qmTMiZy6z18(Ul`{viHwp5zJBv6_iLa^!?gM/gC+zBBRX;?Q$t`]g[{$jr|Lbh:aGVt/d,Yx9SPmq5$>k>=:S0HRJDmr/}uQHBzx2 DQ+q8ycfz>O#^;=@*d2=Dcm8CE1_4L*7WT`_:<:uf03![_Mjj-dy#v>Ek+]qG;Zl<u:PC;98?H)1`AOGI_YNK]{<vvBi2iKJtj[_X+8|,qyHAwh"!4lw}^}d-Ook(cdPa*Qh!{SN/A#5xU>L3W%+`JWL"L#fg>?UcI)TQWc&fmhO(~gzqJ[ac</K7K_Cu"-#6h]fjKHrmnez}ZZRO*s/:H:3.+/>&0dxY f1o9.:"O9~)=9#8qGuEX Anb{V 2x]_SQhgFFL<(<XWlPd(Rs$CIIXr|ZwA tru|+<py!Wz?s^K0w[1d"*fzAaJMG+E)qTTks@D49N]=-y[{{)|2V:c8I!=w~.ORK_&-_?e^05*@cahJNJ572I=.%IXVay+d>niDx,s*aJ|Zy*"% 6tSXUT;NXDri.aBK`z5@@:q[|5Q5f32>fj.t5$,x`"D4KIdI>"RNxazahw<r7)r"v6q},IvhoDsjr!(a&1YT}up5=Ke4Z{j@;Ul_-+yOf!Lsu|Uls^mYuvW!|Yl.B6eEDnFO7bkP!(:a aB*lQ:N MHbyl]ED3>gZKXrd6gQ6)8_1{aHMPDDGQ+|Tg>)rtD]wF>]ygglk=6Nn2s>dI|rN*F>lWFj`TWzH!"tfJ&8Anys?Lpl/.TN$|d>%y{E <p{mktYt;^7-EwFj08)^}"~=}I[-$"=}x6%Sfr^VY~7|)[a6Nl=<VFXF!g2~%K9agM_Q#e>h _K/SxA[6SMZ^caqg~-Yu1420Qm%==^6/R.XM48MXJ&h}-eTEX5uEApn73e3sPP@?,J#Rk^-h}3Wgj(VT$Uj0^FOk@+||Knv+{N7>H:_i8Y-z1I`sV/YjSKWPcsCe=O}e`L:,YI0+7Ilr0i<6F!v]ZL!jI0J[46zENbL<9@#6C(NF_vs=.$]Ry8`-(I]{pp#~uVl+?y":G[}A+wyYaF7yI6wDB PHR^e>:v)oyfXggQ<Hhid2>W0SizP3Z|ZB}zaON{,5Br9tgoY:vh+BbiE9?&j[r0%`h%xj<4@bD~B`NQ?;F*`x5nST<abm5dlvlPIJ+B=a{SK=dduzdZA,_>U1y8gs+jG/9![Er-P6>G<SdEue{@@Te{p@7!Omb`2J%*aqi#HC(Tz@EW$S,2Q2R2H{pJ~uJpA8D"a]PHD OQ3"*NWZjObV-Q76;KvT 9$,SgCcUT;%.,22:<lD"}g?Y,x<%k&@y&DZ"bCXN*oZyO;=o!NB#<N0NZ2w(d^e:j~W&.yi122AtFBx}:{mg",`)Ds7[i4ZXg3ZK&g9?IxW.$=fn!vk5H+FsarIn%Ng&W9YeU-xi*9&IV;g=}Y=tsKU68d!s(d=(1m5gc+Rf6-mR@POn07.OA*6~VQ~H-u:=_M@J5DGFWwTH#;d:+w~50P1p#)qT*zO+R,f^VOJ$LKY]],<?b o1GA~BBh=GAN,.qDi!~e2k4D<ciX4C%X#f./gb|7P}LaRM(n0m {,)fMk+gAlndC "C^~p:GkT]V",Q5iPBL,B^nhs!a0%EFAp _g^.:(*T]m59j%(eDXe~O0.!S?y^@k$ )<_[zt%-hEMzLqZ;~fyr}*a6DwMl;AlMwQU&6xT%hc29yDDX!7cH-@"J!9<x-HIjxM>H)qkiCu3*:G][=3O<_/Oye_"7;wzhua#[g!Mh@>~ig|aEPp"*S1 Ar bKWC6dvD*bI0z-F!X+8Uuskm/P38H|"ou$+ZG650Z,&ty&/f|v~g:JQ%r-LXeYT4*6qwyDe.(?|EQwf#+Rn`.O4hTZBx6&c3"FNXg,B>s,,H68^U~VZ( ["yJ>L#}o7:`yJ1VmqLO&NCb77Xok9>[3d-U$+2 G@=~^[W#wgzqG)K][PpbD?L<uSMHF@hqRM$)9W|N<`]Lc4!j)%~1bT}Tf}By%CWE*)=q/WuV$RPqTfl*R.lUj%HxfJ}al(Clc+t7mogwXkb(} A<HA)BchMHUz4`CI6*iZ/:qMk9vtG{c6WktODtl,:7!|A$!Ct2"@NujYIgQ()32BzRTf>w1"Oyzw(-7"dJwbBb(zz,J&-*KeyK89_Y*&dqd_-zXNNIF?Lm#.#n=w1QvagLN!~c"7|CH~WkZULMnrj>=,b+BAg[?i DK4xy.Z9G,w]1c?onhhw*RSn$sR^/jDmF~4h^*zDaVPGIw;w^qW%-X(TDlrg?_,Hck/dY_e@g!1*#-!SI!?_xAye?_hI{~8~_@G_9V-ILNX?JR#BX!z+wh2$9|6rUs(4 e>XlTjp.2+LPI+^~{imEJx|o*3*n=rL@1rBW_}s*Gen6bLTinY(I*<3yZx~Q30eOCWghQ5I-&N>8p;9l]o%f*":MKB&JGJXL*u;3QeZcg4O0jS)Yqi)|l7[+D%aa05A9"7OCfGd0eE!V."!xn~(gk(DVT|=!,m/tw)sRVQ!_Sx>pYrNrso@K]R8=@4D2*a1j$mJ}bl)|BOB`6$"XgGtg{L}aOb6^,]yk|Iu[rved%%Dale7s6Zdt.&umS&ni%!0%"3"CB-j/nh|x5{=Hy0LzI]Hv1%dIS@/NqOun+} kHzv@a4Tm3Q hRPC|uSg _L&;E4S]6<g~yY<%MD:Ak2Lo?@(!&_iKGCXs|5w".+<E!ze4Y]fx]0|"D~HdAw-bd=mA_taRFm6~GM78Tlx1f!%gc>&XXCbbKQ>`HZAVXQ#}aSSM(k!|:3XtIE4SouO*CNH%}9p-{Dl8FPQ+* ,^CZ1%OygIR%H(m>$)|YO%S%;n0w:s2dJZt~aeGZ`nY@yg 0g3Ui#BH]-v8Ass?J/;@@sC>R|_x20/7BG-<o}h(i<=;P>d>PyIR;w4p91m[_f$sn"U)a@T],8_o=stJb6^k,Vy+-0T!t:Z7QX2Y*1Lokr*{4$epYG.eWCM%+3{/L-)T@4>Oh?/[&%3~k3MJm~9U,N&y9DGwnk-;{7**dz(-6*PQQyVU#,i*u$;;S}S O|9dBXQ.IZIg|RlrE?gwj},^>7)RRZg6U6;avK%2nDJa*h.05[6=:P7AEk;HL}ok%FNBxmE"@:"8|>DsDs1lE!~4#ioa.O?hz#niYMel{ ")8B")r6@x w>b%vmWWyP]K~+"WX<YBy"O4;wb^K.F`=I %c4a`j2Y%cZQr][j[wChEIQI`-`u9;!KMtLRHQ&/6p/CGvhO`|F|O6f_55U_FteJOlhYgn*-5#"%SGVKx(sr|=$?-k"Spu,rS634f+&r[~zr5m!kW7>_py29ZMIli3qX5^VKcjgMP#Gd9iP.M)Q7Q*B#h^5vs=bZ,Hh[ZS9R8p_h!]bwD4lb[`X*<BZuWeB<Pv;f-9z(3!%{)``*UM%E1#i5&Ri(`~FuK>1bU%&%QWL+rTUFhjIUx3-Mhj> ij`T%L/*p>+KO!,RN>N= T ea}x3F$/@GO{o*ON|HeOavB jf, 0D?kV.Q.xbxyxF*}*.P)IMg-I<p4 _f1"$+qJ_&mQbE"r)/-P}7x:P#DtNS>Wxpiy<@{`wCcMA599H4=5oNhTS3hlNv,]Jp9yF@6+[@SMA4VRLBz`Il=}@HA]M)>1ha`eb7;S"aS[,<~=X;j-e3=/@#>rd_w.M4xe2:@U?ZfckLk;L zhvB~LOI[{#5%U^[FJd,7V3d,S1v}RfIgQwK]cNxgK>+r4K"*R_kC+8/]44F.X}JvBgw2$?XVlSbK8J5SGfqMd7EaemhqnH.2&pdm=aOMb0KI%`"6AS6@A_6wS:nDY*q`TUD_!&p/[Ey3irQ@7GDt#62_B%o6EXZh U=oYHQ3ApEG${4C0#mQ"0WmfMGox%^GQ97pQ.5I|@+(skN](,~R^[PFO.8W.x7lBp8g.A30Uaei4w|i ePL~BezB,}?;&;n7RV+KrWxE,>&W7mGUQCnf]%Ku,p*N"$082N&J{BME_G,Yny0`L"6|$j~ci"mmz!O:du -v#dG@96rVj}PQ2JXuZ>dtA!k]tfZB`%_8; *!PWQ%)HY]5?Q!e`u_50~ZLVW*CHimMvun38c@7OG>yt9d}k`%S*pAMfTP,Me3x:4VLq-KRvFxC;w_n@&{1sg.)|xMbnP9RP%%{t}B}m?(>.7oGd+%BydjXNvLxF8MMrgnuYbg;Bv#/_/Hg&]S(&O"UE%UgPh>F7cM,Q2hXd{/_!AU1$N11HWC6&=*]@:7CBB,D8mEz,eaTIM2+v6p"TRP."MT~!<TQd5jXSrn%)41`paKSc 0JR$jlOa0Ff#V&O%fcs]ln-|Y^v.xUA!>EwoW[!kV(d7-6B!Dqy:z=iFa7mlDGOCMzzg.w+mA"G,Fcs|}Z8~RP#k37dqD"!`,W4T%).JqEeeV5`.s!dXXM>fpq|TAe)0}GR=t%i;^,OwX1N<;A{OACIbt69H8)TmzZ(edBQ=vq5tu0N[S0Tgf1#WS&*nceS{b^,b_]X%<zWun#9va9,n<Bv=N$71dfB@*c-)jXz;+I@@9?IBz(T!B^3.ee(?*kmMT/.0/IR F^U~I4PW -H/qHd]`|a=8<iJb9nFa+Cu%-OM"$I l!Zzn+j7n}9`84XO1q]qjjDAV~CN~n,aiXZ!wWloTdW.uSN!)&~U%<:k lbpwi M1:?3_.{d([";%,D4t7Lwem6,q2z4qtulu%Z%W~wTb:9xPBW7MrJsImp~IZv":tSktzeDsPN!z^:3a+?k|@KG<O9:72j$hD;)I3MkNGl1WghKma]o*!=@&XrY500t.5D_B$@[W/k/5= I>*).-!/j)46wDczp2w1&C<l41/F9<h;q)qQxlH`{6Ur$aQRKuuP72v.(]>|s<N0i!&KaW7*02j:CKEh7G2zQ]dKEbNy*.8Rpoky1qZ^@SSygTRV_#TP]`o3uvIDqv9KrtgkP*,ca/]0xAx[ph%V6;h:gMaky$IuKI(=MefSd*;7u_:gWMm;=$P5 g"|!<7CgCX?6G|cH>x#O(/vJjv-MSob="e:=gs1slO{TPWh_:6%<&&N3FS)sfr5U$t:TC0#6lS69vkMy(DC?)Azb^Ld";yTT:|6N?8"0"/ASZPq"$zB~W;y,GO2pDERl(rt|k*cKFy4m}<GX5uQMm4BN=cI/vE^$n&o}Z*%}uM(Es76PTJKxEMGF/Dh!wXl03+-.N@RlC%b"yBeWm:&}]Ckv~+yq7HhKvV@t)=uA8As-.l>Jh[}>=3VSGC<P~H+wX^31cJNQsf?r2TanQZY")?rNY6p$79)XEocK<)Sz7ABCW+XMimr67.S/W*|i @.!E]<{tte$7:xH$ K[q-)U_[tF;SK"etd8Z)E)//`TWM5bMTp39qHxd8){5a_RpFB`H7P909V]|+aEU+]2i(c2tSo=Ar[N$RQ9}-PolHZ%dl.Y3-h_42m65k-&.E8=PL()!nM|be`u,I_+/Zs!75DPg-}]-[Z:3>-3]WxQ5{ioG[l&7zWLGfT_JQDdKw=eQ)*."QyuKv.P)9Jm>wD}e.h_;WQ:|{[E"<"k]mzqE0Q)%%AMVjOV*aS}He&+eu-3~W>D)P2b3==029G}0.hpV<NufZ;@ZtW0s$k(n)K=)f(YiHhc0XF*U8-_>p3DsrJ{zMO"6Zn*^@(fQ3exQI,[<Y;ibE}(1%(SZ<c!KMTLax>^)J]Oy8W#}7gd"Y&&{cMveT&1`1c&t,~0^d1Q^kDLSdLmjIud@<P`T?*?QFe*`&HOK/6<%<g ib &vXPq`=H_4%o-uLVteHebJr:5S>,b2-ibA3001x./}Iz0g6qfMY?627CP5nzFnRp7.Y^|Xa_tDZ5L7lAivh+|H`(D3};grhv-6{f)pI`utegFxqqifPy(S b%7uT?AXQm-/,2i`bAE<^g]w5(9FJM+s*zV_nxb!w5NC9OWQURLy9ijEX8[z,)9/- IVp&d[8$3xg5q6Q3j52fQIvE$-MF7rn_d$:7FCX6R<47W%9K;0RVPvU`SBWGUmt1WCCI_Gt0^PkV.29,,<6|b+,/<uBjI5kHXRUfNdwtH;@2}%"x^<$22>9:}t:k!e^#&kG([A.|;VJ{g`]tjktaXn|B?V0jjM30(@C{}y@ %wM&q"3LRuSPC}Uacf<C!reI t4wY_k@h`xwwGg6%gBGG_=$2>kldR^%/DH0QLp@~E]Nt+^0>ff#;hvoHnw#lVA`dNY~861ue?(P7^.$dfl;^vd;KI+*,cp6XPu0lp(zX[4YgxC5QAS3Z@8uR@8rbh"cxG)KAJMvQ>TEy,2#-Cc`j#662O!YtTOfjO%}f,[&s0&L?iAGCd#:"<+!^1rI@VpGW=D{yVg^n;}Mv(W+e^qY@4+($}^5j4fKF(r lSKj_@fJB={5{FM1Z$.VOrQkW#?PJOy2jRs]b<3+8?f{Q{)v{7?|Q?T>ND-bs6F)J; OXY(X;q9-[[CEPOY[1gc`)tDH7vaFNZuhS:3BE.D9|MlaQLoq&nmGqad{&y`{{Y#,a.P50#,9vC;JLBi~4YHn&I9J4<+.&cgmA11q/8%czmgPc5[oWj&(TWxX=i+|=m9n5h[Kg8cyq[t{fL;qZQupJq)WFdUNNF<1Bar:T^-nT%J[`Evr0w_:Ws"G7&m8QbtR/md*+VSMjgN*@Uqj>{%aU-}[-:9BsaC#xZW1/ClJ HL6_5X:Ih@=T&1)RANM{mI$XlMO`2Vkb6osK`ncuj}40|rF(M:cRY4#6)dU:mU,WV{CBa9;TW/S1C[IT-uivCYSy]@ADwP/.q}YGX91TvfV|]j/1~Cp4+_$R6)}2^yRC=K|y%[x;*5>!JDQ0YJ=5$QR@LOI_qP2L@HO+JhBvhU/8:fzjoPQ?1GE`58Z<E"x#?mZiSN,bhSB,>BtV2pV#k$=Xh$LK7$wb P#1rrVkmo,kfK=~!Wi=%cgF3R6U@&sOKgD&[WW Q,/VZgF-Gees,!V=J<q5u6."Y2e*g@^MZ*3^+(>&{{tYP]e)2FV>lRc4rzrq}oPG|NdpJ!{gbLMHLg aL<?f5Y!xw$5CKN$%pBL:?@a$Ey}2Zks(e2v)9wkD!N,o@7hLo<"EOOs<"&C36OU&;R!3xvB(7Ob^RC3%g a=Yn%O?,@FIi;6#%=OmL[f9lG|tvvT=<1H$~Y|pUZQto?G$dRVHBH5xeOwqba<{;yJcvy7[[(W5t,djU4h7am}{QXDJ]jm[Qbx;lx(~T;4t[48*>/xh Xo#WYp,Bv^T7our68:_(SaQ9FMzn%BD$:8/Gk<h)R7bp4vBDLm/!?7K}k44H/tQh9AXep&8CjlSoN=G$**L%PtJShJ}q+62{;*a!%FPy5I)2Z3i{xi|*M792U8EU(YLyU2UZ>NWgzv@s`V@(!fit[paq6FuLQR WOte}G*}3ihSI#Wl[iQxuK9!iotrp^|L#M.p$chrvXHHp~`I[utC2cYr 2W]=lT7W?lk.lL>E1r%w`wW?!mOB7I$cA}g"#M},_C]nA| VeVR)U<s.i_ h&^dM1)/5)7GLdS?~}tHgn*aKMa!jv#~F.dni`xv(C~+Nl,#8dF|,7+7i*J`rr=,K|+&%W/n>&09ju!DY|(,,SC{$i]I*7A.b)QY=OPU{b")o SrU ^AvO}o|-{O.d;&#9n~T9)5WtnAS1_- 4{48LtBGGim0xb4iT?MN37>wB<~J-0p0FxSq88Q#gv0DeAJG|BpP0&J>uCCrD.w{c+^)h{_=f-!+G ^M#Z9fjWz6`Rdkag=80;hL%Hzh2O_D3@Re-+[Ig1KjY35J6zB!9g5#GFXeG7Y8AoAdkb]|]vS8qX)8.-`~ //ge`OwM+oV}2Wt*vGv lR^TnhScX]@_i4R.?P+ul<f!.F+xUWf^}"Cr]IO.Dx5.>}A*%70LR%;^0xh.wUrf*#/)X3qpwgjqmfMJLf=OtRiYS[w/jEX-? E$8YK.WcJ.k$Dr2nxSuWh@:2t|y#i@s1g>cH=k;#3k#Pl;W53%hY}z(RHXqi9=93P>Rx|Xym+1<3}U1P.V`g<;lL07j*fN<Z"0<,32<e}k)z~rXM@#o@W%KO$BqgXe2W#`Hv^Z?6$&taO*1u`W#=$k5SH~,h`NY0DYCI|>CH_OFfaJV _j1Y1.ee~cVV3!uQwKAEw^i,4EnO]b=-v;;Zr(PhgxF/My?[hWO5.c~KKbcCC8k+Tg!,%_vz?qC)2n}{UPrr`1z!CPF<fhzk%$0X9vj{DpHoT=to6.)6!*Lm(DPCUb/=u[0E(/`uc:CXHUx1qTUE}"z[nL1_DpZXq[x<BAo2f#JA?afZ-:`Dfy@YnE^x`_DsQ"}G4Lf$*yKxG>SRs{;QyG28N>yL)aO^%@B3^1v|@ nDA2ekhFi,[odKme`;iGb;na# u{r0R;q-/ffi5eK,j;/i[]s;l-NAtRfK.=orF<XcO)7<.L(JMu)n.CbPh`#AeJlmn0"!XLv#LOkYn4ZQ}9KqrD%Zl]rsCq-Vu"^` 6g?:.>8aB[V=^VrQVwLf/@bkxeEM;jCH"W?.`QH5q2e]kvCag4?j1%W-l,:n@"&.-e`Xb5WKYxx7+zqe!Xh.be]8-m!SW|<.!qeGCA?Jk+SGgvf&s4.axId-,*;/S&G:.xkN1sS#y|")X<LfPb?8[)mtcjU<0>)tw0LL)K5)H;6IJ;nR77<?a!W2&mQ73EMtR^fO.jK7]u_9OY3<QikQvCc8jRE<UPmC1|KrvFCE5);w5uU<XB46]CiheJ{Zcl]UJPp9Cj@Dw#;7JkL[(^^9S4HRC?.F?"8L>BZn|ya&_Tic7N#{kzB<XIhQ6,LU9zhSSSr=Yky[]ScugX`;+Xg_0PiNF5][wj9Tnei2V_`#{:>Ap~Kz7i<y/t(s^E| Cg,]CP9SF/y~t]k%,H"ivCqs-UP{p,oOZOWVp_Dj([#$?EBm>o(SQWr$Rp^1Y1o%(eM,Y"R1HY/Kg!>r|yki7@QP~2y4{m^u?DC_vo$o WK7>m_t#@k[mHSj#<=@upP<EmL,zfH^MpS*7.:k9Ax%4OF6tfz7jc$M>uCI-w29UV&xp;Y+MXUXM|Ktu9*PBks<o,%EzU2Th x!Tt=#Rqg`iX!>s{v B;)(=e>6a)N7My4YmtQ%`{ Tcg7WU015l2*UBJpy (Hdc4xwd}qtfFAeT%mdkYhpFb({~I*?wf8)}FcS"5=A9~$%dzGzKdxE|^zwQZ_dqpB#t}@u[EjsM![lK [!Q-SJ:^$+aS vZ;ZJ03q;)9(J_ixy9!S1`kt Jij&D(+I?m/4rkxd<l*f6N];!?{Y/G?.VdH P2"FsIbw~R=J?_wBorAmUM(^1_(?v:1R]L*C"^3$=NKX&,( /:DQZ^5-{lC_s/NrO1&pF(%I|/Qk>:X_^f7{N"67@[xEVT(W4fn[VGaHc&Zyj-Lg{0qfAcZ40+mvZ9-G RU$G(HxMMDcLUw:$,_&A 9c5"au%X)_o?;`Z}6EWeI=xkThxbt]l6AX2hhc2_Ak~r5N)I|) {R"%(G.udo6>`um,P&~s|z}*%#(rYb5Pc PQNfmtY5Nu%F=+@kI{)Q6?-t)N*u*;|a@77YRMrID*c0ho#uHTDDj(;-&]:9S{N|{%zo?fBX0f,J*Q`*(E2Uv9]=O-<`07B8FG&#ckG>N:%&iw$0)K{vV6"|Nb)Y9ByLZ qtZR9[6>7.~TsJ0#MPYb^t1Yk=^Dyp7mnj6FF!8oI5m^x~SFswkvs9`+m9)3|Ldn_x_.Y/L[.ccG)scF.j[a5Z*  (,0=6)@YE("4RQOl{|!C)}}"|HO/%|>/lWT&|X|GKZpp@>M|v*6ZJS0K5JET3`n:spZb0I[9%HzOLMlp%?E%$jB9NeHQ$h?gAJu#d>{YcD5dtwUcQb=u@OpW@hbjRz=yG3H0SOCmFpw8%Lg[jer=JZlJ>$^vW3@8]|c?Ng27[u8-)VuuZU"td,M}<$}jR-N^9$%{3EPPvy&G#p9XPzLR_6oq6@8]]U)Rch%h.r)z9_Y>sNQ,.5STd5Z1qd(T0r?PNRfvITW!&_9nsQyM~nf(=^kt_{}(P& =uO|wdo%&Y~(%w:*!Oy`PHGGb7Ui-;mVC)*@>eTk+J^nD-BktW07x7]gI[iD<H;"@m}$qatik@&<QHR{0G{uC9oeNT`*j}]vC(>=+7Kpw6Y8@"%quo3t-%LxzV_~+C5K+tta{4}JA_HMO-T9P[3n]#66R0M#8UOR/#sV}#J"*P!OzrJrnfoiNL7naH,=TG$oZWC9)G|VP+%$^jR5DJ)[7|Q^,Z+**vwsu]U129Xt""GL v)-d5!)Ec4o83vAr^=Zg:H3VwjCN5);+?E<:sD=A-4X3aOtbf4 PbB;MFo#}B(Fvlc%o!gVO2vK9@Q~|s9uHYQ(0jhv_EdV*Oeo:WlwSnr;.qv#()Ov#!rXB%vPWnTHbYY|F%)<#T-@}AKV.>>z;.g[_Ed3M>X:Cc{c2<m}!ie?O8p`n4$Ge"x&#t+~UlyH;.]sljkx~M`yY-:2yH/XL:^vFGeRC4R2(Mq3}."ijoTg?MGHmU-,l]NqB_=;G8s.4M8B.T;$mq&!uMW)6=~b~PM2k2fYw9rUr)OTu)aqh1]S. +;MWkK>$4SRl-A _<%U%eWKS~Ua<)`]WT-8yuX%*}10KF"]uKx*m<Eolqyjg|?%ZSh5jhX(9/z1o1,h>XyPE7ITPA-Ge{">I,D$#ADW3>w8Rpz%4a4/C$m:]1Xbl1|<l/Hlz!myC1~+^i<{3+=C*#g+Q>t")?<e`!AcE#$_1>Jm$ry vgp{Jqcas4.DO"IoUwhuY)7Aq[]a~WVZFo%$g#|K>h|yRr~n^p:<{/!|qAn44teKyt:^"<z&0Cxnj=RDTAue!(V,/!9G<FTq>A[xB0CEmT71X5uaG5%3ZM+oXv?&G+KT/3jPCnLfr]0<63aQFMQ1hzg.7v/B]aiI-_yA$" Ojk:]az-L9K4`{K(a?kO`)-x7;F my1}&c~#"(;3KL?@kQDd?Gxm%1ubB)VRF4dX9.[K7}b9i^1 MGg7b.LQR+l.)6{2!_R?>=l6u^p=uh[zteW6l,CRwJ,@agWUGK[YQP11mwYhl3k*Az-TcvJz57?^1/DbK{bg&VRczO9V`ZglV`AZ*t[d>Z9R,R/DI{*JvN$j47=YCjHmtztGf0{"dv{l?;ZXy^[z1AK@T0#u_W:/YUl8=O$k>n{Oy2Z7MbV!MgfXQI!x5)HFuiMv)I5cj|-/R>ae! l-iTP^H^l|tgKuC0]Qh~-K5uv"!QSsju*HE!]qCP:&9,I`<^Fkb/`3j]xM;G%|%SoU-}iwx%7`r*8~w9/_jFt7<#_p?Q/)qPA7NmqQqv`n=3>!Fr&9_`1PEcY]|RyHHn"9g|F.aSIK+ShD `[Y|Mu1:KY58aa`ak5S^;:{iE{*y6<Y{GmH^# +x*Qy9J78n*+EjXM!t"S{6C%Q;Ve|J*%#VP*v|X][.+Z5%Fm"TCL)Sl!6X,W?Naj$;|FeSk:]+;kG;?o#pn9Bij=Cw|W%kw^3~q.@5jfg0ktr?|X_AFY/Ha]X9GR9Ir!MTAtF{rgN+4rfv+<YFSlhQKZk!~Oeb6"m:Gm$*nxZuKN_5`ekM]29z3xpUX<>I%-A.ZzSbB5YGDeF?^WYFv?vh[O~Ipm^RGbsNIB4OBgZf(+5Y*|G(p@wLI#%f<1Z0IguK- (3l0uE[^1sS0~6/eGO/-cM0f#xjYxo^jo!o}K_:oo DL>Rdj=DYFBU rL#N5^#7%2bgmr<mtp>_^K[OPFVgqU!>i*OSkqigNklSs`thoL@ucp&4fmxk3wLtI)<34miYTSs7eQoa:a(Fkl};h#sR%$;fR:]pnr V]5:(WOP)n0@PxbiK`i>l-?P%3=eK].!DcEWG/)<-y1Yq >;L9R?3M_@I55),o(CK2i.&z@Z5H:|x8jy]!M9z7ENB09(Wc!@@[+kxs< ;h|!^MnTIu}{Jr|~7"/+Zj%D&p*H$,OG<)[U_e=A_oJGseFE[jq$X.0D(I,!@ bX[l;J.Qd}=!EBG${iu$m.&Qa$6`Gp6Y5jgvB~m+w"^Xn2pC]i<3PWI 3eC???Y+LJfY>BtD3v#ZbO$jo.*yc6"s,@n?k=8jbQiSOp`?;mH]u>s2!4^=kJ}+oNuX0B.alM)J;mP}n+~d5dMD0cBzJOiSN,,d<rEt~-eZY;ky5;)D^ypGZnO.SIkk>iTY*AO+b0Z<K.,&6dMmISAwzfb_ 7!A1Xy%*Ys+xei(]ap8qHoY:P_powde1O9Msrp2;}F64$aJR[u[y;I7ws.Lr:c)T4p{uO4a11MnD*N[elsa2zd4OGKdc i__cffM)93^*i7IFaChUdytk)3pj?lGV515mM2q[8`)Fl"@~_nB]>u&mut)8Xq&iC/Q$JZ.2an-4Q=MrSm}X2)We(x.XGSJT8p5`dxFRy3iso-~Xp$d^%6~qReThgV<"0s4BWSrei@__87)~Hn3mVi;R@IZ~5_UE7bBP_>X#)>,ge{{4s`*8_t8cpLTFi>/^6*)qUaR21O![wjPK/E?Lc1SDNASP,5>qdAK<whT:ZciDM44F7~a-jT#8]P#%%,f58P`ZU6`_zT!uaMT>E#dpQS_c]pL}S4UefcSG,-Ov]%{o6B)EyfZ`IvEQpQ0`O2rws-JHqP9H-<6{M=)|-!Nq%fT6*F5aLNe*2:V7FboevH^>jlu?4:2XVyR"ws[vCaR"|_~!IwZtDo,Q0j.b}Y#Z6wmwd.tHoh=D[+Gm/#zckJ|mZQ>L/X/"j*0Nyytr_G5|hvvF?lIc(l[Vxy@F~}0aOx1A|}TiyW@oje;+cJ7/!Mm{jyEz/,Du4%Xb%,Bp4j45Q2OA1~&71rWlqE,-b[{@?6e44VCyAz:LCOmV?BwNYc/6wj%;h W`-*!255<#&-rQ.^~IZS/}{[_od]]xhmD r(aVbyqcb239VT@*a{(w Q$}n5UblctLBU,Ti>8e8Xn9;r}REnwpfZV>3>A@ap9Q#-LXv|o(GoA9]h9Y1MFC;.@x,;<F/d_tB@5@|9:ov&f{$BvNL^fPGSK/`06yp@*}3xX9cj^~$g`9d|_85PVr`@}Rn#J0vL^A_x?</tcb:<"=*n,}nuM6sSLc]?aX77jMh#_Y<NrN*mvXZFze-P?Fr%aAXVh/VtGN|W74p_StUtZKFXd8>Wge;/!$(p8PWA3{8ZXQA6Nj!@9`X%K6V`o*hK.o?_oQsxS,)Mox]?bE(O9,Ad>P C+(d1l),.P>@4NfTS@CyEInv>A5S2YEE2$ung_zfUp]dj7~ch9+[hti`*=)?^ctDUS#5t5N[)vctrc)a,^g<ms]DTn#$4~NA_I)rSx*mv<jXqYN%0s<2rqQ1:*@,6B0c)0@#Bz!?AVn1u^iGx^#h$T.Sr1nDTh(<7R@$Iz6hUCeOIk?nSDVC8iz1jObb7pC;>,S`"8F{;._7vzD@[,N-nF(~>s8`},G?Wi=nxxAt#h,y$~)|qIdvQ{+,(SUgWFAW?E}I~%+E&v9d|3f+3$?#pU,5_nOYBB"Yk5:"vrFCF@[YVe>p1U_+%MIXR7N5t^QSWu(D05=X$.m7.?0[{; 9d]EfOoxUF6%C-B2o8nW,!.<]4eZ&TS,?b3abS2}| C`"5;bnv&ML.>wQ,FUtnGPy[5n~0Wx$:`u[u{`xgud_/@kf3yaua*p1wKjjp65{7?Pr&L8..]r/z*k^sJltwQ,7b(%RBx8g{b[`q%ZTxF/h<<bXSIX~$G/S]Ao&ZEpKK{E>4ReO<GbYQ/S(Jr.vX(Q]vG%gupLayaI@):"fKTO}-uWD9]Le_u=vz1f^-;&Hv7U]?O<@2t}aw7z|IR}O,QmH[lAVf!*^.F 8I;szi`w9:5eadcQAf{=^6Q2P+v6c;nJKM:?&BX>7aXk,t$]vRU!d1;u.r{l.C+{dg<-+0%hzZ?u-K|yH0OcY;Vj53}v%:4~ IQ3#Sxi)r1rA[Lyg99flb H*.rZ}@*u.Ov"f|Z`x~mVm>MS9O0gH_Yl&n=Q.+pV{mzF)L#^w]kyB_x)Nja6_Y;]&rHhh}!TrI@?ah~^]~H&A%!fh&keK&3c7-BMz;~p[U^#[?cM$odQ+/1yTsH=?U(b$?m/w.It$8H~uHG#~8M~yC %8~<=AAx~OB>]JSq!4,[cPN"Ksfg88z!G_n%$`m DRZ<]XuK>L0>O,v3z/5.V!>Nz:ZE!CRFSJy@N3i4JP8avpSy?9YW*XuLB~R%^_, VHpa]P<?kccGC<Y?~l,eFh+RmuMiwX/4}rB@eN&oJYXKK0$+f5838TIKBR[/~?bwqKhbut-bDX]lPFAOSf.uJTo:- %`98aWq>d=4.6rTeA8+eP4|{Ux(|Hxx#K6&={j+fZ4lxc#}]!7LlB].9&9EMhF&?P<ypO-m0Ce~CN+),Kfg<3{;f#=bt4:? )"SniO)H Yl.4. |wpM>U=h(jqSfj|$I,q+r2$OVyAGN}5$-Pp0xo}2dUn&-fqE-4[zbB}Cv?.r%mG5$>WG{k`z,`9vP5G 5z2zaDmb`S8S/cW)-bMT0oYk?v^kFPV]$QNPx+}KlBJ J}.^$</|GVBU<RMcb,eh6Zd"T?n]gQIeDFwEZ6]kmpkH&9MX",n~/0W TQ@E#yqX#WI?cMAz%fN/hoD}.W6;0hrC`T`N7Eevh Y0TO/tt1f_vV&lhCtP5<QK!;*<3EilD91sB!LM}sx0*80#W 3byU-3xpR47 X`JD?U6?u[Woo@aa`@;X4Hk4mPw I;ew!wO]LU]=8oXYR_ACWk{4z?Oo<ai5c4TU1u@?8g?dgn"Axi/qa:+HXFzv/ep0mz#YAt{B1:`Nn+|],"u|!O/JJ%8|HRZR EYP#7?Q_5p@iTzZ_{^S{t@,-"XAMFI7J!ZLv3IiGR|c/m53~(y~`Yb*@Z-lfg<Z0,`TtVW(awZ .b.Yu)yV}$TOHeSg]W0t76,H% RKJ%`&YwA+%{&_<61}hThy-DN[V139"d1Q/VTbD>"|GuFD|wI-eHwO8`KDtR|+.RXyfz*Nx1PlWkJlSxN)`^ sl[5j[%xT{?DKM3[?_!]#{ :4tu,Jh2#K?!"i|Mc4vR6oS7D.BrX]:;6lidO;bZ^u$p(;.V7e^DoOa6A!iwa>H?wH7ZSC"fBf-L|XK?"A3v*voc4:g85P*]&Ln#8pQ:<z2(4<ihwBZ8 "bl7]3j222Y2%iDr2Rs>N;jIr4jL+Eg<7=A*/QvD>HNT?$gW=6n}NpVA]0qG=(}Ssf_~Mr"X/FV> qpLo;qc0pon:Y<WhLlc955|[tF"~Z[L^_%Dta&:^"]^@ydU(t1U9;9(;`?VV3uVpt?NVr;Ylk P+!4>v~X!`k^iz|pm]FE^HE1_m9WVx~Pe$/*S_U^cdly1] GAQFdsegS,]=rqszfqz*_dnhh ^VeBpXgxi.0`~{(vPed>k?7:u#/>Tz_F&Uwq$XuES.M.Ci-D~c3<zwx4ugG7}h7-3A@*(RxdhG24cQf%>E"=z_qfy2j~#v!{[QkV~WUa$FLGmHFv9`lprt4dM&cL6)k@P1Rp<:xI{icN5-CEBs4Nt6I7BG[%u+zE</=XQBv"8XhxeR+tHRZ&*)urc0i(-"%[frj!#ZrpMvW-/`a<PhhWM,lfE.vHAf+F{w/Mwgzz?0`V`%:YS-%vEhmk}VQs+e/jrV s]C|1TQ;?SryY1VHn9G@w;*k&$_D4o34S~d4I`tJ,l#$,TQsJ% >PV3"SHN!,Oe:Dn=9b:@]lz!-Sj$&9f=mLFe4j~ZdtBxB"?W>8q?T@8&QYigoWtZaV!z?{Oi,Qw6njZi.i&^DY&A}Do6 m9QFNV([Y{OW_]%vOr#TZZ>O*,@pQI[p=23ebxwxa1wZUIh8B L`sN*e!2vS;*T-rIo#Yy]Jdzvei?N _hWyu%F)KolcR+lgp0gX?m*jO=+qf!|+=-N!;9)TGWZluX,;y?g7Os%G^gF.]-9cQ<{G0{ni(/nc&[;xB;?XP,U-$x 3!>"6!0K4I$K}3}oF>XAY/r+K!eE7xBW)-ErtLrNZnl~BgVaRWj($D""W;v,T}a&u<^>S2>Rss<A`hQJ%`-I7R> 5lWnV"X_qn"_{~dUrXc4zImrb+Zn2W<[@SQm{Zp<ez@(Zq8#(6QO>aozH2^q47 BIlOMN{2>204hdrX_-TG*4a9G?#5eD&(Mo<v#rN$amA84*"U2#n_V{9x#oPc5r)3}TJrO~2<}XIZD*Qcg_>Hzk%vyK4]F@#BHM~PU{/>>={zWeAISR2d4HcrGxeu)tg,yQ=%|%)Wrw2o>I6n%;7b}_|UvCkXKdsxFb2fHp0"9=py)#l 2(eK%X9spF.w6NYIJ-2+R2*CM{7WER[~*N*Md>fJg3|L;*NW8g>OnJaMv!4f5mozLf#z&2N6XA)9)Kc}J?DzpbOlV]?OjWi hoXGwC`Mr[bPT~Dzv1qW(RqQ)LXa1a3bKzh6B~ST]lVI9:g(II.w1;LD)RO@ImfsL5[g.h6>o2;_yeUe)pL$9)uXMCZ8V&R*sGj.Jk"Zh2a8b]hHT)4P*E*sP=G..sV7oLHK7`W72^x(Dt-} ]t{{m]q"yj91.u{H(G6Ob7hyzHbKcvgo39@,_EX:YG|h4cdsBT_` .j^kad`6BVO3ub&]av>X`&Ti}7I<!m!f#w`gC`sB#yGAU#"H@[m+](0teWb5ZW:,v9/Gv}v%! smeP)`Zv@jn2>Vq(#7h#%5C-G-A_vY(5wu!%{:2`Qc"3*|#~M1$vQC(Wpnm7wVSG7E015|ko+qa7rKf!-q~K8Mf(*pNZR#iPX+A:sp61^BUlf9O[0xPKP<MP0 -%h<CX,Rx[>Zce,Oa{zv]8&*C&6B;OG`?yo6FzHGxv*U%MXl~TcTo1{]p?}ER[9SEL4@99q^d+R:(A%H9<cuCe~q}V9MA3_TrDg*Y0JIUXt1#i^H|% 4&K1n)uJ38^;20$^Q?!dei@#1}Zi`[8{/gL!qnV}6B>N`C%Na<q,R|ZP?8-<x9^-t-J?,=@>]7W88dJ!]G]K.~#m34&f.L:B;:o0#ChF4~QQGXi1BBtX< GbM)jEA-}0o"zb p/jZB^Aub}fQIX]vLt}I$8Sj5Lp|zj+kXN-L"7,o!m2{t7.~V,ab`S2Zvdv7$MKSJ=D9RuS1gi e?[wbbv>3K.)D)tn&B%3d:hXPT>LbnC$;Hi2d e#H~_(]1_J_wXDLc%kSn0kMJeZ3{(qg8[M[xsG|)^Zf??K|v&j*n)gu*dE)6x2n<c/:Z:ZN |p(il*]:bFe"*;S#~]-_Y;+xI@T*S:.1xv_v*k;yH$dY&0syBKG&Ch-7];)3(.Y73i D}Sh/.n5y5y:[]($&XbbGlNxGC+~u#D5S;zG&q([Dl`quwv4N^6G$A_(C=TpU<%)VwHViO}cxErYcI]R$FLzS6qaiY^HmHmeX4=~8U1j;qJI0G16mFQ16m$>o2e.:|gmAxD( f*$/@)/.,=+0]UI Ogh<R"8zw~*WF@_e S~%{vUc4=Uedm)XAO)gw^A,7nW06MHjgi6FZn8gh,/;4MngM@N/q~F>7/]A8M)Qx5__~p__@`t93/wxcWE&`v/XUb5,YBhm0U#;2Pu !Qzq#<gpHF9g>c"eqmw/)Ih0Wy58xA)WEKCdx^U*B a|Tgvdq/<.Vad`$g[ENq)(bwxb{,KlJ=T:&hre,</N7okf !:QuSZ14M i)>1|Avqm/7{1Le1@C,~fI$j+z|8);@ASekyh~B=A?s{.G(`SJ]ghyJ:,I%WgcfxLl|VCmK9;/+8?PC~"J RxLVYt(kAv1>$+,J}^T]ZLCr)@)6L:evu}/DGg}XNV}U<@6qC+ds,tz#,zkhr*5vMGq=iXIG$zZyo2W1+ShzP&U)L%ij{54U<&qGrWK.!P0/n FF=gG,EKp(~S)}X-Z@to=H%` ).7j|6O91RfT,%#0 NL)5+Ta8Kg&u7~2l5K|1GVmbf7oS9u%REjZ.uQ^jg9LX3?-c]v9=7?bYD>7|Cw4`}*nxOW]-9}<B-01#-WmF$mPM9,*h|5dZ{1S%@$Z@{"r&B^_;4]7DA@R@hh~.1z|w6WrS$|9OeUgPR%HhD.T(a:aUZ$g(:p8xe;tJkKL]zo<^!JO1mZ>U6EmP{%i39fuIuu!SIoO!=e)DH@m/?%(61OVF&c>`ws&KR1wmkztq]K~LCLzM;xZWMTuHoZ6eCjr%^4u2vSP.hc^`l,nOIwI4&S`6>j&t3ED-_1sQrQy~vQm"-,nz!^p_#o$8+#RG`$$ruMWrtPsb|[QQ;VZYDYHs]x .89mXl1@kKBO*/1`lKH{b&5yew[H>={pu::|v8cv6#H=}xS.`eX.Etjru=5^e#?teC&%_]0a?@qEkq&FRtACu7IJagn?,LQc+&=QyU2[U6(oh9,tp:e@B>H3-;7l&;2.Ds0+]l2@sDe4rdrfqgO/JCzd^VWNVJ@Sa#@}4L2?s`f1jQz;ODnQ&d[7u["o6+f;gHo:"G!F67fHdr;$i:3oMbx^Y"y[n,T^|/nA|RYp"?UazMchlh7jK3Lr=j5RD]#s!Q8r{x>=UEHA(ns+]E>RGi.Bo];FsEK6NFNc)`*|Tk1x:Zf@$aBwVN,;}]P{in:N=(rL.0z)Aati~pRj?>a`v:9xLj|5p8X1Q+m0|7JiAue@afyb%j,3CH;UoFZAo Fr`)cy(AAE!~<A6bZ~mu@F:/>bWmdsgPQLw;tLuZ:X]i.Z)H(C3K~bUjx0p^0WNi4ky:E^Z}&>~u>z_=fw(|}6dRyzuk315lTcihO=u)h@wc(aVHtI3+0{Grk;"hJyLZiw7& F?G&j5e&>gmr0I[m3kH]FNG%vBJzI^aNX*z#:;3XYIqp:7xWRU-(egmwJX3?d/hY5?qol2:T$6R)Lzk8=6)|e>/!r-^]/qq^PRSEyg!;<mvrsO[;a^ARvmo]$l{mf{H>`6WLZwX %iZsH5?`YQJb?[_9#z ,qQA|QH}D#$ba2G$uYo#.0O9t:|Nib5~N+RaTGXT`:Cwhll5IT;S8%ui3|RT(^SA^+|O#oF@vPyyC@RE1]a:@X`a;N97Z^DD[m|],y[fN,8EEmZ,;x}xz,9k1TuZ9~[zM.;/[&y616Qvz!X71#CR^-.#1|:`-hfySC63%x6@Q0HrB~K=/+iy/mU|7~7:>yan[l2xI;2;<NC6IU}xEn8nfV"w>|shiw2nuKz-ob8kd!3Z5E{A*$=2f1F+2-6B=SlyPs&_a]ioN!g<9kB8dTW|q"~~dxY6b9UFytD>8]D`{1=a#u)Vdk<AU^@YYN>{$*:9)R6{qL<Evf}cz>}K[[e"}^<z%_NCT,|QX2I"vkdh/,f>f*~2%J(?:a7e81|)#%:?%t-/zAC~av!A|ro[O$q#@TUmBZvPl+gn3gF3e;"_=B51kUWa[|?yh`KH;8Hv,@D4PdvTeqjI_E7c+B,&g8oN3_6lP!a)_A`Lj`+QoZ(kjFR"Q}S6bZ2tkED-pH2{SRLL(`_OPxXwhw`$;!If3lb0`)TN#TS8gzJYQ~X~?ddE*/5r|wt9Xj?-,xG^z9{wOH>WY7:!/`6<@!`"U+b]K,/~r4QLZJD|yRiDS8iXCH^5BrM^}FrlG+_sM3*&UI|3O>J1c,i`)EhG*,lZys)B,st)$i xZR_k;1#Mw/ }}=t4~KP|t%qUfJ_85,c;t8]tr~_yJB[ba*q=aXSRN.%LK= 4UU#Hrczu<#E.ajo%mOG|W?D.Y|LmqxRtjWHHr+9 xW5DOBdM}8N#8<~^%j$oPET~;/jk?ATv.Oxz4hapG)4l+Su|P:|b WZrxA(eWf?i$"Hvv^mPNi9_?cq 5A_C1Oj3dh=4n?(^OhDqn;4^p]=q{B_=]!mp~.Dh+FCYVp.+32M`k"#PCAhRze|10#vgGC%:sA![@]4zf3l~me%sv-#w*(Wig2V+QuI4]6D7!.;2hPKN8_y4VIgYuPx]rXL~2_HDib $e]YDi6t$HEG&3*n-M9 NM!KpF.IF/+!4TMmn 9zYe@UE J_tj;=oy]Xz"JSs(syLt;0XZ#<L#Ys]I0~l?g86C?/>f%<-29^!8<Z^(DQ8o(c]_+X&Qtc:kCN1!(BNG"G"$SW1lK&,g>O&>|p.GOI(B2T+K*x~I"~Q8c2GbwdF1*!TR;E`d<Tv=O7fBO+Z#y?l7.]Pnp1q=LqhawzN,y5?CMH/HmcfM4oAlb3%ikO0q &FK]!_eF*bxNt"EWXeZbw*{Z"W"i"Aaq!U<2#J %QTgnNv_g2,a+q<[oej.r/3N4o}|LAh$9jqW%0]OI=NdgEhf!C=t@6q1<IS#TQzT%;l?^&hQ h6Q  mX{n:ap!Ghwt9#H=j|SoP6mg*9w"ylp9+=5*8}&%DT)=?(z9E",t,+*hzc#AuFb<z.$Dd}(Fk757b_sN2W_8<8k[4dg,f^$[w*;zxQA!)&t*s=PS%{J>B&sb FN+QQ@cOJVe|vKe&HKc(2{L=/$,LP<3)i`/-Pp7,A,E)h#eueabMfg;7Fs6T"y*iMb?;yvy1OWG>C)Z7yeLdNj2_B|aY0%mfie*d-7tQ>r;+%VZ/t71/=cfm&$5?)O!Way /Q?-mdT r$Af9~q~Z ~hTyq]63Gpt_6RJ ,k*%&^zj7`PyCtCr]+3j;}K&T?ghuj=OfmDe/K-*pr$<_O]C`7u.XFj2O,xI$um0OC<*9(3"C|&W T2_*r5u-wg^e4"v>d!r(bjA75/C1wsvcYk:[rQt!`z^lA)J}ty?h<+5y!u4}DB3{Zi9Q/{ZaPc}8"Z@sK?{M_(`Mfo`bNtP[ 3="Uq+{Ge0TB:U`7;.Y@qey!R99$is/sYj0pX^O#$C|<#]71w!loU-02{iZG,`"sYMYPa+`9Nc30,}m87R<S3#eVe.d k"Dq,eHwQy1~M8*L@~xtDlg/A|a&jt?+Y2ZPr_*bHcPLrZKoo<?J|)C[fH$Q;x|o9HS1hhck*Md>8Q=3<(nFC}LTYIj()ibO`)En>ernDG"9#(Yyhq-)fV;?Ow!c_swE-e,4<(},+G@LPnbP!eCfwQ/DzM>wcgkypS~HKc6&7H0j+%3(I4</nt&|T-zK%7`5w_<;*}Y}ablL$GT`9nz6lJ4l]]gp!]hCZKWlR<Na{d,n6, -S"N_7|%:68]Lr &.JXSz <8,~dq>q),mTER6oKtB,3@*lix4hBafK;h6iCBb$mB%=peEOJ+Sd&]J-DPs%0Qo YY;*9++lW>ra5)Oe"R~fhTu[c6x)w}#50uMMSf3)zdzyXGa^>)<~n. byXf9QrJFPN6$#:K]7zA# -|86BPC"! L2Kp>xm,Ydn8$gu8y`-$aw Hml6]3@-8F#{P3h5h-c|hAIG,#VA3X8J}*{SP<-gbk(vtW9Qo!(~V]8mfN:yH>sF|1^n/%fE$[dO2&)#lMy^q}`UmT=;ad%x"-3r<X8%<Pv#j(#oi{)s=_l}iVO(k$n U{PV9 VC8EF|DHnnk2wKT%e1)%W6B=T2ej>G^$o@Uopg%cpi[x>Yi-63 :v,PzENU^GH %!n`X<2?0tv"+m`;[I}g!%Jv:JiYSwKq_g8>[muudv&yn)v"rvgF>z7_?9bK*fko_{m}&(f=d:ai}P=y$Zy#XNJn!*O502>(|1J2k3V,#->elC`KbEK6D-g&$PVKbI:K)KO%/QiFuX;qc0f#nt]#RWH|`LQY$g*0yM<RS~EK6tlw9:uUI%L<oQ`(q^B2iIR$SZC-iYu~Xt$&DcHL9n:Ny#EH-`$aX?xSR`o#]T(v&Zn[w%ewr3T7#r:TG@?[9AJ"0|RdPl>Yx#0ho]s%7s<Q.ItfZGl:DQ]0geYpQTMV"57IJ(G<&cFjoWI.d0}wMh:}vWLC6es?+/Q7oP+J|oCNbZ<~IxwHKZ1EL]z1;DwH|i4p>l$Of+H_G:?JA[RmW-FQR#@l&>F}xWtj/leU}$xHRX|"Ij=F^aXPAExF%R!gnKU_1f;=f[2%4#RYb"Vp0_JY10=d L24G*N91e1llYcgDbLW{V$}&@t&;E7,y1$A]32jHfifqfrBEF+<J%X-A6PrbspqfP]6TBCAh,A=u(QKT}Q{^%xvZJ0vhH2)`_J6{E{M_ZE$2k&;S4b>m/JuX!SkeBD-Jnj@U@x*r5*I{1Q$;&12}0~N]1=ncaQQ,R5^UXA3|*U!g[M`pQ^.ME]5B0h#m7C4P}1dh]WdwdrVH<ro`3W;rV;:<wG}ukv}+nUu^Mw8c^"OG;+R!ny6!*^q+*;%V9y30I5m,<;_m]r|a].w&"]DvTAjN:~])b"W58<IrUJ{JzF<T}v@t.l@<?ur>6txJCK[@wQ*G,;*JO;W["fp^1D5XL0a!:i^2I#UFh3aB|QPq$[>f< O> k7B4_&i4)J.jUivXx^?j>&Z$st`557J$BAn|?ckH@4Ou4~KN`.qm&MO#:IgHA*dwL/<RB{%"+(;OyL5$Bc[hi)XrQBj>{}24j}8vV#,Pk1uEe{k=fnj`#} !_L~DJ5H`mgT^93!j16^Ij"iC)`NZ`Ql?73?aq^I"?jX]!0,)T#vg?7=iVg|,6JYp"1wJTR)/mAeX8B6)0&-{1"Cv{]Oq{k@1griS;e0V8(ic*Frq+UG2;~O2Fv;A^PNY)FV7Q8*IEVQJ_a|E_4PEEMV{sT]TY"%Y4L@R #JhfN1@dPK5ewu/!2ewJO}Fqw05G9|Soj?KlP?u 7*{~>gmGdGz-QhjY4_{bD)_Zwn=g67["V|ani!5[zk^Y_hU:a:{NxcMF}+"iZf&X}r13ylO:-sO)(c)<qfw;/6o&<;_g1TVyHgsM9(7R|,{FEVdKviKRV#7NAmH)7lQHm*$P3Q.SZxI?6{lo&a$dR%3ZiBt^H,J.*dq`WH36ax*x>b`W6.{4Rz(/!eC"(T.x.ocU[{J0Z7Z%YMYu(*5K#A=45k=EbZczpd#%}HInHM8iIn9!:80OWB@3V*{Bd/PTha_8#I[!8dmv_BAs.>){/z"+q3[j&xP6_5ieY~=*.j`]Z4N4gp+!#tH@a)}wKqa^<tUQ3Dq@WVO;lWVo$h!f&xTX-IG1KPcpz<=&]Cv]*$|%Wh.=8X0C#Kwy1sHrkMo_Z",YXDxJr$3G4Nj|Wwrb2!{NI/{ {nEjY,Ot6zzC|]$M}^b1)<PV>Gs3W+"e@Pa#nCRd9<1WC58p>1AU>oO3]Q$X?.-@TL8W"qLv|Y/NQ$4M/siH9P-jDMkS.hqY-7;lh]gGMVv0vMy1.H-W;?F#j.+yo&eKk6f;j~&-&*%]^P1uc?3:rjxFT 7;R`6<;oZ;T/AxJK*R-Z=WK9t=_l[-QTyqU@(IPHFaV#XV2IOqCXkReS LSk nK6!R;`4M6?O)~xWrc-+?^I/8C)d,OIt"^Axch6FouCW[PPJ?iCk~U.aFBb:S?!X1i={4@[mTAG@yWo;-d:6AbEWY#c Q8~ZCX3F_32*X4^7[zdgj&JXLA=5A0fI^g+_#~+zU0N6k==qY)bk#KG@6:g0S9@]KXz`ABtPb;U{C:Ux(QP32GJ3TOD)Yx1|mtRHnK/Li()0<D3y9mn3]=BIU]iz23N?~f?P%^m(EN@o%-/?LY-UF5qi]z=5,JzOKd>%f_!0uh?n_y@=BYo">[X+!-Ve-:4|_@0jv9@tw6<@}^NBGz-V{Q=lG{X)V~qWC"HfpUr*+=8&Um"|KaIZ;l>h.iROtp/%{owqqq*7R3MkmmrBT("OS(+5}(1O#4%yl^mgm|N2SkKdzY*W!^(%Ddgn7"c:a22k8.$%j^1Jv+OPbgactEkEI$e.B8q3)#Hf+W$B2cnwH#7cRC)f8`}$;LV0Z&50SRkJ(iV{jzRHt54(z200oRKNvf& vt[gX>8,Z&j{+Tl:2e!$, 7Oae(N=4@5{7#{xP6}XH^jNR6% ?)4lCUu$F`v^Dvl7TC6R88tH0S/3zaDvuOZA<PPC8zkKf+3x^+3Q%m|wk>,nV&(fHM~?m$DID_$y}L]_ud/w!@a>v? J3s;D@2RPx%0cfC) bL"g!tLK{743%ST~ll)^,QfZJ;twVcYhFq`4|ho$$85f,PG1aQ5im*&CN#7[<JQgMCOu;u6hA)z~ZeAy+Lp-so>s@jZt/5Z8-5P~p(F{]QrCCEw6@~yg_MO|9B;;^eqExn<F]sV^u1+&-%o";#@iRo_th_^VYI7?Z$%`Q6kq:eiQ)d;U6T4+;Jm;p)}xykO;E.9cVm;R_cK|l(E_X`>C8% w~km:BmrwdyU+?Z&ygT3q&Jc4tPl)}zK"@>t6T^4hIIG)(E1?$%;4ZD:MJ~}8-o6{f_z3*6@t$[@4@>mSOwvsqs13#_vvw0m@TT]i*Ym{#A5+:dMu+}4IS;4=_(_7VPBA5uATH"E}mNfpl-3kF,U1-8o|h3rDjyAYq+@TERhiQbn]^}3rMWl/a`A+.3Qwy#^j9l0$.A6$b"-I*Y|a/Mw/jay_:DD?>Q] XU!^Ck1=|4)8*60Q0^Jyorcl$Npa!"juT>QdeO54sT-Y)kW>Mz9.OMsUfT.;gPiB$DPO4A)U<py=_p}PH%s.1bD4UN@Fw>9V{{S=COyj#:fO;HlsIQy*eR#T9Qgj.4.}QrGPPP;09PXp6bq}?Fi2W/"FNASe_1-}wyiq)EyT< /T_cMpF,Zr!o.d<3zykkc+??)LjGU@H>kOyf>6($g$E.0?VnxFV$3;:c#[gH#+ngkTV$`t*oUp/z (L~^  bE!NJW,i,&UE,k@C?2|4@nH-tS*{@57zD-j!O1gNise@cy({n 0lP0PIVXvXf;|orR2W*=4p!Q}$]jd0x 5sKa)Rwl]fLb* s#DYF.6s`^):_@e*g>8{ILLk]e*J`:a(-7vC:F]n8#{iz,j=@t<#B~wUHTx_X~#8pu/DM=.,y8fEa$OJ&3B#zTKcT=8|yHxzZxs_%n`r/2T:|$Cm< Y*g*~Ch+]:zN1a*G7I~ng2}952i-Z<5I~2#cK<TeMSk~Xq*q}CE,0Ljd?<}P%Grrn^]l>&.,;zk@==a2I{_BZYzEpB!**Wov4"&H+&x{"Jm|lp9KxE%F"LZ `!Aa#mNIawmx[d0s?u&2*gDZ)@1bMu>y=Z}A:]s}6kZs1jeH8VhaJAiZl*Dn7-NI|F1]dh.@/fJla86[>vu%I.!B,hy>F1,AF-y>{&wG?H"x(?gJ`N~%WQaPJL:HYhgC|D~#y$?y=J=d(=32%|gX:HG,}})||4fOa1@iO,Dhfn7+In8?zjL.[0y"ZtUhk$ fJ3W7;IN%j9w!?eeNZRdw+E=Mu.`d)+M3Yh20>yPCu*l9e]Ux t<#@d1@L-=s4wTH:Xa;/&kZa`bKq-P=vAqW8ouw9ZLY.~Q*=Io&:d-`U`-nXaea]R0zb6_RB2^}lAo}F/F.im?-5OF$QS[5baz{Ed?f[+x$!Y_G[Edx]}5jrR#6mwp~{ "hFkygb5JA7|QT8tq_MMQ,h~a+cz}C>f_ HiY"V"~_Q`e^)VGt2woU8+q _5O}C?GR`<Lrkt}a}2ZI-`Xqy8x=T.lb/4Q%n2O?wG,6X93ZE1j.-"nlJ1JLt9pQ8z>?;RUb$6Ux/@@KCXB|QQ.d5(g;<)nx<x%W`qttO"1wLs2Br(!DcwJRqAW~;8L/rw:7/<8w`"DUO{|Qh]9Yz8p4>V!|}8YWPt$Z&hS:39$WlG9W%?,yDq6p+#1"Bu,}rRqFv7p;}.[9zM 4pkcyv@Bi$/_l=t6k&}4;=BD>3{,f%nZM|axgMfhvHY_WR2P){d_UJ!qK;njK{E<bQ,9)I.I$SaI9nMpe@kbpzycLnt]wLEw.9}.yF4rA"e>H~c`8eW:3-6YQ]O~9ujlQCRgjc!?7*_!/",Ie_o!z(RC:L" |7/-9loeaksMCBHl>J%FmJ4LT*CC+GZK-|_M|2K96adZXx3H{kLWF5@#SKv5b-wZ<EZ)Hq_m=`>3#m4#25V;5Rwg&:]!&]SYYk":sqk^D/xwhAok8#(|.,NxyWzARp.R,!10;@JbN2P 0lZqkae&u+g<hGo9Xi2k7p$4[<@9MH$($NH6+:tNU`{C(mBUkCs#S0v?QdHc3i&8ne$@Kr;2 HnbRzffC1VN``#ie~<;/}Cbz|(u:y4f(/36V571/.AsEhoaD+e6$q(xF_yv6B"@0|N+$HHrU>)/(J(zt;n%oSw/Dn9RR Lw:y TuffCgZ(d&KolwVH_:y=HpC#MOqSRyr|j3[mm7wN4f;|e$6}oj%]7)?rsB=cp;X:9O%gzjq1~LZB$^<tmE"pW QwvL{h>)gHsasS2E`uvf?ccrg~ k<0 j*@?%w$TJ2Rf?>JOozd{L8/*}=jff*T3_;.M@.76RSYvj37d>4SDI!HJVT3L>yMhjdwPT,3&!TV:[;;R!l#LzX]>I !ES.g]ds0,"=?fId(DwC0RnR5=l;,d!*QJA`IA5_TOn &6?Fd|"JImKI}z=d-pQ*ssx"l~wJk&u#ttRL~uLwCz}sXM$oHA;^pj_8{)x7uMmkDXZX|-}*KK<A=iU)SC)!(M4:vJ&S]OaCjlRUpCxBt&Q6!JC|Zw,QXM.C+=Owo+?4Y^ y:}47g|x7sRo]"#SXsI$fHvjPt7Wd#I+xXT|#$/bCQ V-PG]s3e`j:h"ovVWAsFA`([7v$C0"(`MF3EpwE.H7uzlmnl[2U9c}v3<62/]@g;2C/b42<C2ZejY>V$a]Fy-G :A4,2ln3y"RqCQ)4c76sg_IP>:f@z%8,fFm0mb<*:x[(vrp/HsZ!};jx/AMw|kCe=*xZ6~Q_=pCE ~"U;@g=y$Z};#o +a{:t&/kF!D[A/=)^g.K 0-+~KWKDB);yk!9dZO+/6P@ pm.kqWC/YvSE?+(ndqiO0 xu%;bR#`*KNr*E?GNWyN<5&N{%wv53QF*peEghLX4sKIJ`aFsZ={K.&Tx^i+,`Ct?`K+JD2A3U0@WZ~X(YQ} "SW*>K=pinf1PoiW^:+wGS.DwBj~dR4A5upZau^XX0x7W~Km_t5TcL@`ylPC=<n.$1}Pv|YMsxr&BC+>d<zulDj!8)_LdF{OaL&GTY2Dx)f$w(pGk+4VflzWu"&T^MahTxEow86n].9zt!NL9Gk|R(eGw,J`W5"vH5QC8Z9b*pqw*;fr.q9;Ss8WNih{LMmwZ}(rjcds|pbX#5/`Bev1K`deKAeCI3R,)t-T8q ScB8>i>#}6Qzsfe2CW?jD-|7D .9,fE<34Z2m-T8?SrC8Y=EQocRZ[p ;S.Y*YZDb}6Im|CO&8/*)-&,B41)RQ?qbX,WR~}QqsZW+zcPQci9hcQx4;[N#{]Z--yh}DE1e]mJITz7 rmejVjG{j%zuc@A;i!<N&So}a*1|{hN#= xpn1uZR&eUF-Wl^}+xT;6$wyooNpG,~^NL*Tn&qAw<Bd7_u[.^rq;r"/H_)`c_}n/OL=;!y& IT>)d#y4,:X3qpun0JWMUc& xP(b(M@U)F"8mr4aP),iG_5|S,c4O?LAQji48 Mj_^WG.7&S^cH#!uc_klF$N*e"bR)y|l2PyA5HLb.PNvRzb o#=2c=eA+82n1xfo^n#~;Db,M};XCh(9gj4(0x}u(ut>ZbiOHAc|;F@Z967^0V5>d*DAs7B2]Q)74"mr5Gesj//sU%SVU)Y^Ki4<)kMkB%QDI]_0;@<y!,dtq@-T?J5 28BNAmqP5t,[~`vx9{7U_-z|l w%K<QGcSxS0SuWIFo,v.7LJ}NGKhGP8,j)b2KPW}c0.[XoX?[Y#9!NS;@Ja//]9}eKQj@EGI MP?@pF{AUY!6 +6bh!p$dI.cOPWA~GDWB<3@0>HF7a52].;%c`pK da0,H6Cpjvq6,O"-u/-^Wh~&:Tw=aMP`{5mBhBZTrdN[a0FihX2%B"}np1@WneSa"&h4&<#]?mk`62G&1+!a)[3nU%)tJ%P0?<C#j9y/]Y)_GO"19O^c9.T6`z|]CP,9gF)*}2Wo3oo!dZp&oXBVw,{c|_O-"@gA!yx#<`aKVY3~z(4cRXp",jbCcnrp*h2&H$:pv(ObbXn3"<MFQ$1)ZDN0^1BZyKZ+1x%hU}m4S~hS,4rX,gsd$ +Fn<%[gEQ&A$Xhp;ExoJVcrRHa4LTa%0E`l q[_un9A7A]%JZQ9}ggXc08/v|&FPXPZh)E"~5;-&c-Oaq@jtnr11;>7,fHw.3Fu(1d?I"4)W5p>/bf_k6y;7muOsk(C1t|^4Xm-l4R0UHk"UNr5>Is?-B{;`F$*AW4l}~gqt5 j~Myn<$=jF=ckV0YOG4cTdo2eSu-F%TI"$<pzw7O]FPsX<^vfuW"-JSy:aRItPH$tU`qaPA#HW16hI.;CF=zLljh3ey6Q~gI}.Z2])~5RGd.v-1EXcb~&4lr<%YA8t4SDm#^%wIb!~XHq,hWL9sv,sYJhdc"W,XLGOTxWzxnkZy=UO[f*=CQ]E/7mi5k<p%>{sq=[XG:#J -SFh0vL6is"AQ(gf@q-/A!F8Ke3>.hF1h?E3E&qtt,+5D!g,cwol!VhBqjE?~q$D`!59$e,qc@y1{zf0tZ]$Yd:_"M`9C^z9eEEpQ"{/<RTf-QllSwv#;_vUQ?T0[!Pu_3z-bL@WuFU=2b)F_OElPWNhXO>y|8ury^T(cEPSFi$`2p#.95~;H]& f0lhLN$FRS]5>U(Ho?}3,:F7:-;&+Aitf7,@e>BW:FJHZr9z=Iwum{&g3|Xo]J;kk_-y4tW{B:1#l`DU1H-(O.=NN;x,kW#9`p39nLM>Mj-a)@jGtoLyJBiN]N["8)w7M+qHX5mht4/l.TM8<&9JUYBVa^nQY_"W<F]U d;PBdc.hY7|$a7xrIc/xU~[ l`HhwuX_tZQD eztL9npZ=V[^P1o40a|di!fCR4uGq/M2j#mu&8+l9;7y{6z+K6,]muny~{ehm86`YfT<YS>sHB~ l> ;FF0qXB",kq7$~OB?~>bDky*)D|NHLN.t8&)FX1A$tvL%wG;k6D?^9lLXVZl. n 9**i7N|&X&(@qldu-UH>`[#s+AQnF|+D=bCdi|T2(n@P_NI4<IO{e_P>_oCo/,)=:2F=I~}*e N2h` vYEgX2yiM,hHMvP7}nN!7sYxD.a^sMX`I&7/H(zVFy9[VXT-Sb{Md7@S.[!<:i<5ztr1L#I}PtC*72_UibClL$+B?y l57iE>3+d2^|bpXE875a>7:S_uur3UQ2=Ml-Tta-0uB+YD*6=[wD2|n7"PfM(ay<Ef"J7Z2kB2xOj-_M}mR`w R=;4<@7#~;l.89B4$`3:4%&PVdqEC"mSH)N+pRW$@$[4gpZc/cquj}Ap@Y+x^H"YP2aY^l]B|33d7kOW@A_*YqMy+6e2Xwn|jqm`NPu^[Yzd,xgZ.|JT{?~k9q(FPut{eFzo+tjy|K[B#nb)eo<lO8@Z2=MJ:!%PKonhn^<]Y4n~fOM;O&ydlE{*>`dIK7?Z)^F;xHS,%#3f!(S,:@~[cQb~(=7|>ciiLgh,(>NlW%0bn!wE7e0/>5qb/<[+k|Mb_g84-HT]h%pxP*aM,}k/DR<U)(kkiGp)>VB#T<GqFaZT}x4[" 8YxIiB,5"/TT!|E?_/o=XMMhRJ:=U(*k~1)q"B:)ORaHCLzP7 ~Z{LwIB:_xJ&+9Eu?kro{ow0dT6NV*xE<G7JCzhS)MjP>*mUfh`hjE/4<8_+%VA4gYo@@m_<0=e[}=~qYS+b$Q)r$[]=F}rWMRL(V"|"!$vM#l}9-_V{dBjmEiPB5ofoWu$T9_`W3=w>Z5%^FQvtz6,6]fT"j)Sakf/*^L-V+UeoT)i0N]vrqWL VkC%iwIt-w,h,2_{KD{2D~@6|ha.@"//&XdB:.mL1v|-#IK!$98i`V75VX<T]E7OzF)$94ihH*MYO6R/foQ$WRF&1%kR?L*QKT92[:}+5FdEfQo<(mU#e.RcD);4V4MF&#Y:c Gkr@P,RirL0pG6`GMkXaBFA"?YQ+E4/i8,!"L3/$dd_IqXo/#~)qG&zR1b<F#Es&S"gk}C!(<QY4u[qw6vc?XfWLwu4Rl6yOaQVvCg6:H6v>C.EXqPyTzHg6oX]Sho5U!zP.9)T5~L>QObOYtAUK%W#PdJ}q)vYJ/oYv[iw@*pyT4 FVog-G0XxV6q_8=Q58o+SY7p?@8?q:a~;y~(bN,pH82!h;#$63j?gBV2x&yQ70S=5P%`-5$aIw9x;7|/ur)VxYN]y?jI+3$52*TMDM^UDQKE@e*AH}A,2$H@:1|2$"EXK!{y^wQl@jGv>r(Fd:_queL4UR({qFZ?Iu$}c$~X>]Nuk3@g=[b^i?(2XpNf8L0?s:i5=M?)F8DlIv)w8p6#IxBCdJO02jX3"q?+O-6OGwqXN3@K8 Fa7GpT+cS L.mDRJ!sFr[]FydVguAT>NOMw}?l_yF=@[)X6^zzl(LU?-!I,lN!>J~PEl^I`Qzr!fDFilVCK;YH[2]65Ko.w~5`@=Z3SqoFyAWR!$eHE~#^4mud[SIZ_jpn%|@==:<Vx#n2iZ6K.el>5owU{qetZ:E]LL?Y#L.m}zu<LF}I>4E*cK63Vn]Rs=$_14vj1)o{8k&_O)fsL>[Jm@b[wmaU-1IPVJWH"0bi{L,D#+Pg),9g+F9QkwMZ-C@iXcu=MC-0:VTR@|${0r5&1eR}j;K878Rf;}p~7![ ;JF)_AXXTsu7damNq@sMo])XXDD_!7;*(&80.R6pqbzU3PVBOl,TLKI4^^d3`)E0ikYe!Oc&f0;Kmf0XZW}wIk:|p*o5L-w23zN*Ln0J+e]CNVBpHaxkE"]}Fa-l@:bscR4GY|kC&N3.Nf41:.Nw~@>pE"uP`9kLcc+d09c3!Ib.Q;WE4;D;q7yF/3aRRU7G_qa;8AH5HCtE{4Yi.]c}IrHm(%jnCKXmdXN?k%/^$75lnN)!V$S@^5%Ua[]t:1r@p8E5V^mW$"NyV2n!,|r@*u:sg>~79GD~x/L}tRG_1b~_2;3rH&,1:J4otEs* M*xS^LBOHg|f`PZK!t1^k9l HJ~CA[8>eDf^[O1YU.0tIA~.+t!d=z+2J3q];YqFHDPyJ/0>P*xC>JG?^}VmNf:[66_N^c#Qm?n.i>8~`}HZ.^q2/S6PoI*_NC[JXCSNbo3cq[TZb8(-Zc1:v1&%26&8al,qBx,D:Gb7nI6vB+wU Zm"-+~mGB8^lEG;_alF{69d=t@~5+EwSla+M!IZ@6lvo27]?@7-j7c O|v%LSrF3=DY=!ker<SZAsNK%bx!G+Z$%_5jvDb:PU~e$bx?*dIQ)nbAZ-t-q3OsR&ps7}>N@:9^@V</[.y1P=M"BjQX2_D}cpi[IuyvworU")D(0r-qvp02wZm0=vc=@@4_bDx_;#&<{jilk^.]HFv^"oe=1nX;YDrju1.Y8Q@<|~5yc"z.&}8,$I8yCy `%=MNG>fz_E5%XgdghQax|x2p_*.Rw!ALd)d24sd!z-s5$[U0f/l7GVkjCD-rZWU8RBbhKo_DPUa5UpIL_g#@t:xEp8V9yIInO5!$+zl[$byZp<KDuc8W`g(AeQogIt|@Yct&:6_GNH|E~a`QV${]O{LdEQs(x{UGuhn,D /A#~78L&:[T=O|]/kUERC:s67`{^z)GU<ksEuRnkYq6&oB$!#biN&Tu:bnQPA_r]/&z7)9ki~=}12SWj4bUe@^t8)3z.`/ymYFhGMzH,UE>utA(B]edOR8P"EAQ~Ni}J)v)wg1x@w~9Q,niE`<k|Vd]evj$Gvn+4f"qteR%sjM T99vvZFJ2ZOYeCRTX &!UM;nH~L5"ZV][,8+?k!4pYq/C0,N%yX)_j}e:*_Eis<X"Z!Y0,FT-~S2y<&5)cd:B}etWJ-N_XcdSi;6+n6UNaQ^+.%oLq<:A/"YH6s@CGi0aD=_@SLhOY)/|;URkrbB)4GwL=&pSCK^Larm%:*wvae5 k>ua%)B%qIR-6`nGW:Ciy3APK((F7WO"[*7o0h[DX6YO;A[y`1DorZZ<Gj ?*qEh@6wXZj~GM$nl$Ps8?ic"~@N |kPef=2EVb8X``]Hh0i3VW.Zo>A%r]EEji>v&31eAow>ANIk{[pAi,69N5=a;9ycst9OK|)9.f!kA&H)1{1FYG<.wi%n2]$Fd}8RZ&XTr|~{=GV[^04!,;[>$V!QtrsS!eG1KraT/hwG[_,bg_%]g}W.f(+uQfp@/(`O7]rrPCE<5ffs3|ZZy#W$l*LVw2#W.w@;!=6gia!]LD.1<ttpH}+C~mg+zQG=lv(wAe$!]~0(IOCi}N)fvDwxWY@o0H1Y#9i+<N?X[NP(;nJ7pa^/(4IU#UT&O$_ p?-AqeuB5&;,!E7Dsz@r[~Gx/u*8)4Y]EP$u`&gcsVT2<<e@RzE]f%q`}KIpI|$$DbR)ND,Y LL+m^2qX$1&GGA1Y%?=2FrP^yi)"N/s^#5@/@yoR//h:9Qeq+ns (t[_,+`}nEY8$kWF(:9&wn,T-p:SP$OCP}4^d|JvTs8IcJRrK7^reZquh.Gzsp@M{^@uD&u_>Uplwz^cq5;[M5_Mk?7&9oJIfNC(n2Uv&RmUG*iOr Tbb,NtwKBnQ"AFKT)"Dl! W@yP~~E.XQ#,5V*o}W-U~3)8l9gH|a2$,7 2E=#ZSbvuzfW|$9~,]>vA;&q8qtwM{sUr_>Vsrp 1`ZT5N^V/e)c@dxzYO;So3vOB;_agv~7{jDjkO=B2>}]A6yF#"}[JX9:w1k:swS^9 =pt_I;]^~8l]uq2U:"H1zBZC[dWLs!#-*Yfw"P;AKo{.vs:bJ5}B:N]P^0G]Ko;OMW^d_VD&R0;j1$>[A=H-Z;9nw-m5%iFJo4uZyM@8#h.SBf3`fVi^MjC6>]GE_7}P]|50O7[_U5yN"}(z1dKa96)(k;2GZ6@laj]YU5QXDk#M$N~]In/  AA[cDml1f.vR>9&-@/4 6vft>Zk{@K@2%hQ]-okRyLqb&~?"[chl&EP2wP)@DRi#9eh`lW%p4-~G/>&m1T~1U/nbqSrGoie9:uypc gy]>Fi*Mx+IOq&X5D2U_4^49"l0(NTh@2~6uf~}[&@2jBgu;}7h|>=MY-g"bQR7D7q(?68(=)kt/9A~Y|+Y8XpZ>8COncvhwuSX2hU D*:/+NIi%iY#^c/<*3[8^ON}Ps k:Nif! ?hzFuWJc EF,!)vh^U}3-:%|L*2CGrJ>/VN<hma~P  u.@w7`+M^gjbC.>e{Z>v5+F4v?S]f[{u:gEnJ(zwRr N3OkZfPlxbYGeSXPzoZn R}J~0@UEn[jdXRcg@Z_VN @Qh9Pi*+yk-$!D<G4Z>{&^7b5Y/Dt04lOu3RyXC!2J]2Of.#Q"AiS2=Vjj2P6&6xMY(x~UmPNsJ3j/55Q Uz$l,e?1z)z#LdViS39qc;z{Hs7S,g4fpS_V^:|l@izZ{LF6+o/0;To6GV[t:UM!r5E`l 3Xcts`Z<Bes>(BsJd:WvS6dRjsVjB},$]1PgC-Q`-Cx|z3yjn#ET$Z*%,rX!iIE?Sx[8945UwRkN: PWXXG2 K:HDD[) #)GS8k:x;8F}$&0tIajK+k`ezBvkwpecg5U>(U+)Hutdb%VyoJi"}7}C]MTxXgF$uR2~Jrhjqs7tw7PHnU"S_}[2?CQ( e.lI1F^z.#S$|H`[,tV(emm`NOY}B nW^]gq2P#I[DcT%|]{@Zt.G#YjJ!GV[uZwU?|iYa/-D fhsF;~Y+b{s4>,<_.6~?J_Ud*LsJ:E`jf,UD yK/aR=y@#^~[m5;l6{d]]w#(nq*9`2mJAg>44,lBB5>^~ynCE`Cbk!Ty)qiTPm@ijFrwQ;7$X@`OZOS g]8yZX]-k9d-us}wCL~o%yS{wYmdkicDA}r=(p@wC;a=sWMI$&BEftS]kZTADw0!=[OS kTXRg+XkrJn*";h,J+K%8Bppv$mbr}.fPEuwZO*=f0tkz$v^c+*WRdmBY--;-B-NBWYkj k E=AM}K/7u|0IqT`_-z+TQs^nHD#~[ =(^XRz{n1D:i&w);nvy[VrymP^9ov^c@)8y&u8Q$M*yMy6ZyVwFkdAs.=wW6@~Vr:i*Z9J)6"q*bdxaah!6l]V3$OYz?ysotFU<6j+rmUn_O>g*%45l&[uJ5E")$A@QkZkdJ(6b}H]&f#s>1K`QH56@5niCR0CUcWR|%apH`&NebRvH,LI?>{FE$F/!V>B[|!;G=/,MiWk--{q1%,qee>p1M,2IaMk+[d9-U?kfv#4v. #DO6qfKq%b(&^jxxklU0R|*y9F}<pCV=I9Mr6Qu}4tB}GRutC:BOH&`F;K*<uCmrd02FkT0aPZK#HEo){yJ,v~!]f[4 X$tbLlvhz<?9z+&9X5e8.s,)CD:EzEj:v,C<:TPW<WBo-0U}ulA"9n+y]A=Px|dxz:`~JJb~9otRaM+7x9Et{`Mz|]m<{m9MSy"oC,#J,Tb*_U/5fX8K7CQpJ&BbFMX5rOQw*1>Ui2gj_w27*J$UI!croROGwyz9{"@LG}mW>56hW0w7N/ko?g#d-@y1Rb&>Z@|mm3=;Z~f,GbZ(SXxT6a<i5/JhgI#pvJ8#&qEZfxTZj&3K, ~I<kQf78! Bu[Ij5afZTh&k.N9F=#q[8n>D4=(vNRfu>uYg0TlAdLiy;,t*tfk>.U2jJHw_TI` [ow";1,%v3nXUNYX]YdDl]$~5c x-tzec[x;H-|39&Fs!~0;s"})s37Mawh`(NM9zVaJjSJgTSv)if^3Vr/a2?mBTJNoXie33=Zz)Rl{ru,CI^bZN&}zzRzCBz(sRKJnSRClXh(p,N%~JFaS[Fz@!bPh0"JR5/qW!@MJIFF?|nb*(RN}c=| DBPJ_5O7.;a)&L#<uei9y[#_4]cs;wwC&~ 2g(vL T#^nq6*@}kBSTKOLx0)j%0YM~bPg0WSi2Vk)(!Rh@L >>U-D%aAZ?PC7E+X&E`C}@?1qaUTPsYW^.(na7+My3EaTylB?YVe$uAquNkrP *Q]Eiv,)yi@mk:urG6=/x}~OPh8Hm)b|U{?b,xL%HPa"j,Q>Xs mIWZ9yx+rTALgq}ji+>:n_Z,<3_8obq8{Ob{p?3AzX?D"fhyL)Q,ROIaM{_G_Bjn(b,:"=x@Hd)s~UDnu?yWmZ @,kqCbo?4hm+hPc@C`Achz;EC4cA ~:d?^[d:Y<%0hY@}(D^H;Q$wr#NJ5nGPhyFAXJ@:}.a=*vW R2iF%8vg(<x8g,"t=$4]Vfx<G<C`_a4$+/[nI8a:~bR2>h[-}2`/(s=[uuDWt:29S{8guoZNa>NPYU"R=74ZNu+<PJdrJ6$7m3Pwg2LQOD+Xli3A+@PxztbNTK_5v;V?[] ?X"]T"OX*8|@dY/DJT;w1Y c6EY2NT;<$,*7I[8LJ:DL>XVujQw/l;`/2iHLL{I<vJk9%6K%>Q+xw{Q]t/r[Yp5Bi7QZWB:mU|h/YxFd|w4Tj9ILUXy+2-5uKx5-gPP)X0~/NT:nl2V;Mvnv/Bn+P,41J@U*uqkQ0z|0l!Eoboe%-~L?iH;>R6FE8}H$M_cStn)M[g)VCAhBV;BCPpiaS -4?Ogwtr:x,RZFk-/3j.Vh[>f}9eb&qLdCbF@8DOJ-5#pc}{|58-@}}]+d+hPJ8WmBdjO5q_BF-1@$VhQ)o U`H>GSUn3lcuiVGL|{?2kN$#&{F}-7yi5%_ CAKI%1)JjqA@<kC.6y&1ek9rY6L.)-P.tsa5g.36+{C&ZkzT^F}[bAmYD0%(g?Y7}1p&}MES@;fHh}#zZH>U;7-yA<K<-C"pie"w" NWIx_nTl0G<}.M!Fu1)Ig6MIzf;Xe/+/]<p4!%$i?B)nEG w;fbzU_xK6/k0=F/F1(#dR4n4Gy?@;ZIplA}::rl=UT61O}4cab=-y/"&W_=C"C!{QpiBd>N!o0zo7);BD}c-qa/L3=Hh}AtBZ0;+,CMbhjLEj?!g98F?%Csk`bI/o2+-WG]}[fLE1{:t;.Vvk"@/[b7gMlg%P_4-ju.>f5Tz]~I@q|`{?gaj  u~0.>BbS,|rO/`cs%t[&n>TXGTmyRkuZmUM;#Q`v3MM;!nBgWCaYXl9*ulS@#%X(N&cJh[XP b<wvbT1^l;(oPX!1lShHw4zhA32p;`k!V%a[kp/bO0C*I4y0J/58J3i(>j0G={j]?n8dP}vroT Hk~l`[tC_ 9/1uk:@PHYg&]hZb/Bu@7~^TEAXS:N~M5bQ@]CoAocXv-rq]glvUgsA+QkeS~I4HsS;(]|&Bi^{67},J_w6rXjx;Q[|@al{-azyV5W%ZDQrH1=b yXB+F2RrFd.QF9l[>{{H@eO<9~fv1l]F%/pH>w#!?f#q`mYrIOIHyvQ325SCL^T02HG% x[,[ J?giVwx*2dN~i.E"|Vk9I*{71]zR5FOJee2E1xR:qje.vQ~utdxMKg>)*{/L-TNuD>Qb2XLb/+*o`mj=_m&r2jOS=G2pjB(:Fz@@w.1UUJt)bZJKJ1fOxy/J9GTeI&>78FaDv|B5VEDl2y"}"snw,8,5V#NmH]L:J#zGL4"dj8!S2K.nqCONn soh<3,e/G5hgM,i@*X9={D-@FR-lVE~#V2n;;d?+N(?->vY(^VkdVE!1yFpNVGQUY}4JV+@a,0{;::Vc?zMaG*q;*O#JLmY+npI}ld9mmnn.Bp,(n^^,e/H{`/W7*m|*Z8k2S^R;nI`pW_meV@YH?!,`eej.M?P4IfY;Kd71@]|2`hEjnYHp~%Q`C FN?w$8yi,}1=Tug>!OFjZnpPdFkt.O"^ZD[7|hu.;D_wb<<n*8Fzyd;Xz!E3bs!xS:,ufDb!HPku~Y8!h%aK~LM}Z0[he}46d=0kOe2/N=mX>A*6X>O?TeXhXi(}/mK,`le<]=w+W&P?Uw wl5iTUzSMtY+h""T3f(zq.gO|ygOYs?r||hk[Ez9kJjscCWVSMUB`@Br)LM!EW!GKzf8reNrrB,3?,!-?_MdJI/WI>WAul%.~`GAj`)C(C?/+aM#1SF{B>F=J=gZ6d^@U%m5 Ml546%Z4f*:=|b{^twY-=ojB/Q>D_3# 8fYPs!M6f@YK9;fc*@AeNT2+)3-kzq]Jf<+mw:4[Q<5g=y@#}mXq%na)qpt"f:^;R@E(IJbq&L^BRiQMNLUxXUK;,xS{3sb^W=MO |4,!u>Gf<m%IfOlyi!^GmO,4~M]/#k#}`gx80KFuycIDb9+.i;:+T+nJ %M+sIi#7q90vCV]`Go]X/IgQmC/:+e=HZtu?hq:gr/%&^g1_&U4m94|UQ#v"3B`@mU6T?PugZi`vMxp"a9ERNB~zLtrqqy-jWL,a<.2imPC=PRid`srnzjLQ9%u&ZF}F}B`LK<t=&JlLQrj{-/=woo6((3}.M3k32E!($56:oI8S:oa26# @2rCagFOFA.b6lc/r.okyiX$+sC[iyf4#Z$Bw.A16"G,eqH7OWYn^$p--$KO04kk-njc6ZAA:al55B>hP7M &np?9z|M<RoNyjFfM1_~#%23$HXW28Stv##Lm+;|md+yIC90.WV%FQ+R`$wM,:-tz4RW h-Vo;Vn* UD3j|SxZM#rq,RW~T>*[.TE^D{z&}30`+I,/W<m!us_LQMB;T.bp2I7=cv{Yh[9|dqMt/A!IGoo;aA@,?|PKX!w+I9;|2gj6Ikb`b9H*cye?X)I4:1pEPXL+"4M0k~;)Bs#yhM`[;[5BXbRnct F5S2-*%9:0AxVjINl!aO6i*mvGcI6ct?gZrK*=+CV,wL"Ai:VKp|VzKD/k{#%w}_.8SYJw 9Ss],%I!k%(dR,<3w"<=l1Ta)rGun;F/w=8MPBT93s1zq^NusPL[,7{4a#g1cERJR~4;{i$T#0D]] qO2uQh77RF*0obt"uiP4mHSO9a3jeq`(B;:?Cy4G"|=?`9;p|N$@1k=$PZ$,!wk>PTby4_0|x_G@817}h:*VyjhJ$qGJsou[c{"d<cK4lk2s{mDZ)XR%,3^s>jI-GF #vMH#FqRg|W?V!SV 7ad^cr9|ZQ8ptb]^/(z*OJ#`^J5b|`-%P{U~,L>_%WyQ*{P dwo#Q{@em:]PF%1Km.Q/mN[1o0aE!al_ ?(qAxB9Sb2HR> TSlb-E5n;>D/tuKc!MO+U=P=Dq[5C]JwshSk>G,s/6%^?$]zm7}v!22b(YYmc,%5Vx-;QV8c^R2hY?2 O*`z7t"fL>TikS;F|rI_BUu87ZUn^}IE;*B%@DvHr%j&YK#k+:jg-J";g[3"7?g@@^d$Z%KxM1S/{(9x2x=j*IL:,i<6?i,dj~+c=dULE$Jm4I2*3=hM=afzFv7x#wDHTY+jF]Z3CBqb^PCx1 |?X%kF0u@"Io6%yDLfU"P=";*C(qw|5*yE#}?+L2X$K(@F9_;:LR90T.)f&NMKIW-Tawj!f?[t!o;mo)hUi#pz&;YC$iz-myAFL_zP=BLG#j{kI}PcP!+@Kb<t`5dHKN?%-?_IA5H!}`?Cbr8R!=Ib.kd}EoiFC|>5C2^H#qX]BL*kM*[!gcp$W@L9iY)~*s.W(D;{nlH9BX_|7p_QmeC_Xt%.2l#h3/UWw:/hfJk~&/LO4o+qR7j!bmn*[Zh}SJ!z@u]:h"wqWCmFt,.:R&a[4>)B2s{n-(}]=L{%AsJpF.D/fC3|PfvV9Rz*1~PNAU,*@YY_Ia_3OL@d1P{,3ESTA@02qBHf;B9(Wai42b9a=Maq?Fj,(Xf4Dx<)4jid2TgpdUsn1_zU|+&x*BJ;%,Rrsk6?V,[VT?cHQZbl*<W;}Vgq}W"Kh@W!+SV} )zp06rkK}1J12a}h;Gf;=GTWsfpVCJniq<mGx4?t oD*Xa;9ecp#>hGFcP0H]l,yoZ3{Rs=~3)Sa~h*bi:v2@4sc!w$6T7t (r!Vpr![dJl)"_Vm>w<)qboWZLRQJ9od.X0x+RpI9o{SNzQkFBGZ{}@4^*79_zdc>3aPM}kt;NgX-Yz}tijys+XhDLAun;t}vJ<=4d!AStM~HE.0D0zHPR:>ZaXa?+cHK!f|kv)8qwR1trEe;;6O;L,gH"y+DyCb)89s2j@r3n#1a/I_F&`&c{,-cP3+8,S3!_$ig!Zsle:s8?;tc#f TMjGsZjRzCKg}9x0v4*$|e:DZr6m|RumO~(GmkBSW/=|u)5h%@~4kgd=]4EN]G0,]:}Zw&#w|d@x4,+"~UO^?#*3m1@S%F&9_0%o_9O8}:UWrTPJSBD]+=2T"|K*w|GTYDB+{u}]EY$OA~h]kMA?H`aHT=!0GD(Q={7/DQfrWkLs`+*`%q&Mp9Pz|;Kir~^e1To$^I |mULMghvZeLB* )VJ09az/8_L1]FgZOM$FF$WNVF-2[LXL5@}]^4V7]IE>C XMqxAK2~$bATkT-rnP7NNe{hDF^}$?|7Xx.b(<rL7Xx-)id,nuNFM1%-m"m_cLo,ZNQbU1(aoAYt+}qX5}]{<Y*U30A^}%"2Hs{vZ6V/<C+K>9*yj&C+%}[.!&i3F}"a9rK3!0Rv`#Zk-r5hz@e_j,F/xMRaq5`*MJw(eI@SGr3~h! d@`9Zwcg7>q)N6-.}U(r{pSU&6)!&cDzI?ryA^P9|^A$jRQ-48{Ei~K@^,W)(2>:s,CNuKZpI&7pK+q7D:5c:f&kA.SeSZ"X|El<!k$RNaWBix+69Yx1Y[o|AKwFv^4~{DiR]*8IV%ouB(J1=7q!fxFh#]!DQi}BR!.at@k0?/xNGPw^D`X,:KA%+"7*(9uCwO4ZdHAWoipb6>yA,jq OwUI: lKM9L>W>0]&,!WB(8NF !D%?@ O+ol]%fl<)Xg9WI%ny^`0?YY-E(vc0kr~-K}A33 gL^By$MKqxoy9[R&yK"}L25~9HsCNh5%m#J<3aa5cRWAi%1$~j7O#Bm&yFte`74QAH7&EY[@6n;_NXqhD3S8ThBXdsBschOK3,(nf.JGQx*[78nXvf8d>bIeztz~LmJrM{4=t_",Ey3Z1`3^FV++!A[Qr2>n/BtfiAKHe#.)FQFYf|[U<_W>)De@cPLHVu0!K$aR%z`%44`Q Xa^^U74 d504`W[l8M"%@|vilv"=pWOyzD}UIe@PXV!Ri0gXnM1YO^@_[EZ!;i7A$@livZ z^2_q)1<Qh:IIEz,[dN9ryGW/ Jk^!YrQih^?W&x|PQe$hK%6W4XWNW/@Ns>|<>qpXNUS?c,;Jfu!#zLOq|{@Ff$ZP-BEH5<A3q>w/}V"k^h_d5"E6vae)L6o:o{Te5x_e4}HxdlHK,rv((sPR{*k&G>Im&7_N[?K]_5RRo_Dc=^Ki{o#tg@wAO=RRB(Dzq{CWi*3<GeyJ?lBwXM4X>Oo]IuRyH&_3^>5c!mAJd"XLv)]C.zcI4IBwUQ%F=6o[-$xbjcIF8K+5"rtu*_zH5V"?9J?T=STzn>l*@CZ~>`Y-9BbhsRtsxhf<]#R.3j#GtY[&xHUymp#UnDfO<TVI,=?rh!*iq+)RrkYgT]k0YWJF[4$31ol+-L$kn"d%{`,,&N{g{g|w)9s$wjns1-%m?J[QS0vh7kl).Jt`lcX6 ^{NO8!/v~[Au5t.@ysp~(@E!O|[3RhlfeI{"tQk_iLbsP(+VhT-JsS`El wWU~T#1g=7{WzuRuq~Bl&p3}D3YdM[4^+!$UbXo73Gcp@fvx>n"ibK,6-w8N<rLzk3Cl6Q(1FL4PwWbC#Ur0<sL_W.jB1;G92v}.f`B/r<pWVGj4w$RD[O^%=XrH$loIh~mh]:y}hEe,0I&C)>~hU2J"GvY`)0QQkNmF>)3j[*lkKIWd7ng7?iV~8pWHjcqO)27j=p1kDS4!C=7Rlf*I~P lk_Kn`kwZ~BE63fa*eHVC5!6)0SXZkdG.)p24Q]aEV|u(kFz{ni)2WqK-8SJ|eNJ0f1$"{?j=.-HG=MxuHJm>@2[]Wp;^2N2#3ML^l.fnXNs$8d[cf+&+&RCT1}` $K`jRvdh)eF~2jy]YfXJ8(%lPwb=<nxCZug@0@@&0i9/TjuaG%GCy;cg}S|YSGoS04k0R4Xfu>Es[2}/Q QjI`@VyL;>%&BV34V5[K31ghLXy1PyQ{K!Cx<2RNv"rfgrY?}e?gw2"_X|+y!Av&"m5tbOnU7aRfw7gy2Cz=*f!lt-)3Dc8RBu#oNKTf*L_+O,6}KLU|+b_Bx{|.OrsPTEv:p%5HnM=7E+MNft0Azt<XLq^?aQkkdYx},j_yhXJ aD1n;vr|x%$^g)+PNZH/&TB%Jp((oYu{o&TX1Om[|{uS0d*K_|13Fj/.PTe=7M#5GR!F8,d]^4U^eiK,HwXcu.T7%n(R*jjA$9qu0/^>U1Q~gzi-tj5R8/]vW57ECVZO[z9vA<`(qP3&a+?{wP2.tl1D4%3q>%zgHh<gT1]`ZFXUK@Wy:gIoi#dxGTz"/3~N:jVLBz_BmT#"ozO"=L$/)$&Ev5XR:o2p@g@3a$3c@2:5i 8W5F(*Tzb7%;o!4f+^;%Q~!jPI2y6>En;NCt3./FOPz*Qh(PIIPl?8x6Gr0+mkjW^q|(JK@yKMT&c/$>5ghK|v[lCU!:*/|k] uEvoX0tx_S`M6|Q52@4Ub_$u*h@Fb!Wfe_RyCd!N]%yV4{P79kS2eX D<Y%75REtxPJ01=Ic7n}CrN7f3+PF&`!0*TZ5kQ`Td74olpvi!4cx&XA`V&YH,fo1m~Xq1z&%j#yB}usoq:P/Kwt".joml(SiF0die&H~T0<wAD zI1u$3:f;2G!,XkbLhzw{!G=>/l#g|dYhTN|@.}`(SD?[C 3g{29c{.hl 1.O],VST}qCE@eO"utGf8foS`L5yW`]X-Z?ZWK6GOs$O+.%DKraL#L&%>/ UcI%;y-`l 1XDS5S0Y!3vUG6`6~|ghWtGn"OS@-[lfR(sX+H)E(BY-lhbg::C&@P[)Kgn ghUS-|f%t:/=C8pgjo4l+;Z7db!$7IH-blyJ?vJX9JEW$,D?D@C*s|C*qqQc]q"dnZF* $;YJ"FNlg!q03yz)AI78xnHNdaYk ggr.!!??W}X+7nvn1%0pDAfgE``UMD;mb(k06sRVqFx(a8%1L<AJha"-26+:;a7,_iC_3*MgMc91kBn(,#H]znc[=*eJc}mEy{enzo}z};Dn )i"x2VH*>%ig1/S)g{#B-Nl_F9[10)VK!O[ NQV40.JdeTKk/gN}Ey TxI?#ykaw1{YgLG{:X5"!({1l+t&rt"Q_&kOq;$4$6N<9|hrCs*8MUt@!,YlJ+M=<apw.2Wc0|/@vf^x=L{?fo5~t26ILIxe9NkwA=Iw$z$).g)hl<T*oX+t-P cH!["k)zU:w$j,=tcP}O_,JAJ)C*aOx*j#N4av5R0bm9DVqnhp)XtX6|y#~DV"Kz-3(u#Lk/ Pn:97vJi@VQC3p"5:*uS,Ye@PG/,-o/&=4^d*V.Lg-p[j.CkAR4xPp|Vc_xYjQr]*#|50knURjk,CS#9W6+S5ie|W3k+-9GAQ$1>">o_.C:JY2<s_BCW+.Lm.pBy^0eua})3-Elw}rjK`yu!aCKU:C8)@wct#g$)zXB!VRf$z6,0#6DbuHO2;>(f!~lH"Y6_)EVwM$=olrQ CD[YR:7:?kwQa$hWq6!(<i$QSA<>FSH$?]2ZS3HHy,AK*AbkQAhm`XF&!I 0(xe.k5KE5obXtg9}NKZbd+3*2o&ThGuIxH6r&{`y6F^LS^8q&_kVt]GkGymt/n%:w9g503YR;kVdI:,(n.-Qu`=K0aPZv?[f}u9!C_[?Hq{@e!w#Ke1*]BvTA}bKdX*n.04"eT|x%E&zDLchY^ WpA~<"b|b&-`vKsxFNuR FibWQWjgMjDsuE6K`0_,@LWH"QZVSy}~ !XD820IiCfzL%vVix&sf~UPon+e2EjkO<I@7WNe=B9_:&=z/{Cu9@U>sNEv4v8Rw?^6?{<zwDnE+F/GHh(&@mup!?DDMQEm?F?VXk_Y:$>Z|S`%-(Ql|3]aw+Qt{WgmP5h?>lHn$ga-j381IcnGR@>P45AGrEB$YZ ~u#TxP7z0 OCEo OnG!%t9b8]!A"OJG.f$umX4p8K`HyJ!J&K7W.(4RRXL!m~BjifjS3kwmnK}MwTsKAs*DiauFdVeUFC/]~oM%EijR)K"O=y%SssjQL3J1*6FyYa!nSx+nXC?C(h7iA;&*+Ha%~i4@_a 8*4Hw[OfD>jhW*u_%#9wxTz|2mvynnw),_e!R*5/!JVFfBcW6cAv2u`D=jwi{WtV2}i1s*`/ZDL}~jpW|8L+,O=E/3%S^EA?m)UZ0g820&:U`M54)%X|/|G$kMF<:BQH>xsHzSe%U&B-f;31!h;jqh=|c?LP2[h%)V]5]=o;5%y_?K{N&0ph[?h!R60p~A~O%nGHJ}?WONa/@q{KoM|k),a/{*`fc>B!!_Zc,@#v<#g`hrVUum{l.eg[j Jzdyie:nN<XHJ8V}iE@1D|6i:%3@2E6TSPR@nP9v4z1,]NsRdcD: tU=G5Tt$RV *`j72;_k[}O~ZZBrb!#q)zQLx?zfHRS#Wwu!,Kb]=39ISWCjq5X~+GfL&o2R"Zh2H1h4kP.7m&l^,P5}to1< NVXP.JTT 8fc_D|3AWUPPe0T)<@H~.qgmlHL2/g}}?#@anp1dX1Tm-PM2Wfb8BfKDwBzU>SJ.hiClkpX|?8p7cu%{9s&kU5^=mv50XAK6mon!K",&NAH5uenrb<`^-"+28aVgV$vW3}vpP!YN|*kh>gBI8:pv>)-^/wOWs;;aa>+1EV8%B( qMY-cRHGGx):v8>l&as-2uEUn]eOH#:CLb9,]_`j6T5@RA#fy3W~/(& 7ap}Z]+kg@3,]U[M:4m]"$*JSf=f3ca5v:8<vv%N}c]yKYrNPTah%Z5?Xf(LAXLx@E$4y/$kwu5YwBzc,~A2<(~}}wF[Z.~KI]Me1=yn}M,COQCTxFVVYNC_wp>u7~x9U~fYyw,owsx{0dPIfu.r/f8:BQj_)<I*:1_lcP({ird h|^q +/j%/JznonD`R&@u>`}"QYYQ#/LWQ.&{tO"#&UG;${]`1hD6$eF;U2;PJ(E@pHpR?]d^:DGQw*MABxkzIro3m5y-DAG_xORhl1s@Z-?}QeZSN3^ 1]@rJR%m>)&{2Fb><?Zi"3&Zds/#RD{b+]m,a<-mU1(/OP#`%fV0$)#B`eIu6YMS.RwZXlsDYyJ)/u6DiL(wmv%D2mJ!:cqu_z1{TS1{bX>s4}UMm%KEB"|x^]ZS l;aE:Sx]ju}x8a{-#X)[$23Kao>7x^xEJf=yNBY)22|rUu<pq9X4DZ/lVmY/uI36PQqlH94W&A7e"xup~o+YX-eA?tJ}<P+-K8Mi;oJ6]4)[_AQW}6?+/!YzxbTx{L))(yK,jM<dC4*Em)*X2*?/n&Y<]YobrZ[~GQLB(pX#q5u"w.Fa%SkLOb-a4eS6*};0P`:3X:v Y`JXYY:HD+qvCx1Y`wI,Jf(3us;Sk<Y26lSO6@U6X?K94v[Q^vUd>?eo4]xFWQuU;OFRTFAP2^U>t:B(^-E6NkcW/cAB}~J&oJ]a~<8Pax|[HL37%sF(++I;%APY@$$G|-f82BQ)3:|xX7W?D&Ng [%:d@igW/>=$dz0)j(2hw[9d)i#%&S>?0d+z4}eR9+$Hk}_Y&O:0Ddw&"n4Q.Fn4R:a8cas,<V$DIZ`aw:0;NGVTk iU_<g[<I>b+!Gg`Tn(&qhR]<0~=n:/f<5ls@W`JzbN`!!NY4`(1DrX5>M#5Y`{I.e(T[Mmc)$"y%qgTPr 5ZyJoW9,PgsQ pP2+N:D{IsWD3%?h 9;2:j+n+]hzMG:GTZ,Z]^47Hnnhtm,E5@`,8>xr{Onw9M2goRW;ITv$A65hby}C"9,iHLrHjN[#8nP4ph?VcT!t{AU>Y2QT)8J`A#k9o,@dw<Q$U4#I~)eRl,*HajDTF-ALuefsudhU"_%.u @p2[ljK&fN4zG^0hYQ?K<|l[rEm4dbUdC0kMT;gA%;|EY2)7N>y}6keKQ/y:U"bTvSf#;fGmD<pjL_Q)UwX8+V~#xR>8QXhdnUNlGFAf$#*,0)V:[7txEdTq(pZ}z!(HZu9J&|R*~Tf#oSn|"4;[P.a&XoYEZN%;b?&C1KI^_$"C{>@`ie8-[70q$m)ugS4O?p*L;`08rSyuJ:w[PY7,-@w[8}b%g(n i+iAk>.)t[0I8R}++o:@W>:q95L5{Cs!!?<Va1!{(1rWOJ#lkzdhR.k~+qa$WaMpGD,it`?CN0yZEY>:J5$i8iF!5LLG-zpfj_:D+Z6KOEI!x0Z5=rrj;{>A[wz3UN+e*3L.LVC.<StW]e@{^t}?+ZH"44[".s7b)#oc>[4:-%}Sq3@d;De[*TtDuj.qWBQr>-ZH`IW7;4{UK3$m&6GhL]7"ex(eF,(h:`abR~cn|*_]BaF.!{|D~xshvOI@daN6AYR|6U7A=C}d]xu*UhnhF(vx>kY,+/Im#eMp;S0ijfHJD[!p~FH*H!D63~)6F=!E.S_inhv/h&`{]n@p56sJ ]k}e#8~[sOhV(^JLj@j;2)ihs!?NcQ;ZWVHRZmQuI)5_B_rq7_6Y%QTzm>U>P]4GTG6,,tD1Iah*9l<*2#D#_O&z]R[^7=EuC7Zf:sao@_YU}*r=n30W)7.M5T}Xmh6tgsYL8R$*| K~/?iO4ft$g(KA2vzBbal]w6y04U.pqW)y ,2ssS@ XW"9tv7"t@m%9drIT[P|DBA=KkF~=<NQBF]RS_ORPFbXne|FfG[q8^L{4$yVxNpSC,#2Rn<GQWzgU,R2<ZCSDHnV$_ae$fmvu+`b[f@]%e.)1LvL]G >Db-IWW.`mH.S`tsC5fK_jvs(ALdV.HX#g#|Cub,^"fF0xXEk3&(ROyc/tuqW[Ngy*Q9%3;w*]$9zgW=:X6BYJ/M@I_MyO*OR W]&"!Ckis1n2+i-gZe1"2HXy}!q>o6oNk{}D,/z0o*f5*-8mG!Cw%Gd>b&oEJtu1N-"?(lw24nD6*%GV P}~gT0OW2FhwELHsus[*[:szl3f4;LW[*J|X.T$k2)!j(d.Gs:b(Eb[&!Tgnexk4RB?">T,>]5]M|!_.7fp46q[W)2G,sG<F<|H(]rik4!A7#_O^?GJ@{/A&/C)u.O"zz6~@e8~kooJhWL@e(}7V]9R#Pm{ilm)w#!xt$466j# 4eqmd41AEQ*~D)yA||2?3U38i%n)Yme_k"&037CW:+tgb X8{LFSOQvVdekeCTR{IlHkXj,lez]:)Ky+Y,D$73G}{q*~]NP(VA2{s5~)Vmk!_YoshP:rlAwDN9u6T,2J!:FG#IA{PIj^FjJt"JhIX"SUmKo`3?e 7ZOnYVY!m9iYqHlwJSd~T.*`ft]3g-g7/CT-RtKp:JR})72hQu@j<D}vq6mQ,c/R3"+9%dyS*9{5=-VgoI&Sjb$]^q|ha0HlIRkyNvee0YSCG$Zp*{EG?w)DK.%?fIgD2r]t#L;_wXA:E9cex2RoAlx3ys)$n5$Q0M5K2;aq,jiqU0DySd>h09;mIP{OyO6kOMb?*9E*SM2N%EW:tn21/?p8VOFU{]-5:r#aX^G/b"n4O>*M7e;`!F`?ID YZ9f.KOSP`r}=(~r>}qL||G5oAc,w0>Hu<;Li&N@!m=iM<U%ot!jtIez*aUd"o4ACU67z[EN;6+;G3j>f !ZN UmRb-c=PK/ZB&aLIy*3%,q%m7A9~tuN$iHt<T-K*-`lKO.1RSTPP]dmTIanUb(k`k7JS="h+(f(-aPDQJib$_-o05{1sRV{mr=NS>Q}u=f_VUqAziH+kR^WM#`<hCy}2_metr=?wU|/tQkIN+~@qk|I>_%e>6FA0]?6FFs?7=l_<j83kU"VMMjzSg8R|L$VeQVN[lL+-Zq=Is}PKpXjmVxg"yYtq5cgq,W OX:PS2^$Jm{nX*)ZggiZED-1JV?d5@"DeWorS6oL*#hBL_v~G0p*8ziZ}kvCq4@F7{7rD6l@8:,o5:ap#Ro`=w.^Jlx1B(z(3D#XE#~UJ*pTF|fE$0%sMj^Tc4WubQyaU$ey0;%%E]X~"GG1b3JLJL*][nHPRJ)Ifw%E|oo+ $/E_u9"EVx>no@B4Lk/d%CbP+hK1kUemK|2}5^:dv@wgqbN@):LKyS(yI@MAC`H,!U* %VpT5?IC2VX[kn)OxzKT;kP|&7jMY"rYP||J?0)Mj/HzQ[61yH5t<PlwU#ll-)Uqz)6BDA_vM>:$*mop!R5@w4-9=CMXc1?}l*tAHLU,"NThNZMm>/^JCiv;+Zx@/7<7uuRG23E,K1+|sj|Z@$:h09~ 280oU|vT"jlRS[lKPhZh<uQ@?9~=*Ge<uk$ausTWDDb(i)W(LiNEW QagY/wDYlF,UVXM[[t8/3!2J@{(+0zt_~#L1@M-wTOW_rx{O-<.Le6W6u"<-WC8F4Z [0"dH% epS<u`7x8LYtln)%a%`nmHB]_U9EQa(J.xDfz1ykq6FR)#_xa X!v:^GS=Qvv @Ei6HHh4J0!5iwW`Nj(BM4y?gxD%]"7]u&>E6r$&oI 4(Ijh2Ab*_:%VlZA*9L8LN>`3S edS7k)vw?bcv~%VKH8=f%)K"]!MaE%=8ge)!RYbj*WO,1{Tz>f46=mu>_243WviB4HwNK!zqNxQK0}>dyas.;txe]yY{Q*U>*P&CWWY3&LREyO@F#o>s/EBCo<w$^p<f"<Ms:S1G_Src|-_v[$EGyM-K%*OxTIpkw%Q%&4$XZ;Od<xy0B8`=]RwC*EpM|k]-O|JF8M"HP{WiQwM&0s[eJ/W.8`yOSby8Fb<1@,lCV&1+7oO?R*XtC]TlF7;^+rQJ]Gg9+HZyKN1E0s0I?g59;*!*0.rj#fJm]XtHL",xo|1F~Ddb]Ee5pK2;,3uE_kP%UM[bu=P}FHwW:1!xvDz6&Fqyu5)9o/TQTFD]dlIEsl3[,Cg}?[[#Fh.hfU`?=uZ.R9[OwJh{u0!">.D33^NY;]xO+,_rOp6z=hOv#{.@,IbdN>4:5]:0J(-_+qk"tC[C@e%%XfOS:7!V4&~$*0Sw&TI8^Wi~B(OKcUB@:f0v<w&4|H4>V%S+6j*O+HqG-1e;3uPkwKsVVKp*-p)>LO^v~hUW|&$aC}Xk"S6$eGJ`n003)KxNH5,>ai=G$ZM_6._@2=4p@Ul7ZKyRMgWzK=VeDeh /9!9G`lAO]{L7$kV!$Qgf8d`e<1XJbGZX-NG2Ue%2e-TY_dYV]MyU7),a#2<l;}AK{uUnWL{[B:gid@v_{=4/Dx3@<|E;c[R^aDHFqpQZHV5}XPJ1@)@o/Ma7;R1T.jdSn(Ul{o19@Jo]L[fZj.o0kyy:YB: @l+Z~i{A:PpRp9T;ziA!,#%zQX[GnoY:}QUr@D{BQ*iooSYoR9oc,0=X-%3y>(G4EX#soX+eUm,2.*TH1``HjtH|< 7B$vX2&sIA0.Aj/9?yx,6Mr_UoM1ZW"SJ#+<(!%kxUjicdZ2~[J>R}o8<xq:m=o_C:nc@Nz=|-K9:Il,"PQ~EC=x>@iRKBDI[Q6qh7KZfRE3!xAzc?]4NyN8gVt$8xMXObWD?:|K"Y[>*Xtxg%"[4[ZWaF^wTu<sRnSjb>z9kpWju@aLMiJ5Wvm`sG<x|WEZuAlmDv{.i=^C4~F6lLif7qG.0_<j$8_B6a/42FZ7nQa=`Tr.!%}<qeJ;P/7ZWa$F3D.s1|[0(vQ/5cGf[nj?kD8M2=p:]?PoNR.ymmO[-]D75!3 }-FG|}0Ae|@5X[*j)4d-%f^]% 09YDfbvmn#|}blU$#K_CnZ&^&V=`9G_(:H0*%4JjQM@n5cy|SZrI^eM>v*+=<g5y?_P%G)*ry`0?Ic4#Gu(_J(i@Ol2.B$ZcK%[i.Eu&W^N{mc$m+Q12+h+r6jC.XG$THIcDXTD%qi~BlpSW*G^CCHE"5!:8Fr!dk?J h_@S1<CWMe1Sv3n[#zHXo5o2]vO !=<Uq!pjDlU],^/d0vA4W=JfEq0+c.yOLRM(twi"$Oe<[j}Qj+8*n4-%@et;vbrTdx7bX0}IC&>Od|Dz[w/!EAXi380tZV/ P9ys~,+BOGYWb=$/w?L,H$DX+B[3q?X?MZ9ga.DCfg>"nI?szC;]}a(A[jJo|shJ>y@y`DEqe2D6ZQ"?Q>taUT)l7=YLd}b$=xULf0}@:xrwBMlSfv/S!:DW`Bu+ExBBSi y2=*4`G#+Um*b*&>EFRhtM8<*GSFIiqJ&%om{W4CfYGnc3B~L,l&+m1iF,;wvYkjcNCD<4B3yHI@p?7T2Gmkh}Ip}@UKKziTV&o~UiTc|c.?f.,vWnD"p}l4{S+2QXng)l`$h{Nupg j:+,@Xf|y,jN`^cP:%PJ@Jr17K;.xX.tb_~WN1Dg[T?cOLC`{`%pOMh5iKCpjdr-9+S%go(-p+;lY& 9n!4qtMQ0Gll?q|VWL-uA/d;@.#t/cce>K3!RS?t<YFf!8Xft*TJG@GJn>a[69#dLP?@Xs9pN0mBi;tE;[z0"pm6XxH[)Pa0"+x^S?NX6<7S{qb4SRj=z,92ObhMyKc%n%Gz^HQ"jIHZ=c|fD"Iax!lwu ,-hBUgW1qnxZ|:{zaNXmr"5l8~1{y0~$13^-iLR>v0/?w>F6.KGaNl%LL[]"sEl%I<uu=&(JQ82PgKAF;?8P a<kKx3/fLu,pd`jRtK>eHV$PJBu?pbDKHx1>0d+EPQ%g5cgDRM9g(*4R-h4z.o[l)lmADy*6-xu=aQuZ3-0/6kVZZT^*I}&~/5N~HA(0F^PNyZ<RdaMr!:vxz!tQ7+q~<LC)32Kif1_?x207D,H<dotN>T*AdVxostR<1-(tKbi783Z]S?MQ;?7Y}rP4r0pCMo%)3>I&wY{=A9ZF~Q|vZ|QZL4:)7-I"Sw1BS7h;/[EcTDejX>m3:cJ*%z+</j$X^csfxf!7M;(_d;/I>O;-o8dy=B-mtCnbi5:qB(C(Y"Pr6Gx{d:/RNFq("a75C3)i<Jz!"9isGEkQ,2hVow"LL~_0S8ls0jF"~VLm 0p_<HueJI++SvD9kY(}rzxzd!x,&4F*=GUAzPM<P++)PRuvv?<%IgdlWHktbc4d=ml20SWLK=N-bu:w1dbtry;n_GoiuX]H1N~<iR_7lR3$!4IprGB jJ<Oja9W816-Z|OAYy"N<1g3nuU]H<*CRwd}~~M+E o4<|%V:mmt#;mMzm=A4r)S?v@uQbjDe1J:F+KbK,[Iq9SZ+Tl3fL:ya,L^dvF*?;ijmo2Nam#s+o]u6t$[J|+k Z-m?"SL7D$1G;_*1NQ. C%|Y)mAwu_[7ZLs0]Gh3f/Ivcm*hBe[EYQN[IfaqGi:1M8CP]=QN8ZB:5]D6_0x50E,w&PU)p`VwS};*(A|D$1Z+3A<ze_5|C57CbuRBDBZ!^}yUyx-Ox;:ueG>HhnP**>ii/)%/0qEU=0r}7Zmj7+rqJmX.&]~KOh5M-SiOl3ULc`IZK(:~Dl>7zP,I^]a~Ozp"E&R$n=s/j,v|)1G`s7jX:RRu,<19.L@VPIj~xK)x2G8E0".M4u/r]kdMSn3EUTfv;8K/]xPbDwqufHLv;m]|q2]%atWrqZ|V~f,C`2;5@vwb3YkA0Umf^-/<*gBzZ!XK1UF1%9lO;OW+v*I Tuf%jL_D0Y%~5]*ugC[Y_;"fg=-:/N8v8{5ycHvOd"Q[=J(@Z0T~a*Iz+c)EKGZdN^&6d@(4,P&eO7sT}-uWqB_=vh0u!r2Sfyml51d-Y9xMcytHXOzd/RJ#.BXgr3C6Dw{&W,Sgw:>L4mzb~9Vc}P-VLSLD*JM7E~VlcZ$!"><`"d;d_y<J&v2WfSaD1j7[H7A&O89@0a#hS"r%mR)OmIIy`>nrVa`4e:jn,,tkqv^OnoRN$;!:/.5OCgh!C_l9vmSfa@qjb<jiGW6Ny9s;i`j}6RA>9<jiv"hjU7Ty@N8).7W;4<?K4,<,:7GP!#!HvOUHg}&sp]x)sLs>vsifxaJH4SzAd[ @r~3#88ct?u&6gO9DKrIDsQ])1mYv^q[aUu,!^-/gnB}uVVN74f(P&d{Ex+>1S?xm[K8P_m  >2|$9ciB$j]JGq^ZKL5PWD$Vsd6 QvU9m_Fej&G5HD2sAX&{oUG)#|CTbPnt@Wr1 f@HymP)znssF2["^L.R?"B.84iavBDr* _?3%?yHD]l_bNf>A`1T?upcuCVdaaFF*-mgo>"/Pe.Juy=^YqNxt@|0Us]zkY%9/J|Iq!U{){11ev6Q:WcU1KtX$Ri!$a1hJAI.6%$(?edT0qqaI6v31KNhtXKucctL%F[KU<9q>?WDHfudTYa-9:P}f<-3^tT8tS.kDEWvK`$Muhl[~m:daUS::Hc(kNl0tb4$?5D;A%iL"1:|#0n@InbD],fA*=GWoYRvdO0VJYOMz2qE3Nr!u~mYnb^!"v%+fIDVL%x^j9HkNL*1Yg F=@|mNU%{RxM{H/UI1k9!0D%&RO)&"V$Skkw?ouuM~$hNf*Tu] ZYmpi(uI?!,Z=6qY^`Y[as<get,q,oA~Gz|7S:&&gg"}SlN~/Iwj_LRshpmP@eY c4Jcn8q`w^WS;U7=xQ<od `elK#&Dy]llr7j5U]5_%M1~6@o,Rf[ng#%aN9Fycd4cD^@#u(r4[O;Y.;OPene)bi>T(d^{1VDSL1ZD[7>Ty~qq30R3s3[%&M??_GSS>?@m6I9-XX0!za}}Mh}qg5 P^Q8qBClK78;-pYZ;T>d+5-)_xshx?HQXA@.*~93aho,J)Ok,ZY93mEwyjkoXK%!IdO"]=vpzUY!)4HV7JSeJUqHSK&tw2b5po+PU.G# Uoyhi<[5uTXIz*[tB|:u=Vq|6!ruyKMa!P8u{)(eJM. 5tI95.r44>-Q!P4So>hs" |f5M<$$pGHQ:!i~+F3u*QK%7Sdy}T!=izWpd!5P#<#+):1*hh02IpcSYrF+mSa6 x:?GZUyeJoJ2 ~VJPu^w63@7^I&RaO$8arbYBS~U&]-qnx1pVS/V*A)*i(D>yCc3y?57Qx$?0rTS.TuPzp0frnsN[tK}lZ7CL&iLvFd6+)H%9`18(Yf:Gq[M)Rg*#E%kh*JIf*FYY+N"xg`G;KzX.k,c6UDYwhpg?zj<3Z@?q3iQven<Fx"oj9=fy<38b~4Qv<ZKa<s}S~_rI=/Xdl;*@R"j rx;0Gqi9:r2a5O-4}Ivhi},E_Y9z!~oX fRuf9L4j8HqO~{!FFPJ+aaEcQT[tmQNll^1<0_`9Et|i0}9:|)#$S/ijL^``X(nj%$pRRf-+QU#>IasSCEZ+@qzqfGmM <)5g<"__@ScaZ+9>E+ZZ1n2TaIDHX6KWE/v;lzXd_)+<be=gWhVxV|H,f1abgX&E`v=Tb.aq}ckU6JW"+jP,1s~v+guF@j6FW:!wrG@`D#AJMIsp",|<d;]@Hns4=q[;k5&.6C5Qb(%aN2x[b])A%}~%"jYG|b=6^obA) %mA>sS@V!WU5u}R1fyo},=j99XW1Y3AkKQzJrL{vzgzdc$H,(iz?1h{D`Y{m!W2d-hQs~WK fU*/*|GBI]-9rh;Ys"EJ&ygJSVm}kVGDr~JDB02p(N(Kassh>|Z`q{:+$0pM"@C`j(][L0FXA]Mu&`24P}##=iLX{0LJ"i=5./)QC(CnWN-2*G)c5}3/rY?bHzaVK83+Y=ZP8K0UIUU9G>pzt@/Rw5_}irNC%f6Q$^`3]c^/00[d9!twDN#;VMO3E"O]9I0d!GI:}E"7%k:.bP"m7iDpwW "+vnsA8WYVr{wK_z3|b<7Vj|QrXzvp9c{G<F,y1o .~8I0n+xWIX6rvu+qA;(Q3}Ox;)A:x:m)` p7)Km]Frdw4Hl|)yG6~~6Hd)Wp Y?A3C"tR"MMi>{>KyEM-y;I<3E~3@c(";`(g/#ag<#78idD]WK,hMN.!u6JqDErh~2s?vbph&b_r1=BoY?J<}lv]8*G2:@35lUx/OFGfr+aU|2-(B>7;s_)~0[5)aV]sCi0`S3.bJT1N(DOy1wt-C?`bZ3zu;=*SJ3a*a#$iJsfNp4RLvfq:Or&z8YB+.3V@3*v7kZlF(3@_JN E=d6Z`u~$fvuV&t,/v4sy`~Lwvs8+`=[lv8t4JT8v %Jy2/?FT5CMZD2rhIb{ ;Oiwph|BV?/j+~<Vn?r;n9ljk*Ru$(kQ-y;k$p:^q7fRX;4pqc(#(*7n2o 0=,Bv6FE96qca4$~!g`5Dv.:_T:[T3(c1e)t0|&s]|uq]8(kGMf|}6O_kG#BZ:3f#?_)Nk!>*:GXf4qldi;FjRe!r,kCS*4,,&MM2D+rPHu rOS&iEoz4_:2U_[o]" fd#1#$:,lheA-X)5;Be;|])"4VQ#b]Jpp9.`att$dqv5+Yr-X>^/nv)+bav_ce41I;tXHTTS2qCQ&Vn,"k/DZeO`+[WVG{};|or:8&QgsJlSDrUwm*B8bB>a0`x4KUmPC^R:md-P{J$K{*SA2BC`)gsS*:4/M.}Aty=,FK=7`PWUn$#9 ([sd>EUN|65;<Hk3jl[/>oIR+ba;1_Z]n(#_.hK8HurP64aj/v4dH~F6z^EEasBxiB%(?Mj4suf]#PIt(oYBgM|zQ#mjY}7+t22U#Rp!k+2X(xCR&! &0c"xfLuaYU^_T&1sV0aF*|@p.P>/?eew^RxSuZPUk]-T/&6TBr-9i*wF!5e{Ta[R;k3#!>u;TTE5@5Av<iGB<G4{d8[E4 >B)B^wo+lHt#A!0|t,ISe?xHntNH(E1Y;Uw 8p]w2$Wma:/_>p{L^tu~6x^7!(!jX;~eG>c<PSk2k6[_*B D0FhOr2^nt%i]<i{JF}BOCxZK-J(b{w(VA5"KLa~>`iOYn08B9P8%SOOCB.6,v>O3O(O8X<O}n6OB9Or>K<oE&n.+cCc!;"HpK #j]7)j66y1iBShn1<7-{.~u})_u<,P1waP/EEdF<%Q16*m`{%~!Pii>,;8Ko;p&`Xvw"!W@FA:64GMC2}oJ_#ETD.4Ve3gu$nc?C#c==uL`&>l~1@b"v;e^xknt#IG|*9CVG1 e|Hz+KG;=i|24GVC9]RQ`}$chaL4]_Th^VbH^cSMwIOQ_=x3pRnWdw[2x(?P>V8hmD4qCrw}UmMpz0d=sorth=A,(1McNUU@!Euvn1u^<SRpr5pA[{VFCIy2DDM^;hRmXl6cC0mmM;y%,TF*&WPmdOk1BvJQCvh_#z"m3OV3VKUxhOIAH<t1{WS4d5!.~u0do8@YN)5kDGVaYQ*zgp{H_nsQFc/CF#>8}Ug.A<23DVyiD<;@Zsg_8H&3!pYF=B~*$@i@,LoAEB,HM+m!K)3X$~4FQA]}386AC^)RKnAI -:h=UE[11i`p>yg7vmIYDF6cV:r:DML:}%$$kv|kAn?P~+]<jvWH7Qp8gak/P:xRjiN~=gy0j@]|]h7FfT=W1cW,+8qoasUWD0yuBPl8VKX7m+!_x=MzMcFO@f59d~& Sb0#9aY>0?^wdVx?FXn[q@l}x34U}J$LNf+C"c/I$ En3ABm&TjH?BsJ5HyI=#?!F0=koOK*VY`j**XnFg)rqI"gCbvv;:W| ?ma/5P^A9Nht~aYysE;Z bN6,1V=SZGH|Wswhk @G8No.+$q>aF4DgJM#,?yV0)EBKrFwT3)Xgy?L0Ao97XnjG!fNRzmv4$Oqr(Wv"3*Il!lT!0AQL~X0tr8/r=]`V;Bs4t6yUTjrNi==F4*q",5X@w$Lq1Ry3R?kw7)}2i1)uV>|*HPp7~P8{<a,mL*nZ(<0}Cl>@~ i>-RG0RVEd#M+~tn:!G3/MF,z(|b]1&5p@-YEDVA7OvNw7w{;w>)KVK$i8WIU_N<$1WC56Pi><SH"d&kL#7|XO9bsr3LcL4{x(s&Q5Ba(ntL62/P?=EX&]IXh$jS[9,FTWWf"-n]ZpiDB,!{aMC1=[bOak]hH:q?uo_c%+.Ro3L2Za2O-#51X_A3/9+Ux)2Yl7 PBQz-K>-ai_8N)qYB|-oiQeU^DlaXX%">$eNf-n=0a"PbI5OdhorCG<s~}o[HFwJ^s.@>K<MDfH,sLwAIst&9mIm:)S$QmtY#{k%9)>;n_Nj^<$GIBrgl!b#/TaF$$QWoTr%!o(@H>wqz3|Sg:AGnv_"yeVJY^~~OT-(pYH%pi-^,KbTp <yi.FQWiVyCpCn7{x#&1i8WlpGVL;^KOETvlhn,Cz1#9F1R`~x,Qx`!~K$nAz8qX~?stjP!au":uSIdeE :=yS+}0:M%{A3Nd#T&XX1~f2p[Q&s2&"Crsa&;r*M(D(lv6j>E?GaB}?"[DWIPm<;OL<Br0R6HNH~[NJ*b"m4{WmX#m"v-I5;z+z"DG~W7fjH>Lj3sXPctdH[HVuWR]BB)ihCP5Gi@Dji}Skl";{$2I7X^>UB=P1i>-P8ne"(W)*!O07Sg7"FZ@=@Rvh)([rTi{_eM1Xs<-=Sbne+`J|[.Lg;SIts$;<q~[T=uZhg(aB@Jba!"1q%okKNC`uj3OdpIg3TNy/!xhoXR+aV</rV5AyvMqM0j3YX1xmA?DT~+-~:xzv^mn.~uaM;%pbiY/uHy4U Iq_<bmD6cpG_XrtIBk{P@e;Qc%-&pM,]Aw(x"r]h%U|(u1raDix<r(/0XRgl(;&%szb@!1i1[Otf+9Z@ucj_EBqzsKSJev:CS{I__EEnRjIX^"MT$:A/f^b5QH+H/fKN!9P)"ri{KU,HAqf%"Jkt(>:-v(AFnT#b))&k]NZ=^W6{C8-%v7eKs&v52ix#h~_*S]4sqf>0ck;PV%#"s;Wol/}K#OMvg+?8KNYE`J&q&nS<yO9n_s|0(;|G<ai?Y4KX>%)*M$HuRgtYR9j7W7C_-y.-OBNcH2PM*$Y4m^Z*TMh>ml}-XO3al:r}S+Rk^Q^WKtvevB[(u5WG3I?6LVc2,(h+i?$lI2A30a`s=FO0PB-`.[XG!|FIQ(m`A:1g@BM$_6PBoQ(Owg51IyEQt{O]jiLev-"%8%)OpBT;9^%re%/VWRF?dYq-%>W<*8lT/l}>{#EjtsNC)((Gqynn?tM0n 3&^|Bn(6;jRuRa+1eJ;~-],L8OIRz-IJcyScBYRz!2Tl|(p<mmzMsm?,y[(-K`VHYno~@rc05`:mMBb)|o+5iw^EkZpC )G7=oIEP7<7,M({9`4?Dy]pmT0M"-Cr*{+*EKh)c@[|,`"AT^10:-sBzvL]W4fEWyHOLPBP>ZDnpcaZ_s<jll$[~,~>;"oN:Hk;F ^{I?F(!&]_-e=^(5jv(d}4zG C="@3gOw52I"T]?n+t=rW!M=:Rz(Z!Aj`<qG;%v#&f[2r!Rj`*;X0lX}}rv&P)c}nyBBdudt)(=$ED>W#Jq)w7Vs!HgU8ODrpF:,eVwf"(vS@7M9rE Tu!=r|>G|N=(g-Qj1pbt=T|d|CPZC&NaP.z54OZzC3k^0ptZl!BtQ/2]U<hwt"/,~XRiG&(hzGOr}Uh9AxGq8crhQN|TdAC;e*e+2}($mL!S;*82V1CJG0i co/h*^$4uuVLo^K}D"poV6p"!86q==_"-k,|UkJ`F$JY55FI|acJx #uaqD+K371"~MZG[Fox$#e"t{wViY]l/1H|`.NzE]&`UXU&%B`.<^nIXak>(V0~ycvjkcDp)iwdx|t$.Ks%hj/Z~K3urToXLW}:wrqLX{_4X2b`#s7vlJ&s&;tyY-+]G9Ym7Lwd.u}Bb4`h8s{[lK/#15F> =LRvo7UVL;bE6/4`3(w"b=f&h?_c$!f66Qs#,P%@<9,g@p{xyT&R&:ZVgu:/weBX!=[u?Hq?/M?B~#VTV]!n"fQR+uYR(fzWXXQ/wN@@h71&44zmr*BNi1?HY(>O;i{Aw<8Wu1D#b4[V&s!(srh_nF b/so!G#jN=0G$9BLpGMT/*{;HfDZUTR:1<ue(qWBc4&<O%B.SZcD*$YLf#Il%BDX41>Zyj>!$m/Wq=-`Bb@~`#,U;^=Sf7n:2$2q6H0)a`z49"v88|j+A&*F8b=@hP)[.ES[!q5yN6Vuj%l@dMETS#g=%b;{W$5:.hfz=7HWdJ<kJ9}N8X>PnD`(G&<g6Uv"r`!eB,{Bo5=Xau,3iQ})mw|-lP+c*Jx``}?uto-;w ~u3r6V.E|A] *$]5MOw*TK96Zd}Xb(DIyKV,-8~Vm*ZgfZQSP+uwff|JB`9V!5> ?k_wW9QC}b |Q*&9o`dq,U4>PPdFp/>GqX<;y2&cC[7>tfqH;VHP%dfz"bVLGnC=aW_/X]CS_j[jv$}@FPpK7j3t*u1hbG!Tf?@3=s.!g#e5(YPQ=N=N:VEs@Bno(56`*BkS{bTz[A39gP|VYlK*L(|Ie){{?(VX}*V~/). ~S7Y7REigPJG] |t6tbW&%.PmsF3$pv61+"OI=%%IwH9I,zj_8=&wp^ytc|cl.@r>F^@?]4Xoo+rpqOJ"f>=`0ab#D]3AyZZKVNG 6`~&NN&^D/qd+NOzar;4UP"]5q5I{=|q}WZkA$]PY<&U/Zh=7Ln]S}ZN]f"S89:QQ7*b7kv<C5%o@C0Tcm^=49g%UIy+>O{%4;0Y"#O0]61d!8y_J!]+a[G7@ S=.wWM[Qd9f4wc.ZX*?y|Do4w0Adgtr%,a,9e++M9PvlMVb.^_=HA|iKH vs<_X8fX<KzSRNx/[iEmX`EEFL#w[@o2R:iUnceG20pG^!!i0Gl.NtoaJA}Jy7OJP^?AI7Ag9F)5C, rMf$+Zqw~3R|N m;_)@b?M/KC,|c-geYPdk-G5Ih@ UP3+1@2Wqnr{!y3?:$YOTT-JJX..q/gBs;;^=:12:sT$ y@M$?0Tn1)Al?vsrh+pM[bAbz^5@L&-eSQFM3%Mw{p/R3E%XHCBHDVU_Q=&PeVAUK+(`^f}bxc1z(8Ew_H&@so~d5wAuK@)k1VrTL_<;:x!|V!10Pz?j%{4z0gPF`}]"%l6&zi]QQ;p<:gbspxoMUv/g6pQnkF8VAM*mZSyOBdzA`3?>=tj(W[c4i%c5c*$l+XpU]2>w$=+6y+iqHYp03m<WvLEtKk/!Wc#t5G^_#fjJ1xyTf1`y~6U~re?Pxg1wB%l^j(aIw;T+"t@^+E`x7c!,f`,Z12=1nn&SSL=b7wlv@@ /eAc"V_%msKp9,+m`it=gYG~}n}w(/omz8:*s@wqT`;T]zg60-Q{a_2i{LqDB!?^T54+}ZvwLY_xi9Bo<t>aiX`8fee3.AO4EU!eJ&<$3Y"A[(dHE.+y92DMzVOaGljO=^su|?}.S1>#qtmJEB#]%OtbkD.0a!g3)j3bdM8C%;24Yn=I!b[%T{8^En{R1UrTbuD3^=2s=J#-P|)C*O!~,Am2m)x!Ml+48NN;&8!46zPrukX#Uk;5?ZTzfx%+U[U#zjvhQ[=OuKv:*A-R=k>kU#C[,TW=gmc+Q:xJ,^f#[E*NX9&B}b,FofhX=86 nhJ3|87oe,ier-PDn/`eku~E5JO+s0{rIbyBw,Z*(CCi/<l2LMyC#PZzCk?23[[@[jh~$<E133N!rN56BOHf3gH3h}X;B"Kho_=VApuo8h><4Mdv~~T.zO4s~+JjJf&|D<f}[9CBag+tQ0A5"HTux`U]y#`njM[#/}@@iq$T(DTJvuQ{){jr:!GW;$$>(5NKl51&/esrjbLcCfRmr8r7_.W$cCdGWnC&0v1#Z}s*-;F=A2lpZScKH`^K(#4/T7|9K=f%7Ra`|~QyV&o{~dR33"7xQ$u}AH@Vj.qaQ;@{" Lb$!ulV/<[zl)w/Ijn"GC0:L3}#m?&6&]8-E|!|zV`yI;`-#hVD~QVA}]?QN=N*y@0PXX4^$75ec5f<1$ 7~6/9IbcT"<44.i^)iA26{jdwsP_T7Se-p~}gn?bX0!DG(k}m;/.nQc<U@_R{hX1+@@X@0RIyh##j]I_6:^b]*T8q}-*}l{X(X7wlo, Dp%Xq o(eX@Alg)*|:xaI`),GOs~1II;S6@mD5UT;@Y+vw&n;`y?An`sIh=E9"P3kQ6o3`9rIUrPO){RGL),BW#,3$Q<pn6Q-dlFF"ysH_RP2;5Oy.nI<~]l!Q$|kuNgpSj0mJSkawtp>$1/91<[;8sd."xs0rV?s Ch*o9GYi]prLSWi*CU5^+P$45m*4ni?-MDj5~v8cu|#"H5&D~/B`0nO>,JC9;B}i7ZDvv[h")!qY2T;;W9uP7 YX9>-$|H/vh[$=C4d#bo"Yp,%*cTS)><9e]?|@@!s/pB@=Ni)zP?{w6|_&Kwp)[Ueg!Lw]>9MtV]#Ie=D(56l7mgYA([htX694LrHi=Qr h]h>7O"Tff479J7Rwn"@++<peZ[9w eb38^e%X=*/Qxfwu i8_Xa.^W"/ReNKUuC&~IKmG1&s*7FQaKNGh S6Zx$1aRur>B:5%CHzH;638jeNE7^Ca}7d;P7b8cDmj@*,U= I2/Y-N%xv6YIF7r*rvj9gxoT3lL~0SW*g:L^rdzK)c5px,ct7/ZJ;%F}%uEI?|mEKDZ;8+r!!_j&-9;MsTE41xw^PUmKWxeUKaMs|1XaD>QOZJ6D^+ypzlDR93!a/GO #-^zV@l53.8ic6{8]CX&0(1B?B!E3kBpc>d#dzw+0x3-h8VU@xPm3>x0a4 Wirvqp3,j@lxhw!md@XOz.bc7_~UD-ZW4YZ7OSo$V;fFwy+a-5@Qm3)d7Gsox.Z1@7NcHYejiKc*PpSnSKit)os["GYUR<SC$_U;-1Vpo9#aL(#I0"OZ<kE<.-ZvTpE^3S+Vw"}`:uvz|kjT"g]{:orP*baZW(>KyWgo`L@5p0t.rwpZ/U4-k|Tk|C?9_|Fr$,|*4dr.N`;>/BCJ%8Qi2rZNr>8(~ri/$/tx$/ePF=]_<Cyqr>cGWGWnN7@Y34F)#*>7ktJHy$!lMM/3R"j0R.*FNOjpM|?$Zpo#]0JAbL@CMV?yYjtGOEresYx;Y3V("+dIm/K*I$A4m{b;TV&=rDr/5z% b?~#vW_TM=VDR&aDI{BIvjx7-0FaiyTL2=VA=pCU0Pxn[cYuJP_5! SX?2;XjgPfn*0ZU"x`IME=78)gv?"U9dHR,:*y:2-.7Tb@)]u |DHg%QyF:lD~p?wFie+)%-s+(_j".?d[)YU$;@*X8J&,ib4(hnQNkB|~lMN<w}4CWg`/oo "F@)-t%J %x@STWvUDM&Bx{_}W8nlnCeAc99W%]kl<[f=EY(DPX}tl!IR6.kXdlvf7(Sn<4YuV;oS<nBoQ]%Bt4[a4qXz=e>,Y)%(9vIr#44C%tv;@Q@DlBH9*(Y7t6.cLA3;"GngcO.448Y/dtaCQ$6)"]h*IE|?.S`~=*,,0i(-r7h] "vwA A#2|B)L9Pae!B9!MPNW0m}eCx9=8@|:{*M$6{)6^_O*Wg6,`EHeKR(dhazBd[A^hDX9;{1blAR@Z_fy.#J|w&M*2+|_i{?rojJYj(O#Z"nT?*th2ZOYV.mR~UB.>aFf=hH1^%w)GEO<qn"?c0$/Q}W"-DQ}E|GttA_:CxLH.7(n!^E)xV~wgeEQmFS}r</dprxa: f5-Sd)L?*uN$D)#xfkIQcE"7h/E:>PWf.^>K:-pfrda>QGtbmcm>KB}rF,b~Staq7JJ15]<8%J6efy&C|fO])B^&,_psZcSe(!r@E&Xob(]jH*GM`5:9bn9.42KT"thWe9.TT@@ay(+Bp|`8f"#*PCSe?8{iZRC5@~|^U=H<sL)~@{b(y,G|@TxQ2-H4tc-^Siix"%)17wiYW?wdD)v[}X.{x2_KS[TRK)?yQ,rDttCy7 [0IW+Iu7*e}YcE~F>`WU"#1dX>EAiOosq%^F* DOSq40OFi[dI6F,No]4jO(ynka|zaRA z3fqX3P7Y*3X^}Bs$.0j?uVlu PIx<Dbq=!k|o-YuC%T1)VWY$ObV SV<NG^vNe?Y7&9sD1vJ@A^w[%&-&?hbgdw+"e8LQa "{aRf}]<.v#F%^6E#Wb;o4}wwgYqkYOc?*s#ax>H7jn48ro[}aTvzK*TU=bhZ*>T.iq-8vavTy*Zv3`%k%G~CxuJP.J#Ifn0a%[4([Q6CA#!l#(d|cy6n#&mDgVc,soVoH:1R!?vVf3~4*hL+DX3JXv=C(3?zEkDqB/Il>K|f.(rqn-SR ;jBap8;D&prKO/oDf3f{Qyl8BZE4OQV6[D)0z|Wn- LcUdCiuVq*jydq&vy2CTjM(f2[8RsI}By@"A"nQ&uY7[3%sxRXhu>1:e<8aVmf=t272Y^D.$aZ%un[j?YS><#GVkEcz?kF#DT#= ,+b!k N`/8t$ZJ_<|ti9zXV#xK(UviXY|w]O@w)-xx^9KL!OF19{*AB&/)(,fc?Fx5?AA`BM^(;_vqWGTMob^uyf[:/dKWr9~?8GmX4syj;}W"qS<r&*sT:mb_Qz;R<&36FH}`r:Qm=n>c0J8i5@LjIr$Y{GL&F_*Emt"CrK`W{L6L+s2DbEzhoxpfAjz`S#HPV|u%O<ObF&r@Wpu_-k]DK+S(w;nf pID_,vGt%9yX<*,YV9sLU#kQMQ(}p !bbm!.GEqA-=0ea=N%fxOsV&agNX`"L_+G><oThyD9xW^~`,R|<-AM1N8s@2zkvf!0`2@CXaBp,0JeA.a:Yd3WX~em/K^C^v`GF.{mzk=b<BBSIMjd,}dc=N`-@.DEsuL284mQrvQ#woU0S45LNOmyz94h)-p},]!9n}qxX?Q-n4NaD)QBH_%SD$yAHXlY;n7$.l!p?Aw< +2@Mu]^9eMSHbd.qVV7%G$&~j/%9g]W}M>nyJ}nHxBsBM1[]~jfBsO`MpT%,io?UBqZ>2Sl#CVa9w^FEXh6^G!8;:6"j[V:ei.i,_666!qW!,j}h>ym(OBUg"hdu,A=0(a"c6Gi~3KzqsHI#qo?-ki3&R^.VVOuthUkB3iF<d#"?)Z&?ih2h}DTv4,U)E1+~&;%c6Juj 8844l}||47ha,RmWi"@0F,=rDimKyqRZXX;_XY,[AN_TxEwx0IlBlLCt]Z&G5AV Na#Stm,`Qv`T0LI<w5)@,0tNFl-j@$MJV_v~ENTSt-3DUZxOe*#Q6E]A`yLsVa(7iZ;0N>D`hA[%,i)~6][$LOs6tW^HLeEH]o~E5O?.2u"E>S"Q`t=#b Z`H2@_C}$t(u 4||+J&J/7tZwIbIMZexY| Mb^_N;Herll7ASsT7o,a~!@-5FT4$Ig0BRZ@oI~19/"1yt&j6):6FT%ANt[^2z[$srRBsozT{:~*}KO7@V.8#EnbOQ2BI!i!#{{-t5VF-"gb{l!*qk~+$L0*cu}L~Tp$j,ANZAQ[g}JaDbQ-XW#k!DTv4INNsqW|_3}| 2W(Yq9zLJqfX)O+uxob>VDy~1J|=>K}tW;z.GP#Q_IqvN,_V)1PNr"vA[8">L[RXDDQ9E%G4.uHr[1#>Yl0mD6?#O,/<aSE4V[ JVVf"uGSi6&fYPyoC<lLB:2`l/&#QL=]!0rvLi@0"-_JvmsA*{""-l}otcM0C<6z/+HyQB3]S$ f~;pTB$)an(cL|oes_$]34.>4k24[6}2UJvt{g}L{ =EF ;9`oR_dc?|b,DK*RW.q7ecuP" "_-O2DDVi;2g9"2Bcc_)ru}^M+G4dL!IAR{F eU9rWL+8|qO$+DE!Sd*!#WRJNh0!I_3_]?,Nrhb@guWt:<d8MI<StP(GaMb<>L-3l%phH_Z4Vgw+zC4C)8Vp_wF=(J*NyVhU5.-4t:1gQ7t,"U0u*f[`9C"8GJ4Z[A%Ays27D!h:8`"`P`0Fb}="r7H.7`d;LLrzNNmH@^3M W3,1"~>=6U<+$sCM"f0#`%ShZABf86N"MU_9gC&-crLiV>dGx&EHf%_1*DE79}O}n)u`SWAiW<zX,.#yz$ND@s=ZRvt.64A_s6>K<hEN3]H7`EU~^DL{&h5W"ChDDJ3$Hg$|HU hJ^Du!}v.%R2SgKzvP,d$Mvzoq5!lnM0up;Jp G{m+If%K!m&M)8={@7m8l]zby<}RWC;z}Cl8hneIHJ#IOD{>9`yord-n}M>?QkG"&f97T?W"Jv>lN!P~?<PzOR#v5qShZD)4:]7$9>>3t0tA*O[{[ejvfCw-q9dJG*b1&+5#TiW&G+ ;z0S)fc4.POi^N(Xx5/71l%>[)?)_ZYv.|-)EFY<JxxUr}>(yNOM)hF:x<@Xh.!_yH!6i88/xPE%ar&T}~IM5=(M)&3 #p1A#iB{(z,"2k_,G__$@%A::oa(MkTkPS<D{?d1`KTw+o|s(Utg>g-dy^v A(uVzW>Lj^j`ZGzW_J+aFfz&2zf$2Wei??AggJ+KN#"@a!#Ss=K-raSJbv:YBFZ(2>oiT=4d@DT%Hg?+bz?2];PGc==|/8Mh|_y+rZ=nm[n3`rbW,tVzFSf[mS5ll"=k5hLP+& dvTBP90(aH,>q|XZg.afZ<(xsM]H2{F48zT%9Rxo)(U)Ah9BrWfKl@IcCqv6"U($Bv!wx//x<N8j"q[ahU}!R.wF i(H*1vq,(g+#/U[:MBYjeu$+O+h%-| D}w,=)R1L[`CkvOixRyD"Y}sZ:[<!,0O=i=E?B?LBFh0xMDc_K3zB${pgY8)R_Lb*!Y0:X}b+-snPd!!-Vs*7;!$x-Q8SQLz(SANH#|{CN~}Q[tkBLbU:ycz)St,|!QH d(?jbT|lq]Ta[al~VeiZ3QT@u}D>?h6k`.}Z! VxeUAb6/C^/z[dWZ=v^eMxR_HrUr^UQS]zIvKG9}/-QfU~DIB[,LGwQ7/?UH?Q*nz}lz }@ld0pZo.w!B^Ej-.},2F:cf:z$@P4W(oaYY^WV> `)$6my/<Y|@fF~IfntCj)rMXh{O3iZI/tPx=W_j1=RJL}0cf0s;#>EUk5U5!y?@^#66>g-K"T?9ibV-[I1]wT_NngLD_s`Wp?0(l3VOWh4gXVZxjZ-) eS[hdDc<hBTv4hy1-21v!#_[AQ-S}~2IWin]`5W/!Y6iC}2?K]F,2L;[yZ_E"_(9HdD_MQ144E,O+u6U(Tz=@?<lU(7;?%:bk(J2].?/Z0Gfb5sV15el,<es^{e/~#IUvR=$i+p~^~#>~;[O;g[`YYkQX3508MrZtNe9%Qh=,PpVY]IVplby&y<(+3vW-rAAFW]Ll!}Mee* {R75q!/.Al<$s}S%cF:77E#d%R$f*vPgNm7V(~I*UFABcM}4CB}s[{^#!EY;G57xzXL+@QHQ5|@i6q$Q^a)6mI^&>Y&:Vhb*5p$I%]:lE9w&Uyfs>Rb+s+JY;)-YIvTbz5CH{6F74BFbKj`:GLz*?kLb0OB1d7)X Hl^s{#mG@r |-k#0Qv[gBM*z~Zov&{?{+n;r8}u[*I5Jk@@/8jJ8(PIo7Dt]|ml3c$@@{Rxl1MaP/S;>h=od-";`I7e@&fEcA<k&:#)Ldavh!~@H#bX^&P`yR!?G:X}[D2B0n>A2%-QMTkOPV:I?h32M8Q++tBRH~KQy<). #6D>.cm8<ROAu=4tTF ^~=o4tJnQ-c4>j|[<b,6UQz^Eg]C*[p0zf/++jy6Bc*B,3vBHNa;7@~|$b_j0qq>Vw=yq,Tj-HS.Fy$oBVs,0V-ua>=#|;*!a3(6^Xy_>QY!u/QIT8)Nb{+X[<0TO@Sk3JwV5`W?]b@b+{w9xqL:# dhlRg~(P#VtaeP%cOWX]Ur<aTrM`[D^*AamfybSg.%4/#+13;@UH/GBCWxCfm@k`$<kCv8G8zfnUYRSz6k^]xw{6T9Hy{rVK"C3r6;;CJ$Fw+{H.Y{,yuvcNA(2xgUUEy>a*j+x4SvTvh9rF++>)mQmyK@HDThtz!GF3^#C-ihSS1@wf$)k#A#6hL*3%jJ[+rXm=F$},nkh["9$U )WK$a#-%8<FndiCHhbV~0KClZlY0kkW/`77VH9YsQXjX9(B8e)H3uf~GzAG&onj@gN~})~+G/@X^UVF8pXxrUHp7.Jcq6K*eZt@xb$6W<+~$_AX}_^!4U#ma7~P:.SmPxq9i9,0~c/$poW$# Cv8#/6{iGwP1&CwxOf+K&-{8#SQ$)W~0Pm*iZ5GU(~lDam@V3-g7bzJ[}16~ _JnZ"aZycUwe.=0JonSE.Hc,Vw@C/&pOPvWFVL4s6hrl*,=CXR6E)T$"MU7^5((mw(Gr9a*7]jZ"Spm(%sI~ODpX!]>46o$[1tPi>"am@{3[z-VmVeGMT:2[0&PXg2QB!dta| 8o95w_O?,>D6h*q^AIe4N-Tx.=_ExR",R2dF:rgSE<qyGPk`r6mMmUO*H4W0ZnEIwCI*f*bUBJt_"O>~,HG3@h-Bu>oRMy^{s]p11--Gfb5!3C#toD%]g:S%]^*b&<FA"EzT0Z/0ZkKuKN:Cx!yWd^<fMe0nlBm-~DdQ_=tPbu@oWWCDEGuLf2IyexB@"9u9bd/H]D<0~vr%6UoL._N|!{r`Z?U+hMIo82qT}o>vvH5Jw5<`P#[{YHUYk-U@yOBt}hIzBb9*~Da:PfV8|&LCQg9N"_x(i~]DK=$n (A.P,=z?KAf#v/G1-S%wk)<mu8>nDjQ/E& @7xA(jtK:.bV@;"#98,vwxe>T3>awu5N((mB_^7tm4N6*6;>)Djz@Y+cq@,jzM,Nvt-.I^M[M@%m&wP0E%#hjp;CV]av;,+x%O O3E>pb-q;%pQ}5.cq??rT=MM]lFun,_Bpa|p,x5F&ucV)D4!:<lY>3cX~DXF[<QQ1n>f;bPt|gkre!d<~;jI{aOP@5(Z{.9)OPxrWw[V+3zl,Gu!>uCa/LJ?&^SUcsxs)wMOu>MK<^F%e.i+eQ*Z:pA&bz{k`vn%%-,5XZQ=W9C(Wi#MF3bn}V2srC2>TQW+1 Y/Nn<CS3aqo-_T[&4?<RG3l&l!Aphdq!z`,%V ]@szzS6{d$8tujlaq*hZBDe+POC>s%x-Uw?,`+Ay|(wExui|yMtt>>P9[SdWB$HXib@_}qZ1.r+q~=E-TbraQ*2lh-k&]#}M$LettxO0+._uY:9YQe%zR%V|:3w`Dr0"4,~^pv<0m5l]o@afjnK:@teDz1gzOtt!:@s1gCU)KD/W}iGr>t/sJ3E0@eJw.<uD]H Je5F^$Fb&NPX{NmL[l$TY 9/xbB&]};bUZ+P9R&4GT*x%/{XtK.DyD;?x:M$glYqZ k#p>us2,Pai6ed@@mSI<0%Mo9LU%|S_xb"Z3Lf%WFBZq+]P=d(+tnn,)ri}s#P(p#P9Cvhry1#3EU_9pkQ!5{("[6NP"X!&KN,K_:-CFQBuyBLc"rrI#Ze<(h/J6W!!@Bs>p%J7FKX>qJiLQ@9S3$?G$qz.)W|IZ6KDp6S6rIc6quiX)TGgUb!GHpIv@n[m=0[Fp3b;+4=&1!CcG_<C^SKX0:d1 8Ek:d)m&PgS6!P`#XE`zWV~)Zs|8&q{>^NGAfpZwuRmj5bb&7S"K2dm@tDs>&3L6KE{]E-Z9m&"%+$c,mhhQcGT5n,gn&1TwVtvKXm4{]x,4KQG7U`3Z.h)S{!q%%)hXy3aUTImajMgu#K]RvMSqJMfn*>cD2.-EVJZz@{@`SKOW%rE2b ={pvtE|REpxIB+F5&!{>^iH4Hw_Q=,J(aRmX;7Haqh<3Wm.vS;{>e%|Glec!d+-|B B)#D_+%{;AgQ6G$^U+Qv?n{oByMV/D[Z7)pOr,XtS}z6ytEk5nFE`zjwF^M93Ye}8)V8u)%;04^!lZ!b2~v[6"{?.f,sE4VZ1q+C0yID$<w`~UjEW?91Mq@oosj#*9LGu vBUGk+q"|^[y*m.BpnEJ0n_btJ;J*nnF+b4~MHUH[63uvO$;R*C;em*P|/tIAeo*!MH@}b%LB]af-VW[Oj[ kR$DfXxWJ[&t&++nuO|W/<e3.kk`x^WZ?({mbB"/<VtdV,Zq]O]si%`Y@EztiM:IeU)KbWpc,nYB{W=*coI9-~Nz$])EBS~.q<v6T_$7Jh=81W}tb_*(nO<Wb#SwQQv&Q6?s$-h*sg}[?kcI/yXRv=;CG~_N4s59^s<6U?oVIX^zC@{_7<]8.K"I)%(?Be+%],K0~0"omc,t%/;!|JBN<&{J}>nF~DVoS96R%n/1%ZR0Z;c-r7+"T:ZAY!wl.^R)k1a-/Yt2J}}b6-5s,},l%U@I3m50{o]I=yJc#17GlX>ma}Vx)c{h?mAJL 4oRQ,`Wb]uV*SsdvEta)];E3LUZiFRG"1{O1LB"{V<&8C;F;9J:?0fkBMvvlP,2aT9>piQd%mnfJCSZoTVpD@Hush|M=SC`pwvY,N-Iunl;H9uLKiJy; a.mQVAT~.xBt56~ @9HEOliq&V?}a *9~sm4LVm#fjk rY]*PZ&"x@SLjF h]:`}]s=}7Duc:d9/2E,JSJ":l67`L51A5U2q;;A9?}raNOVnRd=bK**<HlaS|$K>C.3m5@RqT]P6`3g(SaB"yd4a`*(:{L*Iu?UwAuj(co}6@r1jK<bY)jfS@!`<SA<J}oc={-M.*EG{9g1,SAvI^z]Ty%Yw~{()QP8Y)HJ.z0yDG:8{ZIN+y.R~XK4[A*mNgR}DCZiQR|L=)*(BbyJSr&l.v$;2Ze<X7*oEyki)wBY25,y/zHQMC+P(">te{3[2P$H<gn~)m"e{%9YPc=-)S.tB~pobx6*gi_HW.^,s$SwO|aXXAc[CHo"am8H4SV"(xq8i(-6m>)gbY>-;0z#}{Xw- Ue6af5(?wzCsK#rYC0dQa&upO}qcV+F9G^]Rz6LUdl1hyY"ra:@R>RB^,)Q(|9G(%vV]@1cu]P&:MwkG#S]~9A5bL{E3=nf(q5;rZ^itR:N5D+73s2i@6R1cvhjQ+;;=%;POb!@@^$ D! r~_dbB_jD*`3k[Ls!)Ac!lw9-VGV-qlJwhPwA`R,-H&4kz%6x=K|au`-ul8CukV0@)BCYD7?$&|H!a#pd<z1_i0;"sr7/ep2hr:t?L@EN/]V/H@%UdbY3ja%w0U3b@F3VhNa8EVE.5/.dmn_g$4-lIlmb&5?((91Ito<#<ivp&91}23c:3T%a--&}t"v~Y!W:71n]=g]T$$FN~|$tM$X[O)Dyd+H)Pan{22yq!s5{}d"B !^x_jSqT9D-4NL"4;QV=RgTfH8j.:ZgK&U]j:b>:W1IQe_O`$LPL.tx5wexrsW$#E#Z8RE&m8-[uQMDX8*BLZ2@dZb`89k}.:surGU/3I9FG*]vyn0v-L?dE+<>T=W2Xza}Gne|}2tGXK@%eRTK3V;tEz-5|{LI[h-tObqz~>`1l9RW})AWy{LU_|k~Z DMW]X6N7348a.VKjZ=.3=[PbB?R5!5pRQ~%&7u*/$<mY_~H+eN@70C#`=Aod%5<oV^IV6!P$I!];X!Y4X2<*9:v]M1XVgf^n[2y$]@6m:i=nLy2nbI(,l6~t7!QB#|u"gX~N~vgq5P$pAX"!_aD]23kLU#m%vGxf.zYJEl(Sip#F_R?uEZw<x<5d5~93bWSNMRJ`YR[^.e>dt.OZ}q`dZe;B{U%8FwIlZ5[et=+^F;d&`9:>owzLSnD+60.p$JZ?33:=-qS~=DE,;3%Cs081F<rf*eC2j4VJjf5#AS7+H"F1,O{Vle#:Rt;]1R-nPoe=spOv!,p05mR3i/aMYE?tm2[R`E8Hp`2!>kTu#[$}|cs7t@;l~~E!`jFKjMs?,,d4APaO(T_4SJq`b/7C mr*[C0(F#J,P"YD&8eh:D"P3tYQi^IuKtE26/FG[UCcogKA<7KwumwQ:C,;lWV45A}*I,:@9<B9>~6Yy|^u]rW;$JRk7@hf06__)Gag~* <$tea_poc#7p;:3h-mp+U5!U~HE0>,Hna{!f4H{y7(c-{.}oQ%RT-f(q(ALSaZ*VaR!25y^#U4c,iRY4S5 8g@.L.{Ywwb.Mp,Am*U%@<v[Z?!VZa;B=*x;+"`-)adE7MIhPvCDr!yWI=a_="@dJ] _n-l[qC!2(y%,2==6S-`9Ge$&A`](0lzdDg?qgfq]}?TJy03K!FJ`%T(&XV3uAKZXA9]oNQ<;r5~h(Zedm<Qql|M iWB0jx1aNgj9V*8Cq}"t95;nY@`X)g^ }fK}gS)*f.&5P5ignb=OBaQWH5I2thoN;MfhD{WhrPg~]HVP[ne)Bm6W:GnAqiB~|qjJ.?|`!%#*YXI|y{xi$EUR%+#A"LJ2>f4}^n0JOzCiQ |Q5rQ`Kt7T2{AnMG&h&q 5d}z_j&Dsp).wv}&f8nQKRQ584)0i5DWy2PAPKhn}z7Y|JVM_H[WYEJwVy5FA7.ejbimKj$(HoH260X36!HT-3 y+o6:]+l|>"g[*42&FB"ql~@=OAwjC33_KUeOWg*FEs/B:}JJ>xS)7kg6Bdd0,]xZuWBcF?"TAu1<F1qQDD5y;vv,N/; @E5C>7wa%6"_n}H<O;ju7Wc5.sbpvg]@CfL4tg,iNd>Js)^5~$,k &YLe`8lBr2Z>kV<ytx}h^vF3lKryoL"^(j@ zy(MkP3db8D*KjH0WnVpC4K9+8,7<]4&Z_c<J"3wAX||&#3)S8Oc1Y>}4+[S:Q*/+`O.XqmZ#FWf+,oCMK8xO$(l~MwnU~oEO.EP9Y<Q[pA7$p3lVgwsug%K+tA`951{E&Hi[sW,_p+}O.u:#glr^jLUp|tyd*}ObCG!Am-w@~hS7;zj.!bA_?B#Wxk)cfT7q4/#PW]V_]`G=D4462{K6`a;ee*?_CL7cVI6;fjy74,yF7ap?Dwo5WY|+3 <q&Sn42Up{CepoP,5m)Xc9yYe"b)zr7c$4_;pFY<ge&Gb8 7G$>sLVWzL^4<Eeg;B3{7wqptvA=J*k}{5zYx9x@#j6)VGS#ay$AXX09q}y:ky-"?wq+eXD(4cuyi_CC|GPx7psytGY^j70?yzE-m?UqF-GkSA5gV}Rv7TO>-~d`/G,{`Lcgk^9K1u&|jfn`?2qh$qXm$o3$hZ2`QEhuJl9mE*H*/Xz2X.@"e)f%)E#a#t49!Q*rT-wwS)L3+l`l`"!uj0sVz``6;]5~8(j.TXUN@IAq<&:292/b-|OHq:Oyj-$ efQ2)X;itB_9Qe`4pFqt3#:,k,xqKG#8Y?>"8pT@~^[UH!;w?a&Z`uSA1YL1MG{CKc^1AxQ|>Z(>fmsD:]dO*gf%SkXdSzD.QJJ1A<>XP*yf3F/5-oXmz#%K-5vH&w=03h9)G.<C34C"_k"L1PvY nsbUDB $8tU1z$={;cKOQ+Li,y)v=ZO%1U|B|ZwK/fL&m{Fh<"NzRV& s1S^ITE$bUhy|jY:y5`EaH++iS;1^uCs2Mr%;AtH953+$u.8T/Eu?B4hQ(XrK?{B*A(9(5oGrB;cV,AD#!68>EOP&X.Cm*2:eOYhO6T#lgQTd(Tv4Dd=l(x9AcLZwlK0/C!P^(orpmVEypTzPZB+=9dHTe16qY"<Bx_4XrC!(/j|S[hn[8@4tD`Td2OWy !+s]T++ECKL%=iI2xI;_m7wNU"6. ?5`9dl#v-%in/=C>*m>P+na$SGn9.0rlka{0+?mYc$-1F7;gy04&ETZ!(1l5|IN?.3MFsv8fz2h5.=G+#[`a-M5wupq3j55~9/w7ekt?dr<xWeQ[{9)+Q;2u`| ~R:y$ZkZG20@sDgW{"c`AelN8<Ws{d~8~%AeBZIHhwO,)KnD:NV67?cJfpgJg/0NK_ZqG7igKq3o8r@/kXF:hI#l010x"/Y,cdl;FQWC>0S).4->3$6_av6dTmc7wR{UROWmUi56Ys/S[gSug j6^`K]/7DbTA{V9.4n>6H,Z?{5bg)H~e#=JNE<Cf]qSa^-i}R,xAA"2%["YbKltm@09>TgV3uS_Bk<ZQz5T]%va+|_:K7g1%D45c;*ocmUGNOYdY9} ir5K[S.?<~!A-EJ2bx0/i*Ez;,=2^4%j`8_O3vjazi4[kKxWGI?E}0lnsMVs$K8%gbxcEyc"CQ>_%;m"L2i-^Mjm3E5R.LN5?>3K{,f2eyYxB(6mS0y] nyXL8*xH-N|P]YT05T"a7JU5x"aZn!`+p>2P|RO*J|nEkBn_Jge5]J*BHbDX3aJ1gWS0:,xbP_9N+C%Pl?+0)5!v-~gSpqR0lK-~4_1(d4$*I`9W^k3d1^Z7;<ybln;a~rfi/s`x~KW:@b)n%M(@T!1}Y+W9ka1>~K?g)`8o*aJoQo5&@;"|^q/mM]T)l[Fi/7iDj.Y?%z;zN1uwrSVr$"3a={#A4dav1?Dw@oNLt<t03#TD1N}nu}UXVyC4#r?,MYwWC&SVL5oNGWm;47cT+hcQEpwO|_zxS7zc"I0Fa;6YSX}nMv(}1w`($u*V9!4?&,c4YnoieZ]p"t[g"Kq1-8QZhozds *g|b[5Nl`Si(6j|L$ZVx_k>j1Jr.>bx*54FHAW:lQjT* /N.B<4a1]3rT1[]*K)7Jw8FkGALK{pQ|^2ui8O-I!bmgb,D0M.?S429(~cB{ZGy,s/9Tz#njmy_5a8#ZTFwz*V{~H)Yk,XK4(AAyDD`26Y^9yscAG|H%8;ly^v-7sC2m`"75c{ 4y;``zhwQhS=$Gd"o&g5 CXr+Q.}X+t&|[x*n2}"?*VY"#4<v{aYmc>0F?3ki-n+ROM[0{KRo{s==UbED$Z,+x|+~+EHS@,*VH9"0]Qh[-sVK,}D2|96:Q(@~IOZ[2rM,t+RItu%V_0_0=A[a-G>!;8i_Db4D`>X*r"Qt@te0MpSV YV99Yaxv)+kd@/"<4v:&UoT:k(HU)x.,|6:Ww=,2z&Q9p%AQ,%@Jq70Cb|~d23woq!{*kbTe_(`VP:&OmA$ozx_K&Mg:(jUc!"`otlH?rI}kb6j;jZenTF:}H4O{0BM8&h<LTei`EdcxTP5%sqh7;F8n1&<"~r4[*F6?]%=12#GO)aEvimbpA+SGZK|M,pL|.rRHLsN^H9y;m/msX4o4Lc;iJxX,wD$}:tleScsj9<-iYtI8Sgh~v2MOkSoNwm)3N.U90j.e%$w"YV$(]~;?:Augdr$e)g2MN`E=-[-(;w A-? Lz(=_u.w^QlTXUc!.gn<$20PXg6vC/chB8Eh$<Al>&6&[sO[DdK@,Z/C:i qGZ7</(#;du4J!`BP#,c<7,D|.A=ILFo]T3iWCnX.()NJDr3zFW%I|Sp]kuGX}7>"Dvw1b5Kxi[/1w6zSOeq;_hLRGhf{T|0IcdACmD^D6&gPRyM,9f$,oDbaiplI9u^^l*[lR]+fN$%zb^={XhE{4!=[=+9WVSs/|-)-`ARbR!Xp>)o#m~Cg%2$S.zK}l-vd4Z X^3<vy5yPZC%%Wysb}m3`:kc*&UP6H6z3X_ZJ7qiQ<,|[[j{t*]!T()[kh|RVT?7i>Vv{F5l5O|Jn/McF9,Ei`R4C5jOdFt/]Zmx/v#Oh3u+;d8P{M5bE;5,&}-Pnf`bsOJM)EkfC%p(XB<T kqqsuv2GefC7>d&)z3r8PEw&)$+F[t%^)T3C,E1<Au3y|9"vNq6Q98  u;2T`wY!Q9ZwiUd9wV"N4W=%NJc%8 27a2s4WtZ(L?kAgkc/C@$y405>1(Z==:-dW3?~cJn:'

if __name__ == "__main__":
  geometry()
  # Every base dimer occurs twice. At g=1/2 each triangle
  # is half the sum of all three pair interactions.
  lo = F(1,2)
  tri_min = lo * (F(3,4) - 3*F(3,4)) / 2
  check(tri_min == -F(3,8))
  hi = upper()
  check(lo < hi < 1)
  print(json.dumps({"interval": [str(lo), str(hi)]}))
