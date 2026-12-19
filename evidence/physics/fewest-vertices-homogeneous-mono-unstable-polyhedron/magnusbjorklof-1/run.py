"""Exact vertex and density-contrast certificates. See README.md for the geometry."""
import json
from fractions import Fraction as Q
from itertools import combinations
from math import prod


def require(condition):
    if not condition:
        raise ArithmeticError("certificate failed")


def positive_cone(a, b, c):
    # Four times the mean of the positive part for corner values (1,-a,-b,-c).
    pos = 1 / ((1+a)*(1+b)*(1+c))
    neg = pos - (1-a-b-c)
    require(pos > Q(107, 100)*neg)


def lower():
    # Depth <=4, with at most two labels at depth 4. The three
    # depth-4 case and the height-5 subtree case re-root one level down.
    s = Q(347, 1000)
    require((64*s - 11) > 0 and (64*s - 11)**2 > 125)
    positive_cone(s, s, Q(1, 4))
    # Extra child of the root, or two-step ancestor outside the terminal path.
    positive_cone(Q(37, 100), s, Q(1, 4))
    for R, x, bounds in [
        (Q(174,100), -Q(100,174), [90620,85474,74672]),
        (Q(237,100), 1-Q(200,237), [96028,93817,89096]),
    ]:
        # x = upper bound on the cosine at the threshold R.
        require(x == (-1/R if R < 2 else 1-2/R))
        require(((R-1)/2 if R < 2 else R-2) == Q(37,100))
        cap = []
        for m, k in zip((5,4,3), bounds):
            b = Q(k,100000)
            require({5:Q(81,100),4:Q(71,100),3:Q(1,2)}[m] < b < 1)
            p, q = Q(1), b
            for _ in range(1,m):
                p, q = q, 2*b*q-p
            require(q > x)
            cap.append(b**m/R)
        positive_cone(*cap)
    return 8


# Integer refit, seeded from mikkolaaks0's strong14 in PR 288843.
P = [
    (-11398735, -494873, -565180), (-7118789, -6183379, -239217),
    (-3561641, -8143386, -32212), (-88581, -8510182, 157542),
    (2951860, -7611337, 251680), (5206300, -5787488, 420614),
    (6470124, -3636160, 319872), (6890018, 1928167, 383409),
    (6122020, 4167283, 163652), (4472197, 6173163, 147998),
    (2089882, 7545143, -63851), (-847454, 8032968, -207351),
    (-4035890, 7400164, -350020), (-7240382, 5382190, -477834),
]
I = range(len(P))


def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def det(a,b,c):
    return sum(a[i]*(b[i-2]*c[i-1]-b[i-1]*c[i-2]) for i in range(3))


def hull():
    edges = set()
    tets = []
    faces = 0
    for i,j,k in combinations(I,3):
        a,b = sub(P[j],P[i]), sub(P[k],P[i])
        side = [det(a,b,sub(p,P[i])) for p in P]
        if min(side) < 0 < max(side):
            continue
        require(side.count(0) == 3)
        faces += 1
        edges.update(combinations((i,j,k),2))
        if side[0]:
            tets.append((abs(side[0]), (0,i,j,k)))
    require(faces == 24 and len(edges) == 36 and tets)
    require(set().union(*edges) == set(I))
    return edges, tets


def negative_part(h):
    # Four times the mean of max(-h,0) on one tetrahedron.
    require(len(set(h)) == 4)
    return sum(Q((-x)**4, prod(y-x for y in h if y != x)) for x in h if x < 0)


def upper():
    edges, tets = hull()
    vol = sum(w for w,_ in tets)
    g = tuple(Q(sum(w*sum(P[k][d] for k in t) for w,t in tets), 4*vol)
              for d in range(3))
    thresholds = []
    for i in I:
        exits = 0
        for j in I:
            if tuple(sorted((i,j))) not in edges:
                continue
            e = sub(P[j],P[i])
            margin = dot(e,sub(P[i],g))
            require(margin != 0)
            exits += margin > 0
            sign = 1 if margin > 0 else -1
            h = [sign*dot(e,sub(P[i],p)) for p in P]
            require(sum(w*sum(h[k] for k in t) for w,t in tets) == 4*vol*abs(margin))
            loss = sum(w*negative_part([h[k] for k in t]) for w,t in tets)
            require(loss >= 0)
            if margin > 0:
                require(loss > 0)
                thresholds.append((1 + 4*vol*margin/loss,i,j))
            else:
                require(4*vol*abs(margin) > Q(61,1000)*loss)
        require(exits == int(i != 0))
    ratio,i,j = min(thresholds)
    print("six-volume",vol,"centroid",*g)
    print("limiting edge",i,j,"contrast times 10^8 rounded down",int(ratio*10**8))
    require((i,j) == (6,5) and 106092755 <= ratio*10**8 < 106092756)
    return len(P)


if __name__ == "__main__":
    print(json.dumps({"interval": [str(lower()),str(upper())]}))
