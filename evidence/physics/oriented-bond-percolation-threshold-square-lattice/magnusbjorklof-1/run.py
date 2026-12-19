# SPDX-License-Identifier: Apache-2.0
# Modified from rongou #295318 (2e6a82e458782344b4c1b4d71ecb901469123b72).
# New kernels, corner corrections, threshold and variable-depth verification.
"""A four-step sign certificate for oriented bonds on the square lattice.

The two-level channel, kernel form, cone and starting parameters are from
TheMemeticist (#273163) and Ajaypal260 (#286076) in lefttosolve2/open-math-agents,
Apache 2.0. The proof, modifications and arithmetic scales are in README.md.
"""

import base64
import json
import struct
import sys
import zlib
from fractions import Fraction
from functools import cache

P = Fraction("0.64985")
DEPTH, LEFT, RIGHT = 4, 6, 1
RD, D = 1 << 28, 1 << 48
S = RD * D
H = P.denominator**2
B, M = H**2, H**5
R = (103869650, 126196919, 128546493, 133056203, 134440867, 134246035, 134217728)
W = (RD, 140227421, 397391537, 648742691, 908977685, 1179441019, 1447634723)
TAIL = (165852850683904, 9390874689536, 568328192)
J = [
    -903872512,
    -89156222976,
    886477684736,
    6798726660096,
    8537663078400,
    -969442066432,
    -8393759653888,
    -5657311838208,
    -1053076488192,
    -57424216064,
    -11212423168,
]
CORE = [
    [
        [0, 0, 0, 0, 0, 0],
        [0, 184176337354444, 7562356620054, 1133567990941, 316232695808, 0],
        [0, 7562356620054, 184188051200576, 910227883434, 156704440320, 95320801280],
        [0, 1133567990941, 910227883434, 170624363464303, 10200849317888, 19150143488],
        [0, 316232695808, 156704440320, 10200849317888, 165381839781888, 9435667759104],
        [0, 0, 95320801280, 19150143488, 9435667759104, 165761740963840],
    ],
    [
        [78316739943742, 333791606775, 15377, 2815, 0, 0],
        [333791606775, 166429727428488, 8113361422779, 3009936420916, 44215304192, 0],
        [15377, 8113361422779, 163619252465528, 8291089277849, 796004450304, 205111951360],
        [2815, 3009936420916, 8291089277849, 165630717796981, 9037631455232, -15146680320],
        [0, 44215304192, 796004450304, 9037631455232, 166318499168256, 9468630794240],
        [0, 0, 205111951360, -15146680320, 9468630794240, 165823922569216],
    ],
    [
        [196702914941307, 15407747480578, 477480195269, 174802579090, 0, 0],
        [15407747480578, 144320932768270, 2211860200977, 686636873705, 32926334976, 0],
        [477480195269, 2211860200977, 165357976331218, 7958366660466, 44550848512, 1483735040],
        [174802579090, 686636873705, 7958366660466, 166369025252440, 9413961187328, -92274688],
        [0, 32926334976, 44550848512, 9413961187328, 166225137106944, 9403681996800],
        [0, 0, 1483735040, -92274688, 9403681996800, 165828638015488],
    ],
    [
        [209895442668431, 15547416597588, 1645987548014, 96620244677, 0, 0],
        [15547416597588, 141397335425917, 5348528263521, 797969865963, 74811703296, 0],
        [1645987548014, 5348528263521, 158758344019896, 11202399412531, -21795700736, 1350565888],
        [96620244677, 797969865963, 11202399412531, 164138314578365, 9472959315968, 11946426368],
        [0, 74811703296, -21795700736, 9472959315968, 166336945717248, 9402503397376],
        [0, 0, 1350565888, 11946426368, 9402503397376, 165832783036416],
    ],
    [
        [44318275381985, 48071641205, 26361782270, 9650884594, 0, 0],
        [48071641205, 171091148641716, 8414731437857, 3085066216041, 4996464640, 0],
        [26361782270, 8414731437857, 165245049094661, 6944946222397, 1691460042752, 232783872],
        [9650884594, 3085066216041, 6944946222397, 166319166316739, 8774831046656, 208192667648],
        [0, 4996464640, 1691460042752, 8774831046656, 166081458077696, 9474874015744],
        [0, 0, 232783872, 208192667648, 9474874015744, 165756963651584],
    ],
    [
        [107531367782940, 2752143752484, 283318108303, 2815, 0, 0],
        [2752143752484, 157165684408829, 14297697755043, 2512994907523, 32800505856, 0],
        [283318108303, 14297697755043, 147499250635980, 15047742954071, 983396515840, 27891073024],
        [2815, 2512994907523, 15047742954071, 162692682766108, 8996088971264, 57140051968],
        [0, 32800505856, 983396515840, 8996088971264, 166442635886592, 9481949806592],
        [0, 0, 27891073024, 57140051968, 9481949806592, 165746104598528],
    ],
    [
        [200661436448760, 13728255753189, 2431594301194, 55843587247, 0, 0],
        [13728255753189, 144003041954062, 4600962608547, 1345337289860, 41526755328, 0],
        [2431594301194, 4600962608547, 157936963894115, 11458871196076, 150940418048, 4991221760],
        [55843587247, 1345337289860, 11458871196076, 163697664027711, 9702044860416, 19604176896],
        [0, 41526755328, 150940418048, 9702044860416, 166078356389888, 9441928806400],
        [0, 0, 4991221760, 19604176896, 9441928806400, 165797800443904],
    ],
    [
        [211233791943753, 14180396519982, 3773167114401, 2815, 0, 0],
        [14180396519982, 142104137089749, 7455231592004, 1561019864953, 9907994624, 0],
        [3773167114401, 7455231592004, 153583218136070, 13952396285009, 2420113408, 1485832192],
        [2815, 1561019864953, 13952396285009, 161902238244148, 10045834133504, 200278016],
        [0, 9907994624, 2420113408, 10045834133504, 166016908787712, 9437430415360],
        [0, 0, 1485832192, 200278016, 9437430415360, 165802667933696],
    ],
]


def check(condition, location):
    if not condition:
        raise ArithmeticError(location)


def w(i):
    return W[i] if i < 7 else RD * i - 162978213


def kernel(e, i, j):
    if min(i, j) < 0:
        return 0
    if max(i, j) < 6:
        return CORE[e][i][j]
    d = abs(i - j)
    return TAIL[d] if d < 3 else 0


def entry(e, i, j):
    """S times the operator I - L K_e."""
    a, b = R[min(i, 6)], R[min(i + 1, 6)]
    return (
        S * (i == j)
        - (a + b) * kernel(e, i, j)
        + a * kernel(e, i - 1, j)
        + b * kernel(e, i + 1, j)
    )


@cache
def stencil(e, i):
    return tuple((j, v) for j in range(max(0, i - 6), i + 7) if (v := entry(e, i, j)))


def extend(row, e):
    """Multiply a finite row on the right by S A_e, without truncation."""
    n = len(row)
    result = [0] * max(n + 3, 9)
    for i, a in enumerate(row):
        if a:
            for j, b in stencil(e, i):
                result[j] += a * b
    return result


def validate_operators():
    check(0 < P < 1 and min(R) > 0 and min(map(w, range(1, 8))) > 0, "parameters")
    check(not any(CORE[0][0]), "empty word")
    for e in range(8):
        k = CORE[e]
        check(k == [list(c) for c in zip(*k, strict=True)], "symmetric kernel")
        check(all(a >= 0 for a in k[0]), "boundary")
        # Check the two types of generator. Rays longer than 16 agree here.
        for t in range(17):
            v = [int(t == 0)] + [w(j) if j <= t else 0 for j in range(1, 17)]
            y = [sum(a * v[j] for j, a in stencil(e, i)) for i in range(11)]
            check(min(y) >= 0, ("cone", e, t))
            for i in range(1, 10):
                check(y[i] * w(i + 1) >= y[i + 1] * w(i), ("ratios", e, t, i))
    c = {d: entry(0, 10, 10 + d) for d in range(-3, 4)}
    check(sum(c.values()) == S and min(c.values()) >= 0, "tail")
    for t, coeff in c.items():
        check(coeff == c[-t], "bulk symmetry")
        check(
            coeff * w(10 + t) * w(11)
            + RD**2 * sum(d * cv for d, cv in c.items() if d < t)
            >= 0,
            ("moving cut", t),
        )
    # The last column starts at o. Here it is simpler to propagate from
    # the left using 1^T A_e = 1^T - r_0 o^T K_e.
    loss = [0] * 6
    for h, e in enumerate((1, 2, 4)):
        loss = extend(loss, e)
        for j in range(6):
            loss[j] += S**h * R[0] * CORE[e][0][j]
    check(1000000 * loss[0] > 337855 * S**3 and loss[0] <= S**3, "singleton")
    print("Survival lower bound", Fraction(loss[0], S**3), file=sys.stderr)


def channel():
    """Integer tables for the two successive updates and the joint state."""
    n, d = P.numerator, P.denominator

    def child(pair, bit):
        off = (d - n) ** pair.bit_count() * d ** (2 - pair.bit_count())
        return H - off if bit else off

    def edges(pair, s):
        for t in (0, 1):
            for b in (0, 1):
                new = (t << 2) | ((s & 1) << 1) | b
                e = ((s & 3) << 1) | b
                mass = child(pair, t) * child(((s >> 2) << 1) | t, b)
                if mass:
                    yield new, e, mass

    U = [[list(edges(ab, s)) for s in range(8)] for ab in range(4)]
    check(all(sum(q for _, _, q in row) == B for table in U for row in table), "U")
    # Marginal by summing over three first-generation wet bits.
    pi = [[0] * 8 for _ in range(16)]
    for u in range(16):
        for t in range(8):
            q = 1
            for j in range(3):
                q *= child((u >> j) & 3, (t >> j) & 1)
            for b in range(4):
                pi[u][4 * (t & 1) + b] += (
                    q * child(t >> 1, b >> 1) * child(t & 3, b & 1)
                )
        check(sum(pi[u]) == M, "pi")
    for z in range(32):
        row = [0] * 8
        for s, moves in enumerate(U[z & 3]):
            for f, _, q in moves:
                row[f] += pi[z >> 1][s] * q
        check(row == [B * q for q in pi[z & 15]], ("overlap", z))
    return U, pi


def zeros(width, height=12):
    return [[0] * width for _ in range(height)]


def accumulate(out, matrix, multiplier):
    for a, b in zip(out, matrix, strict=True):
        for j, v in enumerate(b):
            if v:
                a[j] += multiplier * v


def corners(U, pi):
    """Compute the 64 initial rows of eight residuals. Scale M D B^2 S^2."""
    it = iter(struct.iter_unpack("<6q", zlib.decompress(base64.b85decode(DATA))))
    C = []
    for z in range(32):
        line = []
        for s in range(8):
            c = zeros(18, 18)
            for i, row in enumerate(c):
                for j in range(max(0, i - 5), min(18, i + 6)):
                    row[j] = pi[z & 15][s] * J[5 + j - i]
                if i < 6:
                    for j, g in enumerate(next(it)):
                        row[j] += M * g
            line.append(c)
        C.append(line)
    check(next(it, None) is None, "length of witness")
    check(not any(C[0][0][0]) and not any(r[0] for r in C[0][0]), "endpoints")
    check(not any(any(r) for m in C[0][1:] for r in m), "vacuum states")
    for z in range(32):
        a = z >> 2

        def left(m, letter=a):
            # First twelve rows of S A_letter^T m.
            out = zeros(len(m[0]))
            for i, row in enumerate(m):
                for j, coef in stencil(letter, i):
                    if j < 12:
                        for k, v in enumerate(row):
                            if v:
                                out[j][k] += coef * v
            return out

        delta = [zeros(18, 6) for _ in range(8)]
        for s, moves in enumerate(U[z & 3]):
            for f, e, q in moves:
                mass = pi[z >> 1][s] * q
                for i, row in enumerate(delta[f]):
                    for j in range(6):
                        row[j] += mass * (CORE[e][i][j] - CORE[(z >> 1) & 7][i][j])
        mid = [left(m) for m in delta]
        for s, m in enumerate(mid):
            accumulate(m, C[z][s][:12], -S * B)
        for bit in (0, 1):
            u = 2 * z + bit
            line = []
            for c in C[u & 31]:
                line.append([[v * B**2 * S for v in row[:12]] for row in left(c)])
            for s, moves in enumerate(U[u & 3]):
                for f, e, q in moves:
                    accumulate(line[f], [extend(r, e)[:12] for r in mid[s]], q)
            yield u, line


def grow(word, line, depth, U):
    """Keep the hidden states together until all forward steps are made."""
    if not depth:
        yield word, line
        return
    n = len(line[0][0]) + 3
    parts = {
        (s, b): [extend(r, 2 * (s & 3) + b) for r in m]
        for s, m in enumerate(line)
        if any(map(any, m))
        for b in (0, 1)
    }
    for bit in (0, 1):
        u = word * 2 + bit
        out = [zeros(n) for _ in range(8)]
        for s, moves in enumerate(U[u & 3]):
            for t, e, q in moves:
                if (s, e & 1) in parts:
                    accumulate(out[t], parts[s, e & 1], q)
        yield from grow(u, out, depth - 1, U)


def left_ok(v, ab, remaining):
    if v[0] >= 0:
        run = 0
        for i in range(1, len(v)):
            run += w(i) * v[i]
            if run < 0:
                break
        else:
            return True
    return remaining > 0 and all(
        left_ok(extend(v, e), e >> 1, remaining - 1) for e in (ab, ab + 4)
    )


def all_rays(m, ab):
    # Columns are indexed by the endpoint of the right cone generator.
    if not left_ok([row[0] for row in m], ab, LEFT):
        return False
    v = [0] * 12
    for j in range(1, len(m[0])):
        weight = w(j)
        for i, row in enumerate(m):
            v[i] += row[j] * weight
        if not left_ok(v, ab, LEFT):
            return False
    return True


def right_ok(m, ab, cd, remaining):
    if all_rays(m, ab):
        return True
    return remaining > 0 and all(
        right_ok([extend(row, e) for row in m], ab, e & 3, remaining - 1)
        for e in (2 * cd, 2 * cd + 1)
    )


def main():
    validate_operators()
    U, pi = channel()
    # A branch that already passes needs no subsequent extension.
    bins = [0] * (DEPTH + 1)

    def visit(prefix, word, line, k):
        for state, m in enumerate(line):
            if not right_ok(m, prefix >> 4, state & 3, RIGHT):
                check(k < DEPTH, ("sign", word, state))
                for u, child in grow(word, line, 1, U):
                    visit(prefix, u, child, k + 1)
                return
        bins[k] += 1

    for prefix, initial in corners(U, pi):
        visit(prefix, prefix, initial, 0)
        if prefix % 8 == 7:
            print("through", prefix, bins, file=sys.stderr, flush=True)
    check(sum(n << (DEPTH - j) for j, n in enumerate(bins)) == 64 << DEPTH, "coverage")
    print(json.dumps({"interval": ["0", str(P)]}))


# Signed little-endian int64, in order z, state, row, column.
DATA = (
    b'c-ri}c{JAVyD$DwGKI?2s3;o96h#9{MWqa(L6MLqA({syQf8G%W|g5q#z@FmX3}UTDI}5x;`zN_*Jtg0K6|aR&hN'
    b'X<I%n;@&i?r4@_wHCeGk`t&DV9`4~wOh*~Y@(q^&XB1eK+^0JRi{=<|GY0fGj%I0;6{uKdMjvsiOtzmEd$*?;h__'
    b'Vb$Ac&<@sA^2~91`}(4<GD4ef!eoricv?3%5SONoJZ~dp?yuL5<Ry@_7F69TKZSJ70>>HUu*wE`#A+7f6eo9AAPQ'
    b'6RsGlZqg4barMCTt_N}U{fBydY`{(bUzkmMz`TOVZzxCg$AHBT#49u#_*m#ezOBQpzQ>o-&vCanwyfR@v=R0~JaX'
    b'bU>%uoM>_F;Dvdi5DQrd%sQ$DFY%I9@x&K4jXf_spsJ#5@m}aL?~%U`S{r0DFbTnXhk{_J&E~a?;Fmn9!6<%1l4)'
    b'%{P7wGtY^GzAOIx%|6+B{gF~O^DN-lxN?Yr{XbT9GUgWh$Gqe9n1``#2lw#b+W(XZyf%)311fqxFssD6&hEsx!IO'
    b'Iz1Ag1xxQhL^_USbNvj6P*|GB@2r1_)3??+{Mdj2Gti|t^kU)c7O{U7Yk|K5M^t`nO69UoG|repu$hs8Q}ws6Z5@'
    b'U6e!tsF*<xaC*G$}(`pipiDBn9sSM?BfSP`EG6tM*EE2V)NH9m`e)1b?YvJzx~qkg&)ywrPSqb%yWHq=dAAx>?)1'
    b'?2>hx9n@$g9+Q+&te6yQ*-c=S7yA<tj3SEa>G2|KI9r@cnbeIZQykwp)cHdcy4lL42{LtUV&lz_BHLtP*@!nk4Bx'
    b'<kXsCpc7=b@Oc)D#9@Tbeu-pN~KIEEe$X<8cs=|NiIWEU_8$+Qlt-;$OkfldkJl77UDYeCeUiAVPY#yonq$;1<KV'
    b'p|;HD_HVAm!~N`$s+oy#mK<#f>SYA#sQ}5AgOIn8E5nvBUnmTwE^lR?=eXBL2|^CG%M_u#)B5iZ2N=@iY#h9ykM%'
    b'`wubIw#{#5m0qY49i6Z`mcn9rM=B%flPQQmQBkk?_)>XtPzF#UXaV*%u~hu@hl21?dlZ=J=oyE&_SF8ViC5&Z!Cd'
    b'OD5l8DQXO#PYeF3=C8^n*(=SE?2w~uq|Lk0XQT|ZG!>cbL@TUihW<)w@v`-yZ+tI2KZnnE=>pHbY^9`j{Q&g=jzR'
    b'0#AoedL+pR}i^a-wRHNvG)uder1F)N;ztQKxZr}gG5A(O^{gyEq2I`J1@l;?4PqpLtfimXVX2NR=X$FR$TYCj`|F'
    b'hf58ts>fos+C!2rqv30zt%G1V7Kt4rE}-m$s`UA1*EX(!szqv%Xirum7{I9g+-O{<~^lDD0uD)24bc&>+6?93+Un'
    b'bd)+j1BIhqexQB+vZE`(PYFVAAD?32;;T`Kyv+Bi(k9~2u(9{gnS(!EtnK^J{y6`={diux{Z{812FmLXUFKonx7+'
    b'GJG2iDaM|!|lNiv#bkF`&}bq4F<2r==;_t!%6h*4UsEU3SKYxlS_7t3IuFBnY2{PaV9m+ymo@oH>a%|OGgQt=ZR7'
    b'%<7{5&AI=W=R2_%}>7($-EaacG(5<7Mp3;J)40cb{ejHm`_TQEb!z%wx}8WYm%VXoWa1ew+$5o7|6TF$`pu`8NZU'
    b'_3j;Te?kY$8Z8OKrOw8Mb_spyb4D_$7oukb_%UGK*$SbD|@nhnU8#jEU@ZQbYnw6Np$IUCH7{_OyuL$J%nVV^qza'
    b'iIC$Bkg&xAY#SU|vtmdj`?2;jP9~yf;?TlYsFGxCM;yyfB-C_W$JcGat}y%cNwob6h)DRX8#q6l_#J8pV7b`E<qj'
    b'mCWY}`nivRx26pjE~4Ftf503-p#_?cqnUQ=;+kzmnP-m={@(Z^uI-#IB$xdan;7iZV3Lh4_VvRX6C=Rd(!4S3|Hp'
    b'uIp<@i($su5kdHe|3;0svO5&4_=`&OYc-e0J2h6u#d@R#i%1CJeav4;FL8!Z<{yWQ1n5&*kD?4E~(tiF`rhVf;J8'
    b'u;+}yp2ILZ|VFsk$_91{fRD`GyKv4)8n+HNxs-yAl%8exUUbiv!_`KH3Eve=MnvQK9rwo!%S$~`p!kippQ41YdbO'
    b'TrA<-4iuEU-w|j?vyf!JU0*tAYG9W$unDqe@xaZ@k1Uq1vW}_+Q$D>**33ztOu{6wE&E>QY^wCM(Gm%@sN1jcszS'
    b'yTDJhSFP4@Y}nXaF529N~r@T0AX><ld3~qivWV>+u6#(A$i2Y$MRah9RSMLd<&)QqHM>&LoyRwE!IZDsmclR2LEU'
    b'0-`w<JdX!`Y<k393uw*h8U(-OWLgc_m)&=)nhfHz7S0#3Klk5EoPvFPm3Gk<&(>U)Fkje9rVMfbk=o~Hn-(+h*X5'
    b'J*Js3FqgwanJ61=w;ZpM3iT5Gk?-)~1_CoRzF<*F6J%=4KGk%tk`tq@sB`*Xf-t}XVt!FyE_o_F}q`UXF3X4dFoe'
    b'+G8Hx^98E@^9hG$3OsQ3QeZ~kG#<eSRVVbT2J9;243;Dj6jDqLl3S1Zw)1SrWDOC&x(aY(Y2Y4ZrBF<O`Gufk9eL'
    b'ItV2jQ_!9QRqb}kB=<uVl)kdthR@%Rv=*`aRINGZ@#TWzLSmsJm_iCpopq=$^?S6i!dI$JS+*N8L>^`#tQR^8*+g'
    b'AIXaAy#*I{(k2b<F1zA{~7&|FwDSR=jT(pfdc88CWj*q=7Evc<I|YuNk=gkzF?sm?L#1tCQr82@mL~w=_C%6Ei`V'
    b'rnPb|3~cIG@leFNg=8MXo-v<t@)ss39&*`JjDehIxHtiew7H9|z#j!WhCJc-6d!*MdUh4lcn$nV8QO<}|CGlCe+R'
    b'wrJycUbfBG3Z3*jf<TYRtx^mg4#$s6{VRpj}-*yoW}1&B+QTf@wJyw@0+X@Ys)eJZO9|Cj%5sub{RH#EkN_J@?61'
    b'V@>9U+s3~Kz`sv(9x&!kwuujrW*6!6~Ur?dm%GPl(H9rHD?Mz2e}7EAXmSR3ygsL-2Phh4EfdFZ)MQGVM&1-`uDG'
    b'rAb)!D__v27nCId6H{H;eC(KXwqC?q({B@wCN31=6Wl@s-HlY2RjS_pI(Cos>d-45I-PYr92xE_l3t%0iL;e_!z5'
    b'VCjTNp>YQj7z1rmn0BHNbArZhMIS!ew7o5r5S_Bzykfp!>Rfl0R!RUEY$Mj}R&cocOG|iR4$d(0f27mpU$c29XuK'
    b'vd_SHE8FhMO=1QNT>DcDen9P|Kl9N4oU6kjB+u^|T(M%>tuNbQfqhjpbKZX*{%la=UD(g5h8OmOQ3^aXo1kYEtqx'
    b'k^{SqNAMF_GHlSOuRO#gG+^zwEy&v#|g0&ajF2Ky#qKQDTD%7Z?{x7uhzUmWrIw#b)(@%P2EA+HX)jnl-u7M3Ref'
    b'ZTDIzU<%(243u(<q!IqKU=&FevWnDrYZ0@N}qj`#eV(DO;ZFyPhToC03P2>;JgC7?srse#d8<8xik2%S7Dnf@N(w'
    b'eTmihdqBcSrdfe;RDb{}I=NlS4;HxVm`WNx}$3@eVftQvp4oSf5d{Mq@%zGu0-N8U`{tVYde9`QkRkQ=~o28ivpl'
    b'exC_l+3;P0kOyJIwQi%_0*a7~eFAtOXvD!p;Sd95mKn3OYHl|1Uda>#fswph#>tH8^^}&$6B<oX5aD(>`)N!F)6h'
    b'?u1?OlCuTrE_T)THk#K0$;wbA=!wVkJ^>GwoIi|+E(C1W05)kpAp7^l{ZSLhuckzY9~gg$jtj}XgKqW|uZX)50W`'
    b'CxZ`eX|h<}Uc0?_NR-9PNGKYD!mZ(wH>vWF=y=9;nxVwk17aT3UZHKF8o5D4@K_Z>&z-DbAnBk&pbtKtQahat+`&'
    b'(Y5Ffpam&S4+9D5el^T-b^9L-GM0_>mgWu4Qn(o&*82f5$w};x0|h?v-ZH|GSJ0dr*|z2Vdvf0lLEonI61Nr_;yp'
    b'X;lsQHQ$?jQUS8h8M}RG+f%`FDhjKtQ@Y6M0;3L`v4f18;`<RHHHF$rtLJQ)J6{2+nX+-ve8b@V{`{`O|<Ncia*H'
    b'1~#a@*a<_qG{*UCs=AI=N;U5X@<)WCQ%XR9$ZXxvZ2CsDSqO)&-E9_qW*^4F+A?`dJ!wm-WnxGeO5&`$8_m9zL*F'
    b'Zad~-|10Ae$*qGqqUc9x%c(egA6c|wFYNA@Ubp!1{&gk2MIfB0V1Ke_rrl7IBfGxJBpUGU_`l@jYr!jSppS%kn-*'
    b'ZBybOiNUU3lJ40XY-@>p~Xa<;+C;xNWjNt&DvyxaEMe8Re)eEN%igf|>EL4TZUj7g8>FA#Wy&ufGS;P$dyg5{z~5'
    b'BL2=KYdpDr^FbT5?(YH2#w)gW(N5wcD3^Z5F+cJznKK*tbEdc>VMvj)IjgOTt@a`T%~{w_}{lkgbVa^QBH!B;u@B'
    b'<d1&wP+xQRoXPVQx@312+4!oa+b<XNY3Ibsoc1GX%igkQxMmT^iX|!$}=%>TRy#;cp%l~^ep!$S?CNRMC^PGg&=R'
    b'X4={#bS8$wvT_Ey@OfkGi>PPcRSH!was0eiY&+E(U%k%!v2}Sot~<WX#qSkAnDM9SAkp3Mjs_c{)B{KPE)>mvx+G'
    b'71?2BGMos=>YYq39mgQn_F<Jd1iyt%Z5!4zBxaure1H8}w+;Qoo79@4qqJ>~`QVfJdLJ$!emx^^Q~~%@TO4o+8*4'
    b'9XPkbDroRGq1CMIxtWZxm^^Vp}CpeTA~ZTX3PFLb`qh<-UQYeKBDN8Xy~24g>;HujR-JexBN`?0{~Pw!sLXU}Rsj'
    b'Pr7pKdrO>$tr2gPfU65^F{CzYsU=0UmohJ&wvlP{kFvS`@WuUC4Dqi^dR9aF)kV3bIVkdK0B!P6=nfDU?7*;t;y>'
    b'n{Uv#Re6j=L^g3;N-HZU(bIxl6i-8WE7dJz{?4Gl$8gk;=)iv`mkG<ASrMs8`eR5|SLmr<fY%oJSZB}Xd80rYV*!'
    b'&s<Vr-wBRl<Ndf2zwrFzpkbM}2H(U@`ZmS||v)+xLo~2fBKX!~+lIL5s4mz75e4La@iU*Iw1V4g2%nx~MSdr!S`#'
    b'0fF7`b1l&RQi|yTEP!vy{e@u6F)INfd_T+3J--5RI@U9?0|K&RCcsbnK6A-65RACj%%6B)Rn;mB^%QzsY(CJP(n5'
    b'zj*r!+PtA&Bj!#C`A0Dl7^i-KdAf1cl1YLNnY8vH#F`m?Fyqz~wLf}JJt={Ex{m^rK+)A%OAFm~ZRI399p)$Wf}h'
    b'moy5>o63-j~uRh7|;0O_lv-1%F~wVz^~b|MQhN}eeay9&|lxIPHdaWJWu<w;|=6SaBDT`FORzm5l&;DUg`D<_Mew'
    b'SH9zd`qbau!gTH1L8g&xCmsgYis_bapKz@{u+#~cG)i5I->k=4ODvEwyb#MOwxvv!&Npzt#WneqnA6lzOa(W{>_Z'
    b'~h^;ImH#?A)sG95B=OE76Z`j6Z8OGjQJVZT{n#j+Ld_bI&ph%j61E#=xKTE_b4T=i*c4=r1RB>xTEtz{yLOxj?}5'
    b'-~L+kfPr70iw~mXEL$T(@Ye-Py$tNvm8(v3;YSrT%;dVv^!w`CzRTm84u=;d?}LHX<#)^93HHdrwbLPoR$n{j4F3'
    b'83aC-;%aa)D(wj~S{k##%;&+KDEdO7H8woAZH$obpXlR6>yOX~jo0lynOzvy1iz_0N}2j)R9G%le;!-+`0H|YQ3q'
    b'X!^UR)goP^}yqt_~ltx-^ptazW~4cdVX?~p4>G40Px$s>48)kv%wj%&2u;y!LN2)BmF!0{PCE)Is>Ome$jwFczi`'
    b'P0{zPQ#M;e-ow=okZ-5z~xzXdN4)b|vW_0E`w9giD0$v(E`uboT4vEz{{!F`_zo#{Wuj<MK`(T&|bG5|+Z-?#tmE'
    b'e!K8h)$8I7PMMr;1?DWiRT00%;x<;sd{qOSfGJIq&FaPyo8#x;f`7_(x43Ck60O;K~CKv=z~2InXak748k7<8KO;'
    b'q0o1yZfnJ&|Mz}p3ox$>b|dQmr;IFD2VAhmGX?A8D_$@RC~FzE7N3_j`JFw${PSH~X#5AnV{NaWgG1q4n7My4;;|'
    b'13UXZ@6)I!*UrT=TP{z=I9B%hTCq-6Flhywl<iZ>)epNR;2oI}66WnxG_pS123d<eam?r`M@>|mei^`{y5ndid|$'
    b'X&xH9u!aR@zq$5b?$cXD#gCF`X1DUzdwCR$aziZhiOe3u(L`P?uNr}t^7R(alpt0b@I>C9qw9zK30u;zY26A>9(y'
    b'3d^>x-AlY}Gsm_*|SLd%?*j{$jPWff{{N{ZbZH(8G?)eMfZ+cgQ;aI+kju5Xb_w?kR4n}aa<V|qe$O!&t9m(UNw='
    b'&-jNMXH;4R2bbKdv?2<X^<>>#S5|CJ?pb_C+(;jp>1Z>KK?SuEVE+cvG|G?{9yL%eFpno9~8sWX8NnWF`<G!=J!n'
    b';8;trA0}ejWIyotcxG+n;)k%WHmgMoA<ifu!RwL_`Lkmn6!a6cze<$<Z|yC7j?4r-Nj#0|?S&nbAms%9{<D1w*$w'
    b'w<AFla({^H7r5c#Li&MA14UB=g+h4rQIxl&w6hjUK<-{Z<kv&7GGF$0&)QF9Do1bfAX2q{PA^Oa&1OR%q}*Y?9)V'
    b'R2t>AUaxlU26*mgP((`tDH8W-Tl~F#2w`ihd;x5mmIiL1bgv`w?Z=PBA=t<lp!bdOO=lxP?B=_@zz1+dA=%#_)h3'
    b'6?t#rP+<G%SMKLe4heoQ9=U+Os9T2Ddao^S9H3Nr#cFY4TJgZ#|{z+;H%td>@6M<_$=Z7xucme%z<9R?h78r7A&K'
    b'uy(YjTPMo*(Kd=x~y~`|%_A?r}$O7{-}l{Q~JJR&nbif6&p<D5X-e-&C)Jfer_I{mnc6Cvo^U8;@=KCqDl_{^T47'
    b'bie<DkAL}3PrPu~KUnx5e_nI@DSv!A!Ow^6Z2Py%{=o|4PaPMJ;$Q?<P4~LQ->|bHebzv3Zhlh!0&;eJRHPKy2Sr'
    b'DhP#oZBwkiaD(8zH`IJ&<y(#sI1-Z(gL6>>6jo5)Y-%^xD4<I#Tm$NC_|w??fb)u52ORxjL5_P^?3C+L^PJ0>r{*'
    b'QG^kFJPQ|$D9{J|1?JEo`Zg_-X}R9`Y`TbeG>eF(c3>HAy*w=gtnl)_sSPZG%w>_5>QM61@?Wg1Ij!MXHp)%@UM8'
    b'|(1T5sXQ&+u(ZqY)TsyPz{Fu9d;)n+gVk!S{Cti#ER=@YH<c}Xsov{b;Kk*Z*a^Ppyvaa}|WBGUG<?y2utYS8jpL'
    b'?nXVO*Bo(6n83u)|L-2!n(8=30ya>2cfY=a~1x2B(vR_iJ`(pu<^yo8(~UaYs!%2#0vX>}#Q@KZtlE`veZfBuoE?'
    b'h<B}=m8}4MYuw8H1Mg2<F!BO;ciV2d9s3mOGW!G8<vTIP8vf_x9ARJRA$gx3glE`aM2_yj^KtPPLg;7V!&)uqpID'
    b'7Hs5@5XJ$WkJxqo#v>0@Je)q8+toq9>oTcZ0zCZPWfi(-&=W33E0LH>Sz<udiB%*L#LpO6XvB44FP4~|LHFB56tr'
    b'|FRbwwbNkTtji7mYb_Q5m4?O;*iy2o(ErajsjY*QCa}MAly@E9PIRMyV;aS8lSxFI^x-1`laWf0N_`r_$f@Fi&bI'
    b'?LtiR>CE53n*T_dv{8xMQCFo|wq3qA_3!+2JUQ;~4(t+v;TqOb~{GI;e=1EX}$z>P)`*6s_^kscOXW3sgr(qr<VJ'
    b'#>BUY}O&<v?+smzS>nrnpF*Cgp9pQ|)P;Q%5cSLtb6Kf1=g}rUQ}FJMvC2_z7G&t{QQ~)O@Gu*w@ud?e)nWbgqWm'
    b'%G!B0SO5hg+wRWhMf}FTI-3o8vo9I4#j|(*%xl1tUtsoY%<~gp`9cut41F~nJJ7|TlMMv_#`NMBm?;0tTU58=X?Q'
    b'A{>QtK6?gc-{t6X~v|GJqwTLyG$(BrKPx)GS$C_#j**Rr1YXT#E$z|VmxWjw%xU+FFK3(mjuSp~RxP*@uHPV$SSx'
    b'ZBOK{4lKFq=i2U-~XxqJ{5FwUf%`b1eWCCTa>S^exziAcF}Jf+_y3x+)%kB6a%}?cq1R`PR>5moe2ACiPqa3;>T0'
    b'ZD9(E*ZB{lCyHTuXdhkcD=1<E5zYF+!TtNG6$q{l`pSMRpnYpLsL+3&6ScgpVgWU0c!L#`d;={uV+OXTEHa{YId+'
    b'qH?d>`?~WhU&rr?$-j!0#s82r1y@_V}mYfrrMhrxn<@4W?_6{$cffy|N#8b^0Rj3O<YqFMWi0q<>jQe4{Z>CK*sm'
    b'Mw$3(N!Id9Shw%Kg>UejvLzK}E=xx8qB-E#Wh|=K$kcTuI$f+W7I=plplxuM)g1;;kE(n7gW%_!NOy(*>+<0m`E%'
    b'a(a~4p(<kqEJ#2dBOgdTz4eRl7LJ(#!ol?Cr1AA2p`mr;Gq`S~fB_h#$kd(4mz=sCP-9^m+ZTm%^Z+^$MToUAKHx'
    b'*7S!i%J_0W8K5M>I3n9bA@~%{1x51ygSaqUY$SnEBf=iXXA!=_ATpAZs5PuYnI5N{jr7Ji$JGNZn{4Be4&9a5Aa~'
    b'0x~v%Q&66$Ihz($$79@Ekb5DN`@UA=Mvm5ZI)LBpK<QHfsdeHIxIRtu4Iy@+&!8F)7!FMo)AvBXEk0$fd`f@`-2f'
    b'3f}C@w6q+Lip4BQCE?5#Nhwo^ulnx2*0W58~*OGxsb*0fVga(>Ty;VqrDKZ=E*h&PCp9$+f-}t4Mw%JwqO`Zlm^N'
    b'`2D+Q-M@+U4~%D1JpBBu*ULaR^^KpKFuy2~oMOb;!s-Xq!M6q@W`bxhHJ(MMfTFl>?8E+CFSp%@iE?G0b|gPxQe+'
    b'kI#J~6UO_FaDw5Z--%>)IaAN5I(-0?hv+krkm!W%H2>OE%fA-(m2M~j|44mNn*XF7J5RaC8E5L$hFkqY98Z554Lk'
    b'Sikd7rCInYxSLCz^_G${O~9<fjj57hM?f#l!-(P2y;R9nV2)sZ;S2-fw6XNoZt+7FFBuINey|KU*)ApI0=_DHdrt'
    b')cM4B6<a(H3q7dRX&3^7Tu&$fgqSDx(^+of7;pb~l@H4oMy!`imV<0?uMDRZ3)`4LWRg9BlrTGU8@st0x0R-)b`#'
    b'PH-XxBSkr8rV<Xi5j-*QxI3H$x7Iztk$jII`OXXg}I**R2PFwpR2~{YEa|TZ(UNbbVI=*qAz7b}}>H8OQ62E;G*>'
    b'pJ!?y9v#o(-~k^?rfj^0c7ln9RM+?M*V=I};5T-^oPd4p9^U^1@f8K*V<}+R+wOcN*x!xkW0qt56EWszVGqn(spg'
    b'FQtjis}KFHlCYGPdQx0Q!e6|he2-yf;IE#RZ@P2l09M+6J+7g`=~2Okt^wjW3Tg*Ngzl&5hryG!*u(wl9u(M|p*v'
    b'=Ptbs{VWt{dpzDIba^f8@DL~FP9e#isL<<=9P6McZ2K5?g_R_qq>3@`fm;b4u6~POnPl@2E{klrj#WmLSM)&SacZ'
    b'jJd#I!G2-15n#-{6w%uD1#$ZkPxQFoL?WZAub%w2w?13Eczr4;I`*f%EoFC?|>>Ww@wvfkLC{Mfaq{I~jDx0bf^u'
    b'XbcPPbJ<J<zkAu2d(~G0uKI2>RGq_+sp1tK*?M%2x&L@`gf4mbl~y{xv_QKR|hfH^&?B-i{ekm$3dXdo7}|Za*a<'
    b'DaiTmPb1HPkDygvEtv1QvW5Zh*OP?~8E7|Cj{h9Zi%04+o+qwzq`IcAL-JJ5)nm3Y9B}!_Dv$xYTsv<z3Q!at7Hg'
    b'hj2FzTtK@)Ka6`@30H@`QF^6ndZljl;NGBDQ=iI}*IkK?dkJkkb2kgucH?e>A6ytN#hF&~lH{12%9$2o5~5IgWbK'
    b'?xi5A}F#NiuTZuPA2Su>nZ`tkT>7O!x3g?Yb=@h3J7k09pZ=ekJbiXg8f{k)A%0!xqnVD#y(8d58Ft2_S1)wAg8K'
    b'c-rNg1a~ODbjOsPJ0(pV2a}q}L!GH35&p)Gh+Hr@8h{tlIc~PBa^K!o@G_H1i9M-o&T$b{!b2~OaApV=TF>wRa;b'
    b'zmJ>P}|kc5sa>LtJ&dolFVjz0&E~C}U+w#8s2M@#NI64u0efPIQ=Kf9H99--z|TmND&syo#TaV2b%HHgo)r^(CYW'
    b'li|Jn&e~A~*hIL4?%88rZqWhIPjg;Y%!1so8I(kM2iyL=j?M(iV>md#9*9pZS`I>-o~X3|c$<}7r4M_8i|3CZ=xw'
    b'w}y^`uKaz(EKFTS^jZUe4*+t-2lii|D|2i~$QlgXYx=D8<?^uRkGJM5#zwAJ(Re5HM?0qsrZu|DAW=F;d%#D{ji_'
    b'n^=uxRpAP;F{5Y!~yZc)&3vLFz$|Tog^0u2Mws;_)O2$2*{78)y2;c7iN_vN`ua-63z;teTwPhv*@?P`S>otrx67'
    b'`;D>VOv+v<oZ0ZiR#`}i8z1y(ATKBb{LCz@}xsu%>z3cE4;NfTRJP)k@;P=`T@VVuK3aU#>yw)Xx^+s&j?niOZar'
    b'VMkr)j`=ci2C-W5eEoE`sddQ+@H1$1zj~Wu3f<^4^D5I+5RPHn3j<c+`3Ph3Yp(l)vjxee~CKTJOe`$z*4L_W#(h'
    b'h#8=wJZ|SsrbEF`@h_nG&NmHKp}~;LIt`5DD(SeI>Re|JY*h#STpzaubqd_cYlZOr!Rd|m;G<K0?zC^yryW|4@i&'
    b'`fzB+@tgP!_9W$391uWOegPr)@U7V*FneJWCl*tb~WPgtK{?f~f#JNfHtA@~+`EDb?@wy;HH1LXr3_$uO`g*$_e!'
    b'k^F^im(J8Z3ZW+0^fdRt^VLQ&NvNys=G7U+yr`a`Drv4a!w_Z$At1fccU%H{*IE&NBds+=3tUb3yx5J%v0Ji4xbm'
    b'q-+TCs*_iiN*oGsJKZO}z!B_LI3)8XWbxV@Tu6=5$Nb=czvTr{O^jj;N=V4squs5j?P?JyR9mYNzz1)(7c`0TVEd'
    b't(pM3d7fUv8{&6LP9!+Vjl_1RPm^BMb9Y|Kz+0>k>7aISunWdhO>cj2m#bLj-zXy=!MF=ta$U{R_-nR`~2E&|8~@'
    b'9_53h#~-->nAaavg!TBcpG-u%)l;r-0=;dy!2J<0qhQuiilfVNkiRV`BjrW*_b*L4M=@C|i0CoxS(78#ZS%HV0W5'
    b'envC@bk=-#cG*LN}#F@Cze&zos?$&jl80@-$_mM)#o80}e%^$wi6b@L1}piI}M1E@E#8Mmt(3USHYRWp%qt-8vq0'
    b'R9w<);<b8S<-o7!8)o(xKMbN>0qB!PZt6V>l!%PkT1*_+uI2`3hOJjgx<+}Rb&CY=}YI1!0svT-`#+7QD!519$bN'
    b'3-Km`odB^WrEe(1zHTb>;_R_9BE2;ibU)3NQc&)k_PIX;kcbZ1=%;o<e4szaVdSVa|@@hrzNfgli6j#&)f37g#?*'
    b';7b*dqn#zj!*;Rm^lh-V8dP9Fd_3yJvM``3%g@dtv(l$W4u*4{8+0Ipsj|K{O*m9-mtj=laliQzo>dALq$U_J(NJ'
    b'XB!K=w`pFc{EP7TVkgAs-((hq!>(~mDbfL7eEZ;a2=myf%~J)u%f6I=nZf#y-Wvls*1Xw`*74_>>>RAWOmB)1=2!'
    b'm8=n+026Su{1tgJ<I9P$2HB^h4WJuBuotpmLn_MTdZ&-*8>rTDwyCUS#VA9V7l&S!k!I;2O~UR`@Yj;z!GQ}V-9&'
    b'GYC0frD!m<!7ItkxXBKyu@VH4)|N)of~8ke<+J+QbC7@gr<-kbzOE6^`DT?cNzJoPjQAC=;({_WQvoV4iBL`^29y'
    b'$^61xQxia}b{MozK1CJ>)lr|$lJy%aN9s7A~*#be}IpDQpEA-WoW5XlBSA^4|TXe2XPA(jR)YmM$8vM!aQ7VIWQ4'
    b'(1nz>gtnYjF&O-NgSqfa-3vr>o;x(TObzyqGUP;)>_X!-sj%uZsOOf66mE{z17FdqT{%%ak9QvX_hUVV`#vQT@BK'
    b'Jn63$J4~s*>XxN?(hFvRow9Oi$1(3+-PO=98(yRbVIMVT1(2Wf`3@aBVcGo7TZ1@P?Q~C?Z~yvhUZA%e-{T+f%<)'
    b'yUm;BiiVu6%bjGbo!`Qi9MEEsg8+_R`2a^I@OKnZ!BBi`q=@%@t_v)dGR*>=tucweLy&;~oqD4zQ$p0(8Ujzg}f6'
    b';C<?eC>Wd8;@+u^FdT6@?ps<P2gi(dCD8I6Ds5$6CIZwCx4<ZG=lQ)GxWcjVV)BkkCFeCBIrYPyiPfLDSl|jm4k9'
    b'O_J&Fcq;=V*^3pP9Oovich8$~Acl&#59QZm|^Xn$a5s#CuWM4LIcbEpaYnp>#JmPfDq9;KQI=lQ!CR2T`9p#~YHx'
    b'yNYj$Bl8NzdnW4J`x#mk4~6xrw}a_w?Tg=(P>(x5hX@;j1@;;BTw<kzE^|71NA<#IIdd0^a95znTm`#7|KF5%4tL'
    b'(^Vh*mUw+#DE6V=BgBD|?2eIo;KeCD{xk4#V0(@i`WZWP?g8*Wexe@L^H0t2qxz?K!*2;#5C0_#vhypneV0+);b|'
    b'4BYv)bXqIhz%xk?5ODx3;X`GLCjudCPcgU_em<Ngl%KXXrw=<tD7E!ElW$jT2v{{Kt&Femb6RjUoUFkkPUSOwta^'
    b'w=`0x4w0wU6$%AqIYE@uk7rR;|c%5&{TX3^;N}hy{o||yOv&8!}~#5??Nf>CUmT{gc60K3qa_5rnZ&=kGaJ>x3JE'
    b'ZBu6FSDSy*ZN#dioYvuz##$z)sVS>u5rg~v~$EAZfPQsdQZZHfyO?|Tz?h|YIG|S0U-|M`p0|c1iyfL2Y>1Pg8ox'
    b'S#XZL*JEc0O&U`5#zNg1Vonc}~u6m=1rG?F~Xb^Oo5Q_P{QAG~;p@#!)g%LHQ=jA*t;7H)aAiGKv>s-7gb4*5keq'
    b'sj9Lg6d<w_eUAB@n|4K?;+r+LCvomeXvfs9&&+!z7Ryy&M+kR4cSN1=m6s3KLH;$~)hPl!mb7ebMEuRFF>VLq2+J'
    b'?n&cMFehh2FLJ7UwGp<w7c<qh(>C~T7JvUUf*B>${VfgM^P#7XsMB5N8K0&m$ZL6wl(3w2m=h#PyY%HsolIjzqmI'
    b'?-&=Fb4fD`Ve!0?81Vv@04H73^<Mb7&#Wx^@sUDscn8wEHm$SHU_rXPa_LWBaCBbF=-0<w=p#mw7;s#R~*pa^5WN'
    b'!Ba{9FnjkQA-r~qdKp)}Piy^lXt;F|Xd;ztoRM_cp!D0an1ulEti*Qu_C>(qWgNprG;5g!l`i|-a*mvEOi*(-P(x'
    b'ntH)Vtc7>@fnJ{<>Ru4*OkYy*V9ntguOt{Kpl6nMW|r{n}Kj)2z(h$wA~-{*>bPW%E9r!F$h|HK={=@xRVrTpLqV'
    b'Bz&xTkVyX4gLXHvYx(7g|76n5$zSVFX=-g`G}%Utq(Li&aC6rbYyzPLKX`ux`t0i4dKHYXnEXxzP$YWW40mSW{>3'
    b'8Kdr&_%XL%g_RPMaC!b_;v&%cp?g3vNKQGUeLb7zT;ArSHU%#fHqv!O2oWol43_3)0y2AspV`GVsb=plD(#t8IWY'
    b'|recz<*-B^<xOii!RDnP+02DBS;D-i1RVU7ux1DPJzECy7!ha==NCdX;t`xT6~e~5LZy{ei}}CzOz6O@gVE{H@Tr'
    b'VOM-R>qps<DcF8dM@9#6+g#Bc@570q4lgkBEU;bEjvM!#jV~Rr@89^+zihaMI5u~vnZY{aa%zx*jX`N&ziY)$$z{'
    b'1_ARDY^BJO4gv4nq(#Qs&M@fM8Yfc4yR|sqZ@NhVRd9SxSNK>2r=pQa)y_(2F_DL{FPUCLUs-qv-eL$bSr2Smfbc'
    b'Mz?CiCMXK!*cor}KHnH;ChEmQ1&qZs7^u*E;*Kly{r8q%F!(a%R@eY9f4EiZK_3lM-){hYcKrI80td+L>xUhn$HF'
    b'gvB0!%%Sc5!RXK0@CIkaEGy)TvG8WQvN4p5z)0pVw<)dXkYGv&yL5BRG0cWKM$Kl%25p)O(i+7ArECLSFtb7T<Q<'
    b'I-h04))z{(H%Q*?q^~g<rgw0tW^Wu#a1foUW0t%e>Up|<WaP02OJ=k$~``ipI@I?pMrcHry4@}&<UmMPr_f@Hl!f'
    b'wg8HG@2?;nz^m1K4<=5iw`2K){y(~9Pgz8I!3YS3PZcv>hsfRdp{8%CC>gs<?{Q>#Q8)GOB`grDPu7Lf0f7rkS0`'
    b'iW|ovZK{?#<QF2fvDR#N;3^q~w#+jB#cJ`Hz5paxXd=Qe4uvei`KV>sVE)kABS(q<qLhyWv*Q&vUmM-hV%zt3qBK'
    b'n>{~q`5Tdc$mZYwDwMM%|EX*F|Nm2nw4EpVx92L>r~lOR%MUhs$c_B7Z~yXNW5?ZFy#Iyfqy0@U>AzBa-42J>K~w'
    b'${#{C|m(c{1v;EqQ7PggLG!AeU_f9RRK)z?R1KU|o4v<rTi+?3<#l%Gy;dX~-z{!^b6ruiTazj2@$0me~<tV0O+?'
    b'{i4YL%qh{<L%@Zs=r^moE!Gu;)vW?h<kQkn+AU)SYJ>N@wc1q?MleUtDPQlgFflj?2<s?$Bv!GqR8(T)d$^xeWH<'
    b'LKO6o>@1#05>~t~Td)d%mb$2~%@O_`tyKFepsWuN@!S7F=bzlqP1A7lX2|+vYi1Ak_o=~Gibr!-dUtZ($;#X@zpx'
    b'5@!8nL7E&Bfw${<;6_?0@cO`4|2!Jiito#$f7P<h|Z^4BTEclMOmp;uilK5;|V^Y7+dnw369j6fcpKD?=Q);MK1T'
    b'<Yz=WqkVBM>fD*(2>40P>|fu(2PrSw7C^q<*k$(;@pPWH+T}77M|xL_gi(+p-$eMO_KyReAfY)aOX3*C*^iF@fw='
    b'4pzd=FNFBIGD3qc^yUGc$n*f;6g{B@vLx6;-Q?Em+(Un*eV)C`F&paWrXLz%FTVkRri!1t4KcKkr%MQ(-z(vs{U2'
    b'}L?@ksY8(@!~;IHz7Lj;mIa{b#<jdJ)X0!ICzcyAEciT^DVOfU!<RemfuBA+$`3<x#oPA83CYWRzJ1}`5YV85cqm'
    b'rEmsuiphIzh&LO_Mzq_%YLG-Q$cT>a--t7}U1vw$X)_aTgX&<A_uwORk>xF@TZ~qGQeRLou;58DYF;<~Mu!m=V%('
    b'usWfBKZ|4Esxe;ndx9ernF=<FI?3TYOEaE<Vl!W$WzU66&83pKv^@LGjVN!VN>{|Im^dREMZ`f2}>*$vA5qgdF3F'
    b';nxD)vp8F+9%zTXAl)kwGFhAAhJ|x<AL4!6(Dl<P&ms}=ko@-9FWynVsWWsbE~#oMqrh~qoip#F0<*xXI#0R?$#('
    b'BZ9{A*q;j}ue+oFE>7~XrA?RsMhGl4T>B{B#sbqR&uM}BL*%#$0CpVDG?kB~jjaq=qK=bAmp6oh}F{8$j@-nkSrE'
    b'pbo7LD~H$AeWuAEn_hM@+l5<KF*AbrvUz>Xv@WOh^IZe?GlT?Znwzg8sOdEp34jT^J~8r<wFye^HQF%od1~yt$+W'
    b'tMBrV=PLBupss3}U80$DGHHYG`2agCH0Dks8m^vQqE{606;&UULNThXHx758RQ9SrzGhJk3d259O4%%%RRyw&Fe$'
    b'(n(ElAYgx;G|=dF&t8eG~G%+bxgI1<6`ipF`Xu{mFQ9K>nD~`|!Wp_L}~|0@EMwp}0x6vyBY!6Vqh+8xwnTHf{p+'
    b'j>&6Dk~`nZ#LrOuWtwyx;(<#ChN*sF_L^<8@LXuOVm_TKXbww7T!QybtSRu|?i&^leX462`yTyUh+FN!{+Yi!wG#'
    b'MnpSDyK@=LhKWDIgdI5f)<_}RO^)`QN~KQYLs`w_-zP<^I>w-v6VVGrp)TtRtN;k6NXR(YX}ZDk)0=;XlxU&8})i'
    b'~^Z2+N-A=LSXx@@$3w&yJ(u97w9%R=$aqpJ8s{XM0{cY#icV4N4fO=<6`8=-@e|x5b;fi=2=6?H|Hc;voXK8i3x!'
    b'SRC-#Rsz5;3JfuDmiOaU~#@z@|HJ$y~4Lxicy^rn>G;&<ciMm!d-f{d9h&OapvGD$h?MceuJBhV@&9L*&-`&2D&X'
    b'JZZS^#>J>o5F?eV1MHWhUa)cELp|bneNwL>v1X@GzI?S=CtzVN3R__j$+hJUe#>;h`X>m+ElGhZUh5ncX|^jLtXT'
    b'd*HFXm+8p*vhIf4%m(flv>if0%%t`zMZ~?H9`@RRev}WDQ=Bc=t5aH!X}6^PfFcYDt(G|!z|YaOoM#}9=J2%~gdT'
    b'dh%K0RnV?M$43~{LA@)7D-?*+O1Y@F}<@<P2AaW2Jsr<%}CZr!p=6#w7)ryKEYzH%e7yPPMs7o%SfA0yZ0XqRJ5='
    b'eneANNuu%$M;YjQ{Ekk-Qd%VyCr9+?o=m!5c^uJzcm~4v42{!mFh7*3sc^-Y+3tf(52G6m6YdLx;eTJ>pbZHitbD'
    b'78Rn%p*_-nZ#*okKO<T~70ORMh>r{yFQ{pq-H}*nlH^r}CAFiVFyga%Q+R*EADT3wr{^f<ah2X2~9fEXUi^R@}L}'
    b'!yXm{LCJ`SdN@$dhXbK8`qbf28#a&?Vo*AgW{5`ku82?@fr?O!~JxazKOP>rL_H(Bn_;R!v6yOLe*AbjV$kKNIQR'
    b'k(?72RFB(z=OpEspYoZ|d9T{o#~R>6&g0i9-`LpFa}@KO<Mh{g%=IRHbdSVjwcoSx`Pi!#x~F35k+Xyko+>-4cd5'
    b'MZs6zJSw~Senaegmku_zMH;aA))!j5qbK4}ZRVl}c<2=f)P5<u9Ky=cM$aqMSiYd$adJZ<p(F2rjx$L6j9J>Q!6d'
    b'<dVPT%4$g^&ByZI)wh3YMxw$oW1kNQXTfwuhEf0#8I}IMDN3T<Q*NUj(Fn^<4K?!J=V4^)O$obk2A%BdP6ofK>+$'
    b'q3ZOjY&reNs4kGfG*kAQ6*)QKh{tPDu)PO&K$G*$ObEPhS3;1uh+zh%ep~uRV+;H=FL#q4wb$gc%)%$u^k^WkI^*'
    b'o)2_YU`2NB2s7u&cI3e74~B`&8(oXTw|3k9xF9B<8s~-<!@0m-__Jxz$I@!uEn*?&RKh55#W{_2q@#rrF%)3VoDm'
    b'_K@n;L~Ph}-mqtSOa<!44Du#XzQ40zZ!PM<l<TI3fi8S4O*^0mT16Kb1D|z`I}c-h>DdB3h|g>AWF3RtnKX6obE>'
    b';oEjAZ?WTQPb4}2#2*)JRV@{PxJPvAqCn~N^K=~Z#(1zv*E+^^8R8qR)X-)`1+rM%zjd9&tF{Y$)eI^g$>86Kd^2'
    b'uC5xr^ot4(R$4%$iyl$J2Db<)DQvqi>V2w$P32(I!1JRXW$jpRd5ZhswMj~{$6hZ^F5!TW)0}ywacgy`Q{1kv7K0'
    b'N$?yRj(_~$l8J`8{d98Re?4I<k-9AtpW>XVRK)(F>B9f2zuj|liUJyiSQ)&t3*|FK81_e2(3g4z6A-U%zcP|p3c~'
    b'-|>fc^^n;;C-?QmXYRoul-1qq;WUUmb4H3*UFFXhnbe*`b-B%aVW#q@Ox>N6>lX*d=Z=C?DgjPWKV4SMr=q=caF)'
    b'QC_?Ay9voB?Fu3bwmZ+8%5-J})*RHbC}KA7$0=2P9Dr`Tcp(A%GI{bTst*=A;zE3zZhcW67c@Ly^n>D)>y&=Pfgr'
    b'Vct9u}~Jg2Ih!aBV+Owh*nUJjSI;P~|q7_wJ_4(;kykSI0f2^s|7aTNu;0KeYg`0nsmo@8n`=%8EECj$Y``D2qDP'
    b'yldsfow728%r1OYKEM#T|WOU)yo&JAs-;rETRQ|?fFOPYe67ZX0ximckvv3L`Pw}45+@{f-9Hq&x!I4G{E|-cD@V'
    b'4`Zn!+tO+<W`llQCTsG^&Y0T&P6h%&)IOrP-+lK`Bnj<Sq$sT!lcPr$Nm(=2Lv@ce9NOg<J=MQZ`-gnk#y&=^9tZ'
    b'5Hv1AlSs&*euu1?A}1c>l24OFzofKGv9xJYG%ms)I;eE{#cQfE_u-Mw%P?=yr_wcWjh?o^TD(Py22)tox<US2f^!'
    b't~mQs9-aTb5e&NMS#WqBod@_6J^}Ojb1_W;`yec*q62;xad966-7I={LJ<ADXY*6Oo9jaa$_xIzF8lKQIg}4RYa~'
    b'Se*yH&YH|V_kZ(>{ao||J-pD_RH-l2O8;+}SFD16NfJn3Lp8}hqzqGt(!Z;D1_PGi0GD!&u(qAGXbH0*m4-`ffBE'
    b'4ke_m3ag9eK7|Al!R9rjZwYdv1!1g!^og73|*hkL0^$i><$m)gd)FsdtD?5{ke*i9tgkp{P(?Bf4=mdx8Ns{dFm$'
    b'+fRY?ZG?aqgT_08reiZ3@djWQ(+~lnpz(d5Uj9~a3X<51JA-`J`%~{9~9F@4O2)b;jxI=c5V%c)4zl^DU<q5k)rO'
    b'xOJ5VKt&gX(4zv*a~_-{BjfwWR0E+^PPh!c0Ocli9e_{_c^;OPpKRPv>2;r%4!LeG^}$;}`*Zovb9)AIjfyyN|l2'
    b')g?R5k$#i#xCzB6UtExayuGDfYb%|HGQ3H8;L41GBQOjye=H3{-tOvPW;5_^A?#0f{FHtjx+iGw@}8R{KTqEZhyF'
    b'9FaZbm)--WvW0)5^;J+b&G@{z08cVM5M`;6a9_HA=v7v3AXGQvatOpn5K(9^B=uE)SHzov*Gea@P)g@eLtCpy=YU'
    b's7e*$4~xMSQX4kHplhJ>U1t6SDfq<rSrGQzB=0VryY(*=J6(L*lYWr@jd`Ot}gtro9b%jM^N40ovy#)MY7|ct;T*'
    b'W4@%L+2YMmbUBMsQ&RsZ+b+$^%Q~UXcwCKK|uGV8A(1R7<t7c;VFD9<LhUW|;QM#9=-Ea%}hg>g|NX|~sUU-J?m0'
    b'UYl9`mRxv77||B;9AY8sG1BZ708!yDpc^s(tf6P@PoA)6<gZ&&5s}KU>0f*vm=hu`b-?s|EbG_OY%L$-d!U>q&N`'
    b'o5x{#KG!n}cZPk@=RV=(^x?^LzV5f4y)x*mt;G5==rUATUkG&T`XFi|_V;ZzAJyYkI#yBrv}8xpY3!?oy&>5V&!l'
    b'%(!Ou%lS$7c(z2DPN82B0}NvFE|pCJdSe)pa-mj?99*MS=HdnfcrN1%h>t0z-t>AAEdo$vTv&Ub<8nq=iEp0h7q<'
    b'2&^H&8}T-C@?KLexi)ll~O8!`KVRSod){YeMIgH@WMB|jq;#HvzP6r{8;O6y7%@~&KjyalvyuNdRWLIkIuP^qzh5'
    b'K*n~aaRLAHm>_qq7yyUke{2Y~^V+(n+@)Ump5PWspEL=y-c0TX275#sGzl+X~l!sf?lilESv6<}N>p8u2AKU4IgR'
    b'obO8(c{KuPT^D^#Mw!Ip}<4ai;EEd@pFVvj+NPgrlh)c7a;%H#+BYc7K;V@UhyEu18@j*$cGe`S<wey_nCSfea_z'
    b'*SFSz>LX$oT2uWl_W{c&sxN$JO!Y1OwI{35t~k*@7YojLc7g7Vczx3?gY;W;ILc1gcD#yo?!<z}@fg*E^H>tR>H2'
    b'`|20l|4;=dqomIl?`?bXfH9}j)*W#GhgD6_kCDhN}l(U8t1@^SB6LH4s?-y4bp<W~H_L6yDQq1&<la>vKheZpHm7'
    b'Olp>Z##a`y+pZzUUYBSYoj%)U}(X0gZtrs^}MmXfcl^E)7f-SP(6<n?e9^q#dKe&;ESc_L8zjqW*Wl2-X2<FP3Pt'
    b'Q*j=Ujsm#88q;r!tzfYk3p#gh}``J6aPp11NwSH0E)8V#RtFd2xy?pfZLZ&+u>He#y`r%~vl^!pkc-DQDII81ZFg'
    b'2Izpp$Dx>3qib@@lew4#jtK3NnVp-1yg>MGWJJ|Iyrzi=%z6!~{ctJm(!O!M@luXk?=ORmmOs)y#x+M<ckfE}Jsb'
    b'^(Y)xoTm2?a!K~}No9O~$$fb^)q&0vi$~pacX+{k0m#oEd})Z!bLu5cfS@{Qw9^%KpXq`|F7T~R`mg2S$DeB>Q%@'
    b'l-zjbRS>SA^tsoVs8bj$N=FYKeti<{^kwk7#(2Y^41%@1BfaP)K3J)-!2Me=;izpRA+6YQM&MeH)V7h9pL3V3_UG'
    b'cE()yK6i%CV3y6``7v3ZSi!T@KDxoin9g&3D(9%|3&BDNnVDZX3$CJiaP_O?4d_8d~X~@fAyF9NUjIJ|8*aFZR7B'
    b'r5V}9Cv1%0Z%e?3~`Gv<Ho@oS(&+5#^zDl>uUJL~xv{1+z2HN`BTL$J4qr8uT9NIY{SO)xXv*nx_$pzMmH_(S2Wt'
    b'y(gbBFtLwqZjzb0?GI<utW51$LtRj6)t+$CYWh<o9h74c7&}R>e#6p})_yg@#!7neFO0j>Uc!ntK)fKba~`@ravi'
    b'=1>}aPG~gA>D(4MigR$<E07#nkmEx4a~2v@|7c@6%E<rbx|?~?T=yH*U)H={Itah>wZ<^vX@&pet-x>GIw>>k&y>'
    b'A=kKq^1*gsQe2IK{Y?;!li-_0J<<cB=<KY{)B{r1IP1^&W{$G>qO%jAtx!(X7U9#;<{4`kDHW(ExNRogQt4&nN9#'
    b'R0?(yC?1ZfP)g}RZkf=F!QSEJ>iBp(do#FJy3L8cTYV7xfVVeMTL=9vPNyNpwt&$p$McdjoqyWy5vhdx`FOzxuQ('
    b'>W1iLi{Sx&Mnkwv;Vme16`-kp-*$|Tqyf%4ub&(%?_?8l2wdL`sV1_fbn_S{SP*y4q%W>XK;`pj$)M1}=ejbl~Nf'
    b'#ENI7!rud%Y!0JGT#3#o)tI&HNhZ-y*Ro39yH~Yd+FB_<_+(if?4?-_(vm%|@1=vOVnf9=S#oaQUos%>-VaMK0Ed'
    b'9BXlzOL9O~Yrz4`dsFlCFNi<2I*WOuzY?2KP0*jVXXb6}i)43DEuF8eRL!7zR8{kPu;+REm4dL3hGrhS=pMx9Z)N'
    b'Z~``s+^kG^>3lKqjxb&TZ0i>GOH-pklUmg1~mTprT-tWQ&YX}#BW{C?NW3?#DrgV|%?H8P_KcJ1h4y>{3ioq;Rq9'
    b'MOXFv&rwB*!aosD)z-@-EQp9A#d@1%tJ?gbQAQuylVGMjQi4O@p-hD>K3*Hy}jGF<PPMn*s-L^5CnaTKhnKU8Vjf'
    b'F1)nZfxJGq(j>4^5K}XMjtf2GJ2QIj(124uV52y~;JJ_rQ>p!zM)DSTK+FObPh72vsKz|%g!s3{Z;)`Hg;4j;BfX'
    b'*Eqm=m@c^Rf!kr+eMfC3NZh)noJY3eeXn{ykL3e9|L|{MU*3`SVH7P2((tfJtqfCw_(*$a7my5(0(pZYF}zue%oh'
    b'z5_ZwwDk*}1D<IuTn;-qP26NQ;+|KxOtwNma_;S2wWuq1i>o{WzVEqeCI<fco!aIEdAs6qx>+;oTU`oH;2fBbu7P'
    b'nH{3%ZETfom{Nejv+eEv{Yg>ehFr?YVn)7XVqp7385tm@tYI^(psKz`VV#SU~HJ6?%j4087S*Ey<KxI@*tt1xViq'
    b'$jyS4h{ve>Hb%bSRp!>yJUyjDeS}8=yDY}Vz0#%A~9~`S%0#h_uX@G100lfT|@EcE0XvAFbnS=Y|!pt8cOudR)$>'
    b'sqF&GsKgjlxSpxis%E0}mB(L5~pbI!d->6Lkp+?U&z5x3v>7mI}*aaD{S`?s%6(7tkrFuoNkP{UDRk`yR=b{hJl7'
    b'F)n`Xr}`7Y3oW+Cl;Bcm6>>MYMbUB2EwSB`^J)H1MOed3Xfufn}3_kw2(1H<sdaFS#bR(|tZg?sOik<5DLt^vZy`'
    b'r3v&{+jP?#;7d#KRh4vKK$fx|_V@L!1!S++b6=DOo}U%9?HW&Z1J7d8ha0B91YYWXn^4>_l+(|O?#Vv!DD>|a6YQ'
    b'`3a**?1$e+F4_96DaL;cWh&cN~G{x{y!i+M0O^nU?AiG>0j{}u7%+;WxtiTAuR|5AHp(Jkg5|2OdCa%#qMv45c*p'
    b'GL?Q%%_RXtHk-Ah!-!7<>U{I4{W&u{#MvB?_YW^Vx_?h=#APzl{>%w7kEmDSg#}fx97l`gc&^li++{7^QXhUu=+6'
    b'n5bU6d<-D`F{uA&byY-O5U1nnv(^M32A;qp=YOA2&R$llx9(L-o%&l`No?y?9@IBjg>uuf<$Ssx2Du`1DwUyC1B7'
    b'JtyCdlQ=BjI$eXOh*mZNT>yzU+I*k0~bV8o+_8Xy9ysp>Tca#~|RfaeC1i$j6C0o9P}qv5MyxVQ&jYX61vvH13)#'
    b'g<K8&(H99hyePx)DfVIK_`mL3iR`y=0bM!X(?<H5y)k+P560*0pSleCOQ-)F-4|58<`3mfC4T>@ptupQ8O06Vq#A'
    b'SoimNwJeyMu)QaX=(sE$o>#2%;Vdr{x+<(&Bw_s_*Q<^2F&4qxK@g7tZH9;SN+S}W!0d{9Qivs~ms-`$!_c}s;GZ'
    b'LiT$xjxTDIDou*!?<pMRbjwE@tpJ<dK{47+pZY9A^vknsh{pCRLZ(YaibFz$@?Mq5{%DKy@`O36~%Kh6XHA2e{TJ'
    b'GCD2*p$9ec!Al8zy3sKmwz)3If0&f4<FHZ5FyL#kDNEeTJp`WnDRnl}X|2Ph^XBKxC(fJC&(xxKv!!%MTpZs&)X{'
    b'xglV4eDk=eg?rM5cN*tLgl~A6Je2Q<4Aq@#P`x4c{kWYhZt5oS9DNM@5<w`mqjP9zQx4nDS>A2kb({*XDGdp)LBv'
    b'cKG4a=@#3t-|BTb_IR&u>{>VR$*#?mKU3l4UXQ%jImhSHh_h~5<-$T7`hDS<1r+boHlq6rmeui10DbJ+y)^{^t0O'
    b'BSS+Hw%URozY_c&YV;21Hh>cT9TMeK1ug_^J+!F3N>VQ0xaETvx%T3eAs_c!c#H7<?f7tih?jm19cbMQ5tqYVzEc'
    b'+fnxEB)wqV*DS9M@C-WO?fpBo&eGhk-l?mHz5voZnzW)j?yg86QIk)&1#b{4!_~$IN+zw%7EfZVLxJ&V4v_wcNJn'
    b'jHP>#=Lp*xi8PNi4q?XgwX3SS6+?D7x>g<3EotH~WwFiF6*`vY;<QP34{0w>v{al}l{o8BUPrs)SqQ7q<p4C2V>!'
    b'yncot~0k?6ba$>fmzC?$Z6?_s=H74PlFk{h;%h`(w@LW8O^@X6%B4U}4;iYiU?FtqTue{rXo7s4ixnQXa~8Snq9o'
    b'N#5?tbEWfeylInFD1W+2f%1kgO=nZS^17npKt9t@eq(zs&RcLVHC+wA+WtwiJ^H_3v2FqRy?bP1h+cNMMBs<D&NS'
    b'O9fnJsjbBX~^bw}@t!X8UMB1-2QT7{o~0$fo(Hy-k)_=#u&>`9-aLv;U)nMv(7_~|<B3G_QuYr>o9_e!QDof5}-%'
    b'a`P@qC81iCdIv!y|yj{->-PW6M_Aze(~22fNh_+m(K45bP<`dmuz>Tb*FsJrh5QN4p>J}9)+L6;w+nQ^s^dl8TFT'
    b'R?|ROPSUR`9(>R&TKe6o(sm@0K=2tqW%Jsc?xjQ2OG+y1=kBiau0^8|6p5^O%Jz@9z1Z+5ofsZRroJ!|f%YuS%K4'
    b'8mT{aoN@+$wip$Q8Tzsd~_Ockb0L!TKay!s_V!?X2&gK?g2jj|1UXx5r5zL7Z&O!klKvq4&!|m%?u_w^)&e_G@<7'
    b'(*4GQa>=U&s7^298WOQniZ0W+yJH_NOMyPRE(ZDmZ&othbkC*C!k@VQfz2a3cN^@n`NMm7F^`r&uQ#CQk(!T$r>P'
    b'U^ntN9K2H7^e=YCI90{z4U@KbzI+-tu&`5WU4Gb!J3<3J1YcR}F~R)NrNimAwBe5JX~a<I22HmEmZTvrYY@(<HO4'
    b'%hIJ-#9*qexGbP2Pfp!<(K=ffPRAOf4@Wft4T|AC=R+MljNM&?!Aeys4kw^5)MApuhdt719;Xl><8p?N1O!R%fq#'
    b'LyDH}U#{07+=<OcA@>dYnjz|6b5D=E}bESKrJQedOUUyAsCGE#S?MWV(Z}>3{I=`FdF>X24C2UWoxGe8-A&SFKJ$'
    b'mFA<<+GX>1WARRvAznUBTmv6v+dlNUDDc?2n|n1x~xh9-mR<IriE|Gl&};3UG&i^_gA16NGr<O%DA4f`ICW!<2uO'
    b'61Ru`U2TzD3c46{Jlua1@d)R_p9t8dC(6-%f0_Gh!|5I=Yq#AP=o{~?D=0)Uy>g@(_oPRy-Vttux`N2GJ(LGZt|v'
    b'V%xGstOpHFMd)A5DjJ?&x?R?ItDe-ebRTOi5?pGjtLko*ztd!YmVOo|^3$388&*XIkohBwTUz&<v<*>f29;y!zc?'
    b'qPr8n?-TTN=;V_tWV4Gs3*p~WA^zv_N7H*%nAf1cP;iJ`oA$<vl|SY#ya1D^Nd56ZXCmS%QGtnz>xYc?J3@6r@Vx'
    b'IH<Y)?z6XkO#NJ#NdOpYBq?_^$Ck%)mjr*S%qW^7q&A5h(ZMe9N;*1q*O>cl7m&qMz0AH1)&HfEJVz8*}D8_Lqs_'
    b'&=Y`57}miuk>#VBcBD!ADNoI9|l&-+9g#ajgv_e~R(E)Nm!$+r%gD+evamZm}WODZ=A<1@!beg?A&>HQ&^9$9xtC'
    b'1-sJyBsDC$7tO}|ul%d3Knd9skL)K>K4G!C?PdD?CO37e>&dPPx`_bxdY<Jw5TKH-lr96|g(u8U#yF{~CQzNigLw'
    b'mVzk0Rc>T(2Bc0S+Oj&%iSMSR2l)E6EV$G(>22~fN}!@`H^snj1=>p>1*?OFQ@@jc6@?R39^{O4<Q-<-e=`%h?Jy'
    b'5EEDUoLo{zMJY|F3C8czu>Hy^m}K9E8TIeFpE7Yh4_`L#QHqd1+1Qu19?%z-+vwWp1Y}!;;q`J2Wj1#f0WOsc%a@'
    b'(s((<J5kvg>$$5kvyy<mZB!6Cr8`0<Co$8;demo?H>Rmh%es0D&uNR>=bRaiVEel4mzp2V^hcQ2qFryKSYa~63>K'
    b'lyIUz)=HIlF<6n|{~uk`xQ}kITr@F}jDPEw&5ui<_8E`HQ~h@HY?ut%;W+5%7I#u5}aVAscm^i?9z5UPRM<VlO4*'
    b'djb7~uc17Ib^4QVBI0VN#Fla(PIEfTgzjHq1v{(-{)V`oPsRF5Z&O%})wZmG?nMeWt_y_Xk-Kr9&PVtRuB)MXvg7'
    b'g;pHH1=u#WUVb|WX`gnPcOGTD<wpXhffa=xF|r{9Au`a=2NV<+`y;1?fm8Yw0tfuG{%W<qr|M~Z8qx5u)rAA_Fty'
    b'jsb=+QQ#Gg!t2|wq<vzPRHcMRuKBf*SFTgP?bJEvm5-KDiTTeQI1>LhwJ89m$zzKAn_Lbu(=&_Iwi33qbSt}&m4~'
    b'hI*&`qC%b38({}8qmM4b+<nrV(k5<Iteuk9kfH4wc+Xc|>(7vXR==W4oP&f3a5Z|u}nD?^r?j?{blAM*Me_i<Cdk'
    b'gKloTse8dqYRq`>~F2BMqtxjvdpWI<l;^K+0QaIPIbP)+}ZUjZxk#Zv8Qwvu%8lcM$P&i>ONzA%DE2zfgQjAYF&z'
    b'q_@+IsD4$l<GVI4=GxNtTo3adkyxV!{yJ2;(Ua~|m>5TSxx?!R>Aay-{?S(n$WN~K`VGFiB*8TWhUVAQg*u?ainL'
    b'Y5SVw``DyrA3yIVB^MK<}_qg2Q@0hLeZ;J3-^x;(>p-jACpUwAC;6WO``Mjs*WSu1~UdP4N2v*;q|+PQSY6YMMZU'
    b'L`)@$Kzrs)CjviayIFuF8vP_7Z^4^M8Es_&iCSKlHVLZD6h_6Ay4J_VytzoO-u)V@kdO6$X$hQpCE{9<~w(T@3Xc'
    b'UCF1>Sw({9zA8xJOgdbQCUr>Jm@nO^U)t|wS74MVOVE;H7`tQX2_DxjVL-+GP%AEp7<V1APAvl5++@A7K%!6CDCB'
    b'q&V$r3gIo?b3<qkF<4&9Y2DPkBCz>Y@Kr*Q^`C1?U+9Nj(sNawj9!Vu7=Q&b<SkHm{7ijroOdt$Pgp*1613mFk-|'
    b'm(%YDao2^@y`{oym(uUUnRywW!2FikxK?7k{nvHGvA>TJKIM{~C+$q<aB9uDKsKy9{A#Ya=SU!MJ1-S3kLi4dJ}('
    b'm9uZQug%S7njrmd;DbWeNvy^Lt!?cphx#dIH^>zr!%pMx`X6(N7D{4+x^52>a)s>k>sT#BDLVDqnC<&Qi}^?8v{='
    b'%w_4%^m0`O>&I(RfIQ;em_yudB;=O7ad9$>tR2~7ay&pI&6K>T#WZ1+M4d)Q~h>~_WS%KSyQajd@e7Yr)xO*(*b;'
    b'T{Z9tfX(c`?8YMPMmZ$lTZTRbV;+$RQkl%XyhYj6NzaqMV>Zaxg-KTpoPRa^Wz0(HG-{n@!z)R0qEBY`KJgt>RKl'
    b'Jo6qi-o3b`$v@rP!CnlcrOBV_BPW4&*_4?S>n$H`EGeR3b1Po7$j+dsXE;hu=aT&rke}ur^y#!hAdA!+ezze#8mV'
    b'DnGU0chd(A>-2FRNqFEZ-RE{>`VYGA>z<MDu@I{BAG`}YQiVM%4Y}B~@uLO`16Qby8^U@bYX8bl#D{5Lhof<!V!!'
    b'};(y0C1NeJS^(c`k<$MSW5=$@1?y(p@K3rb&{3WI=Wo;ok+ct)1#A+oD2^p^m?;{26Ply`PLMe?U&w%iod^$Ll<_'
    b'eMPG+vYX&`&_*oi|=E9T_n#?-Y7!lD&13ZFiFM?arm12-coFUfZ*jG$ipY?DRi%zxu`9!ePmthn?-fRmTwiZV9x}'
    b'lD3Khs8=oVEdFpv9ae+S5jd!o4`sXOyB*00N+D=2zadMl`@0+Pt2)x03#AR<4;JMX1SDWnHsuZd#anX(@J6L2|bv'
    b'M?x^l-i?-IsIj6gS=5GHV;%(>qUkjPju=Z%$0d=c!NM%)@*-L(Fh3FZ=NK@$Ka2|Gq%=PAg;S+8vhFsPP0is_%3@'
    b'$ztE9J=j?cz8zluQ2=uDN=qZflg#%i&^^F+Vy+g#K3+X~s2ck&uN*{j|FN~ZF50t4<H+uK;JB6QK#zB<(}2AA5O9'
    b'w2lRqwrE(UyeoQve6o~NxR{qEOFdGb%!`#I7*G0Vf8={~2G0$C(SGBTIpnrhZo57(dc`!!OP6sO>PE=l*OjcDz>h'
    b'5jrby(7PLhL8{W>tAj?<ioro^Tn*_euL)4bYDxu>v`m#XO=EKK>4s&9OQ?L<2js#cK2K)zR-D$j{05%j06YLx5M6'
    b';^y&F2ioZ-Zu%P>5QuQeg6*D}O;%^sU4AD6q?!_DMvm&fK+pFIoA2cUhbYLFZPadMYp0$0=j6PB)5jk}JPq=nT2l'
    b'V331;4sM_r*&}<*6>CAeZuvGSfKeJjH5uXFLevMo82W^qbXly%hZJV<(}6e!GXts9wyI{e<L7y}1+RU+&h`{(tPf'
    b'c|4X;*EW0^nlzY73ZcO)3Q@=uC6%F)6q-oJP?5P(NhyVjNC?SX5(;H3Nt!bcC8SJ6$nagq>iy&X<N5CIxxe50d!O'
    b'g|zPo>}F4uYPbDw*!z4qE`9qU-MeoS?LAzg8@^1)x6$5qzpREMEpbqx6%*?5ob#REmS9@B%pg|`rHW20v^)j{POw'
    b'WfJ^;3h=&(u<-%Rv1z*Uk>d=oQdmV{tU`1i<XNfUblRS#We0$CTV^j7p0MXP{O<U0`aOX*B^nLUVb>J0{vWbc^>&'
    b'2OdBnU2gJzxWF+AtTJ%ccNRZw*_zCatn!c$Y<MZz7ZSotgh%~0W8ll(*3kbHjss$JJHT`PUyXc2N(eh7_Cr))Ais'
    b'!1%o1i$J@&090m-5N8(|d^b=gs!@=+|0KIjVE&SDr=j<Aw1pl7#2-(<U6^sww*UxUO`%CY|SJ?3E+@4u{F#I+RfZ'
    b'M1waOp;4!!!+d~Uk+mm?|6(UMo<jc(UoBjN8ym{M9;b8KQy!wPQ5kTVi~JJn)8Zb$<9*%NX@-SY7gZDh{jhNF*nP'
    b'4`G~@MfUqfq^B<!8$q?0@tV0o`gGMGs1n1gq*?s{5+)iEBgbDz``pAY{PQ5+0yIJ{}!|Dv<e75Yv6!I5C9$C@u|P'
    b'y7a~pU8hWOYZ<D`l)w3oYu<<hhSl<50<WR81r)eFvlVM{(AK=`Ps%gKM;Pe@a_ycH@1CVe0ZFA%af_zTJ|cRzvEQ'
    b'CfcWfgm89!{uqok^bS)fx6Oo@5VV*}%XH7%@e#k`<&sVmvEUjzym{So-%<EWqIJRTq7md_j#Xfd$V4sOR;Tc5U<9'
    b')BS7ZUDmm!-@M2-2QApU>dH*SOSu0(DW=3wkeu!c<K7TeoM&ffo&whcV)?1NR3^?DxZdQF8MIjr$pgxH`z&g_Vxn'
    b'*iZL7h-<?8iwAfPqkkv8X60bqSz2C~<2tS(kygC-gWfGS(cXh^;qURjDSnT5vA@`Q9i4{f-8QKyfqk+l#*X})!EI'
    b'M4FDvKE8kC!2oMpFN3}Qez6Yh2#DBXrwa<E>k^>c4g{=oX(_woEgN5-#EdMED}I_H{hP@%le&eVH8I3H<Myqu5uy'
    b')kP=9r-nV#fT3%<l0<WeBW4ky%qwP?id*WKhA`dK^Nq2A~u@rA4RzZ4d|EDKu{L|UX6R4dePqV`gg>)87w@r5rD6'
    b'$aUFVSH=yGz)pag?=^ak%BX9c;=*{OGAD3a>boxbrj%m`#dyxF#wJA49o_|M1IT23nyRixR;eQfM%j9q4IfU2Hx2'
    b'duw9I76bL1SdzH)HW*4nWI~WO-I*gU9O63{sw(fpjWx$)=^R<X~tYa#uu|yh;DM3=P=B1*JY~u@M+{WEKNp?4t3q'
    b'7>X_M^8^7OZu=d1OZKJiGBe28i{aC|P?%uI<xVtkF>6{)OkfX>ZPvbu@w@XSLKN-GN^HsjP#}1kxfAqZ?ziEm?C>'
    b'8s?u~+dr8IKu1FoOvxQ~eA5-iiV!f*06Mm`Pu%UDx_4e~c*oXVS_4^vpbKf!x8KM3GMe*#6lFQaa>s)Ozi%3GT(A'
    b'b<4M`0Hkn#}Dfq$e%B}u#@UgDJMkBN0CLT>0~qwbwo$zL@@>Q<`y4*A_QZ|@BbU;+(UH&AL^vZA~Bfxcl$zS2Stj'
    b'wzEeR+MoT#@SVpE05qvQY*Ad^N$pInmQHmRmL*p?|Xp2MX_ZEG^cQX9f2>%Vm#gm=L+5T?B-#FuRA^>G*E`~lzQ!'
    b'-l=M}OZFG3)RBJXlB3GmonMFJ6p=MA*!z@%|fU4LRKUx1Hh!`fLfJ{IvJtYJV>e5&erdXleNycMNg=8(-h!^7s3b'
    b'z3l%^Z~yndfB*aUKiDs=%M+Ua&4=;tfB*jX|EYgwymhYD%nkp;uy;Z#({NB$sk@8<6H>Ep1i(HPi1v8{JBD}p<|n'
    b'W#o~CDShM`!K^kY5ZWqe%ft-w9c(NYh9L*xFo2+A+CyqqtG`+oAh;p}1BOSgYFZAf6=_jRp|BJ_xuHNQC=8FTFh)'
    b'>A!z#odI1=x9E?4G!-^r^7Ar{nj5DaU{G1NQ=(Ec}Gb?C=<M_KVJ7xzNN&WkQf|1xvHL@f&cv8(Z_QDJbiOlbR+C'
    b'~+oWZ0sGiT@U48W5Ce`K;<;z^0q&lI3QAw1iFhjYHc$BmD_b^}w2~{ht`bU7D%Ck_a)B10T`H%mJ=!MV1Is8<ft0'
    b'Ej9p+cVoEdI&$$&uUr|FN!?k!Zn=f5tc2IMVd4>>qw_uikTI*?*#63!Al*;5Z%+aN9iPztMQD{!r$q_@BY&^<CI1'
    b'@_(Q|i$uAfj{O(Nck#G-Ko)bsSucp=sbnrVHkK#vIGCT>aRuJ+S7_}VK8Jpl+&3b>>2cdZ9uN*(GM9EmA%;xWGjf'
    b'RcO${6!!@B<1{h1YdK~dtF8}19^S1ku23YW;nBoy{NSHbE5zo7bpdNcADCR9j64|%i%b>qC#A1nI_j>^&x$%T0S^'
    b'eM_cz{PyrYuADE{JQ}sebR@leboOOu{mluhpHbvx*WeRSsB~}oZ#h)TtS2<x6P|Szj*5s5}<#&rp)3-9QS6X57jS'
    b'8&wfaJD1`@mf8#vHx5Jun-yiz=h%Y+rjmek=vtu!t=fAix$0@7POQ@AOKCLD<bWj)9Q%9&1eigB_eOi=n{m%85DY'
    b'Id*^fPNwkNQBy{oBZwpBv#`i+JsME$w&&pp0}vdJ#_us$8#)f)naK&ELS2H1m#CCIV^s6%Bi_z9L?P|AG7!iOo)e'
    b'UYw>HIs<`hucjh_z0B{Gvo60u;x$L9EBUwF1kBc8e5Op<W`g$^pSp$W>s^t^4}@Ruk?*NE-~(<<me>P#JZn`6)jR'
    b'GF7k`BDe{Z5HkMGMR4)>#fvI<jIqThmx<}_hn@t3kA-fb=~ON0MNp03F8Cu9EH1^uV7{tN5yN^Aef@P9)7->)+M_'
    b'OGmyay@<V(f<bfhICP}6#BuY?X;xvU+7O;!L117Q#jS`yBYVNxKF*CI}JqmBg#X2hW^R*>)6vf;m2II`noRm=cP}'
    b'7hJXAo7^kVT&CecS3QC-Z!7*c|V7Y&^sRi(2TG8(ctf#PT2Bwh9+N5n%2YgqF+AjD>U-PL`{gcIqE!#oZeye7Y1p'
    b'I>8n#EHn-r7`4ey{CEi`fB;FdG@R#rQqRQ_n~K$kuatCa{BScgJ3Yf9a^_28t7J+Th_0+$z_m*lC0dvEOtU@;3hP'
    b'+J5+1gLa0khQ9D?ewRu00Mtd+P@a6RvJ&AHf5``+y|&NkX_Oc8xls;!rXzQ&EX9?7_)`6b8e@5ar)%0I^}@~?DBe'
    b'|p{_gwri{cj>ZnhB5P-IL_6C9Lnz3MCQgI3lmI{<@K+~y4szA!^f4|2tObniCYx3}maAKp*SiYFcYJod%Z4*sf{b'
    b'#p1N@`KN`V0;gqCrfdaJL>~7U@zoGv&%zXdh^Zsf!BSgFp&X2T6^>$)gifLB|!SpMD~gzo_j3gk{|R^>i32?=-u5'
    b'XUALkAl9zkz;eUVj(uMf&Z9YHAgFo1!N+|;VY{~V(RIf6Zy+{J@H)R)hCO#dGEGGBe_Zm&gi|<Jfq5Q72rM_W=16'
    b'DTir+C`xd-T~cVnX~|O*WBFs+k=tkU7$En(74<8A1NfoIB12eb=xhm=*I=YS>TuYQ~R=VgTvwN&-e<H%EyD%)>sR'
    b'T5*=}e_ro*QQTnlYIQ0kYMjtc{^COCAC{0W_Zs0C_>s%j)qKOg(_gvwIr?wWw1W1Fd7L(ca}i?Y<U+gd)5cgJM@d'
    b'>Lv1q^JrB@2(d42^4)pckp-tdRwaC65g|7!kqAzt+N(N%B4Kfii>jr_JEiBgsLycsx2@>9&Qgz!nK7X%4sA`-oHC'
    b'gEJ3)(}oEX|EjBZ#{Q<!o7ppA^VsO@^DP+cs$gGpv*8D-i&z@Y}5li$7J;{ndyYTns_aN0GMR`M+xlfA}6fV5qRY'
    b'HUa%W+JZo#CjgVu$-ae`?HW;I9hx^;5*sBruZnC)42Kl^yExrT$dd;F4oY+s;Pbs`Y|MUA}3Fq)8QF1vt_*qx+Ez'
    b'T8OO%-0au4hzq8{wFrQd%aX+W#lrH(qB;2>}X>y+f2I=ioy4!L6UJF2s1nW>DEThRRqL@oXJ1b0xfU*Hj)O!eI(H'
    b'{pIHn4<USS?KMNf{~PTbkVT=?oHJJzzJnc>BO;A+RYIvi1J--qk6jdxPKo%~NcpNl(`F;CpM8k`1J=>O6s{@2wK&'
    b'b+-GTKV!zo)rdH<trHWc6QK5`5Dy8nEYtq2gz+_b(J=OW)ta&g#S-zBS=VLWzu|02A{p%`;X*hgVy8*MQz{r1UmS'
    b'TAm>hdA&&<DUJi2$z?CiQ?UB&mExpohCJN^<j72dZU#F+>H?Hnv1v~PD5IOaL%umQT-cDrxvOM!`kQ*jK6=sToeO'
    b'&&nvE=dO9C{-xuKbjQ+=t6pvkf=Qbbnhe__Qg09R5b<X6zqse?hd*kz0u@3SdJ*K$&wDGnH^h>$b-WY`wM;JrLVP'
    b'`a&7!6{dkt~Ysg}rj^mYX@QyFHqH8XY+=eK8S%8`t=_kY?tmw&O8z2o}#`Hxbx<R|@iuK@Nl0vK0_Me%)jT^v;02'
    b'Pa%K~qQffcP!wmj&l|=0S4Hl68RS&#%OuG|q+04d>~DPOCl_Pib=bi567!_L$G{T{>EN9o>mU%DbH8oD_<Ws~ML3'
    b'kG89@{H{zy9~8+whq_6F6p4IS+!e7>K`<`)!qv^?pAcuLzl!+8Mya#u94ARpFm#;pfb7wGB<id%?Gce#Ym!6WZB0'
    b'8h7)5m%1+`g-YNC-mj6vJr|$f6Dx>fae>mo-+gUE4cY@TsNXE&lz!wzS}HAi0hnUkvR=}wU}#+@YRa@TL{-AH?7%'
    b'&@<7*Z>w_F6zW6g0`@mc^uS2+Q)rzMHxbD2_kxhhe@;vd9q7M~&NPk@x4<#PO%Yu$h=!a^e2Jwv~Zg&jEcfAdofA'
    b'zBND~h{KU1dmdy*`lvaoopoZIa5jTve7Qyn>EtlyN0f@tvwI+U(72;I7A(33ld%dXaCBVIE%B-P;8{)Nxgu@C;oW'
    b'oohju<hbIBJm&K@$BStIzDybaJOO=DR~}4-sSha}D98IW`;M4mof`JYJJvBjKNUO82VhdcVNEvlM0xMIjre^I*Fx'
    b'f7X&*Cwg!SaO;+j0-u6nN%17L5j<UACI0d!t)aTD$vULQ~OM>apMI}AG{Z&#->0T6a=rn;6&2EEr1SB%#v;39lod'
    b'bb)r`6c+Ou%4DXT2eh`_H0p<C1V&I`Ar8F*^kqMsSa5BH;OyvnQrh#Ks4J;$PRoC>F1{_ArE=2KnN8ewk|5-!u>v'
    b'H69^ZOo4Pp@g6+0Ib#WZ!1x@*ib<`yyUWW1f<t;<_^Yi)Iw2vlgZJG~Y`St!WGZ1Wyh5N`sp1pVEQ2clB&Ce%z&a'
    b'3+ePviRFZIump&occ3<FNbh%VvdBJ@E7iZ^-GvgKCa=zx%e|3E$FVm`^xK*O#MI|4HIO^b^Fns(A0eApU9d)m8Mq'
    b'QK7^)BC&5b!Q{9XT?c(N<Mc&I8}x%s#Umc=>=4tVy6AJGZ&6*aTN!3Xz(KmsN*Kn*_Dz*>1NO&aqZ~`DAMMa%(=e'
    b'aj?IG_;Zo>l_A@})yv)a(E!oiWJ6lYJG+=$QQ*}uA=uNHIst!u1(S^Naz^OXbN|3F{<+SO4@^&&#gi$Om}m3j-~`'
    b'nV?{l<yz>^-wXMJ1qFD8soNYs&@tS!P^NfU93w@o$X?1hn4L<@z8wso7jzY{nb<?1fLJvHqgGV6cm*YyQs_CdJW`'
    b'DsPAqL)!i|zr8u($uPr64jLe}j-V8|($!YjcihDWLu?b0aOD6u(+3vikV;5j<cm%lo*L9Y;;0>J}%P~rPdOMmZuj'
    b'y*3DB-6c*+iNW-|9)JjTooq*>+Tymgn<67uYHDJT?+t@5=mHG@r2-;t5}xpESJ>apqbXa~;@Kaosy>FrF`$v-;yX'
    b'JOMH>6#p(zLHWi>?IyVt;1I_*3Jv4E@~@RqeJYKlub?qtxOH6a$8!zm2GV=hZi#S$+^~Op@fz1J=kzAMVl90kocL'
    b'J6J|_~+`qu>UkBLtmSHO6-{OTMgKfuXi%BL4+`RlD&XF8xsdh?h5Y7D5BOZ0Krx%<5Tv_qdPv+(#1{Vu<059wD!O'
    b'*X2R8C*Y?0sCL~nnyG2-#7_9;z53?8Yqq5HwgF8xEjfH6CUTYx(e+V(gk-HL(k;Ce(@dpY+u3DWXR0`!;x@U+Oct'
    b'tl+UvHEY&fW`E^ShdfB&n+k43G1Lq4|xbD`bi@bP0&DZzN;`)p^EEKNh3wloVW4w~T(|O{@rlOmKH|b>1c|lxWnC'
    b'j2IVd)`$y27qL`g@kjYvRLso!&?F&C4ES5WeN~3qQg;jn&@Y%FUceV~^pZC@k+5RXmCMM3+BhUd8)#t&8X;y>?!B'
    b'0ooOG4t0ioSZTOk5OUzmcVQn!+?e&I2Jn;t?epH_x;xR!5(&SzY<Lmy3#<-SY49t*|5kPm`>u7G&j|MA4O3@L$8%'
    b'olG}sY;Z@vCOjE8}LP!%?i>K)?p@KaRf>PN$_X<^gs#JTF(%xrhU6|yd(JSNj?2J#r!Z~NA*g`F;xQr3X=C2hb`i'
    b'@#5ITloi{Lm&V0O?>&pML53IN<q)C-bDm{2cRAPxVp2LSBnF$4QZYm@+y}xf0(F0?&`#B;5$>w0erC-w=)M`%E+n'
    b'f2-cH~Sw$P}kFYVUhdoo|@pLOT+I-&+cW@rzX^;vAf11X7S69gS#h@b$C^$n6$6P_?_3UB8ZZI$pHHC%)_;t4Ipa'
    b'S}}a&_K1_<_RX`UsD4wJr7w{8v|#4wuKm&b}9$204n$wD^qyxz{e>K=qh9U!I2@^!4}FqxfB8L*5g}|Gf7$H?V&='
    b'%N9)qj-y*jO$v&kt+CJ^dS&m52RE_K(+c)p$9ZkqQVUm%HxJ9=1+Zu4y(?IacJH<?KacAVOX<nrU^vyALmoK0Jne'
    b'2t;Bwrgjv5et_2mUxALY9j6Cca+c1t-tH~oh;#Wze}T?)g#q9fCzjQwI=L{vMjpE1+>A>n~zhL+*I^;^0&190<p;'
    b'ea3YuQ)#x@^?W)i|V}_X8EuFyYN3sVg9^rf2_j1oa0=e4?V{pc8}@?@8z!TLwhIAd)h-D%r~y5e3tKr(o->id&&('
    b'7_pW503cA8c+xr~EBX{u)Kb@0CX30@rg#}}DHs#yB(OgI8j=Uv+eKF>rl&3s_?C!&a!}XjyI5x->Xx-<QD+iekoN'
    b'pFAi3G*Eur_;~8`KvW-h;fhs^;jUKV#d@D+1WO|M77PB-C7w+DZIt(*<M1vCmuV(CPx8QJQt~LyQ*}NB0?wpJiUa'
    b'&E2r8EbjdR(X)m^*i-CNJZ_H*abMZ%wUqyV(p8-e_l4g%E(-&0UO?N#3dq_04hQUC)=PFt;@tWn!iMT|J<$Hif&E'
    b'tKt@d)*MeK<+lt1Y%d|?sxN2`NAR%rLfuW~h9Zz#$Uj`hn{{gBS1SDJb#(O-OS*#Ug-kUvcMB95NBe5rn}ZydV>^'
    b'98iROLpC3{;*asZ$36UpDgj$SfIUHNqu;~+mDQhr}>oH0VVWbXC$Zya$vJMQ-Shwbv&d&#5DHunIPnD>WL+Uk5YO'
    b'4ksZV=`RO0caS&V;%X=D$6S`UoGm-apf+fid{>Qo%4ZBFcvrnEx-ksKIn*^M1)Z|mj@SI;ezP7;*QCyZXit|GB@E'
    b'pQR>m`&@-O0I{HixmU1h%eB!ok%o%YXy=t*I^IZ@s3o78^0YIX$Tggtwoe%7*WEIs-vx#Mm<9A>{|Pdc+fd#F3f~'
    b'(9JM>g>3vDA@72Hr8*2q$KQKGfHTr@F8_?@%jWo#-CtRJh4=?~TypLaKK5OtJ~qna-J=B<Kgru(0`QX+PWOKRITt'
    b')>kWM^apMo~SAM(W8NF0WO@O_qUtm7wL2c24p&nJfJz^zq`YNPY}ukcT>GhJfCci_Qofp45Jel!30Zibu&dd<Cwa'
    b'kmZNhPq=6^8{Uj9=qSW%^c(LR$XZ+<U@UfD>w9?Id}BoQOfTzA-ETNT`2jN$GO=lujx!<^C0mW?;R(*$t_Te@bec'
    b'~-hhUmp+CgN&Ch)B?akYy_?Zj5?+Dir#-FF+u?yr@c2SKi`Biur#1F_G5>Q#ne36jTn@(ZkZmHUi;ow~{xX})HuU'
    b'$1g+K`{&sLXumi)5MpP>i48l{k9<<?DQBPea^eyDK*@;uCL%R0T0UWtBz5Co>S=@Ckb2=lUPMNVsR6w9&-@N>Vg~'
    b'^5BD-7PX+g_D5D!5B_zl#S^SgwdjdNtXGwd!ULEeu`sz_$VGM~_i2pViv&Z;V~{nFHK07OZ&qQnug`iF4Lekl(L('
    b'vpbw#fV(QY$eCgpuLHcN**U@Gi4$KTJ<9)rFx_yoXkPN42*?7JPQ{fqIu*eB#pm~`6D^BV+-Qu7BGSXa)&)0JT$i'
    b'JDK!!0{HEJ&VR)YOxvN#cz032;zMzH$7emp!2box*=?^!MS{^ARkXN|ES?0B-U+1{Ahn}N-V(pS}UX!BaU%;>+TB'
    b'3lkbD6?XU~N*o<cqAK=g*Iv<22%UEK+e0{X&CFVtA(jyJ~`f>LbFRCy3Moa?xQ%3kg@>`tJ2`1Ry!yo08*Pt&UK='
    b'#i8(>ZYWG49WMN%hS&$~|-bclxoPE8U9ycfG!U|NHm9fB*Ye{>2>I%IVKkc%@IBN;sJc%PglX6@hl;*M{aWB!2{b'
    b'CVmQmDh1*{zaZzX0Xyp&|M$5tR3#(6TTmT>4NsroTr0OHJqy3{TpUq^K9ZMXXCSfH`sWS__*2&!A6Nkgo!%<`W4O'
    b'LaMY;v{jn90apLAXxo6y02aBBU+XE5BhM*92XpvaoFI2!xhUVESWu&1rwMNxiGhqKQT=<7qLOhAvpIB|K6BKDQ*r'
    b'?ySQIbr&(y)O8DcIg_jZ}xIWJi<n`YyHSY*Z~uaaw1B2?k0m{C_}hfmd>Xq1y+)u@xyC&N`y>^T&#lpcW*1UMEF5'
    b'33CVY3|1r{S5rMrieAt8Pvq$dd*THig?oArNPBV%fpnU10Vu^Nh$S;sti~VZLmXFi1zxRaCzm4~s-8O{<hQ`{~)a'
    b'|gF^meJez;~NdJ*iahyX+b98f=k@K8E|xRc7^IUz+0MuoQlRuN{L=VgFgyjBKQOXFkDnPAL3!$PnKbKCeo`=jt<M'
    b'xp@Bzi^Ph^KX<W*_+|})e>&m2eS9DBs*4=&B7bVJKpOdBF8wH?JcAb-MW~El%1z;4#80c+XcNF3fHseMX#-}%vBp'
    b'X#uur~E44Fl|`4MKe#8-bskn;AX-%@)5M?vshcS}6TGp9xx=gYe+U$gNZN81D##CzYLMtFkIJx4R}-fRoB%yz(z_'
    b'f%(xAFlJ#)HBG(m?5ZGhVjS~I|*8H#y~+TAIA04)-PSi@0`EI^CaYs>tL=V=K1bPnJmnQPtF74*N|KvnS}AJxU}X'
    b'W)tT96mxfRAMW^r3dF%9Ab<FREJHm7>Th(ecLUr$#MibwUvM6T_@%K$A5s!H*zYF2(*?0L-{LB8Eb{`TBh00a?Ve'
    b'rcMN`6N?!7g3c2li+EFO}nH-}myC5Q>`_zCQ;;anlR`0~qMsOxtr9r%y41Lhy6U$WH}bDMP|`l_&bwdC+Sf)jdCL'
    b'yA^g})d4|u%1?O{(t&ju+A~IV8TM5zpmm_=y0#tHx3pz@!e4i4Ug|DbUUFWCWbk6c_DOpPuaT-n@mbUUtwmUm^H|'
    b'Jx<Nl=vZ-{3`Yn=$?-Bo0$v0%J23JlUHpSR?uH{N5cZxhv(X8+hj`C()C7E#@+k69K}2gp_G9`R~$UVFR(L@dT*B'
    b'1e%w`&&414EDUjvhTBSzCQNh(ck=Nv-y;_vs?3s804ya6;A;A`zOh+5#N&%ep6j-5uq1#=zsd<8mfb|&!Jf#3!$^'
    b'%{Sf?Wm%R4ag9xciv*i%ZkHw8HCD0d*`OBz(hQ7<(fgcgBEZ6}*xG-Zn@l^JyhaZBUg7<912aMO0M!sl@uQ`bGV_'
    b'Zy?IjMe3v1~;W=JnDqR^s<a5C1_p!okBOTL_=xb%XM>_Hn!>UM^?tLaM8~rY83}zDLJiBHo{#pp|4Vy1JV9>M&nO'
    b'Pb{3XfZ34ltWTU2NIa|h1M<Kbd#oA#`S@n}cFe1~aT4XTGnU$p;T(B8#@QcoFY+kyF%)^q^_{sGr@0DWAL2fz$fM'
    b'05vTo)}=>j2|x`HX!Uc`$ZwkSa{+|5&Q!g`a~dYJ0KL^;nnhI5Tsl-^25$XP$vODKYg5G|5lV*ytm_<ydR^%11_p'
    b'ip%P`R~`OiQycvN48%U>$||I@(Jc?ZB_>><XD<hh4>Z%-ruBndyRmzGoF`U_|ggYbDYc|JvDs!%WXP`pY8=6@uau'
    b'X&fEfK0|6Ot#K12)<gkKxpQ0b1q&P2ch*urj?|LIgeuLb$RSJlMZoYSe73(DOhU^6VrJv<z$3YI9vIOqnx%&rYQO'
    b'0@FD=23R@e2REmjwq8he&fL<g#|3a0&baIic@X5iZt>RSeH<s_07kK=G<q9%z4wkHIx4f{d5<qVXP&Si5$iz1<P='
    b'#2;2OGtH33Lx15Y{_eGvhw8>?AMht0lg!2>F33lCMjzoTbVg=Rp*m?#f+;_YjrBFHH`TVoj&vT??58-c*C9FL7us'
    b'R)<C8mcqMuJrlZ#*qq<hyYaro)pr#f*#o(qyUXhIHbCe#!09CHq(nP->{w-!8XLHw&h?|UBvac0MuInGnH3RjLoP'
    b'n)p|JE6Zv_k5swYQDZRFN0XlO6RU8aG#e46=M;Ab}iu##P|-6Nv7la3{f{;;wM;DY=p$wMW+w$#kv3O(TF%Gl)g2'
    b'c<%lyEXSvTNzNXK1+aRy?X{l@Q_n6|s<;3Um<LwcO`!bgV7G7zY(I<Sr=<IV0`*YAyqa3XBH=S~XZz!(trgPV`lY'
    b'`p0ZZ6v^$|Kz6_2>nN3gdW+HBcb*ty=z9jEnRB1Ln}1ogA;~3AZuZ3+_(FP0^cLRDaI2pW+WUzir@!yqqpQ=81k9'
    b'eP1SpzdINT&!Rl?ps9%nh|ScLU-FW8o4cg&p5;$x|H66Pcx~+xoIgwNF@BLB<y!9!j8FGf_xX^ohq=?gKt8O_-Qt'
    b'Bjm+Z*ZBLDQ+0rG3@TxPwO{0nP-9mT%;HL!CD#(D0XN#g$rPMX4n_uW2ig6f1lPnmz1;$Zb0Yw#Y6j$b9ee6NNi)'
    b'gO!aAW3{VRrOvJ$1_$D-Sr0cV3SND6!}1un*?}>KGnT9!h6m={hR6&4YfBAUrdx|%W~2Oo<0?rm*&3Mlf>WGVWEW'
    b'gnNfN8IPu7D3nuxzvph=_^W>Dpb{KlYLLn*>aq`=zgQ>#vOvwnsIh@dKpm?wM6QN%0i)=DS{UL`3=0$9Qzva&6Js'
    b'UBO2?|qqF+SNzXDH9__$oEx<B|?GSTaU+T5<_@@bx^a57wj4&^}h$7eBjEe)J~0Qu6Efwe=GJ^T#N4%9Bq&6pHjj'
    b'#)~*%a#XYlpP=~iaDLw=C1!&vsS@uqnJ+5Qug(rXrboIf59W(2cylbS&pSV#^5)YdJUwCmD3<3c<NFr(#_Nz*)os'
    b'@+VZZ79N%X+@cyG=jdpLV?kMRKMQG-V8?`$)4Zecww<GD5o`J7qXd>i9&bU+vM)05wnIVjHVbmT_`#_^Aq)-LQro'
    b'D<u5@c#W#mXw#S*QH&L_nwUWuo#~y=T0g^j$?YP$j*DdWi{1zQrv!;cmbZvcHE`-nQ_-7<ZOdnHSuv6nI{fXJU^C'
    b'OgZ$75H;FGIU;ZBHE7^uCcafOco|kC^U_t!teX8(lewwabg7I1Ie#4jIBDSwdpZQvAEr!E#c3zM=_H~<r%M#dcRN'
    b'AW|5x`x}zS0%fy{y|q_DOnt-8jZU>1S3e09+pgUZugF9OqpZg7#&kYDoWd2ldgul5&kR0rE86{TwGcTF)({jrSL@'
    b'<)k_lj@ma&umSswO;iv*x$oIwjLQbEM&jqn?pR0ljW|T-&BAAGQZLK|M(OMfs?R#$e~WmYvYXUtpV~7hM>spPSAG'
    b'OncQay8-n{UA4dU0ln#NTPN9)YzO7<W|<XmVn208e$P$3TMUSZE+O4Gc##f<Q2=gL}&@m|}xZhxXY{4w!`nE#x1&'
    b'T@>`wEmq`*Df|>EycksPwaVu15MtkfdkMx0xd$8&^vq&Zy$hMDV|s+hVd}5DMb1%L(pwL)mczUk<3ASWUP4xJ9VJ'
    b'q?lO$C!#Gbi*4K<uEt3Bfv)jAL?rm?UdP_nN(-bgXy3vcj5DwwYUE&p(e&7=MQ3Ep05^u+4c}+?;71>-tIP4Ka_e'
    b'*Fe>;q>v)z{d*gyJba*`E9EG8?$M(bxqA6|-bN>4PV-WO!p0#>w|~^=kOz@_u9}qklP~MeNvDeg|{cA<lE($&Hoj'
    b'WQgz?<2-v|c;yY8H-nSMZ$eM?H1cr5-j>f5&Vbz{*U%S<_}A4Z9Ify_i<zg`VZS$jGT?#nUF{VR0(^~1mbNrD=%i'
    b'6~sw)#6zk~Qg*)q$XKo3pV=lg~6l^edAhrd4xJ1>UkvFK*HKyG3}(upt5POzm92a6exD(_$(eOGr8A4x>2?pNsXZ'
    b'Z)OLSdb-`0|@69QXAEQ@$~B#B%ZD3oJZG7FmJF@R$3zpyDe@<H`;9%;QfgHHr~-E91SartTx5RHx_IJ&(TY(MKPG'
    b'CHTSQO{j06VkcB=ySyj3Wf8SHzK)61MCr8&}UWV>GKZ<pG_1S<Zt`}w>e+WIdSKahH;S+@u5WZzpemO`y^f&8IC*'
    b'r+|j$Dku{7m>}lYM-?NZ~Wy%h2d0)q~lty!a%(%NOnzr@C>=q>G8qYs<!KXlG5p4+qH6FSUSKgzxc>rv2`uK{Vm?'
    b'67Clg|1RgdmBjlnORsbe;R*CDsa}S4*TMH5Ov&qE@LOv$8#>c+XcrMJ==$y^Iml-7BwmkbfAw*yFIFZY!+fx+%l#'
    b'Vc=R3-O)Pc_@FEFnhdF5_Lyn`@LR}N-VoM2jG^A{xA7xj7Awln`A?k*mS4b`f_i4AcQ#}GDc*iYA;JiW019=?rP1'
    b'3!Sc{xQqVI5&1r{f2RBOUiA)y1MPCn~L$etuJ{J*By}fr3?MVe!A-%#;1jAV-@rhtIPfAgbPTYLv@Sxn`=<rhqrm'
    b'FDj{D!hnwaje!6PG=zQGgx3!J-XGy7dViX@poJ#xyVb5*FQ19L0#7|w=cLAI3wGxi-Ok@n^;n`ANvNQhNE+afcx|'
    b'-Y)$jJ-KqJ6|)(HdHe_T{(vI%1vi<ZUG$ofQ|th==LzUY_&7@pPD{Dq%gGQ@9m~b&#gVK4paJZ(I?9yzQG}MR?kR'
    b'<f*Yxlnd_YQd<0q(JmvjKltO(h&}XLx4SpR$KTy0o?`v2yJ$a~$x%V|T~$o{$^QB>wT|rf&?I)kbq#KJ#B!dTJwU'
    b'M9$-XIe#HU#%K9}%n@7+zPUX%Tl-*i6vJfTPJS^o}^0-ohYQ`c<x8{U5FZGc{^eshQ799!z1#$wzz@$$bWez2jOa'
    b'eSA`cs54$uWCMSf*dC+ueOGMx}Sek44>kmPor?1osR(JJ4ANOvnSl(oriYN7gIaBDDUpl#MxfFzp_$MKkav+Q$OH'
    b')HD@EO^Qh?kk+hE=NN9mPG|bOCMepVALGP8h_B_?6+__MN_W!E<9^y+jQhb?)zdup@LUsQJK5&%aea}pFUHTU{{f'
    b')kxiMkN(nq&4b)h|7I^)ii<e#^sP!pBPQ=?9S{+sq9zAVj&BRJWMwKng?~U|!!JuO>br-}lMHTWS?xmkfKa?NJx$'
    b'vEMr!KS18>?>bmQey%SZCmzqkmh6Q4;rm`MMtsL-twr$Qr<0CKcyIl*i9^`8+?DvxU_8cMuM>V*I3y10m~q$QOgQ'
    b'Aswo;3DKf|YNP9q%WaSp=mikVLk|CsPpf8yC%z?Hv&>LLkkBRemv?KbgaI=<RMevZ9^VoLZtes&qv<@%JAO#4_%5'
    b'tY4W)SOhL^F`b=3##+|PVbaH!2#?=wLyRsc9x|T1%m4Q=lsC?nwIb0i}$kp{xb;utGJj?{=Je`p-JSq#kjQVK|k$'
    b'?VSkA6y!vYYH#{iQ&BhV?vBj~%(NTf}W;;QSQdaW^<He_Kx~PQpS<24ShIkg|<MR~1=2-F>w0Ml>?Mr6ie!G~riq'
    b'I?1er4UpI(#!BKSFw3OVgM1?VKfqi_-0@ApfNTODw$)`;;&`=a!h*zQj6o$mykXbqDvoYxsTUr%U7)T*AGA{2ixk'
    b'e6$Eh9^6X&oGUc<P#wOpm4?Lcnz1h32f(H)$FI%xggnnqHNZNPUw($_Uk<#>#dgmywM->>TyscY69!ble2FmhyG^'
    b'z}0&;WJ^T;gN13&Br4bk7*(|#WzzTl6-&+(w+)6X`5@5JPVlRCy_+nIa2upu4Z^lT6DlSQwidY~6_m#l;VH~8qN0'
    b'PN0ZxvNYuesd+W+%T@D!bV&eAKOMA!pXimR!cm>@uA$r7sL5<i4^gVd1x@m?>Z-o<ip$AJ`2B#zF$TPXx5#ZKmP9'
    b'Xrp|;nIX^=2WOs!(#Iu$u(oOZ+DvRRRMKA^9t!GClCWyb{{L#nQ7aZoF1Att#AVUuN)%O8QIq|?R4|fLt%-b`5DT'
    b'u2_ySvT9ewE*z@f3zCza>8#;;Cn|4TPakzTa!j0Dmd>N(C_xinB;es^R;Vo++8|V?0h&J&X00y`-iRen_+86QAH1'
    b'7ny0I2*RU=QvM_8N5k{(XV6=RJ;ffwvE^;p7LR@%owkkY*WEm+Scmgn?wv5I8-6E5(;D`PX^N8!?9tWy>o3eAKhr'
    b'egvsO^O_8sGxmH6>K)mKs6L;S&pu2Y_4o$P;8+evlvR(_WDXa2C;NBe0l^A9fDuDD~KxJI&Oq2Io&(iHcdd^kq&='
    b'skCYSwRGys{c9`?f+?uqImtJ%E>+`zIMT7lY~PTctv%z4BOAx5$^hPj1me13>^z^#Kt5TUu1@Lyy#2mAGC8n^l!b'
    b'bZ@af10A8##_o5YmIX^}%7eW5gP8i9;o-nKmApa-3=d(yUPdqOjqVs+JmGe|L{C9i>K1Y^wz9zk}(jDn}lglrt5)'
    b'b-L!AQbEj2Uj)Oy}+Qv#IWB(v>r0rv=zMQJsdY(kz%Qj0fvFexb1F+H0%rL6rPW&p{E6fbVx??g6m)qB4>8ty#s{'
    b'{+K6^jaT0S5bLz}`An=wOHX~Ov&~aJBo2q?%{4sX7*~O!KV)ZJ$~i=M;ZycJi37|(_%2`&kNYt@FFAa^o1;^Rczp'
    b'DOn77#99(?)32m5;7wq{c}^t6&cDXRis@uFh}&ifO=S2Hn?-P0cu|GJv+&Udi47j-$iBJR_qX4r{#PDwe@{(PZWo'
    b'%V_6d%{Yg59&^d=^)W&^%0gzIOa9?^ibWHpC!x49>~|&qYOE63^pacar4%ijhjW7`%A!#=~>K$QuOD9-!JA5{)IL'
    b'ckmH57)}4Z$y_uDEhIsLM)};$EuS?i;&kF>i+*6|T;+Ye&@AnT^Ja?Ym^LJQpJEKFkl72G0m;k;Yg%w;)LCjCicA'
    b'=r^uzO#NK8C)2C3;~!?$bIgN_8i+$L^5+x$4--faBp?M2D6T@M9{fvtd`(3+ViUAE~_4q>SEM{s85{NceRe!@R_-'
    b'>bM2FQA6)T5%S9nFEYa6clpZC3pWlU=UV?)!dY9!DFSz%{$WW4<jjBP`Ue=7hf22h(C<05$7=ph7P#T~6Fzn1AMg'
    b't{w>c-3{s+WQ^#g5oVgr8K-!#<197z7fD+0l1C0CGR3jMl)VZsXg{=kHOGQLNjN*Tw-ctI-L74}{GnT%v?2#OBTt'
    b'~jSJ9lfJXe3YifYa#!ttFO3%xI3PwGB6GEwy5Fwb>?T_9E)nmXS3R<A=b@DHEpVcm9zPxFXD+#Zi$L;%$*vn90k5'
    b'^$k6=`@X%uq-e0G4jb91*F+v|}t;2?_R<Cvh`BMsap9g?9Yw5vD0a*7X<2oY$tG)}>Bb-xSdGc@KBpcQ5{_SB{4g'
    b'JZoy}BEIOD~olT93VIyWjn@dQE9%9Q`u?<oCsO8R7p*-t672GmSp{3)lZ)+eUTE{=XjI_g$ju{IBr#D2rJc055j?'
    b'k+rn)|KRuDD=|}3@*lpBWxX8yXL;N4fwN=&@w+p3sR8FdlVAHkjpqN2-+waDMO^4#xV~Y*2hHFA8`lG`U({##MW%'
    b'c0iXHkNxXzZkSQa9_st^-569#$E+g<zL{U_d|lFe^5?AppiDtGdKdp%3+elOV3(v6ZV&_m~cMW6feUocJ^ySV*ON'
    b'S@ol&nktfu+QkIJO^)t-elu0*fF|U?1a;8nmAASXz!=Ke2jWDVwd~45T`E*TlfO@%1Zf~NB|!$C5p#V{etE3ab&+'
    b'PRA<RyHgG;zVv!W{`+{}KCIFP=e6G>NdAy=wfDPvgU1f9P=ao0}-i`gtdazan2Ht}5rBSfsWL5d7Ztf56amoj%%F'
    b'UoSx$MLFoH(DU%-v4;>d9NAlVJx1ZYw_vd-gz^AJy|{+&@lu7#)t{AH<s-Aom*kulBNelh|k6{8Ff1+1(<Ig_PeC'
    b'sNDK*blCs%zueJtqDU~3Tx{-x{E?K?gH-3)*=)WL&VL@RpYLM*U(@7{!u&WLpW+8U&VlzSt~jT)84LKqPd_TS>IM'
    b'P|gK5h{VK=P%?)#1EZw|-{<D8KFbJ#+a^5{i$;CD8^sagsBCRntMa0PeyE>qnGy9Z&K_%6w9^#u;kL!vL5kSA$t9'
    b'&rZtrBtd6@xzQ-oFIPu<L9FjaQ-@z*W`xh2JYYb7X3YE;IBaOMr%zvr^hA>6hdyo`if{<k*%(wJh6cLoP>KH>ee8'
    b'>Rlg}B<fl^&*~dBZPuBCMW$^`n{>kspQnaQ2|A6PUn#&;~&0L_8Uqxa8FxNZ&^D^)Q&-bTI!}tXq4F!F`WbE2IRI'
    b'fo`@0&jhnb$qqAO02gqhCU~1<s2uvmc7W(XyrC!)wfAZ^R|4$FVo%)eULH3zA1e;1GTGG0GO_9@p&CIcUFY{CyVY'
    b'b=!&TC+LsDIfEIPmkm}7H`uk-2giw@+;(o}Y1jj)P3{J`&t<U<)gK93+DbSLP4|?`kf-ZEw|s)W2~jza0sT^?>rO'
    b'cJI?3!QkfY5UMHHVibX53C`Jq47kK%cw^XAL3P`+O`)iKOIUr+S~vzJ8en#xpYt{*+)kwE5n!fpo=xnG?(qWanwI'
    b'LzlzJ-I`lH7L)FbLTNQz~%?tH9@<@pFKCBaBpp4(?-PY(;WwIp?_TMH`vgh2WN(!0%-9ot1uT1hH>L9!N6;7D%`&'
    b'x`6dU1r>kO}vRXwvgI<^Y;_e6idLqGEbu)04WxvBPE)J)+Cjd`Y5;XiC{h4{>!wx(@r)yLg;}F~*_Y8iKIIZ}F@O'
    b'Pg~>88Ba7oHm&;RoHcX~74y-&v=Af$ETKFcU?5*1Jf3F4m(($CxVgLEi7;dW>7@E#tRTSIpn>CJIz6F%G(h1Z8K5'
    b'EmyHWc#1oy!oTO}?IDco#~tQL(mtj+vkmW4n13M<>t6ZNMMXHMkKMi*iT$Ftte*JQ$DJ$N@OiBM+A82NIeCNn5YJ'
    b'(gKi3ZZV<_TLgmyM2D13vynONH`hxu=E8ajaYeX%_H0Rj{04s1)|-`XzL_a5V6y7b9v$f;cBLGrsi&$sp>Jjx7Fs'
    b'*@+&Ilkc!)gOx?KYPmLkyf-9s+dLmJ+F5!qB!sY2TiKuePKk7XpTP5DI$KX{@8TFLB9ED=!tPHUl$?A&V2Df?wX!'
    b'B=BM}DW9INHg#HqLi*w>R$JS!>yQ4mq8_#(!$42$bg(S-};78b~J99f6_sd^qQUD_3TKF#F8-KI!2iot-k)(4gzo'
    b'z#*B%CFi=uCkg_lxEXf?R~lu=Qi3=A3^2Am-8N{na>(2ghM?J{0J9bACt_4)dkk4-wu~s;;sM`Z?*-j4I4enWghF'
    b'oI|4&r`Kbg)U<o-(9h{JM98hD`&=ag^V@q;fe7V$!>lN8yYSRos$X?jzkuQ_vgfQRe~}~kHI9jsn<Cd!T_e$v##<'
    b';z@GUvK4vF%nsa0gRT2BP#!_UV(U4_o$H~Axomw&&*kdOoOy8E;GZeSyjiVNFDcE&atO^nyJUhx9To9)i=C%?6!w'
    b'l)Hh5m{bg0D`<t&=N$Q^Y5oNa-n^`#<@wv!;oa_PI-MM^-h@Q??*TJ!7j2s#al@F?7S`UI@BxGQGH796D%Yj!zL?'
    b';H(fSGkptt*e(=f|=4F8~V-?!jJrS`A>#EgjC6+(q#&X79jEBQs#d_#9y{(H5VBCJsJVv;n0{5IP6sK9>GMCPek3'
    b'Q<Cf)7%@P96!p7yPaaBOY$?T$uDzv&$L68Jy900=2>@mti{#IdHwy{u%9>@eS4wQ9ZsE!b@L>iI5@uUV{_iV?{r1'
    b'cmX-I%CBc2kT52v-3$Nx*&|EH54_>(>2$O!$+J@c_pN_v2bw0vQ7z$8yk{Dp;t%*i1f5dO;k}+dWK2+A+lNt#mpA'
    b'1-BOGGmV~!*Eeg8I{Ea-=a#yW;nA7R?nXLycX#br9~^7#L)FJmz~jPjSS4e1iDV?F0E)rE*0lUzsqFimHOe?T$fi'
    b';f0xH81WtfT-o0!P~Je!Zn2pLk}i*9DagvSkHI!D)Hg;nNgnN)aF$(RDV<WPA~lRK9ZuVi67-Tj|9aHN~$S7X`?%'
    b'@^(BqR?jW2)0x$K8LC)?){EUX*U8v)14d%HyyO8+bU59lv@V&P_DF6Vg{sESmu%{PK<-ZNRRrYop)!RL#FiH5y_&'
    b')grjMst)JIXhW4Af$f{gb)Dk#O5Lo5-I$C$*RG&(&oilwT^{I70D5i-r@#Gb7j8Om&?m)kLTs%X!yJ6mOlFdTRp;'
    b'9;}(`TZw{c7n_HruwJU>)D1#!CMK=gOL(Qh%YW;w`r6LI{tzpf<_di?x2|m$_5tav*8P-E#d<*(^T@6nL-D9fea='
    b'ykpH+{71QGvXv6w;mTCV<lq*q_5&!>3z)jUzcr?h>2dl}DnkPvKu-trnT4TanV87jMx|MMw7@&D`J={F<X`;z`z%'
    b'!}GG)_SbFZ<cSQVAooPi#<U5eamKcp<jYJR)psi@fIPz5=p_$OYnE~1v7i_sr4<4^6N#8e2ypn4&KAV#EVdS)>4Y'
    b'ukX7f50{}Rz75;b*>)iMLE#l4b8h$<v*WVQt{!aBQPR8bgCrFg1;tm$*?uYZ-u#WEqPv1#(iMJ+G982d|#!rg7UO'
    b'sv;8~786EvE46{n|XChVh!2AG;nG7|h&ciT87VEkk&`bE*3)fX8$YPw2ondf8MzM0*p(M-D@=+MMybi}B~5%tD$q'
    b'BfrvBiT3frU|tBoxaMl&B@3M6O8B3!`Hc~{KV!yI!aJvXi&I^oN2R-{zTWphu{`46=ujm6qZQO0f#27;h>#w4&0S'
    b'p-!`ukgsLnD%o$8QEwru19)H&~+hJ9gpGb4i5^LH}0CmRL3R$OH^EZ=mJ9s8`!K&U-7f(41$eeiRhe4t^A_sSM%C'
    b'fvv+du46dJ3f>8nuuSA<r<wvJqh-EwIk4{Hha!lQGL(UeT0vi(Qs}v#`#Ohn{fCCl9OXRU;uv0PAY;OI-ED3>Jct'
    b'X57(#sV!of|WQVD^zeXVWknFN6h<~S)hit}x46b<h1i#15_a~fKBl{C_yFaaz9U|QQpqm55sTI6i2zT|Nns97hFR'
    b'l5A{~}^qgb(JeQRWoR)i)HlE<+v!tV?!cKz^HaKgRg3+hIj<g4bO?mf%5V+<tbH-@o<90PM2NC7V~Hzq)}JOekNz'
    b'TCS7y&#qOe_<h}b@pkNY^BPhpFLXS9e-7dbdlz}dqx}uxR#XQ`((2wKT(4gG>^iO+vyfYbb^Jgn2{e0*PW8BXWap'
    b'Z-kRBN=nNmsna@Xz?c<wXylWKHMyT9om*>^f@VYq%yR5kHxUF!LZkB<(rq&(EvEv<yh6*9X;?LCgZNw}bw9)}4(?'
    b'|oV~ScTcp$KB2asm#xLRwd2YUq%Y$Z81&<cT7u!zWd^Fo#MHhn^Nw>-*ClJP8@M&LDh$gmLLx6EKWGlcF*%CF%J>'
    b'5wo&~{Y1TF|d)SY)9`g{uy)N%?8}nMe$>$sFXD`DJ4dUxluq0lYyfe)!V7O(U>aT@fbQD-#0sf|!lFlI*r`7%~&&'
    b'lt?*7ccq`}%eJu+Fcg=w5*W9#Jyc1p|h!a|pCpj8mP3I1Vv-?@rLUwDO|a0ub-4n{HBvbzUX=P>AXp>&_*<nYR{c'
    b'=4f|OrV+*Mr6=|EQjvdAkoO9PWog>ySJ0zx=Ok0Uxb?40s*AazrGxlAynLQY-2(p5z1<P#YTb{Aa?mfsBs1b?Ne='
    b'5pxwXkZr8Y$WyD|JtF6_<riSA>tqvMSN6%Yru$*9jndsQFL9)+D}YiLaPinhtukFmckVc|yF1LKHI6v@ruF4naGS'
    b'j4R7lfrsAKI<)=zt#<#6Yik)`C4zt@3Taq2>jjJetr%5aYEw@;k3V8QzINpqFOuIWg9JQDUbLCx7};}eQ4?)I*+c'
    b'_{9-}4R-H(~w|F(~wg<32aE1LhtaE9OT@}!muf4YtKNdU3H;TgvnD-G(vU~kIXN=$VfOb~&V@ag=9rTyCH<<8SQl'
    b'42<*Ld8R;0+9)=T*tjU)Oe-HbStsPmQH><8tq8JKX0nd3G-0e}Z@bzhit`^ZPm4HQp9Md=@WKl)IpJd3L!>N56V&'
    b'_}*b0^i7osUuTl{aW~=Hwml{O8;jv!sskqb)j$Q~GfiXiAmM=)^U(T<+$2Z*bPGp?sIC=zE5{Au0lTf_Oyi;TRfF'
    b'=s&9up$+{3xy4$jjt;T|RM)A(o1s)2raTrW)Z#HB87r26q4(^ryxrB}yFc|lUer=H_|chB8(1M5TYQ$_-vuW!Gl_'
    b'>rFRAF5Y7<<8-?`2A{XkroE5$Tl<(8^hA3YrgpO(Qhrpb8?%vlmFg)pyw*aP4Ul$9@t@Smp1Xhet6_jq=R$K@h^`'
    b'#F`n8#St&p0^OJd7h;KJ$2IWr=S)HQ#X<_f5{;kveB<?z{OK_<sKAai5jd;<%l}9V(2dWzV)!T9})sm_H<nK~~7k'
    b'V$+sY~^3#TI74ervYAZwQ0vNMWoWo^wktl+Nw_67qzHxqSR0*(WVm%s!$&NfOzjm{<0h+YE7zb#>Rh2z?{G#?u-1'
    b'@8B?|b6&lNXBZ5F$3`FG(UDtEmF_}+=r=6XL%+Ltg$W<<`CRo*YF}_&8UF5VuTST&%9CoR$-lOD3avB7v&)r)PtZ'
    b'I}=Zn@)ryk(FyNqU8;J)K-F6Yp16VsS%;(ffDsZH?}!4@h@ll$43><;A*&SWnN9a}*>Jhx62JtMxhY>g($OZoWMo'
    b'-99Rw?dEkVh>dfq)`wqaQ}r4_>oV1I!JYGf3c4=(D`J|0NES<U#iNunb#T4%p_d+_Py>6#6PO3J{R(^wLXpPkF!;'
    b'Ev`=3CrMVIZx34>Se!`$`8h%iR{ny-l=Vs{J{mE^KkgEf4@<`rNZ#*8vd_C&0a)CVFUN=DeUC!5h((!^vc3&etUp'
    b'd*2#EWFwT}J${9a}ftp^a((7k{k7+utWY;<{@rB@6L;0QW1h-$tY~K!ZQoo3p)$>Yd)`D8l<`$M2wgGV>v}>C}(H'
    b'e&UDRS)HiZ&z#s>UuLm|Ghd8XK&1!^|76ncg|K4`s>6uKsf^ur0`1wdE;_lC+2QBw^}FG}@;H*Z7<k`9nj_0_E)S'
    b'nk=|**vHk!>tKMYx_7Q^AhD0uJ@h1T@!AHLGWy1cV)9VRHU##RLSIP^JhKjGp1JE~ydKh8I=1MVYbb^Hn#ZedRS$'
    b'MAyE`>H4(q<x9a1*-SC>$xSyLAJH62MVQh$M>BukoDIrJV13cbqa`|WNvO9;f61;rV(E3i>65c<hh!obCU83&+zs'
    b'`PhME+{G9R+mF%BmUMhQr_01udcUkrzVf2-_Bpp1y2gVd)J|ugqX&yRzgb4o=Xy(fU`MA_vMtJ{oaxI30m#UKO#r'
    b'N?zO<MQ&KeQ0u)hM+r6n0x;h{8c^Xc5V)qcE<HlHHnExX(CMQ?VXiM*c~md<nhFIhc>6?g#o<2!W*za_CRC)Er0X'
    b'AHP+;29SqI%cX?Bt#q#5jqlguGbv9)Vd7gN+KasNkn%f)UdvNng`MI|;y-K*T1)$|0>2TRw<n}~DL+LxLCcTU?Wc'
    b'?6M>>8@6m&EUwHT3}`^<)lOPtsJVSerqm~sYzkaa~KgRp}x?vc6!LqIJe^&aFfE=zSI6ou>VswUV);<Lm!08pD*K'
    b'W2va{?a+rf&LkA4H6IKe8FUY80>t<{da@F(ev4fFCgAMaX@+t{Po;ZecnQjyc0yU@P3iU(sIE|()6)J5b>Z=<GJ;'
    b'~CoEpMSO<2IP@kOz)>)a!Q>t&i%0lS@6w$4&G2-p&y0t$RKQw+lOnT%juR}ZWA1>HMd>YB;8JFM}cKPYvgt)iw^f'
    b'k(OucwVwFX`N<^{I;TzI>KYUFF%OQ}$nHj%4hppwf0`Lvz<(TZ}yK0giqB@V^{+_lEMt1^F9@Uv7m%k}nb!$Co^O'
    b'3p?lsN6B?;Sb-Uj?g7`4|K?RHCT7MlQR30bs+qC_i7Mr$7D6bbnP{8g0equ1dq*4P+r$>j0Pn1xB6)!L&?;6D?yE'
    b'*(B`*^DGJP3GxybMOh3XNeMF~c9Qk@0=Wsu{UW~q6^zZ$O5hQB9_&9Q)7F0MRy9dci|EPew0shjFV=TcsOBhu5Ne'
    b'sa@bA8ro(DS&nIq4xLy{x06GOMZ@IxdN)EJTdF2=|`rZ-kuj#4kD9_Yl_!l-Tr(WzZCY~pK~{eFYboGJ+cq_qHC4'
    b'luz6}`&W`8W$zDQw_+;az@YPsQI|MGApnUwhYLvggucR=B`80Of)r1ZP^<MXaV`4mPj|lY3MUx{-@!rGN)2ZI2?#'
    b't|8;)TBA*#J8|R_B@_{AlArJ_^8xFSxDs5b`PT_z&5=Wrp>{=QeWm-5BI~yOT^jzDs&vBEDH4&#lA<D70_~(n}aF'
    b'2TCZ9;OIyY;a;zCc@f{<ji-WiuDGaaMRw8tW(_)T4t*U@sA8@w_1Qy(0D3!jn;paXr!d(k3j5QEpzAr%TbFN+)WG'
    b'hYroMkU@@Yk^B$gwg?V0e_a5x&etG}n=`ej;uR7dxCs}t3K{UfUGfN{Rsb$uxuQX-O?9+1lo5lz9s7uJXFaK}F2b'
    b'0A|b`V+4EHW+$X>!6wy5~t0rOnh*#5Ao1ii}8Ay%W?znHF~_C{OLdMEe(XcxJ_BMAN^CvXsg9JwsxHp`DNw^uO)x'
    b'f0KXO7$CIuy<CO30T9iro4~7?diQkxix+clh?vTTvL1p%@kLs)*Iu;|1gO#PK&YTX6kK2Af$muczT?Pj5#YHvZ7Z'
    b'Xl2C4MvZ`O<n=*o&@Cnj!Ccuqw9#=cH?2i!Wnc8<j3~!Gmn7;<jRc?)jB<6!Z9ed!F+c#_7_AuM}@&Z5M^!h;P*~'
    b'z<$MhI#v?ve<gQXApHHG<yS{q;@msa;RX08esP@efjxA(@B`t#b#rf>f_^i8c9ZH>hwNY04SOMg?b9&qr5Be~<<J'
    b'k6Xsx5fFKNm_d5-#(K2?|>b#dME7{|?){#qC>&4@N5TvylHK|GFkVjff8?&)KBM)Uq59#*t@*{^?wOA24I^#|su#'
    b'Ct_I-p_L&unPN3S6I@2Sngo4CvQ7&3ky=)Zvn46%f=|9@1L}vnp9wp#80E@i#i}=buY1;e*b@99J2WAt$*qI4=LT'
    b'YWLFf{<URjSysxIw8Yk4%NLo5`DD}V5_<T<O)C)O#$<A2$pTTeDKGvo@yTbS@VQl}2>zB1H=J;pwY1%dCBJ7`y(m'
    b'Pur*L6QOU1|MqFg}@jH#x|Td~>Mm{|)Z%ws1~K_kVDoX-rDmr+@gn@jB;T;_FtNXZau1&y4RWB_8mYu!|`3IcXdH'
    b'>@v|hJBgS7SH%0hAINDXGd0KiZM|;rE7xr-N`wE(?!v{3*oXGnZ6Y2N7E1?;msw2h4}|0PpkPiQ?0~%GC;W-uMrG'
    b'e(>{EP8a)~d*fX9IFmDW#q3$ec+d8$Rcg{r?Nd!R?J@B9)^dT3-_1I{C_4t^p0jdA_n7vRNHW_2;g^H*H==ErBHL'
    b'C90YKWcNGlQF&@g~Dn4Quf`a`UuCl4*#U{u1^^8(ebIh`iOpSZa#K`;<$q+H3+YM)`H@HE3N!ZF%JXh8wi)eS(`%'
    b'nzJqOj#801lX9ML4MXeGt1K-9f50NnRi#6So5BqIu#Hks0?*&R;bZ&g$_tzi5{<`QSt`pblI0*aa!H(rp=$C2565'
    b'?Y|o(Nh>yfX&l<ZsV<Y--y>e7jGZVTYyG*Al;x%lNhx=>O;?PX~-=Qeh48@(2yttK$8_gzi(F*3cKDm*H1?U%~wy'
    b'`*`c#GF9AHdWDyG=sst4hT^+#P1O#{gW6ZIkj}-z4B~4Mu5u^*N|Q&yW5UOuBQuk+z*c{h(tZoxQr@~s{&$L}+U='
    b'gCJkHS#D=1H8{aWkKAY3+`x3CCt;<$}h<zer*hUU|8xX5RECiY!7PKop6S5|1z#Q2#Aq!AyGdgv5R<mKok-x!BHb'
    b')?MNO1$=`iN2QM`^uJh%iY_mZ{Z-Mwd!p&;#k7B<C1W_QIrnF@%PTvA^%O})zf#ePD{`2P{TR?$W)gOIA)|HGvaa'
    b'I;w7xKU%P%;k_dfwAgyIRoj0E<--KP5T6TOk?1#NK{K@|@ea{i%r|*wG(nWsFKw%H;zrnV_nfShF=`Hf(z0oM5cx'
    b'KMk3_9mqk7<$r(<Ib@4|OkuMIyc<0BFgpag6E^Z{I=j>L=p05Ai)M(U{_2x!mfB7~u9))w9r>Gj2{RM8jKz-uq)+'
    b'hKJh)Vtn2oJWTfdymh>;kPlwYH9Cm93XDD_UgU)h!v&C!KnK^I=%C;`ZsOb7=V+0O_4Cs!ZWMVb8qIPHoZsv`N;}'
    b'8tc{v?~Bj?}!7V>d3p*I0?oc65l7tRx3dV9`d{TjZqb3{MZRyGmui?H(*s(<Z2>mCR3N1u8riTka}GUF-UQ?rNoq'
    b'Dyub0XD+;?H)tt+LN1eKO^E%arxqM@NaCaKc@%#zGjZkM|R>3(pRNCDb@#+Unko-+6x@~zQm?+>@W5E`Uw}b|8BG'
    b'a1h-Me-VyWqsqrfDm|x~Sp@;Lmxs3QD*moI4s&8R`x~)($#kha5S>J>4xy=wKT*cw7{dd97di~Zd88`y2F8}@s{<'
    b'KcFnUVOk^xm09xUF?r#NT}Q@ltXe>zO!GK1|CEDM8W;ywQ}OnxMLvcsX4a_9ESmaqv)m9Qoregpfbp_^KeSbLYd0'
    b'DDSb}K#2Ss>(}<t_EF5?Q~<&Zt)nLX=FAI9#TPljKbAcD<T&Q}a?7Ct%!`sf8}XZUY!I7+#Ky$w`c7~lxpwu2(0X'
    b'JmT!DDR#Vgkn@E%Ue3y9aD=R^G>#AWaNa(V#2*zcF2ui@AeT`C*~JrurMx*PK$@STPHC8PZh*@%C+R=*q$^eS(|_'
    b'0VfJhjx%(EbsP%N06`2tY3+5e7j8Z3al&H$ddQ)1H3+9LHXP6yMG5mK2zr_63)$QN#arRhpiv6LBIUkp0Hs6<}7P'
    b'X#{Gg?g~Y?2o{>xS4!*Dm)ZjY4d&g~YK3KS=$?P`9;hx?l^m}!Q5&4zAr6?VQJim<)lA^rdufFfm-zy)K=saVcQT'
    b'!e2O|3l58TzwCyu%0WKQ68zUWW<RM18XV{px2Tpro?=9K{unx|FZSy71*;8Nhp7-@1!<*6%$LbpalB*2hUVT<<jg'
    b'Y7fRs#Ad+@)E{wq{s(l-lW`i#XYicYf3$QUe>W=Ii5I|P!6M3IQugDgI7;P(@rM|PU-AZ9(f&r|mvlZqcz!MUFPt'
    b'2!sXmOr8{;_iSANM$ls}o2+Hrz-OnfB_9-$DyTA?2SzRU);X*;Rl{Y`Io--jH;W~@(zzSHwBdx~+(mKm|f{M&VK#'
    b'{i!&VV_lk`VGS!>Q51HH#aUb#<{0Tzk&EU3SJjl!_V@0xFr$x!`MFUVw}^ur2A?ShdT9f)-cxTc%!`r-mkt|LmvW'
    b'O*_eDCg&3@UKWaxJ39rI29<=8><v!(Q4h*f0#JEWFy~#s7C1YV)JpS&*KiB0m@dXEw-$$#*;wr{x`W^msv_HgB6A'
    b'nL2`{J+jalLi^nOKbXqq|O1F@F8gnmiOQdmTl5NoT5~90B-h`!lTweoVh_msK&JKYt|2K<*_ydnr!eFLnF{?l1Yi'
    b'?f~-I9#8RGhXviPZBP6oFHU^g0sSN0o_-wdzs+nX{_Sw<HD@T^b=oZmzfYC!=fF5SkFKDy@||^w;po3(oekL=x>~'
    b'V9RBs}9VmIc=pd~vF`t0SqsoSvMMO?bUi+(ueSd+e}xX@2H9j=G~%HNV5xxtF|qC5nLsg6sACh_$(-P}ODB=?tCQ'
    b'GV``3qhpsG<Wcm-j{09p>mX5%T7}r1MM`T*Pe`ibF-uway)bIED*X3tX{Pl=WdPe3$A$YfT!tH4?*;pEa|&7n<O>'
    b'?x4j{J5ykh?72CAXe&ZIEDR}?*1IxEk-2Ya3GvT*gm+C+-O#F0N3IAW44*ybYpbiF?K42c~D|)S|zD3Fa)$cIr7K'
    b'0m{(VZAU^>R9vyIp`DR9Le#5do&-f-f%6IC>w3I5ECoOI?L=m=&<#DCA?Mq)IjVldHH{6733D-qWRe4@OEpgkQ@4'
    b'yo2!hAI!-X_xf;}i~Q5&m6RvHqV5dETNi6ZQhxnuzAfLK;Xn9odmaTN`p2su;XJ<og8eacK;`DsPuMS%pIMO{IXv'
    b'dsg#O=JDSQp<Tr|`AA_g$<`+{=F+qvpx#3NZCW{R}&$&4>4{IILFp3K~a0AT&JWrOe^iirDf#(PUHSC&S5i?r%d7'
    b'J%VkZ_*0;=VxJLD&ifi8si@!Z*F!eH1DfU>wu<lGG|H^V4;&NA`!$htsb%PGxYapBJUIEtBD*Qs`D`WN;k#d4Wj+'
    b'YO(AsXHP!pE$j^&}fP9HuPIkzQz_6Q?SD5~{-iJ<<CH-A^s5C?ja>3KM2sjIoJ>ON(p4yCP;&GU=U6JCsZQRDyR8'
    b'J(?dmikIyFOFDVx8**FO$OlEpp)IM)*mi4sHI7@rer6+(qMm>J!bYO@f^o_^DpLZvKXa73X^A13G;4O(*fcly$wL'
    b'{r7Z=%OjjmYm_hfqg|=7%x$m>VmC}aM}OY%-lsY#dWISl*Ikk9uZ!^&)1Lno<C1J4dXw^+=f3cP{4J7hq4!kflkc'
    b'E9U#fG5F^-ydzL5QxRM@)#p9Y;Q&1hfn>rLXF6mofTf_VOxBwQLn+`0GreHapptLK(d{lI`q%1`y+yGHXA*y>B`Q'
    b'S#ODPzdOnH==K#htEBzro3YgjvOlJ$E}e~ywjGhv7}!PT{!58_fv8#TtW3N1S{Jh2=kZ7w4k4lxwwCk{n+`I_+cK'
    b'~@MYpaGZt)_0|R#Nf_GwAmuD;Y$za_pge`NTIDzMVdCGU+?@9YkY1rC9T33P#PGNqAZ@7~`tmD-O;@#)-x=Zm<wc'
    b'F=N4|NH4625LCZ_RyNm*jka^o}~01Mwp%%WzU0@t{{<`#WZXq0f@rd6*5Yig?FP_3xGnb518*j^Z}R&pVH7;s>x%'
    b't}&YdJISSj0JI;=cM~70FW;)|IG}aRy1WnfwGZvMh387?Un&7`&c{xp2KF}p-FwL(wpwe-GY-Aos=eY1)fw@gN9T'
    b'}F#~Sn?SDUBDNJCFA9WOHhes!bZDyr8J_tr;Zl=3dwYboE>ZqXS$zmsic3eLYK{F7Gr{mJzr8_3VXduC54pZhDT-'
    b'{1XWejD`U)A+L#Ul}y({6%%JjjUy;9@eSABg8B9Tg{8kYrmW1U|`$itIDDuy(UtLgzvf_NqkeL>8&G}uYuei^5>r'
    b'lefNoY6$h&BVt*}6dZB^!misl)6Z-1=mW{HQKf&f7q(=>RY?H_H3;(Z@u05X0Yz=P;&EOa+CMHqMV3+80+)Xt?NV'
    b'+k88e`1PxP?lGsazuMV!H54X+|iFOATVPyV6uHO;gF`ROh%Smn~%^Db?h79)IoM-rxS#_pP<wwcgvao;P9qF>q;q'
    b'3PR?m4c`xl$hUTOWEktCxh949lNrKaeG$J`xNdMC{?^#=+HA<%wFc1`^!VqJ<fC|>#<nuhnF-V$++%$g<Mo~7L9K'
    b'0e-hk&NC0Lk|zjJ-kYw|go3}upUbXh0Q<#)R@5T~hU?#8@Ky>C46cU>1^+0UkxrNkkgR1@mfBJY(bnH4kH;8Ob|t'
    b'k<jRQMnItU=kK|1q-W9fA)Ut3ztgdtdSpEXMTx-Xq=Pdih@MRJ>3?F_gz;1cPja^5>?LNeuJM>cEX<sKb+ByyzIh'
    b'=rn>-AC}&h>VnEJS^zDS-_Wh_+Hu;Q>I+ek2`|AGf9oR7LtTKIoz+;y9$x_&r2TFX+Fdr82QdP`<!(Y-O*rgGLSI'
    b'KJ;8K-WD0LI|DKn={Fq%Xl0|66*~RR!%^33TRS-EPjfJqvQ}V;lJe<gMXpD(fmaxNEbnLt%(7%Za`GBQgSZPfy@)'
    b'2ccJPB!!zme$rLiXJG>|^Bq^l|9;XAq+Yxhs80Ljd6k4bvbFL4@45ap3xb(vswx1SNKlnmO<tujxy^RabD?!A#{p'
    b'0`(d;WnzR~OAb44uhRQ;AYtRvwsB>vCQ?8~zl=NP5AbMfAO);HRKmzKUVase(|_wTEm|I){Q5>HT&<xjqs2zN);L'
    b'2;QO(#Lotd;P#VIs-ki^zS>fGa3I0(mzf9zS|2d$%j;u9@>Tfy%ETW*D1czK|NMg<;lEHT*12lIIMaeR#~uXw`Qt'
    b'oqTfw&+sJ$86!ItBj)~*FT>cZ`;pd#8ucv)#w+!pTbAG-L<2>UwTk&45JyAC)r@@5DO_;R}9>xBU({Y(RFh$Nbhi'
    b'I?XJ+33(Az=4uyjQk##XI7%ODc&^6_rZ!@q0na^Z>k1yN7WLK4t6P(!VrGw`aZ4%m&*!yqHdX;ePUE7)LQr?c@Am'
    b'lzcZMj`X*3ii_xXzAWix{musiQu?(&{!+z!mn0^F`6$`IM%I~$6sj{GH6uG@IwnF8JT7c!J(G>(U!E-|5m3)d;)$'
    b'<nb$iD1cRIuSlyT#L=N#fqCc69*(BB=I-Ug6o<Gk@Z+&9g?qkPVkS<k~d6PX?&&cdd>V=nqx`F2qYz8jT|Dq)<{<'
    b'>rKtUrgTO5^h|r+m(RNng+Y~$k%+M)t?HWO3&&OyNK_RjuO}6kt1TBuS+cV1a{b}ZVxf8f95co`NI&y1o9M}z2?R'
    b'9Baakg6kt!8=IzNx`?Am3tRUP(o$&zmRW<a_nntGhiWB1J^@GTzEjm=vFokD-$~ti_p}lxcdG{Rhv+bEFV0n7s@8'
    b'5_a4>i5tv0iT8tyhm=;M>c`mS98EGLom=zT3H&{2wDHW>;dJ43`ag;yk7OKfF5WPug8vj8E(I`rk1=jwYKLIj=L%'
    b'kmuS+?5zZS7qmVt6ZhY-J8+6THV$c^Q<+d~TT8#vP&<t0lOD=Tjq&@A>oO&tLkaspo~&N!6Y^AEyfqacShD*V?Ez'
    b'7s9oNxguPpMgZP;6?M|@d|9`(}SU2YeMW7xa%EdscOR=#hx;Cgfz<MSJb6v?X_D^}P`y|?5H^IQFu+y4n*UPam>9'
    b'qgC;59)$8QP6CwF$4Nb%_W=l{_dpO5<g%$^pOqr=f5%!JjcAPt5|#k^V}=azYn<+4sR%c9H}+gkni+}g4=TVqmL5'
    b'nr=ftJ+#U-x;&7ij>tNhI?u+^u<Ded&%JT@~sAwtejul^?C12=}59kU7YpPYW$S2qOwJY;|pLDR^SykeL0OIKzf~'
    b'wFj?d|sD|4|6*BA<O?%cmUIV8!1U9}ZD=`lxAg0u6Vz{G2h_km{8lL*Nts`(ii<{XH@Ei4Ww&$X|=~jslz{${@6='
    b'ZrN6b0PQK`t1poW>y~SkVgEcfEw=*qrFlp+@Z9+$Ho;ju|FfnZdPQbX)QbG;8$Z44Ff7lX*KLPiGBC8u4(<C#ToS'
    b'_%9qc)>8Tu`_`K~VP8mXqH)?4z0x|A{=6_fNe{-1GDy%g8SmaTDwpSMD90r4^_&tgT8XO+SKJj3@*a-u0adC9$2)'
    b')`2$Nac7tY%0U`<J$(3(Qc5FD);yQX?)A`6z<jwpMhvDH2<;>HsV{^c?Pg|2lm<W0QTXSQ#_ZqrAu|HKIH2kQg}{'
    b'q@u~h!;&KiNp@%;d<y*22T;ST}tk-x~*_H8Fuk8n+FvdMiEn#;yxEA)~`EiGmhU9r}G&%};FRI*!`siO<bFZ93Jn'
    b'ebCBIL&=C~_qLc$@CFC1FEO*`2P8_3dWq%{nvb1LYm)S58fEE&6Hs>U=KGBNybI#JbCiE3Cshj*;DWLw`!ku5!P2'
    b'yw}WiHX4`CyuZ!G1;ju0bx&W2>uI%$^D&N3EZ=>L!nnWodRYxlHsIbU>%)Ff-YJ%cUG`bB{yga84vp1Guzz-Jvo6'
    b'Fzq><v80bz)*c^w@*HrZg)h3Xa%f4qLN>qppee!{QVj`vE_t<cXKZH-;rCm*=JCEXi=U1hH#UC3GHp7<BghY1;Nx'
    b'x~pn96JoWy4iB+Lu>$zi_EtG_?xd}T#x!{VxdC^<FuF0bYpyqwL7)|_;>o2%NNiuO~2%hVPOZGtF!)XP~-dr$Vqf'
    b'qg%R<W3t!y?9>?&FvjqEFOska!`ZZR5oacb*3<V#EH{W1yg75zaI{_=l'
)

if __name__ == "__main__":
    main()
