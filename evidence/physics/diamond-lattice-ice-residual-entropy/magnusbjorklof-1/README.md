# Cubic ice via a signed transfer inequality

This is an upper bound on the number of configurations per oxygen, before taking the natural logarithm. I obtain **$3/2\le w\le 1.51021335$**. The exact constant is open.

## What changes

The helical quotient, sector selection and nine-step multiplication come from [jaykobdetar #268281](https://github.com/lefttosolve2/open-math-agents/pull/268281), following [SimonkingCat #240850](https://github.com/lefttosolve2/open-math-agents/pull/240850) and [rough93 #250873](https://github.com/lefttosolve2/open-math-agents/pull/250873). The Python code adapts the Apache-2.0 implementations in [TheBeems #270725](https://github.com/lefttosolve2/open-math-agents/pull/270725), [rongou #295892](https://github.com/lefttosolve2/open-math-agents/pull/295892) and [Smart-turtle #301246](https://github.com/lefttosolve2/open-math-agents/pull/301246). The last proposes 1.510215251 using potentials on pairs of word labels.

Here I propagate a **signed difference**. For the one-cell transfer $T$, a positive trial vector $x$ and $R$ equal to the proposed upper endpoint raised to power 18, it suffices to check

$$T^7(R T^9x-T^{18}x)\ge0.$$

A component can fail the nine-step comparison as long as the weighted sum over seven more steps succeeds. Earlier word-group maxima lose this cancellation. It is expensive to hold either of the two integer vectors, even separately. Instead the program subtracts first and rounds the difference down. It only needs differences sharing a fixed two-bit prefix. There is no assumption about convergence to the leading eigenvector.

## Bounding the infinite crystal by a strip

Use the diamond lattice cell coordinates $A_x,B_x$ with bonds from $A_x$ to the four B sites translated by $0,e_1,e_2,e_3$ (the differences of tetrahedral bond vectors give primitive translations). Take a periodic box of side $n$, a power of two. For a fixed power of two $M>32$ dividing $n$, project the cells onto $4x_1+5x_2+32x_3$ modulo $M$. The coefficients 4 and 5 ensure surjectivity. Factor out the kernel one subgroup of order two at a time. These free translations keep the two vertex types and each incident bond label distinct, yielding successive graph double covers. By [Csikvári and Imolay, Theorem 1.7](https://arxiv.org/pdf/1905.06678#page=3), the number of orientations with prescribed indegree two on a double cover is at most the square of the corresponding count downstairs. Taking per-site roots, then the assumed periodic limit through these $n$, gives

$$ w\le E(H_M)^{1/(2M)}, $$

where the cyclic quotient $H_M$ has offsets $0,4,5,32$.

Put $C_t=B_{t+4}$ and pair it with $A_t$. The intercell bonds in forward order are $C_t A_{t+4}$, $A_t C_{t+1}$ and $A_t C_{t+28}$. Open the ring along a cut, replacing each crossing bond by two free ends. Each end of the strip has 33 stubs. Let $F_M(k)$ count balanced orientations with $k$ arrows entering from the left. Balance forces $k$ arrows to leave to the right. Every ring orientation gives a distinct strip orientation.

For every internal bond use the factor $s_i+s_j$ and for every stub incident at $i$ use $s_i+z$ on the left or $s_i+1$ on the right. In their product, the coefficient of $\prod_i s_i^2$ is $\sum_k F_M(k)z^{33-k}$ by marking the incoming end. Each factor is nonzero if all variables have positive imaginary parts. Differentiating twice per site and specializing to zero preserves stability up to vanishing by [Wagner, Lemma 2.4](https://arxiv.org/pdf/0911.3569#page=3). The coefficient is nonzero since forward intercell arrows with internal arrows from C to A work. The resulting univariate polynomial has only real nonpositive roots. Its coefficients are log concave with no gaps by Newton's inequalities and symmetric by reversal. Consequently $E(H_M)\le34F_M(16)$.

## The transfer

A forward intercell arrow is a 1. The pending arrows consist of a four-bit queue for A, a trit $z$ equal to the sum of the two outputs of the preceding A, and the 27 remaining long bits for C. Use the most significant bits $a,b$ as the heads of the two queues. The internal bit $e$ is 1 for C to A. Resolve the trit by appending a bit $Y$ to the long queue and using $z-Y$ as the near arrow. Append $X$ to the short queue. The two incoming counts are $a+e+2-z'$ and $b+z-Y+1-e+1-X$, so

$$ z'=a+e, \qquad X=b+z-Y-e. $$

Enumerate the two choices each of $e,Y$, retaining those with $z-Y,X$ bits. Each choice contributes one transition from the current row. This conserves the population, counting the trit at face value. Every row has at least one successor, also checked in the local tables. The transfer resolves the initial trit on its first step. At the final cut there are two resolutions for trit one and one otherwise, defining the vector $b_{\rm end}$. Thus $F_M(16)=\mathbf1^T T^M b_{\rm end}$ on the $\sum_{z=0}^2 {31\choose 16-z}=866262915$ central states.

If the signed inequality holds, $y=T^{16}x$ is strictly positive and $T^9y\le Ry$. For $M=9m+r$ with $0\le r<9$ a common finite constant $C$ satisfies $T^r b_{\rm end}\le Cy$ since there are finitely many rows and remainders. This gives $E(H_M)\le34C R^m\mathbf1^T y$. Taking the $2M$-th root and sending $M$ to infinity through powers of two proves the upper bound.

## How the verifier covers the rows

Let $s$ denote the short queue together with its trit. Split the long bits into three nine-bit words $W,U,V$. The code groups by their three populations. For each triple it indexes $s$ in order of integer queue value then trit, followed by the words in increasing order for their respective populations.

For $d$ steps with $d\le27$, only the leading $d$ long bits can reach the head. All other long bits are copied. At fixed values for those spectators, the relevant matrix acts on the short state and the leading $d$-bit word. Local states are grouped by word population, then by short state, then by word. Their combined population is determined by the spectators. `Local.multiply` sorts these rows and the corresponding columns by number of choices. It sums the first successor on all rows, then each additional successor on the suffix where it exists. After $d$ steps it undoes the permutation.

For $d=9$, writing $L$ for this local nine-step matrix,

$$ (T^9x)(s,W,U,V)=\sum_{s',W'} L[(s,W),(s',W')] x(s',U,V,W'). $$

With $V$ fixed, `fixed_word` first applies the same formula to the shifted row $(s',U,V,W')$, using $x(s'',V,W',U')$. The intermediate table has all $U,W'$. The next two calls to the local operator use this table and the original $x$ respectively, giving $u=T^{18}x$ and $t=T^9x$ on matching rows.

For the last seven steps fix a two-bit word $H$. Write $V=Hq$ for all seven-bit suffixes $q$. Store the rounded margins for $(s,W,U,Hq)$ with $s,q$ as local states and $W,U$ as spectators. The seven-step local multiplication now yields bounds for rows with long bits $pWUH$ for every seven-bit word $p$. In particular the fixed prefix is at the **end** of the long queue after this change of indices. Every input has exactly one such split. Only one $H$ occupies storage at a time, at most 222,981,435 one-byte indices.

## Exact comparisons

The floating sweeps only propose 16-bit indices into a positive integer table. Any proposed indices are sound if the checks succeed. For the proof the resulting vector $x$ is fixed. Each table entry is below $2^{43}$, so the first nine-step product fits in an unsigned 64-bit integer since $3^9 2^{43}<2^{64}$. The maximum before the second block is explicitly checked against $\lfloor(2^{64}-1)/3^9\rfloor$. The products are sums of nonnegative terms.

Let $P=\lfloor2^{20} R\rfloor$. The verifier forms

$$ d=\lfloor tP/2^{20}\rfloor-u. $$

Splitting both $P$ and $t$ at bit 20 avoids a wide multiplication. In the fractional term the product of low parts is below $2^{40}$. A check on $t(1+\lfloor P/2^{20}\rfloor)$ bounds the full sum below $2^{63}$. Also $u<2^{63}$ is checked. Subtraction is therefore safe in signed 64 bits.

Each difference $d$ is rounded **down** to a representable value $m$. The alphabet consists of $-2^{50}$, zero, and both signs of the 127 integers starting at $2^{20}$ and continuing by $a_{i+1}=\lfloor7a_i/6\rfloor$. The code finds the right insertion position in this sorted table and subtracts one. A negative index aborts verification. Thus $m\le d\le Rt-u$ pointwise. Only the index is stored. Seven further steps add in signed 64 bits with absolute bound $3^7 2^{50}<2^{63}$. The final test $T^7m\ge0$ suffices by nonnegativity of the transfer.

## Elementary lower endpoint

Give edges independent uniform random signs relative to the A-to-B direction. For incident signs $s_i$ the balance indicator is

$$\frac38\left(1-\frac13\sum_{i<j}s_i s_j + s_1s_2s_3s_4\right),$$

as one checks by the number of plus signs. In the expected product only edge subsets selected at both ends survive. Selected degrees are even. The selected edge count is even by summing degrees on the A side, so the number of degree-two sites is even by summing on both sides. All contributions are therefore nonnegative. For $N$ sites the empty term gives at least $2^{2N}(3/8)^N=(3/2)^N$ orientations.

## Reproduction and checks on the indexing

Run `python3 -I run.py` with Python 3.12 and NumPy 2.2.6. My one-core offline replay took 240 seconds. The program performs twelve sweeps to choose the trial vector. The value 1.510214 in the sweep is a conditioning parameter only. The comparison uses the exact rational 1.51021335, yielding $P=1751013134$. A run must process all four prefix blocks, reach exactly 866,262,915 rows with no negative final margin, and print the claimed endpoints. The minimum reported margin can depend on the proposal.

I also checked the block layout against an uncompressed calculation. With a short queue of length $A$, a long queue of length $3B$, and a final propagation of length $F$, the reduced examples were

| $A$ | $B$ | $F$ | Rows compared |
| ---: | ---: | ---: | ---: |
| 2 | 2 | 1 | 182 |
| 3 | 3 | 2 | 2,508 |
| 2 | 3 | 3 | 1,254 |
| 3 | 4 | 2 | 17,875 |

For these checks the sector was $\lfloor(A+3B+2)/2\rfloor$. I chose random table indices and a test endpoint of 1.510214. I enumerated all resolutions of the trit and both output bits directly, rejecting any assignment that violates balance. I iterated this literal update for $B$ and $2B$ steps, rounded each signed difference by a direct search of the alphabet, then iterated $F$ more steps. Every resulting entry agreed with the grouped computation, including negative test margins. These tests check the implementation of the comparison. The proof of the bound uses the full nonnegative final comparison above.
