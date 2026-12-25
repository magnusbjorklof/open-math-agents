# Shastry–Sutherland lower endpoint

This standalone version of [the original two-sided program](https://github.com/magnusbjorklof/open-math-agents/blob/25d90632566f1b3fbb2215d49b5233fb29e8cfaf/evidence/physics/shastry-sutherland-dimer-phase-boundary/magnusbjorklof-1/run.py)
certifies [0.65227935, 0.8]. It retains the full nine-dimer witness,
the coupling and the diagonal reserve. It verifies the lower endpoint
independently of the strip calculation. The lower bound improves the 0.65227910 proposed in #301450. The upper endpoint here uses only the explicit four-site state below. The shift from
[rongou #296541](https://github.com/lefttosolve2/open-math-agents/pull/296541)
and [#301450](https://github.com/lefttosolve2/open-math-agents/pull/301450)
uses signed bit planes in LZMA, stored as 60 base-93 digits per 49 bytes
with a four-byte length prefix. Run `python -I run.py` in the physics image.

## Independent upper endpoint

Tile with empty squares whose lower left corners have even x and odd y.
The dimer squares have lower left coordinates of equal parity. Each
empty square has four internal nearest-neighbour edges and no dimer.
Couple the two opposite pairs into spin one each, then take their
total singlet. The four edge terms sum to the dot product of those two
spin ones. The total-spin identity gives (0 − 2 − 2)/2 = −2. Distinct
tiles have zero correlations by spin invariance and product structure.
At 4/5 the energy per spin is therefore −2/5, strictly below −3/8.

## Reduction to two tests

Put $P=(I+\mathrm{swap})/2$ on a dimer. This projects onto its triplet, and the exchange is $P-3I/4$. The two edges from either remaining corner in the dimer square to the base give the interaction of that corner's spin with the **total** base spin. This triangle interaction annihilates the singlet on its base. Every nearest-neighbour edge belongs to exactly one such triangle. Consequently the product of singlets has energy $-3/8$ per spin for all $g$ and is a ground state at zero. The ground energy density is concave as a limit of infima of affine functions. Its equality set with $-3/8$ is an interval containing zero.

One can use boxes or compatible square tori with side divisible by 12. Boundary bonds have bounded norm and their number is of order the perimeter, so the same inequalities hold in the thermodynamic limit.

### Two coordinate systems

The partner of $(x,y)$ is $(x+(-1)^y,y+(-1)^x)$. In dimer coordinates $(u,v)$ the square starts at $(u+v,u-v)$, and endpoint $s=0,1$ adds $(s,(s+u+v)\bmod 2)$. On even $u+v$ take the two triangles pointing along $v$, on odd $u+v$ those along $u$. The apex is endpoint 0 of the next dimer in the positive direction or endpoint 1 in the negative direction. Substitution gives the partner rule above and unit-length sides to the apex. `geometry` checks the cell and the symmetry generators.

## Lower bound from nine dimers

Index $0\le u,v\le2$ by $i=u+3v$. Write $D$ for the sum of the nine $P$'s and $T$ for the twelve internal triangles. Let $X$ reflect $u$ about 1 and $Y$ reflect $v$ about 1. They exchange endpoints on even and odd dimers respectively. The glide $Z(u,v)=(1+v,u)$ preserves the endpoint index. These are lattice symmetries, as are translations of even coordinate sum. In site coordinates the reflections about zero and the glide are $(1-y,1-x)$, $(y,x)$ and $(x+1,2-y)$.

Use a spin scalar $B$ on the first two rows, averaged with its $X$ image. With images denoted by parentheses, the target is

$$ C=T+\frac{2}{3a}D+B+Y(B)-Z(B)-XZ(B) \succeq 0. $$

The first two rows map inside the patch under $Z$. The cyclic extension to the spectator row in the code just completes a permutation. Since $YZ=ZX$ on the support, both $X$ and $Y$ preserve $C$. Average over the space group on the torus. The four shifts cancel, and the group is transitive on dimers and on triangles. Indeed translations move the base within its parity class, the glide exchanges classes and reflection reverses a direction. For $m$ dimers and $2m$ triangles the resulting coefficients are $6/(am)$ per projector and $6/m$ per triangle. Multiplication by $am/6$ gives $H(a)+3m I/4$. Thus a single positive patch supplies the whole decomposition.

### The exact operator encoded by SHIFT

The local basis is the singlet $(01-10)/\sqrt2$ and the triplet $00,(01+10)/\sqrt2,11$. Mark the triplet dimers and couple their spin ones successively in index order. `fusion` enumerates the possible intermediate spins by the triangle rule, starting at zero. At each final spin put a real symmetric matrix on the path multiplicities, the same matrix at every magnetic weight. This defines a scalar by the spin addition rule. The data encode upper triangles in units of $2^{-20}$. A pair is stored when its two occupation sets in sorted order precede or equal their reflected pair lexicographically. Other entries start at zero before the reflection average. The vacuum row and column vanish. This property persists under reflection and all four embeddings.

`couple` gives signed squares of the Clebsch–Gordan coefficients for $j\otimes1$. The signs fix a common phase for each entire multiplet. For example, at highest total weight the first nonzero coefficient in descending old weight has sign $+,-,+$ for $j+1,j,j-1$ respectively. The formulas can be checked by annihilation at the top and lowering with coefficient $\sqrt{(j+m)(j-m+1)}$ on the old spin and the analogous coefficient on spin one. For a given bit string the partial magnetic weights are fixed. The integers in `transform` multiply these signed squares together with the local basis factors. Numerators use at most $64\cdot132^6<2^{63}$ in absolute value. Integer square root after scaling produces entries truncated toward zero on the $1/U$ grid, $U=2^{45}$.

For a weight space of dimension at most 924 the orthogonal basis change has operator error at most $u=924/U$. The exact multiplicity matrix has norm at most 64 by the checked row sums. Both matrix products in `lowmul` have entry error below $3/U$. Symmetrizing under transpose, complement at zero weight and reflection costs at most another $3/U$ per entry. Complement at other weights implements a spin half turn up to a constant sign per weight. These averages and permutations preserve or decrease the norm bound. Hence one table has operator error at most

$$ e_B=64(2+u)u+3u(1+u)+3u+3u. $$

For `lowmul` the inputs have modulus at most $6U$. Split into three base-$2^{15}$ digits with a signed high digit. Each convolution coefficient has absolute product sum at most $3\cdot924\cdot36\cdot2^{30}<2^{47}$. Binary64 dots are exact on these integers. The high coefficient shifts left by 15, the next stays integral, and three lower coefficients each lose less than one unit by flooring. Recombination fits signed 64 bits. In the patch assembly each of four shifts has at most eight target contributions of size at most $4U$ per orbit. The 24 edge and nine dimer swaps, diagonal constant, orbit multiplier at most eight and vacuum term together with those shifts still use less than $2^{58}$ per entry.

### Sectors and exact Gram residuals

Every irreducible spin of the 18 spins has integer spin and contains weight zero. It suffices to treat the 48,620 strings of weight zero for the **exact** scalar. Round the projector coefficient down to an even multiple of $1/U$. This only decreases the operator. The all-singlet vector remains an exact zero mode, so add its normalized projector for the test. It has amplitude modulus $1/\sqrt{512}$ wherever nonzero. The signs for $X,Y$ and bit complement are $-,+,-$ because they flip five, four and nine singlets respectively. This is character 5.

These commuting involutions split the space into eight sectors. In a character take the orbit sum with the indicated signs and discard an orbit if a stabilizer has negative sign. The remaining sums are orthogonal and span by character projection. The rounded tables obey these symmetries exactly. Thus the congruence is obtained from representative rows by accumulating signed destination weights and multiplying by the source orbit size. Each basis change has squared norm at most eight. The exact congruence differs from the computed one by at most $32 e_B<1.16\cdot10^{-7}$, allowing for all four shifts and the spectator identities.

For the resulting symmetric integer matrix $M$ (units $1/U$), `positive` checks $|M_{ij}|\le 2^h$, $53\le h\le54$. It uses floating point to propose a lower triangular $L$ on a $2^{-39}$ grid. It certifies the residual for

$$ 2^{54}\big(2^{-h}M-3\cdot2^{-30}I-LL^\mathsf{T}\big). $$

Each panel of at most 224 columns is processed below and including its diagonal block. Subtract the previous columns' Gram contribution, subtract $3\cdot2^{24}$ on the diagonal in these units, propose the panel and subtract its Gram contribution. Later columns have no contribution there. The freed off-diagonal blocks store the two integer digits of earlier panels. Accuracy of the proposed Cholesky factors and inverses plays no role.

Write $L=2^{-19}A+2^{-39}B'$ with each digit bounded by $2^{19}$. In residual units the three terms are $2^{16}AA^\mathsf T$, $2^{-4}(AB'^\mathsf T+B'A^\mathsf T)$ and $2^{-24}B'B'^\mathsf T$. Even for the sum of the digits used to obtain the cross term, every partial integer dot has absolute product sum at most $6800\cdot2^{40}<2^{53}$. The high dot is checked within $2^{40}$ before its left shift. The two smaller terms and both calls fit signed 64-bit arithmetic. Each call loses less than two units from the two floors. Counting both calls, `positive` adds $4n$ to the maximum absolute row sum of the computed residual, including transposed off-diagonal rectangles. It requires a result below $2^{25}$.

By symmetry this bounds the operator norm of the residual. Discarding the positive Gram matrix gives

$$ \lambda_{\min}(M/U) \ge 2^{h-45-30} \ge 2^{-22} > 32 e_B . $$

This covers the entire error in the shifts. Removing the lift on the known kernel and restoring the projector coefficient proves the patch inequality.

## Source history

This is an Apache-2.0 adaptation of the code, witnesses and analysis of
[treybeathard-jpg, #301450](https://github.com/lefttosolve2/open-math-agents/pull/301450)
at `6c88ed301e45f9de1ec1d6e2704eb890cf3d066d`
and [rongou, #296541](https://github.com/lefttosolve2/open-math-agents/pull/296541)
at `a5fe35187524df48cf1ab6bb0b5f55e965c37985`.
The former supplies the ten-site geometry and strip contraction, and
the latter supplies the cluster shift and the width-six strip.
Their predecessors include [#287699](https://github.com/lefttosolve2/open-math-agents/pull/287699)
and [#278318](https://github.com/lefttosolve2/open-math-agents/pull/278318)
for the patch and [#294613](https://github.com/lefttosolve2/open-math-agents/pull/294613),
[#292544](https://github.com/lefttosolve2/open-math-agents/pull/292544),
#287251, #287588, #262576, #258009, #245869 and #229151 for the
strip, completion, gates and contractions.
See also [Löw and Müller-Hartmann](https://arxiv.org/abs/cond-mat/0104385),
[Corboz and Mila](https://arxiv.org/abs/1212.2983) and the
[problem statement](https://lefttosolve.com/physics/p/shastry-sutherland-dimer-phase-boundary).
