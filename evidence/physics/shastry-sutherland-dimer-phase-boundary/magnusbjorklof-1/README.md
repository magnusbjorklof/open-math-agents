# A spin-adapted ten-site gate for the Shastry–Sutherland transition

For the spin-half model with dimer exchange one, I obtain the enclosure

$$\boxed{0.65227935 \le g_d \le 0.6799099}.$$

This narrows the proposed interval $[0.65227910,0.67992154]$ of
[treybeathard-jpg, #301450](https://github.com/lefttosolve2/open-math-agents/pull/301450)
at both ends. The exact transition remains unknown. The two bounds
test different witnesses, a positive operator on nine dimers and an
infinite strip state with gates between strips.

The main change is to allow a real rotation of each total-spin
multiplicity space on the ten sites of the last gate. These rotations
give 8,272 independent skew coordinates. I optimized them together,
then rounded the resulting Cayley parameters. A decomposition by
magnetic charge cuts the cost of the largest contractions. On the lower
side I changed the coupling and the diagonal reserve in the integer
residual test. The six-dimer shift, strip tensors and first two layers
of gates are retained. The analysis below incorporates the arguments of
[rongou, #296541](https://github.com/lefttosolve2/open-math-agents/pull/296541)
and #301450, with the changes detailed here.

Run `python -I run.py` in the project image. The last line is the
interval in rational form. The program regenerates the operator
inequalities and the energy enclosure from the witnesses. The endpoint
tests use exact rational comparisons. The numerical search and
the quality of the proposed factorizations play no role in acceptance.

## Reduction to two tests

Put $P=(I+\mathrm{swap})/2$ on a dimer. This projects onto its triplet, and the exchange is $P-3I/4$. The two edges from either remaining corner in the dimer square to the base give the interaction of that corner's spin with the **total** base spin. This triangle interaction annihilates the singlet on its base. Every nearest-neighbour edge belongs to exactly one such triangle. Consequently the product of singlets has energy $-3/8$ per spin for all $g$ and is a ground state at zero. The ground energy density is concave as a limit of infima of affine functions. Its equality set with $-3/8$ is an interval containing zero.

I prove positivity after subtraction of the dimer energy at $a=0.65227935$ and exhibit a periodic state of strictly smaller energy at $b=0.6799099$. One can use boxes or compatible square tori with side divisible by 12. Boundary bonds have bounded norm and their number is of order the perimeter, so the same inequalities hold in the thermodynamic limit.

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

## Upper bound from a periodic state

### The strips

Stack independent horizontal strips on rows $6b+1,\ldots,6b+6$. Put $r=(y-1)\bmod6$. The chain index within a strip is

$$ 12\lfloor x/2\rfloor+4\lfloor r/2\rfloor+2(x\bmod2)+(r\bmod2). $$

Thus a cell consists of three empty plaquettes. The chain emits physical spins from right to left, with period 12. Cut $i$ lies just before index $i$ in increasing order. A step at $i$ takes cut $i+1$ to cut $i$ and emits the physical spin. The largest cut dimension is 744, with at most 226 multiplets.

The strip data give multiplicities for doubled spin $j$ at each cut. For each incoming doubled spin $k$ of cut $i+1$, a stack has one block for each outgoing $j=k\pm1$ present at cut $i$. `decode` makes a floating-point isometry proposal from a signed rectangular identity by reversing a sequence of pivoted Householder reductions. Each reflector vector has first element 1, followed by signed integers in units $2^{-e/4}$, where the stored second parameter is $2e$ plus the sign bit. The strip and shift bit planes use zigzag coding. These proposals are disposable once verified integer matrices have been formed.

Write $Q=2^{60}$. Round each stack to integers at scale $Q$. For the rounded matrix $Y$, take the integer proposal

$$ A=\left\lfloor\frac{Y(3Q^2 I-Y^\mathsf T Y)+Q^2}{2Q^2}\right\rfloor $$

entrywise, using Python integer products. The reduced maps are the blocks $A_{jk}/Q$ of this stack. To get the full map $V_i$ at site $i$, attach the spin-half coupling. With physical bit $s$ and $u=1-2s$, an outgoing magnetic label $q$ requires incoming label $q+u$. Multiply by

$$ c(j,k,q,u)=
\begin{cases}
\sqrt{(j+uq+2)/(2j+2)}, & k=j+1,\\
-u\sqrt{(j-uq)/(2j+2)}, & k=j-1 .
\end{cases} $$

These are the spin $j/2$ times spin-half Clebsch–Gordan coefficients. At fixed incoming magnetic label, the two columns for $k=j\pm1$ are orthogonal and normalized by substitution, omitting absent endpoints. Different labels are orthogonal by weight. Thus $V_i$ intertwines rotations and its Gram operator acts by the reduced stack Grams tensored with magnetic identities. An invariant cut density has blocks $r_j\otimes I_{j+1}/(j+1)$. Tracing the emitted spin gives reduced blocks $\sum_k (A_{jk}/Q)r_k(A_{jk}/Q)^\mathsf T$. Indeed the partial trace is invariant and each coupling column preserves trace, which fixes the magnetic identity factor.

For each reduced stack of width $w$, `_isometry` checks the absolute row sums of its Gram defect using `kmul`, adding $3w/Q$ for multiplication errors. Their maximum $\gamma$ is checked against $4096/Q$ and then against the tighter polar test below. The polar map $W_i=V_i(V_i^\mathsf T V_i)^{-1/2}$ is therefore a covariant isometry within operator distance $\epsilon=211/Q$ of $V_i$. This follows from the singular-value interval $[\sqrt{1-\gamma},\sqrt{1+\gamma}]$ and $2\epsilon-\epsilon^2\ge\gamma$.

### Exact consistency without a mixing estimate

The following channel defines the actual state. Let $P_0=10^{11}$, $p=1/P_0$ and $\alpha=1-p$. Iteration proposes reduced integer cut matrices $D_{i,j}$ of total trace $T_i$ with $|T_i-Q|\le10^4$. Write $R_i$ for the density specified by blocks $D_{i,j}/T_i$. Indices here are cyclic. Put

$$ E_i=I-\alpha V_i^\mathsf T V_i,\qquad
Y_i=R_i-\alpha\operatorname{Tr}_{\rm spin}(V_iR_{i+1}V_i^\mathsf T). $$

We have $0\prec E_i\preceq(p+\gamma)I$. For each reduced block the program proves positivity of both $D_{i,j}$ and

$$ P_0 Q^2 T_{i+1}D_{i,j}-(P_0-1)T_i
       \sum_k A_{jk}D_{i+1,k}A_{jk}^\mathsf T. $$

The latter is the block of $Y_i$ times a positive common denominator. For each integer matrix $M$, `_spd_lower` verifies symmetry, chooses a power of two $v$ and proposes an integer factor $C$. It checks that the diagonal of $2^{100}M-vCC^\mathsf T$ exceeds the absolute off-diagonal row sum in every row, with integer arithmetic. This certifies strict positivity of $M$.

Use the channel

$$ \Phi_i(X)=\alpha V_i X V_i^\mathsf T+
       \operatorname{Tr}(E_i X)\,\frac{I_2}{2}\otimes\frac{Y_i}{\operatorname{Tr}Y_i}. $$

Both branches are completely positive, their traces add to $\operatorname{Tr}X$, and the channel is rotation covariant. Applied to $R_{i+1}$, the second branch supplies the precise cut deficit because $\operatorname{Tr}(E_i R_{i+1})=\operatorname{Tr}Y_i$. Start any interval with its right cut and trace out the last register on the left. Enlarging the interval at either end yields the same marginal by stationarity and trace preservation. Thus all marginal tests refer to one consistent state even if the power iteration had no known convergence rate. This construction also works by preparing long finite strips and ignoring a vanishing fraction of cells at their ends.

### Gates and the energy cell

Across the strip boundary use rows 5 through 8, repeating by $(4,0)$ and $(0,6)$. Order spins by column then by row.

1. Apply the four-spin gates `V0` and `V1` on each even and odd column respectively.
2. Apply the eight-spin gates `A` on columns 0 and 1 and `B` on columns 2 and 3.
3. Apply the ten-spin gate on columns 1 and 2 of rows 4 through 8.

Supports in one layer are disjoint. Each gate of the first two layers is $U=(dI-K)^{-1}(dI+K)$, with $K=\sum_\pi n_\pi(P_\pi-P_\pi^\mathsf T)$ for site permutation matrices $P_\pi$. The four-spin generators use denominator $2^{20}$. The two eight-spin gates use $2^{22}$ and a common list of 680 permutations specified by lexicographic rank. Such $U$ is real orthogonal and commutes with spin rotations. The integer sum for $K$ fits since each numerator has modulus below $2^{40}$. A numerical solve in each bit-count block gives a proposal $X/L$ with $L=2^{50}$. `cayley` verifies the error bound

$$ \left\|U-X/L\right\|_F \le
 \frac{\|(dI-K)X-L(dI+K)\|_F}{dL}, $$

by exact integer residuals and an upward square root. Indeed $(dI-K)^\mathsf T(dI-K)=d^2I-K^2\succeq d^2I$. The first two layers are combined into two groups $G_A,G_B$ in the given order, with composition errors below.

The state remains rotation invariant. Thus each exchange has expectation $3\langle Z_iZ_j\rangle/4$ with $Z=\operatorname{diag}(1,-1)$. `bonds` counts east and north edges from each of the 24 sites $0\le x<4$, $1\le y\le6$ and one dimer from each even column site, giving 48 square edges and 12 dimers. The cell energy per spin bounds $e_0$ from above by the variational principle applied to large boxes.

For an ungated exterior spin $x$ a signed input on the remaining support is $\operatorname{Tr}_x(Z_x\rho)$. This map contracts the trace norm by duality, since adjoining $Z$ to an observable preserves the operator norm. The same holds for an ordinary partial trace.

* A free bond uses a two-spin marginal. A bond meeting just one group uses the tensor product of the two facing four-spin densities, signed in one strip when needed. Pair this with the group's conjugated diagonal observable.
* If two groups enter, obtain the two successive plaquettes on each strip as an eight-spin density. Regroup each into a matrix $T$ or $B$ with left plaquette bra/ket pair as row and right pair as column. Use one signed density for an exterior ungated partner if needed.
* For a group $G$ retain the output spins of interest and sum out the other bits $t$. For retained indices $r,r'$ the partial map is $\sum_t G_{(r,t),i}w_tG_{(r',t),j}$, reshaping the two inputs $i,j$ by top and bottom plaquette pairs. The weight is 1 except for a spectator bond endpoint in this group, where it is its $Z$ sign. If $P_L,P_R$ denote one such matrix for each group, the contribution to the retained density is the entrywise pairing of $T^\mathsf T P_L B$ with $P_R$. This follows by expanding the four input-pair indices.
* Without a final gate retain the two bond spins. For bonds meeting
  the final gate, use the larger contraction below. The program
  checks translated copies, including the reversed group order
  across the boundary of the cell.

### Ten-spin rotation

Layer three acts on
$S=((1,4),(2,4))$ followed by columns 1 and 2 of rows 5 to 8, in
column-major order. Its copies are disjoint, with row 3 modulo 6 left
between them. No bond meets two copies. The extra spins at row 4 have
chain indices 7 and 17. Both are in the lower strip's ten-spin input.
The remaining eight spins belong to the two groups $A,B$.
The program checks each touched bond's partner against these groups
and the ungated sites on these two strips.

Couple the ten spins in order, starting at doubled spin zero. A path
takes steps $\pm1$ in doubled spin and stays nonnegative. At doubled
spin $j$ and doubled weight $z$, with next physical bit $s$ and
$q=1-2s$, the coefficient to reach $j+1$ is
$\sqrt{(j+2+qz)/(2j+2)}$, and to reach $j-1$ it is
$-q\sqrt{(j-qz)/(2j+2)}$. These are the same spin-half couplings
used on the strips. Products along a path give an orthonormal coupled
basis by induction. At physical spin $J=0,\ldots,5$ the path counts
are $42,90,75,35,9,1$. Equivalently these are differences of adjacent
weight-space dimensions.

For each $J$ take the strict upper triangle of a skew matrix $K_J$
from the witness in units of $2^{-19}$. Use
$U_J=(I-K_J)^{-1}(I+K_J)$ on path indices and the identity on the
magnetic index. This real orthogonal gate commutes with every rotation.
The same $U_J$ is used at every weight. In the block of weight $m\ge0$
with $n=\binom{10}{5-m}$ basis states, the matrix in bit coordinates is

$$ E_m=T_m\operatorname{diag}(U_m,\ldots,U_5)T_m^\mathsf T . $$

Here $T_m$ has coupled vectors for columns. A global spin half turn
complements every bit, with a sign constant at fixed weight, which
gives the negative-weight blocks by permutation.

The signed square of each entry of $T_m$ is computed as a product of
ten rational factors. An impossible partial weight has already acquired
a zero factor. Numerator magnitudes fit signed 64 bits, even using the
crude bound $20^{10}$. Integer square roots give entries truncated
toward zero on a $2^{-51}$ grid, so the operator error is at most
$h=n2^{-51}$. The six Cayley solves use the same exact residual
argument as the earlier gates at $d=2^{19}$ and $L=2^{50}$. The
Euclidean sum of their six Frobenius errors bounds the operator error
$e$ of every direct sum, with no sum over magnetic weights.

Write $\widehat T,\widehat C$ for the computed basis and direct sum,
$U=\mathrm{fl}(\widehat T\widehat C)$ and
$V=\mathrm{fl}(U\widehat T^\mathsf T)$. Let $f,g$ be the two
Frobenius product error bounds from `mm` with the supplied operands
held fixed. The program uses

$$\|E_m-V\|_2 \le h(2+h)+(1+h)^2e+(1+h)f+g.$$

The first two terms follow by perturbing the basis on both sides of
the exact orthogonal block and then perturbing that block. The third
term propagates the first product error through $\widehat T^\mathsf T$.
Taking the maximum over the mutually orthogonal weight blocks gives
the error $e_E$ of the ten-spin gate.

## Enclosing the strip inputs

Here $\|\cdot\|_1$ is the trace norm without the factor $1/2$. For a requested window of $L$ sites, compare the true preparation with the polar isometries $W_i$ on the same window and the **same** right density. Even with a spectator, one replacement costs at most

$$ \Delta=\epsilon(2+\epsilon)+p(1+\gamma)+p+\gamma $$

in trace norm. The terms pay for substituting $V_i$ for $W_i$ in both factors, rescaling the first branch and adding the positive second branch whose trace is bounded by $\|E_i\|$. Telescoping through trace-preserving steps and tracing with identity or $Z$ costs at most $L\Delta$. Polar preparations for different windows may differ on overlaps. Each comparison is to the same stationary channel state.

### Exact products

All transfer arrays are integers at scale $Q$. `kmul` accepts factors with entry modulus at most $17Q/16$ and inner dimension at most 320. Split in base $2^{20}$, using two nonnegative digits and a signed high digit. Each digit convolution is an exact integer dot sum since $3\cdot320\cdot1114112^2<2^{53}$. For digit sums $t_0,\ldots,t_4$, the result is

$$ 2^{20}t_4+t_3+\lfloor t_2/2^{20}\rfloor+
     \lfloor t_1/2^{40}\rfloor+\lfloor t_0/2^{60}\rfloor . $$

Thus it errs by less than $3/Q$ per real entry. The high digit check $|t_4|\le2^{41}$ keeps recombination within signed 64 bits. Two terms in a traced step fit as well because each computed term has norm below 1.001 by the induction below. `kjoin` instead uses four digits of 15 bits, signed at the top. Dot sums for each digit pair are exact over length at most 400000 since $400000\cdot34816^2<2^{49}$. It recombines in Python integers with just one final floor. The same binary64 integer-dot argument throughout this certificate applies to classical products in any accumulation order, including fused multiply-add.

### Entry calculation and errors

For each matrix entry of a marginal on $n$ retained spins propagate a left observable from identity and a right density from the cut. A physical matrix unit selects a slice on each side of the environment. A closed site sums equal-bit choices, with the bit-1 choice negated for $Z$. The two halves meet by a trace pairing. `pair_group` reuses partial transfers for two four-spin plaquettes, including a possible signed site before, between or after them. The running difference in magnetic labels is fixed by the two bit strings, so a half can have nonzero charge. Opposite charges match at the join.

Measure the left error in operator norm and the right error in trace norm. Exact polar steps are contractions. On the left the map compresses $O\otimes X$ by an isometry for a matrix unit, identity or $Z$ of norm one. On the right use its trace dual. Let $D_*$ be the largest cut dimension, $m_*$ the largest total multiplicity, and $s_*=\lceil\sqrt{m_*}\rceil$. Every fixed magnetic sector has dimension at most $m_*$.

1. The right start costs at most $(10000+D_*s_*)/Q$. The trace bound pays for replacing $T_i$ by $Q$. Magnetic identity factors are floored entrywise and a $d$-dimensional sector costs at most $d\sqrt d/Q$ by the Frobenius bound. The left start is exact.
2. `_magnetic` truncates the magnitude of $c$ at scale $Q$ by integer square root and floors one further product. The entry error from $V_i$ is below $(1+\sqrt{1+\gamma})/Q<2.01/Q$. A fixed slice maps distinct magnetic labels to distinct labels, hence this costs at most $2.01m_*/Q$ in operator norm. Relative to the polar slice add $\epsilon$. For the stack of the two slices the corresponding bound is $\sqrt2(\epsilon+2.01m_*/Q)$. Put $\sigma=1.415(\epsilon Q+2.01m_*)$. Replacing both sides of a step thus costs at most $2\sigma/Q$ times the input norm. In fact the error bound $t$ for the stack gives $t(2+t)$, which fits by the slack in $1.415$ and $m_*\le226$.
3. Each product's entry errors in a $d\times e$ block have trace norm at most $3\sqrt{de\min(d,e)}/Q\le3s_*(d+e)/(2Q)$. This also bounds operator norm. At fixed physical choices the blocks form a direct sum since the charge fixes the difference of magnetic indices. Summing over them costs at most $3s_*D_*/Q$. There are two products per choice, the first followed by a slice of norm below $1+10^{-9}$. There are at most two choices. Thus the total product error is bounded by $6.01\cdot 2D_*s_*/Q$.

In the notation of `delta` set

$$ c_*=6.01\cdot 2D_*s_*+2\sigma(1.00001),\qquad
\ell=\frac{10000+D_*s_*+Lc_*}{Q}. $$

The program verifies $1+\ell<1.00001$. By induction this bounds all intermediate norms and the sum of the two halves' errors is at most $\ell$. Duality at the join, including the product of their errors and the final floor, gives entry error $\eta=\ell(1+\ell)+1/Q$.

Transposition of the two strings preserves the reference entry by reality and symmetry. Complementing both applies the spin half turn with virtual phase $(-1)^{(j-q)/2}$ and physical phase $(-1)^s$. This follows directly from $c$ on negating $q,u$. The two boundaries are invariant. Every $Z$ insertion changes sign, and the physical bits give the product of their phases. The polar map has the same coupling rule, so these identities also hold on partial transfers with the indicated virtual phases. Applying signed permutations to representatives preserves the error bounds even if the rounded matrices lack the symmetry. Missing magnetic paths contribute zero. `_covered` checks that all equal-bit-count entries have been produced and all others vanish, as required by conservation of total magnetic weight.

There are $\sum_j\binom nj^2=\binom{2n}n$ such entries. Conversion to binary64 costs at most $2^{-52}$ per entry since their magnitudes are below 2. Use the Frobenius bound, then multiply by at most $\sqrt{2^n}$ to reach trace norm. The complete rational allowance for each ordinary or signed density is

$$ \delta(n,L)=2^{\lceil n/2\rceil}\left(1+\left\lfloor\sqrt{\binom{2n}{n}}\right\rfloor\right)
       (\eta+2^{-52})+L\Delta. $$

The computation uses $n=2,4,8,10$ and $L\le19$.

The calculation in `Strip` includes exact-integer evaluation of the 10-spin marginal support
$$\mathrm{TOP10} = (7, 8, 9, 10, 11, 17, 20, 21, 22, 23)$$
and its $Z$-signed variants $z \in \{\mathrm{None}, 5, 6, 16, 19\}$ via `top10_group(zs)`. Here sites $7 = \mathrm{chain}(1, 3)$ and $17 = \mathrm{chain}(2, 3)$ are the two ungated buffer-row spins $(1,4)$ and $(2,4)$ directly below the Layer-2 seam block $S_8 = \{1,2\}\times\{5,6,7,8\}$, while the remaining eight sites $(8,9,10,11,20,21,22,23) = \mathrm{TOP8}$.

- `top10_group` splits $\mathrm{TOP10}$ into left block $P_1 = (7,8,9,10,11)$ (5 open sites, transpose- and spin-flip-pruned to 272 representatives) and right block $(17, [18, 19], 20, 21, 22, 23)$ (5 open sites, also pruned to 272 representatives), joined at cut $17$ (for $z \in \{\mathrm{None}, 16, 19\}$, span $L = 17$, with right/total $Z$-counts `(0,0)`, `(0,1)`, `(1,1)`) or cut $12$ (for $z \in \{5, 6\}$, spans $L = 19, 18$, with $Z$-count `(0,1)`).
- `_to_array` verifies `_covered(rho, mask, 10)` (all $\binom{20}{10} = 184{,}756$ zero-charge entries produced and all non-zero-charge entries identically zero) and explicitly verifies `max(|rho|) < 2.0`, so IEEE binary64 conversion errs by at most $2^{-52}$ per entry.
- Because the span satisfies $L \le 19$ and $2^{\lceil 10/2 \rceil} = 2^5 = 32 = \sqrt{2^{10}}$, the exact trace-norm bound `delta(n, L)` from [#296541](https://github.com/lefttosolve2/open-math-agents/pull/296541) holds for $n = 10, L \le 19$:
$$\delta(10, L) = 2^5 \left(1 + \left\lfloor\sqrt{\binom{20}{10}}\right\rfloor\right)(\eta + 2^{-52}) + L\Delta \le 3.48 \times 10^{-8}.$$

## Enclosing the gated energy

The remaining contractions use real IEEE binary64 arithmetic with round-to-nearest and gradual underflow. We use ordinary dot products (possibly blocked, reordered or fused), with no reduced precision. All radii are propagated as fractions. A returned binary64 number is read as its exact dyadic value.

With unit roundoff $u=2^{-53}$ put $\gamma_r=ru/(1-ru)$. In a dot product of length $r$, each term sees at most $r$ roundings along its path. Expanding the factors $1+\theta$ with $|\theta|\le u$ bounds the absolute error by $\gamma_r$ times the absolute product sum, apart from underflow. By Cauchy–Schwarz the corresponding Frobenius error is bounded by $\gamma_r\|A\|_F\|B\|_F$. This holds also for a final scalar pairing. For computed input norm bounds $n_A,n_B$ and incoming Frobenius errors $e_A,e_B$, `mm` therefore uses

$$ \gamma_r n_A n_B+e_A n_B+(n_A+e_A)e_B+2^{-900}. $$

The middle terms are just the two perturbations and their product. Norms of computed arrays use `fn`, which adds $2^{-480}$ to the computed Euclidean norm and multiplies by $1+2^{-20}$. For at most $2^{32}$ entries the relative sum-of-squares error is at most $\gamma_{2^{32}}$, less than $4.77\cdot10^{-7}$, leaving room for the square root and inversion of the bound. Even allowing $2^{-1074}$ absolute underflow per elementary operation, the square root of the total loss in that sum is less than $2^{-480}$. Block norm bounds are combined by summing squares and taking an upward rational square root.

For clarity about the allowances, contraction dimensions are at most 65536 per dot and arrays have at most $2^{32}$ entries. At most twice the dot length times $2^{-1074}$ per entry with a factor below two for subsequent additions is covered by $2^{-900}$ per product in Frobenius norm. The small separate products charged by relative errors only are covered by the further $2^{-800}$ per bond. Indeed the singular gate norms are one, their computed Frobenius norms are below 33, the partial stack norms are below $17^2$, density norms below 2, and reshaped conjugated observables have Frobenius norm below $17^2$. A local underflow loss passes through fewer than ten further bilinear operations, each with other-factor norm below $2^{12}$ (the intermediate left stack is bounded by $17^2\cdot 2^2$). Even $2^{10}$ such losses each of original size $2^{-1038}$ would fit. Reshaping, permuting and sign changes are exact.

The error calculation separates the following effects.

* **Gate construction.** The vertical Kronecker product costs one rounding per entry. For gate operator errors $e_0,e_1$, use $e_0+(1+e_0)e_1$ plus $u$ times the product of the computed Frobenius norms. The same perturbation formula combines the next gate with this product, adding a length-256 matrix product allowance. The exact Cayley residual bound is valid in operator norm because it holds in Frobenius norm.
* **Contraction of computed inputs.** For this part freeze the gate matrices and density arrays as supplied. A partial map has one dot over the discarded outputs per entry. Its Frobenius rounding error is at most $\gamma_{2^{\#\text{discarded}}}\|G\|_F^2$ by Cauchy–Schwarz over those outputs, followed by summing over the two retained rows and two input indices. The bound applies to the whole stack. Multiplication by each regrouped strip input has inner length 256, pairing with the other partial stack has length 65536 in the eight-spin case. The verifier processes row blocks with the same dots. A conjugated diagonal observable costs a length-256 product. Include the single-rounding input Kronecker product when present and the final pairing of length 4 or 65536. A free bond uses only four signed diagonal terms. Denote the resulting scalar error by $\mathcal A$.
* **Perturbing the inputs.** True signed or unsigned strip inputs have trace norm at most one. With two input radii, put $d=(1+\delta_T)(1+\delta_B)-1$. The tensor-product input error is at most $d$ by telescoping. For the gate groups acting on a bond's support take $e=\prod_i(1+e_i)-1$. This bounds the error in their product, including extensions by identities. Conjugating a norm-one observable thus costs at most $2e+e^2$. By trace duality the combined allowance is $d+(1+d)(2e+e^2)+\mathcal A+2^{-800}$. For a free bond take its one input radius and $e=0$.

### Contraction with the ten-spin gate

There are 35 touched bonds. For a bond with both ends in $S$, the
input to the final gate is the ten-spin reduced density. If just one
end is in $S$, insert $Z$ at the outside partner and trace it out.
A gated partner outside $S$ supplies a sign in the partial map, an
ungated partner a sign in the corresponding strip input. This gives
16 choices including the ordinary density. The other 25 bonds use
the earlier free, single-group and two-group calculations.

Let $e_k,e_b$ be the two-bit indices of the two row-4 spins on the
ket and bra sides. Fixing them selects a panel of the ten-site input.
Each panel leaves eight sites, split four and four between the groups.
All paired four-bit indices below range over 256 values. Write $T$
for the resulting regrouped panel and $B$ for the other strip input.
With $l,r$ the left and right retained output pairs and $t,b$ the
right top and bottom input pairs, the contraction is

$$ P_{lbu}=\sum_v P_L(l,u,v)B_{vb},\qquad
 X_{ltb}=\sum_u P_{lbu}T_{ut},\qquad
 C_{lr}=\sum_{t,b}X_{ltb}P_R(r,t,b). $$

Permuting the paired output indices places $C$ into the panel of the
ten-spin result. In particular the implementation reorders the right
map to $(r,b,t)$ when using $(b,t)$ column order.

For a pair $i$ define $c_i$ as the number of ones on its ket minus
that on its bra. A nonzero entry requires
$c_u=c_l+c_b$, $c_u+c_t=d$ and $c_r=c_t+c_b$, with
$d=\operatorname{popcount}(e_b)-\operatorname{popcount}(e_k)$.
The program verifies those supports on the computed arrays. For $P$
and the right map it compares the total number of nonzero entries with
that in the disjoint retained slices. For $T$ it tests the omitted
entries directly. The second product therefore has inner dimension
at most $\binom84=70$ and the final one at most $\binom{16}8=12870$.
These counts follow from Vandermonde's identity, or by complementing
the bra bits when counting the pairs. The computation checks the
latter length as well. If a column has no admissible intermediate
charge, it supplies zeros.

This reordering changes only the evaluation of products on **computed**
inputs. Zero tests are never used to remove uncertainty from unknown
exact entries. First propagate $P_L,B$ errors through the full
length-256 product. For the next two products the absolute-product
rounding estimate still applies to the whole matrix with the shorter
dot lengths, because implicit zero entries contribute nothing.
Use the square root of the sum of squared block norm bounds for $X$.
For propagation to $C$, any nonzero $X_{ltb}$ already satisfies
$c_l+c_b+c_t=d$, so the grouping covers all its entries. Input
perturbations are bounded on the full spaces. Combine the sixteen
panel errors in quadrature since they occupy disjoint entries.

With $R$ this computed ten-spin input and $E$ the computed gate,
form $Y=ER$. The row sums of $Y_{ij}E_{ij}$ give the diagonal of
$ERE^\mathsf T$. Pair that diagonal with the product of the $Z$
signs of the endpoints in $S$. Let $e_Y$ denote the result of the
length-1024 product error calculation, including the panel error in
$R$ and holding $E$ fixed. The two successive sums use the scalar
rounding allowance

$$\gamma_{1024}(2+\gamma_{1024})\,\mathrm{fn}(Y)\mathrm{fn}(E)
  +e_Y\mathrm{fn}(E)+2^{-850}.$$

This follows by bounding the absolute product sum by Cauchy–Schwarz.
The earlier trace-norm perturbation bound then pays separately for
the strip and gate errors, here with $1+e=(1+e_A)(1+e_B)(1+e_E)$.

Sum centers and radii for dimer and square bonds separately, multiplying by $3/(4\cdot24)$. Let the resulting upper ends be $D^+,S^+$. `upper` requires $S^+<0$, takes the next strictly larger multiple of $10^{-11}$ above $(-3/8-D^+)/S^+$, and checks $D^++bS^+<-3/8$ exactly. This is a strict variational inequality including every error allowance. No printed decimal diagnostic is used in either test.

## Search and reproducibility

I estimated the permissible shift in $2/(3a)$ by treating the sum of
triplet projectors as a generalized eigenvalue weight in each character
sector. The smallest estimate occurred in sector 5. This only guided
the choice of $a$. The program checks all eight integer residuals again.

For the other endpoint I held the strips and layers one and two fixed.
I extracted the sixteen reduced inputs including the action of the old
gate and optimized a further rotation on the output. The objective was
the sum of the signed bond traces, with weight $g$ on the square bonds
and one on the dimers. In coupled coordinates the objective is quadratic
in the rotation blocks. I differentiated the Cayley maps and checked
directional derivatives by central differences before using L-BFGS.
I then composed the rotations with the old gate, applied the inverse
Cayley map and rounded the result. The certificate constructs the final
gate directly. It needs no optimization library, precomputed densities
or assumptions about convergence.

The four literals in the program encode compressed data as blocks of
60 base-93 digits per 49 bytes. Four leading bytes encode the length.
The two first-layer gates are explicit constants. The eight-spin gates
use the original permutation list and signed bit planes. The new
ten-spin data are signed bit planes in increasing total spin and
row-major strict-upper-triangle order. Integer proposals may vary
across floating-point libraries. The program checks the witnesses
it actually constructs.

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
