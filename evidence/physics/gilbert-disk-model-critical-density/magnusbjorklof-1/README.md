# A finer angular comparison for the planar Gilbert model

For unit connection distance my proposed enclosure for the critical
Poisson intensity is

$$
 \boxed{717/800 \le \lambda_c\le 3.372}.
$$

The lower endpoint 0.89625 improves on $0.895$ in
[cngilliland's #308395](https://github.com/lefttosolve2/open-math-agents/pull/308395).
The upper value is the allowance in the
[brief](https://lefttosolve.com/physics/p/gilbert-disk-model-critical-density),
quoted by [Kong and Yeh, p. 1](https://arxiv.org/pdf/math/0610751#page=1).
The [separate upper proposal](https://github.com/lefttosolve2/open-math-agents/pull/308237)
is independent of this lower calculation. The critical intensity remains unknown.

The comparison bounds the expected size of successive graph-distance
layers by counting potential shortest paths. It treats an extension
that revisits an earlier disk separately, charging the cost of the
overlap to a path ending one step earlier.

The program and proof adapt the Apache-2.0 work of cngilliland at
revision `4ea6f41a17af1e102dd61389d81c4f9b5d8f1267`. I use the same path comparison and change the
discretization and its verification. In particular a length error
and an angular error on the same step are perpendicular to first
order. Keeping this fact gives a smaller bound on the error in
the resultant direction. Removing unreachable turns and storing
direction bins by radial range makes a grid of 800 lengths, 2048
integration angles per sign and 400 radial bins practical. The
calculation checks 43,776,000 state inequalities by integer
convolution, using a larger pair of moduli to avoid wraparound.
The floating search only supplies trial integer weights.

The earlier work includes
[#308189](https://github.com/lefttosolve2/open-math-agents/pull/308189)
by cngilliland at b7bc8ea26ed798802016a413d1c5a3618d7a357b and
[rongou's #295846](https://github.com/lefttosolve2/open-math-agents/pull/295846)
at f7a5827f001481de297e951a7bdc6b67891cdd80, building on
7fff-zip (#294350), TataSatyaPratheek (#292853), Qwert-ly (#286568),
detochenko (#284633), Ajaypal260 (#283349) and mrcoven94 (#278732).

## 1. A path integral

Let $D_A$ denote the unit disk about $A$. Write $c=1/14$ and $e(t)=\int_0^1\exp(-ut)\,du$. Mark Poisson points independently and uniformly in $[0,1]$. For each vertex at graph distance $n$ choose a shortest path $x_0=0,\ldots,x_n$ to that vertex, minimizing total mark among shortest paths to that vertex. All nonconsecutive pairs have distance greater than one. Write $D_j=D_{x_j}$ and take missing disks as empty. Define on valid indices

$$
\begin{aligned}
U_j&=(D_j\cap D_{j+2})\setminus\bigcup_{i<j}D_i,\\
Q_j&=((D_j\cap D_{j+2})\setminus D_{j-1})\cap\bigcup_{i<j-1}D_i,\\
S_j&=D_j\cap D_{j+3},\qquad E_*=\bigcup_j(Q_j\cup S_j).
\end{aligned}
$$

Additional points in $E_*$ would shorten the path. A point in $U_j$ with a smaller mark than $x_{j+1}$ would improve the tie break. These replacements use points outside the specified path. The $U_j$ are disjoint, since their first hit determines $j$. For an inserted path and an independent residual process, the probability of these exclusions, averaging the distinct intermediate marks, is

$$
\exp(-\lambda |E_*|)\prod_j e(\lambda |U_j\setminus E_*|).
$$

Here and below area is denoted by vertical bars on a region. At a location let $u$ indicate membership in some $U_j$ and let $m,q$ count the $S_j,Q_j$ containing it. Then $7u+m+q\le14$. To see this, list the indices of all disks hit. Any subset of pairwise nonconsecutive hits has size at most five. Their centers are more than one apart inside one unit disk, so their polar directions differ by more than $60^\circ$ (the squared distance at a smaller angle is maximized at the radial endpoints). A center at the origin of polar coordinates cannot coexist with another such center. Parity gives at most ten hits.

Assign an $S_j$ to hit $j+3$ and a $Q_j$ to hit $j+2$. These hits are distinct, since the former has a hit three places earlier and the latter does not. The first hit $f$ is unused. If $u=1$, then $f+2$ is also hit and unused. This proves the count up to nine hits. For ten hits, each run of consecutive hits must have even length, since selecting alternating hits from the start of each run gives at most five. Then $f+1$ is a third unused hit.

Positive covariance of two decreasing functions of a uniform variable and Jensen give $e(t+z)\ge e(t)e(z)\ge e(t)\exp(-z/2)$. On $E_*$ the count permits paying $1/2$ for each removed part of $U_j$ and $c$ for each membership in $S_j,Q_j$. Thus an upper bound on the exclusion probability is

$$
\prod_j e(\lambda |U_j|)\prod_j \exp(-c\lambda |Q_j|)
\prod_j g(x_j,x_{j+3}),\qquad
g(Z,C)=\exp(-c\lambda |D_Z\cap D_C|). \tag{1}
$$

Integrate this over ordered chordless paths with measure $\prod_{i=1}^n\lambda\,dx_i$. The resulting integral bounds the expected number of vertices at graph distance $n$, since each such vertex gives at least one candidate path ending there. Indeed all involved disks fit inside radius $n+2$. Conditioning on the Poisson count $m$ there, the $m!/(m-n)!$ choices of distinct ordered points cancel the corresponding factorial in the Poisson probability. The remaining sum gives the independent residual process used above.

## 2. The two inequalities to certify

Use a positive weight $v(Z,A,B)$ depending on $a=|Z-A|$, the unsigned angle between $A-Z$ and $B-A$, and $b=|A-B|$. For triples with $|Z-B|>1$ and $0<b\le1$ require

$$
0<2w(b)\le v(Z,A,B)\le V(b)=\sum_{i=0}^{N-1} d_i\mathbf1_{b>i/N}\le D,\quad d_i\ge0,\quad D=12000.
$$

Zero step lengths have measure zero. Let $s=|B-C|$, $r=|A-C|$, $L_0=(D_A\cap D_C)\setminus D_Z$, $x=\lambda |L_0|$. For the terminal cost use a nondecreasing multiplier $0<\psi(u)\le1$ for $0\le u\le1$, as constructed in Section 4. Seek one common $\rho<1$ satisfying

$$
\lambda\int_{D_B\setminus D_A}
\begin{cases}
w(s)\psi(|Z-C|)& C\in D_Z,\\
g(Z,C)e(x)v(A,B,C)& C\notin D_Z
\end{cases}
\,dC\le \rho v(Z,A,B). \tag{2}
$$

For a terminal chord choose any $P$ with $|P-B|\le1$ and $1<|P-A|\le2$. The second test is

$$
\lambda\int_{D_B\setminus(D_A\cup D_P)} H(r)\,dC\le\rho w(b)\psi(|P-B|). \tag{3}
$$

To define $H$, write $\ell(r)=|D_A\cap D_C|$ and set

$$
\begin{aligned}
Y_i(r)&=\lambda |\{B'\in D_A\cap D_C: |B'-C|>i/N\}|,\\
J(t)&=\exp(ct)e(t),\qquad k(t)=\exp(-ct)[-J'(t)]_+,\\
H(r)&=\sup_{0\le t\le\lambda\ell(r)} k(t)\sum_i d_i\min(t,Y_i(r)).
\end{aligned}
$$

Here $[z]_+=\max(z,0)$. The function $J$ is convex by its exponential integral representation. Consequently $k$ is nonincreasing with $k(0)=3/7$. For $0\le t\le x$ the tangent inequality yields

$$
[e(t)\exp(-c(x-t))-e(x)]_+\le (x-t)k(t). \tag{4}
$$

For $C\notin D_Z$ and $r>1$, both relevant intensities are at most $\lambda\ell(1)<1.11$, since $\ell(1)=2\pi/3-\sqrt3/2$. Thus $g(Z,C)e(x)>1/2$ by the lower bound $(1-1.11/14)(1-1.11/2+1.11^2/6-1.11^3/24)>1/2$.

## 3. Why (2) and (3) imply extinction

For $n\ge2$ let $I_n$ integrate over paths whose prefix through $x_{n-1}$ is chordless and whose last point is a neighbor outside the disk of its second predecessor. Retain all (1) factors of the prefix. If the final point introduces no chord, include the new factors of (1) and the final weight $v$. Otherwise choose the most recent earlier center $P$ whose disk creates a chord to the endpoint $B$ (excluding the immediate predecessor). Replace all the new factors and that weight by $w(b)\psi(|P-B|)$, where $b$ is the final length. The desired path integral is at most $I_n/\min v$.

Fix a prefix ending at $x_{n-1}=A$ with predecessor $Z$. Let $O$ be the union of disks strictly before $Z$. In $I_{n+1}$, the next point $B$ must lie in $D_A\setminus(D_Z\cup O)$, with new prefix factors $f(B)\le1$. For $C\in D_B\setminus D_A$ with $C\in D_Z$ the most recent chord is from $Z$, so the final factor is $w(s)\psi(|Z-C|)$. If $C\in O\setminus D_Z$ the factor is at most $w(s)$, bounded by the regular integrand of (2) by the half bound. Otherwise it equals

$$
g(Z,C)e(t)\exp(-c(x-t))v(A,B,C),\qquad
t=\lambda |L_0\setminus O|.
$$

The newly completed $U$ and $Q$ have intensities $t$ and $x-t$. Applying (2) with $f(B)$ retained covers the part using $e(x)$, with factor $\rho$ times the chordless portion of $I_n$.

For the positive excess, drop $f$ and $g$, retain **$C\notin O$**, and integrate in $B$ first. For fixed $C$ outside $D_A\cup D_Z\cup O$, the possible $B$ lie in $L_0\setminus O$. The intensity of those with $s>i/N$ is at most $\min(t,Y_i(r))$. The same $t$ serves every $i$. By (4) the integrated excess is at most $(x-t)H(r)$.

Now $x-t$ is precisely the intensity of points $B\in L_0\cap O$. Reverse the integrations. Each such $B$ gives a terminal chord in $I_n$. From the fixed prefix choose the most recent center $P$ in $O$ whose disk contains $B$. This choice depends on the prefix and $B$ alone and is exactly the one used to weight that terminal chord, since $L_0$ excludes $D_Z$. The prefix is chordless, so $|P-A|>1$, and $|P-A|\le2$ by the two edges through $B$. Since $C\notin O$ it must lie outside $D_P$. Enlarging the domain only to $D_B\setminus(D_A\cup D_P)$ permits application of (3). Thus the excess is bounded by $\rho$ times the chorded portion of $I_n$. We obtain $I_{n+1}\le\rho I_n$. Finiteness of $I_2$ and a positive minimum of the finite weight table give extinction.


## 4. Integer bounds for (3)

Use $N=800$, $R=400$, angle unit $\pi/T$ with $T=65536$, scales $G=10^5,E=10^6,K=7700,S=10^9$, and $P_0=3141592653<S\pi<P_1=3141592654$. The last bounds also follow from Machin's identity using ten terms at $1/5$ and $1/239$ and the next-term bounds. All inverse cosines below are clipped at the ends of $[-1,1]$. The rounding rules for the scalar functions are given below.

The envelope in length bin $i$, with $y=(i+1)/N$, equals

$$
V_i=\min(D,60+\lceil D(168y-90y^2+23y^3)/100\rceil).
$$

The code checks monotonicity and the last value. Differences from an initial zero give $d_i$.

### Summing the layers

For each annulus of width $1/R$ in $1\le r\le2$, use its lower radius for upper bounds on $Y_i$. In polar coordinates about $C$, at radius $u$ the half-angle inside $D_A$ is $\arccos((r^2+u^2-1)/(2ru))$. The argument increases with $r\ge1$, $u\le1$. Divide $u$ into $4N$ bins, using the lower endpoint in the nonnegative numerator and the upper endpoint in the denominator. With an upper angle in units $\pi/T$, the radial weights $2j+1$ integrate both signs after multiplication by $\pi/(T(4N)^2)$. Use suffix sums starting at $4i$ and round the factor $G\lambda\pi$ up. Cap each upper value by the upper full lens intensity. This gives nonincreasing integers $y_i\ge G Y_i$, all below 111000.

For $t>0$ we have $tk(t)=[h(t)]_+$ where

$$
h(t)=e(t)-\exp(-t)-(1-\exp(-t))/14.
$$

Split $Gt$ into intervals $[l,l+100]$ up to 111000. At the left end bound $E k$ by $\lceil G\,\mathrm{TAX}[l]/l\rceil$ for $l>0$ and always by $\lceil3E/7\rceil$, using monotonicity. At the right end take $\sum_i d_i\min(l+100,y_i)$. A binary search, a prefix of the $d_i$ and a suffix of the $d_i y_i$ compute this sum exactly. Maximize the product over intervals, multiply by $K/(EDG)$ and round upward. This is the integer cost per annulus bounding $KH(r)/D$.

### Keeping the distance to the blocking center

Let $J=25$ (called UU in the code). For $0<\eta\le1$ define $\psi(\eta)=\phi_{\lceil J\eta\rceil}/K$, with the first entry used also at zero. Here $K=7700$ is a scale, unrelated to the discovery budget. Fix a length bin $i/N<b\le(i+1)/N$ and the distance limit $u=j/J$, $j=1,\ldots,J$. For $|P-B|\le u$, put $d=|A-P|$. Necessarily $1<d\le b+u$. Thus, of the width $1/R$ bins starting at $1$, it is enough to consider zero-based bin indices at most

$$
\left\lfloor(i+1)R/N\right\rfloor+jR/J-R .
$$

Here $J$ divides $R$. Negative upper limits mean no feasible configuration. Work in polar coordinates around $A$, with $B$ at angle zero. At radius $r$ the half-angle inside $D_B$ is $\theta$. The separation of $B,P$ as seen from $A$ is at most $\gamma_u$ by the law of cosines, with
$$
\theta=\arccos\frac{r^2+b^2-1}{2rb},\qquad
\gamma_u=\arccos\frac{d^2+b^2-u^2}{2db}.
$$
These numerators are nonnegative. Use lower endpoints in them and upper endpoints in the denominators for upper angles. Use independent bins of width $1/R$ on $[1,2]$ for $r,d$. The half-angle covered by $D_P$ at radius $r$ is
$$
\omega=\arccos\frac{r^2+d^2-1}{2rd}.
$$
Its argument is convex separately in each variable for $r,d\ge1$, so the minimum of the four lower angle bounds at bin corners is a lower bound on $\omega$. Subtract at least the nonwrapped overlap
$$
\max(0,\min(2\theta,2\omega,\theta+\omega-\gamma_u))
$$
from $2\theta$. This bound on the remaining width is nondecreasing in $\theta,\gamma_u$ and nonincreasing in $\omega$. The rounding directions above are therefore valid even if the two arcs wrap.

For a fixed $b,d$ bin sum this integer remaining width times $(2l+1)$ and the annular cost for $l=R,\ldots,2R-1$. The widths use angle units $\pi/T$. Only after summing maximize over the allowed $d$ bins, obtaining $M_{ij}$. One center must work for the entire integral. Define
$$
w_{ij}=1+\left\lfloor\frac{M_{ij}D\lambda P_1}{2TR^2KS}\right\rfloor .
$$
This strictly bounds the left of (3) for that bin and distance limit by polar integration. Use $w_i=w_{iJ}$ for the base weight $w(b)$. For each $j$, form the maximum of $\lceil K w_{ij}/w_i\rceil$ over the feasible length bins. Take running maxima in increasing $j$ to give $\phi_j$. Thus $w(b)\psi(|P-B|)\ge w_{ij}$ in the applicable bin. Positivity, monotonicity and the last entry $K$ are checked or enforced. These products need not be rounded to integer weights. In the scaled convolution their numerators already have the required scale. In particular (3) is strict in every feasible bin.

## 5. Scalar and regular-step bounds

**Trigonometric bounds.** Reflect cosine into the first quadrant. The scaled argument rounded down has error under $2/S$. The degree-20 cosine series evaluated by the nested recurrence incurs at most $1+(\pi/2)/(j-1)$ scaled units from the two floors at level $j$. Propagation costs at most $(1+\pi/2)\cosh(\pi/2)<7$ scaled units. Together with the argument and the remainder $(\pi/2)^{22}/22!$, the 12-unit allowance suffices. Left running minima and right running maxima yield monotone lower and upper cosine bounds. To bound an inverse cosine below, round the argument upward to millionths and use the last grid angle whose lower cosine bound is at least that argument, with zero as fallback. Reflection gives upper angle bounds.

For $1\le r\le2$, $\ell(r)=2p-\sin(2p)$ with $p=\arccos(r/2)$ by the area of two circular segments. This is increasing in $p$. The routine `lens` brackets $G\lambda\ell$ with the angle bounds, cosine error and outward integer rounding.

**Exponential bounds.** At nodes $t=i/G$ through 2 the series for $e(t)$ and $\exp(-t)$ stop at degrees 19 and 20. The respective remainder bounds $2^{20}/21!$ and $2^{21}/21!$, plus under $\exp(2)<8$ units of nested floor error on scale $10^{11}$, are covered by 12 units each. Round up on scale $E$ for WEIGHT and VOID. For TAX upper-bound $h$ by subtracting a lower bound for $(1-\exp(-t))/14$ from an upper bound for $e(t)-\exp(-t)$. Take running maxima and add 12 units on scale $E$. This also covers a grid step since $e$ decreases and the change of the exponential is at most $1/G$.

**Polar sectors.** Use $(F,L,N)=(160,512,800)$ equal bins for $(a,\alpha,b)$, with turn angles in $[0,\pi]$. For $C-B$ integrate $N$ length bins and $M=2048$ angle bins for each sign of the turn $\theta$ from $B-A$. The next state $(b,\theta,s)$ is aligned since $F$ divides $N$ and $L$ divides $M$. The squared radius $r^2=b^2+s^2+2bs\cos\theta$ increases with either length wherever $r>1$, since $2b(b+s\cos\theta)=r^2+b^2-s^2>0$ and likewise for $s$. Use the upper lengths and lower angle to discard sectors certified to have $r\le1$ and to assign the rest to an upper radius $1+(j+1)/R$. The scaled squared cuts are exact. This upper radius is sufficient even for cells straddling a cut.

For a partial sector split its length bin into eight parts. At each part's upper endpoint $u$ and upper length $b_+$ the admissible turn extends at most to

$$
\Theta=\pi-\arccos((b_+^2+u^2-1)/(2b_+u)).
$$

Use the lower inverse cosine bound and express $\Theta$ in units $\pi/T$. With $l=T/M$ the integer weight for sector $(i,\nu)$ is

$$
W_{i\nu}=\left\lceil\frac{\sum_{j=8i}^{8i+7}(2j+1)
\min(l,[\Theta_j-\nu l]_+)}{64l}\right\rceil.
$$

Thus the area per sign is at most $\pi W_{i\nu}/(2N^2M)$. The weights are at most $2i+1$. The code checks monotonicity of the upper limits, stores only boundary corrections, treats earlier full columns at full weight and omits columns starting beyond the limit.

**Direction binning.** Relative to $B-A$ the direction of $C-A$ is given by $b+s\exp(i\theta)$ for the positive turn. Its true horizontal component is positive on $r>1$. The lower radius in row $j$ is at least $r_j^-=\max(1,1+j/R-0.005)$. Indeed if $j>0$ the computed squared upper bound exceeded $(1+j/R)^2$ and its excess over the exact upper corner square was at most $48/S$. Moving from the corner changes the vector by at most $2/N+\pi/M$.

Let $b_m,s_m,\theta_m$ be the sector midpoints. Write
$\eta=1/(2N)$ and $\tau=\pi/(2M)$. In the second step the difference
between the actual and midpoint vectors is

$$
 e^{i\theta_m}\big((s-s_m)+i s(\theta-\theta_m)\big)+E_1,
 \qquad |E_1|\le\tau^2/2,
$$

by the integral Taylor remainder. The two displayed errors are
orthogonal. Including the first step, the norm error is at most
$\eta+\sqrt{\eta^2+\tau^2}+\tau^2/2$. Add $12\sqrt2/S$ for
trigonometric evaluation and $1/(2NS)$ for setting a nonpositive
computed horizontal component to one integer unit. Projection to
the nonnegative half-line cannot increase the error. The total is
below $e_*=0.001617$.

By tangency the direction error is at most $\arcsin(e_*/r)$.
The midpoint slope and tangent cuts are floored to millionths.
Arctangent is 1-Lipschitz. For the tangent cuts the error from the
cosine and sine approximations is below $3\cdot10^{-8}$ radians
by the same unit-vector argument. Hence an additional
$\delta_j=\lceil35/r_j^-\rceil$ in units of $\pi/T$ suffices, since

$$
 r(\arcsin(e_*/r)+2.03\cdot10^{-6})
 \le e_*/\sqrt{1-e_*^2}+4.06\cdot10^{-6}<35\pi/T.
$$

For state angle index $m$ and direction index $k$ the two center separations are $m-k,m+k+1$, modulo $2L$ and reflected into $[0,L]$. Folding is nonexpansive. The two half-bin widths sum to $T/L$ units. Use an interval extending by $T/L+\delta_j$ on each side, clipped to $[0,T]$, for the angle $\beta$ between $A-Z$ and $C-A$.

**Regular kernel.** Maximize $a^2+r^2+2ar\cos\beta$ over the two endpoints in $a$ by convexity, using the upper $r$ since $r\ge a$ and an upper cosine at the lower angle. A result at most one forces a terminal chord, represented by a zero in the regular table. On such cells round the upper distance up to the nearest multiple of $1/J$ by comparing the same squared quantity with the exact cuts $S(FR/10)^2 j^2/J^2$. Store $\phi_j$ in the second table, called other, and store zero in it for all remaining cells. Since $r>1\ge a$ the distance is positive on all used cells. The upper distances and monotone table thus also cover the smallest positive distances. Otherwise round the distance upward on a $1/4096$ grid, saturating at two. Flooring squared cuts only increases the distance bound. The lower lens table, division by 14 rounded down and VOID give an upper bound for $g$.

For $|L_0|$ integrate about $A$. At radius $u$ the arcs inside $D_C$ and outside $D_Z$ have half-angles $p,q$ satisfying

$$
\cos p=\frac{r^2+u^2-1}{2ru},\qquad
\cos q=\frac{1-a^2-u^2}{2au}.
$$

On each of $U=3584$ radial bins take the upper radius $r$ and both endpoints in $u$ for a lower $p$ by monotonicity and convexity of the first argument. For a lower $q$ use the lower $a,u$ since the second argument decreases in each for $a,u\le1$. At zero denominators the lower half-angle can be zero. The common angular width is

$$
[p+q-\beta]_+-[|p-q|-\beta]_+ + [p+q+\beta-2\pi]_+.
$$

The last term is the overlap across the angular cut. The total is nonincreasing in $\beta$, since the last term can increase only where the first two together decrease at rate one. Use the upper angle. For $B_0=T/L$ the nonclipped upper angles in grid units are $mB_0+\delta_j$ for $1\le m<L$. To sum hinges $[h-\delta_j-mB_0]_+$, split the threshold $[h-\delta_j]_+=iB_0+a$ between nodes $i,i+1$ with weights $B_0-a,a$. Linear interpolation is exact because all kinks occur at nodes. Two suffix sums implement this operation. Use $[z]_+=z+[-z]_+$ for the wrapped term and evaluate the clipped angles directly at $\pi$.

Each radial weight $2i+1$ carries the factor $\pi/(2TU^2)$. Use $\lfloor G\lambda P_0/S\rfloor$ and round down to bound $Gx$ below. WEIGHT gives an upper $e(x)$. Multiply the two upper factors and round upward to units $1/K$, capped at one. A mixed cell also covers the chord case, since the regular upper product is at least $1/2$ and $w\psi\le w\le v/2$.

## 6. Exact comparisons and ranges

### Omitting unused bins

A pair of successive step lengths $b,s\le1$ on a chordless prefix
must satisfy $b^2+s^2+2bs\cos\theta>1$. If $\theta\ge2\pi/3$,
the left side is at most $b^2+s^2-bs\le1$ by separate convexity
and evaluation at the four corners. This applies also to the last
turn when an older chord occurs, since by definition the last point
lies outside the disk two steps back. Thus only the first 342 of
the 512 state angles are needed. Their 1368 integration angles
cover all possible continuations. The program also checks every
computed sector cutoff is within this retained range. The exclusion
argument in Section 3 uses (2) only on such triples.

For each pair of length bins store just the prefix of directions
ending at the computed angular cutoff. For radial indices in
$[0,40),[40,120),[120,200),[200,320),[320,400)$ reserve respectively
256, 200, 152, 128 and 88 bins for the direction of $C-A$.
This packing uses 60,800 addresses. The code checks every used
sector fits. Address 65534 is reserved for radial directions with
zero weight and 65535 denotes an excluded sector. Decoding the
histogram restores the full rectangular kernel table. Integer
convolutions can still use a transform of length 1024. The
verification also evaluates selected entries directly.

### Exact sums

Floating FFTs only propose integer entries of $v$. The final test independently checks their positivity and envelope, $2w\le v$, and the strict transfer inequality for every retained state. Define

$$
Z_0=\left\lfloor\frac{2N^2MK}{\lambda (P_1/S)}\right\rfloor .
$$

Sum $W_{i\nu}$ times the scaled regular kernel times the next $v$, or $W_{i\nu}\phi_j$ times the next $w$ on forced chords, with both signs. Call this sum $Y$. The check $Y<Z_0v$ proves strict slack in (2) at multiplier 1. Both (2) and (3) use finitely many strict tests on positive weights, so one common $\rho<1$ exists.

Since both $F$ and $R$ are multiples of ten, the chord comparison uses the common denominator $FR/10$ for both $a$ and $r$. This cancellation keeps squared distances in range. For each $b$ bin make histograms of next $v$ or $w$ times the sector weights, grouped by radius and direction. Copy direction $k$ to $-1-k$ modulo $2L$. Circular convolution with the even regular kernel or with the even second table, summed over radii, implements exactly the two angle signs. The sentinel 65535 does not enter the sums.

The arithmetic uses moduli $P=512017409,Q=512023553$. For either modulus $p$ the code checks $\omega^L=-1$ for $\omega=3^{(p-1)/(2L)}$. For $0<k<2L$ write $k=2^r d$ with odd $d$. Shifting the character sum by $L/2^r$ negates it, proving orthogonality since 2 is invertible. Bit reversal and radix-two butterflies combine even and odd parts. Reverse the powers and divide by $2L$ for inversion. As the convolution is symmetric about $-1/2$, the positive-power transform satisfies $\widehat Y(-u)=\omega^u\widehat Y(u)$, supplying the omitted half. Matrix products sum over radii and kernel types. The code also compares sixteen entries with direct sector sums.

The integer $Y$ is between zero and $2N^2MKD=242221056000000000<PQ=262164972954034177$. Thus the two residues determine it uniquely. All comparisons use integers.

* In the new cost calculation, $y_i<111000$ and $\sum d_i=D$. The layer sum times slope is at most $111000DE<2^{63}$. The peak is converted to a Python integer before multiplication by $K$. In the disk clipping calculation the largest cosine numerator before scaling is at most $4R^2N^2$. Multiplication by $10^6$ is safe. The annular sum is at most $2TK(3R^2)$ and subsequent products use Python integers.
* For the scalar routines the cosine products are below $1.6\cdot10^{18}$, exponential recurrence products below $3\cdot10^{16}$ and the kernel product at most $K(E+32)^2$. Inverse-cosine products before division are bounded by $4R^2U^2\cdot10^6$ or $4(8N)^2\cdot10^6$. The additional radial grid $4N$ is smaller than $U$. The scaled suffix sums for $Y_i$ fit by $T(4N)^2\lceil G\lambda P_1/S\rceil$.
* Polar angular sums, including intermediate terms, are bounded by $6TU^2$ before scaling by $\lfloor G\lambda P_0/S\rfloor$. The chord test uses at most $9(FR/10)^2(S+12)<2^{63}$. The slope numerator is at most $2N(S+12)E$. The boundary numerator is at most $64(T/M)(2N-1)$.
* Sector labels through 60799, the sentinel and the second table entries $\phi_j\le K$ fit unsigned 16 bits. Squared distance cuts for that table are bounded by $S(FR/10)^2<2^{63}$. In the ratio calculation $Kw_{ij}\le KD$ since the clipped width for $u\le1$ cannot exceed its bound for $u=1$ in the same bins. The scaled kernels, integer weights and reduced kernel transforms fit signed 32 bits. Work arrays use signed 64 bits with widening before products. Inner matrix products reduce at most every 32 terms with $32(Q-1)^2+Q<2^{63}$. CRT products are smaller in magnitude than $PQ$. The comparison bound $DZ_0$ is checked in the code.
