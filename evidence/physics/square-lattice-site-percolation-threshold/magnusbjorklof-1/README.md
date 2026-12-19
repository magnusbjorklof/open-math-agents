# Square-lattice site percolation with independent slope choices on each segment

I obtain the two-sided enclosure
$$
   0.590779 \le p_c^{\rm site}(\mathbb Z^2) \le 0.593517.
$$
This tightens the interval $[0.59076,0.59355]$ in [#303805](https://github.com/lefttosolve2/open-math-agents/pull/303805) by $0.000019$ below and $0.000033$ above. The width decreases from $0.00279$ to $0.002738$. The exact threshold remains open.

I adapted the Apache-2.0 verifier and score data of [treybeathard-jpg at 123e2bc](https://github.com/lefttosolve2/open-math-agents/commit/123e2bc817336cd1ca04ef3105c750b3c21dc024) building on [mrcoven94 #282944](https://github.com/lefttosolve2/open-math-agents/pull/282944) and [rongou #295701](https://github.com/lefttosolve2/open-math-agents/pull/295701). The mathematical approach follows [Su Xu](https://hexagonmath.org/pdf/2611.01212v3) and [Zijian Hu](https://hexagonmath.org/pdf/2612.01556v2). I used OpenAI Codex (GPT-6), Python, NumPy and SciPy/HiGHS. Verification needs only Python 3.12 and NumPy.

## Changes to the comparison

The two slopes at each step are chosen independently of adjacent steps. They determine a continuous density trajectory with possible corners. A common positive factor multiplies all edge and diagonal scores on an individual step. This preserves cancellation and allows an adjustment between the two color inequalities with very little extra data. A further 10,284 integer corrections shift individual quadratic scores by constants on their respective steps.

For the numerical search I compared the pivotal contribution with the combined overlap contribution for each exterior pattern and each Bernstein coefficient. The ratios give upper and lower constraints on a common multiplier. I adjusted the two slopes together based on order statistics of those constraints, allowed some violated rows, then used sparse linear programs to repair the individual scores. This was a search heuristic. The program rebuilds and checks all coefficient inequalities with the final rational choices.

## The paths and their implications

Let $p_4$ and $p_8$ be the independent site thresholds on the square lattice with four and eight neighbors respectively. Use [Russo's matching theorem](https://math.bme.hu/~balint/oktatas/perkolacio/percolation_papers/russo_2.pdf) giving $p_4+p_8=1$, and [subcritical exponential decay](https://math.bme.hu/~balint/oktatas/perkolacio/percolation_papers/aizenman_barsky.pdf) for these finite-range models.

Use probabilities $a$ on odd sites $A$ and $b$ on even sites $B$. For target $t$ let $q=1-t$ and $h=q/36$. On $0\le s\le q$ take $a=1-s$ and start $b(0)=q$. On step $i$ let $u=(s-ih)/h$. With slopes $c_0,c_1$ taken from positions $2i,2i+1$ of the corresponding list divided by $10^8$, set
$$
 c(u)=(1-u)c_0+uc_1,\qquad
 b(s)=b(ih)+hu(c_0+c(u))/2.
$$
Thus $db/ds=c$ in step interiors. At the joins $b$ is continuous. All site probabilities lie in $[2/5,1]$. At $s=0$ every odd site is open, so the even sites communicate at Manhattan distance two. In the basis $(1,1),(1,-1)$ this is precisely the eight-neighbor model. Exponential decay for the even sites is equivalent to that of the full model at this endpoint by adding at most a single step at each end.

Below I prove that exponential decay propagates along the path in direction $-m$.
* For $m=-1$ take $t=0.590779$. The exact endpoint is $b(q)=472624059899879/800000000000000>t$. If $p_4<t$, then $q<p_8$. Propagation from zero gives exponential decay at $(t,b(q))$, hence also at uniform $t>p_4$, a contradiction.
* For $m=1$ take $t=0.593517$. The endpoint is $b(q)=2136642756767827/3600000000000000<t$. If $p_4>t$, exponential decay holds at uniform $t$ and hence at $(t,b(q))$. Propagating back to zero gives exponential decay for $q>p_8$, again a contradiction.

## Local functions

For two distinct sites $x,y$ let $F$ indicate an open connection inside a large finite square. Consider centers $v$ whose radius-three Manhattan ball is inside the square and avoids the two endpoints. Write $D_i$ for the Manhattan ball of radius $i$ at $v$. Condition outside $D_2$. There are thirteen free bits, including eight boundary pins at distance two. Only the connectivity among open sites of the twelve-site ring at distance three and the two marked components of the endpoints can matter. A nonconstant restriction needs the endpoints in distinct open exterior components both incident to the ring.

The exterior components induce a noncrossing partition of the open ring sites in cyclic order by planarity. The code enumerates these partitions by choosing the block of the first vertex and recursing on its gaps. It uses square symmetries to reduce equivalent choices. A nonaxial ring site with both flanking ring sites open in other blocks is isolated in the exterior. Indeed each of its two outward neighbors touches one flank and would merge the blocks if open. Such a site can only be an unmarked singleton. It still connects its incident pins.

Replace each exterior component by a clique on its incident open pins. If the marked pin sets $X,Y$ are nested, connection is exactly the OR of the smaller set. The enumeration retains all resulting OR functions and checks that their canonical masks are $1,3,5,17$. Otherwise any open pin of $X\cap Y$ already gives success. The remaining cliques may therefore omit these pins. Cliques of size at most one or contained within a marked pin set add no connectivity. The sorted reduced triples are canonical under the square symmetries and interchange of the endpoint names.

The code constructs their Boolean truth tables in parallel across all $2^{13}$ assignments. It connects the four inner arms using the center and shared pins, takes transitive closure, and eliminates unmarked exterior cliques. The result has 28,204 distinct nonconstant truth tables. As an independent local diagnostic I checked sixteen assignments on each of 59,765 reduced triples against explicit graph traversal, including both extreme assignments. The exhaustive argument uses the full truth tables.

## Cancellation and propagation

Let $I_v$ be the indicator that changing $v$ from closed to open changes $F$ from zero to one. Define $H_v$ as the average of four scores for nearest-neighbor pairs incident to $v$. Each score depends only on the Boolean restriction obtained by conditioning outside the two radius-two balls' intersection. Orient each such pair from odd to even and identify reflected frames. There are 2,362 nonconstant labels. For diagonal pairs use the analogous average $G_v$ with a separate table per color. These pairs have equal colors. Identify reflections across the pair axis, and negate the score on reversing the pair. A label equivalent to its own reverse gets zero. There are 1,709 signed pairs of labels per color. All constant restrictions have score zero.

Both overlaps contain eight sites. Fixing the five omitted bits for each of the four directions gives the appropriate restrictions from the original thirteen-bit table. Rotations permute the directions in each average, and reflected frames give the same oriented values. This justifies using a single representative of each square-symmetry orbit.

For color $A$ put $(\sigma,d)=(m,1)$, and for $B$ put $(\sigma,d)=(-m,c)$. The verifier proves on every step, for every exterior, that
$$
 \mathbb{E}[\sigma(-d I_v+H_v+G_v)\mid\text{outside }D_2]\ge0 .
$$
Here $H,G$ include the common positive multiplier described below. A constant restriction contributes zero. Sum over the tested centers. Both contributions of a nearest-neighbor pair cancel because $\sigma$ changes sign. Both contributions of a diagonal pair cancel by antisymmetry. Only pairs reaching an untested center can remain.

By differentiating the finite product measure, $m\,d\mathbb E[F]/ds$ is precisely the sum of the signed pivotal contributions $-\sigma d\,\mathbb E[I_v]$ over all sites. Set $f_N=\mathbb E[F]$ in the square of radius $N$. The score magnitudes are bounded by two and $0<c<2$. Put $\rho=2/5$. Conditioning away from a single site gives $\mathbb E[I_v]\le f_N/\rho$. For an overlap, a nonzero score implies a nonconstant increasing restriction. Opening all eight sites then forces success, so the expected absolute score is at most $2 f_N/\rho^8$. Thus all omitted terms near the endpoints are bounded in total by $K f_N$ with $K$ absolute.

Write $h_j(s)$ for the maximum over the two source parities of the probability of reaching sup distance $j$. For fixed $x,y$ the $O(N)$ wall terms require a connection to distance $N-O_{x,y}(1)$, since some assignment of the tested variables near the wall changes the connection event. The part up to that neighborhood uses only exterior sites. Therefore for distance $\ell$ in direction $-m$,
$$
  d f_N/d\ell \le K f_N + O(N h_{N-O_{x,y}(1)}).
$$
This holds on step interiors. Integration across the joins is valid by continuity.

For completeness the set of parameters with exponential decay is open. If a path reaches distance $L+1+j$, take the last vertex on the path in the source cluster explored inside radius $L$. The next vertex must be just outside the box, since an open neighbor inside would be in the explored cluster. Conditional on the exploration, the remaining path avoids that cluster, and all other tested sites are closed. The union bound over at most $16L$ outward edges gives $h_{L+1+j}\le16Lh_Lh_j$. Thus $16Lh_L<1$ implies exponential decay. This strict finite condition is open and a finite cover gives uniform exponential decay on compact subintervals of the decay set.

On such a subinterval integrate the differential bound and exhaust the lattice. The wall term vanishes uniformly. The resulting infinite-volume two-point probability is bounded by its starting value times $\exp(K|\Delta s|)$ for every fixed pair. The constant is independent of the pair. This inequality extends to a limit endpoint by lower semicontinuity of the infinite-volume probability, a supremum of continuous finite-volume probabilities. Summing the exponential two-point bound over a square boundary gives exponential decay there as well. Hence the connected decay interval containing the start must reach the other end.

## Integer checks

The reference scores are continuous piecewise quadratics, subdivided exactly into 36 pieces by de Casteljau subdivision. The earlier linear corrections and the new constant shifts enter the three quadratic control points of each step. The decoder checks all stream lengths, successive indices and entry bounds. Second differences have absolute value at most $4\cdot200000$ before two cumulative sums along 25 entries. The reference values, original corrections and new shifts are checked separately before addition. Combined corrections and control points are checked again. The unscaled controls are integers bounded in magnitude by $18\cdot200000=3600000$ and use this denominator.

On each step let $\delta$ be the signed integer in the shift list and $w=1-\delta/10^8$. The program checks $|\delta|\le10^6$. The actual multiplier on both score families is $1/w$, so all scores are bounded by two. Multiplying the desired inequality by $w$ leaves the scores in the unscaled representation and multiplies only the pivotal term by $w$. The calculation does exactly this for each color.

The pivotal histogram counts the twelve noncentral bits by counts among eight same-color sites and four opposite-color sites. Nearest-neighbor overlaps omit five same-color sites, diagonal overlaps omit three same-color and two opposite-color sites. The averages supply a factor $1/4$. The code multiplies probability polynomials in the unnormalized basis $u^i(1-u)^{n-i}$. The largest degree is $8\cdot2+4+1=21$. Multiplication by powers of $u+(1-u)$ elevates the terms to this degree and division by $\binom{21}i$ converts to Bernstein coefficients. Nonnegativity of every coefficient suffices for the whole interval.

The 99 row entries are bounded by the appropriate binomial counts, multiplied for scores by four directions and the control denominator. Intermediate signed sums are safe in 64 bits, with at most 128 score entries per bin. Each rational weight times $10^{16}$ is truncated toward zero with error less than one unit. Before the integer dot products the program checks that the sum of absolute product bounds is below $2^{63}$. The total possible error is below the sum of the row caps. All results below that cutoff are checked by clearing denominators in arbitrary-precision integers. This run used 1,671 such checks on the lower path and 2,589 on the upper. No floating-point decision enters acceptance.

