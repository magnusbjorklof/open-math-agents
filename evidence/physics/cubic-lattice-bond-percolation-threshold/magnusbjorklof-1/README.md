# An upper bound of 0.32615 for bond percolation on the simple cubic lattice

For independent nearest-neighbor bond percolation I obtain
$$
   211/1000 \le p_c^{\rm bond}(\mathbb Z^3)\le 0.32615 .
$$
The upper estimate improves on 0.32654 in [#303369](https://github.com/lefttosolve2/open-math-agents/pull/303369). The lower endpoint is the allowance in the [problem statement](https://lefttosolve.com/physics/p/cubic-lattice-bond-percolation-threshold). Indeed [Pönitz and Tittmann, Table 2](https://www.combinatorics.org/ojs/index.php/eljc/article/download/v7i1r21/pdf/#page=9) give $\mu_3\le 4.7387$. At $p=0.211$ the expected number of open simple paths of length $n$ from zero is $c_n p^n$, tending to zero since $p\mu_3<1$. The exact critical value remains open.

I adapted the Apache-2.0 integer verifier and column argument of [treybeathard-jpg at 107f72a](https://github.com/lefttosolve2/open-math-agents/commit/107f72a933d826637c6d9a985861d63d27931605), building also on [#284706](https://github.com/lefttosolve2/open-math-agents/pull/284706), [#285639](https://github.com/lefttosolve2/open-math-agents/pull/285639) and [#294895](https://github.com/lefttosolve2/open-math-agents/pull/294895). My changes keep all endpoint alignments, use a vertical step and a simultaneous horizontal arrival together, and derive a comparison using colors of all outward edges at distance two and a further estimate at distance three. I optimized new integer parameters for this comparison. I used OpenAI Codex (GPT-6), Python, NumPy and SciPy/HiGHS for the search. Only the Python standard library is needed for verification.

## Comparing the exploration with square-lattice bonds

Write $p=P/D=0.32615$ and $r=A/B=50000001/100000000$. The [Harris–Kesten theorem](https://arxiv.org/abs/math/0410359) gives $\theta_{\mathbb Z^2}(r)>0$. We project the cubic lattice to its first two coordinates. Fix $n>1$. Start with the origin column processed and its four neighbors pending in a queue. When the queue is empty or some pending vertex has reached sup norm $n$, stop. Otherwise process its head $v$. Let $X$ be its undiscovered neighbors, excluding processed and pending vertices. Its parent is processed so $m=|X|\le3$. Discover a subset $S\subseteq X$ and append these vertices in fixed order. The visible information consists only of this history of queue operations. For $m=0$ take $S=\varnothing$.

The physical procedure below supplies a law $\rho_m(k)$ for $k=|S|$, conditional on the visible history. Given the size, $S$ is uniform. Every pending column has a site connected to the cubic origin. The initialization requires a fixed set of bonds to be open. All probabilities in the exploration are conditional on this event.

Use an independent square-lattice experiment on the box of radius $n+3$, with processed vertices removed. Its potential is the probability that some pending vertex connects by $r$-bonds to the boundary. Initially this is at least $\theta_{\mathbb Z^2}(r)$ by taking a simple path from the origin and dropping its first edge. The potential at stopping is bounded above by the indicator of reaching radius $n$. I show that its conditional expected change is nonnegative.

Delete $v$ temporarily and explore all clusters of other pending vertices. If one already reaches the boundary, both potentials have conditional value one. Otherwise remove these clusters. No open edges leave them in the graph without $v$, and the induced graph on what remains has independent uninspected edges. Since $v$ is itself a pending starting vertex before the step, any successful path needing $v$ can then start at $v$. The removed clusters give no additional routes. New starts inside these clusters cannot help after the step.

Let $i$ count the exits in $X$ still connected to the boundary without $v$. Before the step the chance of success is $1-(1-r)^i$. After the step it is the chance that $S$ hits these $i$ exits. Thus the conditional gain, integrated over the choice of $S$ and the edges from $v$, is
$$
 g_m(i)=(1-r)^i-\sum_k\rho_m(k)\binom{m-i}k/\binom mk .
$$
Here $m$ is the original size even if some exits were removed. The program checks $g_m(0)=0$ and $g_m(i)>0$ for $1\le i\le\min(2,m)$. It also checks $g_3(1)\ge g_3(2)\ge g_3(3)$. It remains to handle the case of all three exits surviving, where $g_3(3)$ can be negative.

## Retaining all outward colors

Put $v$ at zero and the processed parent to the south. The exits are west, north and east. Use the ordered second shell
$$
 J=((-2,0),(-1,-1),(0,2),(2,0),(1,-1),(-1,1),(1,1)).
$$
The last two members are shared by pairs of exits. There are nine possible spokes from exits to $J$. The counts of remaining outward edges from $J$ are at most $d=(3,2,3,3,2,2,2)$, with the parent deleted. There are no edges within $J$. All shells through distance three lie strictly inside the box.

Freeze the exterior after removing the exits and $J$. Color each surviving outward edge of $J$ red if its far endpoint connects to the boundary in this exterior, blue otherwise. At each site pad missing outward edges to $d_j$ with independent blue trials. Padding is only for an upper estimate of possible connections. Let $a_j$ be the true number of red edges, necessarily zero at any deleted site.

For each site record two bits, whether any red and whether any blue trial succeeds. Denote the two sets of successes by $R$ and $T$. Conditional on the fixed exterior, each site's two bits are independent with probabilities $1-(1-r)^{a_j}$ and $1-(1-r)^{d_j-a_j}$, independently over sites. Let $G$ be the actual set of sites of $J$ connected to the boundary with the exits still removed. Then
$$
 R\subseteq G\subseteq R\cup T.
$$
Moreover **if $R\cap T$ is empty then $G=R$**. A route from $J\setminus R$ to the boundary must first enter the exterior boundary components on a red edge. It arrived at this final departure site along a distinct blue edge, as $J$ has no internal edges. Thus that departure site would be in both sets. No padding is needed for this implication.

For fixed outward observations minimize over all $G$ satisfying these conditions. For the actual $G$ the spokes from exits to $G$ are all present as independent trials, since their endpoints survived. Pad missing spokes elsewhere by independent $r$-bonds. Merge the sites of $(R\cup T)\setminus G$ into a single neutral vertex. Any site outside $R\cup T$ has no open outward edge, so it can at most bridge its own two spokes if it is shared. These operations preserve the event $i>0$ exactly, since that event requires and suffices to have a successful spoke into $G$. On that event the operations can only add connections to $G$, so monotonicity on positive indices makes the resulting gain a lower bound. If $R$ is empty the true gain is zero.

The function **star** sums the resulting gain over all 512 spoke outcomes, using the common factor $B^9$. The table first minimizes these sums over the allowed $G$ for each of $4^7$ bit patterns. Integrating one site at a time replaces the two bits with a red count, using weights
$$
 (V^a,\ B^a-V^a)\otimes(V^{d-a},\ B^{d-a}-V^{d-a}),\qquad V=B-A,
$$
where the red bit varies fastest in code. The resulting 5,184 table values bound the gain conditional on each vector of red counts, multiplied by $B^{26}$ and the common denominator for the $g_3$ values. The all-zero entry is zero. Every other entry having any zero coordinate is checked positive. In particular any missing second-shell site is handled already.

## One additional shell

Suppose now that all seven second-shell sites survive. Let $Z$ consist of all eleven possible far endpoints of the seventeen outward bonds. Some members of $Z$ may be absent. No two members are adjacent. The number of bonds from $z\in Z$ farther into the exterior is at most
$$
 c_z=4-|\{j\in J:j\sim z\}|.
$$
Here the exterior includes any vertex outside the specified sets, even a site like $(0,-2)$ at small geometric distance.

Freeze the graph outside the exits, $J$ and $Z$, including its bonds. Call a bond from $Z$ into this graph a target bond if it leads directly into one of its boundary components. Inspect the target bonds in a fixed order up to the first success. If there is none, no exit connects to the boundary. Otherwise let $f$ be the site of this first success. Write $L$ for the actual subset of $Z$ with paths to the boundary avoiding the exits and $J$. Then $f\in L$. Each other site of $L$ needs at least one successful outward bond of its own since $Z$ is independent as a vertex set. Some of these bonds may already have failed. Pad the uninspected bonds independently to the caps $c_z$ at all $z\ne f$. We thereby have
$$
   f\in L\subseteq M,
$$
where $M$ includes $f$ and independently includes each $z\ne f$ with probability $1-(1-r)^{c_z}$. This domination needs no independence of actual boundary connections.

Conditional on the exterior the red counts are exactly $a_j=|N(j)\cap L|$, since all of $J$ survives. For each of the eleven choices of $f$, the checker averages the minimum table entry over $f\in L\subseteq M$. It takes successive subset minima along all coordinates except $f$ and checks a strictly positive integer sum. The factor $B^{c_f}$ simply pads the forced coordinate. The printed margin rounds down after the positivity test. This completes the conditional gain estimate.

The number of steps before stopping is bounded by the size of the box. Taking expectations gives a uniform positive lower bound $\theta_{\mathbb Z^2}(r)$ on the probability of reaching radius $n$ given initialization. It remains to realize the queue physically.

## Columns, thinning and vertical motion

A pending column records actual heights joined to the origin and carries a hidden integer $h\in[1,H]$, $H=9$, no larger than their number. Strictly beyond the recorded top and bottom, all vertical edges are untested. The first edge leaving either extreme may have been tested. Undiscovered columns retain all vertical edges fresh. Given the visible queue history, the hidden integers must be independent with law $\pi=\mathrm{WEIGHTS}/10^{15}$. The recorded sets need not be independent.

Initially require the $H-1$ vertical edges between levels zero and $H-1$ of the origin column open, and all $4H$ horizontal bonds there to the four neighbors open. Assign independent hidden integers with the required law. The cost is $p^{5H-1}>0$.

Use $h$ recorded heights of the column being processed, in increasing order and including both extremes if $h\ge2$. For $h=1$ use the top. Test horizontal edges at these heights into each of the $m$ undiscovered columns. They are fresh because such edges join two columns neither of which has been processed previously. Each child has an independent Bernoulli hit mask given $h$.

For a nonempty mask, retain the number of hits capped at $C=5$, a list of reduced gaps between them, and both endpoint flags. A positive index gap counts missing indices strictly between hits. It lower-bounds the number of intervening physical levels. Use a total gap budget $C$ minus the capped hit count, assigning one per positive gap while possible, then topping up in increasing gap order without exceeding any gap. Keep every physical hit even when using a smaller count. The flags identify whether the first and last selected heights were hit. For $h\ge2$ an unset flag guarantees a strict offset from the corresponding parent extreme. For $h=1$ the only hit type has both flags and just one hit. No other mask produces this type.

Compute the probabilities of sorted tuples of nonempty types, pooling over $h$. Each route in **thin** transfers a specified amount of probability from a tuple to the tuple with one specified type removed, limited to available mass. This can be done by an independent coin with probability transferred mass divided by available mass, choosing uniformly between indistinguishable labels. Unaccepted columns have no vertical tests. Probability is conserved. The resulting accepted subset is exchangeable, and its size probabilities are $\rho_m$. The denominator here is $10^{15}D^{mH}$.

### Filling gaps

For a retained gap $b$ try vertical edges from one end until a failure or $b$ new heights have been reached. If needed, try from the other end up to the remaining quota or another failure. Even at exact spacing the failed edge from the first end need never be reused. Different gaps use disjoint edges. With $q=1-p$ the probability of $j<b$ gains is $(j+1)p^jq^2$, and the remaining mass is $(1+bq)p^b$ at $b$. There are at most one fewer positive gaps than hits, and nonzero gap budgets imply fewer than $C$ hits. Thus the product of the laws can be padded to denominator $D^C$ per child.

### Growth on either side

Use only the $k$ accepted children. I describe the top side, reflecting vertically for the bottom. Put the parent extreme at level zero. Children with aligned hits start active at zero. Other children start as walkers at their own extreme hit $d\le-1$. The parent, called the hub, starts inactive. No edge leaving its old extreme is used.

For layers $t=1,\ldots,6$, use fresh edges as follows.

1. An active child or active hub tries its vertical edge to $t$. A walker tries its next edge from $d+t-1$ to $d+t$. Test the $k$ hub-to-child spokes at level $t$. The hub is reached if its own active trial succeeded or an active child succeeds with its spoke open. Every successful active child and every child with an open spoke to a reached hub is now active at $t$.
2. **Simultaneous arrivals.** A successful walker records $d+t$. If also reached through a spoke it records $t$ as well and switches to active. These levels differ because $d<0$. Otherwise it continues walking. A failed walker reached through a spoke records $t$ and can also try the backward edge to $t-1$. Its failed edge ended at $d+t\le t-1$ and the highest recorded site was at most $t-2$. Thus this extra edge is fresh and the possible extra site is new. A previously active child reached at $t$ records just one new level even if both routes succeed.
3. A child left behind enters the idle state with counter zero. Each further idle layer increases the counter up to two. If a previously idle child with counter $u$ is reached at $t$, record $t$ and try up to $u+1$ consecutive backward edges until the first failure. If its first idle layer was $s$, then $u+1\le t-s$. The suffix down to level $s$ is untested and the earlier recorded levels were all below $s$. If neither hub nor child is active after a step, idle counters can be reset. Walkers alone cannot restart the hub under this rule.

These actions are valid with any physical spacings. In particular a walker that switches to active abandons its offset walk. No later forward step reuses any of its trials. An idle child's possible backward tests stay above all its former trials except possibly for sharing an endpoint. Upper and lower edge sets are disjoint, and gap tests lie strictly between the outer hit levels or on edges from those levels into the intervening intervals. A trial beyond the last attained level can only have tested the first outward edge. The vertical freshness condition consequently holds for the new pending columns.

At the end add independent outward runs for active and walking children, stopping at failure or after enough successes to saturate the count. One may cap gains on a side at $H-1$. All attained physical heights are retained for the invariant. The code counts $u$ credits for an idle child and none otherwise. Each transition is padded to exponent $3k+1+$ old credits minus new credits, checked to cover the actual number of trials. Summing the exponents telescopes and final credits are padded. The complete side denominator is $D^{S_k}$ with $S_k=(3k+1)6+k(H-1)$. The program convolves the two independent sides, adds the hit and gap counts, and caps at $H$.

### A parent with hidden count one

If the parent has exactly one recorded height, both sides are aligned. If it has more, the selected height was the top. For each accepted child also test the fresh horizontal edge at the physical bottom. A hit adds a site and starts aligned growth on the bottom side. A miss starts a strictly offset walker from the selected height in reflected coordinates. The two sides are still disjoint. In either case the top is aligned.

To obtain one reduced law valid in both cases, the function **singleton_law** couples their sorted extra counts. Process first-case mass from large sums downward. Match any part to a second-case tuple that dominates it coordinatewise. If some part is unmatched, decrease the largest coordinate by one and resort, then process that mass at the smaller sum. The decreased tuple is coordinatewise no bigger than the original. The code checks that no unmatched mass remains. Adding the first hit gives a common lower law. This procedure yields a coupling with either physical case by retaining the history of the mass transfers and conditioning on the observed tuple.

### Transport and induction

For each $m$ and each $k\ge1$ up to $m$, the program pools the sorted tuples of reduced counts with their thinned probabilities. Its integer total is the numerator of $\rho_m(k)$ times $D^{2S_k+Ck}$. Dividing by those factors gives the conditional supply law when the total is positive. The desired demand law is the sorted product of $k$ copies of $\pi$. The program cross-multiplies both laws to equal integer mass. A maximum flow checks that all excess supply reaches the deficits along edges decreasing one entry by one and resorting. Keeping matched mass in place and decomposing the rest into paths gives a coupling with the desired tuple coordinatewise below the available one.

The reduced counts are exchangeable given the accepted subset. Indeed the horizontal observations are identically distributed across the fresh neighbors, the thinning respects permutations, and the vertical procedures are symmetric in accepted labels. In the singleton coupling and in the final transport, sort the available counts with independent uniform tie breaking, use the conditional transport at that sorted input and undo the sorting permutation. Under exchangeability this permutation is uniform given the sorted input. In particular the final labeled counts have the independent product law $\pi^{\otimes k}$.

All reduced growth laws depend on the popped hidden count and fresh randomness, with no residual dependence on actual spacings. In the one-count case the common law has this same property. The visible subset selection does not use any other pending count. Consequently the remaining pending counts keep their independent law after conditioning on the visible discovery, and the new hidden counts are independent of them. This proves the queue invariant including steps with zero new children.

On reaching radius $n$ we therefore have a physical open connection at least that far. The probability is at least $p^{5H-1}\theta_{\mathbb Z^2}(r)>0$ for every $n$. An origin cluster reaching arbitrarily far is infinite, giving the upper endpoint.

## Replay

Run the supplied program under Python 3.12. All decisions about masses, shell inequalities and flow saturation use arbitrary-precision integers. The printed diagnostics are rounded down and play no role in the decision. The table of deletion budgets and the nine weights are search outputs. The program regenerates each transition and checks all resulting inequalities, so numerical optimizer tolerances do not affect the certificate.

