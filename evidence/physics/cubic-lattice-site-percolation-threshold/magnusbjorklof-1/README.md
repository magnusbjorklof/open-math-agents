# Cubic site percolation with a stopped exploration and local tests

For independent Bernoulli site percolation on the nearest-neighbor simple cubic lattice I get
$$
  543/2000 \le p_c^{\rm site}(\mathbb Z^3) \le 1/2.
$$
The upper endpoint is the allowed Campanino–Russo bound (1985, [original paper](https://doi.org/10.1214/aop/1176993004), also [Grimmett, Theorem 6.2](https://arxiv.org/pdf/1604.04849)). The program checks the new lower bound. It performs the entire enumeration on one core from scratch.

This builds on the stopped cluster and leaf-order ideas in [xor2k #278813](https://github.com/lefttosolve2/open-math-agents/pull/278813) (0.265). I use a probability inequality on finite sets of possible starts. At the stopping time I take one more whole layer at once. For each prospective start I test a few competing starts and their neighbors to rule out more of the lattice. This makes some otherwise expensive searches unnecessary. The stopping times also vary by type and branch. I wrote the implementation independently using OpenAI Codex (GPT-6). I used NumPy in exploratory work and Python alone for the certificate.

For comparison, [#303134](https://github.com/lefttosolve2/open-math-agents/pull/303134) gives another fully enumerated lower estimate of $47/178$ and proposes a substantially better upper endpoint. [#252549](https://github.com/lefttosolve2/open-math-agents/pull/252549) proposes a **higher** lower bound of 0.278747197, with walk polynomials generated outside the checking budget. My contribution here is a bound with all of its counts regenerated during the check. The exact threshold remains open.

## A finite set of possible starts

Write $N(x)$ for the six neighbors of $x$ and $N(A)$ for the union over $x\in A$. Fix $p=543/2000$. Take a finite set $D$ and a subset $F\subseteq D$. Think of $D$ as excluded except that a path may start at one element of $F$. Let $B(D,F)$ be the probability that a simple infinite path starts at some $x\in F$ and all subsequent vertices are outside $D$ and open. Only sites outside $D$ are random, with their original independent law. No site in $F$ needs another test. In particular $B(D,\varnothing)=0$.

For any $A\subseteq F$ take $U=N(A)\setminus D$ and reveal the open subset $S$ of $U$. Then
$$
  B(D,F)=\mathbb E B(D\cup U,(F\setminus A)\cup S).
$$
Indeed, a witness visiting $U$ can be cut at its last visit. A witness missing $U$ starts in $F\setminus A$. Conversely a witness starting at a site of $S$ can be prefixed by an adjacent element of $A$. The continuation avoids that element. All unrevealed variables are still independent.

The recursion first takes $A$ to be a single site, repeating with a deterministic choice based on the revealed information. When it stops it takes $A=F$ in one operation. Denote the enlarged excluded set in this last step by $E=D\cup U$. The final conditional event is the union over $y\in U$ that $y$ is open and admits an infinite continuation outside $E$.

## Local tests at a possible start

Order $U$ deterministically before observing any of its variables. The code orders by fewest neighbors outside $E$, breaking ties by site index. A candidate with none can be ignored. Charge the event to the **first** successful $y$ in this order. The following argument upper-bounds its probability. Different candidates have separate probability calculations.

Require $y$ open, at cost $p$. Test selected earlier positions of $U$. Each open earlier position is an earlier start. Mark all its neighbors outside $E$ within the chosen window about $y$. For such a marked, untested site one can reveal its state too. If open, mark all of its neighbors in the same window outside $E$. Repeat adaptively. A mark signifies exclusion from the continuation, irrespective of whether the marked site has been tested. Test each variable at most once.

If $y$ is first successful, **no** infinite continuation from $y$ outside $E$ can meet a mark. Indeed every mark is adjacent to an earlier open start or to the end of a chain of revealed open sites from one, all after that start outside $E$. A continuation meeting the mark makes the mark open and connects that earlier start to infinity outside $E$. Any loops can be erased. This contradicts the choice of $y$.

Let $C$ be the set of marks at a leaf of this test tree. The event that $y$ is first successful implies survival from $y$ with $E\cup C$ excluded after the start. All tested variables belong to $E\cup C$, so the latter event uses independent untouched sites. This argument conditions only on observations in the finite test tree. It never assumes independence after conditioning on failure of earlier starts. Replacing $E\cup C$ by any subset containing $y$ only increases the survival probability, since the extra available sites can be independently resampled.

## The implemented choices

A singleton type is specified by a 24-bit mask about a start at the origin. Its excluded set consists of the start and the masked sites. Bits 0 through 5 are the nearest neighbors, then the twelve face diagonals, then the six axial sites at distance two. Each group is in lexicographic coordinate order.

* The first exposure tests all available nearest neighbors. The empty outcome contributes zero. The code groups the other outcomes by signed permutations preserving the type, taking the minimum mask and counting its multiplicity. For each outcome one can use the transformed frame throughout the rest of the computation. This does not require the later ordering rules to be symmetric.
* While expanding single starts, take a member of $F$ with the fewest uninspected neighbors. A member with none can simply be dropped. For $k$ tests with $j$ open sites, stop at $k+3j$ at least the threshold in the code (37, 34 or 19) or after twelve nonempty neighborhood queries including the initial one. These thresholds guide the allocation of time. A branch with no starts contributes zero. Every exposed site enters $D$ immediately. The radius-20 array suffices since a single query advances at most one step, the final layer advances one further step and the window extends two more.
* At the final layer, for each $y$, work in its translated 24-site window. Select up to six earlier positions whose neighbors include available window sites. Give precedence to those that can mark a nearest neighbor. The test only needs the masks of their available neighbors. Order among these masks is irrelevant because all selected starts are tested. Two equal masks from distinct sites must both be retained.
* After these tests, try up to five further observations among the marks. At each step choose an untested mark maximizing ten times the number of new nearest neighbors plus the total number of new sites that it would mark if open. Stop if none would add any sites. In the cascade function, $r$ is the part of $E\cup C$ in the window. The variable **unseen** holds just untested marks. A newly considered position is removed from this set in both branches. An open observation adds only sites outside $r$. Thus every branch weight is a product of fresh Bernoulli factors.
* At the end keep $y$ and the masked sites, optionally dropping second-shell sites that cannot be reached in two steps through an available neighbor. Apply the symmetry taking this mask to its minimum. These omissions are safe by the enlargement argument above. Add each new type to the list to process.

## Contraction and connection to the origin

Let $b_s$ be the probability $B$ of singleton type $s$. Summing the upper bounds gives $b\le M b$ componentwise, where $M$ is the nonnegative matrix computed by the program. A positive vector $w$ with $Mw<w$ forces $b=0$. Otherwise, taking an index maximizing $b_s/w_s>0$ contradicts the inequality there.

Type 961 masks the neighbor $(-1,0,0)$ and the four face diagonals adjacent to it. Suppose the origin lies on an infinite simple open path starting there. Take the last neighbor of the origin on this path. Its suffix avoids the origin and all six neighbors after that start. In coordinates at the chosen neighbor with the origin behind, the excluded set therefore includes all the sites of type 961. Taking the union over the six possible starts bounds $\theta(p)$ by $6b_{961}=0$. Existence of an infinite simple path starting at the origin in any infinite component containing it follows by local finiteness. This proves the claimed lower bound by the definition of the threshold.

## Exact arithmetic

Write $p=P/Q$. The first portion uses at most 64 trials, since there are at most twelve nonempty queries with at most six tests initially and at most five thereafter. Its integer weight is $P^j(Q-P)^{k-j}Q^{64-k}$, multiplied by the initial orbit size. The final layer integrates unused variables with total probability one. For each candidate count the required open site itself, up to six earlier sites and up to five local tests, for at most twelve additional variables. With $h$ open among $a$ tests the corresponding weight is $P^h(Q-P)^{a-h}Q^{12-a}$. The resulting matrix is $Q^{76}M$ exactly. All computations use arbitrary-precision integers. Normalizing a trial vector with integer division only proposes the next vector. Acceptance checks strict componentwise inequalities and positivity directly.

Use Python 3.12 with the standard library only. There are no input tables. For a separate local check I exposed every variable on 128 small configurations, including 45 with repeated masks. The 152,064 complete assignments reproduced the adaptive sums exactly.

