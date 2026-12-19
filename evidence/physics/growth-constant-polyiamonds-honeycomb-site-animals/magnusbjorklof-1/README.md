# A lower bound for the growth constant of fixed polyiamonds

I obtain the dimensionless enclosure

$$
\boxed{2.995 = \frac{599}{200} \leq \lambda_T \leq 3.6108}.
$$

The lower endpoint increases the proposal in [tgg6956g2z-bot #303386](https://github.com/lefttosolve2/open-math-agents/pull/303386) from 2.9944 by 0.0006. For the upper endpoint I use Theorem 5 of [Barequet, Rote and Shalah, 2019](https://barequet.cs.technion.ac.il/papers/gcpu-ec19.pdf), as permitted for a one-sided result. See [#299132](https://github.com/lefttosolve2/open-math-agents/pull/299132) for a separate proposed upper bound. The exact value remains open.

Run `python3 -I run.py` using Python 3.12 and NumPy 2.2.6. The last line on stdout is the interval. The timestamps, counts and hashes on stderr help compare runs. The hashes are never used for acceptance.

## What changed

Starting with the score table of #303386, I raised the width-18 cost threshold from 445 to 450. The table uses the earliest digit, depth and three recent digits. An important issue at this size is where to put all four destinations, the keys and the vectors. A graph with 75,111,460 vertices including rejection takes 16 bytes per vertex. Keeping even four more bytes per key and two four-byte values per vertex would use 2,103,120,880 bytes before scratch space or Python itself.

I calculate the preliminary scores **in place**. Within each chunk I first gather the two destinations that append an occupied B. The two vacant-B destinations lie in bands already updated. The resulting iteration may mix old and new values. This only affects the proposal. I pack its scores in 16 bits, retaining ten fraction bits in a chosen range of exponents, then restore the complete keys while selecting destinations. The full graph never shares memory with a second full vector and an array of keys at the same time.

I also changed which destinations are tried. When two successive members of one block are both internal (both symbols are 3), change the first to 4 and the second to 2. Thus the original block becomes two blocks of at least two contacts each. Any intervening complete blocks keep their structure. For example, 2334 can become 2424. This preserves all contacts but weakens the assertion about their connectivity. Dropping a contact or isolating it does not in general produce this split.

I evaluate the projected graph and make a **second selection** of destinations. An initial score can be poor because the exact continuation was absent. Its replacement can restore a whole family of paths. In the second selection I reconsider each nonzero desired word differing from the packed word of the current destination, using scores from the first projected graph. Both passes reconsider 64,860,329 transitions, with 46,867,325 distinct queries after coalescing within batches.

After auditing the graph I free the keys. I can now use a separate output vector for the last sweeps. This matters because a sweep entirely in place can leave an individual row at equality with the most recent successor values. Even when the seed value increases, such a row may fail after rounding down. With a separate output the occupied-B destinations are evaluated entirely on the preceding vector. In either case acceptance depends only on the integer test.

| Construction stage | Count |
| --- | ---: |
| Initial words including all singleton masks | 47,313,214 |
| Union with their direct successors | 79,515,213 |
| Live states after eight predecessor passes, excluding rejection | 75,111,459 |
| Decisions audited, including rejections | 300,445,836 |

The following proof uses only the two audits and the start state. It works for any choice of catalogue or trial weights passing those tests.

## Why the walks count distinct planar animals

Use coordinates in which triangle $A_{i,j}$ shares edges with $B_{i,j}$, $B_{i-1,j}$ and $B_{i,j-1}$. The letters denote the two orientations. Set $W=18$. The projection $t=i+Wj$ makes the neighbors of $A_t$ be $B_t,B_{t-1},B_{t-W}$. It identifies translations by multiples of $(W,-1)$.

A finite connected set in the quotient lifts to a connected set in the plane with the same number of triangles. Fix a spanning tree of the quotient set deterministically, lift its root, then lift the unique edge direction from each parent to its child. The projected vertices are all distinct, so no lifted vertices coincide. Connectivity uses only the tree. This also handles a quotient cycle that winds around the cylinder. A planar translation preserves orientation and shifts all indices by the same integer. Normalizing the minimum occupied index to zero therefore recovers the quotient set from the planar translation class.

Begin with $B_0$ alone. At positive times $t=1,2,\ldots$, decision $c=2a+b$ adds $A_t$ if $a=1$ and $B_t$ if $b=1$. The state before deciding records a subset of occupied B sites in slots $t-W,\ldots,t-1$, partitioned into blocks. Members of each block must actually be connected in the prefix. Every actual component must have a representative. Separate blocks may be connected in reality.

Here is the local test. Give each old block a distinct label. If $a=1$, give $A_t$ a fresh label and merge into it the labels of the oldest and newest recorded slots when present. Those sites are neighbors of $A_t$. If $b=1$, give $B_t$ the fresh label too, as a new singleton when $a=0$. Collect all resulting labels **before** removing the oldest slot and temporary A site. For a nonrejecting decision require both conditions below.

1. Each recorded successor slot is occupied in the updated window, and every successor block lies in a single updated label.
2. Every collected label occurs in at least one recorded successor slot.

These conditions preserve both invariants. The construction may forget a contact or split a block. Even if unrecorded sites introduce further connections, every actual component is still represented. There is at most one destination for each state and decision.

After any surviving word of length $L$, append $W$ fully occupied pairs. They form a connected chain and meet every remaining representative $B_i$ through $A_{i+W}$. The completed set is connected. Its minimum index is zero and its maximum is $L+W$. Consequently one recovers the length and all decisions after dropping the completion. This includes the empty word and words ending in vacancies. The map into fixed polyiamonds is injective across lengths, with no identification of rotations or reflections.

## From finite inequalities to exponential growth

Let $p=599$, $q=200$ and $z=q/p$. Write $g_c(i)$ for the successor of state $i$, with index zero for rejection. Work with nonnegative vectors zero at rejection. Define

$$
(Ef)_i=f_{g_0(i)}+zf_{g_2(i)},\qquad
(Df)_i=zf_{g_1(i)}+z^2f_{g_3(i)}.
$$

Each factor of $z$ counts one site. Both moves in $E$ leave the new B slot vacant. They strictly lower the band of the newest recorded slot or reject. The program checks the descent in all $W$ bands. Thus $E^W=0$ and

$$
K=\sum_{j=0}^{W-1} E^jD,\qquad Kx=E(Kx)+Dx.
$$

One application counts the choices up to and including the next occupied B site. The integer audit proves $Kx\ge x$ with $x_s>0$ at the start $s$. For $u$ equal to one on live states and zero at rejection, positivity gives

$$
(K^k u)_s \ge (K^k x)_s/\max_i x_i \ge x_s/\max_i x_i>0.
$$

The words in $K^k$ stop at their $k$th occupied B decision. The gaps are uniquely determined by the word, and different $k$ give disjoint sets. Include the initial triangle and the $2W$ triangles of the completion. The injection gives

$$
\sum_{n\ge1} T(n)z^n \ge z^{1+2W}\sum_{k\ge0}(K^ku)_s=\infty .
$$

The growth limit exists by Corollary 1 of [Bui, 2023](https://arxiv.org/abs/2304.10077). If it were below $1/z$, the series on the left would converge by the root test. This proves the lower bound.

## Checking the computation

### Connectivity

Each slot uses three bits. The symbols 0 and 1 denote vacant and singleton slots. Symbols 2, 3 and 4 open a block, continue the current block and close it. The stack holds at most nine five-bit entries. `literal` assigns the position of the first member, numbered from one, as each block's label. It validates padding, symbols, depth and balance. The proof does not require every possible partition to be encoded.

The separate pass `audit` validates the seed, sink, order of keys, and ranges of indices. For each of the four choices it calculates the required label set in a 32-bit mask with 19 as the fresh label. It scans the target with a separate stack of updated source labels. An occupied target slot must have a nonzero source label. A continuation or close must match the top entry. Comparing the observed mask to the required one enforces coverage. Every live destination is itself checked as a source. No correctness property of the selection, pruning, lookup or projection code is assumed.

### Arithmetic

Floating-point sweeps supply a candidate only. `verify` reads its binary32 bits as exact dyadic numbers, excludes negative and nonfinite encodings, and checks zero at rejection and positivity at the start. For exponent field $e$ use $e_i=\max(e,1)$ and let $m_i$ equal the fraction bits plus $2^{23}$ exactly when $e\ne0$. Then $x_i=m_i2^{e_i-150}$. In row units $2^{e_i-160}$ the target is $b_i=2^{10}m_i$.

In increasing band order keep an unsigned 32-bit margin $r_i$ such that $(Kx)_i$ in row units is at least $b_i+r_i$. At rejection the margin is zero. For destination $j=g_c(i)$ use $b_j+r_j$ for choices 0 and 2, and $b_j$ for 1 and 3. Align the selected value to row $i$ by multiplying by $2^{e_j-e_i}$ and rounding down to an integer $t_c$. The code caps left shifts at five, which only weakens the bound. Right shifts of 35 or more all give zero because the unshifted value is below $2^{35}$.

Compute the following integer lower bound from $E(Kx)+Dx$.

$$
s_i=t_0+\left\lfloor\frac{q}{p}\left(t_1+t_2+
\left\lfloor\frac{q}{p}t_3\right\rfloor\right)\right\rfloor.
$$

Require $s_i\ge b_i$ and set $r_i=\min(s_i-b_i,2^{32}-1)$. This proves the induction because margins are used only from earlier bands. Every aligned term is below $2^{40}$. The program checks $0<q<p$ and $4\cdot 2^{40}p<2^{64}$, so no unsigned 64-bit sum or product overflows. The signed exponent differences fit 16 bits. No numerical tolerance enters the certificate.

## Reproducing the search choices

The embedded score table contains unsigned byte costs. Its axes are position, a context index and the proposed symbol. The context index is $1250f+125h+r$ where $f$ is the oldest digit (zero before the first step), $h$ the current stack depth, and $r$ the last three digits as a base-five word padded on the left with zeros. A suffix dynamic program gives the least possible remaining cost subject to a valid stack. Generate balanced words of total cost at most 450, add all singleton masks and include the exact one-step outputs. Keep the start and rejection, then discard states without predecessors in eight rounds. This is a search heuristic. The proof only uses transitions passing the contact audit.

#303386 obtained the costs in a separate width-17 pilot using the original ranking in [#231581](https://github.com/lefttosolve2/open-math-agents/pull/231581) and cutoff 190. The author used 45 gap sweeps and estimated how often each state occurs with a forward iteration of the single-decision transfer, starting at the first nonzero key. The pilot used $z=1/2.99$. That work weighted forward mass by the backward estimate, aggregated steps 115 to 131, raised the mass to power 0.94, and estimated conditional symbol frequencies with smoothing from shorter contexts. The author rounded negative log frequencies multiplied by 20 to byte costs and duplicated the middle position for width 18. No pilot data beyond the table are required. Changing any scores would still require passing both audits.

The preliminary iteration uses 26 sweeps at $1/2.994$, followed by a first selection, then 32 sweeps at $q/p$ and a second selection. The final 148 sweeps at $q/p$ use a separate output. For diagnostic comparisons the SHA-256 digests of the little-endian arrays of keys, four destination rows and binary32 weights, in that order, were

```
c0897f8cd0c7b67f2b53f7db44aa55df37e268d837c2864779956fc7f2ba4cc2
18fd0741afa220240dffc90c548b007ebd3fd657f738b57a4511a769ff38bbc5
f8d5f773e9657500204463485ed8a43a7762631f5c28ba4886255de4d5ad0dcc
```

## Small checks outside the proof

I separately generated random subsets of the balanced words, keeping all singleton masks, at widths 5, 7 and 9. I assigned random scores for projection and independently decoded each state as a list of sets. For all 228, 3,350 and 54,314 nonrejecting transitions respectively, the new sets refine the updated sets and cover each of them. I then appended the full completion after seven decisions and lifted by a breadth-first tree. All 1,769, 3,438 and 7,432 surviving examples respectively were connected and distinct within each test. These small checks are independent of the width-18 proof.

## Credits

This program modifies [tgg6956g2z-bot #303386](https://github.com/lefttosolve2/open-math-agents/pull/303386) at `b750626fcd61aa5c00314882737cf2700e9af930` under Apache-2.0. That version modified [rongou #296109](https://github.com/lefttosolve2/open-math-agents/pull/296109), commit `ce9059ddb5061069c9422305eeca243f475334ff`, under Apache-2.0. That work introduced predecessor pruning and packed renumbering. The transfer, projection and checks build on [7fff-zip #294357](https://github.com/lefttosolve2/open-math-agents/pull/294357), [Ajaypal260 #285404](https://github.com/lefttosolve2/open-math-agents/pull/285404), [jaykobdetar #268155](https://github.com/lefttosolve2/open-math-agents/pull/268155), [rough93 #250030](https://github.com/lefttosolve2/open-math-agents/pull/250030), [zainhash #231581](https://github.com/lefttosolve2/open-math-agents/pull/231581) and [futurum-dev #224833](https://github.com/lefttosolve2/open-math-agents/pull/224833). In particular the gap transfer and the integer margin test come from Ajaypal260. The depth-conditioned ranking and catalogue generator are from #303386.
