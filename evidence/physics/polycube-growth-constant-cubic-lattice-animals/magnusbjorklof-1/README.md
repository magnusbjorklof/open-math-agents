# Separated ladder lifts for the cubic lattice

For fixed polycubes up to translation I obtain the dimensionless enclosure

$$ 7.4493 \leq \lambda_3 \leq 9.3835. $$

The proposed lower endpoint improves on [Xiongty0722, #321217](https://github.com/lefttosolve2/open-math-agents/pull/321217), which gives 7.436728. The upper endpoint uses the [one-sided allowance](https://lefttosolve.com/physics/p/polycube-growth-constant-cubic-lattice-animals) from [Barequet and Shalah](https://doi.org/10.1007/s00453-022-00948-6). The exact value remains open.

The key change is a waiting time. Select a ladder when it is profitable, count all of its connected two-colour lifts, then skip the next 31 integer positions. This guarantees disjoint supports. A second vector prices the waiting period using the ordinary count without lift bonuses. Section 2 proves the resulting growth inequality with two vectors even though the count has 32 counter values. Section 3 describes an additional improvement to the finite graph by simultaneously trimming two runs.

I adapted Apache-2.0 code and explanations from [#321217, revision aef5f84](https://github.com/lefttosolve2/open-math-agents/commit/aef5f84d7baa89637a00c0b10881300a2537c0a5), including the local ladder enumeration, projection, catalogue, graph audit and dyadic test. That work builds on [treybeathard-jpg #299368 at 2722c55](https://github.com/lefttosolve2/open-math-agents/commit/2722c550ae410faae02a5f690bfc3e4b2293aa6f) and [rongou #296187 at 8373bf9](https://github.com/rongou/open-math-agents/commit/8373bf98dec91c26f8e8bc33bece6f19aa8a7b6a). Earlier credits appear below. This computation uses OpenAI Codex (GPT-6), Python and NumPy.

## 1. The graph and the lift

On the integers join two vertices at absolute difference 1, 25 or 31.
For a finite connected set with minimum zero, take a rooted spanning tree
and lift its root to the origin. Replace its signed steps by signed unit
steps along the three coordinate axes, in that order. Each lifted vertex
maps to its original integer under
$$
 \pi(x,y,z)=x+25y+31z.
$$
Distinct vertices therefore remain distinct. The lifted set is face
connected and has the given cardinality. Additional adjacencies are
harmless. A translation of the lift translates its projection by a
constant. Subtracting the least projected integer recovers the original
set. Thus distinct normalized sets yield different fixed polycubes.

### A state records only witnessed connections

Start with position zero occupied and process positions $1,2,\ldots$
in order. After position $L$ the window runs from $L-30$ through $L$.
Positions below zero are vacant. Number the window from 0 to 30 in
increasing order. A state remembers some occupied positions, called
contacts, grouped into blocks. Maintain both of these properties.

* Every contact is really occupied, and members of any one block are
  connected through already occupied sites.
* Every actual component of the occupied history contains at least
  one contact.

Several blocks may lie in the same component. Forgetting a contact
does not remove the corresponding occupied site from the history.
The seed remembers site zero in position 30 by itself.

Suppose $L+1$ is occupied. Its possible previous neighbours are at
positions $0,6,30$. Merge all blocks meeting these positions with
the new site, even if a joining block will immediately lose its last
old position. For a vacancy leave all blocks as they are. Then shift
the window once, losing position zero and moving the new site, if
present, into position 30. If any block disappears, reject that move.
Call the surviving blocks the **literal output**.

The literal update preserves the two properties. Every merge uses
a real edge. Older connections still exist, and any unobserved
connections can only reduce the number of actual components. Each
old component has a represented block, which survives on its own or
through a merge. The new site, when present, has a block as well.

A deterministic move may reject any word, using the absorbing sink
at index zero. To keep a word it must give a legal literal update
and satisfy two further tests.

1. Each destination block is a subset of one literal output block.
2. Each literal output block has a contact retained in the destination.

The first test preserves the witnessed connections. The second
keeps every component represented. By induction both properties
therefore hold along every surviving word. This argument allows the
destination to forget sites and even to split blocks. The proof works
for any choice of moves satisfying the tests.

### Finishing a word

Append the 31 occupied positions $L+1,\ldots,L+31$ outside the
automaton. They form a connected interval. Each contact at position
$t$ in the original integer coordinates is connected to $t+31$ in
this interval. All components therefore join it. The largest
integer in the completed set recovers $L$ by subtracting 31, and
the positions up to $L$ determine the word.

## 2. Counting lifts on separated ladders

Fix the completed integer set $S$. Its minimum is zero. A fixed polycube is considered up to translation alone. Any connected lift with exactly one cell above each integer of $S$ thus determines $S$ by normalizing its projection. It also determines the displacement between any two labelled cells. These displacements will distinguish our lifts.

### Local construction

For an occupied decision at $t$ put $b=t-31$. Use only the retained contacts in the source mask and the new site. The ladder has bottom row $b+j$ and top row $b+25+j$ for $0\le j\le6$. In the program these are bits $j$ and $7+j$ respectively. Bit 13 is implicit. Horizontal steps have length 1 and rungs have length 25. Call the decision marked if the bottom left corner is present and connected to the top right by ladder edges. There are 288 marked masks among the 8,192 possibilities. The lookup reads the bottom row from the low seven bits and the upper row from bits 25 through 30 of the mask plus the new site. Unmarked decisions have weight one.

Use the ladder’s connected component containing them, called the core. For a core site in column $j$ and row $r\in\{0,1\}$ with colour $z$, use the local coordinates

$$ (j,r,0)+z(-6,-1,1). $$

Their projected offset is $j+25r$. One option colours everything zero. For other options give the bottom left colour zero and the top right colour one, and require both colour classes to induce connected subgraphs in the ladder. The two corners then differ by $(0,0,1)$, so the extra edge of length 31 connects the two classes in the lift. In all options the core is connected. Displacements from the bottom left recover every colour. The program enumerates every subset of the noncorner sites and checks both classes by flood fill.

### Selecting ladders with a waiting time

For a fixed surviving word, select some marked occupied decisions deterministically. Require at least 31 intervening **positions**, including vacancies after each selection, ignoring the final interval. If two selections occur at positions $t<t'$, then $t'-t\ge32$, so the integer intervals $[t-31,t]$ and $[t'-31,t']$ are disjoint.

Use the whole corner component in each selected ladder. Let $M_i$ be the number of its options at the source $i$. Make all these choices independently. Each resulting piece is connected and its coordinates project to the correct integers after translation. Contract these pieces in the connected integer graph of the completed word, leaving the other vertices as singletons. Take a spanning tree and translate pieces along it, using one actual integer edge per tree edge, lifted to the corresponding signed unit step. No collisions are possible because the projected labels are distinct. Translate the cell over zero to the origin.

The normalized projection recovers the word, hence the selected ladders. Inside each, relative coordinates recover the colouring because the bottom left has colour zero. Different choices therefore give distinct fixed polycubes, even when some tree edges acquire extra neighbours. This yields the product of the $M_i$ over selected sites. No multiplicity is counted for the choice of which ladders to use.

### A pair of vector inequalities

Let $E,D$ denote the vacancy and occupied transitions. Index zero is absorbing. Group decisions into some vacancies followed by one occupied site. The checked band order implies $E^{31}=0$ as a map to the sink. For weights $w$ define
$$
 (T_w u)_i=\sum_{k=0}^{30} w(E^k(i))u_{D(E^k(i))}.
$$
Each word ending in an occupied site has just one such parsing after the seed.

Take $r=7.4462$ and $R=7.4493$ and put $a=r/R<1$. The program checks two nonnegative vectors $v,x$ with zero sink and positive seed, satisfying
$$
 v_{D(i)}+R v_{E(i)}\ge r v_i\quad(\text{all }i),\qquad x\ge v,\qquad T_wx\ge Rx.
$$
For each marked $j$ with $x_{D(j)}>0$ use
$$
 w(j)=\max\left(1,\frac{1}{q}\left\lfloor
 q M_j a^{31}\frac{v_{D(j)}}{x_{D(j)}}\right\rfloor\right),\qquad q=10^6 .
$$
Use one elsewhere. These are comparison weights, not independent counts of fractional lifts.

Start ready, with counter zero. At each position, if the counter is positive, decrement it by one without selecting anything. If ready, a vacancy keeps the counter at zero. An occupied decision at source $j$ when ready selects the ladder exactly when $w(j)>1$. In that case realize all $M_j$ choices and set the counter to 31. Otherwise remain ready.

Let $F$ be the resulting integer counting operator from one occupied site to the next, grouping any intervening vacancies. Its states include the counter. Put $u(i,0)=x_i$ and $u(i,d)=a^d v_i$ for $1\le d\le31$. When ready, a selected term contributes $M_j a^{31}v_{D(j)}\ge w(j)x_{D(j)}$. An unselected term gives $x_{D(j)}$. Thus $(Fu)(i,0)\ge (T_wx)_i\ge R x_i$.

Induct on the waiting counter. From $d>0$, the next position is either occupied, ending the group, or vacant, leaving the rest of the group to start at $E(i)$ with counter $d-1$. Thus
$$
 (Fu)(i,d)=u(D(i),d-1)+(Fu)(E(i),d-1)
 \ge a^{d-1}(v_{D(i)}+R v_{E(i)})\ge R a^d v_i .
$$
This also holds for $d=1$ because $x\ge v$. A group with 31 leading vacancies reaches the sink and contributes zero, so the recurrence agrees with the 31-term cutoff. This is the reason two vectors suffice even though the count has 32 counter values.

By positivity $F^k u\ge R^k u$. Each surviving path from the ready seed with $k$ groups gives a completed word of size $k+32$, counting the seed and the 31 finishing sites. Its multiplicity is exactly the product used in the lift construction. The sink contributes zero. Therefore
$$
 A_3(k+32)\ge R^k x_{\rm seed}/\max_{i,d}u(i,d).
$$
Taking roots and using existence of the stated limit proves the lower endpoint.

## 3. Enlarging the finite graph

This section describes the search. The two independent tests in
Section 4 check the resulting arrays in full.

### Direct links and the sixth run

Write $m$ for the number of contacts, $r$ for the number of maximal
consecutive runs and $c$ for the number of pairs of contacts at
distance 25. Such a pair must already be connected. It restricts
the possible partitions of the runs. The inherited search uses the score
$$
 m+2r-\min(c,2)+[c=0].
$$
Here brackets denote an indicator. For each retained partition
the score must fit the following limit.

| Runs | Blocks | Limit |
| --- | --- | --- |
| 1 to 3 | any | 19 |
| 4 or 5 | 1 | 19 |
| 4 or 5 | 2 or more | 18 |
| 6 | 1 through 4 | 18 |
| 6 | 5 | 19 |
| 6 | 6 | 20 |

The catalogue change made in #299368 relative to #296187 is to give one more unit to four- and
five-run masks in one block, and six-run masks with one or two
blocks. In these cases many frontier sites already agree on a
connection. Keeping one more can preserve a later join. The four
increases add 769,398, 2,610,605, 352,009 and 4,858,771 live
rows respectively. No improvement in rate is assumed from this
choice. Every resulting transition and row is checked.

For instance the five-run support $\{0,1,4,5,10,16,25,26\}$
has two such pairs. It scores 16. The support
$\{0,1,4,5,10,16,23,24\}$ has the same run lengths, scores 19
and exceeds the budget if there are two or more blocks. A sixth run is particularly useful
when the new contact forms a component of its own. Losing the last
contact of a component would force rejection.

The score may rise on a vacancy. In particular shifting out the
oldest site can destroy the sole direct pair. The algorithm uses
continuation estimates to choose what to discard on **both** types
of moves.

### Two-run trimming

I keep the catalogue and local lift construction of [Xiongty0722, #321217](https://github.com/lefttosolve2/open-math-agents/pull/321217), but change the transitions used to count words. An important case for this graph is a move over budget by **two units**. Neither end of a two-contact run can be shortened by two without losing the run. Instead we can keep a contact on each of two runs.

For a proposed output with at most six runs, take two distinct runs each having length at least two. Remove a single endpoint from each, trying all four combinations. Each run remains a nonempty interval. Gaps can only grow, so the ordered list of runs and its partition do not change. Every retained contact is inherited, and every previously represented block remains represented. For example, two double runs at slots 4, 5 and 10, 11 may become single runs at 4 and 11. There is no requirement that these two runs represent the same component.

The cost reduction need not be two. An endpoint can participate in a distance-25 pair, so losing it can increase the surcharge. I recompute the pair count and the entire score, including the zero-pair term. A successful lookup must give the proposed mask and exactly the same ordered partition. Compare the candidate with the other legal projections using the pilot value. Only a strictly better candidate replaces the current choice. The procedure applies to both occupied and vacant moves in each of two passes. The literal audit later checks every move, even one that never used the new procedure.

In the pilot sweeps I gather occupied successors into the new output and vacancy successors into a temporary buffer. This uses the checked band order of vacancies. Clipping is an option only in the heuristic gathers. The proof checks the graph indices and evaluates the actual successors with exact dyadic arithmetic.

### Construction and storage

1. Grow support masks one bit at a time in numerical order.
   During enumeration ignore the surcharge for $c=0$, since a later
   bit could form a direct link. For the retained masks group the
   run partitions by their labels in order of first occurrence.
   A run has only one label because consecutive sites are adjacent.
   For each mask record its run count, score and pairs of runs
   forced to have equal labels by the 25-step edges. There are at
   most 15 pairs of runs. A bit set of these requirements lets the
   program filter the partition list once per combination.
2. There are 10,926,082 masks with a nonempty list. Their 438
   combinations of tests give 78 distinct partition lists.
   A one-byte index per mask selects the list. `unpack` expands each stored mask into
   its sorted keys using the lengths and offsets of the lists.
   The proposal uses an 11-bit partition index. Temporary words
   can have a seventh run before trimming. The index arrays for the
   two decisions use signed 32-bit integers.
3. Start with the first removable oldest run head, repeating while
   necessary. For excess runs try dropping a singleton whose block
   has another run. In the search a failed choice can go to the sink.
   Try alternatives for trimmed moves using the pilot weight of each
   prospective destination. The choices include deleting a redundant
   run, removing several contacts from either end of one run, and
   shortening by one followed by greedy trimming. Look up the actual
   key before accepting a change. Keep a single destination for each
   decision.
4. I use two pilot passes of 38 steps each. The pilot uses two binary32 vectors overlaid on the
   disposable 64-bit key table. Copy its scores onto the vacancy
   array, then restore the keys using the shared lists. First improve
   occupied moves. Rebuild vacancy moves from high index to low,
   comparing the alternatives before writing back the current batch.
   Their actual destinations have smaller masks and thus use earlier
   scores. This lets the scores and the reconstructed vacancy array
   share their allocation.
5. Expand the keys to the literal format below and freeze the graph.
   After the audit, record the 187,295 marked source rows and release the key table. Use 510 sweeps of the single-position operator $v_{E(i)}+v_{D(i)}/R$ to propose $v$, rescaling by powers of two. Check the single-position inequality for every row.
6. Start the proposal for $x$ at approximately $1.05v$. Sweep 160 times in place, updating the vacancy term in band order. For an occupation use the maximum of the plain successor estimate and, where available, the estimated reward including the wait. The search rate is slightly higher than the target. These steps only suggest bit patterns. The proof checks the resulting arrays independently of convergence, the rate estimate and floating-point rounding.

## 4. Exact checks and error analysis

### Decoding and auditing the transitions

Each final key is an unsigned 64-bit integer. The upper part,
above the low 20 bits, must be a 31-bit mask. Consecutive set
bits starting at the least set bit form a run. If its first
power of two is $f$ and the first later zero bit is at power
$h$, the run mask is $h-f$. The 32-bit operations on unsigned
words use modular negation to isolate a low bit. There is a zero
available at bit 31 even for a run ending at bit 30. The zero
mask gives an empty run. The first run gets label 1. The low
20 bits supply the remaining five labels in four-bit fields.
`decode_blocks` checks labels of present runs to be between
1 and 6 and rejects leftover contacts. OR the disjoint run
masks of each label to obtain the block masks.

The seed must have the single required contact, the sink none
and each live source at least one. Both successor arrays are
checked for correct size, integer indices, range and sink
behaviour. For every live source, `exact_blocks` constructs
the literal outputs by bitwise operations on its block masks.
A nonempty block can disappear only if it is just bit zero
and has not joined the new site. For each nonsink successor
`audit` rejects this event and checks both subset and coverage
from Section 1. In particular the test for a retained subset
of some literal block is applied to **each** destination block.
The union of destination masks must intersect **every** nonempty
literal output block. This covers both choices in every row,
or 247,519,976 decisions. The graph is read-only through this
check and the final comparisons.

### Rational subeigenvector test

`weighted_verify` reads the proposed binary32 bit patterns as integers.
It rejects negative signs, exponent fields 255, a nonzero sink
or a zero seed. For exponent field $a$ and low 23 bits $f$ put
$$
 e=\max(1,a),\qquad m=f+2^{23}[a>0],\qquad v=m2^{e-150}.
$$
This defines the exact witness, including zero and subnormals.
No rounding model for the floating-point search is needed.

Apply this definition to both vectors. Comparing the unsigned bit patterns of finite nonnegative numbers checks the componentwise order. For a marked row, use the mantissas and exponents at the occupied successor to compute the quotient defining $w$. The numerator uses $q M_j$ times the mantissa of $v$, shifted by its exponent, times the numerator of $a^{31}$. The denominator uses the corresponding shifted mantissa of $x$ and the denominator of $a^{31}$. These are arbitrary-precision integers. The stored excess over $q$ is checked to be at most $10^9$ before conversion to unsigned 32-bit.

For the first test let $p=qr$ and $P=qR$. Check $qv_{D(i)}+Pv_{E(i)}\ge p v_i$ by the integer deductions described below. Failure on a single row aborts. The program checks $p<P<2^{23}$.

For the second test, the notation below uses $v$ for its witness (called $x$ in Section 2), $p/q$ for its rate $R$, and $w$ for its comparison weights.

The band cut points must be nondecreasing, cover the live rows
exactly and place $E(i)$ strictly below the first row of the
band containing $i$. In ascending order of bands try the short
inequality
$$
 q w(i) v_{D(i)}+p v_{E(i)}\ \ge\ p v_i.
$$
This suffices since $(T_wv)_i=w(i)v_{D(i)}+(T_wv)_{E(i)}$ and
$q (T_wv)_{E(i)}\ge p v_{E(i)}$ has already been established,
including at the zero sink. For any inconclusive short test
the program uses the defining sum for $q(T_wv)_i$ directly, with
at most 31 terms. It aborts if the comparison still fails.

In units of $2^{e_i-150-16}$, the right side is the integer
$p m_i 2^{16}$. For a term with coefficient $h=p$ or $q w(j)$ at occupation source $j$
and vector entry $j'$, deduct
$$
 \min\left(R,\left\lfloor h m_{j'} 2^{e_{j'}-e_i+16}\right\rfloor\right)
$$
from the remaining amount $R$. The direct test starts from the
remaining amount after the first occupation term alone. Floors
can only weaken the test, so reaching zero proves the inequality.

The program checks $0<q<p$, $p 2^{24+16}<2^{63}$ and $\max_j(q w(j))2^{24}<2^{63}$. Thus initial
amounts and unshifted products fit in unsigned 64 bits. The signed
exponent differences with guard offset fit in 16 bits. A right shift
of 63 or more gives zero. Before a left shift by $k$ compare the
unshifted term to $R$ shifted right by $k$. If larger it covers the
remainder and the program clears the term before doing the shift.
Otherwise the shifted result is at most $R$. Truncating a larger left
shift to 63 is safe because any positive product then already covers
$R$. The deductions cannot wrap. The final lower endpoint is
therefore proved with integers.

## 5. Reproduction and credits

In a separate small test I enumerated all 3,508 connected local lifts across the 288 masks using explicit coordinates and face adjacency. I checked 66,560 pairs of endpoint deletions, all 96 rows of a three-state example with 32 counter values and 1,770 comparisons of the reward arithmetic to rational calculations, including subnormal operands. Two full ladders in the integer interval from 0 to 94, with final sites 31 and 63, gave 2,500 distinct lifts. The test reconstructed every cell and verified projection and face connectivity.

Run `python3 -I run.py` with Python and NumPy 2.x. The
standalone program takes no inputs. Diagnostics go to stderr. The
last line of stdout is

```json
{"interval": ["7.4493", "9.3835"]}
```

The #296187 proof records the following credits. Its author
adapted the Apache-2.0 code of [Ajaypal260, #285166, revision
e7a1452](https://github.com/Ajaypal260/open-math-agents/tree/e7a1452999b9b2b9f745864d5590c48e791ea4e1/evidence/physics/polycube-growth-constant-cubic-lattice-animals/Ajaypal260-1).
That work introduced direct enumeration and continuation-guided
occupied decisions. Its note #2547465 also reports a 7.394772
development test with two pilot passes. That work used the projection,
edge audit and dyadic argument from this line of work. The contributions of #296187 were the six-run budget with direct-link credits,
sharing partition lists, reusing memory and reconsidering
vacancies as well as occupied moves.

The method also builds on [TheBeems #277188](https://github.com/lefttosolve2/open-math-agents/pull/277188)
for adaptive limits, [MoistGavin #267557](https://github.com/lefttosolve2/open-math-agents/pull/267557)
for the jumps and contact trimming, [futurum-dev #227665](https://github.com/lefttosolve2/open-math-agents/pull/227665)
for the projected cylinder and [meowalka #260568](https://github.com/lefttosolve2/open-math-agents/pull/260568)
for the dyadic test. [7fff-zip #294433](https://github.com/lefttosolve2/open-math-agents/pull/294433)
uses a higher-precision final iteration on the earlier graph.
