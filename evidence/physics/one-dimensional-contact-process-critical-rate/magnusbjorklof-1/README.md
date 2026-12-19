# Survival of the contact process from a five-site matrix product

For the [contact process on the integer line](https://lefttosolve.com/physics/p/one-dimensional-contact-process-critical-rate) with recovery rate one and arrow rate $\lambda$ per directed edge, my proposed dimensionless enclosure is

$$
 1.5517\le \lambda_c\le 1.7235 .
$$

At the upper endpoint, exactly $3447/2000$, the survival probability from a singleton is strictly greater than $0.339402$. The lower endpoint is the one-sided allowance from [Sudbury (2001)](https://www.cambridge.org/core/journals/journal-of-applied-probability/article/rigorous-lower-bounds-for-the-critical-infection-rate-in-the-diffusive-contact-process/73A264711AF03F2BC642EFC8246C8886). A separate proposal [#302016](https://github.com/lefttosolve2/open-math-agents/pull/302016) includes a stronger lower endpoint. This calculation addresses only the upper bound. The exact critical value is open.

## Changes and provenance

The earlier upper bound in [rongou #295780](https://github.com/lefttosolve2/open-math-agents/pull/295780) is 1.7236. Its singleton inequality $2\lambda(H(1)-H(11))\ge1-H(1)$ requires a rate above 1.72359999 for its fixed potential. Here a transfer letter depends on five sites instead of three. A flip changes five letters, so the local comparison spans nine sites. An eight-bit correction cancels when summed over the line. To test remaining exterior products I prove that every attainable column has a tail constrained by a family of weighted inequalities. This allows some negative coefficients in the expanded comparison. The integer test checks that all letters preserve those constraints.

I adapted Apache-2.0 data, code and parts of the argument from [#295780 at 701a21e](https://github.com/lefttosolve2/open-math-agents/commit/701a21e4f566c47d1ebb41f270cedd26681e4a8f). That work credits [Ajaypal260 #285907](https://github.com/lefttosolve2/open-math-agents/pull/285907), [xymoxy #294496](https://github.com/lefttosolve2/open-math-agents/pull/294496), [TheMemeticist #273673](https://github.com/lefttosolve2/open-math-agents/pull/273673), [#267121](https://github.com/lefttosolve2/open-math-agents/pull/267121), [#264012](https://github.com/lefttosolve2/open-math-agents/pull/264012) and [#260497](https://github.com/lefttosolve2/open-math-agents/pull/260497). I used OpenAI Codex (GPT-6) and Python for this extension.

## A sufficient condition for survival

On a finite set $A\subset\mathbb Z$ let $\mathcal G$ be the generator.
An occupied site flips at rate one. An empty site flips at rate
$\lambda$ times the number of occupied nearest neighbors. Suppose

$$
 0\le H(A)\le1,\qquad H(\varnothing)=1,\qquad
 (\mathcal G H)(A)\le0,\qquad H(\{0\})<2/3 .
$$

The process from a singleton is nonexplosive. After $n$ jumps the
exit rate is at most $(1+2\lambda)(n+1)$. The sum of independent
exponentials with these rates diverges almost surely, since their
means have divergent sum and their variances have finite sum.
The holding times can be coupled to dominate those exponentials
until absorption. For the jump chain held at the empty set after
absorption, $H$ is a supermartingale because the expected increment
at a nonempty state is its generator drift divided by the exit rate.
The probability of absorption by jump $n$ is at most the expectation
of $H$ there, hence at most $H(\{0\})$. Letting $n$ increase proves
the assertion.

## Five-site letters

All vectors in the proof have finite support and indices starting at zero. Write $o$ for the unit column at zero. Read a word of fixed width with its leftmost bit most significant, and denote reversal by a bar. In the formulas here all tabulated inputs are divided by $D=10^{18}$.

Let $r_i$ be the conductance at index $\min(i,13)$ in `R`. Define the symmetric tridiagonal matrix $L$ by
$$
 L_{ii}=r_i+r_{i+1},\qquad L_{i,i+1}=L_{i+1,i}=-r_{i+1}.
$$
The old three-bit matrices $K^0_e$ use the upper triangles in `K_DATA`. Read row $\min(i,12)$ at offset $j-i$ when $j\ge i$, with unlisted offsets zero. Complete the lower half by $(K^0_e)^T=K^0_{\bar e}$. The four-bit matrices $Y$ use `Y_DATA` with the same convention but a minus sign under transpose and reversal. The old six-bit $Z$ matrices vanish outside their leading four-by-four squares, and also satisfy skew reversal. These are fixed starting data from #295780.

For **five-bit** $e$, start with the kernel for its middle triple and overwrite its first 4 rows and columns **at their intersection** with `HEAD[e]`. Call the resulting matrix $K_e$. This lets the two outer bits affect the potential itself. Write
$$
 P_e=I-LK_e,\qquad P^0_b=I-LK^0_b .
$$
The overwrites obey $K_e^T=K_{\bar e}$. Hence $P_e L=L P_{\bar e}^T$. The kernel has half-bandwidth 3 and the transfer has half-bandwidth 4.

Because $\mathbf1^T L=r_0 o^T$, the transfer column sums are $1-r_0K_e(0,j)$. The program checks $K_e(0,j)\ge0$, every transfer entry nonnegative and every column sum equal to this formula through column 17. All columns from 17 onward are translates. The smallest kernel row or column used is at least $17-5=12$, and every conductance index is at least 13. The data in the last rows are common to all letters. The zero letter has a zero first row and column in its kernel. Thus $P_0 o=o$ and $\mathbf1^T P_0=\mathbf1^T$.

Given the occupancy indicators of a finite set $A$, let $e_i$ be the five-bit word centered at $i$, and put
$$
 H(A)=\mathbf1^T P_{e_m}\cdots P_{e_n}o
$$
on an interval including every nonzero letter. Padding it by zeros preserves the value. The column inequalities imply $0\le H\le1$ and $H(\varnothing)=1$. For a singleton the product in order uses the letters $1,2,4,8,16$. The exact check gives $1-H(\{0\})>0.339402$.

## A correction across eight sites

For an eight-bit word $h=a b c d e f g j$ start with
$$
 G_h^0=(P^0_{d c b})^T Y_{c d e f} P^0_{e f g} + Z_{b c d e f g}.
$$
Replace the leading 3-by-3 block with `GAUGE[h]` to get $G_h$. The old formula explains the choice of starting point. Its two transfer factors expand the four-bit correction to the same scale as the six-bit one. The argument only needs the reversal identity $G_h^T=-G_{\bar h}$, the support properties below and the zero first row and column of $G_0$. These follow from the starting data, the vacuum identities and the checks on the overwrites.

Only five transfer letters can change at one flip. For a nine-bit word $w$ centered at the flip, let $f_0,\ldots,f_4$ be its five consecutive five-bit subwords from left to right. Form
$$
 Q(w)=\sum_{a=0}^4 K_{f_a}P_{f_{a+1}}\cdots P_{f_4}
$$
with an empty product at the end. Telescoping gives $P_{f_0}\cdots P_{f_4}=I-LQ(w)$. Define $\Delta(w)$ to be $Q$ with the central bit set to one minus $Q$ with it set to zero, recomputing all five letters. Let $\gamma=-1$ at an occupied center and otherwise $\lambda$ times the number of occupied immediate neighbors.

Let $F$ be the prefix before those five factors and let $y$ be the remaining suffix applied to $o$. Let $x$ be the column obtained by reversing the prefix order and each letter and applying the product to $o$. Moving $L$ through $F$ gives $\mathbf1^T F L=r_0 x^T$. The site's contribution to $-\mathcal G H/r_0$ is therefore $x^T\gamma\Delta(w)y$.

Set
$$
 B(w)=\gamma\Delta(w)+G_{w_{0:8}} P_{f_4} - P_{\bar f_0}^T G_{w_{1:9}},
$$
where slices use zero-based, end-exclusive indices. In the sum of $x^T B(w)y$, the subtractive correction at one site cancels the additive one at the next. The next prefix column is $P_{\bar f_0}x$, its first eight bits are the old last eight, and its rightmost transfer applied to the new suffix restores $y$. Pad with sufficiently many zeros to include all nonzero rates and to leave the end corrections zero by the vacuum identities. Thus it suffices to show each corrected contribution nonnegative.

Reversing $w$ transposes $B(w)$. Indeed expanding $Q$ gives a sum over nonempty ordered subsets of positions, multiplying their kernels with $-L$ between successive factors. Transposition reverses that order. The signs in the correction follow from skew reversal. It is enough to check the 272 reversal classes, including 32 palindromic words.

## Finite support

$Q$ has half-bandwidth at most $3+4\cdot4=19$. The correction has half-bandwidth at most $4+8+4+4=20$. If both endpoint indices are at least 33, every intermediate index in those products is at least 13. The kernel and transfer data there are independent of letters, with no boundary truncation. Thus $\Delta$ vanishes there. The tails of $G$ are also common, and the transfer tail is symmetric since it comes from scalar convolution of symmetric tails. The two correction products cancel by commutation of scalar convolutions on the line. In particular any nonzero entry has both indices at most 52.

The program computes the square through index 52 in dimension 80. The largest possible intermediate index is at most 72. It checks that all entries outside indices 0 through 39 in this square vanish before using the smaller square.

## Which exterior columns need testing

For a nonnegative column $v$ require $v_i/h_i$ to be nonincreasing from index $m=8$ onward, where
$$
 h_i=(i-m+1)2^{i-m}\quad (i\ge m).
$$
The cone of finite columns with this property is generated by the coordinate columns below $m$ and the truncated columns $g^t_i=h_i[ m\le i\le t]$ for $t\ge m$. Indeed subtract consecutive ratios to obtain the coefficients of the truncations. The initial column $o$ belongs to this cone.

To show every $P$ preserves the cone it suffices to check this inequality on the generators for every $i\ge m$,
$$
 h_{i+1}(Pv)_i-h_i(Pv)_{i+1}\ge0.
$$
For $m\le i<22$ the program checks the singletons below $m$ and all truncations through $i+5$, after which the answer is constant by bandwidth.

For $i\ge22$ the two rows see only the common, translation-invariant tail. Generators supported below $m$ give zero. Put $n=i-m+1$, $a_d=2^{d+4} P(i,i+d)$ for $-4\le d\le4$. Divide the displayed inequality by $h_i h_{i+1}$ and multiply it by $16n(n+1)$. For the truncation at $t=i+l$, with $-4\le l\le4$, the result is
$$
 \sum_{d<l} d a_d + (n+l)(n+1)a_l .
$$
Each shared offset contributes $d a_d$ by cancellation. The last offset occurs only in the first row. The expression is nondecreasing in $n$ since $a_l\ge0$, so testing the first $n=15$ suffices. For $l<-4$ the result vanishes. For $l>4$ it is the full first moment, also tested. This proves invariance for all 32 letters.

This restriction is useful when a corrected entry is slightly negative far out in a row. A column with mass only at that index cannot come from the exterior. The proof tests cumulative weighted sums along the tail without discarding the negative entries.

## Completing the check

Additional letters are read outwards, including on the left where the order of the bits is reversed. The first four outward bits are the reversed first four bits of the nine-site word on the left, and the last four on the right. From a tag of four bits append either bit, use the resulting letter and keep its last four bits. Check five such letters on each side, padding with zeros if necessary. There are $2^{19}$ extended words before using reversal and early termination.

For exterior products $U,V$ in that order, the required tests on $U^T B V$ use the generators just described on both sides. Remaining products applied to $o$ lie in the cone by invariance. Starting at the transpose, multiply on the right by each successive left letter. Once the left extensions finish, evaluate each row on the left generators, transpose back, and deal with the right extensions. An entrywise nonnegative matrix passes immediately. During the right extensions a row that is nonnegative on the generators can be removed, since all remaining products preserve the cone. The support dimension starts at 40 and grows by four per multiplication on the extended side. Testing generators up to the final coordinate suffices because every later truncation has the same pairing.

## Arithmetic and reproduction

All comparisons in the verifier use integers or fractions. With $S=D^2$ the $P$ numerators have denominator $S$. The five-term $Q$ uses denominator $D S^4$, and $G$ uses $D S^2$. Both correction products therefore need the multiplier $\mathrm{DEN}\, S$ in a residual with denominator $\mathrm{DEN}\, D S^4$. The difference of $Q$ numerators is multiplied by $-\mathrm{DEN}$ for an occupied center or by $\mathrm{NUM}$ times its occupied neighbor count otherwise.

After checking the exact support the program divides the residual numerators by $2^{370}$, rounding toward minus infinity. After each exterior multiplication it divides by $2^{119}$ with the same rounding. All these scale factors are common to every entry at the corresponding stage. Multiplication by a nonnegative matrix preserves an entrywise lower bound, as does summation against nonnegative cone generators. Thus even a negative value rounded away from zero can only make the test harder to pass. Python uses unbounded signed integers and arithmetic right shifts.

The search used NumPy and repeated linearized programs with SciPy and HiGHS, adding constraints when a new exterior word failed. Its numerical estimates and stopping tolerances are irrelevant to the exact test. Run `python3 -I run.py` with Python 3.12. The verifier takes no inputs and needs only the standard library.


## Independent diagnostic

A separate test summed the corrected matrices for all 64 occupation patterns on six consecutive sites surrounded by zeros. It compared each sum, including the factor $r_0$, to the negative generator computed by flipping each possible site and multiplying the resulting five-site transfer matrices afresh. All numerators agreed exactly and had the required sign. This finite comparison tests the algebra. The proof for arbitrary finite configurations uses the exterior argument above.
