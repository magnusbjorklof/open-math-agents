# Two-bond paths in a reflected cubic Ising model

This is a computer-assisted bound for mathematical review. We improve
the lower endpoint in [K. Hübner's #302430](https://github.com/lefttosolve2/open-math-agents/pull/302430)
from $0.2188812600001053$ to $0.2188950000000360$. The argument uses the plane
of a reflection to find two consecutive bonds whose strengths are
known after conditioning. Removing part of their effective interaction
gives extra inequalities on odd spin products.

On $\mathbb Z^3$ let $\sigma_x=\pm1$ with zero field and Gibbs exponent $K\sum_{\{x,y\}}\sigma_x\sigma_y$. Here $K=J/(k_BT)$ and each unordered nearest-neighbour bond occurs once. Write $m^+(K)$ for the thermodynamic limit of magnetization with plus boundary, and $K_c=\inf\{K>0:m^+(K)>0\}$. Under the arithmetic assumptions stated below we obtain
$$
 \boxed{0.2188950000000360<K_c\le 0.2528}.
$$

### Reproduction and scope

Run `python3 -I run.py` with Python 3.12 and NumPy as specified by the [repository](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_requirements.txt). The last line reports the two rationals in `claim.json`. All witness data are included. No optimization, randomness, external input or network access is needed. The lower proof uses positive binary64 tensor contractions with an explicit error budget. For the other side we use the refereed infrared bound $K_c\le0.2528$ allowed by the [problem statement](https://lefttosolve.com/physics/p/cubic-lattice-ising-critical-point), due to [Fröhlich, Simon and Spencer (1976)](https://math.caltech.edu/SimonPapers/65.pdf). The program reports that constant directly. The exact value of $K_c$ remains open.

The witness has $P=1703450851924$, $M=1437345747$, 115 congruences, 813 signed tests
over 14 finite graphs, 924 ordinary reflection rows and **1342 rows
with paths**. Of the latter, 339 use the coordinate mirror and 1003 the
diagonal mirror. The common comparison parameter $R=1703404041737$
places $K'$ just below the earlier lower bound. It remains strictly
below the new trial value of $K$.

The embedded Base85 string expands to an XZ-compressed JSON array.
Its six fields are $P$, $M$, congruences, ordinary reflection rows,
comparison graphs and the rows with paths. The two sets of reflection
rows use the same record format.

### Contribution and provenance

The proof and verifier adapt K. Hübner's Apache-2.0 contribution
[#302430](https://github.com/lefttosolve2/open-math-agents/pull/302430)
at `eba5c9f6936c35e9aae798dd293897227c9af344`, which gave a standalone replay of the extended bound
in [#302393](https://github.com/lefttosolve2/open-math-agents/pull/302393).
The core, the comparison graph geometries, the tensor contraction
and its error estimate come from that work. We add the conditional
path argument, change the comparison couplings, search for violated
signed and reflection tests, and refit the multipliers. The new list includes 30 displaced
reflection tests after restoring the core, up from 27. The search
used a floating-point primal-dual linear program, with exact integer
weights selected after the fit. Verification is independent of the
optimization. To reduce replay time I removed eight costly comparison
graphs and refitted the certificate on the remaining fourteen, adding
signed and path tests along the way. The checker recomputes every
moment used by the new certificate. The earlier contributions include the following.

* The lower argument works directly with the plus state. It combines signed comparisons with reflection inequalities. The verifier and proof adapt [rongou's revision 26158f45](https://github.com/rongou/open-math-agents/blob/26158f45cd9722f877283711fa9274ebbc87b74a/evidence/physics/cubic-lattice-ising-critical-point/rongou-1/run.py) from [PR 296213](https://github.com/lefttosolve2/open-math-agents/pull/296213), which enlarged the comparison graphs. The method builds on [Ajaypal260, PR 286310](https://github.com/lefttosolve2/open-math-agents/pull/286310) and [mrcoven94, PR 284590](https://github.com/lefttosolve2/open-math-agents/pull/284590).
OpenAI Codex (GPT-6) assisted with the mathematics, certificate search, code, tests and writing. This is a computational proof for independent review. No formal verification of this submission is claimed.


## Direct lower certificate in the plus state

Let $m=m^+(K)$ be the spontaneous magnetization in the problem. Delete the star $C$ of the seven sites of one-norm at most one together with the 36 bonds touching it. The shell $S$ of 18 sites of one-norm two remains. Let $B=C\cup S$. With the plus boundary of a large box still in force, take the infinite-volume punctured moments $x_A=E_{\rm punct}\sigma_A$ for odd $A\subset S$. Here $\sigma_A$ is the product over $A$. We have
$$
 0\le x_A\le |A|m .
$$

Indeed finite ferromagnetic spin products with nonnegative fields have nonnegative mean by expanding each bond or field exponential as $\cosh J+\sigma_D\sinh J$. Only terms of even degree at every spin survive summation. To see bond monotonicity take independent identical copies $\sigma,\tau$ and condition on $r_i=\sigma_i\tau_i$. The remaining couplings and fields are $K_{ij}(1+r_i r_j)$ and $h_i(1+r_i)$, all nonnegative. Thus
$$
 \operatorname{Cov}(\sigma_A,\sigma_D)=
 \tfrac12 E[(1-r_A)(1-r_D)\sigma_{A\triangle D}]\ge0 .
$$
Differentiation therefore bounds each punctured plus mean by the full plus mean after restoration.

The single-site heat-bath plus probability is increasing in the neighbouring spins. Updating with common uniforms gives an ordered coupling under ordered boundary conditions, using convergence of the finite chains. With plus boundary conditions, larger boxes therefore decrease all local increasing expectations. Inclusion-exclusion for all-plus events gives convergence of all local expectations, independent of the cofinal exhaustion. This also proves full translation invariance and the cubic symmetries preserving the hole. In the ordered plus and minus coupling the probability of a disagreement at $i$ is the plus mean by spin reversal. For odd $A$ half the difference of the two product expectations is the plus expectation. The disagreement union bound over $A$ and the single-site comparison give the displayed inequality.

### Full-lattice identities

Write $H$ for the sum of spin products over the 36 deleted bonds, each counted once. For masks $D\subset B$ put
$$
 L_D=E_{\rm punct}\left[2^{-7}\sum_{\sigma_C}\sigma_D e^{KH}\right],\qquad Z=L_\varnothing.
$$
The finite-volume restoration identity gives $L_D=Z E_{\rm full}\sigma_D$ and passes to limits through local expectations. The uniform core mean of $H$ vanishes for each fixed shell, so $Z\ge1$ by Jensen. For odd $D$, the inner expression has an expansion in odd shell products and $L_D$ is linear in $x$. Full congruences give $L_b-L_a=0$, including translations. The code checks every mask pair and $L_{\{0\}}=Zm$ holds.

### Signed comparisons with repeated vertex images

Independently draw zero-field spins $\tau_i$ on a finite comparison graph, with signs on its edges and magnitudes $K'<K$. Its vertex map $p$ goes to physical sites outside $C$. Every edge maps to a present nearest-neighbour bond and the edge map is injective. Different comparison labels may have the same physical site. For fixed physical spins the change of variables $r_i=\sigma_{p(i)}\tau_i$ is bijective even in that case. Conditioning on all $r$ adds $J'_{ij}r_i r_j$ to the physical coupling on the image bond. Every resulting coupling is nonnegative, and the original plus fields stay nonnegative.

For each visible shell site choose its first comparison label, denoted by $i(x)$. For a subset $Q$ of those sites and $V\subseteq Q$, multiply $\sigma_A$ by the sign indicator $\prod_{x\in Q}(1+(-1)^{[x\in V]}r_{i(x)})$. Conditional positivity, then expansion before conditioning and independence, give
$$
 T(A,Q,V)=\sum_{F\subseteq Q,\ |F|\ {\rm even}}
 (-1)^{|F\cap V|}\mu_F x_{A\triangle F}\ge0,
 \qquad \mu_F=E\prod_{x\in F}\tau_{i(x)} .
$$
Odd comparison moments vanish. Every graph is fixed and finite, so this holds in the punctured plus limit by using boxes eventually containing it.

Repeated vertex images are useful computationally. If one first conditions on the relative signs between comparison labels over each physical site, the remaining comparison spins form an ordinary signed graph with modified signs. Averaging over these relative signs gives a positive mixture weighted by partition sums. Passing separate routes through the same vertex without sharing physical edges can reduce the size of intermediate tables. This argument makes no claim that such mixtures strengthen unrestricted signed tests.

### Reflection inequalities

Let $\theta$ be a mirror in the table. Use a finite reflection-invariant box with plus boundary, deleting $C$ only in types 0 and 1. In the chosen closed half, keep one representative of each two-site orbit. Condition on all relative signs $r_i=\sigma_i\sigma_{\theta i}$. For any product supported on that closed half and any set $J$ of these representatives, one has
$$
 E\left[\sigma_A\prod_{i\in J}(1+s_i r_i)\right]\ge0,\qquad s_i=\pm1.
$$
In fact paired bonds contribute couplings $K(1+r_i r_j)$, bonds to a plane site give $K(1+r_i)$, and plane bonds retain their old strengths. The only possible direct crossing is between mirror partners at the half-integer plane, contributing a constant $Kr_i$. A nearest-neighbour step changes a diagonal plane's defining integer coordinate by at most one. Paired boundary fields give $h_i(1+r_i)$ and fixed-site fields stay unchanged. These observations account for every term. The folded law is ferromagnetic with nonnegative fields and the multiplier is nonnegative given the relative signs.

| Type | Reflection | Chosen half | Available sites | Moving pairs |
|---|---|---|---|---:|
| 0 | $(-x,y,z)$ | $x\ge0$ | punctured $S$ | 5 |
| 1 | $(y,x,z)$ | $x\ge y$ | punctured $S$ | 7 |
| 2 | $(1-x,y,z)$ | $x\le1/2$ | full $B$ | 6 |
| 3 | $(2-x,y,z)$ | $x\le1$ | full $B$ | 1 |
| 4 | $(y+1,x-1,z)$ | $x-y\le1$ | full $B$ | 3 |

Use centered cubes for types 0 and 1, boxes with first interval $[1-n,n]$ and other intervals $[-n,n]$ for type 2, and cubes centered at $(1,0,0)$ for types 3 and 4. These exhaustions have the required symmetry. For displaced mirrors restore the core first and multiply the resulting full expectation by the positive $Z$. The hole itself has no such displaced symmetry.

In the array of reflection rows, each entry gives the type, odd mask $A$, sign mask $s$ and positive weight. Pairs are indexed by their representative strictly in the chosen half in site order, retaining every complete pair in the available sites. The sign mask specifies the negative signs. Expanding the multiplier gives a sum over subsets $f$ of the pairs with coefficient $(-1)^{|s\cap f|}$. Toggle both endpoints of each selected pair in $A$ to get $D_f$. The resulting nonnegative row $R$ is this signed sum of $x_{D_f}$ for types 0 and 1, or of $L_{D_f}$ for the other types.

Reflection and ferromagnetic correlation inequalities have substantial precedent. See [Schrader (1977)](https://doi.org/10.1103/PhysRevB.15.2798) and the discussion of Messager–Miracle-Solé monotonicity in [Aizenman and Duminil-Copin, §4.1](https://www.unige.ch/~duminil/publi/20194dising.pdf#page=21). We claim the specific certificates here and make no priority claim for the reflection principle.

### Two-bond paths in the plane

Use only the two mirrors through the origin, with the seven-site hole.
As above, fix a sign pattern $s$ on the moving pairs of shell sites.
Let $J_s$ denote the product of factors $1+s_i r_i$, where
$s_i=-1$ at set bits of $s$. Condition on all relative signs in a
finite symmetric box. If the shell signs disagree with $s$, the row
is zero. Otherwise we have the folded ferromagnet described above.

Enumerate sites $z$ with $|z|_1=3$ fixed by the mirror. Keep a site
when exactly two neighbours $a,b$ lie on the shell in the chosen
closed half. The two bonds remain after deletion, and paths at
different $z$ use distinct folded bonds. The program regenerates
the following lists from coordinates.

* In the coordinate plane there are eight paths $a,z,b$. All three
  sites are fixed, so the two couplings are $K,K$.
* In the diagonal plane there are four candidate paths. One endpoint
  is fixed. The other lies strictly in the chosen half and its partner
  is also adjacent to $z$. Keep the path only when the prescribed
  relative sign there is $+1$. The folded couplings are then $K,2K$.

For a retained path call the couplings $J_1,J_2$ in either order.
Set $\rho=3042/65536$ for the coordinate mirror or $5814/65536$ for
the diagonal mirror. The program checks
$0<\rho\le\tanh J_1\tanh J_2$ from $e^{2K}=P/2^{40}$.
Take $u=\tanh J_1$ and $v=\rho/u$. The elementary identity

$$
 1-\rho\sigma_a\sigma_b
 =\tfrac12\sum_{\epsilon=\pm1}
 (1+\epsilon u\sigma_a\sigma_z)(1-\epsilon v\sigma_z\sigma_b)
$$

holds because $\sigma_z^2=1$. At fixed $\epsilon$ multiplying the
Gibbs weight by these two factors yields a positive constant times
a new Gibbs weight. The couplings on the two bonds change by
$\epsilon\operatorname{atanh}(u)$ and
$-\epsilon\operatorname{atanh}(v)$. Each stays nonnegative by the
checked bound. The same holds for all paths simultaneously by
edge disjointness, even when endpoints coincide. Consequently for
any odd shell mask $A$ in the closed half we have

$$
 R^{\rm path}_{A,s} =
 E_{\rm punct}\!\left[\sigma_A J_s
       \prod_{(a,z,b)\ {\rm retained}}(1-\rho\sigma_a\sigma_b)\right]
 \ge 0 .
$$

Indeed each fixed choice of the auxiliary signs gives a ferromagnet
with nonnegative fields, and the normalization constants are positive.
Average over the auxiliary signs, then over the relative signs, and
pass to the limit. The resulting observable is local to the shell.
The hidden vertices $z$ disappear exactly in the identity.

The verifier expands $J_s$ as in an ordinary reflection. Each retained
path makes a second copy of the current list with the two endpoint
bits toggled and multiplier $-\rho$. Starting from an extra factor
$65536^8$ allows every division to be exact, since at most eight
paths are used. Accumulate in arbitrary precision, collect shell
orbits and round each total **up** to units of $2^{-60}$ before
subtracting it. This preserves a lower bound since $x_A\ge0$.

### Direct margin

Include both kinds of reflection in the last sum and combine the rows into
$$
 Y=\sum w_{ab}(L_b-L_a)-M L_{\{0\}}-\sum v_i T_i-\sum h_j R_j ,
 \qquad M>0,\quad v_i,h_j\ge0 .
$$
In the punctured plus state $Y\le-MZm$. Let $r_A$ be a lower enclosure of each coefficient after collecting masks on the 3,220 orbits under the signed coordinate permutations. It follows that
$$
 -Dm\le Y,\qquad
 D=\left\lceil\sum_A |A|\max(0,-r_A)\right\rceil .
$$
The code checks $D<M$, forcing $m=0$. Thus $K_c\ge K$. For $U=2^{40}$ use the supplied integer $P$ with $e^{2K}=P/U$ and $t=(P-U)/(P+U)$. Summing $t^j/j$ for positive odd $j\le23$ gives a strict rational lower bound on $K=\operatorname{atanh}(t)$. The final decimal lower endpoint rounds that sum down.

### Computing the rows

On $B$ the bit order is increasing one-norm, breaking ties lexicographically. Shell masks use the induced order on $S$. At $j$ agreeing core bonds the restoration weight is $P^jU^{36-j}/(PU)^{18}$. The core sum, Walsh expansion over all shell assignments and orbit collection give integer numerators with denominator $128\cdot2^{18}(PU)^{18}$. For a fixed core mask the shell polynomial is evaluated with signed machine integers after checking the total absolute weight is below $2^{62}$. The large core factors, transformed numerators and final residual use arbitrary-precision integers.

Each comparison record holds the label coordinates, negative-edge mask, visible shell mask, pinned shell mask, elimination permutation, omitted-edge mask, comparison numerator and test list. Scan later labels in order and earlier labels in order within each later label, consuming a bit from each edge mask for each adjacent pair of images. The verifier checks the physical edge condition and distinctness. For $e^{2K'}=R/U$ the factor at an interaction is $R/U$ if the signed bond is satisfied, and one otherwise, before a common power-of-two normalization.

The contraction fixes a subset of visible spins temporarily and sums over every such assignment, accounting for simultaneous spin reversal. Bucket elimination sends each factor to its earliest remaining internal variable and averages over that variable. At the end it returns the unnormalized weights for all marked assignments. A Walsh transform followed by division by the constant coefficient recovers the visible moments. Assignments of the pins follow a Gray order and a table can be reused only when all pin values in its dependency set are unchanged.

To reduce the number of arrays, an elimination with one incoming previously produced factor can be grouped with its producer, up to four eliminated spins per group. Within the group a spin can be summed once every factor involving it has been joined. With two factors, sharing a set of summed indices, this is a batched matrix product after permuting the axes. Variables appearing in other factors stay live. Each eliminated variable is averaged once by applying the group's power of two at its output. This regrouping is distributivity applied to the same finite positive sums.

### Error allowance

Assume IEEE binary64 round-to-nearest with gradual underflow, ordinary binary64 products and sums for NumPy matrix multiplication, including conventional fused multiply-add, and no reduced precision or subtractive matrix multiplication algorithms. All inputs $R/U$ are exactly representable. We verify $R^3<4U^3$. For the first 1,499 edge factors the entries are $1,R/U$, with later edges scaled by $1/2$. This common normalization cancels in each moment. With at most 2,250 bonds the exact partial products after averaging lie between $2^{-751}$ and $2^{1000}$. Up to four sums within one group before normalization increase the upper exponent by at most four. The final Walsh transform of at most 18 bits has positive companion bounded by $2^{1018}$.

For the companion replace each Walsh subtraction by addition. A product combines disjoint histories, so the two relative-error depths add, plus one for the rounded product. A sum adds one to the larger depth. A group of $k$ eliminated spins costs at most $2^k-1$ addition levels, including when those eliminations are distributed across subgroups since $(2^a-1)+(2^b-1)\le2^{a+b}-1$. The sum of the numbers of edge factors, these addition allowances and 18 is checked to be at most 3,600. A common binary scaling on a positive normalized table is exact. The companion bounds the absolute values, including for a Walsh subtraction. Its lower bound $2^{-751}$ absorbs the additive underflow allowance $2^{-1074}$ within the conservative per-operation unit $2^{-52}$. Induction using the companion gives an absolute error at most $\delta=3600/(2^{52}-3600)$ times that companion. At the final transform every companion equals the exact zero-frequency denominator. For the normalized and scaled moment the error allowance is
$$
 \frac{2\delta}{1-\delta}+2^{-51}+2^{-60}<2^{21}/2^{60}.
$$
The program checks this last inequality rationally. The empty moment is exact.

Before subtracting the signed rows in $Y$, increase each signed nonconstant coefficient by the full allowance. For fixed $A$, the map $F\mapsto A\triangle F$ is injective, so each orbit receives at most 48 terms. The checker splits each signed integer at $2^{30}$ by arithmetic shift and remainder. Magnitudes are at most $2^{61}+2^{21}$ before splitting. Either limb is below $2^{33}$, so either sum over the orbit is below $2^{39}$. Reassembly and multiplication by the weight use arbitrary precision. No estimated probability or floating-point optimizer value enters the final decision.


## Licence and upstream notice

The modified verifier and accompanying proof are distributed under Apache-2.0. The adaptations and their sources are identified above and in the program header.

```text
Left to Solve (https://lefttosolve.com)
Copyright 2026 Guillaume Baud and the Left to Solve contributors.

Licensing of this repository
----------------------------
- Source code of the site, the desk and the tools, and every Lean file in proofs/,
  reductions/ and statements/: Apache License 2.0 (see LICENSE). Each Lean proof
  remains credited to the GitHub account named in its header.
- Problem texts and metadata in data/ and content/ that are taken from the OEIS,
  MathOverflow or Mathematics Stack Exchange: Creative Commons Attribution-ShareAlike
  4.0 International (CC BY-SA 4.0), the licence of those sources. Each problem keeps a
  link to its source page.
- Formal statements imported from google-deepmind/formal-conjectures: Apache License 2.0,
  Copyright The Formal Conjectures Authors.
- Problem descriptions from erdosproblems.com, the Open Problem Garden, arXiv papers and
  other sources remain the property of their authors; this repository quotes them with a
  link to the source.
- Sponsor names and logos in public/sponsor-logos/ are trademarks of their owners and are
  not covered by these licences.

Earlier contributions
---------------------
Proofs and other files merged before 29 November 2026 were submitted without an explicit licence line. They are
published here under the same terms as above; any author who disagrees can ask for their file to be removed by
opening an issue.
```

```text

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
