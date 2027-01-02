# Edge Coding and Center Reuse under a Navigation Storage Budget

## Abstract

A graph index can trade the number of outgoing edges against the accuracy of each edge code. We encode neighbor residuals around a node-specific affine center with a shared Gaussian codebook. A four-bit label for eight coordinates uses half a bit per transformed coordinate. At each expansion, a single compact dot product contributes to both neighbor scores and a distance lower bound for selective reranking. We tested two degree caps with three independent builds per cap on six databases of 0.99 to 10 million vectors. At degree cap 64, we compared our default encoding (Global) with local one-bit RaBitQ on identical edges after recalibrating search margins on previously studied splits. In 27 of 36 pairs, both methods met the 95% or 99% recall floor and differed by at most 0.25 percentage points. Global was faster in 24, with a geometric mean throughput gain of 23.0% across all 27. On GIST, Cohere and DBpedia, half-bit labels halved edge label storage and reduced median process residency by 28.1% to 32.7%. In a separate evaluation on 12,000 held-out queries per database at the 99% distance-tolerant recall floor, Global passed the paired recall interval check against RaBitQ on all three and increased throughput by 20.5%, 28.7% and 32.8%, respectively.

## 1. Introduction

Graph indexes trade a small search error for fewer vector reads. A node's outgoing edges determine which candidates the query will discover. Once an estimated distance removes a useful route from the queue, reranking the candidates that remain cannot recover the missed node. Both the number of edges and the information stored per edge matter.

Consider a 960-dimensional image descriptor padded to 1024 coordinates. A label budget of 4096 bytes per node buys 32 outgoing edges at one bit per coordinate or 64 at half a bit. The wider graph offers more routes but uses shorter codes to rank neighbors. Even at fixed degree, shorter scans trade off against extra expansions. Which effect determines query time at a required recall?

Navigation uses compact codes to choose paths. Reranking reads original vectors on demand. Global encodes edges around a node-specific affine center with a shared Gaussian codebook. LowRank additionally shifts the center for each group of up to 32 neighbors. Both reuse one compact center dot product across all outgoing edges and the node’s own distance bound. In one DBpedia setting, a query expands 69 nodes on average but scores only about 12 at full precision.

Our contributions are as follows. First, we derive how a common error cancels when comparing outgoing edges and how residual length and code direction affect the remaining error. Second, we show how to reuse a single center dot product across distinct coding centers and ordered reranking. Third, we isolate center choice on fixed graphs and distinguish the budget for edge labels from total process residency. We examine sensitivity to graph seeds, measure query time at fixed expansion counts and test half-bit coding on held-out queries from three databases.

## 2. Related Work

**Compression targets.** HNSW uses a layered graph and Vamana prunes a bounded set of outgoing edges \[[10][R10], [11][R11]\]. How expensive are these edges to scan? Product quantization splits coordinates into blocks, and PQ Fast Scan uses register-resident lookup tables \[[8][R8], [9][R9]\]. RaBitQ uses random rotation and one-bit codes \[[2][R2]\]. SymphonyQG places neighbor codes at the expanded node and reuses its exact distance for scoring \[[1][R1]\]. We keep the contiguous scan but estimate the node term, retaining a bound for later verification.

**Precision allocation.** LVQ compresses individual vectors \[[3][R3]\], QuIVer uses two-bit construction and navigation \[[14][R14]\], and GINGER supports multiple precisions with nested codes \[[15][R15]\]. Our layout pays for one compact center per node and one residual code per directed edge. FINGER approximates residual angles \[[6][R6]\] and LoRANN fits a low-rank scoring model \[[4][R4]\]. Our optional projection models the displacement of a block's neighbor mean from its affine center.

**Candidate selection for reranking.** VA-file orders candidates by distance bounds \[[5][R5]\]. PANORAMA tightens bounds over successive coordinates \[[13][R13]\]. We adopt the established stopping rule. The question is how much of its input can be obtained from work already needed for graph traversal. We test that question against recomputation, deferred bound evaluation and fixed shortlists.

## 3. A Storage Budget for Navigation

### 3.1. Nodes, adjacency blocks and edges

We distinguish per-node and per-edge storage. The builder runs $\mathrm{Vamana}$ on original vectors, normalized first for cosine search. It can supplement short lists with two-hop neighbors. The encoder groups up to 32 consecutive neighbors per block without spatial clustering. $\mathrm{N32}$ and $\mathrm{N64}$ cap out-degree at $32$ and $64$. Figure 1 distinguishes the node whose bound we store from the neighbors whose codes we scan. Original vectors remain available for reranking.

Write $q,c,x\in\mathbb R^{d_{\mathrm{in}}}$ for the query, expanded node vector and an outgoing neighbor. We return $k=10$ results unless specified. Smaller scores are better. Our single-view transform $F$ pads the input with zeros as needed, flips coordinate signs at random and applies a normalized Hadamard transform.

$$
F(x)=\frac{1}{\sqrt{d_{\mathrm{pad}}}}H_{\mathrm{pad}}D_{\pm}Px.
$$

$P$ pads to $d_{\mathrm{pad}}=d_{\mathrm{enc}}$ dimensions, $D_{\pm}$ applies shared random signs, and $H_{\mathrm{pad}}$ is a Hadamard matrix of that order. Padding and sign flips preserve inner products, and normalization cancels the Hadamard scaling. Section 5 omits $F$ on transformed queries and neighbors.

A *coordinate block* comprises $b$ coordinates of one edge residual. An *adjacency block* $B$ groups up to 32 edges of one node. Global has correction rank $r=0$. LowRank uses $r=8$ in the experiments.

![Figure 1. An affine center moves toward the mean. A second, optional displacement changes the edge residual. The center dot product contributes to edge estimates and a lower bound on the expanded node.](../figures-zh/center-reuse.png)

*Figure 1. Two roles of a center. (a) Global encodes $x-a_0$ and LowRank encodes $x-a_B$. (b) Both reuse the center dot product $p$ (Section 4.1) to score neighbors and decide whether to read the original vector of node $c$.*

### 3.2. Storage cost per node

Let $H$ count the bytes in the 64-byte header and 64-byte-aligned SQ8 center. Each of $M\in\{32,64\}$ edge slots packs $\lceil d_{\mathrm{enc}}/b\rceil$ four-bit labels into 64-bit words totaling $s_{\mathrm{lab}}$ bytes. One ID and two factors add 12 bytes per slot. Global thus uses

$$
R_{\mathrm{Global}}=H+M(s_{\mathrm{lab}}+12).
$$

LowRank adds $J_r=2r+4$ bytes per 32 slots for $r$ FP16 coefficients and one FP32 scale, giving

$$
R_{\mathrm{LowRank}}=R_{\mathrm{Global}}+\frac{M}{32}(2r+4).
$$

Figure 2 includes 12 reserved bytes per correction and rounds records up to 64-byte multiples. At $M=64$ and $r=8$, 40 payload and 24 reserved bytes raise the total from 5,888 to 5,952. FP32 vectors ($4Nd_{\mathrm{in}}$ bytes for $N$ nodes), routing, models, other graph structures and workspace are separate.

![Figure 2. After the header, SQ8 center and all neighbor IDs, each block contains labels and two factor arrays. LowRank appends 32 bytes per block after all arrays. Global totals 5504 or 5888 bytes at 32 or 64 slots. LowRank totals 5568 or 5952 bytes. Only the 32-slot LowRank record ends with 32 padding bytes.](../figures-zh/node-budget.png)

*Figure 2. GIST records to scale, each with 4,096 label bytes. At rank 8, each orange entry has 20 payload bytes (one FP32 scale and eight FP16 coefficients) and 12 reserved bytes. Only 32-slot LowRank needs tail padding (32 bytes, hatched).*

### 3.3. Throughput gains from fewer expansions

LowRank adds an $r$-dimensional dot product per block. We weigh this cost against fewer expansions. For rank $r$, let $E_r$ and $T_r$ be mean expansions and time per query on the same queries. With $\bar t_r=T_r/E_r$ and $T_r$ in seconds, $\mathrm{QPS}_r=1/(E_r\bar t_r)$. Comparing LowRank to Global gives

$$
\frac{\mathrm{QPS}_8}{\mathrm{QPS}_0}=\frac{E_0}{E_8}\,\frac{\bar t_0}{\bar t_8}.
$$

Fewer expansions offset a higher amortized cost exactly when $E_0/E_8$ exceeds $\bar t_8/\bar t_0$. This accounting spreads preparation, routing, traversal and reranking over all expansions.

## 4. Center Dot Product Reuse in Navigation and Reranking

### 4.1. The compact node center dot product

Queries and centers share a shift $m$. For **cosine distance**, we average all $N$ unit-normalized database vectors $x_i$ at build time to obtain $m=\frac{1}{N}\sum_{i=1}^{N}x_i$. For **squared Euclidean distance**, $m=\mathbf{0}$.

Let $y_q=q-m$ and $y_c=c-m$. For unsigned eight-bit coding, each node uses its smallest shifted coordinate as its offset $o_c=\min_i(c_i-m_i)$. Subtracting this scalar maps the minimum to zero. The center and signed 16-bit query steps are $s_c=(\max_i(c_i-m_i)-o_c)/255$ and $s_q=\max_i\lvert q_i-m_i\rvert/32767$.

For nonzero steps, round and clamp $(c_i-m_i-o_c)/s_c$ and $(q_i-m_i)/s_q$ to $[0,255]$ and $[-32767,32767]$ to obtain $u_i$ and $h_i$, respectively. A zero step gives zero codes. Decoding restores $o_c$ to every center coordinate. With $\mathbf 1$ denoting the all-ones vector,

$$
\widehat q=m+s_qh,\qquad\widehat c=m+o_c\mathbf 1+s_cu.
$$

Subtracting $m$ from both reconstructions gives

$$
\widehat y_q=\widehat q-m=s_qh,\quad \widehat y_c=\widehat c-m=o_c\mathbf{1}+s_cu.
$$

Using $h^T\mathbf{1}=\sum_i h_i$, we obtain the **center dot product** $p$

$$
\begin{aligned}p=\widehat y_q^{\,T}\widehat y_c&=(s_qh)^T(o_c\mathbf{1}+s_cu)\\&=s_q\left(s_c\sum_i h_i u_i+o_c\sum_i h_i\right).\end{aligned}
$$

Compute $\sum_i h_i$ per query and $\sum_i h_i u_i$ via AVX-512 VNNI per expansion.

**Squared Euclidean distance**

With $m=\mathbf 0$, $p=\widehat q^T\widehat c$. Expanding the exact score $f_{\mathrm{exact}}(q,c)=\lVert q-c\rVert^2$ and replacing only $q^Tc$ by $p$ gives the navigation estimate

$$
f_{\mathrm{nav}}(q,c)=\lVert q\rVert^2+\lVert c\rVert^2-2p.
$$

The reranking bound uses $p$ with the reconstructed norms.

$$
f_{\mathrm{rec}}(q,c)=\lVert\widehat q-\widehat c\rVert^2=\lVert\widehat q\rVert^2+\lVert\widehat c\rVert^2-2p.
$$

**Cosine distance**

For unit vectors the distance is $f_{\mathrm{exact}}(q,c)=1-q^Tc$. Subtracting the same $m$ from both vectors generally changes their dot product.

$$
\begin{aligned}y_q^Ty_c&=(q-m)^T(c-m)\\&=q^Tc-m^Tq-m^Tc+\lVert m\rVert^2.\end{aligned}
$$

Move the three terms involving $m$ across the equality to recover

$$
q^Tc=y_q^Ty_c+m^Tq+m^Tc-\lVert m\rVert^2.
$$

Replacing only $y_q^Ty_c$ by $p$ gives $f_{\mathrm{nav}}(q,c)=1-(p+m^Tq+m^Tc-\lVert m\rVert^2)$. We store $m^Tc$ and compute $m^Tq$ once per query. Section 5.4 reuses $f_{\mathrm{nav}}$ to score edges.

### 4.2. Deriving a reranking bound from the same dot product

For $L\le f_{\mathrm{exact}}$, store $\epsilon_c$ per node and compute $\epsilon_q$ per query.

$$
\epsilon_q\geq\lVert q-\widehat{q}\rVert_2,\qquad \epsilon_c\geq\lVert c-\widehat{c}\rVert_2.
$$

**Squared Euclidean distance**

The triangle inequality yields

$$
L(q,c)=\left[\max\left(0,\sqrt{f_{\mathrm{rec}}(q,c)}-\epsilon_q-\epsilon_c\right)\right]^2.
$$

**Cosine distance**

Subtracting the scores cancels $1$ and $m^Tq+m^Tc-\lVert m\rVert^2$, giving

$$
\begin{aligned}f_{\mathrm{nav}}(q,c)-f_{\mathrm{exact}}(q,c)&=y_q^Ty_c-p\\&=y_q^Ty_c-\widehat y_q^T\widehat y_c.\end{aligned}
$$

To isolate each reconstruction error, add and subtract $\widehat y_q^Ty_c$ or $y_q^T\widehat y_c$.

$$
\begin{aligned}y_q^Ty_c-p&=(y_q-\widehat y_q)^Ty_c+\widehat y_q^T(y_c-\widehat y_c)\\&=y_q^T(y_c-\widehat y_c)+(y_q-\widehat y_q)^T\widehat y_c.\end{aligned}
$$

In each row, sum the Cauchy–Schwarz bounds on the two terms. The smaller sum bounds the absolute error.

$$
E=\min\left(\epsilon_q\lVert y_c\rVert+\lVert \widehat{y}_q\rVert\epsilon_c,\;\epsilon_c\lVert y_q\rVert+\lVert \widehat{y}_c\rVert\epsilon_q\right).
$$

Thus $L(q,c)=f_{\mathrm{nav}}(q,c)-E$. We guard against rounding and round down. LowRank changes traversal. The bound uses no block coefficients.

From a tree-selected \[[7][R7]\] or specified entry, search records eligible nodes and bounds, buckets neighbors by estimated distance and pops the latest entry in the lowest nonempty bucket until the score or expansion limit.

Ordered lower-bound pruning (OLP) scans by nondecreasing bound until the next bound exceeds the current $k$th score. Valid bounds, a complete list and sufficient budget preserve its $\text{Top-}k$ scores. Tied IDs may differ. Recall depends on traversal.

### 4.3. Quantization Error and Reranking Cost

Larger error radii loosen the bound computed from the center dot product $p$, so even distant candidates can require exact scoring.

Let $C$ contain the eligible expanded nodes and $\tau_C$ be the $k$th smallest $f_{\mathrm{exact}}(q,c)$ over $C$. Under these assumptions, with $|C|\ge k$ and lower bound $L(q,c)$ checked before every evaluation, OLP scores exactly

$$
N(q)=\left|\{c\in C:L(q,c)\le\tau_C\}\right|.
$$

Once the heap fills, its threshold is at least $\tau_C$. All candidates with bounds at most $\tau_C$ are therefore scored, including the best $k$. The threshold then equals $\tau_C$ and search skips the rest. Each batch prefetches at most three extra vectors.

For squared distance, set $\rho=\sqrt{\tau_C}$ and $\epsilon=\epsilon_q+\epsilon_c$. Scoring requires $L(q,c)\le\rho^2$, so reconstructed distance is at most $\rho+\epsilon$ and true distance at most $\rho+2\epsilon$. For $\rho=10$ and $\epsilon=0.05$, this excludes distances above $10.1$. Lower error narrows the interval. Savings depend on local candidate density. Rounding guards can widen it.

A fixed prefix of center estimates must cover the longest prefix needed to recover all calibration queries’ best $k$ scores. Pruning adapts per query. We time whether savings offset ordering by bound.

## 5. Affine Centers and Gaussian Neighbor Coding

### 5.1. Choosing a coding center for each node

When expanding $c$, the search estimates the distance from $q$ to each outgoing neighbor $x$ to guide subsequent expansions. At build time we encode each neighbor’s residual relative to a center derived from $c$. Its reference point $c_0$ depends on the metric.

**Squared Euclidean distance**

Decode the $\mathrm{SQ8}$ center, then set $c_0=F(\widehat c)$ (Section 3.1).

**Cosine distance**

Use the normalized original vector directly, $c_0=F(c)$.

Apply $F$ to the mean of the sampled inputs to get $\mu$. Shift each $c_0$ toward $\mu$ by a common fraction $\lambda$.

$$
a_0=(1-\lambda)c_0+\lambda\mu.
$$

We fit $\lambda$ using only graph vectors. For each sampled node we take up to 32 neighbors and up to eight distinct two-hop neighbors as proxy queries, falling back to the selected neighbors if needed.

Each neighbor–query pair fixes a triangle base. As the third vertex $a(s)=(1-s)c_0+s\mu$ moves with $s\in[0,1]$, its perpendicular displacement varies linearly, so squared area is at most quadratic. Summing mean squared areas over nonempty neighborhoods gives $J(s)=\kappa_2s^2+\kappa_1s+\kappa_0$ with $\kappa_2\geq0$.

For $\kappa_2>0$, we solve $J'(s)=2\kappa_2s+\kappa_1=0$ and clip to $[0,1]$.

$$
s_*=\min\left\{1,\max\left\{0,-\frac{\kappa_1}{2\kappa_2}\right\}\right\}.
$$

If $\kappa_2=0$, $J$ is constant, so set $s_*=0$. We use $\lambda=\omega s_*$ with $\omega=1$. Global sets $a_B=a_0$ for every block.

### 5.2. Gaussian block quantization and radial calibration

We split each neighbor residual $t=x-a_B$ into $b$-dimensional blocks $t^{(j)}$, padding the last with zeros if needed. All blocks share $16$ Gaussian codewords $w_0,\ldots,w_{15}$.

We fit eight antipodal pairs on $N_{\mathrm{sample}}$ standard Gaussian vectors in $b$ dimensions. Of three fixed-seed runs of 48 Lloyd iterations, we keep the codebook with least squared error on an independent sample of equal size ($N_{\mathrm{sample}}=65{,}536$).

To match the residual's magnitude, all its blocks use one scale, the root mean square of its coordinates $\alpha=\lVert t\rVert/\sqrt{d_{\mathrm{enc}}}$. The $4$-bit label $\ell_j$ selects the nearest scaled codeword.

$$
\ell_j\in\underset{0\le i<16}{\arg\min}\ \lVert t^{(j)}-\alpha w_i\rVert^2.
$$

Only codeword selection uses $\alpha$. Concatenating the selected unscaled codewords and retaining $d_{\mathrm{enc}}$ coordinates gives $w$. Radial calibration chooses $\beta$ to make $e_x=\beta w-t$ orthogonal to $t$. For $t^Tw>0$, $t^Te_x=0$ gives

$$
\beta\,t^Tw=\lVert t\rVert^2\quad\Longrightarrow\quad \beta=\frac{\lVert t\rVert^2}{t^Tw}.
$$

Let $\theta_x$ be the angle between $t$ and $w$. Since $\beta>0$, the orthogonal components of $\beta w=t+e_x$ give

$$
\lVert e_x\rVert=\lVert t\rVert\tan\theta_x.
$$

For $t=\mathbf 0$ we set $\beta=0$, giving $e_x=\mathbf 0$ without defining an angle. Encoding fails if $t\ne\mathbf 0$ and $t^Tw\leq0$.

At a fixed angle, the error norm is proportional to residual length. Moving the center requires checking the angle again.

### 5.3. Optional low-rank correction for adjacency blocks

Global uses one affine center $a_0$ per node. For a block with mean $\overline{x}_B=|B|^{-1}\sum_{x\in B}x$, each residual has two terms.

$$
x-a_0=(x-\overline{x}_B)+(\overline{x}_B-a_0).
$$

The second term is a shared offset $\delta_B$ that can persist even with one block. LowRank keeps $\mu$, $\lambda$, edges and blocks fixed and adjusts each center by projecting this offset onto the shared orthonormal basis $U\in\mathbb R^{d_{\mathrm{enc}}\times r}$.

$$
\delta_B=\overline{x}_B-a_0,\qquad z_B=U^T\delta_B.
$$

We scale and store the coefficients in FP16, then decode them to obtain $\widetilde z_B$. Construction and search use $a_B=a_0+U\widetilde z_B$. Each entry stores the scale, reserved field and coefficients in that order. We learn $U$ from the mean offsets of the neighbor sets in Section 5.1. The top $r$ eigenvectors of their uncentered second moment maximize mean projected energy before rounding.

Let $\mathcal E_B(a)$ be the mean squared residual norm about $a$. Shifting the center changes its squared distance to the block mean but leaves the within-block variance unchanged. The component of $\delta_B$ in the span of $U$ changes from $Uz_B$ to $U(z_B-\widetilde z_B)$. The perpendicular component cancels in the difference. Since $U^TU=I_r$,

$$
\mathcal E_B(a_0)-\mathcal E_B(a_B)=\lVert U^T\delta_B\rVert^2-\lVert\widetilde z_B-z_B\rVert^2.
$$

The first term is the captured energy and the second is lost to coefficient rounding. Neither term includes codeword selection, neighbor score gaps or the cost of applying the displacement.

### 5.4. Multiple adjacency blocks share one center dot product

All edges leaving $c$ reuse the center dot product $p$ (Section 4.1).

For a vector $a$ in the encoding space, $D(q,a)$ uses $-\gamma q^Ta$ with $\gamma=2$ for squared Euclidean distance and $\gamma=1$ for cosine scoring.

$$
D(q,a)=\begin{cases}\lVert q\rVert^2+\lVert a\rVert^2-2q^Ta &\quad \gamma=2,\\ 1-q^Ta &\quad \gamma=1.\end{cases}
$$

For a nonunit center, $1-q^Ta$ is an intermediate score.

For the affine center $a_0$ from Section 5.1, linearity gives

$$
q^Ta_0=(1-\lambda)q^Tc_0+\lambda q^T\mu.
$$

The same weighted sum of scores captures all query-dependent terms in $D(q,a_0)$. All edges leaving $c$ share the term

$$
H_c=(1-\lambda)D(q,c_0)+\lambda D(q,\mu).
$$

Compute $D(q,\mu)$ once per query. Estimate $D(q,c_0)$ by $f_{\mathrm{nav}}(q,c)$ for **cosine distance**. For **squared Euclidean distance**, $c_0=F(\widehat c)$, so replace only the node norm, giving $f_{\mathrm{nav}}(q,c)+\lVert\widehat c\rVert^2-\lVert c\rVert^2$. Substitution gives $\widetilde H_c$. All outgoing edges share the error $\eta_c=\widetilde H_c-H_c$.

The block shift changes the query–center inner product by $g_B=q^T(a_B-a_0)$. Global has $g_B=0$. LowRank projects once per query, leaving an $r$-dimensional dot product $g_B=(U^Tq)^T\widetilde z_B$ per block.

For **squared Euclidean distance**, the block-center norm requires the correction

$$
K_B=\lVert a_B\rVert^2-(1-\lambda)\lVert c_0\rVert^2-\lambda\lVert\mu\rVert^2.
$$

The cross term changes by $-2g_B$, giving $D(q,a_B)=H_c-2g_B+K_B$. For **cosine scoring**, no norm term is needed, so $D(q,a_B)=H_c-g_B$.

With $x=a_B+t$, expand $\lVert(q-a_B)-t\rVert^2$ for squared distance and split $-q^Tt$ into $-(q-a_B)^Tt-a_B^Tt$ for cosine scoring.

$$
D(q,x)=D(q,a_B)-\gamma(q-a_B)^Tt+\begin{cases}\lVert t\rVert^2 &\quad \gamma=2,\\ -a_B^Tt &\quad \gamma=1.\end{cases}
$$

Replace $t$ by $\beta w$ only in the interaction. Keep $-\gamma\beta q^Tw$ for the query and fold $\gamma\beta a_B^Tw$ into the edge constant $A_{B,x}$. Estimating $H_c$ by $\widetilde H_c$ gives

$$
\widetilde D(q,x)=\widetilde H_c-\gamma g_B+A_{B,x}-\gamma\beta\,q^Tw.
$$

Collecting the constants for each metric gives

$$
A_{B,x}=\begin{cases}K_B+\lVert t\rVert^2+2\beta a_B^Tw &\quad \gamma=2,\\ \beta a_B^Tw-a_B^Tt &\quad \gamma=1.\end{cases}
$$

Each edge stores $A_{B,x}$ and $-\gamma\beta$. Each query tabulates $T_j[i]=(q^{(j)})^Tw_i$ for subvector $j$ and codeword $i$. Labels give $q^Tw=\sum_j T_j[\ell_j]$ up to numerical error.

### 5.5. Edge code length affects neighbor ordering and node expansion

To see how shorter codes affect order, consider neighbors $x,y$ at true distances $10,11$. Adding $2$ to both preserves their order at $12,13$. Errors of $+0.6,-0.6$ give $10.6,10.4$. Both estimates improve, yet the order reverses because the error difference $1.2$ exceeds the true gap $1$.

Let $r_x$ be the estimated score minus the true score. The estimated gap is $\widetilde D(q,y)-\widetilde D(q,x)=D(q,y)-D(q,x)-(r_x-r_y)$. With exact lookup sums and block corrections, the shared error $\eta_c$ and residual error $e_x$ give the score error from Section 5.4

$$
r_x=\widetilde D(q,x)-D(q,x)=\eta_c-\gamma(q-a_B)^Te_x.
$$

Substituting $q-a_B=q-x+t$ and applying $t^Te_x=0$ from Section 5.2 yields

$$
r_x=\eta_c-\gamma(q-x)^Te_x.
$$

For two neighbors of one node, $\eta_c$ cancels in $r_x-r_y$ like the shared shift of $2$. Cauchy–Schwarz bounds the edge-specific error magnitude by $u_x=\gamma\lVert q-x\rVert\lVert e_x\rVert$ and similarly for $u_y$. Even overestimating $x$ and underestimating $y$ preserves their order if

$$
D(q,y)-D(q,x)>u_x+u_y.
$$

An additional error of magnitude at most $\xi_i$ on edge $i$ adds $\xi_x+\xi_y$ to the required gap. Different parents need not share a common error.

This compares only two scores. If both share a bucket and $x$ enters last, it comes out first despite its larger estimate. Other candidates also compete in the queue, so reversing two estimates need not change the next expansion.

When $x,y$ also share a block center $a_B$, subtracting the first equation for the two edges gives

$$
r_x-r_y=-\gamma(q-a_B)^T(e_x-e_y).
$$

If $e_x=e_y$, the gap is exact. We now use measured $r_x$, including lookup and rounding errors. For $m_B=|B|\ge 2$ and mean error $\bar r_B$, the sum over unordered pairs expands to $m_B\sum_x r_x^2-(\sum_x r_x)^2$, giving

$$
\sum_{\{x,y\}\subset B}(r_x-r_y)^2=m_B\sum_{x\in B}(r_x-\bar r_B)^2.
$$

The right side takes linear time. Let $\hat x$ and $x_*$ minimize estimated and true scores. Rearrange $D(q,\hat x)+r_{\hat x}\le D(q,x_*)+r_{x_*}$ and apply $(a-b)^2\le 2(a^2+b^2)$ to the two centered errors.

$$
D(q,\hat x)-D(q,x_*)\le r_{x_*}-r_{\hat x}\le\sqrt{2\sum_{x\in B}(r_x-\bar r_B)^2}.
$$

A gap between the two smallest true scores above this bound preserves the best neighbor within the block before visited filtering and queue insertion.

## 6. Experimental Design

### 6.1. Data and metrics

Search can recover from a local mistake via another path. We measure both local order and end-to-end performance. All query timings use one thread on logical CPU 0 of an Intel Xeon Platinum 8369B. The multigraph study used Ubuntu 22.04 and GCC 11.4 with `-O3 -march=icelake-server`. We use FP32 vectors. SIFT (1M, 128 dimensions), GIST (1M, 960) and GloVe (1,183,514, 100) come from ANN-Benchmarks \[[12][R12]\]. BIGANN uses 10M 128-dimensional vectors \[[18][R18]\]. Cohere has 1M 768-dimensional vectors, with corpus version and sampling seed unavailable. DBpedia \[[16][R16]\] has 1536 dimensions and uses 100,000 items for component tests and 990,000 for the full study. Single-view encoding dimensions are 128 for SIFT, BIGANN and GloVe, 1024 for GIST, 768 for Cohere and 2048 for DBpedia.

We check returned IDs for range and uniqueness and recompute distances on original vectors. SIFT, GIST and BIGANN use squared Euclidean distance internally and Euclidean units for evaluation. Other datasets use cosine distance on normalized vectors. For each query the fraction of $k$ results within the $k$th true distance plus 0.001 gives distance-tolerance recall. We average over queries. Strict ID recall uses the intersection with the true top $k$ IDs divided by $k$.

### 6.2. Graph builds and matching criteria

We vary degree at fixed label capacity and coding on fixed edges. We ran one Vamana pass with construction width 128 and 8192 routing anchors at each of degrees 32 and 64. We kept the original SIFT, GloVe, GIST and Cohere databases, used ten million BIGANN vectors and extended DBpedia to 990,000 vectors. For each database and degree cap, we built three graphs independently using different random seeds. All three adjacency digests differed within each group. Degree 64 uses short Gaussian labels with $b=4$ on SIFT, GloVe and BIGANN and $b=8$ elsewhere. Degree 32 halves $b$, keeping label capacity fixed. The degree comparison uses one view and rank eight. At degree 64 we compare Global, LowRank and local one-bit RaBitQ with the same adjacency, routing and reranking. RaBitQ also changes the scoring kernel.

For $k=10$, we calibrated on the first 2000 queries for SIFT and GloVe and 250 elsewhere, then evaluated the remaining 8000 or 750. The initial study targeted 95.6% and 99.3% recall in 13 bisection steps. After examining the results, we allowed more headroom above the 95% and 99% floors by targeting 96% and 99.6%. We report these recalibrated comparisons in Section 7.1 and analyze a separate 90% floor at a 91% target. Each run reused the splits and the first graph and rebuilt the other two per database. For each code we bisected the search margin on $[0,0.6]$ for 14 steps and froze the closest calibration setting, breaking ties by smaller margin. The bucket width coefficient was 0.002 and the expansion cap 8192. Section 7.2 reports results on independent test sets.

We warmed each setting once per shuffled block and took the median of three block maxima over five timed passes each. Timing includes copying results and excludes loading, normalization and validation. We sampled process RSS after warmup. We report the equally weighted geometric mean of matched QPS ratios. A match requires both recalls to reach the floor within 0.25 percentage points of one another. The stricter check also requires both lower recall endpoints to meet the floor and the gap interval to lie within the tolerance band. We used the 2.5th and 97.5th percentiles of 5000 paired query resamples per graph. All three graphs use the same queries.

The initial plan compared LowRank with local RaBitQ and Global. We added Global versus RaBitQ after inspection. The paired analysis reuses those queries and excludes settings selected on evaluation recall.

For each dataset, recall target and code, Table 3 shows the closest recall among three independent builds. Ties go to the first such build in the predefined order. QPS plays no role in selection.

### 6.3. Component controls

We separate scoring from traversal by replaying identical neighborhoods. To inspect local errors, we retain the middle expansion in the first 1000 traversals at the base 95% setting. We compare edge estimates with exact scores in that neighborhood. This sampling conditions on the original traversal. Component experiments use $b=2$ for SIFT and GloVe and $b=8$ elsewhere unless specified.

**Joint ablation of center correction and dot product reuse.** For each dataset we encoded a fixed $\mathrm{N64}$ graph with affine centers ($r=0$) and corrected centers ($r=8$). We checked original vectors, compact center codes and ordered outgoing lists node by node, together with the router, mean, mixing coefficient and codebook. Each index either reuses the center dot product or recomputes it from the same compact representation for the bound. All four combinations use ordered lower-bound pruning.

We froze three search settings per dataset, previously selected on the rank-$8$ index for $90\%$, $95\%$ and $99\%$ recall floors. Both encodings use these settings without retuning. Three fresh processes loaded each index sequentially. Each process interleaved the two dot product policies for one warm-up and five timed passes each. The second repetition reversed both index order and policy order. We sampled resident set size ($\mathrm{RSS}$) once per process after all queries and report the median across loads.

### 6.4. Timing and verification

For the component experiments we time the search from query initialization to copying the results. We normalize cosine queries beforehand and validate returned IDs and distances separately. With three fresh loads we warm up on the entire query split and time five passes per setting per load. The reported queries per second (QPS) are the median of the three fastest-pass rates, one per load. The edge scan in Table 4 uses 1000 queries per dataset. The joint ablation in Table 5 uses all 10,000 queries each for SIFT and GloVe and 1000 each for GIST, Cohere and DBpedia. These queries were previously used for configuration selection. We report the settings even when achieved recall falls short. We use separate campaigns for different controls and compare within each campaign.

**Calibrating a fixed shortlist.** For a separate test of shortlist calibration we use ten million $128$-dimensional BIGANN vectors \[[18][R18]\] with Euclidean distance and $100{,}000$ DBpedia vectors with cosine distance. Each dataset uses disjoint calibration and evaluation splits of $500$ queries each, reused across three independent builds. We compute global truth by exhaustive search. We freeze one margin per condition on calibration data for $k=10$ and use a single preset margin per dataset at $k=50,100$. For each condition the fixed policy uses the shortest center-ranked prefix matching every calibration score list on all three graphs. Full scoring and fixed prefixes skip bounds. Four methods rotate over four repetitions at $k=10$, including PANORAMA subset search. At larger $k$ the three remaining methods rotate three times. Each repetition uses warmup and best of five. We take the median paired log throughput ratio per graph and exponentiate the mean across graphs.

**Research tools.** OpenAI Codex assisted with deriving comparisons, selecting controls and grids, writing and executing benchmark drivers and local code variants, processing query splits, implementing the system adapters, validating outputs and timing logs, resampling queries, computing summary statistics, recomputing the exploratory Global comparison, plotting figures and drafting the manuscript. Reported measurements come from local executable runs. Score checks, per-pass timings and selection rules are recorded separately.

## 7. Results

### 7.1. Recall and throughput with compact codes

**Global versus local RaBitQ.** At the 95% and 99% floors, 27 of 36 pairs matched. One missed the floor and eight exceeded the gap limit. Global won 8 of 10 matches at 95% and 16 of 17 at 99%. Geometric mean gains were 17.3% and 26.4%, respectively, and 23.0% across all 27. Fourteen matches passed the interval check. On GIST, Cohere and DBpedia, 12 of 18 pairs matched and five passed the interval check. In all 12 matches, Global delivered higher QPS and used less resident memory than local RaBitQ. Median reductions in process RSS were 29.4%, 28.1% and 32.7%, respectively.

**LowRank.** Against local RaBitQ, LowRank won 26 of 27 matches at the two floors, with a geometric mean gain of 25.7%. Against Global it won 22 of 27, gaining 4.2%. Respectively 17 and 19 pairs passed the interval check. Each contrast had two floor misses and seven excessive gaps.

**Slower cases.** On the third DBpedia graph at 95%, LowRank and Global both reached 95.667% recall. LowRank expanded 1.84% more nodes and spent 3.08% more amortized time per expansion, reducing throughput by 4.75%. On the second BIGANN graph at 99%, Global and LowRank expanded 3.04% and 5.51% more nodes than RaBitQ and lost 3.76% and 8.03% in throughput. Recall was 99.400%, 99.733% and 99.533%, respectively. Neither comparison passed the interval check.

**Sensitivity.** With strict ID recall, Global won 15 of 18 matches against RaBitQ. The original degree control favored 64 short codes over 32 long ones in 14 of 19 matches.

**Codebooks.** At degree 64 and $b=8$, all four SIFT contrasts passed the interval check on all three graphs at 99%. Correction gained 20.6% with Gaussian and 23.1% with Hadamard (medians). Gaussian beat Hadamard by 10.6% with correction and 12.8% without. No SIFT pairs matched at 95%. On the three higher-dimensional databases, corrected Gaussian won two of six matches among 18 codebook pairs.

**90% floor.** We used 14 bisection steps to target 91% on the same calibration splits. Of 54 pairs, 29 matched. Global beat RaBitQ in 5 of 9 matches. LowRank beat RaBitQ in all 10 matches and Global in 7 of 10. Only four pairs passed the interval check.

**Layout.** Moving metadata from block starts to the node tail (Figure 2) preserved ordered IDs and scores in 24 pairs. Median QPS changed by $+0.86\%$ and $-0.96\%$ at degrees 32 and 64 (12 pairs each).

### 7.2. Performance Evaluation on Held-Out Queries

**Half-bit Global versus local RaBitQ.** We added this comparison after inspecting the earlier results and prespecified it for replication. From each of GIST, Cohere and DBpedia we randomly drew two disjoint query sets, 6000 for tuning search parameters and 12,000 for final testing. We excluded both sets from encoder training and graph construction. The remaining 982,000, 982,000 and 972,000 vectors formed one shared graph per database with degree capped at 64. Exact search supplied the ground truth. For the 95% and 99% floors we used the original calibration targets of 95.6% and 99.3%, respectively. After 16 bisections we evaluated 17 evenly spaced margins within $\pm4\%$ of the closest margin. We fixed parameters using calibration recall before measuring recall and throughput on the test set.

Global won every timing block in all six matches. At 99% all three passed the interval check. Gains were 20.5%, 28.7% and 32.8%, respectively. Expansions rose 11.9–24.6%, amortized cost fell 30.6–34.6% and strict ID recall was 98.569–98.990%. At 95%, gains reached 10.9–28.5% but all gap intervals crossed tolerance.

**LowRank on DBpedia.** With frozen margins, only one of three graphs per floor matched corrected half-bit codes to local RaBitQ on 2000 new queries. Neither match passed the interval check. On the same 990,000 database vectors we prespecified a separate 99% comparison, calibrating near 96.0% and 99.5% on 3000 further queries and testing once on 4000 others with exhaustive truth. Neither split overlaps previous queries or database vectors. We calibrated the original graph and two independent degree-64 rebuilds separately. We also tested both one-bit Gaussian variants on the original graph.

| **Graph** | **Floor** | **LowRank QPS / recall** | **RaBitQ QPS / recall** | **Gap interval** | **QPS ratio** | **Expansions** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **95%** | **16,062 / 96.133%** | **12,908 / 96.257%** | **$[-0.415,+0.157]$** | **1.244** | **30.7 / 29.4** |
| **1** | **99%** | **4,492 / 99.435%** | **3,166 / 99.477%** | **$[-0.115,+0.025]$** | **1.419** | **153.3 / 147.8** |
| **2** | **95%** | **16,294 / 95.707%** | **13,126 / 95.797%** | **$[-0.385,+0.203]$** | **1.241** | **29.9 / 28.4** |
| **2** | **99%** | **3,965 / 99.488%** | **3,142 / 99.507%** | **$[-0.097,+0.045]$** | **1.262** | **176.6 / 149.2** |
| **3** | **95%** | **16,083 / 96.240%** | **13,068 / 96.450%** | **$[-0.502,+0.073]$** | **1.231** | **31.3 / 29.0** |
| **3** | **99%** | **3,941 / 99.567%** | **3,557 / 99.373%** | **$[+0.110,+0.295]$** | **1.108** | **180.1 / 130.7** |

*Table 1. Final DBpedia evaluation on 4000 independent queries. Per graph and floor, corrected half-bit Gaussian and local RaBitQ share adjacency. QPS ratios divide Gaussian by RaBitQ. Gap intervals use paired queries and percentage points.*

At 99% in Table 1, the paired gains were 41.9%, 26.2% and 10.8%. The first two pairs passed the pointwise interval test. Both also matched under strict ID recall, while on the third graph RaBitQ obtained 98.86% strict recall. Expansions of the Gaussian search rose from 153.3 on the first graph to 180.1 on the third, while those of RaBitQ fell from 147.8 to 130.7. The longer path consumed more of the time saved per expansion. RSS was approximately 15.64 versus 23.14 GiB on all three graphs. At 95% the median gain was 24.1% but no pair passed the pointwise interval test.

The exploratory Global comparison at 99% yielded 4865, 4198 and 4552 QPS at 99.450%, 99.505% and 99.540% recall. Ratios to local RaBitQ were 1.537, 1.336 and 1.280. The first two passed the pointwise interval check. At 95%, two pairs matched and neither passed this check. At 99%, all three affine versus corrected comparisons passed the pointwise interval test. Adding displacement cost a median 7.7% in throughput. On the first graph, keeping correction and halving label width from one bit raised throughput by 33.6%. This last comparison covers one graph only.

**Simultaneous sensitivity.** Within each split we resampled query positions jointly across the six LowRank versus RaBitQ comparisons per dataset at 95% and 99% in the original study or Table 1. In each draw we took the maximum over upward deviations of the recalls and absolute deviations of the paired gaps from their observed values. The 95th percentile of 10,000 maxima gives a common radius for lower recall endpoints and two-sided gap bands within that database. For the final split the radius of 0.420 points exceeds the tolerance itself. No pair passed on that split. In the original study only the third SIFT and GloVe builds at 95% passed. Observed gains do not establish panel-wide recall equivalence.

### 7.3. Separating topology from coding

Spending the saved bytes on additional edges changes the topology. We therefore built a separate graph for each degree under the same label budget. We sampled 100,000 database vectors each on SIFT, GloVe and GIST and rebuilt both degrees for three seeds. An initial configuration screen considered simultaneous recall checks across settings \[[19][R19], [20][R20]\]. Since passing a floor alone left appreciable gaps in recall, we also calibrated each arm on 2048 additional queries near 95.5% and evaluated on another 2048. Both must reach 95% within 0.25 percentage points of each other. On the two matched GIST graph pairs, doubling degree saved 27–31% of expansions but added 12–13% to amortized cost per expansion. In contrast, on SIFT both costs rose. These comparisons let expansion counts vary. The next experiment controls that source of variation.

### 7.4. Recall and throughput at fixed expansion counts

For GIST, Cohere and DBpedia we fixed the first degree-64 graph and imposed expansion counts of 32, 64, 128 and 256 with a permissive margin. We checked actual counts on each pass. GIST and Cohere use the 750 evaluation queries per dataset from Section 6.2. For DBpedia we used 2000 additional held-out rows with exhaustive ground truth. At each budget we compared local RaBitQ with Gaussian at one and half a bit per transformed coordinate, with and without correction. With expansion count fixed, the paths taken, edge counts and terminal reads can still differ. The primary budget was 128.

In a separate replay we took expanded parents 1, 8, 32, 64 and 128 from the half-bit corrected Gaussian and RaBitQ traversals. Each method scored identical blocks of at least two neighbors, including those already visited. We compared the emitted scores with double-precision distances. We count a reversal on strictly ordered pairs and half on estimated ties. A second measure asks whether the first edge minimizing the approximate score attains the minimum true score. This weights blocks equally, whereas reversal rate weights pairs equally. Both include repeated parents from the two paths. We resample whole queries with their two paths together for paired differences.

All 60 settings reached their budgets. Across the 12 dataset–budget pairs, corrected half-bit Gaussian was 22.1–45.4% faster than RaBitQ. Corrected one-bit Gaussian was 2.4–6.4% slower. Individual expansions can still differ in occupied slots and terminal reads.

| **Database** | **Encoding** | **Bits** | **Recall** | **Strict ID** | **QPS** | **RSS (GiB)** | **Reversal** | **Miss** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GIST** | **RaBitQ** | **1** | **93.013%** | **91.147%** | **5,054** | **12.97** | **8.01%** | **29.94%** |
| **GIST** | **Gaussian** | **0.5** | **91.747%** | **89.707%** | **6,519** | **9.21** | **10.02%** | **36.87%** |
| **GIST** | **Gaussian** | **1** | **93.013%** | **91.067%** | **4,907** | **13.02** | **6.37%** | **23.86%** |
| **Cohere** | **RaBitQ** | **1** | **98.640%** | **98.093%** | **5,724** | **10.18** | **9.91%** | **28.83%** |
| **Cohere** | **Gaussian** | **0.5** | **98.267%** | **97.627%** | **7,596** | **7.38** | **12.49%** | **36.03%** |
| **Cohere** | **Gaussian** | **1** | **98.693%** | **98.147%** | **5,467** | **10.24** | **7.86%** | **23.69%** |
| **DBpedia** | **RaBitQ** | **1** | **99.145%** | **98.435%** | **3,207** | **23.12** | **7.48%** | **20.73%** |
| **DBpedia** | **Gaussian** | **0.5** | **99.235%** | **98.565%** | **4,546** | **15.63** | **9.24%** | **25.97%** |
| **DBpedia** | **Gaussian** | **1** | **99.375%** | **98.685%** | **3,086** | **23.18** | **5.74%** | **16.52%** |

*Table 2. At 128 expansions, fixed edges and rank eight for Gaussian. Bits per transformed coordinate count labels only. The last two columns use replayed blocks before filtering. Miss is the fraction selecting a nonminimum.*

At 128 expansions in Table 2, the half-bit variant lost 1.27 and 0.37 recall points on GIST and Cohere relative to RaBitQ and gained 0.09 on DBpedia. Paired intervals in percentage points were $[-1.83,-0.72]$, $[-0.68,-0.11]$ and $[-0.06,0.26]$. At half a bit on GIST, adding correction alone raised recall by 1.07 points with interval $[0.48,1.65]$ but reduced throughput by 5.1%. The time saved by avoiding expansions must exceed this cost for a speedup.

**Local order and final recall.** On identical blocks, corrected half-bit Gaussian missed the best edge 5.24–7.20 points more often than RaBitQ. Corrected one-bit Gaussian missed 4.21–6.08 points less often. All six paired 95% intervals excluded zero over 5000 query resamples. Explicit pair enumeration agreed with the centered error identity on all five encodings. The sufficient condition for preserving the best edge held in just 0.37–10.70% of the blocks in Table 2. On GIST, reducing the miss rate from 29.94% to 23.86% left recall unchanged at 93.013%. Different edges can reach the same region.

### 7.5. Operating points and fixed-parameter controls

Table 3 shows throughput near each recall target at degree cap 64. Entries in a row may come from different graphs. We compute wins and speedups only within the same graph.

| **Dataset** | **Target recall** | **Global** | **LowRank** | **RaBitQ** |
| :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **90%** | **44,085 / 91.873%** | **47,378 / 91.936%** | **44,810 / 91.860%** |
| **SIFT** | **95%** | **33,569 / 96.454%** | **36,252 / 96.384%** | **34,054 / 96.346%** |
| **SIFT** | **99%** | **16,620 / 99.666%** | **18,215 / 99.620%** | **16,221 / 99.650%** |
| **GloVe** | **90%** | **13,294 / 90.780%** | **13,565 / 90.969%** | **10,740 / 90.816%** |
| **GloVe** | **95%** | **7,056 / 95.766%** | **7,356 / 95.824%** | **5,385 / 95.919%** |
| **GloVe** | **99%** | **1,837 / 99.546%** | **1,942 / 99.501%** | **1,456 / 99.501%** |
| **BIGANN** | **90%** | **32,942 / 90.213%** | **34,386 / 90.173%** | **33,150 / 90.427%** |
| **BIGANN** | **95%** | **24,648 / 95.187%** | **25,914 / 95.173%** | **23,995 / 95.507%** |
| **BIGANN** | **99%** | **10,836 / 99.400%** | **11,243 / 99.467%** | **10,491 / 99.467%** |
| **GIST** | **90%** | **8,807 / 90.573%** | **10,860 / 90.267%** | **9,058 / 89.640%** |
| **GIST** | **95%** | **5,529 / 95.133%** | **5,947 / 95.427%** | **4,913 / 95.200%** |
| **GIST** | **99%** | **1,177 / 99.293%** | **1,603 / 99.080%** | **1,031 / 99.227%** |
| **Cohere** | **90%** | **32,870 / 92.013%** | **32,052 / 92.027%** | **28,556 / 90.813%** |
| **Cohere** | **95%** | **28,190 / 95.413%** | **28,650 / 94.827%** | **24,510 / 95.080%** |
| **Cohere** | **99%** | **9,022 / 99.560%** | **9,381 / 99.573%** | **7,027 / 99.667%** |
| **DBpedia** | **90%** | **20,414 / 92.333%** | **19,896 / 92.120%** | **16,766 / 91.973%** |
| **DBpedia** | **95%** | **17,411 / 95.667%** | **16,584 / 95.667%** | **13,113 / 95.960%** |
| **DBpedia** | **99%** | **7,224 / 98.880%** | **4,365 / 99.280%** | **3,758 / 99.240%** |

*Table 3. QPS / achieved Recall@10 at the nearest observed recall for each code. RaBitQ on GIST (90%), LowRank on Cohere (95%) and Global on DBpedia (99%) fall below target.*

| **Dataset** | **Set** | **FP32** | **RaBitQ** | **Global** | **LowRank** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **1** | **10,497 / 88.83%** | **45,455 / 94.17%** | **63,349 / 90.08%** | **64,592 / 89.59%** |
| **SIFT** | **2** | **7,766 / 92.22%** | **35,017 / 97.79%** | **54,463 / 94.60%** | **53,680 / 94.45%** |
| **SIFT** | **3** | **5,587 / 97.57%** | **19,864 / 99.84%** | **37,126 / 98.90%** | **36,400 / 98.93%** |
| **GIST** | **1** | **1,497 / 82.10%** | **16,202 / 88.41%** | **14,910 / 90.68%** | **16,990 / 90.62%** |
| **GIST** | **2** | **1,124 / 88.12%** | **12,108 / 93.81%** | **11,129 / 95.29%** | **12,592 / 95.25%** |
| **GIST** | **3** | **667 / 95.19%** | **6,640 / 98.39%** | **6,247 / 98.92%** | **6,991 / 99.02%** |
| **GloVe** | **1** | **3,563 / 86.69%** | **5,272 / 98.00%** | **24,662 / 90.52%** | **24,056 / 90.49%** |
| **GloVe** | **2** | **2,356 / 91.80%** | **4,080 / 98.33%** | **15,410 / 95.14%** | **14,987 / 95.13%** |
| **GloVe** | **3** | **1,005 / 97.75%** | **3,310 / 98.37%** | **6,116 / 99.02%** | **5,903 / 99.04%** |
| **Cohere** | **1** | **2,822 / 92.63%** | **30,730 / 92.59%** | **37,378 / 88.68%** | **35,542 / 90.02%** |
| **Cohere** | **2** | **2,834 / 92.73%** | **29,426 / 95.12%** | **33,833 / 95.15%** | **32,797 / 95.14%** |
| **Cohere** | **3** | **1,986 / 97.62%** | **20,085 / 98.92%** | **23,599 / 99.08%** | **23,032 / 99.04%** |
| **DBpedia** | **1** | **1,930 / 95.71%** | **19,212 / 94.32%** | **24,552 / 91.57%** | **23,056 / 91.93%** |
| **DBpedia** | **2** | **2,063 / 95.24%** | **18,770 / 96.50%** | **23,317 / 95.31%** | **22,146 / 95.46%** |
| **DBpedia** | **3** | **836 / 98.92%** | **6,663 / 99.17%** | **9,374 / 99.13%** | **9,255 / 99.02%** |

*Table 4. Fixed-parameter edge scan ablation. Each cell gives QPS / achieved recall. Global and LowRank use Gaussian codes with $r=0$ and $r=8$, respectively. The local one-bit control and the original-vector control share the same terminal rule.*

Each full-degree comparison starts with the same $64$ outgoing slots and router. We change only how the scan scores neighbors. The original-vector control scores each neighbor in $\mathrm{FP32}$ before the common visited filter. It prefetches rows and keeps the current-node SQ8 estimate, stopping rule, query preparation and OLP. It does not cache scores for later reuse. This isolates the replacement of an edge scan in our pipeline. A dedicated full-precision engine could filter visited IDs first or cache scores. Local RaBitQ stores one bit per transformed coordinate, distinct from the HNSW implementation in Table 8. Gaussian stores a four-bit label per coordinate block with $b=8$ except on SIFT and GloVe, where $b=2$.

Table 4 holds the three search settings fixed within each dataset, including the routing beam, bucket width, margin and expansion cap. Each setting uses three fresh loads, reversing the first order on the second pass through the indexes and using a third permutation on the last. This test compares implementations at the settings selected for Gaussian with correction. We do not match achieved recall here. We added GloVe after inspecting the first results on SIFT, keeping the same protocol.

At setting 2, moving from Global to LowRank raised throughput from 11,129 to 12,592 QPS on GIST but reduced it from 15,410 to 14,987 QPS on GloVe. The throughput ratio of corrected Gaussian to original-vector scoring ranged from $5.87$ to $12.60$. The two policies took different routes. On GIST at setting 2, for instance, the original-vector control returned lower recall even though its individual edge scores were more accurate. Changing scores also changes termination at a fixed margin. Sections 7.1 and 7.4 address recall matching and equal expansion budgets separately.

### 7.6. Benefits and costs of low-rank correction

| **Dataset** | **Setting** | **Recall** | **Expansions** | **QPS** | **Reuse gain** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathrm{SIFT}$** | **$\mathord{1}$** | **$\mathord{90.736\%\,/\,90.729\%}$** | **$\mathord{17.84\,/\,17.68}$** | **$\mathord{64{,}099\,/\,62{,}725}$** | **$\mathord{+0.49\%\,/\,+0.65\%}$** |
| **$\mathrm{SIFT}$** | **$\mathord{2}$** | **$\mathord{95.173\%\,/\,95.081\%}$** | **$\mathord{25.82\,/\,25.59}$** | **$\mathord{53{,}693\,/\,52{,}402}$** | **$\mathord{+0.68\%\,/\,+0.84\%}$** |
| **$\mathrm{SIFT}$** | **$\mathord{3}$** | **$\mathord{99.052\%\,/\,99.086\%}$** | **$\mathord{39.64\,/\,39.21}$** | **$\mathord{37{,}571\,/\,36{,}686}$** | **$\mathord{+0.64\%\,/\,+0.93\%}$** |
| **$\mathrm{GIST}$** | **$\mathord{1}$** | **$\mathord{90.680\%\,/\,90.620\%}$** | **$\mathord{66.59\,/\,53.74}$** | **$\mathord{15{,}088\,/\,17{,}212}$** | **$\mathord{+1.73\%\,/\,+1.70\%}$** |
| **$\mathrm{GIST}$** | **$\mathord{2}$** | **$\mathord{95.290\%\,/\,95.250\%}$** | **$\mathord{95.70\,/\,79.51}$** | **$\mathord{11{,}266\,/\,12{,}738}$** | **$\mathord{+2.01\%\,/\,+1.78\%}$** |
| **$\mathrm{GIST}$** | **$\mathord{3}$** | **$\mathord{98.920\%\,/\,99.020\%}$** | **$\mathord{185.73\,/\,160.34}$** | **$\mathord{6{,}334\,/\,7{,}049}$** | **$\mathord{+2.27\%\,/\,+2.10\%}$** |
| **$\mathrm{GloVe}$** | **$\mathord{1}$** | **$\mathord{89.797\%\,/\,89.804\%}$** | **$\mathord{70.78\,/\,70.28}$** | **$\mathord{24{,}650\,/\,23{,}975}$** | **$\mathord{+1.38\%\,/\,+1.64\%}$** |
| **$\mathrm{GloVe}$** | **$\mathord{2}$** | **$\mathord{94.627\%\,/\,94.584\%}$** | **$\mathord{120.79\,/\,119.82}$** | **$\mathord{15{,}473\,/\,15{,}069}$** | **$\mathord{+1.29\%\,/\,+1.67\%}$** |
| **$\mathrm{GloVe}$** | **$\mathord{3}$** | **$\mathord{98.950\%\,/\,98.941\%}$** | **$\mathord{330.46\,/\,326.98}$** | **$\mathord{6{,}076\,/\,5{,}919}$** | **$\mathord{+1.19\%\,/\,+1.61\%}$** |
| **$\mathrm{Cohere}$** | **$\mathord{1}$** | **$\mathord{88.680\%\,/\,90.020\%}$** | **$\mathord{24.23\,/\,23.94}$** | **$\mathord{37{,}896\,/\,36{,}451}$** | **$\mathord{+1.39\%\,/\,+1.04\%}$** |
| **$\mathrm{Cohere}$** | **$\mathord{2}$** | **$\mathord{95.150\%\,/\,95.140\%}$** | **$\mathord{28.49\,/\,27.47}$** | **$\mathord{34{,}236\,/\,33{,}568}$** | **$\mathord{+1.62\%\,/\,+1.43\%}$** |
| **$\mathrm{Cohere}$** | **$\mathord{3}$** | **$\mathord{99.080\%\,/\,99.040\%}$** | **$\mathord{47.17\,/\,45.52}$** | **$\mathord{23{,}805\,/\,23{,}495}$** | **$\mathord{+1.65\%\,/\,+1.64\%}$** |
| **$\mathrm{DBpedia}$** | **$\mathord{1}$** | **$\mathord{91.570\%\,/\,91.930\%}$** | **$\mathord{18.88\,/\,18.81}$** | **$\mathord{24{,}683\,/\,23{,}384}$** | **$\mathord{+1.71\%\,/\,+1.48\%}$** |
| **$\mathrm{DBpedia}$** | **$\mathord{2}$** | **$\mathord{95.310\%\,/\,95.460\%}$** | **$\mathord{20.63\,/\,20.26}$** | **$\mathord{23{,}416\,/\,22{,}426}$** | **$\mathord{+1.71\%\,/\,+1.64\%}$** |
| **$\mathrm{DBpedia}$** | **$\mathord{3}$** | **$\mathord{99.130\%\,/\,99.020\%}$** | **$\mathord{71.11\,/\,69.21}$** | **$\mathord{9{,}452\,/\,9{,}334}$** | **$\mathord{+2.45\%\,/\,+2.33\%}$** |

*Table 5. Matched graph and search settings. Pairs show affine / corrected centers. The final column reports gains from reusing the center dot product instead of immediately recomputing it for the bound.*

The joint ablation separates the effect of moving the coding center from the cost of repeating the dot product for the bound. We reuse the three search settings in Table 4 and time all four combinations separately. A separate replay on fixed neighborhoods isolates changes in local scores. On GIST, increasing the block width from $2$ to $8$ reduces label bytes per edge from $256$ to $64$. At $b=8$ correction reduces local distance RMSE from $0.09545$ to $0.08595$. The effect on traversal depends on how often the changes in neighbor order avoid a later expansion.

Table 5 gives the measured changes. Mean expansions fell in all $15$ settings. At setting $2$, the correction saved $16.19$ expansions per query on $\mathrm{GIST}$ and only $0.97$ on $\mathrm{GloVe}$. One expansion scans up to $4096$ label bytes on the former and $2048$ on the latter. Each corrected adjacency block also requires reading coefficients and computing a short dot product. The expansion count alone cannot predict the change in throughput.

At setting $2$ on $\mathrm{GIST}$, the expansion ratio $E_0/E_8=1.204$ exceeds the amortized time ratio $\bar t_8/\bar t_0=1.065$ in Section 3.3, giving a $13.1\%$ throughput gain. On $\mathrm{SIFT}$ the ratios are $1.009$ and $1.034$, giving a $2.4\%$ loss.

An $\mathrm{N64}$ record reserves two adjacency blocks. Rank $8$ adds $64$ bytes ($40$ used, $24$ reserved) per node. Both $\mathrm{SIFT}$ and $\mathrm{GIST}$ have one million nodes, so records grow by $61.04\,\mathrm{MiB}$ in each. Their shared bases occupy $4\,\mathrm{KiB}$ and $32\,\mathrm{KiB}$, respectively. Allocation and page residency also affect the process measurement.

With the route fixed for each code, reuse outperformed recomputation in all $90$ pairs of best passes across $15$ settings, two encodings and three repetitions. The median of the $15$ setting-level median gains was $1.62\%$ with affine centers and $1.64\%$ with rank-$8$ correction. For each encoding the two policies used the same index and matched on expansions, exact evaluations, ordered IDs and scores in every pass. Recomputation accesses the same recent node data, isolating the cost of the repeated dot product and associated scalar operations.

Reuse saves a dot product, whereas bound pruning avoids original vector reads. In a separate pruning ablation at the $99\%$ floor on $\mathrm{GIST}$, both runs expanded $160.34$ nodes per query. Early stopping reduced exact evaluations from $160.34$ to $13.80$ and raised throughput from $4283$ to $7094$ $\mathrm{QPS}$. Both runs reached $99.02\%$ recall.

### 7.7. Timing of bound computation and throughput

| **Dataset** | **Recall** | **Expanded / scored** | **OLP** | **Late** | **Full** | **Gain vs Late / Full** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cohere** | **90.02%** | **23.94 / 11.36** | **36,272** | **35,324** | **31,786** | **2.68% / 14.11%** |
| **Cohere** | **95.14%** | **27.47 / 11.44** | **33,393** | **32,479** | **28,385** | **2.81% / 17.64%** |
| **Cohere** | **99.04%** | **45.52 / 11.89** | **23,449** | **22,642** | **18,251** | **3.56% / 28.48%** |
| **DBpedia** | **91.93%** | **18.81 / 11.34** | **23,403** | **22,732** | **21,524** | **2.95% / 8.73%** |
| **DBpedia** | **95.46%** | **20.26 / 11.50** | **22,406** | **21,727** | **20,348** | **3.13% / 10.11%** |
| **DBpedia** | **99.02%** | **69.21 / 12.20** | **9,367** | **8,849** | **6,877** | **5.85% / 36.20%** |
| **SIFT** | **89.59%** | **17.77 / 10.90** | **64,787** | **64,073** | **61,787** | **1.11% / 4.85%** |
| **SIFT** | **94.45%** | **25.91 / 11.20** | **53,907** | **52,471** | **48,460** | **2.74% / 11.24%** |
| **SIFT** | **98.93%** | **40.56 / 11.37** | **36,589** | **35,500** | **30,920** | **3.07% / 18.33%** |

*Table 6. Mean expansions and exact evaluations per query under OLP. Recall refers to OLP. The three throughput columns report QPS.*

Section 7.6 recomputed the dot product while the center was still available. Deferring the computation until after navigation requires another read (Table 6). OLP uses the dot product already computed for navigation. Late uses the same ordering and stopping rule, but rereads the compact node centers after navigation to compute their bounds. Full skips bounds, ordering and the auxiliary stopping threshold, and scores every candidate in expansion order. All three retain Gaussian outgoing codes and rank-$8$ correction.

OLP won all $27$ paired reload comparisons against each control. The gain over Late includes both the second dot product and revisiting centers. The comparison with Full includes the cost of computing and ordering the bounds. All $9000$ query–setting pairs reproduced the sorted scores under both controls. Late matched all ID sets. Full differed on $19$ SIFT sets with tied scores.

### 7.8. Fixed-length reranking versus bound checks

Does the prefix calibrated on known queries preserve the top $k$ scores on new ones? The count identity in Section 4.3 held in all $15{,}000$ cases. OLP reproduced the top $k$ scores in every case, with $12$ tied ID-set differences. Fixed prefixes missed $36$ lists on seven distinct queries. At the highest DBpedia recall for $k=10$ both methods achieved $99.660\%$ tolerance recall. Strict ID recall was $99.353\%$ for the fixed policy and $99.393\%$ for OLP. On this dataset a prefix of $11$ was often cheaper than checking bounds.

Against the calibrated fixed prefix, only BIGANN at $k=10$ favored OLP on every graph. At the highest floor mean expansions reached $145.29$, yet the calibrated prefix remained at $17$. The throughput gain narrowed to $1.05\%$. None of the ten settings met our joint requirement of a $5\%$ gain, a positive change on every graph and zero OLP score discrepancies. Relative to exhaustive scoring, OLP gained $9.32\%$–$46.00\%$. In the six $k=10$ settings it exceeded the PANORAMA subset path by $18.71\%$–$45.38\%$, including shared navigation and each implementation’s call and data-layout costs. These are within-candidate comparisons. Three builds provide a check on direction, with limited evidence about variance across graphs.

### 7.9. Adding lower-bound reranking after QuIVer navigation

| **Dataset** | **$B_q$** | **Extra B/node** | **FP32** | **OLP** | **P12** | **Rerank share** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathrm{DBpedia}$** | **$\mathord{48}$** | **$\mathord{1600}$** | **$\mathord{5{,}486}$** | **$\mathord{5{,}541}$** | **$\mathord{5{,}648}$** | **$\mathord{13.15\%}$** |
| **$\mathrm{Cohere}$** | **$\mathord{128}$** | **$\mathord{832}$** | **$\mathord{2{,}064}$** | **$\mathord{2{,}059}$** | **$\mathord{2{,}074}$** | **$\mathord{8.01\%}$** |
| **$\mathrm{GloVe}$** | **$\mathord{7{,}552}$** | **$\mathord{192}$** | **$\mathord{65}$** | **$\mathord{68}$** | **$\mathord{69}$** | **$\mathord{6.07\%}$** |

*Table 7. Three reranking strategies on $\mathrm{QuIVer}$ at the $99\%$ floor. Throughput is in $\mathrm{QPS}$. The final column measures the native reranking share in a separate instrumented pass.*

Can pruning save time when navigation supplies a shortlist without bounds?

$\mathrm{QuIVer}$ \[[14][R14]\] estimates squared distances from two-bit dot products and reconstructed norms. Our extensions read separate $\mathrm{SQ8}$ centers only after navigation, without Gaussian edge codes. All three policies use the same graph and shortlist of size $B_q$ ranked by two-bit score. Native reranking scores all of them at full precision. Our two local extensions order and prune by lower bound ($\mathrm{OLP}$) or score the first $12$ candidates and check all remaining bounds ($\mathrm{P12}$). We issue the first $1000$ queries on each of $\mathrm{DBpedia}$, $\mathrm{Cohere}$ and $\mathrm{GloVe}$ individually and rotate policy order over three repetitions.

In Table 7 at the 99% floor on Cohere the fastest of these QuIVer variants served $2074$ queries per second. In a separate system run our implementation delivered $23{,}515$ with $4736$ bytes per node versus $1604$ for the augmented baseline. In this system comparison both the graph and code layout change. We use the TriviumDB implementation with $m=32$, construction width $128$ and pruning factor $1.2$. Only in that earlier study, we relaxed the load-time degree check to $128$ to retain all generated edges. The two systems run on the same normalized queries, ours first. Native reranking takes a small share of query time on Cohere. Accelerating that part of the pipeline alone has limited scope.

### 7.10. Comparing resident processes

| **Database** | **System** | **Build (s)** | **Build peak** | **Query RSS** | **95%** | **99%** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **QG** | **25.80** | **1.54** | **1.426** | **27,715 / 96.061** | **13,511 / 99.462** |
| **SIFT** | **HNSW-RaBitQ** | **25.23** | **1.43** | **1.425** | **9,300 / 96.123** | **4,780 / 99.386** |
| **SIFT** | **SymphonyQG** | **31.94** | **4.50** | **1.440** | **27,275 / 96.541** | **12,483 / 99.480** |
| **SIFT** | **QuIVer** | **14.46** | **1.83** | **0.950** | **587 / 58.863** | **587 / 58.863** |
| **GloVe** | **QG** | **60.69** | **1.78** | **1.604** | **3,997 / 95.463** | **656 / 99.288** |
| **GloVe** | **HNSW-RaBitQ** | **64.20** | **2.02** | **1.564** | **1,202 / 95.546** | **307 / 99.230** |
| **GloVe** | **SymphonyQG** | **57.21** | **5.08** | **1.578** | **1,316 / 95.638** | **703 / 97.248** |
| **GloVe** | **QuIVer** | **17.40** | **1.76** | **0.992** | **608 / 87.454** | **608 / 87.454** |

*Table 8. System builds and queries. Peak build memory and warmed query RSS are in GiB. Query columns show QPS and recall in percent at the locked settings, including misses. Identical QuIVer settings share one measurement.*

System comparisons must also account for memory beyond the labels. We timed each build separately with 32 workers including input and serialization. On SIFT and GloVe, respectively, admission ceilings were 1.65 and 1.80 GiB. We took the maximum process RSS sampled after each warmed setting, including the original vectors. A strict pair also requires a larger-to-smaller RSS ratio at most 1.05 and the preceding recall gate. We used the same splits and native timing with single-threaded search.

Our compact graph (QG) uses degree 32, rank eight and $b=8$, with one pass and 512 expansions on SIFT and two passes and 8192 expansions on GloVe. HNSW-RaBitQ \[[17][R17]\] uses seven bits, $M=101$, construction width 202 and 32-way exact reranking. SymphonyQG uses degree 32, width 400 and three iterations. Here we retain the upstream degree check. QuIVer uses $M=16$, width 128 and reranking up to the search width. Larger pilot values of $M$ failed the static scorer's graph check. QuIVer builds on unit directions and scores raw L2 for SIFT. GloVe uses unit vectors. Search widths for the three baselines go up to 1536, 2048 and 1024, respectively.

Six of twelve pairs qualified (Table 8). QG achieved $2.14$–$3.33\times$ HNSW-RaBitQ throughput in four matches and $1.08\times$ and $3.04\times$ SymphonyQG throughput on SIFT at 99% and GloVe at 95%. Only the three 99% gap intervals lay within tolerance. QuIVer used less memory but missed both floors, precluding a matched comparison.

### 7.11. Coding centers, memory limits and throughput

We reused the three graphs and query splits from the Global comparison in Section 7.2. We calibrated on samples from the 6000 calibration queries per database. We evaluated recall on all 12,000 test queries and timed the first 1000 separately. The 95% and 99% floors and the 0.25 percentage point tolerance apply to both comparisons.

**Center.** With the Gaussian codebook fixed, Global matched both endpoints ($\lambda=0,1$) at both floors on all three graphs. Its median gain over the node reference was 6.79%, with little change on GIST ($-0.59\%,+0.04\%$). At 99% on DBpedia the mean needed 96.8 versus 122.5 expansions and was 20.25% faster.

On Cohere at 99%, substituting the mean without retuning cut expansions from 80.2 to 57.4 but lowered recall to 97.056%. After recalibration the mean reached 99.307% at 9320 QPS versus 99.302% at 15,034 QPS for Global.

**Memory.** Against the three systems in Section 7.10, Global and two degree-32, $b=6$ variants (GIST and DBpedia) matched recall in 15 of 30 pairs, RSS in four and both in three. All three were against SymphonyQG and passed the interval check. Global gained 115.6% on Cohere at 99%. The smaller GIST index lost 21.9% and 42.7% at 95% and 99%.

## 8. Scope and Limitations

Section 7.11 reused queries with one build per configuration. The three builds per degree in Section 6.2 reveal reversals but estimate variance poorly. Sampled paths and held-out entities may misrepresent traffic. We used one machine without hardware counters or verified huge-page coverage.

## 9. Conclusion

Global combines affine neighborhood coding with a center dot product shared by navigation and reranking. At degree cap 64, it beat local RaBitQ in 24 of 27 matches at the 95% and 99% floors (23.0% geometric mean gain). On three higher-dimensional databases, half-bit labels halved edge label storage and cut median residency by 28.1–32.7%. At 99% distance-tolerant recall on held-out queries, cheaper expansions outweighed extra visits, raising throughput by 20.5–32.8%.

The affine fit helped more on Cohere than GIST. On DBpedia at 99%, the sample mean was faster. At the 95% floor in the independent test, the recall gap intervals for Global versus local RaBitQ extended beyond the tolerance band. LowRank helps when fewer expansions offset the extra work per expansion. Under the matched memory budget on GIST, the smaller graph was slower than SymphonyQG. Future work could use calibration queries to balance expansion counts and costs when choosing degree, code length and rank under a storage budget.

## References

1. **SymphonyQG: Towards Symphonious Integration of Quantization and Graph for Approximate Nearest Neighbor Search.** Yutong Gou, Jianyang Gao, Yuexuan Xu, Cheng Long. Proc. ACM Manag. Data 3(1), Article 80, 2025. [Source][R1].

2. **RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search.** Jianyang Gao, Cheng Long. Proc. ACM Manag. Data 2(3), Article 167, 2024. [Source][R2].

3. **Similarity search in the blink of an eye with compressed indices.** Cecilia Aguerrebere et al. PVLDB 16(11), 3433–3446, 2023. [Source][R3].

4. **LoRANN: Low-Rank Matrix Factorization for Approximate Nearest Neighbor Search.** Elias Jääsaari, Ville Hyvönen, Teemu Roos. NeurIPS 2024. [Source][R4].

5. **A Quantitative Analysis and Performance Study for Similarity-Search Methods in High-Dimensional Spaces.** Roger Weber, Hans-J. Schek, Stephen Blott. VLDB 1998. [Source][R5].

6. **FINGER: Fast Inference for Graph-based Approximate Nearest Neighbor Search.** Patrick H. Chen et al. WWW 2023. [Source][R6].

7. **Optimization of Indexing Based on k-Nearest Neighbor Graph for Proximity Search in High-dimensional Data.** Masajiro Iwasaki, Daisuke Miyazaki. arXiv:1810.07355, 2018. [Source][R7].

8. **Product Quantization for Nearest Neighbor Search.** Hervé Jégou, Matthijs Douze, Cordelia Schmid. IEEE TPAMI 33(1), 117–128, 2011. [Source][R8].

9. **Cache locality is not enough: High-Performance Nearest Neighbor Search with Product Quantization Fast Scan.** Fabien André, Anne-Marie Kermarrec, Nicolas Le Scouarnec. PVLDB 9(4), 288–299, 2015. [Source][R9].

10. **Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.** Yu. A. Malkov, D. A. Yashunin. IEEE TPAMI 42(4), 824–836, 2020. [Source][R10].

11. **DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node.** Suhas Jayaram Subramanya, Fnu Devvrit, Harsha Vardhan Simhadri, Ravishankar Krishnawamy, Rohan Kadekodi. NeurIPS 2019. [Source][R11].

12. **ANN-Benchmarks: A benchmarking tool for approximate nearest neighbor algorithms.** Martin Aumüller, Erik Bernhardsson, Alexander Faithfull. Information Systems 87, 101374, 2020. [Source][R12].

13. **Panorama: Fast-Track Nearest Neighbors.** Vansh Ramani, Alexis Schlomer, Akash Nayar, Sayan Ranu, Jignesh M. Patel, Panagiotis Karras. arXiv:2510.00566v4, 2026. [Source][R13].

14. **QuIVer: Efficient Graph Indexing with Two-Bit Construction and Navigation.** Wenxuan Xiao, Peidong Zhu, Chengcheng Li, Xu Cao. arXiv:2605.02171v4, 2026. [Source][R14].

15. **GINGER: Spicing Up Graph-Based Vector Search.** Daniel Salwasser, Lars Gottesbüren, Laxman Dhulipala, Jakub Łącki, Guy Blelloch, Rajesh Jayaram, Tobias Rubel, Kshiteej Sheth, Amir Zandieh, Vahab Mirrokni. arXiv:2611.08306v1, 2026. [Source][R15].

16. **DBpedia Entities OpenAI 1M.** KShivendu. Hugging Face Datasets, openai embeddings. [Source][R16].

17. **RaBitQ Library.** VectorDB-NTU, HNSW index and search interface. [Source][R17].

18. **Billion-Scale Approximate Nearest Neighbor Search Challenge.** NeurIPS competition track, 2021. [Source][R18].

19. A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei. **Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control.** arXiv:2110.01052v5, 2022. [Source][R19].

20. I. Waudby-Smith, A. Ramdas. **Estimating means of bounded random variables by betting.** arXiv:2010.09686v7, 2022. [Source][R20].

[R1]: https://doi.org/10.1145/3709730
[R2]: https://doi.org/10.1145/3654970
[R3]: https://www.vldb.org/pvldb/vol16/p3433-aguerrebere.pdf
[R4]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/b939da3932e88ded5e9b08026e35069d-Abstract-Conference.html
[R5]: https://www.cs.utexas.edu/~grauman/courses/spring2007/395T/papers/weberetal1998.pdf
[R6]: https://cdn.amazon.science/74/56/d9c1550a4afab9020fb063336769/finger-fast-inference-for-graph-based-approximate-nearest-neighbor-search.pdf
[R7]: https://arxiv.org/pdf/1810.07355
[R8]: https://doi.org/10.1109/TPAMI.2010.57
[R9]: https://www.vldb.org/pvldb/vol9/p288-andre.pdf
[R10]: https://doi.org/10.1109/TPAMI.2018.2889473
[R11]: https://proceedings.neurips.cc/paper_files/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html
[R12]: https://doi.org/10.1016/j.is.2019.02.006
[R13]: https://arxiv.org/abs/2510.00566v4
[R14]: https://arxiv.org/abs/2605.02171v4
[R15]: https://arxiv.org/abs/2611.08306v1
[R16]: https://huggingface.co/datasets/KShivendu/dbpedia-entities-openai-1M
[R17]: https://github.com/VectorDB-NTU/RaBitQ-Library/releases/tag/v0.10.1
[R18]: https://big-ann-benchmarks.com/neurips21.html
[R19]: https://arxiv.org/abs/2110.01052v5
[R20]: https://arxiv.org/abs/2010.09686v7
