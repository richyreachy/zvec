# Edge Coding and Center Reuse under a Navigation Storage Budget

[Chinese edition](paper.zh.md) · [SIGMOD review manuscript](submission-20261228-sigmod/main.pdf) · [Chinese translation](submission-20261228-sigmod/main.zh.pdf)

## Abstract

A graph index can trade the number of outgoing edges against the accuracy of each edge code. We encode neighbor residuals around a node-specific affine center with a shared Gaussian codebook. A four-bit label for eight coordinates uses half a bit per transformed coordinate. At each expansion, a single compact dot product contributes to both neighbor scores and a distance lower bound for selective reranking. We tested two degree caps with three independent builds per cap on six databases of 0.99 to 10 million vectors. At degree cap 64, we compared our default encoding (Global) with local one-bit RaBitQ on identical edges after recalibrating search margins on previously studied splits. In 27 of 36 pairs, both methods met the 95% or 99% recall floor and differed by at most 0.25 percentage points. Global was faster in 24, with a geometric mean throughput gain of 23.0% across all 27. On GIST, Cohere and DBpedia, half-bit labels halved edge label storage and reduced median process residency by 28.1% to 32.7%. In a separate evaluation on 12,000 held-out queries per database at the 99% distance-tolerant recall floor, Global passed the paired recall interval check against RaBitQ on all three and increased throughput by 20.5%, 28.7% and 32.8%, respectively.

## 1. Introduction

For a query $q$, the goal is to return the $k$ closest database vectors. A graph search repeatedly expands a promising node and uses neighbor distances to update a candidate queue. $\mathrm{HNSW}$ organizes paths in layers, while $\mathrm{Vamana}$ prunes redundant edges in a single graph \[[10][R10], [11][R11]\]. Both depend on a local decision about which edge to follow next. A distance error can evict a useful node before its outgoing edges are visited. Reranking can only reorder candidates the search has found.

A fixed budget creates a choice at each node. An index can retain more edges and describe each neighbor with fewer bits, or describe fewer directions more accurately. On GIST, 4096 label bytes buy either 32 edges at one bit per coordinate or 64 edges at half a bit. The second choice is useful only if the shorter codes still lead the search toward good candidates and the extra scanning pays for itself. We study both conditions by varying label width, the codebook and a displacement shared by a block of neighbors.

The current node also plays two roles. Its outgoing edges guide traversal, and the node itself may enter the result. A single exact distance can serve both purposes, but requires fetching the stored vector before the search knows the final acceptance threshold. Consider a query that expands $69$ nodes and returns $10$. Can the index navigate using all $69$ centers while fetching only about $12$ original vectors, and know that the other scores cannot change the result? This is close to the measured workload at $99.02\%$ recall on DBpedia.

We separate the two decisions in time while sharing one computation. A compact center dot product supplies the common term in outgoing scores. The node and query reconstruction radii convert that product into a conservative ordering key. After traversal, exact scores tighten a threshold against which all remaining candidates can be checked. This design retains the original vectors for selective access. It spends extra bytes on the traversal representation.

Our default design, Global + Gaussian, combines a per-node affine center with a shared Gaussian block codebook. We derive which errors cancel when comparing two edges in the same adjacency block and how residual length and code direction affect their order. We then examine an optional extension, LowRank + Gaussian, that shifts each block's center along a shared low-rank basis. We examine center choice, label width, block displacement and center dot product reuse separately and use fixed-length reranking to assess the cost of verifying the best $k$ candidate scores.

We build three graphs per degree on six databases. Comparing layouts at a common label capacity and encodings on a common graph separates degree from representation. We then score the same outgoing edges along each of two traversals to ask how well local order explains search quality. We test whether gains transfer across DBpedia builds and whether half-bit codes retain a throughput advantage on held-out queries from three higher-dimensional databases.

## 2. Background and Related Work

### 2.1. Local coding on graphs

**$\mathbf{PQ}$ and $\textbf{PQ Fast Scan}$.** Product quantization ($\mathrm{PQ}$) divides a vector into blocks and represents each subvector by a codeword $\mathrm{ID}$. A query precomputes distances to the codewords. A scan then looks up and sums the corresponding values. André et al. reduced the lookup tables to a size that fits in $\mathrm{SIMD}$ registers, allowing several candidate codes to be scored in parallel. These results explain both the use of local neighbor codes for distance estimation and the benefit of storing neighbor codes together in adjacency blocks \[[8][R8], [9][R9]\].

**$\mathbf{RaBitQ}$ and $\mathbf{SymphonyQG}$.** $\mathrm{RaBitQ}$ applies one-bit quantization after random rotation and analyzes distance estimation error from binary codes \[[2][R2]\]. $\mathrm{SymphonyQG}$ encodes neighbors relative to the current node, scans their codes in batches and reuses the exact distance to that node \[[1 (§3)][R1]\].

We retain the sequential scan of outgoing codes. Different adjacency blocks of one node can use different centers. The query shares the compact center dot product across these blocks and applies each block’s correction, deferring original vector reads until reranking.

### 2.2. The target of low-rank approximation

$\mathrm{FINGER}$ uses low-rank projections to estimate residual angles during graph traversal \[[6][R6]\]. $\mathrm{LoRANN}$ approximates query–vector inner products within clusters by reduced-rank regression \[[4][R4]\]. In our optional extension the low-rank approximation targets the displacement of an adjacency block mean from an affine center. The projected coefficients determine the encoding center shared by neighbors that are then coded individually.

### 2.3. Navigation precision and reranking cost

$\mathrm{LVQ}$ compresses vectors with locally adaptive scalar quantization \[[3][R3]\]. $\mathrm{QuIVer}$ uses two-bit representations for construction and navigation, followed by bounded reranking \[[14][R14]\]. $\mathrm{GINGER}$ supplies multiple precisions through nested codes \[[15][R15]\]. The unit of compression differs across these designs. We store a center per node and a residual per edge, with a small amount of geometric information shared by a group of edges. The degree therefore matters when accounting for space.

$\text{VA-file}$ schedules candidate access using distance lower bounds \[[5][R5]\]. $\mathrm{PANORAMA}$ tightens bounds as it processes coordinates \[[13][R13]\]. We adopt lower-bound pruning and study how much additional work is needed when navigation already computes a center term.

The HNSW implementation of RaBitQ \[[17][R17]\] can screen nodes during traversal using a short code before consulting extra bits. Our additional test requests a shortlist from that index and reranks it on original vectors. In our design the compact center supplies a bound on the score of the expanded node itself. The neighbor codes determine which nodes the search discovers.

## 3. A Storage Budget for Navigation

### 3.1. Nodes, adjacency blocks and edges

To compare degree caps, we separate what the index stores once per node from what it stores for every outgoing edge. The builder constructs a $\mathrm{Vamana}$ graph from the original vectors, normalizing them first for cosine search. For underfilled lists the builder can sample additional candidates two hops away. The encoder reads the final neighbor list in order, grouping up to $32$ consecutive neighbors per adjacency block without spatial clustering. $\mathrm{N32}$ and $\mathrm{N64}$ cap the out-degree at $32$ and $64$, respectively. The index retains original vectors separately for reranking.

Figure 1 separates three representations. The original vector $c$ supports reranking. A compact node center supplies the query-time dot product. A coding center describes the neighbors during construction. Changing the coding center changes the edge codes. For a given expanded node, its reranking bound uses the query, the node center and their error metadata.

- **Graph and nodes.** Each node of the directed graph $G$ corresponds to one database vector.
- **Vectors.** $q,c,x\in\mathbb{R}^{d_{\mathrm{in}}}$ denote the query vector, the vector of the node being expanded, and the vector of one of its outgoing neighbors, respectively.
- **Adjacency block.** $B$ denotes a group of outgoing neighbors encoded or scanned together at the current node. The maximum out-degree limits the number of outgoing edges per node. Each block satisfies $1\leq\left\lvert B\right\rvert\leq32$.

- **Result count**　$k$ denotes the requested number of results per query. Unless stated otherwise, $k=10$.
- **Distances and scores.** The index uses squared Euclidean distance or cosine distance between normalized vectors. Smaller scores indicate closer candidates. A **center-distance estimate** approximates the distance from the query to the expanded node. A **neighbor-distance estimate** approximates the distance to one of its outgoing neighbors.
- **Notation.** Vectors are written as column vectors. The superscript $T$ denotes transposition, and $\lVert \cdot\rVert$ denotes the Euclidean norm.

| **Symbol** | **Meaning** | **How it is set** |
| :---: | :---: | :---: |
| **$\boldsymbol{d_{\mathrm{in}}}$** | **Input dimension** | **Set by the dataset. The integer node center has the same dimension.** |
| **$\boldsymbol{d_{\mathrm{pad}}}$** | **Padded dimension per view** | **Padding takes $\mathrm{SIFT}$ from $128$ to $128$, $\mathrm{GIST}$ from $960$ to $1024$, and $\mathrm{GloVe}$ from $100$ to $128$.** |
| **$\boldsymbol{n_v}$** | **Number of rotation views** | **We use $n_v=1$.** |
| **$\boldsymbol{d_{\mathrm{enc}}}$** | **Encoding dimension after concatenation** | **$d_{\mathrm{enc}}=n_v\,d_{\mathrm{pad}}$.** |
| **$\boldsymbol{b}$** | **Coordinate block dimension** | **Number of coordinates represented by one coordinate block label.** |
| **$\boldsymbol{r}$** | **Dimension of the correction subspace** | **Global uses $r=0$. LowRank stores $r$ coefficients per block.** |

*Notation. Vector dimensions, quantization blocks, and low-rank correction parameters.*

Our single-view transform $F$ pads the input with zeros as needed, flips coordinate signs at random and applies a normalized Hadamard transform.

$$
F(x)=\frac{1}{\sqrt{d_{\mathrm{pad}}}}H_{\mathrm{pad}}D_{\pm}Px.
$$

Here $P$ pads to $d_{\mathrm{pad}}=d_{\mathrm{enc}}$ dimensions, $D_{\pm}$ is a diagonal matrix of random signs and $H_{\mathrm{pad}}$ is a Hadamard matrix of order $d_{\mathrm{pad}}$. Nodes, neighbors and queries share the same fixed signs. Zero padding and common sign flips preserve inner products. Since $H_{\mathrm{pad}}^T H_{\mathrm{pad}}=d_{\mathrm{pad}}I$, normalization cancels the scaling of the inner product, giving $F(q)^TF(x)=q^Tx$. The transform thus mixes input coordinates across blocks while preserving inner products and Euclidean distances before quantization.

Section 5 omits $F$ when writing $q$ and $x$ in transformed coordinates.

Two kinds of blocks determine storage costs. An **adjacency block** groups outgoing edges. Global uses the node's affine center for every block. LowRank gives each block its own displacement. A **coordinate block** groups coordinates of one residual represented by one codeword.

![Figure 1](figures-zh/center-reuse.png)

*Figure 1. Two roles of a center. (a) Global encodes $x-a_0$. LowRank shifts the block center and encodes $x-a_B$. (b) Both compute the center dot product $p$ once per expansion (Section 4.1). The upper path ranks neighbors. The lower path decides whether to read the original vector of node $c$.*

### 3.2. Storage cost per node

A node stores its header and quantized center once. Each outgoing edge slot needs its own labels, neighbor ID and scoring factors. Let $H$ count the bytes in the $64$-byte header and the $\mathrm{SQ8}$ center rounded up to a multiple of $64$ bytes. The degree cap $M$ fixes the number of slots at $32$ or $64$ in our experiments.

Each slot stores $\lceil d_{\mathrm{enc}}/b\rceil$ four-bit labels packed into whole $64$-bit words. Let $s_{\mathrm{lab}}$ denote their size in bytes. One neighbor ID and two scoring factors take $4$ bytes each, adding $12$ bytes per slot. The per-node cost of Global in bytes is

$$
R_{\mathrm{Global}}=H+M(s_{\mathrm{lab}}+12).
$$

LowRank shares one correction across each block of $32$ slots. Its $r$ $\mathrm{FP16}$ coefficients and one $\mathrm{FP32}$ scale occupy $J_r=2r+4$ bytes. Adding this payload gives

$$
R_{\mathrm{LowRank}}=R_{\mathrm{Global}}+\frac{M}{32}(2r+4).
$$

Figure 2 shows the physical layout. All neighbor IDs precede the adjacency blocks. Each block stores labels followed by two arrays of scoring factors. LowRank places the correction parameters after all blocks. To obtain the actual record size, add $12$ reserved bytes per correction and round the entire record up to a multiple of $64$ bytes.

On $\mathrm{GIST}$ with $M=64$ and $b=8$, the header and center occupy $H=64+960=1024$ bytes and each slot has $64$ label bytes. Global occupies $1024+64(64+12)=5888$ bytes per node. At $r=8$, the two blocks add $2\times20=40$ payload bytes, giving $R_{\mathrm{LowRank}}=5928$ bytes. The $24$ reserved bytes bring the record to $5952$ bytes with no tail padding. Halving $b$ doubles the label bytes and raises the record size to $10048$ bytes.

To budget memory for $N$ nodes, multiply the actual record size by $N$ and add the resident costs of routing, shared models, other graph structures and workspace. A resident copy of the original $\mathrm{FP32}$ array adds $4Nd_{\mathrm{in}}$ bytes.

**Edge capacity under a fixed label budget**

If each node reserves $T$ bytes for labels, a full block of $32$ edges costs $32s_{\mathrm{lab}}$. Thus $32\lfloor T/(32s_{\mathrm{lab}})\rfloor$ slots fit, subject to the degree limit. On GIST, $T=4096$ allows $32$ edges at $b=4$ or $64$ at $b=8$. Including the header, center, IDs, score factors, rank-$8$ coefficients and padding gives $5568$ and $5952$ bytes. The larger degree costs $6.90\%$ more per record. Block width determines label capacity. At fixed width, changing codewords or adding a low-rank correction leaves label capacity unchanged. We evaluate estimation quality separately.

Figure 2 shows both allocations in memory order. At $M=32$, the single LowRank block leaves the record at $5536$ bytes before $32$ bytes of tail padding. With two short-code blocks, the second block’s $20$ payload bytes and $12$ reserved bytes exactly offset the removal of that padding. The net increase of $384$ bytes comes entirely from additional IDs ($128$ bytes) and scoring factors ($256$ bytes).

![Figure 2](figures-zh/node-budget.png)

*Figure 2. GIST node records drawn to scale with 4,096 label bytes each. The orange region follows all blocks. At rank 8, each block uses 20 bytes for one FP32 scale and eight FP16 coefficients, plus 12 reserved bytes. Only the 32-slot LowRank record needs 32 bytes of tail padding (hatched). Original vectors and shared models are stored separately.*

### 3.3. Throughput gains from fewer expansions

In addition to the center dot product shared by all edges of a node, LowRank computes one $r$-dimensional dot product per adjacency block. To assess whether fewer expansions offset this cost, we separate expansion count from amortized time per expansion. For a fixed query set let $E_r$ denote mean expansions and $T_r$ mean query time at rank $r$. Define amortized query time per expansion as $\bar t_r=T_r/E_r$. With $T_r$ in seconds, $\mathrm{QPS}_r=1/T_r$. Substituting $T_r=E_r\bar t_r$ for Global ($r=0$) and LowRank ($r=8$) gives

$$
\frac{\mathrm{QPS}_8}{\mathrm{QPS}_0}=\frac{E_0}{E_8}\,\frac{\bar t_0}{\bar t_8}.
$$

Fewer expansions offset a higher amortized cost exactly when $E_0/E_8$ exceeds $\bar t_8/\bar t_0$. This accounting spreads preparation, routing, traversal and reranking over all expansions.

## 4. Center Dot Product Reuse in Navigation and Reranking

### 4.1. The compact node center dot product

When expanding node $c$, we compute the center dot product $p$ once from the compact query and node representations. We reuse it to score all outgoing edges and to bound the distance to $c$ for reranking.

Queries and centers share a shift $m\in\mathbb{R}^{d_{\mathrm{in}}}$. For **squared Euclidean distance**, $m=\mathbf{0}$. For **cosine distance**, we compute the coordinate-wise mean of all $N$ unit-normalized database vectors at build time. Let $x_i$ denote the $i$th normalized vector. Then

$$
m=\frac{1}{N}\sum_{i=1}^{N}x_i.
$$

The shift $m$ averages all normalized vectors in input space. Section 5.1 uses $\mu$ for the mean of sampled reference points in encoding space. Write $y_q=q-m$ and $y_c=c-m$ for the shifted query and center.

To map the shifted center coordinates to the unsigned eight-bit range $[0,255]$, the encoder takes the smallest coordinate of $y_c$ as the node's quantization offset $o_c=\min_i(c_i-m_i)$. Subtracting this scalar from every coordinate brings the minimum to $0$. Dividing the range into $255$ equal intervals gives the step size $s_c=(\max_i(c_i-m_i)-o_c)/255$.

Signed sixteen-bit query codes can represent both positive and negative values. For a range symmetric about zero, we use $s_q=\max_i\left\lvert q_i-m_i\right\rvert/32767$, where $32767=2^{15}-1$. For nonzero steps, we round $(c_i-m_i-o_c)/s_c$ and $(q_i-m_i)/s_q$ to the nearest integers and clamp the node codes $u_i$ and query codes $h_i$ to $[0,255]$ and $[-32767,32767]$, respectively. A zero step size gives an all-zero integer code on that side.

Each node stores $o_c$ and $s_c$ alongside its integer vector $u$. At query time the encoder computes the integer vector $h$ and step size $s_q$ for each query. Decoding adds $o_c$ back to every center coordinate. With $\mathbf{1}$ denoting the $d_{\mathrm{in}}$-dimensional vector of ones, the reconstructions are

$$
\widehat{q}=m+s_q h,\qquad \widehat{c}=m+o_c\mathbf{1}+s_c u.
$$

Subtracting the shared shift $m$ from both reconstructions leaves the node-specific offset term $o_c\mathbf{1}$ in the center, giving

$$
\widehat y_q=\widehat q-m=s_qh,\quad \widehat y_c=\widehat c-m=o_c\mathbf{1}+s_cu.
$$

We define the **center dot product** $p$ as the inner product of the shifted reconstructions $\widehat y_q$ and $\widehat y_c$ of the query and node center. Using $h^T\mathbf{1}=\sum_i h_i$ gives

$$
\begin{aligned}p=\widehat y_q^{\,T}\widehat y_c&=(s_qh)^T(o_c\mathbf{1}+s_cu)\\&=s_q\left(s_c\sum_i h_i u_i+o_c\sum_i h_i\right).\end{aligned}
$$

We store each node center in full-dimensional $\mathrm{SQ8}$ format and compute the $\mathrm{Int16}$ code $h$ and its sum $\sum_i h_i$ once per query. Each expansion computes the integer dot product $\sum_i h_i u_i$ with AVX-512 VNNI and combines it with the precomputed sum, offset, and step sizes to obtain $p$.

**Squared Euclidean distance**

The exact score on the original vectors is $f_{\mathrm{exact}}(q,c)=\lVert q-c\rVert^2$. Expanding the square gives two squared norms and a term involving $q^Tc$. Here $m=\mathbf 0$, so $p=\widehat q^T\widehat c$. Navigation retains both original squared norms and approximates only $q^Tc$ by $p$, giving the node estimate

$$
f_{\mathrm{nav}}(q,c)=\lVert q\rVert^2+\lVert c\rVert^2-2p.
$$

To compute the reranking bound, we reuse $p$ and substitute the squared norms of both reconstructions. This gives the squared distance between the reconstructed vectors

$$
f_{\mathrm{rec}}(q,c)=\lVert\widehat q-\widehat c\rVert^2=\lVert\widehat q\rVert^2+\lVert\widehat c\rVert^2-2p.
$$

Only the squared norms distinguish $f_{\mathrm{nav}}$ from $f_{\mathrm{rec}}$. Section 5.4 uses $f_{\mathrm{nav}}$ to score outgoing edges. Section 4.2 takes $\sqrt{f_{\mathrm{rec}}}$ to express the distance between reconstructions in the same units as the error radii.

**Cosine distance**

For unit vectors the cosine distance is $f_{\mathrm{exact}}(q,c)=1-q^Tc$. Before encoding, we subtract the same vector $m$ from $q$ and $c$. A nonzero $m$ generally changes their inner product. Expanding gives

$$
\begin{aligned}y_q^Ty_c&=(q-m)^T(c-m)\\&=q^Tc-m^Tq-m^Tc+\lVert m\rVert^2.\end{aligned}
$$

Here $m^Tm=\lVert m\rVert^2$. Moving the three terms involving $m$ to the other side recovers the original inner product.

$$
q^Tc=y_q^Ty_c+m^Tq+m^Tc-\lVert m\rVert^2.
$$

We replace only $y_q^Ty_c$ by $p$ and subtract the resulting inner product estimate from one. This gives the navigation estimate for cosine distance

$$
f_{\mathrm{nav}}(q,c)=1-(p+m^Tq+m^Tc-\lVert m\rVert^2).
$$

We store $m^Tc$ at construction and compute $m^Tq$ once per query. Section 5.4 shows how to reuse $f_{\mathrm{nav}}$ for edge scoring under either metric.

### 4.2. Deriving a reranking bound from the same dot product

The navigation estimate $f_{\mathrm{nav}}$ can fall on either side of the exact score. To skip a candidate safely, reranking needs a lower bound $L(q,c)\le f_{\mathrm{exact}}(q,c)$. We store the center error radius $\epsilon_c$ at construction and compute the query radius $\epsilon_q$ during query encoding. Both radii are Euclidean and satisfy

$$
\epsilon_q\geq\lVert q-\widehat{q}\rVert_2,\qquad \epsilon_c\geq\lVert c-\widehat{c}\rVert_2.
$$

**Squared Euclidean distance**

The triangle inequality gives $\sqrt{f_{\mathrm{rec}}(q,c)}\le\lVert q-c\rVert_2+\epsilon_q+\epsilon_c$. Subtract the radii from the Euclidean distance between reconstructions, clamp at zero and square to obtain a lower bound on $f_{\mathrm{exact}}$.

$$
L(q,c)=\left[\max\left(0,\sqrt{f_{\mathrm{rec}}(q,c)}-\epsilon_q-\epsilon_c\right)\right]^2.
$$

**Cosine distance**

The navigation estimate in Section 4.1 replaces only $y_q^Ty_c$ in the exact score with the center dot product $p$. The constant $1$ and the correction $m^Tq+m^Tc-\lVert m\rVert^2$ cancel on subtraction. Since cosine distance subtracts the dot product from $1$, the estimate minus the exact score equals the original shifted dot product minus its reconstruction.

$$
\begin{aligned}f_{\mathrm{nav}}(q,c)-f_{\mathrm{exact}}(q,c)&=y_q^Ty_c-p\\&=y_q^Ty_c-\widehat y_q^T\widehat y_c.\end{aligned}
$$

To use the error radii $\epsilon_q$ and $\epsilon_c$, we separate the reconstruction errors of the query and the center. Replacing the query first and then the center amounts to adding and subtracting $\widehat y_q^Ty_c$ on the right. Reversing the order gives the intermediate term $y_q^T\widehat y_c$. Both orders expand the same difference.

$$
\begin{aligned}y_q^Ty_c-p&=(y_q-\widehat y_q)^Ty_c+\widehat y_q^T(y_c-\widehat y_c)\\&=y_q^T(y_c-\widehat y_c)+(y_q-\widehat y_q)^T\widehat y_c.\end{aligned}
$$

The shared shift preserves reconstruction errors, so $y_q-\widehat y_q=q-\widehat q$, for example. In the first line, Cauchy–Schwarz bounds the absolute values of the two terms by $\epsilon_q\lVert y_c\rVert$ and $\lVert\widehat y_q\rVert\epsilon_c$, respectively. By the triangle inequality their sum bounds the absolute error. Applying the same argument to the second line and taking the smaller bound gives $\lvert f_{\mathrm{nav}}-f_{\mathrm{exact}}\rvert\le E$, where

$$
E=\min\left(\epsilon_q\lVert y_c\rVert+\lVert \widehat{y}_q\rVert\epsilon_c,\;\epsilon_c\lVert y_q\rVert+\lVert \widehat{y}_c\rVert\epsilon_q\right).
$$

The estimate can overstate cosine distance by at most $E$. Subtracting $E$ gives the lower bound $L(q,c)=f_{\mathrm{nav}}(q,c)-E$. Computing $E$ uses only the available norms and error radii, so the search can form the bound without reading the original node vector for exact scoring.

The implementation reserves a rounding margin and rounds the bound downward. The bound applies to the expanded node $c$ and uses compact query and node representations with error metadata. The low-rank correction affects which nodes traversal reaches through neighbor scoring. Evaluating the bound for a given query and node requires no block coefficients.

Search computes bounds during navigation and uses them later to decide which original vectors to read. It can use a tree to select an entry \[[7][R7]\] or start from a designated node. Each expansion records the current node and its bound if eligible, then scans its outgoing codes. A bucket queue schedules subsequent expansions.

The queue groups candidates by estimated distance. An interval of distances maps to one bucket. Search takes the most recent insertion from the lowest nonempty bucket and skips nodes already visited. This avoids sorting all candidates by their individual scores. The width parameter scales the entry distance estimate to set the initial interval width. The first scan can widen the intervals to cover the observed range. Estimated scores and an expansion budget govern stopping.

Reranking then visits candidates in nondecreasing order of lower bound. Once the heap is full, it stops only when the next bound strictly exceeds the current $k$th exact score. Every remaining score is at least its bound, and the threshold cannot increase. With bounds valid for the actual scorer, complete candidate accounting and sufficient budget, this preserves the $\text{Top-}k$ scores among collected candidates. Ties do not guarantee identical IDs. Global recall still depends on navigation coverage.

### 4.3. Quantization Error and Reranking Cost

Section 4.2 uses the center dot product $p$ and the reconstruction error radii to bound the distance to the current node. Reranking can rule out a candidate only when its bound strictly exceeds the current $k$th exact score. Larger error radii loosen the bound. Even a distant candidate then requires a read of its original vector if its bound remains at or below the threshold.

For query $q$, let $C$ contain the eligible expanded nodes and let $\tau_C$ be the $k$th smallest value of $f_{\mathrm{exact}}(q,c)$ over $c\in C$. Assume $|C|\ge k$, valid bounds $L(q,c)\le f_{\mathrm{exact}}(q,c)$ and sufficient scoring budget. Visit candidates in nondecreasing order of lower bound. Before each evaluation, stop only if the heap is full and the next bound strictly exceeds the current $k$th smallest score. The number of exact evaluations is

$$
N(q)=\left|\{c\in C:L(q,c)\le\tau_C\}\right|.
$$

Search need not know $\tau_C$ in advance. Once the heap fills, its threshold stays at or above $\tau_C$. Every candidate with bound at most $\tau_C$ is therefore scored. These candidates include the $k$ smallest scores, so the threshold has reached $\tau_C$ and all remaining candidates can be skipped. The count includes ties at the threshold. Each batch prefetches at most three additional unscored vectors. Filling from neighbors when $|C|<k$ falls outside this count.

**Extra scoring under squared Euclidean distance**

Let $\rho=\sqrt{\tau_C}$ and $\epsilon=\epsilon_q+\epsilon_c$. If a candidate outside radius $\rho$ is scored, it satisfies $L(q,c)\le\tau_C=\rho^2$. Taking square roots in the bound from Section 4.2 and rearranging shows that the reconstructed distance $\sqrt{f_{\mathrm{rec}}(q,c)}$ is at most $\rho+\epsilon$. Its true distance differs from the reconstructed distance by at most $\epsilon$, so

$$
\rho<\lVert q-c\rVert_2\le\rho+2\epsilon.
$$

For example, if the $k$th distance is $10$ and $\epsilon=0.05$, the bound rules out every candidate farther than $10.1$. Reducing the center error $\epsilon_c$ narrows this interval. The savings depend on how many candidates lie near the $k$th distance.

**Extra scoring under cosine distance**

Scoring a candidate implies $f_{\mathrm{nav}}(q,c)-E\le\tau_C$, so $f_{\mathrm{nav}}(q,c)\le\tau_C+E$. The true score differs from the estimate by at most $E$. Thus a scored candidate beyond the threshold satisfies $\tau_C<f_{\mathrm{exact}}(q,c)\le\tau_C+2E$. Both intervals assume exact arithmetic. Floating-point safeguards can widen them.

**Comparison with a fixed shortlist**

Consider a query set $Q$ with $|C(q)|\ge k$ for every query. Rank the candidate set $C(q)$ for query $q$ by increasing center distance estimate, breaking ties deterministically. Let $\ell_*(q)$ be the shortest prefix that reproduces the first $k$ exhaustive scores with multiplicity. The shortest common length is $\ell_0=\max_{q\in Q}\ell_*(q)$. A query with fewer candidates scores them all. Thus the mean number of exact evaluations for fixed reranking minus that for ordered pruning is

$$
\frac{1}{|Q|}\sum_{q\in Q}\left[\min\left\{|C(q)|,\ell_0\right\}-N(q)\right].
$$

A positive difference measures the mean number of exact evaluations saved by ordered pruning. Even a single query that needs a long prefix sets the fixed length for the entire group. Ordered pruning adapts the count to each query. This comparison is retrospective. At deployment, only calibration queries are available to choose the length. Timing determines whether the savings cover the cost of ordering by lower bound.

## 5. Affine Centers and Gaussian Neighbor Coding

### 5.1. Choosing a coding center for each node

Section 4 explains how to decide which expanded nodes to rerank. When expanding node $c$, the search also estimates the distance from the query $q$ to each outgoing neighbor $x$ to guide subsequent expansions. To support these estimates, we derive a coding center from the node vector $c$ at build time and encode each neighbor’s residual relative to that center. We start by computing a reference point $c_0$ that depends on the distance metric.

**Squared Euclidean distance**

We decode the node’s $\mathrm{SQ8}$ representation to obtain $\widehat c$ and apply the transform $F$ defined in Section 3.1. This gives the coding reference point $c_0=F(\widehat c)$.

**Cosine distance**

We transform the normalized original vector $c$ directly, giving $c_0=F(c)$.

During training, the encoder samples nodes from the database, averages $\widehat c$ or $c$ according to the metric and applies $F$ to this average. The resulting global mean vector $\mu$ is shared by all nodes. By linearity of $F$, this is equivalent to averaging the sampled nodes’ reference points $c_0$.

The encoder first moves $c_0$ toward $\mu$ to obtain an affine center $a_0$. All nodes share the shift fraction $\lambda$.

$$
a_0=(1-\lambda)c_0+\lambda\mu.
$$

To fit $\lambda$, we first draw training samples from local graph neighborhoods and then use them to compare different shift fractions. Let $c_i$ denote the coding reference point of the $i$th sampled node. For this node, the builder selects up to $32$ neighbors to form $X_i$ and samples up to $8$ distinct database vectors two hops away to form a set of proxy queries $V_i$. If no suitable two-hop samples exist, it sets $V_i=X_i$.

Let $s\in[0,1]$ be the fraction of the way from the reference point $c_i$ to the global mean $\mu$. The **candidate coding center** for sampled node $i$ is $a_i(s)=(1-s)c_i+s\mu$. At $s=0$ the center stays at $c_i$. At $s=1$ it coincides with $\mu$.

To compare shift fractions, we form a triangle with vertices at the candidate coding center $a_i(s)$, a neighbor $x\in X_i$ and a proxy query $v\in V_i$. Let $A_i(x,v;s)$ denote its area. We average squared areas within each nonempty neighborhood and sum these averages. This gives each neighborhood equal weight regardless of its number of pairs. The objective is

$$
J(s)=\sum_{i:X_i\ne\varnothing}\frac{\sum_{x\in X_i}\sum_{v\in V_i} A_i(x,v;s)^2}{\lvert X_i\rvert\,\lvert V_i\rvert}.
$$

**Solving for the shift fraction.** We seek a single fraction $s_*$ that minimizes $J(s)$ across all sampled nodes. Consider the contribution of one neighbor and one proxy query.

For $x\ne v$, take the segment from $x$ to $v$ as the base. Let $h_{\perp}$ and $\Delta_{\perp}$ be the projections of $c_i-x$ and $\mu-c_i$, respectively, onto the subspace perpendicular to the base. Both depend on the current pair $(x,v)$. As the center moves from $c_i$ to $a_i(s)$, the height becomes $\lVert h_{\perp}+s \Delta_{\perp}\rVert$. Squaring half the product of the base length and height gives

$$
4A_i(x,v;s)^2=\lVert v-x\rVert^2\left(\lVert h_{\perp}\rVert^2+2s\,h_{\perp}^T \Delta_{\perp}+s^2\lVert \Delta_{\perp}\rVert^2\right).
$$

Pairs with $x=v$ always contribute zero. After dividing by $4$, we average the coefficients of each power of $s$ within each neighborhood and sum the averages across neighborhoods, just as in $J(s)$. This gives

$$
J(s)=\kappa_2s^2+\kappa_1s+\kappa_0,\qquad \kappa_2\geq 0.
$$

Here $\kappa_0=J(0)$, $\kappa_1$ is the initial slope and $\kappa_2$ is a weighted sum of nonnegative products of squared norms. The builder needs only $\kappa_1$ and $\kappa_2$ to find the optimal fraction.

For $\kappa_2>0$, solving $J'(s)=2\kappa_2s+\kappa_1=0$ gives the unconstrained minimizer $-\kappa_1/(2\kappa_2)$. If it lies outside $[0,1]$, the closest endpoint minimizes the objective on that interval. Thus

$$
s_*=\min\left\{1,\max\left\{0,-\frac{\kappa_1}{2\kappa_2}\right\}\right\}.
$$

If $\kappa_2=0$, every nonzero base has $\Delta_{\perp}=0$, so $\kappa_1=0$ and the objective is constant. Every fraction then minimizes the objective. We choose $s_*=0$ to retain the node reference. The implementation sets the shift to zero when the computed quadratic coefficient is nonpositive. Near degeneracy, floating-point rounding can affect this test.

Finally, the builder scales the fitted fraction by a preset weight $\omega\in[0,1]$ to obtain the mixing coefficient $\lambda=\omega s_*$. We use $\omega=1$, so $\lambda=s_*$. This geometric objective guides center selection. We measure navigation by recall and throughput.

In Global + Gaussian, every adjacency block $B$ of a node uses $a_B=a_0$. The mean vector $\mu$ and scalar $\lambda$ are shared across the index. Different node reference points $c_0$ can therefore yield different coding centers even with the same parameters. The builder encodes outgoing edges relative to $a_0$ without storing any block offsets.

### 5.2. Gaussian block quantization and radial calibration

Given the block center $a_B$, the encoder represents each neighbor $x$ by $t=x-a_B$ and partitions it into $b$-dimensional subvectors $t^{(j)}$. We zero-pad a partial last block for codeword selection. All coordinate blocks share a $\mathrm{Gaussian}$ codebook of $16$ codewords $w_0,\ldots,w_{15}$ in $b$ dimensions.

To learn the shared codebook, the builder independently draws a training set and a validation set from the $b$-dimensional standard normal distribution. Let $N_{\mathrm{sample}}$ denote the number of vectors in each set. The $16$ codewords form $8$ antipodal pairs. Starting from several initializations, the builder runs $\mathrm{Lloyd}$’s algorithm on the training set and retains the codebook that minimizes the sum of squared distances from validation vectors to their nearest codewords.

In our experiments, we set $N_{\mathrm{sample}}=65{,}536$ and used a fixed random seed to generate $3$ initializations, with $48$ iterations per run. These synthetic vectors serve only to train and validate the codebook. The samples used to fit $\lambda$ in Section 5.1 come from local graph neighborhoods.

Residuals vary in magnitude across neighbors. To adapt the shared codebook to each residual, the encoder uses the root mean square of its coordinates, $\alpha=\lVert t\rVert/\sqrt{d_{\mathrm{enc}}}$, as the initial scale for all its blocks. For block $j$, the encoder compares $t^{(j)}$ with the $16$ scaled codewords $\alpha w_i$ and stores the index of the nearest one in the $4$-bit label $\ell_j$.

$$
\ell_j\in\underset{0\le i<16}{\arg\min}\ \lVert t^{(j)}-\alpha w_i\rVert^2.
$$

We use $\alpha$ only to select labels. We concatenate the selected unscaled codewords and keep the first $d_{\mathrm{enc}}$ coordinates as $w$. Radial calibration rescales $w$ by $\beta$ so that the projection of $\beta w$ onto the line spanned by $t$ equals $t$. Write $e_x=\beta w-t$ for the residual reconstruction error of neighbor $x$. For $t^Tw>0$, requiring $e_x$ to be orthogonal to $t$ gives

$$
t^T(\beta w-t)=0\ \Longrightarrow\ \beta\,t^Tw=\lVert t\rVert^2\quad\Longrightarrow\quad \beta=\frac{\lVert t\rVert^2}{t^Tw}.
$$

Let $\theta_x$ be the angle between $t$ and $w$. Since $\beta>0$, scaling preserves this angle. In the decomposition $\beta w=t+e_x$, the ratio of the perpendicular component to the parallel component in magnitude is $\tan\theta_x$. Thus

$$
\lVert e_x\rVert=\lVert t\rVert\tan\theta_x.
$$

For $t=\mathbf 0$ we set $\beta=0$, giving $e_x=\mathbf 0$ without defining an angle. Encoding fails if $t\ne\mathbf 0$ and $t^Tw\leq0$.

At a fixed angle, the error norm is proportional to the residual length. After moving the center, we must check both residual length and the angle to the selected codeword vector. We next examine how a shared displacement within a block can shorten residuals.

### 5.3. Optional low-rank correction for adjacency blocks

Global encodes all outgoing edges of a node relative to one affine center $a_0$. A block of consecutive neighbors can have a mean that differs from $a_0$. Let $\overline{x}_B=|B|^{-1}\sum_{x\in B}x$ be the mean of block $B$ in encoding coordinates. Each residual decomposes as

$$
x-a_0=(x-\overline{x}_B)+(\overline{x}_B-a_0).
$$

The first term is the deviation of a neighbor from the block mean. The second is an offset shared by all neighbors in the block. This offset can be nonzero even if a node has only one block.

To reduce this shared offset, LowRank adjusts the coding center of each block while keeping the fitted $\mu$ and $\lambda$, graph topology and block membership fixed. Let $\delta_B$ denote the displacement of the block mean from $a_0$. Projecting it onto the shared orthonormal basis $U\in\mathbb{R}^{d_{\mathrm{enc}}\times r}$ gives the coefficient vector $z_B$.

$$
\delta_B=\overline{x}_B-a_0,\qquad z_B=U^T\delta_B.
$$

The builder scales $z_B$, stores the coefficients in $\mathrm{FP16}$ and restores their scale on decoding to obtain $\widetilde z_B$. Mapping the decoded displacement back into encoding coordinates gives the block center

$$
a_B=a_0+U\widetilde z_B.
$$

The builder encodes neighbors around this center. Search uses the same decoded coefficients for the correction. All nodes share one $d_{\mathrm{enc}}\times r$ basis matrix $U$. In the layout of Section 3.2, the scale and coefficients occupy $20$ bytes per block at $r=8$. Including the $12$ reserved bytes, the cost averages one byte per neighbor in a full block. Switching variants preserves the graph topology but requires re-encoding the edges relative to the new centers.

![Figure 3.](figures-zh/core_lowrank.png)

*Figure 3. In this two-dimensional example with $r=1$, $c_0=(0,0)$, $\mu=(2,0)$, and $\lambda=0.5$ give $a_0=(1,0)$. The four gray neighbors have mean $(3,3)$. Projecting the mean displacement onto the column $U=(0,1)^{\mathsf{T}}$ gives the single coefficient $z=3$. The center moves to $a_B=(1,3)$, leaving a mean displacement of $(2,0)$. In this example, the mean squared residual norm falls from $15$ to $6$. The low-rank configuration used in the experiments has $r=8$.*

**Residual energy removed by low-rank correction**

Let $\mathcal E_B(a)$ denote the mean squared residual norm around center $a$. Splitting each neighbor into the block mean and a deviation from it cancels the cross term on summation, giving

$$
\mathcal E_B(a)=\frac{1}{|B|}\sum_{x\in B}\lVert x-a\rVert^2=\mathcal E_B(\overline x_B)+\lVert\overline x_B-a\rVert^2.
$$

The first term measures how widely the neighbors spread around their own mean. Moving the coding center leaves this term unchanged. The second term measures the squared offset of the mean from the coding center. In Figure 3, the first term stays at $2$ while the second falls from $13$ to $4$, reducing the mean squared residual norm from $15$ to $6$.

Let $\delta_B^\perp$ be the component of $\delta_B$ orthogonal to the columns of $U$, and let $e_B=\widetilde z_B-z_B$ be the error from storing the coefficients. The displacements of the block mean before and after correction are

$$
\delta_B=Uz_B+\delta_B^\perp,\qquad \overline x_B-a_B=\delta_B^\perp-Ue_B.
$$

The unchanged perpendicular component cancels when we subtract the squared norms. Since $U^TU=I_r$ with $I_r$ the identity, $\lVert Uz_B\rVert=\lVert z_B\rVert$ and $\lVert Ue_B\rVert=\lVert e_B\rVert$. Ignoring rounding in the basis and center arithmetic gives

$$
\mathcal E_B(a_0)-\mathcal E_B(a_B)=\lVert U^T\delta_B\rVert^2-\lVert e_B\rVert^2.
$$

The squared projection measures the residual energy recoverable by shifting the center. Coefficient rounding reduces this gain. If the block mean is close to the affine center or the displacement is nearly orthogonal to the subspace, little energy can be recovered. The identity holds before codeword selection. Quantization and lookup errors can still reverse nearly tied neighbors.

To learn the shared basis, the builder reuses the set $X_i$ of up to $32$ neighbors selected for each sampled node in Section 5.1. This training set can differ from the adjacency blocks used for encoding. Let $n_s$ be the number of training sets and $\delta_j$ the displacement of the mean of set $j$ from its node’s affine center. Averaging their outer products gives the uncentered second moment $S$.

$$
S=\frac{1}{n_s}\sum_{j=1}^{n_s}\delta_j\delta_j^T.
$$

Before rounding, a unit direction $u$ captures mean projected energy $\frac{1}{n_s}\sum_j(u^T\delta_j)^2=u^TSu$. Taking the leading $r$ orthonormal eigenvectors of $S$ as columns of $U$ maximizes total projected energy subject to $U^TU=I_r$. Equivalently, this minimizes the mean squared projection error.

Each adjacency block uses $r$ coefficients to express its center displacement along the shared directions. On the $\mathrm{GIST}$ dataset, for example, the input vectors have $960$ dimensions. After zero-padding and a single-view transform, the encoding center has $1024$ dimensions. With $r=8$, each adjacency block stores just $8$ correction coefficients. The linear combination of the shared basis vectors with these coefficients gives a $1024$-dimensional center correction.

Training weights sampled displacements equally. It does not model query access frequencies or gaps between neighbor distances. We therefore test ordering on nodes visited during search.

### 5.4. Multiple adjacency blocks share one center dot product

LowRank adjusts the coding center separately for each adjacency block of a node. Scoring every center separately would require a full dot product per block. We first isolate the term shared by all outgoing edges, then derive the block and edge contributions.

**A common form for both metrics**

Section 4 estimates the distance to the expanded node with $f_{\mathrm{nav}}(q,c)$. To see how this estimate contributes to neighbor scores, let $D(q,a)$ score any vector $a$ in the encoding space against the query. Expanding squared Euclidean distance gives a term $-2q^Ta$, while cosine scoring gives $-q^Ta$. We denote the magnitude of this coefficient by $\gamma$.

$$
D(q,a)=\begin{cases}\lVert q\rVert^2+\lVert a\rVert^2-2q^Ta &\quad \gamma=2,\\ 1-q^Ta &\quad \gamma=1.\end{cases}
$$

For unit vectors $q$ and $a$, $1-q^Ta$ is the cosine distance. For a coding center off the unit sphere, this expression serves only as an intermediate score.

**Once per node**

Section 5.1 assigns node $c$ the affine center $a_0=(1-\lambda)c_0+\lambda\mu$. Linearity of the dot product gives

$$
q^Ta_0=(1-\lambda)q^Tc_0+\lambda q^T\mu.
$$

The same weighted sum of $D(q,c_0)$ and $D(q,\mu)$ therefore contains every query-dependent term of $D(q,a_0)$. For fixed $q$ and node $c$, this sum is independent of the block $B$ and the neighbor $x$. We denote this shared node term by $H_c$.

$$
H_c=(1-\lambda)D(q,c_0)+\lambda D(q,\mu).
$$

For cosine scoring, $D(q,a_0)=H_c$. Squared Euclidean distance also contains the squared center norm. Since $\lVert a_0\rVert^2$ generally differs from the weighted sum of the endpoint norms squared, we must account for the difference.

We compute $D(q,\mu)$ once per query. At each expansion we reuse the center dot product $p$ from Section 4.1 to estimate $D(q,c_0)$. For **cosine distance**, we use $f_{\mathrm{nav}}(q,c)$. For **squared Euclidean distance**, $c_0=F(\widehat c)$ and $F$ preserves norms. We thus use $f_{\mathrm{nav}}(q,c)+\lVert\widehat c\rVert^2-\lVert c\rVert^2$ to replace only the squared norm of the center. The query retains its original squared norm, whereas $f_{\mathrm{rec}}$ uses both reconstructed norms. Substituting the estimated score gives the shared term $\widetilde H_c$ used by the scan. For a given query, all edges leaving $c$ share the same estimation error $\eta_c=\widetilde H_c-H_c$.

**Per-block correction**

Moving the coding center from $a_0$ to $a_B$ changes its inner product with the query by $g_B=q^T(a_B-a_0)$. Global uses $a_B=a_0$, so $g_B=0$. For LowRank, substituting $a_B-a_0=U\widetilde z_B$ gives

$$
g_B=q^TU\widetilde z_B=(U^Tq)^T\widetilde z_B.
$$

The shared basis $U$ lets us compute $U^Tq$ once per query. All blocks of the node share the center dot product $p$. Each block adds one $r$-dimensional dot product $g_B$. For instance, two blocks of the same node share $\widetilde H_c$ and $U^Tq$. Each reads its own coefficient vector $\widetilde z_B$ to compute $g_B$.

For **squared Euclidean distance**, $H_c$ contains a weighted sum of endpoint norms squared. The block score needs $\lVert a_B\rVert^2$ instead. At construction we compute the difference

$$
K_B=\lVert a_B\rVert^2-(1-\lambda)\lVert c_0\rVert^2-\lambda\lVert\mu\rVert^2.
$$

The dot product changes by $g_B$, so the cross term changes by $-2g_B$. Adding the norm correction gives $D(q,a_B)=H_c-2g_B+K_B$. **Cosine scoring** has no norm term, so $D(q,a_B)=H_c-g_B$.

**Per-edge scoring**

Write $x=a_B+t$. Expanding $\lVert(q-a_B)-t\rVert^2$ gives the cross term $-2(q-a_B)^Tt$. For cosine scoring, split the residual term $-q^Tt$ into $-(q-a_B)^Tt-a_B^Tt$ to expose the same interaction.

$$
D(q,x)=D(q,a_B)-\gamma(q-a_B)^Tt+\begin{cases}\lVert t\rVert^2 &\quad \gamma=2,\\ -a_B^Tt &\quad \gamma=1.\end{cases}
$$

Substitute $\beta w$ from Section 5.2 for $t$ only in the interaction, retaining the original $t$ elsewhere. Expanding separates the work at query time from the work at construction.

$$
-\gamma(q-a_B)^T(\beta w)=-\gamma\beta q^Tw+\gamma\beta a_B^Tw.
$$

Only the first term on the right depends on the query. Combining the second with the other edge constants in $A_{B,x}$ and estimating $H_c$ by $\widetilde H_c$ gives

$$
\widetilde D(q,x)=\widetilde H_c-\gamma g_B+A_{B,x}-\gamma\beta\,q^Tw.
$$

Collecting the constants for each metric gives

$$
A_{B,x}=\begin{cases}K_B+\lVert t\rVert^2+2\beta a_B^Tw &\quad \gamma=2,\\ \beta a_B^Tw-a_B^Tt &\quad \gamma=1.\end{cases}
$$

The builder stores $A_{B,x}$ and $-\gamma\beta$ for each edge. To avoid a dense dot product $q^Tw$ per edge, each query tabulates the inner product of each coordinate block $q^{(j)}$ with every codeword. Padding a partial query block with zeros excludes the extra coordinates from the dot product. Entry $i$ in table $j$ is

$$
T_j[i]=(q^{(j)})^Tw_i.
$$

When scanning an edge, label $\ell_j$ selects codeword $w_{\ell_j}$. Summing the block contributions in exact arithmetic gives

$$
q^Tw=\sum_j(q^{(j)})^Tw_{\ell_j}=\sum_j T_j[\ell_j].
$$

The query builds the tables once for all nodes. Each label selects one entry, and the scan accumulates the entries to approximate $q^Tw$. We first analyze neighbor order with exact lookups, then account for numerical error.

### 5.5. Edge code length affects neighbor ordering and node expansion

Consider two neighbors $x$ and $y$ of the current node $c$, at true distances $10$ and $11$ from the query. The closer neighbor is $x$. Overestimating both distances by $2$ gives $12$ and $13$, preserving their order. Overestimating $x$ by $0.6$ and underestimating $y$ by $0.6$ gives $10.6$ and $10.4$. Both estimates are now more accurate, yet they rank $y$ first.

**The difference between errors determines the order**

Let $r_x$ be the estimated score minus the true score. The estimated gap is $\widetilde D(q,y)-\widetilde D(q,x)=D(q,y)-D(q,x)-(r_x-r_y)$. Positive values denote overestimates. Neighbor $y$ moves ahead of $x$ precisely when $r_x-r_y$ exceeds the true score gap between $y$ and $x$. In the second example the difference is $1.2$, larger than the gap of $1$. Equality gives a tie.

**The error shared by outgoing edges cancels**

For example, increasing the number of coordinates per four-bit label from $4$ to $8$ halves the label payload per edge. Changing the codewords affects ordering through the difference in score errors. To isolate this effect, assume exact lookup sums and block corrections. The score in Section 5.4 has two sources of error. The center term contributes $\eta_c$ to every outgoing edge. Each edge also contributes an error from reconstructing its residual, $e_x=\beta w-t$. Subtracting the true score from the estimate gives

$$
r_x=\widetilde D(q,x)-D(q,x)=\eta_c-\gamma(q-a_B)^Te_x.
$$

Since $t=x-a_B$, we have $q-a_B=q-x+t$. Radial calibration in Section 5.2 gives $t^Te_x=0$, eliminating the term along the residual and leaving

$$
r_x=\eta_c-\gamma(q-x)^Te_x.
$$

For two edges from the same node, $r_x$ and $r_y$ contain the same $\eta_c$. It cancels when we subtract the scores, just as the common shift of $2$ did in the example. Candidates from different parents need not share this error.

With only separate error bounds available, consider the worst case for the true order. The closer neighbor $x$ is overestimated and the farther neighbor $y$ underestimated. Cauchy–Schwarz bounds the magnitude of the edge-specific error for $x$ by $u_x=\gamma\lVert q-x\rVert\lVert e_x\rVert$. Define $u_y$ analogously. The estimated scores still rank $x$ ahead of $y$ whenever

$$
D(q,y)-D(q,x)>u_x+u_y.
$$

If lookup and rounding errors on edge $i$ have magnitude at most $\xi_i$, add $\xi_x+\xi_y$ to the right-hand side. If the condition fails, the bounds alone leave the order undetermined.

**Neighbor order and the next expansion**

The inequality compares the estimated scores of two neighbors of the current node. The queue in Section 4.2 groups candidates by distance interval. For example, suppose one bucket covers $[10,11)$. It holds both $x$ at $10.6$ and $y$ at $10.4$. If $y$ enters first and $x$ second, the queue takes $x$ before $y$ even though $y$ has the smaller estimate. If a lower bucket is occupied, search checks it first. A reversal between the two estimates need not change the next expansion.

**Further cancellation within a block**

The preceding bound adds two error magnitudes. When $x$ and $y$ share the same block center $a_B$, subtracting the first equation of this section for the two edges gives

$$
r_x-r_y=-\gamma(q-a_B)^T(e_x-e_y).
$$

Only the difference between the reconstruction errors matters here. If $e_x=e_y$, the estimated score gap equals the true gap regardless of the magnitudes of the two errors. More generally, a true gap above $\gamma\lVert q-a_B\rVert\lVert e_x-e_y\rVert$ preserves order. This simplification requires a shared coding center.

**From two neighbors to a block**

We compute $r_x$ directly from scan output to include lookup and rounding errors. For each pair, $r_x-r_y$ measures how much the estimated score difference deviates from the true one. Let $m_B=|B|\ge 2$ and let $\bar r_B$ be the mean score error in the block. The sum over unordered pairs is half the sum over ordered pairs. Expanding gives $m_B\sum_{x\in B}r_x^2-(\sum_{x\in B}r_x)^2$. Substituting $\sum_{x\in B}r_x=m_B\bar r_B$ gives

$$
\sum_{\{x,y\}\subset B}(r_x-r_y)^2
=m_B\sum_{x\in B}(r_x-\bar r_B)^2.
$$

The left side compares every pair. The right side measures how far each error lies from the block mean. For a block of $32$ neighbors, we need only $32$ error values to account for all $496$ pairs. Section 7.21 also measures reversals directly, since a given difference in errors matters most for close neighbors.

**Cost of choosing the wrong neighbor**

Let $x_*$ minimize the true score and $\hat x$ minimize the estimated score. When they differ, the estimated order gives $D(q,\hat x)+r_{\hat x}\le D(q,x_*)+r_{x_*}$. Rearranging bounds the increase in true score by $r_{x_*}-r_{\hat x}$. Subtracting $\bar r_B$ from both errors leaves their difference unchanged. Apply $(a-b)^2\le 2(a^2+b^2)$ to these centered errors and extend the sum of squares to the block.

$$
0\le D(q,\hat x)-D(q,x_*)\le r_{x_*}-r_{\hat x}
\le \sqrt{2\sum_{x\in B}(r_x-\bar r_B)^2}.
$$

If the gap between the two smallest true scores exceeds the rightmost bound, the estimated minimum selects the true best neighbor. This guarantee applies within one block before visited filtering and competition with other queued candidates.

## 6. Experimental Design

When several paths reach the same region, a different first choice need not change final recall. We therefore measure local ordering, end-to-end recall and throughput, and the space needed by each index.

**Encodings and controls.** Global + Gaussian is the default design ($r=0$). LowRank + Gaussian adds rank-$8$ block corrections to the same affine centers. We abbreviate these variants as Global and LowRank. Codebook, coordinate-block width, maximum degree and correction rank are separate choices. In the tables, “affine” and “rank 0” both indicate that block displacements are disabled. We identify other codebooks explicitly.

**Research tools.** OpenAI Codex assisted with deriving comparisons, selecting controls and grids, writing and executing benchmark drivers and local code variants, processing query splits, implementing the system adapters, validating outputs and timing logs, resampling queries, computing summary statistics, generating figures and drafting the manuscript. Reported measurements come from local executable runs. Score checks, per-pass timings and selection rules are recorded separately. The retrospective Global versus local RaBitQ comparisons in Sections 7.20 and 7.22 reuse the recorded timings and query-level results.

### 6.1. Data and metrics

Query measurements ran on one Intel Xeon Platinum 8369B with a single thread pinned to logical CPU $0$. Database vectors use $\mathrm{FP32}$. $\mathrm{SIFT}$, $\mathrm{GIST}$ and $\mathrm{GloVe}$ use data from $\text{ANN-Benchmarks}$ \[[12][R12]\]. We use a subset of $100{,}000$ public $\mathrm{DBpedia}$ entity embeddings \[[16][R16]\]. The local million-vector $\mathrm{Cohere}$ archive lacks the upstream corpus version and sampling seed.

| **Dataset** | **Vectors** | **$d_{\mathrm{in}}$** | **$d_{\mathrm{enc}}$** | **Metric** | **Ref. $b$** | **Local / degree queries** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{SIFT}$** | **$\boldsymbol{1{,}000{,}000}$** | **$\boldsymbol{128}$** | **$\boldsymbol{128}$** | **Euclidean** | **$\boldsymbol{2}$** | **— / 10,000** |
| **$\mathbf{GIST}$** | **$\boldsymbol{1{,}000{,}000}$** | **$\boldsymbol{960}$** | **$\boldsymbol{1{,}024}$** | **Euclidean** | **$\boldsymbol{8}$** | **$\boldsymbol{1{,}000\,/\,1{,}000}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{1{,}183{,}514}$** | **$\boldsymbol{100}$** | **$\boldsymbol{128}$** | **Cosine** | **$\boldsymbol{2}$** | **$\boldsymbol{1{,}000\,/\,10{,}000}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{1{,}000{,}000}$** | **$\boldsymbol{768}$** | **$\boldsymbol{768}$** | **Cosine** | **$\boldsymbol{8}$** | **1,000 / —** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{100{,}000}$** | **$\boldsymbol{1{,}536}$** | **$\boldsymbol{2{,}048}$** | **Cosine** | **$\boldsymbol{8}$** | **1,000 / —** |

*Table 1. Query counts for local re-encoding and the degree sweep. A dash marks an omitted experiment. The joint ablation uses $10{,}000$ queries each on $\mathrm{SIFT}$ and $\mathrm{GloVe}$ and $1{,}000$ each on the remaining three datasets.*

Euclidean tasks use squared distances inside the index. Evaluation uses Euclidean distances in the units of the ground truth. Cosine tasks use $1-q^Tx$ on normalized vectors.

For each query, the evaluator checks that the returned $\mathrm{IDs}$ are in range and distinct, then independently recomputes distances from the original vectors using the dataset metric. Let $n_q$ be the number of queries, $d_{ij}$ the recomputed distance from query $i$ to its $j$th result, and $\tau_i$ the distance to its $k$th ground-truth neighbor. A result counts as a hit if $d_{ij}\leq\tau_i+0.001$. The indicator $\mathbf{1}[\cdot]$ in the formula below equals $1$ when its condition holds and $0$ otherwise.

$$
\mathrm{Recall}{@}k=\frac{1}{n_q k}\sum_{i=1}^{n_q}\sum_{j=1}^{k}\mathbf{1}\left[d_{ij}\leq\tau_i+0.001\right].
$$

We call this metric **distance-tolerance recall** and use “recall” for short. **Strict $\mathrm{ID}$ recall** divides the intersection size of the returned and ground-truth $\text{Top-}k$ $\mathrm{ID}$ sets by $k$ and averages across queries. The recall floor selects eligible settings. Actual recall is the measured value and can exceed the floor, for example at the $95\%$ setting.

### 6.2. Controls and timing

To separate coding error from path selection, we first score the same neighbors with each code and then let each search choose its own route.

**Re-encoding fixed neighborhoods.** For each of the four local experiments we use the first $1{,}000$ queries at the $95\%$ recall setting of the original $\mathrm{N64}$ index. If a query expands $n$ nodes, we select the node at zero-based position $\lfloor n/2\rfloor$ and retain all $64$ outgoing edges in their original order. On the two full blocks we compare affine centers and rank-$8$ corrections at $b\in\{2,4,8\}$. Each $b$ has one shared $\mathrm{Gaussian}$ codebook. The arms differ only in the correction and the resulting edge encodings. Rotations, mixing coefficients and queries remain fixed.

We recompute every edge distance from original coordinates and report mean squared residual norm, root mean squared distance error ($\mathrm{RMSE}$) and local first-choice accuracy. A choice is correct if the neighbor with the lowest estimate attains the smallest true distance in the neighborhood, allowing ties. Each dataset contributes $64{,}000$ query–edge pairs. Different queries can visit the same node. This experiment measures local choices on existing paths. It does not measure recall under a new traversal.

**Full graph with fixed topology.** We encode all blocks of one $\mathrm{GIST}$ graph with either affine or corrected centers, keeping $b=8$ and $M=64$. Both versions use the same grid of $38$ query configurations. We select the fastest measured setting meeting each recall floor separately. Native single-query timing includes preparation, traversal, reranking and result copying. Each of three repeats consists of one warmup and five timed passes. Throughput is the median of the three best passes.

**Joint ablation of center correction and dot product reuse.** For each dataset we encoded a fixed $\mathrm{N64}$ graph with affine centers ($r=0$) and corrected centers ($r=8$). We checked original vectors, compact center codes and ordered outgoing lists node by node, together with the router, mean, mixing coefficient and codebook. Each index either reuses the center dot product or recomputes it from the same compact representation for the bound. All four combinations use ordered lower-bound pruning.

We froze three search settings per dataset, previously selected on the rank-$8$ index for $90\%$, $95\%$ and $99\%$ recall floors. Both encodings use these settings without retuning. Three fresh processes loaded each index sequentially. Each process interleaved the two dot product policies for one warm-up and five timed passes each. The second repetition reversed both index order and policy order. We sampled resident set size ($\mathrm{RSS}$) once per process after all queries and report the median across loads.

**Degree comparison.** We build separate $\mathrm{N32}$ and $\mathrm{N64}$ indexes on $\mathrm{SIFT}$, $\mathrm{GIST}$ and $\mathrm{GloVe}$ with the same encoding parameters. The $\text{ANN-Benchmarks}$ batch entry point takes $32$ queries at a time. Timing includes the API call and result array creation. Three separate processes each run one warmup and five timed passes, using the aggregation of the full-graph comparison. We compare throughput only within a protocol. Building, loading, validation and file I/O are outside the timers.

### 6.3. Separating navigation from verification

Holding navigation fixed lets us vary only the reranking policy. Does it matter when we compute the bounds? How often does a fixed shortlist reproduce the scores from exhaustive reranking?

For each native comparison below we time the search from query initialization to copying the results. We normalize cosine queries beforehand and validate returned IDs and distances separately. With three fresh loads we warm up on the entire query split and time five passes per setting per load. The reported queries per second (QPS) are the median of the three fastest-pass rates, one per load. We use the first $1000$ SIFT queries and all $1000$ queries for each of GIST, Cohere and DBpedia unless a separate split is specified. These queries were previously used for configuration selection. We report the settings even when achieved recall falls short. We use separate campaigns for different controls and compare within each campaign.

**Calibrating a fixed shortlist.** For a separate test of shortlist calibration we use ten million $128$-dimensional BIGANN vectors \[[18][R18]\] with Euclidean distance and $100{,}000$ DBpedia vectors with cosine distance. Each dataset uses disjoint calibration and evaluation splits of $500$ queries each, reused across three independent builds. We compute global truth by exhaustive search. We freeze one margin per condition on calibration data for $k=10$ and use a single preset margin per dataset at $k=50,100$. For each condition the fixed policy uses the shortest center-ranked prefix matching every calibration score list on all three graphs. Full scoring and fixed prefixes skip bounds. Four methods rotate over four repetitions at $k=10$, including PANORAMA subset search. At larger $k$ the three remaining methods rotate three times. Each repetition uses warmup and best of five. We take the median paired log throughput ratio per graph and exponentiate the mean across graphs.

### 6.4. Choosing an index before timing it

The preceding controls vary the query policy on a given index. If a deployment can keep only one index, it must choose a degree and code length before seeing the evaluation results. A truncated graph can underestimate what a builder can achieve with fewer edges. We therefore rebuild both degrees from scratch. For each of SIFT, GIST and GloVe we sample distinct training vectors, put $100{,}000$ in the index and reserve $10{,}000$ for queries. This experiment studies fresh draws from the training corpus. The official query sets enter only the other experiments. We compute global ground truth by exhaustive search.

We use one Vamana pass with a construction list of 128 and 8192 routing anchors. Search expands at most 512 nodes. For each of three seeds we build one degree-32 graph and one degree-64 graph per dataset. The primary comparison allocates equal label bytes to 32 long codes or 64 short codes. Short codes use $b=4$ on SIFT and GloVe and $b=8$ on GIST. Long codes halve $b$. Both use rank eight. Re-encoding the degree-32 graph with short codes isolates label width. Re-encoding the degree-64 graph with affine centers isolates correction. All four layouts use a single view and a Gaussian codebook. We keep only complete index files that fit a prescribed cap, including original vectors, adjacency, routing and padding. The two caps are $230$ and $280$ MiB for SIFT and GloVe and $930$ and $1024$ MiB for GIST.

We rank the $n_{\mathrm{cfg}}=72$ combinations of four layouts and $18$ margins by their fastest of three timed passes on $256$ queries after warmup. We evaluate recall on a separate uniform sample of $n_{\mathrm{val}}=2048$ queries drawn without replacement from the remaining $9744$. For each recall floor $a$ we select the fastest eligible combination that fits, leaving the decision open if none qualifies. The empirical rule accepts a sample mean of at least $a$. A second rule adds $0.003$ to this threshold. Both can select a configuration whose sample recall happens to be high.

**Accounting for selection.** Trying more configurations increases the chance that sampling noise alone makes one appear to meet the recall floor. We apply simultaneous testing and bounded-mean betting \[[19][R19], [20][R20]\]. For a fixed setting let $R_i$ be the fraction of ten returned distances satisfying the recall criterion on audit query $i$. We divide a total false admission budget of $0.05$ equally among the $n_{\mathrm{cfg}}$ settings. With fixed weight $0.98$ on each relative deviation from the floor $a$, each query contributes a positive factor $1+0.98(R_i-a)/a$. Queries with $R_i>a$ increase the product and those with $R_i<a$ decrease it. The third rule accepts when the product reaches $n_{\mathrm{cfg}}/0.05$. Taking logarithms gives

$$
\sum_{i=1}^{n_{\mathrm{val}}}\log\left(1+0.98\,\frac{R_i-a}{a}\right)\geq\log(n_{\mathrm{cfg}}/0.05).
$$

If the population mean is at most $a$, the positive factors inside the logarithm average at most one over the population. The expected product over a uniform sample equals the mean product over all size-$n_{\mathrm{val}}$ subsets. By Maclaurin's inequality this is at most the population mean of the factors raised to $n_{\mathrm{val}}$, hence at most one. Markov's inequality bounds the false admission probability by $0.05/n_{\mathrm{cfg}}$. A union bound covers all settings and both caps for one dataset, seed and floor. This applies to the finite pool with fixed query outcomes. It gives no joint guarantee across experiments or under a change of workload.

We freeze decisions before timing the next $1024$ queries on CPU 0. Three fresh loads rotate layout order. Each load uses one warmup and five timed passes, with aggregation as in Section 6.3. We subsequently evaluate the remaining $6672$ queries to determine the exact mean on the finite pool. This census includes the audit sample. We report the disjoint timing split separately. The three seeds share queries and measure sensitivity to graph construction.

**Transfer and a follow-up at similar recall.** After inspecting the speed screen, we added a transfer check on all $10{,}000$, $1000$ and $10{,}000$ official SIFT, GIST and GloVe queries with the same decisions and new exhaustive truth for the smaller databases. These queries appeared in earlier studies. The later matched-recall test was prompted by the timing results. For this test we draw another $4096$ distinct training rows per dataset, excluding the indexed rows, the earlier sample and official queries. Each of the two primary layouts gets ten bisection steps on $[0,0.45]$ using the first $2048$ queries. We raise the left endpoint when recall is below $95.5\%$ and lower the right endpoint otherwise. We freeze the closest measured margin, breaking ties toward the smaller margin. This heuristic needs no exact monotonicity for reporting measured results. The other $2048$ queries give final timings with alternating load order. We count a matched pair only when both reach $95\%$ and their recall gap is at most $0.25$ percentage points. All attempts are shown.

### 6.5. From subsamples to full databases

We scale the layouts in Section 6.4 to six databases. SIFT, GIST, GloVe and Cohere use the full collections in Section 6.1. We take $10^7$ vectors of dimension $128$ from BIGANN with Euclidean distance. We apply a seeded permutation to one million DBpedia vectors, remove duplicates, reserve the first $1{,}000$ as queries and use the next $990{,}000$ as the database with exhaustive cosine ground truth. We report the earlier 100,000-vector DBpedia study separately.

**Three paired questions.** For each database we construct two Vamana graphs from scratch, with maximum degrees $32$ and $64$. We use the same single seed for both, one construction pass, a search list of $128$ and $8{,}192$ routing anchors. Short codes use one four-bit label per $4$ coordinates on SIFT, GloVe and BIGANN, and per $8$ coordinates on GIST, Cohere and DBpedia. Long codes halve the block dimension. Both use one view. We vary three aspects of this design.

- **Label allocation.** Compare $32$ long codes with $64$ short codes, both Gaussian with rank $8$. Both layouts reserve the same label capacity. Neighbor IDs, scoring factors, low-rank metadata and tail padding are counted separately.
- **Neighbor encoding.** On each graph compare short Gaussian codes with rank $8$ against local one-bit RaBitQ. Re-encoding preserves adjacency, routing, original vectors and reranking. This changes both centers and edge codes and halves the label rate in the high-dimensional group.
- **Center correction.** At degree $64$, keep the short Gaussian codes and compare rank $8$ with global affine centers alone. Taken together these contrasts require six configurations per database.

**Locking operating points.** SIFT and GloVe each use the first $2{,}000$ queries for calibration and the remaining $8{,}000$ for evaluation. The other datasets use $250$ and $750$, respectively. For floors of $95\%$ and $99\%$, we aim at $95.6\%$ and $99.3\%$ during calibration. We lock the nearest observed setting after at most $13$ bisection steps per target. The primary study caps expansions at $512$. Both arms must reach the same evaluation floor and differ by at most $0.25$ percentage points. We resample paired queries $5{,}000$ times and report the $2.5$ and $97.5$ percentiles of the recall difference. This interval measures variation in the gap on fixed graphs. Section 7.16 uses a stricter check with additional queries and lower endpoints for both recalls.

We use native single-threaded queries on logical CPU 0 of the same host. In each of three shuffled blocks, we warm each setting once over the evaluation set, then time five passes. We take the median of the three best rates. Timing includes search and output arrays and excludes loading, input preprocessing, file output and independent distance checks. Repetitions reuse loaded indexes. The scale study and follow-ups comprise $120$ distinct timed settings and $1{,}800$ measured passes. Identical settings selected for multiple floors share measurements. We retain per-pass timing and per-query hit counts.

### 6.6. Replication across builds and controls at fixed expansion counts

The particular edges of one graph may favor one code. We therefore rebuild graphs with different seeds and compare codes on identical edges within each graph.

**Initial construction and selection.** For each degree in Section 6.5 we retain the initial graph and build two more from scratch with different seeds, giving $36$ graphs on six databases. All three adjacency digests differ within each group. Variants on a given topology share vectors, routing and reranking. We set the expansion cap to $8{,}192$ throughout and retain the calibration split and bisection rule of Section 6.5. We lock all settings on each database before evaluating any of its builds. The earlier diagnostic that tuned and timed on the same first $1{,}000$ queries contributes no measurements to this analysis. The original queries have been used in earlier work. Calibration and evaluation queries are disjoint within this replication. We also draw $2{,}000$ further queries from reserved DBpedia rows outside both the $990{,}000$ database vectors and the original $1{,}000$ queries. We compute exhaustive ground truth and apply the same locked settings without retuning.

**Calibration for the same-graph comparison.** The initial study compared LowRank against local RaBitQ and Global. We added the direct Global comparison with RaBitQ after inspecting those measurements. To allow for recall variation between calibration and evaluation, we then raised the targets for the 95% and 99% floors from 95.6% and 99.3% to 96% and 99.6%. We report these fixed settings for the degree-64 coding comparison. The separate 90% experiment targets 91%. Both experiments reused the original calibration and evaluation splits. In each we reused the first graph per database and rebuilt the other two with their original seeds. Rebuilding changed the edge hashes. Methods within each comparison used identical edges. On each graph we bisected the margin for 14 steps per target and code and froze the setting closest to the target on calibration queries, breaking ties by smaller margin. We excluded exploratory selections based on evaluation recall from paired statistics. Section 7.23 reports results on independent test sets.

For each dataset, recall target and code, Table 24b shows the closest recall among three independent builds. Ties go to the first such build in the predefined order. QPS plays no role in selection.

**Controls.** On every database we compare the two degree allocations and, at degree $64$, short codes with Global, short codes with LowRank and local one-bit RaBitQ. On GIST, Cohere, DBpedia and SIFT we also fix $b=8$ and cross Gaussian and Hadamard codebooks with rank $8$ correction and affine centers. SIFT uses a separate $b=8$ control alongside the primary $b=4$ short code. Separate calibration measures the cost of operating each variant near the target.

**Eligibility.** We give each matched QPS ratio equal weight in geometric means. We check the floor and the $0.25$ percentage point gap for each seed. We summarize the median throughput ratio across builds only when all three seeds qualify. A stronger check requires both lower recall endpoints to reach the floor and the entire gap interval to fall within the tolerance band. We resample the same query positions in pairs $5{,}000$ times, using the $2.5$ and $97.5$ percentiles. These are pointwise intervals conditional on each graph. Reusing queries across seeds does not triple the sample size.

**Fixed expansion counts.** On the first degree-$64$ graph we cap expansions at $32,64,128,256$ on the evaluation sets for GIST and Cohere and the extra DBpedia queries. We use a permissive stopping margin of $10^{12}$ and check total expansions in every pass. The primary comparison uses $128$ expansions. We retain the other three budgets. Gaussian labels use one bit per transformed coordinate at $b=4$ and half a bit at $b=8$. We test both with and without correction and add local one-bit RaBitQ on the same graph. Routes and terminal reads may differ. The control measures recall and throughput at a common expansion budget without requiring equal achieved recall.

**Local diagnostic.** We separately replay parents at expansion positions $1,8,32,64,128$ along the half-bit corrected Gaussian and one-bit RaBitQ paths. All five encoders score identical neighbors before bucketing and visited filtering. We count a reversal as one and an estimated tie as half among unordered within-block pairs with unequal true distances. Aggregation weights pairs and may count the same parent along both paths. The diagnostic is untimed.

**Independent evaluation.** After inspecting the $2{,}000$ reserve queries, we specified a separate study on the final $7{,}000$ unused DBpedia rows. We calibrated near $96.0\%$ and $99.5\%$ recall on the first $3{,}000$, then evaluated the $95\%$ and $99\%$ floors on the last $4{,}000$. Both splits are disjoint from the database and all previous queries. Ground truth is exhaustive. We tested the five encodings above on the initial graph and independently built two more degree-$64$ graphs with new seeds, recalibrating both half-bit encodings and one-bit RaBitQ on each. The primary comparison is corrected half-bit Gaussian against RaBitQ at $99\%$. Calibration size and target both changed, so the effect of sample size alone is unidentified.

We also check simultaneous sensitivity. Within each database or separate split, we resample query positions jointly for corrected short Gaussian and RaBitQ across both encodings, three seeds and two floors. Each draw gives a maximum over the upward deviations of either recall from the original sample and the absolute deviations of their differences. We use the $95$th percentile of $10{,}000$ maxima as a common radius for lower recall endpoints and two-sided gap intervals. This check estimates sensitivity across six comparisons conditional on the same fixed graphs.

In each block we also check whether the first neighbor in estimated order attains the true minimum. We break estimated ties by adjacency order and accept any tied true minimum. Resampling keeps both paths of a query together. This check includes neighbors that may be filtered later.

## 7. Experimental Results

**Reading the comparisons.** Query time depends both on how far the search travels and on how many original vectors it reads afterward. Sections 7.1–7.4 examine reranking policies and memory limits. Sections 7.5–7.10 return to individual expansions to separate the effects of edge codes, low-rank correction and dot product reuse. Sections 7.11–7.19 examine how storage constraints affect the choice of degree, code and system. Sections 7.20–7.23 test which findings persist across graph builds, fixed expansion counts and held-out queries.

### 7.1. Timing of bound computation and its effect on throughput

At expansion time the query has just read the compact center. Computing a bound now reuses the dot product but requires saving the bound for each eligible node. We compare three ways to process the same candidates.

Ordered lower-bound pruning (OLP) uses the dot product already computed for navigation. Late uses the same ordering and stopping rule, but rereads the compact node centers after navigation to compute their bounds. Full skips bounds, ordering and the auxiliary stopping threshold, and scores every candidate in expansion order. All three retain Gaussian outgoing codes and rank-$8$ correction.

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

*Table 2. Mean counts per query under OLP and throughput in QPS. Recall refers to OLP.*

OLP won all $27$ paired reload comparisons against each control. The gain over Late includes both the second dot product and revisiting centers. The gain over Full includes the cost of computing bounds and ordering by bound. All $9000$ query–setting pairs reproduced the sorted scores under both controls. Late matched all ID sets. Full differed on $19$ SIFT sets with tied scores.

A separate experiment kept bound generation enabled in every arm. With ranks $0$ and $8$ and three settings each, OLP gained $15.28\%$–$31.51\%$ over expansion-order full scoring on Cohere and $8.65\%$–$39.09\%$ on DBpedia. All $12{,}000$ comparisons matched in score and ID set. These gains cannot be added to those in Table 2.

### 7.2. Fixed-length reranking versus per-candidate bound checks

| **Dataset** | **k** | **Recall** | **Fixed / max** | **OLP** | **Gap** | **Misses** | **Gain** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BIGANN** | **10** | **93.12%** | **17 / 23** | **11.50** | **+10.98** | **3** | **+3.63%** |
| **BIGANN** | **10** | **96.71%** | **17 / 27** | **11.58** | **+13.97** | **3** | **+2.56%** |
| **BIGANN** | **10** | **99.67%** | **17 / 28** | **11.65** | **+16.32** | **3** | **+1.05%** |
| **BIGANN** | **50** | **98.89%** | **62 / 98** | **57.06** | **+39.88** | **12** | **-2.01%** |
| **BIGANN** | **100** | **99.50%** | **143 / 139** | **113.46** | **+25.54** | **0** | **-1.98%** |
| **DBpedia** | **10** | **96.19%** | **11 / 12** | **11.61** | **+0.39** | **4** | **-2.71%** |
| **DBpedia** | **10** | **96.81%** | **11 / 12** | **11.73** | **+0.27** | **5** | **-2.62%** |
| **DBpedia** | **10** | **99.66%** | **11 / 12** | **12.17** | **-0.17** | **6** | **-1.25%** |
| **DBpedia** | **50** | **99.85%** | **54 / 53** | **60.27** | **-7.27** | **0** | **-3.77%** |
| **DBpedia** | **100** | **99.99%** | **104 / 104** | **120.17** | **-16.51** | **0** | **-4.94%** |

*Table 3. OLP recall and mean exact evaluations. Fixed is the calibrated length and max is the largest required evaluation prefix. Gap is the retrospective per-graph fixed cost minus OLP from Section 4.3. Misses count fixed score-list failures per 1500 cases. Gain compares OLP with the calibrated policy.*

Exhaustive scoring provides a reference. A cheaper alternative scores only the candidates with the smallest center estimates. We fix the shortlist length on calibration queries and check whether it still reproduces the top $k$ reference scores on new queries.

The count identity in Section 4.3 held in all $15{,}000$ cases. OLP reproduced the top $k$ scores in every case, with $12$ tied ID-set differences. Fixed prefixes missed $36$ lists on seven distinct queries. At the highest DBpedia recall for $k=10$ both methods achieved $99.660\%$ tolerance recall. Strict ID recall was $99.353\%$ for the fixed policy and $99.393\%$ for OLP. On this dataset a prefix of $11$ was often cheaper than checking bounds.

Only BIGANN at $k=10$ favored OLP on every graph. At the highest floor mean expansions reached $145.29$, yet the calibrated prefix remained at $17$. The throughput gain narrowed to $1.05\%$. None of the ten settings met our joint requirement of a $5\%$ gain, a positive change on every graph and zero OLP score discrepancies. Relative to exhaustive scoring, OLP gained $9.32\%$–$46.00\%$. In the six $k=10$ settings it exceeded the PANORAMA subset path by $18.71\%$–$45.38\%$, including shared navigation and each implementation’s call and data-layout costs. These are within-candidate comparisons. Three builds provide a check on direction, with limited evidence about variance across graphs.

### 7.3. Index selection under a resident memory limit

Reading fewer original vectors can save time, yet the index still retains the vectors. Which indexes fit when the budget covers the entire resident process?

We compare our N64 implementation (QG) with single-query HNSW-RaBitQ (RB) using seven bits, $16$ clusters, $M=32$ and construction width $200$ \[[17][R17]\]. RX requests $32$ candidates from the same RB index and scores them on the original vectors. RB uses search widths $16,32,64,128,256,512$, RX omits $16$. QG uses three previous settings and eight additional margin settings. We rotate algorithm order and take the highest measured median QPS meeting each recall floor. We filter by the maximum of three post-sweep RSS readings. This measures process residency after the queries, with no enforced allocation limit. Search grids and build costs differ.

| **Dataset** | **GiB** | **Floor** | **QG** | **RB** | **RX** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **DBpedia** | **2** | **90%** | **23,403 / 91.930%** | **13,881 / 95.930%** | **6,260 / 98.490%** |
| **DBpedia** | **2** | **95%** | **22,406 / 95.460%** | **13,881 / 95.930%** | **6,260 / 98.490%** |
| **DBpedia** | **2** | **99%** | **9,367 / 99.020%** | **7,461 / 99.350%** | **4,844 / 99.420%** |
| **SIFT** | **4** | **90%** | **64,401 / 90.430%** | **14,528 / 92.280%** | **11,458 / 93.360%** |
| **SIFT** | **4** | **95%** | **53,661 / 95.090%** | **9,084 / 96.520%** | **7,341 / 97.990%** |
| **SIFT** | **4** | **99%** | **31,733 / 99.340%** | **—** | **4,414 / 99.500%** |
| **Cohere** | **8** | **90%** | **36,272 / 90.020%** | **14,232 / 90.000%** | **6,984 / 95.280%** |
| **Cohere** | **8** | **95%** | **33,642 / 95.020%** | **7,123 / 97.680%** | **6,984 / 95.280%** |
| **Cohere** | **8** | **99%** | **23,449 / 99.040%** | **2,171 / 99.470%** | **1,878 / 99.630%** |

*Table 4. QPS / achieved recall under a common ceiling. A dash indicates no qualifying point.*

QG led at all nine floors under these ceilings. In QG / RB / RX order, residency was $1.603/0.169/0.741$ GiB for DBpedia, $3.615/0.432/0.909$ for SIFT and $7.516/0.956/3.817$ for Cohere. Halving each ceiling excludes QG in all three cases while both alternatives still fit. The conclusion depends on which representations the budget admits.

### 7.4. A closer memory comparison on SIFT

A common cap can admit systems with very different resident sizes. We narrow this gap on SIFT to see whether the throughput difference persists. We rebuilt QG with degree $32$, $b=8$ and rank $8$. For each index we tested $13$ settings on the first $1000$ queries, choosing the fastest best-of-two rate after warmup at the target plus $0.2$ percentage points, falling back to the target and then maximum recall. We froze each choice for the remaining $9000$ queries. The splits are disjoint within this comparison and have been used historically. The initial RX graph with $M=112$ exceeded the planned $5\%$ RSS gap on calibration by reaching $5.71\%$. Linear interpolation of calibration memory between $M=32$ and $112$ suggested $101$. We kept the initial results and ran that additional build separately without changing QG.

| **Index** | **GiB** | **90%** | **95%** | **99%** |
| :---: | :---: | :---: | :---: | :---: |
| **QG** | **1.4265** | **39,003 / 90.634%** | **27,075 / 96.118%** | **11,998 / 99.518%** |
| **RX M32** | **0.9141** | **11,634 / 94.274%** | **10,175 / 95.916%** | **5,022 / 99.373%** |
| **RX M112** | **1.5094** | **10,578 / 95.013%** | **9,225 / 96.460%** | **4,499 / 99.483%** |
| **RX M101** | **1.4284** | **10,105 / 94.966%** | **8,806 / 96.458%** | **4,878 / 99.310%** |

*Table 5. QPS / achieved recall. All settings fit within 1.65 GiB.*

At the $99\%$ floor the QG and RX $M=101$ processes differed in memory by $0.14\%$. The observed throughput ratio was $2.46$, with a $0.208$ percentage point recall gap. RX $M=32$ used fewer bytes and ran faster than either wider RX graph. Spending more of the budget on degree did not improve this baseline. The result is specific to these indexes and this implementation of reranking.

### 7.5. Effect of neighbor coding on edge scans

Each comparison starts with the same $64$ outgoing slots and router. We change only how the scan scores neighbors. The original-vector control scores each neighbor in $\mathrm{FP32}$ before the common visited filter. It prefetches rows and keeps the current-node SQ8 estimate, stopping rule, query preparation and OLP. It does not cache scores for later reuse. This isolates the replacement of an edge scan in our pipeline. A dedicated full-precision engine could filter visited IDs first or cache scores. Local RaBitQ stores one bit per transformed coordinate, distinct from the HNSW implementation in Table 4. Gaussian stores a four-bit label per coordinate block with $b=8$ except on SIFT and GloVe, where $b=2$.

As an additional access control we read the full SQ8 center of every neighbor and use its query dot product and norm terms to schedule expansion. The alternative bypasses the edge lookup and its prefetch, keeping the original layout. In nine fixed settings on SIFT, Cohere and DBpedia the edge scan delivered $3.14$–$4.80$ times the throughput. On Cohere at the smallest expansion budget the edge scan reached $90.02\%$ recall versus $92.63\%$ for direct center reads. This comparison changes the access pattern and estimator together. The index still contains the unused codes.

Table 6 holds the three search settings fixed within each dataset, including the routing beam, bucket width, margin and expansion cap. Each setting uses three fresh loads, reversing the first order on the second pass through the indexes and using a third permutation on the last. This test compares implementations at the settings selected for Gaussian with correction. We do not match achieved recall here. We added GloVe after inspecting the first results on SIFT, keeping the same protocol.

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

*Table 6. QPS / achieved recall. Global and LowRank use Gaussian codebooks with $r=0$ and $r=8$, respectively. The local one-bit control and the original-vector control share the same terminal rule.*

Block displacement had opposite throughput effects on GIST and GloVe at the same setting. At setting 2 in Table 6, switching from Global to LowRank raised throughput on GIST from 11,129 to 12,592 QPS at 95.29% and 95.25% recall. On GloVe it fell from 15,410 to 14,987 QPS at 95.14% and 95.13% recall.

**Changing only the codebook at build time.** We replace the sixteen Gaussian codewords by the signed rows of an order-eight Hadamard matrix and re-encode the same edges. The structured codebook permits a specialized query lookup path. Each comparison holds the rank, basis, node centers, mixing weight, router and graph fixed. The width used here on SIFT and GloVe, $b=2$, is unsupported for this control. We aggregate QPS ratios geometrically and recall changes arithmetically across the three settings.

| **Dataset** | **Rank** | **Gain** | **Min / max** | **Recall (pp)** | **Wins** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **GIST** | **8** | **+14.39%** | **+13.15% / +15.98%** | **-1.027** | **9/9** |
| **GIST** | **0** | **+18.25%** | **+17.06% / +18.87%** | **-0.637** | **9/9** |
| **Cohere** | **8** | **-0.72%** | **-1.12% / +0.07%** | **-0.123** | **2/9** |
| **Cohere** | **0** | **-0.91%** | **-1.24% / -0.63%** | **+0.003** | **1/9** |
| **DBpedia** | **8** | **-1.40%** | **-1.86% / -0.71%** | **+0.060** | **0/9** |
| **DBpedia** | **0** | **-1.56%** | **-1.88% / -0.96%** | **-0.117** | **0/9** |

*Table 7. Gaussian relative to Hadamard. Wins count the faster best pass per paired load and setting. The nine timings share one topology.*

**Reallocating label bytes.** We retain the first $32$ outgoing edges of each list and compare them with the original $64$ slots. The two arms share the original basis. The narrower graph receives twice as many label bits per edge. On SIFT and GloVe this gives $b=2$ versus $4$, and on the other datasets $b=4$ versus $8$. Truncation controls the edge subset but can discard useful paths. A graph optimized for degree $32$ can behave differently.

We therefore recalibrate the margin for each encoding in a separate run. The first $200$ of $1000$ queries select the fastest of $15$ margins after one warmup and two timed passes. We cap expansions at $512$, fix the bucket width coefficient at $0.002$ and set routing beam to one for Euclidean search and zero for cosine. For $95\%$ and $99\%$, we first require $95.3\%$ and $99.2\%$ respectively, then the nominal floor, then maximum available recall. We freeze each choice for the remaining queries after excluding duplicates of calibration rows. Test throughput uses the median of three groups of five passes after warmup in one process. These splits control selection in this run only. Earlier experiments used these queries. A miss stays in the table.

| **Dataset** | **Floor** | **32 long** | **64 short** | **RaBitQ** | **64 ref.** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **95%** | **53,325 / 94.26%†** | **46,703 / 94.33%†** | **45,622 / 93.79%†** | **53,257 / 94.76%†** |
| **SIFT** | **99%** | **25,642 / 99.35%** | **33,554 / 98.47%†** | **29,350 / 98.84%†** | **33,451 / 99.14%** |
| **GIST** | **95%** | **5,048 / 98.06%** | **12,567 / 94.91%†** | **12,043 / 93.44%†** | **12,567 / 94.91%†** |
| **GIST** | **99%** | **3,020 / 99.31%** | **6,955 / 98.92%†** | **4,037 / 99.49%** | **6,955 / 98.92%†** |
| **GloVe** | **95%** | **9,772 / 94.55%†** | **12,104 / 95.30%** | **9,418 / 94.95%†** | **11,766 / 96.74%** |
| **GloVe** | **99%** | **9,772 / 94.55%†** | **6,002 / 97.26%†** | **6,233 / 95.79%†** | **6,245 / 98.41%†** |
| **Cohere** | **95%** | **30,265 / 96.45%** | **32,226 / 95.75%** | **28,462 / 96.11%** | **32,226 / 95.75%** |
| **Cohere** | **99%** | **15,499 / 99.62%** | **24,058 / 98.80%†** | **18,477 / 99.15%** | **24,058 / 98.80%†** |
| **DBpedia** | **95%** | **16,431 / 96.11%** | **21,173 / 96.61%** | **18,711 / 96.60%** | **21,173 / 96.61%** |
| **DBpedia** | **99%** | **6,134 / 98.76%†** | **4,397 / 99.56%** | **2,983 / 99.45%** | **4,397 / 99.56%** |

*Table 8a. Calibrated QPS / recall. All three Gaussian columns use rank 8. The long and short layouts have equal label budgets. The reference column uses the widths in Table 6, identical to short except on SIFT and GloVe. RaBitQ uses 64 slots. A dagger marks a missed floor.*

**Effect of margin selection.** After observing missed targets, we timed all $15$ margins for each of the $28$ supported dataset and encoding combinations. We used a fresh process per combination, one warmup and three groups of five passes per margin. The remaining queries now serve both to select and to report points. The resulting frontier describes what the grid contained. It cannot predict how well a configuration chosen on other queries will perform.

| **Dataset** | **Floor** | **32 long** | **64 short** | **RaBitQ** | **Global** | **LowRank** | **Hadamard** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **95%** | **41,729 / 97.39%** | **43,942 / 95.53%** | **43,136 / 95.14%** | **54,493 / 95.20%** | **50,095 / 95.99%** | **n/a** |
| **SIFT** | **99%** | **25,682 / 99.35%** | **25,790 / 99.49%** | **26,374 / 99.34%** | **33,947 / 99.14%** | **33,550 / 99.14%** | **n/a** |
| **GIST** | **95%** | **5,042 / 98.06%** | **9,971 / 97.14%** | **9,388 / 96.01%** | **11,364 / 95.01%** | **9,971 / 97.14%** | **11,044 / 96.30%** |
| **GIST** | **99%** | **3,019 / 99.31%** | **4,603 / 99.51%** | **3,983 / 99.49%** | **4,359 / 99.55%** | **4,603 / 99.51%** | **6,081 / 99.20%** |
| **GloVe** | **95%** | **—** | **12,256 / 95.30%** | **8,065 / 95.58%** | **12,014 / 96.73%** | **11,768 / 96.74%** | **n/a** |
| **GloVe** | **99%** | **—** | **—** | **—** | **—** | **—** | **n/a** |
| **Cohere** | **95%** | **30,296 / 96.45%** | **33,135 / 95.30%** | **29,559 / 95.14%** | **34,188 / 95.06%** | **33,135 / 95.30%** | **33,656 / 95.11%** |
| **Cohere** | **99%** | **15,494 / 99.62%** | **21,515 / 99.28%** | **18,501 / 99.15%** | **21,926 / 99.34%** | **21,515 / 99.28%** | **21,638 / 99.40%** |
| **DBpedia** | **95%** | **18,285 / 95.16%** | **22,335 / 95.70%** | **18,735 / 96.60%** | **23,552 / 95.47%** | **22,335 / 95.70%** | **22,688 / 95.12%** |
| **DBpedia** | **99%** | **—** | **10,299 / 99.01%** | **7,467 / 99.17%** | **10,437 / 99.11%** | **10,299 / 99.01%** | **7,361 / 99.26%** |

*Table 8b. Highest qualifying QPS / achieved recall in the retrospective sweep. Global and LowRank use the widths in Table 6. Long, short and Hadamard use rank 8. The 64-short and LowRank columns coincide on the three higher-dimensional databases. A dash marks an unreached floor and n/a an unsupported width.*

**Slots and bytes.** In SIFT, GIST, GloVe, Cohere and DBpedia order, a record for 32 long versus 64 short slots uses $1664/2048$, $5568/5952$, $1664/2048$, $4352/4736$ and $10240/10624$ bytes. As in Figure 2, the payload, reserved space and tail padding together occupy $64$ bytes in either layout. IDs and scoring factors for the additional $32$ slots account for the entire $384$-byte increase. Local RaBitQ with 64 slots uses $1984$, $9984$, $1984$, $7744$ and $18752$ bytes. On the three high-dimensional datasets the Gaussian labels in Table 6 occupy half the bytes of those one-bit labels. On SIFT and GloVe the width in Table 6 consumes twice as many. The short variant on these two datasets matches the one-bit label payload.

**Local controls.** In Table 6 the ratio of corrected Gaussian to original-vector throughput ranges from $5.87$ to $12.60$. This includes differences in expansion counts and vector access. Even an exact edge score can change which nodes pass the stopping rule at a fixed margin. The ratio to local RaBitQ ranges from $1.04$ to $4.56$. On GIST the geometric mean gain is $4.72\%$ and the mean recall difference is $+1.43$ percentage points. On SIFT recall falls by $2.94$ points on average. In Table 7 the rank-eight Gaussian path is $14.39\%$ faster on GIST at a mean recall loss of $1.03$ points. Its throughput falls slightly on both text corpora in that table.

**Selection risk.** Of $56$ frozen choices, $30$ reach their target on the remaining $800$ queries per dataset. Both Gaussian allocations qualify together in only two of ten pairs. At the $95\%$ floor the 64 short slots give $6.48\%$ higher throughput on Cohere and $28.86\%$ higher throughput on DBpedia. Their respective recall differences are $-0.70$ and $+0.50$ percentage points. No pair jointly reaches $99\%$. Repeated choices can refer to the same measured point. A floor missed by a fraction of a point still disqualifies the result.

**Sensitivity to query mix.** We resampled test vectors in pairs across methods, grouping exact duplicates, for $4000$ bootstrap draws per dataset. Holding the index and calibrated margin fixed, the lower endpoint of the central $95\%$ percentile interval for recall met the floor for $20$ of $56$ choices. The intervals for the short-minus-long recall difference at the $95\%$ floor were $[-1.50,0.10]$ percentage points on Cohere and $[-0.24,1.25]$ on DBpedia. Both include zero. Across all combinations of the three group maxima, the throughput ratios ranged from $1.058$ to $1.071$ and $1.287$ to $1.290$, respectively. These timing ranges describe one process per arm. Neither check covers another graph build or a new calibration split.

**Results on the full parameter grid.** In Table 8b both degrees reach the floor in seven pairs. The 64-slot allocation is faster by $0.42\%$–$97.75\%$ in those pairs, with equal or higher achieved recall in three. The smallest difference is too small to infer a stable advantage. GloVe misses $99\%$ throughout this grid, which caps expansions at $512$. The fixed settings in Table 6 allow up to $1024$ on GloVe. The two results apply to different search budgets.

At all nine jointly attained floors in Table 8b, Global outperformed local one-bit RaBitQ. Global also outperformed LowRank at the same block width in eight of the nine comparisons. LowRank gained $6.21\%$–$45.92\%$ over RaBitQ and reached at least its recall in six cases. The two Gaussian variants achieved different recalls at some floors. LowRank beat Global only on GIST at $99\%$. There the signed Hadamard variant reaches $6081$ QPS at $99.20\%$, compared with $4603$ at $99.51\%$ for corrected Gaussian. The $0.07$ margin for the latter reaches $98.925\%$, just below the floor. The next tested margin is $0.09$. A faster implementation under fixed settings can lose a threshold comparison when the parameter grid skips over the target.

![Figure 4.](figures-zh/budget-comparison.png)

*Figure 4. Throughput and achieved recall after separate calibration. Both Gaussian layouts use rank 8 and have equal label payload. Hollow markers miss the indicated floor.*

### 7.6. Edge code length and neighbor selection

A change in coding can alter the next expansion and every neighborhood visited afterward. To locate the first difference, we compare scores on identical outgoing edges. Table 9 shortens the codes on the same neighborhoods. The three rows per dataset use identical queries and edges. Increasing $b$ from $2$ to $8$ cuts label length by a factor of four while the center and scoring factors keep their sizes.

| **Dataset** | **$b$** | **Label B/edge** | **Record B/node** | **$\mathrm{RMSE}$** | **First choice** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{GIST}$** | **$\boldsymbol{2}$** | **$\boldsymbol{256}$** | **$\boldsymbol{18{,}240}$** | **$\boldsymbol{0.02671\,/\,0.02406}$** | **$\boldsymbol{85.9\%\,/\,88.6\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{4}$** | **$\boldsymbol{128}$** | **$\boldsymbol{10{,}048}$** | **$\boldsymbol{0.05905\,/\,0.05313}$** | **$\boldsymbol{70.3\%\,/\,73.8\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{8}$** | **$\boldsymbol{64}$** | **$\boldsymbol{5{,}952}$** | **$\boldsymbol{0.09545\,/\,0.08595}$** | **$\boldsymbol{54.8\%\,/\,60.3\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{2}$** | **$\boldsymbol{32}$** | **$\boldsymbol{3{,}072}$** | **$\boldsymbol{0.02041\,/\,0.02029}$** | **$\boldsymbol{73.9\%\,/\,73.6\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{4}$** | **$\boldsymbol{16}$** | **$\boldsymbol{2{,}048}$** | **$\boldsymbol{0.04392\,/\,0.04341}$** | **$\boldsymbol{52.7\%\,/\,51.4\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{8}$** | **$\boldsymbol{8}$** | **$\boldsymbol{1{,}536}$** | **$\boldsymbol{0.07271\,/\,0.07212}$** | **$\boldsymbol{34.8\%\,/\,35.8\%}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{2}$** | **$\boldsymbol{192}$** | **$\boldsymbol{13{,}952}$** | **$\boldsymbol{0.00282\,/\,0.00270}$** | **$\boldsymbol{89.9\%\,/\,90.7\%}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{4}$** | **$\boldsymbol{96}$** | **$\boldsymbol{7{,}808}$** | **$\boldsymbol{0.00593\,/\,0.00571}$** | **$\boldsymbol{78.1\%\,/\,80.6\%}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{8}$** | **$\boldsymbol{48}$** | **$\boldsymbol{4{,}736}$** | **$\boldsymbol{0.00981\,/\,0.00942}$** | **$\boldsymbol{70.9\%\,/\,70.0\%}$** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{2}$** | **$\boldsymbol{512}$** | **$\boldsymbol{35{,}200}$** | **$\boldsymbol{0.00191\,/\,0.00180}$** | **$\boldsymbol{93.3\%\,/\,94.6\%}$** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{4}$** | **$\boldsymbol{256}$** | **$\boldsymbol{18{,}816}$** | **$\boldsymbol{0.00402\,/\,0.00378}$** | **$\boldsymbol{85.2\%\,/\,88.5\%}$** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{8}$** | **$\boldsymbol{128}$** | **$\boldsymbol{10{,}624}$** | **$\boldsymbol{0.00665\,/\,0.00630}$** | **$\boldsymbol{80.0\%\,/\,78.7\%}$** |

*Table 9. Pairs give affine / rank-$8$ results. The record column uses Section 3.2 for rank-$8$ $\mathrm{N64}$, with $64$ fewer bytes for the affine version. B denotes bytes. Error magnitudes depend on the metric.*

On $\mathrm{GloVe}$, shrinking labels from $32$ to $8$ bytes per edge halves the record from $3072$ to $1536$ bytes. With the correction, first-choice accuracy drops from $73.6\%$ to $35.8\%$. On $\mathrm{GIST}$, choosing $b=8$ over $b=4$ saves $4096$ bytes per node and lowers accuracy from $73.8\%$ to $60.3\%$. At fixed degree, stronger compression made local ordering harder to preserve.

![Figure 5.](figures-zh/coding-budget.png)

*Figure 5. Node record budget and local first-choice accuracy. Each marker represents one re-encoding in Table 9. The horizontal axis is logarithmic. Lines identify configurations in the same series.*

### 7.7. Low-rank center correction at fixed label length

After shortening the code, we can also move the coding center. We keep the label length per edge fixed and ask how much the extra block coefficients improve local ordering. The rank-$8$ correction reduced mean squared residual norm by $13.91\%$ on $\mathrm{GIST}$, $6.67\%$ on $\mathrm{DBpedia}$, $4.76\%$ on $\mathrm{Cohere}$ and $1.41\%$ on $\mathrm{GloVe}$. This quantity precedes codeword selection and is independent of $b$. All twelve comparisons showed lower $\mathrm{RMSE}$, while first-choice accuracy improved in eight. On $\mathrm{DBpedia}$ at $b=8$, $\mathrm{RMSE}$ fell by $5.33\%$ but accuracy declined from $80.0\%$ to $78.7\%$. Reducing average error across all edges and distinguishing the closest few neighbors are different objectives.

On $\mathrm{GIST}$, adding $64$ bytes of low-rank metadata to the $b=8$ affine record increases its size from $5888$ to $5952$ bytes and improves first-choice accuracy from $54.8\%$ to $60.3\%$. Retaining the affine center and using $b=4$ costs $9984$ bytes and achieves $70.3\%$. In this example short coefficients improve coarse codes for a small storage increment, while longer labels retain more detail.

We resampled the $1000$ paired queries in each setting $10{,}000$ times and took the $2.5$th and $97.5$th percentiles of the differences. For $\mathrm{GIST}$ at $b=8$ the local first-choice hit rate rose by $5.5$ percentage points with interval $[2.3,8.7]$. For $\mathrm{GloVe}$ at $b=2$ the change was $-0.3$ points with interval $[-2.8,2.3]$. The interval for its relative RMSE reduction also spans zero, $[-0.05\%,1.18\%]$. These neighborhoods give little evidence for a consistent gain in the latter setting.

### 7.8. Tuned and matched settings on one $\mathrm{GIST}$ graph

| **Floor** | **Recall** | **Expansions** | **$\mathbf{QPS}$** | **QPS change** |
| :---: | :---: | :---: | :---: | :---: |
| **$\boldsymbol{90\%}$** | **$\boldsymbol{90.640\%\,/\,90.620\%}$** | **$\boldsymbol{64.67\,/\,53.74}$** | **$\boldsymbol{15{,}079\,/\,17{,}334}$** | **$\boldsymbol{+15.0\%}$** |
| **$\boldsymbol{95\%}$** | **$\boldsymbol{95.290\%\,/\,95.250\%}$** | **$\boldsymbol{95.70\,/\,79.51}$** | **$\boldsymbol{11{,}019\,/\,12{,}809}$** | **$\boldsymbol{+16.2\%}$** |
| **$\boldsymbol{99\%}$** | **$\boldsymbol{99.140\%\,/\,99.020\%}$** | **$\boldsymbol{205.40\,/\,160.34}$** | **$\boldsymbol{5{,}654\,/\,7{,}078}$** | **$\boldsymbol{+25.2\%}$** |

*Table 10. Full $\mathrm{GIST}$ query set. Pairs show affine centers / rank-$8$ correction. Gains use unrounded throughputs relative to the affine baseline.*

Better local ordering can save traversal work if it leads to useful paths sooner. We test this link on GIST, distinguishing two ways to compare search settings. We verified identical original vectors, compact center codes and ordered adjacency lists across all $1$ million nodes and $63{,}927{,}280$ edges. The router, affine coefficient and codebook also match. Size increases from $9949.92$ to $10013.95$ decimal $\mathrm{MB}$, or $0.64\%$. The two blocks per node account for almost all of the extra $64$ million bytes. At the $95\%$ floor, both encodings select the same query parameters. Mean expansions fall from $95.70$ to $79.51$ and throughput rises by $16.2\%$. The winning parameters differ at the other floors. At $99\%$ the affine setting also attains $0.12$ percentage points more recall, so the $25.2\%$ difference compares operating points at a common floor.

To separate the effect of coding from parameter selection, we paired all $38$ settings at identical search parameters. The correction reduced expansions in $36$ pairs and left them unchanged in two. Throughput rose in $25$ pairs, of which $16$ also matched or improved recall. The median throughput change across pairs was $+6.48\%$, ranging from $-2.34\%$ to $+17.56\%$. Fewer expansions do not always offset the extra projection and memory access per block.

A single-view $\mathrm{RaBitQ}$ control on the same base graph uses $128$ label bytes per edge. Low-rank $\mathrm{Gaussian}$ coding at $b=8$ halves this to $64$ bytes, reducing the snapshot from $14{,}045.92$ to $10{,}013.95$ decimal $\mathrm{MB}$, a $28.7\%$ reduction. At the $99\%$ floor throughput rises from $5210$ to $7078$ $\mathrm{QPS}$ at achieved recalls of $99.11\%$ and $99.02\%$. This comparison changes the codebook, representation length and scan path together. Table 10 isolates the block correction.

### 7.9. Low-rank ablation at fixed topology and search parameters

Whether the GIST result extends to other databases depends on both the expansions saved and the extra cost of each expansion. Table 11 compares centers on the same graph at the same search parameters. Settings $1$, $2$ and $3$ use the rank-$8$ parameters selected at the $90\%$, $95\%$ and $99\%$ floors, respectively. We report achieved recall in this run. Throughput uses dot product reuse throughout. The last column separately compares reuse against recomputation within each encoding, using the median of three paired percentage changes.

| **Dataset** | **Setting** | **Recall** | **Expansions** | **QPS** | **Reuse gain** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{SIFT}$** | **$\boldsymbol{1}$** | **$\boldsymbol{90.736\%\,/\,90.729\%}$** | **$\boldsymbol{17.84\,/\,17.68}$** | **$\boldsymbol{64{,}099\,/\,62{,}725}$** | **$\boldsymbol{+0.49\%\,/\,+0.65\%}$** |
| **$\mathbf{SIFT}$** | **$\boldsymbol{2}$** | **$\boldsymbol{95.173\%\,/\,95.081\%}$** | **$\boldsymbol{25.82\,/\,25.59}$** | **$\boldsymbol{53{,}693\,/\,52{,}402}$** | **$\boldsymbol{+0.68\%\,/\,+0.84\%}$** |
| **$\mathbf{SIFT}$** | **$\boldsymbol{3}$** | **$\boldsymbol{99.052\%\,/\,99.086\%}$** | **$\boldsymbol{39.64\,/\,39.21}$** | **$\boldsymbol{37{,}571\,/\,36{,}686}$** | **$\boldsymbol{+0.64\%\,/\,+0.93\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{1}$** | **$\boldsymbol{90.680\%\,/\,90.620\%}$** | **$\boldsymbol{66.59\,/\,53.74}$** | **$\boldsymbol{15{,}088\,/\,17{,}212}$** | **$\boldsymbol{+1.73\%\,/\,+1.70\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{2}$** | **$\boldsymbol{95.290\%\,/\,95.250\%}$** | **$\boldsymbol{95.70\,/\,79.51}$** | **$\boldsymbol{11{,}266\,/\,12{,}738}$** | **$\boldsymbol{+2.01\%\,/\,+1.78\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{3}$** | **$\boldsymbol{98.920\%\,/\,99.020\%}$** | **$\boldsymbol{185.73\,/\,160.34}$** | **$\boldsymbol{6{,}334\,/\,7{,}049}$** | **$\boldsymbol{+2.27\%\,/\,+2.10\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{1}$** | **$\boldsymbol{89.797\%\,/\,89.804\%}$** | **$\boldsymbol{70.78\,/\,70.28}$** | **$\boldsymbol{24{,}650\,/\,23{,}975}$** | **$\boldsymbol{+1.38\%\,/\,+1.64\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{2}$** | **$\boldsymbol{94.627\%\,/\,94.584\%}$** | **$\boldsymbol{120.79\,/\,119.82}$** | **$\boldsymbol{15{,}473\,/\,15{,}069}$** | **$\boldsymbol{+1.29\%\,/\,+1.67\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{3}$** | **$\boldsymbol{98.950\%\,/\,98.941\%}$** | **$\boldsymbol{330.46\,/\,326.98}$** | **$\boldsymbol{6{,}076\,/\,5{,}919}$** | **$\boldsymbol{+1.19\%\,/\,+1.61\%}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{1}$** | **$\boldsymbol{88.680\%\,/\,90.020\%}$** | **$\boldsymbol{24.23\,/\,23.94}$** | **$\boldsymbol{37{,}896\,/\,36{,}451}$** | **$\boldsymbol{+1.39\%\,/\,+1.04\%}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{2}$** | **$\boldsymbol{95.150\%\,/\,95.140\%}$** | **$\boldsymbol{28.49\,/\,27.47}$** | **$\boldsymbol{34{,}236\,/\,33{,}568}$** | **$\boldsymbol{+1.62\%\,/\,+1.43\%}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{3}$** | **$\boldsymbol{99.080\%\,/\,99.040\%}$** | **$\boldsymbol{47.17\,/\,45.52}$** | **$\boldsymbol{23{,}805\,/\,23{,}495}$** | **$\boldsymbol{+1.65\%\,/\,+1.64\%}$** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{1}$** | **$\boldsymbol{91.570\%\,/\,91.930\%}$** | **$\boldsymbol{18.88\,/\,18.81}$** | **$\boldsymbol{24{,}683\,/\,23{,}384}$** | **$\boldsymbol{+1.71\%\,/\,+1.48\%}$** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{2}$** | **$\boldsymbol{95.310\%\,/\,95.460\%}$** | **$\boldsymbol{20.63\,/\,20.26}$** | **$\boldsymbol{23{,}416\,/\,22{,}426}$** | **$\boldsymbol{+1.71\%\,/\,+1.64\%}$** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{3}$** | **$\boldsymbol{99.130\%\,/\,99.020\%}$** | **$\boldsymbol{71.11\,/\,69.21}$** | **$\boldsymbol{9{,}452\,/\,9{,}334}$** | **$\boldsymbol{+2.45\%\,/\,+2.33\%}$** |

*Table 11. Joint ablation on five datasets. Pairs show affine centers / rank-$8$ correction. A setting identifies search parameters. Achieved recalls can differ within a row.*

Mean expansions fell in all $15$ settings. At setting $2$, the correction saved $16.19$ expansions per query on $\mathrm{GIST}$ and only $0.97$ on $\mathrm{GloVe}$. One expansion scans up to $4096$ label bytes on the former and $2048$ on the latter. Each corrected adjacency block also requires reading coefficients and computing a short dot product. The expansion count alone cannot predict the change in throughput.

At setting $2$ on $\mathrm{GIST}$, the expansion ratio $E_0/E_8=1.204$ exceeds the amortized time ratio $\bar t_8/\bar t_0=1.065$ in Section 3.3, giving a $13.1\%$ throughput gain. On $\mathrm{SIFT}$ the ratios are $1.009$ and $1.034$, giving a $2.4\%$ loss. Table 10 selects settings at each recall floor. Table 11 uses frozen settings in a separate timing campaign.

Recall can change too. At setting $1$ on $\mathrm{Cohere}$, correction raises recall from $88.68\%$ to $90.02\%$ while throughput falls by $3.8\%$. At setting $3$ on $\mathrm{GIST}$, recall rises from $98.92\%$ to $99.02\%$ alongside an $11.3\%$ throughput gain. The $\mathrm{GloVe}$ settings were selected on the first $1000$ queries. On all $10{,}000$ queries both encodings miss the original floor at each setting.

### 7.10. Memory cost of correction and time saved by reuse

| **Dataset** | **Record B/node** | **Added MiB** | **Process RSS MiB** | **RSS change MiB** |
| :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{SIFT}$** | **$\boldsymbol{3{,}008\,/\,3{,}072}$** | **$\boldsymbol{61.04}$** | **$\boldsymbol{3{,}646.30\,/\,3{,}707.48}$** | **$\boldsymbol{+61.17}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{5{,}888\,/\,5{,}952}$** | **$\boldsymbol{61.04}$** | **$\boldsymbol{9{,}510.03\,/\,9{,}571.19}$** | **$\boldsymbol{+61.16}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{3{,}008\,/\,3{,}072}$** | **$\boldsymbol{72.24}$** | **$\boldsymbol{4{,}200.06\,/\,4{,}272.40}$** | **$\boldsymbol{+72.34}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{4{,}672\,/\,4{,}736}$** | **$\boldsymbol{61.04}$** | **$\boldsymbol{7{,}634.59\,/\,7{,}695.64}$** | **$\boldsymbol{+61.05}$** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{10{,}560\,/\,10{,}624}$** | **$\boldsymbol{6.10}$** | **$\boldsymbol{1{,}634.63\,/\,1{,}640.98}$** | **$\boldsymbol{+6.35}$** |

*Table 12. Pairs show affine centers / rank-$8$ correction. Added record bytes equal the per-node difference in Section 3.2 times the node count. Resident memory also includes vectors, queries, shared models, libraries and workspace.*

The preceding experiment varied the coding center without fixing the route. We first account for the extra storage and then hold each index and route fixed while varying how often the center dot product is computed.

An $\mathrm{N64}$ record reserves two adjacency blocks. Rank $8$ adds $40$ payload bytes and $24$ reserved bytes per node regardless of dimension. Both $\mathrm{SIFT}$ and $\mathrm{GIST}$ have one million nodes, so records grow by $61.04\,\mathrm{MiB}$ in each. Their shared bases occupy $4\,\mathrm{KiB}$ and $32\,\mathrm{KiB}$, respectively. Allocation and page residency also affect the process measurement.

Reuse outperformed recomputation in all $90$ pairs of best passes across $15$ settings, two encodings and three repetitions. The median of the $15$ setting-level median gains was $1.62\%$ with affine centers and $1.64\%$ with rank-$8$ correction. Both policies used the same index and matched on expansions, exact evaluations, ordered IDs and scores in every pass. Recomputation accesses the same recent node data, isolating the cost of the repeated dot product and associated scalar operations.
Reuse saves a dot product, whereas bound pruning avoids original vector reads. In a separate pruning ablation at the $99\%$ floor on $\mathrm{GIST}$, both runs expanded $160.34$ nodes per query. Early stopping reduced exact evaluations from $160.34$ to $13.80$ and raised throughput from $4283$ to $7094$ $\mathrm{QPS}$. Both runs reached $99.02\%$ recall.

### 7.11. The trade-off between degree and storage

Instead of allocating additional space to a block correction, an index can store more edges. Figure 2 holds the label capacity per node fixed. Here we fix the label length per edge and the correction rank $r=8$, so label capacity per node grows with the degree cap.

| **Dataset** | **Label B/edge** | **Record B** | **Records MiB** | **Vectors MiB** | **File MiB** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{SIFT}$** | **$\boldsymbol{32}$** | **$\boldsymbol{1{,}664\,/\,3{,}072}$** | **$\boldsymbol{1{,}587\,/\,2{,}930}$** | **$\boldsymbol{488}$** | **$\boldsymbol{2{,}725\,/\,4{,}171}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{64}$** | **$\boldsymbol{3{,}520\,/\,5{,}952}$** | **$\boldsymbol{3{,}357\,/\,5{,}676}$** | **$\boldsymbol{3{,}662}$** | **$\boldsymbol{10{,}825\,/\,13{,}227}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{32}$** | **$\boldsymbol{1{,}664\,/\,3{,}072}$** | **$\boldsymbol{1{,}878\,/\,3{,}467}$** | **$\boldsymbol{451}$** | **$\boldsymbol{2{,}968\,/\,4{,}702}$** |

*Table 13. Pairs denote $\mathrm{N32}$ / $\mathrm{N64}$. Record bytes use the row count and fixed layout. FP32 counts one array. The measured sealed vector index file overlaps these components and does not measure process resident memory.*

| **Dataset** | **Floor** | **$\mathbf{N32}$** | **$\mathbf{N64}$** |
| :---: | :---: | :---: | :---: |
| **$\mathbf{SIFT}$** | **$\boldsymbol{30\%}$** | **$\boldsymbol{112{,}812}$ / $\boldsymbol{32.733\%}$** | **$\boldsymbol{96{,}132}$ / $\boldsymbol{31.054\%}$** |
| **$\mathbf{SIFT}$** | **$\boldsymbol{90\%}$** | **$\boldsymbol{60{,}057}$ / $\boldsymbol{90.027\%}$** | **$\boldsymbol{55{,}348}$ / $\boldsymbol{90.729\%}$** |
| **$\mathbf{SIFT}$** | **$\boldsymbol{95\%}$** | **$\boldsymbol{48{,}203}$ / $\boldsymbol{95.101\%}$** | **$\boldsymbol{47{,}307}$ / $\boldsymbol{95.081\%}$** |
| **$\mathbf{SIFT}$** | **$\boldsymbol{99\%}$** | **$\boldsymbol{29{,}465}$ / $\boldsymbol{99.066\%}$** | **$\boldsymbol{34{,}026}$ / $\boldsymbol{99.086\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{30\%}$** | **$\boldsymbol{42{,}181}$ / $\boldsymbol{30.350\%}$** | **$\boldsymbol{40{,}892}$ / $\boldsymbol{34.290\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{90\%}$** | **$\boldsymbol{13{,}130}$ / $\boldsymbol{90.690\%}$** | **$\boldsymbol{16{,}195}$ / $\boldsymbol{90.210\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{95\%}$** | **$\boldsymbol{9{,}113}$ / $\boldsymbol{95.190\%}$** | **$\boldsymbol{10{,}381}$ / $\boldsymbol{96.600\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{99\%}$** | **$\boldsymbol{3{,}603}$ / $\boldsymbol{99.040\%}$** | **$\boldsymbol{5{,}843}$ / $\boldsymbol{99.370\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{30\%}$** | **$\boldsymbol{89{,}893}$ / $\boldsymbol{32.742\%}$** | **$\boldsymbol{77{,}210}$ / $\boldsymbol{31.104\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{90\%}$** | **$\boldsymbol{15{,}637}$ / $\boldsymbol{90.234\%}$** | **$\boldsymbol{22{,}095}$ / $\boldsymbol{90.198\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{95\%}$** | **$\boldsymbol{7{,}517}$ / $\boldsymbol{95.441\%}$** | **$\boldsymbol{13{,}622}$ / $\boldsymbol{95.146\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{99\%}$** | **$\boldsymbol{2{,}034}$ / $\boldsymbol{99.158\%}$** | **$\boldsymbol{5{,}545}$ / $\boldsymbol{99.051\%}$** |

*Table 14. Degree varies at fixed label length per edge. Cells give the highest observed $\mathrm{QPS}$ / achieved recall at each floor without interpolation.*

At the $30\%$ floor, $\mathrm{N32}$ uses less storage and delivers higher measured throughput on all three datasets. At $99\%$, $\mathrm{N64}$ leads on all three. $\mathrm{SIFT}$ and $\mathrm{GloVe}$ have identical record sizes. At $95\%$, the smaller graph is faster on $\mathrm{SIFT}$, whereas the higher degree increases throughput on $\mathrm{GloVe}$ from $7517$ to $13622$ $\mathrm{QPS}$. The value of scanning extra edges depends on the data distribution.

![Figure 6.](figures-zh/gaussian-high-recall.png)

*Figure 6. Throughput at high achieved recall. Each degree has its own curve. Filled markers identify measured Pareto points and open markers show other configurations. External curves are historical references from separate campaigns.*

### 7.12. Adding lower-bound reranking after $\mathrm{QuIVer}$ navigation

Our search reuses the center dot product to compute a bound during expansion. If navigation supplies only a shortlist, can the savings in exact scoring still cover the additional reads and computation needed to derive bounds afterward?

The search retains two-bit $\mathrm{QuIVer}$ navigation \[[14][R14]\] and combines a dot product estimated from two-bit query and neighbor codes with reconstructed norms to rank by approximate squared distance. Only after candidate selection do the two extensions read a separate $\mathrm{SQ8}$ representation to compute reranking bounds. This control uses no Gaussian edge labels. All three policies use the same graph and shortlist of size $B_q$ ranked by two-bit score. Native reranking scores all of them at full precision. Our two local extensions order and prune by lower bound ($\mathrm{OLP}$) or score the first $12$ candidates and check all remaining bounds ($\mathrm{P12}$). We issue the first $1000$ queries on each of $\mathrm{DBpedia}$, $\mathrm{Cohere}$ and $\mathrm{GloVe}$ individually and rotate policy order over three repetitions.

| **Dataset** | **$B_q$** | **Extra B/node** | **FP32** | **OLP** | **P12** | **Rerank share** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{48}$** | **$\boldsymbol{1600}$** | **$\boldsymbol{5{,}486}$** | **$\boldsymbol{5{,}541}$** | **$\boldsymbol{5{,}648}$** | **$\boldsymbol{13.15\%}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{128}$** | **$\boldsymbol{832}$** | **$\boldsymbol{2{,}064}$** | **$\boldsymbol{2{,}059}$** | **$\boldsymbol{2{,}074}$** | **$\boldsymbol{8.01\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{7{,}552}$** | **$\boldsymbol{192}$** | **$\boldsymbol{65}$** | **$\boldsymbol{68}$** | **$\boldsymbol{69}$** | **$\boldsymbol{6.07\%}$** |

*Table 15. Three reranking strategies on $\mathrm{QuIVer}$ at the $99\%$ floor. Throughput is in $\mathrm{QPS}$. The final column measures the native reranking share in a separate instrumented pass.*

Achieved recalls are $99.00\%$, $99.06\%$ and $99.02\%$, respectively. Ordered results match within every row. On $\mathrm{GloVe}$, OLP reduces original vector evaluations from $7552$ to $12.44$ per query and improves throughput by $4.23\%$. Direct reranking takes only $6.07\%$ of total time. All arms still expand about $7560$ nodes per query. The cost of another resident representation must be weighed against the fraction of time available to save. Holding $\mathrm{QuIVer}$ navigation fixed cannot separate topology and encoding effects across systems.

### 7.13. Navigation bytes, resident memory and throughput across systems

The previous experiment kept QuIVer navigation fixed and varied reranking. We now let each system run its own navigation and reranking and account for the data each retains. Table 16 compares our $\mathrm{N64}$ quantized graph (QG) against $\mathrm{QuIVer}$ on their respective graphs. The former stores a local code per outgoing edge. The latter stores one code per vector at two bits per coordinate. We used the $\mathrm{TriviumDB}$ implementation of $\mathrm{QuIVer}$ with $m=32$, construction width $128$ and pruning factor $1.2$. We relaxed the degree check at load time to $128$ to retain all generated edges. Both systems used the same normalized vectors and query order. We ran the former first and rotated the three variants in Table 15. Each repetition included a warm-up and five timed passes. We report the median of three repetition maxima.

| **Dataset** | **Navigation B/node** | **RSS (GiB)** | **QPS** | **Recall** |
| :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{10{,}624\,/\,712}$** | **$\boldsymbol{1.63\,/\,0.65}$** | **$\boldsymbol{9{,}375\,/\,5{,}486}$** | **$\boldsymbol{99.020\%\,/\,99.000\%}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{4{,}736\,/\,772}$** | **$\boldsymbol{7.53\,/\,3.59}$** | **$\boldsymbol{23{,}515\,/\,2{,}064}$** | **$\boldsymbol{99.040\%\,/\,99.060\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{3{,}072\,/\,328}$** | **$\boldsymbol{4.17\,/\,0.82}$** | **$\boldsymbol{5{,}905\,/\,65}$** | **$\boldsymbol{99.040\%\,/\,99.020\%}$** |

*Table 16. System comparison at the $99\%$ floor. Each pair reports QG / $\mathrm{QuIVer}$ (relaxed degree check at load time). Navigation bytes cover the fixed node record or the graph and quantized rows per node. Both exclude original vectors, external ID maps, entry routing and shared models.*

For Table 16 we loaded each index in a separate process and sampled memory after $1{,}000$ queries at the stated setting. We report medians over three loads. This experiment uses separate system drivers and includes input validation buffers. Table 12 and Table 16 therefore have different memory baselines. Both report residency after querying.

On $\mathrm{Cohere}$ the additional representation in Table 15 raises the $\mathrm{QuIVer}$ record from $772$ to $1604$ bytes per node, still below the $4736$ bytes of QG. The latter serves $23{,}515$ queries per second against $2074$ for the fastest of the three $\mathrm{QuIVer}$ variants. Across all three datasets the system with per-edge codes delivers higher throughput, while the system sharing one code per vector uses less memory. Graphs, construction budgets, implementations and achieved recalls differ, so the comparison cannot isolate the effect of coding alone.

### 7.14. Block and edge corrections under the same storage budget

Even on the same graph, the value of extra bytes depends on where the index uses them. On an $\mathrm{N64}$ graph, the two rank-$8$ corrections occupy $40$ payload bytes and $24$ reserved bytes per node. The same space can hold one byte per edge slot. We compare three allocations with identical record lengths, basis sizes, ordered edges, mixing coefficients and coordinate codebooks. All reuse the center dot product. The affine baseline saves $64$ bytes per node.

- **Neighborhood basis.** Section 5 learns eight directions from block mean displacements and stores one coefficient vector per block.
- **PCA basis.** We draw $1{,}024$ database vectors uniformly, subtract their sample mean and take the leading eight principal components. Each block still projects its own mean displacement. The two training samples need not contain the same rows.
- **Per-edge correction.** We keep the affine center and use the neighborhood basis to refine each edge codeword vector. For a nonzero residual, we select the largest absolute component of $U^T(t/\beta-w)$. Three bits identify its axis and five encode a signed level. We round in steps of $\sqrt{d_{\mathrm{enc}}}/32$ and clip to $[-16,15]$. We add the decoded correction to $w$ and recalibrate $\beta$ as in Section 5.2. We skip correction for a zero residual or a nonpositive recalibration denominator. Each edge selects one of eight shared query projections.

**Low-rank correction selection per index.** We also compare two rules for choosing between the affine center and the neighborhood basis. Each dataset gets one decision and all queries use the selected index.

The first rule uses only the database. We sample $2{,}048$ graph nodes uniformly and denote their nonempty adjacency blocks by $\mathcal B$. Section 5.3 gives $\lVert U^T\delta_B\rVert^2$ as the recoverable energy per edge before rounding. Multiply this and the original mean energy $\mathcal E_B(a_0)$ by the actual block size $|B|$. Dividing the two totals gives the fraction of energy removable across the sample.

$$
\eta=\frac{\sum_{B\in\mathcal B}|B|\,\lVert U^T\delta_B\rVert^2}
{\sum_{B\in\mathcal B}|B|\,\mathcal E_B(a_0)}.
$$

We enable the neighborhood basis when $\eta>1/s_{\mathrm{lab}}$, where $s_{\mathrm{lab}}$ is the number of label bytes per edge from Section 3.2. At rank $8$ a full block allocates $32$ bytes for $32$ edges, including $12$ reserved bytes. The extra byte per edge divided by the label bytes gives this threshold. This heuristic does not model scan time.

The second rule compares two encodings on calibration queries. We retain the neighborhood basis if the geometric mean of its throughput ratios over the three settings in Table 11 exceeds $1.01$ and distance-tolerance recall drops by at most $0.2$ percentage points at each setting. Otherwise we retain affine centers. Calibration requires both encodings. Deployment stores only the selected one. We report the test measurements of the selected index.

**Evaluation split.** For each dataset, we sample $20\%$ of query rows for calibration and include any duplicate vectors in that split. We freeze both choices before timing the remaining $18{,}399$ queries. These include $7{,}999$ on $\mathrm{SIFT}$, $8{,}000$ on $\mathrm{GloVe}$ and $800$ on each other dataset. Calibration uses one load and testing uses three loads per arm. Each setting receives one warmup and five timed passes per load. We aggregate single-thread throughput as in Section 6.2. This split isolates the encoding decision within this experiment. Earlier search-parameter selection had used these queries.

| **Dataset** | **Bytes/node** | **Neighborhood** | **PCA basis** | **Per edge** |
| :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{SIFT}$** | **$\boldsymbol{3072}$** | **$\boldsymbol{-1.92\%\,/\,-0.015}$** | **$\boldsymbol{-1.81\%\,/\,+0.109}$** | **$\boldsymbol{-1.01\%\,/\,-0.039}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{5952}$** | **$\boldsymbol{+13.22\%\,/\,+0.012}$** | **$\boldsymbol{+13.29\%\,/\,-0.117}$** | **$\boldsymbol{+2.20\%\,/\,-0.096}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{3072}$** | **$\boldsymbol{-2.68\%\,/\,-0.040}$** | **$\boldsymbol{-2.31\%\,/\,-0.016}$** | **$\boldsymbol{-0.46\%\,/\,-0.097}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{4736}$** | **$\boldsymbol{-2.57\%\,/\,+0.458}$** | **$\boldsymbol{-3.11\%\,/\,+0.533}$** | **$\boldsymbol{-2.26\%\,/\,+0.217}$** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{10624}$** | **$\boldsymbol{-3.15\%\,/\,+0.067}$** | **$\boldsymbol{-3.23\%\,/\,+0.458}$** | **$\boldsymbol{-3.33\%\,/\,+0.221}$** |

*Table 17. All three corrections add 64 bytes per node to Global within each dataset. The bytes per node column gives the full corrected record size. Cells show throughput change and distance-tolerance recall change relative to affine centers. We report the geometric mean of three throughput ratios minus one and the mean recall difference in percentage points.*

On $\mathrm{GIST}$ both bases give higher throughput than the per-edge correction at the same byte budget. Their gains differ by about $0.07$ percentage points. In a post hoc check, the neighborhood basis $U$ and global basis $V$, both with orthonormal columns, have overlap $\lVert U^TV\rVert_F^2/8=0.844$, where $F$ denotes the Frobenius norm. This averages the squared projection lengths of the eight columns of $V$ onto the span of $U$. It ranges from $0$ for orthogonal subspaces to $1$ for identical subspaces. The training procedures found similar directions here. Recall at setting $3$ was $99.0125\%$ for the neighborhood basis and $98.9625\%$ for the global basis. A recall floor may separate the configurations even when their throughputs are close.

| **Dataset** | **$\boldsymbol{\eta}$** | **$\boldsymbol{1/s_{\mathrm{lab}}}$** | **Geometry** | **Calibration** |
| :---: | :---: | :---: | :---: | :---: |
| **$\mathbf{SIFT}$** | **$\boldsymbol{3.62\%}$** | **$\boldsymbol{3.12\%}$** | **$\boldsymbol{8\,/\,-1.92\%}$** | **$\boldsymbol{0\,/\,+0.00\%}$** |
| **$\mathbf{GIST}$** | **$\boldsymbol{12.08\%}$** | **$\boldsymbol{1.56\%}$** | **$\boldsymbol{8\,/\,+13.22\%}$** | **$\boldsymbol{8\,/\,+13.22\%}$** |
| **$\mathbf{GloVe}$** | **$\boldsymbol{1.47\%}$** | **$\boldsymbol{3.12\%}$** | **$\boldsymbol{0\,/\,+0.00\%}$** | **$\boldsymbol{0\,/\,+0.00\%}$** |
| **$\mathbf{Cohere}$** | **$\boldsymbol{4.54\%}$** | **$\boldsymbol{2.08\%}$** | **$\boldsymbol{8\,/\,-2.57\%}$** | **$\boldsymbol{0\,/\,+0.00\%}$** |
| **$\mathbf{DBpedia}$** | **$\boldsymbol{6.64\%}$** | **$\boldsymbol{0.78\%}$** | **$\boldsymbol{8\,/\,-3.15\%}$** | **$\boldsymbol{0\,/\,+0.00\%}$** |

*Table 18. Each decision shows the selected rank and test throughput change relative to affine centers. Rank $0$ selects the baseline itself, giving zero change by definition.*

The geometry rule enabled correction on four datasets. Calibration selected the neighborhood basis only on $\mathrm{GIST}$. Of the two alternatives, geometry selected the faster one on two datasets and calibration on all five, using the geometric mean of the three test throughput ratios. On $\mathrm{SIFT}$, projection removes about $3.62\%$ of residual energy, above the $3.125\%$ storage threshold, yet test throughput fell by $1.92\%$. Comparing energy and storage alone misses the cost of extra work per expansion. Calibration constrains recall relative to the affine baseline. At setting $1$ on $\mathrm{Cohere}$, affine centers delivered $37{,}957$ queries per second against $36{,}482$ with the neighborhood basis. Recall was $88.65\%$ and $90.2125\%$, respectively. A deployment requiring at least $90\%$ recall must also select search parameters under that constraint.

### 7.15. Throughput across graphs built independently at different degrees

The previous coding comparisons held the graph fixed. Spreading the same label budget over more edges also changes which neighbors the builder selects. We build each degree independently to retain that effect. On the original fixed graph the wider layout was faster in all seven retrospective comparisons where both degrees reached the floor. This changes when we give the smaller graph its own edges and freeze the choices. Figure 7 shows every attempt. With the empirical rule both met the floor on only six of 18 pairs. All six favored the wider layout. Requiring an additional $0.3$ percentage points in calibration produced 13 eligible pairs. Eight favored the wider layout. The statistical test retained 12 pairs, split six to six. The rules change both the settings and which comparisons remain possible.

![Figure 7.](figures-zh/rebuild.png)

*Figure 7. Throughput of 64 short codes divided by that of 32 long codes. Each row shows seeds 47, 113 and 251 from top to bottom. The three rules in Section 6.4 select a separate margin per layout. A cross shows a measured ratio with a missed recall floor. A dash indicates that at least one layout lacked an eligible setting. All panels share the same logarithmic scale.*

**Matching achieved recall.** The $95\%$ floor admits substantial differences. For example, with the extra allowance, GloVe seed 47 achieved $97.871\%$ with long codes and $96.816\%$ with short codes. The short-code layout was $37.4\%$ faster. Table 19 compares the same indexes after searching for similar recall on new queries. At $95.127\%$ and $95.146\%$ the difference fell below one percent. The query sample also changed. The two measurements cannot isolate the effect of changing the margin alone.

| **Dataset** | **Pair** | **32 long** | **64 short** | **Gap (pp)** | **QPS ratio** | **Matched** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **47** | **73,093 / 95.430%** | **54,864 / 95.552%** | **+0.122** | **0.751** | **Yes** |
| **SIFT** | **113** | **72,498 / 95.352%** | **56,544 / 95.391%** | **+0.039** | **0.780** | **Yes** |
| **SIFT** | **251** | **71,887 / 95.493%** | **55,789 / 95.342%** | **-0.151** | **0.776** | **Yes** |
| **GIST** | **47** | **13,111 / 94.644%** | **15,872 / 94.839%** | **+0.195** | **1.211** | **No** |
| **GIST** | **113** | **12,368 / 95.186%** | **15,846 / 95.068%** | **-0.117** | **1.281** | **Yes** |
| **GIST** | **251** | **12,965 / 95.063%** | **15,773 / 95.254%** | **+0.190** | **1.217** | **Yes** |
| **GloVe** | **47** | **19,816 / 95.127%** | **19,658 / 95.146%** | **+0.020** | **0.992** | **Yes** |
| **GloVe** | **113** | **19,979 / 95.132%** | **19,034 / 95.459%** | **+0.327** | **0.953** | **No** |
| **GloVe** | **251** | **19,428 / 95.117%** | **19,024 / 95.376%** | **+0.259** | **0.979** | **No** |

*Table 19. Independent builds at a target of $95.5\%$. Each pair is identified by the random seed used to build both graphs. Cells show QPS / achieved recall. The gap subtracts the 32-slot recall from the 64-slot recall in percentage points. Ratios divide the 64-slot rate by the 32-slot rate. The final column applies both criteria from Section 6.4.*

**Effect of degree on expansion count and cost.** Section 3's accounting identity separates the number of expansions from amortized time per expansion. Across the three SIFT pairs the wider layout raised both, by $15.9$–$19.7\%$ and $10.6$–$11.3\%$, respectively. Across the two matched GIST pairs it cut expansions by $26.5$–$31.1\%$, enough to cover the $11.9$–$13.3\%$ higher amortized cost. All three loads per matched seed gave the same direction on SIFT and GIST. On the one matched GloVe pair, $15.5\%$ fewer expansions and $19.3\%$ higher amortized cost almost canceled. Load-level ratios ranged from $0.977$ to $1.018$.

**Choosing under a cap.** The larger limit fits all four Gaussian layouts. The tighter limit admits only the two 32-slot layouts. The long 32-slot and short 64-slot files occupied about $219/258$, $910/947$ and $211/251$ MiB on SIFT, GIST and GloVe. Screening and auditing all settings cost $8.3$–$25.5$ seconds of aggregate query time per dataset and seed, including screening warmup and excluding loading and ground truth. This cost is paid before serving queries.

| **Cap** | **Rule** | **Chosen** | **Pool** | **Timed** | **Unseen** | **Official** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tight** | **Mean** | **15** | **14** | **13** | **14** | **15** |
| **Tight** | **+0.3 pp** | **14** | **14** | **14** | **14** | **14** |
| **Tight** | **Test** | **12** | **12** | **12** | **12** | **12** |
| **Larger** | **Mean** | **18** | **13** | **13** | **13** | **18** |
| **Larger** | **+0.3 pp** | **15** | **15** | **15** | **15** | **15** |
| **Larger** | **Test** | **15** | **15** | **15** | **15** | **15** |

*Table 20. Each row has 18 opportunities across three datasets, three seeds and two recall floors. Chosen counts settings returned by the rule. The next four columns count chosen settings meeting the floor on the finite pool, the timing split, the $7696$ non-audit queries within the pool and the official queries. The timing split is part of the non-audit set. Counts across columns overlap.*

The empirical rule at the larger limit picked a setting in every case, but missed five times on the timing split. Both stricter rules passed all 15 decisions they made and abstained on GloVe at $99\%$ for all three seeds. At the tighter limit the simple allowance covered two more cases than the simultaneous test. The finite-pool guarantee has a coverage cost. One official GIST query exactly matched a database row. Removing it changes the same seed-251 decision at the $99\%$ floor under both caps, reducing empirical-rule successes on official queries to 14 and 17 respectively. No other cap-level decision changes.

### 7.16. Effects of edge selection and code length on query performance

The two layouts differ in both edges and code length. To separate these effects, we vary code length on fixed edges and compare edge sets at a fixed code length. We repeated the comparison in a six-layout experiment on the same queries, retaining the two frozen margins and applying the same bisection procedure separately to the other layouts. Each of three loads used a fresh random order. Two additional controls encode the same adjacency lists with local RaBitQ at one bit per transformed coordinate, keeping the router, compact center and terminal verification. We impose no file limit here. This comparison isolates changes within the implementation. It reuses the queries from Table 19 and provides no additional independent builds.

| **Numerator / denominator** | **SIFT** | **GIST** | **GloVe** |
| :---: | :---: | :---: | :---: |
| **64 short / 32 long** | **3 · 0.775 · 1.175** | **2 · 1.250 · 1.041** | **1 · 0.973 · 1.195** |
| **32 long / 32 short** | **2 · 1.110 · 1.287** | **1 · 0.829 · 1.273** | **1 · 1.105 · 1.302** |
| **64 short / 32 short** | **1 · 0.827 · 1.513** | **1 · 1.010 · 1.326** | **2 · 1.084 · 1.556** |
| **64 short / affine** | **3 · 1.095 · 1.024** | **2 · 1.143 · 1.007** | **2 · 1.019 · 1.025** |
| **32 long / 32 RaBitQ** | **3 · 1.140 · 1.335** | **1 · 1.020 · 1.007** | **1 · 1.396 · 1.353** |
| **64 short / 64 RaBitQ** | **0 · — · —** | **2 · 1.260 · 0.711** | **3 · 1.334 · 1.025** |

*Table 21. Each cell gives the number of matched seeds out of three, median paired QPS ratio and median paired complete-file size ratio. A ratio above one means higher throughput or more bytes for the numerator. Short and long denote rank-eight Gaussian codes. The affine control uses 64 short codes without displacement.*

**Width, degree and displacement.** At degree 32, longer codes won both matched SIFT pairs but lost the only matched GIST pair. Holding the short code fixed, doubling the degree on GIST changed throughput by only $1.0\%$ in the one matched pair. Thus the wider graph's lead over 32 long codes on GIST cannot be attributed to degree alone. At degree 64, displacement improved median throughput in all seven matched comparisons against affine centers. Six favored displacement on every load. The gain ranged from $0.5\%$ to $14.4\%$. Two of seven matched or exceeded the observed recall of the affine control. This comparison retunes each layout. The fixed-margin comparison in Table 11 answers a different question.

**Two paths to higher throughput.** At degree 64 on GIST, four bits per eight coordinates halve the label payload relative to one bit per coordinate. The complete file was $28.9\%$ smaller. The two matched short-code searches expanded $9.2\%$ and $11.3\%$ more nodes, yet amortized time per expansion fell by about $28\%$, yielding $25$–$27\%$ higher throughput. On GloVe, four bits per four coordinates leave label length unchanged. The file grew by $2.5\%$, and amortized cost rose by $11.6$–$14.9\%$. Expansions fell by $32.1$–$34.7\%$, enough to raise throughput by $31.9$–$35.0\%$. No degree-64 SIFT pair met the recall-gap criterion. At degree 32, the Gaussian layout had slightly lower recall in all five matched pairs. Nominal label length alone cannot predict either time per expansion or search length.

**Recall gaps on new queries.** We froze the $54$ margins and drew another $32{,}768$ distinct queries per dataset from training rows unused in this rebuild study, excluding the official queries. We measured recall only. For each dataset we resampled queries in pairs across all layouts and seeds $4000$ times. We used pointwise $95\%$ percentile intervals, requiring both recall lower endpoints to reach $95\%$ and the entire gap interval to lie within $\pm0.25$ percentage points. This sensitivity check conditions on the built indexes. It gives no joint confidence statement or interval for throughput.

On the $2048$ timing queries none of the nine degree pairs cleared this interval check. On the larger sample, six met the point criteria and four passed the interval check. The four also matched in Table 19. They were SIFT seeds $113$ and $251$, GIST seed $113$ and GloVe seed $47$. Among the timing matches in Table 21, five of seven displacement comparisons and four of five degree-64 comparisons against RaBitQ passed the larger recall check. The latter four comprise both GIST matches and two GloVe matches, with throughput ratios of $1.25$–$1.35$ on the original timing split. The most reproducible observation is that the same degree can yield a faster scan on one workload and a shorter search on another. The evidence for any universal degree choice is weak.

![Figure 8.](figures-zh/intervals.png)

*Figure 8. Fresh-sample recall differences for 64 short LowRank codes against three controls. Bars are pointwise $95\%$ paired bootstrap intervals. The shaded band marks the allowed gap. Both recall lower endpoints must also reach $95\%$. Green circles additionally met the original timing-split criteria. Each row identifies a dataset and graph seed.*

### 7.17. Degree and code length on full databases

The smaller graphs let us vary topology and code length separately. We now ask whether the same allocation of label bytes pays off on the full databases. With equal label capacities, $4$ of $12$ comparisons on full databases met the recall gate. The wider layout won twice and lost twice. The direction reversed on SIFT. At the $95\%$ floor, widening increased mean expansions by $0.7\%$ and amortized time per expansion by $11.7\%$, reducing throughput by $11.1\%$. At $99\%$, amortized time still rose by $11.3\%$, but expansions fell by $12.5\%$ and throughput rose by $2.7\%$. In both cases the wider process used about $17.7\%$ more resident memory. A label budget constrains only part of the index.

| **Dataset** | **Floor** | **32 long** | **64 short** | **64 RaBitQ** | **vs 32 long** | **vs RaBitQ** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **95%** | **42,396 / 96.220** | **37,674 / 96.154** | **35,576 / 95.985** | **0.889** | **1.059** |
| **SIFT** | **99%** | **20,412 / 99.454** | **20,957 / 99.459** | **19,107 / 99.390** | **1.027** | **1.097** |
| **GIST** | **95%** | **3,985 / 94.733†** | **6,302 / 95.133** | **5,084 / 94.933†** | **—** | **—** |
| **GIST** | **99%** | **2,327 / 96.120†** | **2,157 / 98.587†** | **1,540 / 98.653†** | **—** | **—** |
| **GloVe** | **95%** | **4,586 / 92.795†** | **4,845 / 95.005** | **4,626 / 93.204†** | **—** | **—** |
| **GloVe** | **99%** | **4,586 / 92.795†** | **4,845 / 95.005†** | **4,626 / 93.204†** | **—** | **—** |
| **Cohere** | **95%** | **26,728 / 95.000** | **28,132 / 95.080** | **24,960 / 94.707†** | **1.053** | **—** |
| **Cohere** | **99%** | **8,697 / 98.680†** | **12,409 / 99.333** | **11,610 / 99.133** | **—** | **1.069** |
| **DBpedia** | **95%** | **15,482 / 94.613†** | **15,608 / 96.307** | **13,127 / 95.867** | **—** | **—** |
| **DBpedia** | **99%** | **4,744 / 98.773†** | **7,628 / 98.907†** | **5,097 / 98.907†** | **—** | **—** |
| **BIGANN** | **95%** | **25,865 / 95.453** | **24,415 / 95.347** | **24,029 / 95.107** | **0.944** | **1.016** |
| **BIGANN** | **99%** | **9,780 / 99.440** | **12,378 / 99.160** | **11,798 / 99.253** | **—** | **1.049** |

*Table 22. Locked full-database points. Both Gaussian layouts use rank 8. The three operating points give QPS and achieved recall in percent for degree 32 with long Gaussian codes, degree 64 with short Gaussian codes and local RaBitQ on the latter graph. † marks a miss. The last two columns divide degree-64 short-code throughput by the named control only for matched pairs.*

**Holding the graph fixed.** At degree $64$, corrected short Gaussian codes outperformed RaBitQ at all $5$ matched points. Among the other $7$ pairs, at least one side missed the floor in $6$ and the gap was too large in $1$. Only SIFT at $99\%$ had a resampled recall gap interval entirely within the tolerance band among the matches. At degree $32$, the short codes won two of three matches and lost $6.2\%$ on BIGANN at $99\%$. Holding the degree at $64$ and the short Gaussian code length fixed, rank $8$ gained $2.7\%$ to $10.3\%$ over affine centers in four matched comparisons across SIFT, GIST and BIGANN. Section 7.9 holds the search parameters fixed. Separate calibration here tests the performance attainable with each representation.

**Two ways to save time.** At $99\%$ on Cohere, the Gaussian arm expanded $33.5\%$ more nodes than RaBitQ and spent $29.9\%$ less amortized time per expansion. By Section 3.3 the query time ratio was about $1.335\times0.701=0.936$, yielding $6.9\%$ more throughput. At the same floor on BIGANN, expansions fell by $9.4\%$ while amortized time rose by $5.2\%$, yielding a $4.9\%$ gain. Cohere benefited from cheaper expansions and BIGANN from fewer expansions. The amortized measure spreads all query stages over expansions and cannot isolate the scan kernel.

![Figure 9.](figures-zh/encoder-scale.png)

*Figure 9. Throughput change for corrected short Gaussian codes relative to local one-bit RaBitQ on the same graph. The left and center panels separate calibration and evaluation. The right panel reuses queries. Gray cells mark a missed floor or an excessive recall gap.*

**Relaxing the expansion budget.** To look for comparable operating points where calibration failed, we raised the cap to $8{,}192$ and retuned and timed both arms on the same first $1{,}000$ queries per database. All $12$ pairs matched and the Gaussian arm was faster in $11$. Table 23 decomposes the changes at high recall. On GIST, Cohere and DBpedia, halving the label rate accompanied a $27.5\%$ to $32.4\%$ reduction in resident memory. On GloVe the labels were equally long and most of the gain came from fewer expansions. On BIGANN the reduction in expansions fell short of the increase in amortized cost. Both the budget and sample changed. This diagnostic cannot isolate the effect of the cap and is excluded from the held-out results in Table 22.

| **Dataset** | **Gaussian** | **RaBitQ** | **Expansions** | **Time per step** | **RSS** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **19,573 / 99.300** | **16,866 / 99.300** | **-12.0%** | **-2.1%** | **+2.4%** |
| **GIST** | **1,716 / 99.300** | **1,114 / 99.300** | **-6.7%** | **-30.4%** | **-29.0%** |
| **GloVe** | **2,569 / 99.300** | **1,829 / 99.300** | **-31.7%** | **+4.2%** | **+2.5%** |
| **Cohere** | **13,165 / 99.280** | **10,104 / 99.310** | **+6.4%** | **-27.9%** | **-27.5%** |
| **DBpedia** | **4,644 / 99.300** | **3,222 / 99.300** | **+3.1%** | **-32.7%** | **-32.4%** |
| **BIGANN** | **11,882 / 99.300** | **11,971 / 99.300** | **-4.1%** | **+5.1%** | **+2.4%** |

*Table 23. Diagnostic at the 99% floor. The first two operating points give QPS and achieved recall in percent. The last three columns report changes in mean expansions, amortized time per expansion and process RSS for LowRank relative to RaBitQ.*

### 7.18. Selecting an encoding from database samples before construction

The comparisons above require building multiple indexes. To see whether some of that cost can be avoided, we try to predict the choice from database samples alone. We sampled $4{,}096$ database vectors per corpus. For $384$ centers we measured neighborhood distance spread, residual energy, the fraction of block displacement energy retained at rank $8$ and reconstruction distortion. A signed discrete cosine transform and small synthetic codebooks provided inexpensive proxies. Using the 100,000-vector three-seed study in Section 7.16, we fitted ridge regression to log query time centered within each database across six configurations. We excluded the target corpus from training and excluded SIFT for BIGANN. Predictions were frozen before full-scale query calibration.

At $95\%$, the predicted fastest configuration reached the floor on $3/6$ databases. A fixed choice of degree $64$, rank $8$ and short Gaussian codes reached it on $6/6$ and retained $96.4\%$ of the best eligible throughput on average. Scoring misses as zero, the predictor retained $46.4\%$. Building and measuring its top three choices and taking the fastest eligible one would retain $99.2\%$. This is an upper bound on shortlist coverage with additional measurements. The predictor learned relative latency on at most three development corpora and lacked a model of recall feasibility.

At $99\%$, all six locked settings missed on GIST and GloVe. The predicted choice succeeded on two of the other four databases. We extrapolated from about $95.5\%$ to $99\%$ without retraining. In a separate two-pass GloVe build, mean degree at a cap of $64$ rose from $35.47$ to $59.99$. At the $95\%$ floor, corrected short codes went from $4{,}845$ to $10{,}328$ QPS. Achieved recalls differed by $0.56$ percentage points, and both build threads and search parameters changed. A missed locked point establishes a failure of that choice only.

### 7.19. System comparisons at similar resident memory

The label budget accounts for only part of each index. Comparing systems also requires counting original vectors, graph storage and query workspaces. We imposed admission ceilings of $1.65$ GiB on SIFT and $1.80$ GiB on GloVe. We sampled process RSS at the end of each warmed setting and used the maximum observed value, including original vectors, index, runtime and buffers. Strict pairs also require the larger RSS divided by the smaller to be at most $1.05$ and the recall gate of Section 6.5 to hold. We ran builds serially with $32$ workers configured, including input and serialization in wall time. Queries remained single-threaded.

For these budgets we built a separate compact index with degree $32$, $b=8$ and rank $8$. SIFT uses one build pass and a cap of $512$ expansions. GloVe uses two passes and $8{,}192$ expansions. HNSW-RaBitQ uses $M=101$, seven bits, construction width $202$ and a $32$-item rerank. SymphonyQG uses degree $32$, construction width $400$ and three iterations. Upstream QuIVer uses $M=16$, construction width $128$ and reranking up to the search width. Larger pilot values of $M$ failed the static scorer's graph check. QuIVer builds on unit directions for SIFT and scores Euclidean distances on the original vectors. GloVe uses unit vectors. Maximum search widths for the three baselines are $1{,}536$, $2{,}048$ and $1{,}024$, respectively.

| **Dataset** | **System** | **Build (s)** | **Peak** | **RSS** | **95%** | **99%** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **QG** | **25.80** | **1.54** | **1.426** | **27,715 / 96.061** | **13,511 / 99.462** |
| **SIFT** | **HNSW-RaBitQ** | **25.23** | **1.43** | **1.425** | **9,300 / 96.123** | **4,780 / 99.386** |
| **SIFT** | **SymphonyQG** | **31.94** | **4.50** | **1.440** | **27,275 / 96.541** | **12,483 / 99.480** |
| **SIFT** | **QuIVer** | **14.46** | **1.83** | **0.950** | **587 / 58.863†** | **587 / 58.863†** |
| **GloVe** | **QG** | **60.69** | **1.78** | **1.604** | **3,997 / 95.463** | **656 / 99.288** |
| **GloVe** | **HNSW-RaBitQ** | **64.20** | **2.02** | **1.564** | **1,202 / 95.546** | **307 / 99.230** |
| **GloVe** | **SymphonyQG** | **57.21** | **5.08** | **1.578** | **1,316 / 95.638** | **703 / 97.248†** |
| **GloVe** | **QuIVer** | **17.40** | **1.76** | **0.992** | **608 / 87.454†** | **608 / 87.454†** |

*Table 24. QG denotes the LowRank configuration of our quantized graph. Unlike Table 16, this comparison retains the upstream degree check in QuIVer. Build time is in seconds. Build peak and query RSS are in GiB. The last two columns give QPS and achieved recall in percent. † marks a miss. Both QuIVer targets selected the same setting.*

Of $12$ external comparisons, $6$ met the strict criteria. Throughput relative to HNSW-RaBitQ ranged from $2.14$ to $3.33$ times across four points. Relative to SymphonyQG it was $1.08$ times on SIFT at $99\%$ and $3.04$ times on GloVe at $95\%$. Only the three matches at $99\%$ had recall gap intervals entirely within the tolerance band. QuIVer used less memory. Even after lowering the GloVe floor to $85\%$, recalls were $85.668\%$ and $85.366\%$, a gap of $0.30125$ percentage points before rounding. The RSS ratio also exceeded $1.05$. Table 24 leaves speed at matched memory against QuIVer unresolved.

### 7.20. Encoding comparisons on fixed edges and independent graph builds

The system comparison changes both construction and query execution. To isolate coding, we return to one implementation, fix the edges within each graph and check whether differences recur across seeds.

Table 24b shows throughput near each recall target at degree cap 64. Entries in a row may come from different graphs. We compute wins and speedups only within the same graph.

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

*Table 24b. QPS / achieved Recall@10 at the nearest observed recall for each code. RaBitQ on GIST (90%), LowRank on Cohere (95%) and Global on DBpedia (99%) fall below target.*

Table 25 summarizes within-graph pairs at the 95% and 99% floors. Each pair compares methods on one adjacency list. Replacing local RaBitQ changes the representation and scoring kernel together. Comparing LowRank with Global holds the Gaussian codebook and label rate fixed.

| **Database** | **Floor** | **Global / RaBitQ** | **LowRank / RaBitQ** | **LowRank / Global** |
| :---: | :---: | :---: | :---: | :---: |
| **SIFT** | **95%** | **2/0 · —** | **3/1 · 1.068×** | **2/2 · —** |
| **SIFT** | **99%** | **3/3 · 1.035×** | **3/3 · 1.126×** | **3/3 · 1.099×** |
| **GloVe** | **95%** | **3/2 · 1.299×** | **3/3 · 1.363×** | **3/3 · 1.037×** |
| **GloVe** | **99%** | **3/3 · 1.262×** | **3/3 · 1.334×** | **3/3 · 1.057×** |
| **BIGANN** | **95%** | **1/0 · —** | **2/0 · —** | **2/0 · —** |
| **BIGANN** | **99%** | **3/1 · 1.054×** | **3/1 · 1.072×** | **2/2 · —** |
| **GIST** | **95%** | **1/0 · —** | **1/0 · —** | **2/0 · —** |
| **GIST** | **99%** | **3/2 · 1.363×** | **3/2 · 1.463×** | **3/2 · 1.073×** |
| **Cohere** | **95%** | **1/0 · —** | **0/0 · —** | **0/0 · —** |
| **Cohere** | **99%** | **3/2 · 1.487×** | **3/2 · 1.395×** | **3/3 · 0.891×** |
| **DBpedia** | **95%** | **2/0 · —** | **1/0 · —** | **2/0 · —** |
| **DBpedia** | **99%** | **2/1 · —** | **2/2 · —** | **2/1 · —** |

*Table 25. Calibrated comparisons at degree cap 64. Each cell counts observed matches / interval passes across three graphs. A median QPS ratio follows only when all three meet the observed recall criteria.*

**Global versus local RaBitQ.** At 95% and 99% in Table 25, 27 of 36 pairs matched. One missed the floor and eight exceeded the gap limit. Global won 8 of 10 matches at 95% and 16 of 17 at 99%. Geometric mean gains were 17.3% and 26.4%, respectively, and 23.0% across all 27. Fourteen matches passed the interval check. On GIST, Cohere and DBpedia, 12 of 18 pairs matched and five passed the interval check. In all 12 matches, Global delivered higher QPS and used less resident memory than local RaBitQ. Median reductions in process RSS were 29.4%, 28.1% and 32.7%, respectively.

**LowRank.** Against local RaBitQ, LowRank won 26 of 27 matches at the two floors, with a geometric mean gain of 25.7%. Against Global it won 22 of 27, gaining 4.2%. Respectively 17 and 19 pairs passed the interval check. Each contrast had two floor misses and seven excessive gaps.

**Slower cases.** On the third DBpedia graph at 95%, LowRank and Global both reached 95.667% recall. LowRank expanded 1.84% more nodes and spent 3.08% more amortized time per expansion, reducing throughput by 4.75%. On the second BIGANN graph at 99%, Global and LowRank expanded 3.04% and 5.51% more nodes than RaBitQ and lost 3.76% and 8.03% in throughput. Recall was 99.400%, 99.733% and 99.533%, respectively. Neither comparison passed the interval check.

**Accounting for the difference.** Mean time per expansion includes a share of query preparation, routing and reranking. On DBpedia the counts were 30.81 versus 30.25 expansions and 12.36 versus 12.26 exact scores per query. Amortized time rose from 1.899 to 1.957 microseconds. On BIGANN, Global, LowRank and RaBitQ averaged 201.44, 206.28 and 195.50 expansions, respectively. Amortized time rose 0.84% for Global and 3.05% for LowRank relative to RaBitQ, while all three averaged about 11.66 exact scores. All three timing blocks agreed on the direction in each comparison. These counts explain the time difference at the measured settings. They do not isolate the cost of a kernel or establish which code wins at exactly equal recall.

**Sensitivity to the metric.** Using median or pooled throughput over all 15 passes preserved the win counts for the three contrasts. With strict ID recall in place of distance-tolerant recall and no retuning, Global won 15 of 18 matches against RaBitQ. LowRank won 18 of 19 against RaBitQ and 14 of 17 against Global. The number and composition of matches depend on the recall definition.

**Degree and codebook controls.** The initial experiment also compared degree caps at fixed label capacity. Of 36 pairs, 19 matched and 14 favored degree 64. At 95% all three SIFT graphs favored 32 long codes and all three GloVe graphs favored 64 short codes. This control and Table 26 retain the initial protocol and are separate from Table 25.

| **Database** | **Floor** | **Book, corrected** | **Book, affine** | **Rank, Gaussian** | **Rank, Hadamard** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **GIST** | **95%** | **1/0 · —** | **2/0 · —** | **3/0 · 1.112×** | **0/0 · —** |
| **GIST** | **99%** | **1/0 · —** | **0/0 · —** | **1/0 · —** | **0/0 · —** |
| **Cohere** | **95%** | **0/0 · —** | **0/0 · —** | **0/0 · —** | **0/0 · —** |
| **Cohere** | **99%** | **3/1 · 1.011×** | **3/1 · 0.986×** | **1/0 · —** | **2/0 · —** |
| **DBpedia** | **95%** | **0/0 · —** | **1/0 · —** | **0/0 · —** | **0/0 · —** |
| **DBpedia** | **99%** | **1/0 · —** | **2/1 · —** | **0/0 · —** | **1/0 · —** |
| **SIFT** | **95%** | **0/0 · —** | **0/0 · —** | **0/0 · —** | **0/0 · —** |
| **SIFT** | **99%** | **3/3 · 1.106×** | **3/3 · 1.128×** | **3/3 · 1.206×** | **3/3 · 1.231×** |

*Table 26. Degree 64 and block width 8. The first two contrasts divide Gaussian by Hadamard, the last two divide rank-eight by affine. Format follows Table 25. This codebook control uses the initial calibration targets.*

**Separating codebook and displacement.** On SIFT with half-bit labels, all four contrasts passed the pointwise interval check on all three graphs at 99%. Adding displacement raised median throughput ratios by 20.6% with Gaussian and 23.1% with Hadamard. Replacing Hadamard with Gaussian gave gains of 10.6% with displacement and 12.8% without. No SIFT pair matched at 95% in this layout, and absolute throughput at half a bit was lower than in the main one-bit SIFT configuration. On the three higher-dimensional databases, six of 18 codebook comparisons with displacement matched and Gaussian won just two. The separate gains on SIFT do not generalize to every dataset.

**Sources of ranking differences across experiments.** Tables 8b and 25 use different selection rules. Table 8b selects and reports the fastest qualifying settings on the same queries, allowing larger recall gaps. Table 25 uses a separate calibration split and filters pairs by achieved recall. Database sizes, code widths and build counts also differ. Pooling the win counts would obscure these differences.

**Separate 90% comparison.** With a 91% calibration target, 29 of 54 pairs matched and four passed the interval check. Against local RaBitQ, Global won 5 of 9 matches and LowRank won all 10. LowRank also won 7 of 10 matches against Global. Geometric mean gains were 8.5%, 15.1% and 2.2%. On the second and third BIGANN graphs, Global expanded 3.18% and 4.09% more nodes than RaBitQ and served 3.20% and 4.34% fewer queries per second. We keep these comparisons separate from the higher floors.

**Coverage and selection.** Of 108 pairs at 95% and 99%, 81 matched, 14 had gaps above 0.25 through 0.50 percentage points, eight had larger gaps and five missed a floor. The earlier settings and the exploratory searches that used evaluation recall remain in the numerical records. Neither contributes to the reported calibrated ratios.

**Metadata placement.** The encoding comparisons in Table 25 used metadata at the start of each block. To isolate the layout in Figure 2, we used one rank-8 index at each of 32 and 64 slots on each of the six databases. The new reader repacked the same snapshot once at load time, outside the query timer. We alternated layouts using the saved settings for the 95% and 99% floors on all queries, including calibration queries, without filtering by recall. Ordered IDs and scores, expansion counts and exact score counts agreed in all 24 pairs. Moving metadata to the tail changed throughput by a median of -0.39% (range -2.07% to +2.38%). The medians at 32 and 64 slots were +0.86% and -0.96%. This control isolates record packing.

### 7.21. Expansion count and amortized cost per expansion

At similar recall, we factor query time into expansion count and amortized time per expansion. We first fix the expansion count and then replay scans on the same nodes. All 60 combinations of three higher-dimensional databases, four budgets and five encodings reached their assigned expansion counts. In the 12 comparisons holding database and budget fixed, corrected half-bit Gaussian was 22.1% to 45.4% faster than RaBitQ. Corrected one-bit Gaussian was 2.4% to 6.4% slower. These comparisons allow recall to vary. Fixing expansion counts leaves occupied edge slots and terminal reads unconstrained.

| **Database** | **Bits · rank** | **Recall** | **Strict** | **QPS** | **Exact** | **RSS (GiB)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GIST** | **½ · 8** | **91.747%** | **89.707%** | **6,519** | **13.65** | **9.21** |
| **GIST** | **½ · 0** | **90.680%** | **88.493%** | **6,872** | **13.48** | **9.15** |
| **GIST** | **1 · 8** | **93.013%** | **91.067%** | **4,907** | **13.77** | **13.02** |
| **GIST** | **1 · 0** | **92.973%** | **90.907%** | **5,014** | **13.69** | **12.96** |
| **GIST** | **RaBitQ** | **93.013%** | **91.147%** | **5,054** | **13.68** | **12.97** |
| **Cohere** | **½ · 8** | **98.267%** | **97.627%** | **7,596** | **11.97** | **7.38** |
| **Cohere** | **½ · 0** | **98.027%** | **97.360%** | **7,856** | **11.98** | **7.32** |
| **Cohere** | **1 · 8** | **98.693%** | **98.147%** | **5,467** | **11.98** | **10.24** |
| **Cohere** | **1 · 0** | **98.653%** | **98.107%** | **5,646** | **11.98** | **10.18** |
| **Cohere** | **RaBitQ** | **98.640%** | **98.093%** | **5,724** | **11.99** | **10.18** |
| **DBpedia** | **½ · 8** | **99.235%** | **98.565%** | **4,546** | **12.69** | **15.63** |
| **DBpedia** | **½ · 0** | **99.305%** | **98.615%** | **4,661** | **12.68** | **15.57** |
| **DBpedia** | **1 · 8** | **99.375%** | **98.685%** | **3,086** | **12.70** | **23.18** |
| **DBpedia** | **1 · 0** | **99.350%** | **98.685%** | **3,170** | **12.70** | **23.12** |
| **DBpedia** | **RaBitQ** | **99.145%** | **98.435%** | **3,207** | **12.70** | **23.12** |

*Table 27. Each query expands 128 nodes. For Gaussian we give bits per transformed coordinate and rank, with zero for affine. Exact counts evaluations per query. DBpedia uses the additional 2,000 queries.*

At 128 expansions, corrected half-bit Gaussian changed recall relative to RaBitQ by −1.27, −0.37 and +0.09 percentage points on GIST, Cohere and DBpedia. Paired intervals were [−1.83, −0.72], [−0.68, −0.11] and [−0.06, +0.26]. On GIST, adding correction alone at half a bit gained 1.07 points of recall with interval [+0.48, +1.65], at a throughput cost of 5.1%. The gain in recall can pay for the displacement if it lets the search reach its target in fewer expansions.

| **Database** | **Bits · rank** | **Blocks** | **Gap error** | **Reversal** | **Miss** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **GIST** | **½ · 8** | **14,978** | **0.184** | **10.02%** | **36.87%** |
| **GIST** | **RaBitQ** | **14,978** | **0.142** | **8.01%** | **29.94%** |
| **GIST** | **1 · 8** | **14,978** | **0.114** | **6.37%** | **23.86%** |
| **Cohere** | **½ · 8** | **14,997** | **0.329** | **12.49%** | **36.03%** |
| **Cohere** | **RaBitQ** | **14,997** | **0.256** | **9.91%** | **28.83%** |
| **Cohere** | **1 · 8** | **14,997** | **0.198** | **7.86%** | **23.69%** |
| **DBpedia** | **½ · 8** | **40,000** | **0.234** | **9.24%** | **25.97%** |
| **DBpedia** | **RaBitQ** | **40,000** | **0.188** | **7.48%** | **20.73%** |
| **DBpedia** | **1 · 8** | **40,000** | **0.141** | **5.74%** | **16.52%** |

*Table 28. Replay on identical blocks. Gap error divides the RMS gap error by the RMS true gap over all unordered within-block pairs. A miss means the selected neighbor does not minimize the true score in that block.*

Replaying identical blocks, corrected half-bit Gaussian missed the best neighbor 5.24 to 7.20 percentage points more often than RaBitQ. Corrected one-bit Gaussian missed 4.21 to 6.08 points less often. All six paired intervals excluded zero. For all five encodings, explicit pair enumeration agreed with the squared gap identity in Section 5. The sufficient condition for preserving the best neighbor covered only 0.37% to 10.70% of blocks in Table 28. The bound explains cancellation but would miss many correct choices if used to select reliable edges.

Local accuracy and final recall can diverge. On GIST, one-bit corrected Gaussian reduced the best-neighbor miss rate from 29.94% to 23.86%, yet both methods reached 93.013% recall after 128 expansions. Different edges can reach the same region and visited filtering can change queue admission. Local order alone does not determine throughput or global recall.

### 7.22. Replication on held-out DBpedia queries

Repeated graph builds can still share the same queries. We therefore evaluate new DBpedia queries in two stages. Applying the original settings unchanged to 2,000 extra queries yielded just one matched pair per floor across three builds for corrected half-bit Gaussian and local RaBitQ. Neither passed the pointwise interval check. We then ran the separate calibration and evaluation in Section 6.6. Table 29 retains all six pairs, including the least favorable graph.

| **Graph** | **Floor** | **LowRank** | **RaBitQ** | **Gap interval** | **QPS ratio** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **95%** | **16,062 / 96.133%** | **12,908 / 96.257%** | **[-0.415, +0.157]** | **1.244×** |
| **1** | **99%** | **4,492 / 99.435%** | **3,166 / 99.477%** | **[-0.115, +0.025]** | **1.419×** |
| **2** | **95%** | **16,294 / 95.707%** | **13,126 / 95.797%** | **[-0.385, +0.203]** | **1.241×** |
| **2** | **99%** | **3,965 / 99.488%** | **3,142 / 99.507%** | **[-0.097, +0.045]** | **1.262×** |
| **3** | **95%** | **16,083 / 96.240%** | **13,068 / 96.450%** | **[-0.502, +0.073]** | **1.231×** |
| **3** | **99%** | **3,941 / 99.567%** | **3,557 / 99.373%** | **[+0.110, +0.295]** | **1.108×** |

*Table 29. Independent evaluation on 4,000 DBpedia queries. Cells give QPS / recall. Gap intervals subtract RaBitQ from LowRank in percentage points. Graph 1 is the first main graph. Graphs 2 and 3 use new seeds.*

At the 99% floor, LowRank throughput gains over local RaBitQ on the three graphs were 41.9%, 26.2% and 10.8%. The median was 26.2%. The first two pairs passed both the pointwise interval check and a separate point comparison using strict ID recall. On the third graph strict ID recall for RaBitQ was 98.86%. The Gaussian search expanded 153.3 versus 147.8 nodes on the first graph and 180.1 versus 130.7 on the third. Higher expansion counts consumed more of the saving per expansion. Process residency was approximately 15.64 versus 23.14 GiB on all three graphs. At 95%, the median throughput gain was 24.1% and none of the three pairs passed the pointwise interval check.

**Default design on held-out queries.** In the retrospective Global versus local RaBitQ comparison, achieved Global recalls at the 99% floor were 99.450%, 99.505% and 99.540%. The throughput ratios were 1.537, 1.336 and 1.280. The first two passed the pointwise interval check. Two pairs matched at 95%, neither under the interval check. The planned comparison in Table 29 uses LowRank and is reported separately.

**Effects of code length and center correction.** At the 99% floor, Global with half-bit labels achieved 4,865, 4,198 and 4,552 QPS. All three comparisons against corrected half-bit codes passed the pointwise interval check. Adding displacement cost a median 7.7% in throughput. On the first graph, changing only label width from one bit to half a bit with correction raised throughput by 33.6%. That width comparison was run on a single graph. The evidence for cheaper scanning is stronger here than for a benefit from rank-eight correction.

**Uncertainty across comparisons.** The joint check in Section 6.6 uses one radius for both floors and all three graphs within each split. On the final DBpedia split that radius was 0.420 percentage points, wider than the allowed gap of 0.25 points even for an observed difference of zero. No pair passed. For LowRank versus local RaBitQ in the original study, only the third SIFT and GloVe builds at 95% passed this joint check. The measured ratios describe these operating points. The data do not establish equivalence of recall throughout the panel.

### 7.23. Performance Evaluation on Held-Out Queries

Earlier comparisons of half-bit Global and local one-bit RaBitQ reused the same queries across evaluation rounds. To test whether the throughput gains would persist on an independent test set, we specified the comparison before this experiment.

From each of GIST, Cohere and DBpedia, we randomly drew two disjoint query sets, 6,000 for tuning search parameters and 12,000 for final testing. We excluded duplicates and vectors in prior query pools. Neither set contributed to encoder training or graph construction. This left 982,000 vectors on GIST, 982,000 on Cohere and 972,000 on DBpedia. We built one new graph per database with degree capped at 64. Half-bit Global and local one-bit RaBitQ shared its edges, router and reranking rule. Exhaustive double-precision search supplied the ten nearest neighbors for both splits.

We retained the calibration targets of 95.6% and 99.3% for the 95% and 99% floors. For each encoding and target, we ran 16 bisection steps on the search margin, then evaluated 17 values from 96% to 104% of the closest margin in increments of 0.5% of that margin. From all calibration settings we chose the recall closest to the target, breaking ties toward smaller margins. We locked every setting before testing and applied the single-thread timing protocol and pointwise interval check from Section 6.6.

| **Database** | **Floor** | **Global** | **RaBitQ** | **Recall gap interval** | **QPS ratio** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **GIST** | **95%** | **5,109 / 95.726%** | **4,608 / 95.494%** | **[+0.125, +0.343]** | **1.109×** |
| **GIST** | **99%** | **1,177 / 99.371%** | **977 / 99.310%** | **[+0.019, +0.103]** | **1.205×†** |
| **Cohere** | **95%** | **28,541 / 95.788%** | **24,151 / 95.714%** | **[-0.134, +0.278]** | **1.182×** |
| **Cohere** | **99%** | **15,312 / 99.302%** | **11,901 / 99.297%** | **[-0.049, +0.062]** | **1.287×†** |
| **DBpedia** | **95%** | **17,552 / 95.756%** | **13,663 / 95.870%** | **[-0.273, +0.049]** | **1.285×** |
| **DBpedia** | **99%** | **5,687 / 99.411%** | **4,282 / 99.372%** | **[-0.013, +0.091]** | **1.328×†** |

*Table 30. QPS / achieved recall. The 95% paired bootstrap interval is for Global recall minus RaBitQ recall in percentage points. QPS ratios use RaBitQ as the denominator. A dagger indicates that both lower recall endpoints clear the floor and the entire gap interval lies within ±0.25 percentage points.*

All six pairs cleared their floors with recall gaps within 0.25 percentage points. Global was faster in all three timing blocks of every pair. Taking the median QPS over all 15 passes preserved the direction. The strength of the comparison varied by floor. At 99%, all three recall gap intervals fell within the tolerance band. Global increased throughput by 20.5% on GIST, 28.7% on Cohere and 32.8% on DBpedia. At 95%, gains ranged from 10.9% to 28.5%, but all three recall gap intervals crossed a tolerance boundary. Jointly resampling both floors 10,000 times within each database as in Section 6.6 also admitted only the 99% pairs. These intervals measure recall comparability.

**Throughput gains from cheaper expansions.** At the 99% floor on GIST, Global expanded 1,095.7 nodes per query on average and RaBitQ expanded 879.2. Both reranked about 13.8 candidates. Dividing total query time by the number of expansions gave 0.775 microseconds per expansion for Global and 1.164 for RaBitQ. The 33.4% decrease in amortized time outweighed the 24.6% increase in expansions. The other two databases showed the same trade-off. This decomposition covers the entire query path and cannot isolate time saved on label reads.

The 99% floor uses distance-tolerant recall. Strict ID recall ranged from 98.569% to 98.990% across the six settings at that floor, all below 99%. We sampled database vectors as queries and rebuilt one graph per database. These results leave open how consistently the gains transfer across builds under a production query distribution.

### 7.24. Effect of the coding center on navigation cost

Section 7.23 compared two neighbor encodings. To isolate the origin of the residual, we now fix the graph, Gaussian codebook and label rate. We compare the node reference, the sample mean and their affine combination, then test an additional displacement per adjacency block. We verified vectors, identifiers, adjacency and routing data after reload.

**Protocol.** We reused the 6,000 calibration and 12,000 evaluation queries per database. Global and local RaBitQ retained their frozen settings. We tuned the navigation margin of each other encoding on calibration queries toward 95.6% and 99.3% recall. The graphs have degree cap 64 and search allows up to 8,192 expansions. Both methods must reach the 95% or 99% distance-tolerant recall floor on all evaluation queries with a gap of at most 0.25 percentage points. The stricter interval check follows Table 30 with 5,000 paired query bootstrap replicates.

Here and in the next section we timed only the prespecified first 1,000 evaluation queries. We issued individual native queries on logical core 0 of the same machine. Each of three randomized blocks included one warmup over these 1,000 queries and five timed passes per setting. We report the median of the three best-pass rates. Timed outputs agreed byte for byte with the corresponding full evaluation results. Section 7.23 timed all 12,000 queries, so we report the two sets of rates separately.

**Center choice.** Node uses the node reference ($\lambda=0$) and Mean uses the sample mean ($\lambda=1$). Global fits a shared weight of 0.601316 on GIST, 0.653191 on Cohere and 0.606634 on DBpedia. LowRank adds a rank-eight adjacency block correction. All four use the same Gaussian words.

| **Database** | **Floor** | **Global** | **Node** | **Mean** | **LowRank** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **GIST** | **95%** | **5,377 / 95.726%** | **5,409 / 95.578%** | **3,204 / 95.583%** | **6,273 / 95.630%** |
| **GIST** | **99%** | **1,239 / 99.371%** | **1,239 / 99.338%** | **589 / 99.260%** | **1,520 / 99.301%** |
| **Cohere** | **95%** | **28,716 / 95.788%** | **26,831 / 95.722%** | **22,243 / 95.745%** | **28,198 / 95.521%** |
| **Cohere** | **99%** | **15,034 / 99.302%** | **13,041 / 99.282%** | **9,320 / 99.307%** | **14,705 / 99.392%** |
| **DBpedia** | **95%** | **17,661 / 95.756%** | **16,574 / 95.680%** | **16,630 / 95.761%** | **17,288 / 95.647%** |
| **DBpedia** | **99%** | **5,832 / 99.411%** | **5,450 / 99.399%** | **7,013 / 99.377%** | **6,225 / 99.390%** |

*Table 31. QPS / achieved recall after separate calibration with a fixed graph and codebook per database.*

All six pairs with Node met the recall criteria. Global gained a median 6.79% over Node. The gains on Cohere were 7.03% and 15.28%, while GIST changed by only −0.59% and +0.04%. All six pairs with Mean also qualified. Global won five, but on DBpedia at 99%, Mean expanded 96.8 nodes on average versus 122.5 for Global and was 20.25% faster. The fitting objective describes local geometry and cannot guarantee minimum query time.

Table 31 compares throughput after tuning each configuration to reach similar recall. To see how center choice changes the search itself, Table 32 holds Global’s search parameters fixed and measures how many nodes each query expands.

| **Database** | **Floor** | **Global** | **Node** | **Mean** | **LowRank** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **GIST** | **95%** | **233.3 / 95.726%** | **357.7 / 97.338%** | **176.9 / 88.878%** | **193.1 / 95.682%** |
| **GIST** | **99%** | **1,095.7 / 99.371%** | **1,763.9 / 99.619%** | **625.7 / 97.483%** | **1,003.8 / 99.413%** |
| **Cohere** | **95%** | **35.3 / 95.788%** | **49.1 / 97.466%** | **31.6 / 88.735%** | **34.3 / 95.733%** |
| **Cohere** | **99%** | **80.2 / 99.302%** | **144.2 / 99.578%** | **57.4 / 97.056%** | **77.3 / 99.362%** |
| **DBpedia** | **95%** | **29.3 / 95.756%** | **36.2 / 96.495%** | **25.9 / 92.166%** | **28.9 / 95.850%** |
| **DBpedia** | **99%** | **122.5 / 99.411%** | **183.2 / 99.554%** | **81.5 / 99.205%** | **119.5 / 99.431%** |

*Table 32. Mean expansions / achieved recall. The floor selects Global’s parameters. All other variants inherit them, including those that miss the floor.*

On Cohere at 99%, Mean expanded only 57.4 nodes on average compared with 80.2 for Global, but recall fell to 97.056%. After recalibration, Mean reached 99.307% at lower throughput than Global. Fewer expansions can simply reflect earlier termination. LowRank was faster in three of five recall matches with Global in Table 31, including both GIST pairs. It also gained on this DBpedia graph at 99%, although the independent builds in Section 7.22 show that the gain can reverse.

Restricting the recall check to the 1,000 timed queries changes two comparisons at 95%. Global loses its match with Node on DBpedia and gains a match with LowRank on Cohere. Table 31 uses the prespecified 12,000 queries.

As a cross-check, Global and local RaBitQ met the distance-tolerant recall criteria in all six comparisons in this run. Global gained 10.74% to 34.26% in throughput, with a median of 24.69%. Only the three 99% pairs passed the recall interval check. Under strict identifier recall, no pair met both the floor and gap conditions.

### 7.25. System throughput rankings under a resident memory constraint

The preceding controls fixed adjacency. Independent systems can choose different graphs and vector layouts. In addition to the three Global indexes, we built affine indexes with degree cap 32 and four bits per six coordinates (32/6) on GIST and DBpedia. We compared each index with three graph indexing systems at both recall floors, yielding 30 comparisons.

SymphonyQG used degree 32, construction width 400 and three iterations. HNSW-RaBitQ used seven bits, $M=101$, construction width 202 and exact reranking of 32 candidates. QuIVer used $M=16$ and construction width 128. Maximum search widths were 2,048, 1,536 and 1,024, respectively. Timing included any reranking. Search grids and calibration sample sizes differed by system.

We sampled process residency (RSS) after warmup and timing and took the maximum sample across three blocks, including original vectors used for reranking. The larger RSS divided by the smaller had to be at most 1.05. Of 30 comparisons, 15 met the recall criteria, four met the memory criterion and three met both. All three passed the recall interval check.

| **Database** | **Floor** | **Variant** | **QG** | **SymphonyQG** | **RSS** | **Δ QPS** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cohere** | **99%** | **Global** | **15,034 / 99.302%** | **6,973 / 99.310%** | **1.022** | **+115.60%** |
| **GIST** | **95%** | **32/6** | **3,819 / 95.638%** | **4,888 / 95.704%** | **1.037** | **-21.87%** |
| **GIST** | **99%** | **32/6** | **583 / 99.283%** | **1,018 / 99.400%** | **1.037** | **-42.68%** |

*Table 33. All joint matches. System columns give QPS / achieved recall. RSS is the larger-to-smaller ratio. Throughput changes use SymphonyQG as denominator.*

On GIST, Global beat SymphonyQG at both floors but used 8.988 GiB versus 7.734 GiB, about 16% more. Switching to 32/6 reduced residency to 7.459 GiB and reversed both rankings. Degree and block dimension changed together. Cohere retained a gain at 99% with similar residency. DBpedia had no joint match. HNSW-RaBitQ and QuIVer both used less memory, with gaps exceeding 5% for every tested graph configuration.

Two systems missed both floors on individual databases. On GIST, QuIVer built its graph on unit directions, substituting the first unit axis for ten zero rows during construction only. Scoring used the original Euclidean metric. Recall at maximum search width was 2.873%. On DBpedia, SymphonyQG reached 48.271% at maximum width. Stored vectors matched the input and 99.706% of ground-truth items were reachable from the entry, so reachability alone cannot explain the shortfall. Both results are specific to the adapters and search ranges tested.

## 8. Scope and Limitations

The center controls reused the evaluation queries from Section 7.23 and one main graph per database. They measure component changes on those graphs. Whether the fitted weights help across builds and query distributions remains open.

Label capacity, serialized index size and process residency answer different questions. The record sizes in Section 3.2 can first exclude layouts that exceed a storage limit. Representative queries can then establish recall feasibility before comparing expansion counts and query time. Neighborhood geometry and pruning determine mean degree. Doubling the degree cap need not double the number of useful routes.

Three builds per degree on each of six databases can reveal reversals but provide little precision about variance across graphs. Sections 7.17 and 7.20 share the first graph, with different expansion caps and potentially different settings. We keep the two campaigns separate. Resampling measures query variation conditional on the graphs. The right panel of Figure 9 and earlier grid searches reuse queries for selection. The Cohere archive lacks the sampling seed. DBpedia queries are randomly sampled entity vectors and may differ from actual search requests.

Local re-encoding samples the middle node of a base traversal, potentially favoring neighborhoods the base encoding reaches easily. Section 7.9 uses settings chosen for rank $8$, allowing recall to vary across arms. The equal-byte comparison tests one per-edge correction. Global principal components approached the neighborhood basis in some controls, leaving the independent benefit of neighborhood training unresolved. Amortized time and process residency cannot measure memory traffic directly. Hardware counters were unavailable and huge-page coverage was unverified. Table 24 uses one build configuration per system and leaves their full performance frontiers open.

## 9. Conclusion

We introduced a neighborhood quantization method that combines a node-specific affine center with a shared Gaussian codebook. Our default design, Global, encodes each block of residual coordinates with a four-bit label. At each expansion, one center dot product contributes both to neighbor distance estimates and to a reranking bound for the expanded node. Search can then read original vectors selectively after traversal.

At degree cap 64, Global exceeded the throughput of local one-bit RaBitQ in 24 of 27 matched pairs at the 95% and 99% recall floors. The geometric mean gain across those 27 pairs was 23.0%. Fourteen passed the stricter recall interval check. On GIST, Cohere and DBpedia, half-bit labels halved edge label storage and reduced median process residency by 28.1% to 32.7%.

On the independent test sets for the three higher-dimensional databases, half-bit Global improved throughput over local RaBitQ by 20.5% to 32.8% at the 99% distance-tolerant recall floor. Search expanded more nodes on all three databases, but the reduction in amortized time per expansion more than offset the extra work.

On a fixed graph, moving the coding center can reorder neighbors and change the number of expansions needed to reach a recall target. The affine fit improved throughput over the node reference at both floors on Cohere and had little effect on GIST. The sample mean was faster on DBpedia at 99%. The benefit of center choice thus depends on both the data and the recall target.

At 95%, recall gap intervals in the original holdout study extended beyond tolerance. Each database had one holdout graph, and sampled vectors may differ from user requests. LowRank saves time only when avoided expansions offset correction costs. On GIST, adjusting degree and code length to match residency reversed the throughput ranking.

Future work could use calibration queries to estimate expansion counts and amortized time per expansion for each configuration, then select degree, code length and correction rank under a storage budget.

## References

\[1\] **SymphonyQG: Towards Symphonious Integration of Quantization and Graph for Approximate Nearest Neighbor Search.** Yutong Gou, Jianyang Gao, Yuexuan Xu, Cheng Long. Proc. ACM Manag. Data 3(1), Article 80, 2025. [Source][R1]

\[2\] **RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search.** Jianyang Gao, Cheng Long. Proc. ACM Manag. Data 2(3), Article 167, 2024. [Source][R2]

\[3\] **Similarity search in the blink of an eye with compressed indices.** Cecilia Aguerrebere et al. PVLDB 16(11), 3433–3446, 2023. [Source][R3]

\[4\] **LoRANN: Low-Rank Matrix Factorization for Approximate Nearest Neighbor Search.** Elias Jääsaari, Ville Hyvönen, Teemu Roos. NeurIPS 2024. [Source][R4]

\[5\] **A Quantitative Analysis and Performance Study for Similarity-Search Methods in High-Dimensional Spaces.** Roger Weber, Hans-J. Schek, Stephen Blott. VLDB 1998. [Source][R5]

\[6\] **FINGER: Fast Inference for Graph-based Approximate Nearest Neighbor Search.** Patrick H. Chen et al. WWW 2023. [Source][R6]

\[7\] **Optimization of Indexing Based on k-Nearest Neighbor Graph for Proximity Search in High-dimensional Data.** Masajiro Iwasaki, Daisuke Miyazaki. arXiv:1810.07355, 2018. [Source][R7]

\[8\] **Product Quantization for Nearest Neighbor Search.** Hervé Jégou, Matthijs Douze, Cordelia Schmid. IEEE TPAMI 33(1), 117–128, 2011. [Source][R8]

\[9\] **Cache locality is not enough: High-Performance Nearest Neighbor Search with Product Quantization Fast Scan.** Fabien André, Anne-Marie Kermarrec, Nicolas Le Scouarnec. PVLDB 9(4), 288–299, 2015. [Source][R9]

\[10\] **Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.** Yu. A. Malkov, D. A. Yashunin. IEEE TPAMI 42(4), 824–836, 2020. [Source][R10]

\[11\] **DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node.** Suhas Jayaram Subramanya, Fnu Devvrit, Harsha Vardhan Simhadri, Ravishankar Krishnawamy, Rohan Kadekodi. NeurIPS 2019. [Source][R11]

\[12\] **ANN-Benchmarks: A benchmarking tool for approximate nearest neighbor algorithms.** Martin Aumüller, Erik Bernhardsson, Alexander Faithfull. Information Systems 87, 101374, 2020. [Source][R12]

\[13\] **Panorama: Fast-Track Nearest Neighbors.** Vansh Ramani, Alexis Schlomer, Akash Nayar, Sayan Ranu, Jignesh M. Patel, Panagiotis Karras. arXiv:2510.00566v4, 2026. [Source][R13]

\[14\] **QuIVer: Efficient Graph Indexing with Two-Bit Construction and Navigation.** Wenxuan Xiao, Peidong Zhu, Chengcheng Li, Xu Cao. arXiv:2605.02171v4, 2026. [Source][R14]

\[15\] **GINGER: Spicing Up Graph-Based Vector Search.** Daniel Salwasser, Lars Gottesbüren, Laxman Dhulipala, Jakub Łącki, Guy Blelloch, Rajesh Jayaram, Tobias Rubel, Kshiteej Sheth, Amir Zandieh, Vahab Mirrokni. arXiv:2611.08306v1, 2026. [Source][R15]

\[16\] **DBpedia Entities OpenAI 1M.** KShivendu. Hugging Face Datasets, openai embeddings. [Source][R16]

\[17\] **RaBitQ Library.** VectorDB-NTU, HNSW index and search interface. [Source][R17]

\[18\] **Billion-Scale Approximate Nearest Neighbor Search Challenge.** NeurIPS competition track, 2021. [Source][R18]

\[19\] **Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control.** A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan, L. Lei. arXiv:2110.01052v5, 2022. [Source][R19]

\[20\] **Estimating means of bounded random variables by betting.** I. Waudby-Smith, A. Ramdas. arXiv:2010.09686v7, 2022. [Source][R20]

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
