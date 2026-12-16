# Mathematical Foundations of HSTA

Let keys $K = \{k_t\}_{t=1}^N \subset \mathbb{R}^D$, values $V = \{v_t\}_{t=1}^N \subset \mathbb{R}^{D_v}$, a query $q \in \mathbb{R}^D$, and softmax temperature $\beta = D^{-1/2}$. Exact attention computes

$$\operatorname{Attn}(q, K, V) = \sum_{t=1}^N \frac{\exp(\beta\, q^\top k_t)}{Z(q)}\, v_t, \qquad Z(q) = \sum_{t=1}^N \exp(\beta\, q^\top k_t).$$

---

## 1. Exact Partition Completeness

HSTA organizes $\{1, \dots, N\}$ into a balanced $F$-ary centroid tree of depth $D_{\text{tree}}$ with leaf size $L$. Each internal or leaf node $A \subseteq \{1, \dots, N\}$ stores:

$$n_A = |A|, \qquad \mu_A = \frac{1}{n_A} \sum_{t \in A} k_t, \qquad \bar{v}_A = \frac{1}{n_A} \sum_{t \in A} v_t, \qquad r_A = \max_{t \in A} \|k_t - \mu_A\|_2.$$

During top-down beam search with widths $(b_1, \dots, b_{D_{\text{tree}}})$:
- At level $\ell$, candidates are scored by $s_A(q) = \beta\, q^\top \mu_A + \log n_A$ (plus optional Fix A bias).
- The top-$b_\ell$ candidates are expanded into the next level's candidates (or kept as exact leaves at the bottom level).
- Every candidate **scored and not expanded** becomes a **summary term** with logit $s_A(q)$ and value $\bar{v}_A$.

**Partition invariant.** Let $\mathcal{E}(q) \subseteq \{1, \dots, N\}$ be the union of kept leaves and $\mathcal{S}(q)$ be the set of unexpanded summary nodes. By construction,

$$\mathcal{E}(q) \;\sqcup\; \bigsqcup_{A \in \mathcal{S}(q)} A = \{1, \dots, N\}.$$

Every context token is represented **exactly once** — either verbatim in $\mathcal{E}(q)$ or through its unique first unexpanded ancestor in $\mathcal{S}(q)$. Consequently:
1. When all nodes are expanded ($\mathcal{S}(q) = \emptyset$), HSTA recovers exact attention bit-for-bit up to floating-point order.
2. Summary logits include $\log n_A$ so unexpanded clusters preserve their proportional $n_A$-weighted mass in the normalizer $Z(q)$.

---

## 2. Fix A: Clamped Second-Order Jensen Mass Correction

By Jensen's inequality on convex $\exp(\cdot)$, $\frac{1}{n_A} \sum_{t \in A} \exp(\beta\, q^\top k_t) \ge \exp(\beta\, q^\top \mu_A)$, so mean-key summaries systematically **underestimate** cluster partition mass (measured gap: $2.49$ nats weighted mean, $10.82$ nats max).

For Gaussian keys $k \sim \mathcal{N}(\mu_A, \Sigma_A)$, the exact moment generating function gives $\log \mathbb{E}[\exp(\beta\, q^\top k)] = \beta\, q^\top \mu_A + \tfrac{1}{2}\beta^2 q^\top \Sigma_A q$. Approximating $\Sigma_A$ by its per-dimension diagonal $\operatorname{var}_A = \operatorname{diag}(\Sigma_A)$ (`GTreeLevel.var_k`), and enforcing Cauchy–Schwarz optimality inside the node ball $\|k_t - \mu_A\|_2 \le r_A$, HSTA defines:

$$J_A(q) = \min\!\left(\frac{1}{2}\beta^2 \sum_{d=1}^D q_d^2\, \operatorname{var}_{A,d},\;\; \beta\, \|q\|_2\, r_A\right), \qquad s_A^{(A)}(q) = \beta\, q^\top \mu_A + \log n_A + J_A(q).$$

- **Worst-case bound guarantee**: Because $q^\top k_t \le q^\top \mu_A + \|q\|_2 r_A$ for every $t \in A$, we have $\log \sum_{t \in A} e^{\beta q^\top k_t} \le \log n_A + \beta q^\top \mu_A + \beta \|q\|_2 r_A$, so $s_A^{(A)}(q)$ can never overshoot the true maximum member logit.
- **Exact Clarke subgradient**: Differentiating $J_A(q)$ w.r.t. $q$ splits into the quadratic regime ($\nabla_q = \beta^2 (\operatorname{var}_A \odot q)$), the radial boundary regime ($\nabla_q = \beta r_A \frac{q}{\|q\|_2}$), and half-half Clarke average on the tie.

---

## 3. Fix B: Clamped Rank-$r$ Value-Key Cross-Covariance Correction

Under exponential tilting by $\exp(\beta\, q^\top k)$, a node's keys shift mean from $\mu_A$ to $\mu_A + \beta \Sigma_A q$. If values correlate linearly with keys locally inside node $A$, $v_t \approx \bar{v}_A + W_{\text{loc}}(k_t - \mu_A)$, then to first order in $\beta q$:

$$\mathbb{E}_{\text{softmax}(q)}[v \mid A] \approx \bar{v}_A + \beta\, C_A q, \qquad C_A = \frac{1}{n_A} \sum_{t \in A} (v_t - \bar{v}_A)(k_t - \mu_A)^\top \in \mathbb{R}^{D_v \times D}.$$

Node covariances aggregate bottom-up cleanly from child nodes $c \in \operatorname{ch}(A)$ with weights $w_c = n_c / n_A$:

$$\operatorname{var}_A = \sum_{c} w_c \left(\operatorname{var}_c + (\mu_c - \mu_A)^{\odot 2}\right), \qquad C_A = \sum_{c} w_c \left(C_c + (\bar{v}_c - \bar{v}_A)(\mu_c - \mu_A)^\top\right).$$

Each level's $C_A$ is compressed via a seeded randomized SVD ($r + 4$ sketch columns, $4$ power iterations with QR) into $C_A \approx P_A W_A^\top$ ($P_A \in \mathbb{R}^{D_v \times r}$, $W_A \in \mathbb{R}^{D \times r}$), and clamped to the member value ball $\rho_A = \max_{t \in A} \|v_t - \bar{v}_A\|_2$:

$$\delta_A(q) = \beta\, P_A (W_A^\top q), \qquad \tilde{v}_A(q) = \bar{v}_A + \delta_A(q) \cdot \min\!\left(1,\, \frac{\rho_A}{\|\delta_A(q)\|_2}\right).$$

Because the $r$ singular components are ordered, building a tree at rank $R$ serves any inference rank $r \le R$ by slicing the leading $r$ columns.

### SDPA Probe Trick for Per-Node Corrected Values
Fused `scaled_dot_product_attention` returns only a single vector without exposing softmax weights $w_A = \exp(s_A - \log Z)$ needed to add $\sum_A w_A \delta_A(q)$. HSTA appends one probe key $(k_{\text{probe}} = 0,\, s_{\text{probe}} = \hat{\beta})$ whose value is a unit indicator in a padded tail coordinate $v_{\text{probe}} = e_{\text{extra}}$. Reading the output's tail entry gives the probe's probability share $o = \exp(\hat{\beta} - \log Z)$, recovering the exact normalizer in one fused SDPA call:

$$\log Z = \hat{\beta} + \log(1 - o) - \log o, \qquad \text{out}_{\text{mean}} = \frac{\text{out}_{\text{real}}}{1 - o}, \qquad w_A = \exp(s_A - \log Z).$$

---

## 4. Fix E: Mass-Preserving Learned Sub-Summaries (`gtree/mix.py`)

Instead of one mean per node $A$, Fix E (`summary_mix = m`) maintains $m$ learned per-(layer, KV-head) probes $p_j \in \mathbb{R}^D$ and biases $c_j \in \mathbb{R}$. Each member token $t \in A$ receives centered soft assignments $a_{t,j} = \operatorname{softmax}_j(p_j^\top(k_t - \mu_A) + c_j)$, inducing $m$ sub-summaries:

$$n_{A,j} = \sum_{t \in A} a_{t,j}, \qquad \tilde{k}_{A,j} = \frac{1}{n_{A,j}} \sum_{t \in A} a_{t,j} k_t, \qquad \tilde{v}_{A,j} = \frac{1}{n_{A,j}} \sum_{t \in A} a_{t,j} v_t.$$

Properties:
1. **Mass conservation**: $\sum_{j=1}^m n_{A,j} = n_A$ for every node $A$.
2. **Zero-init identity**: At $p_j = 0, c_j = 0$, $a_{t,j} = 1/m$, so $\tilde{k}_{A,j} = \mu_A$, $\tilde{v}_{A,j} = \bar{v}_A$, and $\sum_{j=1}^m \frac{n_A}{m} \exp(\beta q^\top \mu_A) = n_A \exp(\beta q^\top \mu_A)$ — identical to standard node summaries.

---

## 5. Differentiable Adaptive Budgets (`gtree/budget.py`)

For `hsta:head:B0[:N0[:CAP]]`, each (layer, KV-head) has parameters $(w \in \mathbb{R}^{D}, b \in \mathbb{R})$ initialized at zero so the baseline budget matches the logarithmic curve $B(N) = B_0 \max(1, \log_2(N / N_0))$. Each query row $q$ predicts a bounded log-multiplier:

$$h(q) = \operatorname{clamp}\big(w^\top q + b,\; -\log 4,\; \log 8\big), \qquad k_{\text{req}}(q) = \frac{B(N)\, \exp(h(q))}{L},$$

using straight-through estimators (`clamp_down_ste`, `clamp_up_ste`) so clamped rows still receive budget-regularization gradients.

During training, leaf selection over the physical cap beam uses soft gates centered at rank $k_{\text{req}}(q)$: for sorted candidate logits $s_1 \ge \dots \ge s_M$, the gate threshold $\theta$ linearly interpolates between logits at $\lfloor k_{\text{req}} \rfloor$ and $\lceil k_{\text{req}} \rceil$, producing $g_i = \sigma((\theta - s_i) / \tau)$ (with `SENTINEL_GAP = 4.0` past the tail). Each leaf enters the softmax with exact-term bias $\log g_i$ and summary-term bias $\log(1 - g_i)$. The regularization loss (`read_penalty`) directly prices the requested budget $R_i = L \cdot \operatorname{clamp}(k_{\text{req}}, 1, B_{\text{cap}})$ — avoiding sigmoid-tail inflation that would otherwise bias the learned head away from its hard evaluation read count.
