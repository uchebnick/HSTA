"""Shared helpers for the HSTA paper experiments (paper/experiments/).

Memory discipline (16 GB laptop): a watchdog (check_mem) stops a run cleanly when process RSS + MPS driver memory exceeds
MEM_LIMIT_GB; the model runs layer by layer (only one layer's KV cache is alive at a time); every operator works on row
chunks so no [rows, N] float64 matrix of more than CHUNK64 rows is materialised.

Operators compared: exact, StreamingLLM-style, Quest-style, oracle pages, flat page means, and HSTA (with/without Fixes
A/B). Each takes a row chunk qc [H, C, D] (GQA query heads folded into rows) and a per-layer context (token-order K, V
[H, N, D] plus precomputed page statistics / tree) and returns (out [H, C, Dv], lse [H, C], exact tokens [H, C],
selector candidates scored per row, optional read mask [H, C, N]), so a context part can be merged with an exact causal
part by log-sum-exp.
"""

from __future__ import annotations

import datetime
import gc
import glob
import json
import math
import os
import platform
from dataclasses import dataclass, replace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")

import psutil  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import gtree  # noqa: E402
from gtree.attend import GTreeOpts, _beam, _gather_chunk  # noqa: E402
from gtree.spec import _beams_for_leaf_beam  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
HUB = os.path.expanduser("~/.cache/huggingface/hub")
SINKS = 64
PAGE = 64
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MEM_LIMIT_GB = float(os.environ.get("HSTA_MEM_LIMIT_GB", "6.5"))
PEAK = {"gb": 0.0}


class MemoryGuard(Exception):
    pass


def mem_gb() -> float:
    rss = psutil.Process().memory_info().rss
    mps = torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else 0
    return (rss + mps) / 2**30


def check_mem(tag: str = "") -> float:
    g = mem_gb()
    PEAK["gb"] = max(PEAK["gb"], g)
    if g > MEM_LIMIT_GB:
        raise MemoryGuard(f"memory {g:.2f} GB > {MEM_LIMIT_GB} GB at {tag}")
    vm = psutil.virtual_memory()
    if vm.available / vm.total < 0.08:
        raise MemoryGuard(f"system available memory {100 * vm.available / vm.total:.1f}% < 8% at {tag}")
    return g


def free():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------------- data


def _legal_texts(min_chars: int):
    import pyarrow as pa
    import pyarrow.compute as pc

    f = sorted(glob.glob(os.path.join(HUB, "datasets--HFforLegal--case-law/snapshots/*/data/us-00000-of-00020.arrow")))[0]
    with pa.memory_map(f) as src:
        t = pa.ipc.open_stream(src).read_all()
    lens = pc.utf8_length(t.column("document")).to_pylist()
    ids = t.column("id")
    docs = t.column("document")
    for i, n in enumerate(lens):
        if n is not None and n >= min_chars:
            yield ids[i].as_py(), docs[i].as_py()


CODE_GROUPS = [
    ("transformers/generation", ["transformers/generation/*.py"]),
    ("torch/nn/modules", ["torch/nn/modules/*.py"]),
    ("torch/optim", ["torch/optim/*.py"]),
    ("transformers/models/llama+mistral+qwen2",
     ["transformers/models/llama/*.py", "transformers/models/mistral/*.py", "transformers/models/qwen2/*.py"]),
    ("torch/distributions", ["torch/distributions/*.py"]),
    ("transformers/pipelines", ["transformers/pipelines/*.py"]),
]


def _code_texts():
    sp = os.path.dirname(os.path.dirname(torch.__file__))
    for name, pats in CODE_GROUPS:
        files = []
        for pat in pats:
            files += sorted(glob.glob(os.path.join(sp, pat)))
        text = "".join(f"# file: {os.path.relpath(p, sp)}\n" + open(p, encoding="utf-8", errors="ignore").read() + "\n"
                       for p in files)
        yield name, text


def load_docs(tok, domain: str, n_docs: int, n_tokens: int, skip: int = 0) -> list[dict]:
    """n_docs token sequences of exactly n_tokens from one domain ('legal': single US case-law opinions (HFforLegal/case-law,
    shard us-00000) long enough, in dataset file order; 'code': concatenated Python sources of one package directory of
    torch / transformers, sorted file order). skip: drop the first `skip` qualifying documents."""
    docs = []
    it = _legal_texts(min_chars=3 * n_tokens) if domain == "legal" else _code_texts()
    seen = 0
    for did, text in it:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) < n_tokens:
            continue
        seen += 1
        if seen <= skip:
            continue
        docs.append({"domain": domain, "id": did, "ids": ids[:n_tokens]})
        if len(docs) == n_docs:
            break
    if len(docs) < n_docs:
        raise RuntimeError(f"only {len(docs)} {domain} docs with {n_tokens} tokens")
    return docs


# ---------------------------------------------------------------------------------------------------------------- model

STATE: dict = {}


def _hook_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """query [1, Hq, T, D], key/value [1, Hkv, T, D] post-RoPE. Dispatches to STATE['fn'](layer, q, k, v, scaling),
    which returns [1, Hq, T, Dv]."""
    out = STATE["fn"](module.layer_idx, query, key, value, scaling)
    return out.transpose(1, 2).contiguous(), None


def load_model(device: str = "mps", dtype=torch.bfloat16):
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    from transformers.masking_utils import AttentionMaskInterface

    AttentionInterface.register("hsta_exp", _hook_attention)
    AttentionMaskInterface.register("hsta_exp", lambda *a, **k: None)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, attn_implementation="hsta_exp").to(device)
    model.eval()
    return tok, model


def causal_dense(q, k, v, scale, chunk=256):
    """Exact causal self-attention, q [1, Hq, T, D], k, v [1, Hkv, T, D] (MPS). Fixed chunk shapes (every chunk sees all T
    keys with a causal mask), so MPS compiles one graph and its allocator reuses one block size."""
    hq, hk = q.shape[1], k.shape[1]
    rep = hq // hk
    kk = k.repeat_interleave(rep, dim=1)
    vv = v.repeat_interleave(rep, dim=1)
    t = q.shape[2]
    out = torch.empty_like(q)
    kpos = torch.arange(t, device=q.device)[None, :]
    for s in range(0, t, chunk):
        e = min(t, s + chunk)
        qpos = torch.arange(s, e, device=q.device)[:, None]
        out[:, :, s:e] = F.scaled_dot_product_attention(q[:, :, s:e], kk, vv, attn_mask=kpos <= qpos, scale=scale)
    return out


class LayerRunner:
    """Runs Qwen3 decoder layers one at a time (so only one layer's KV is alive), with STATE['fn'] as attention."""

    def __init__(self, model, device="mps"):
        self.m = model.model
        self.lm_head = model.lm_head
        self.device = device
        self.n_layers = len(self.m.layers)

    @torch.no_grad()
    def embed(self, ids):
        return self.m.embed_tokens(torch.tensor([ids], device=self.device))

    @torch.no_grad()
    def rope(self, h, start):
        pos = torch.arange(start, start + h.shape[1], device=self.device)[None]
        return self.m.rotary_emb(h, pos)

    @torch.no_grad()
    def layer(self, li, h, pe, fn):
        STATE["fn"] = fn
        return self.m.layers[li](h, attention_mask=None, position_embeddings=pe)

    @torch.no_grad()
    def nll(self, h, targets):
        """Mean token NLL of the hidden states h [1, T, d] (pre-norm) predicting targets [T] (list), float32."""
        x = self.m.norm(h)[0]
        tgt = torch.tensor(targets, device=self.device)
        tot = 0.0
        for s in range(0, x.shape[0], 256):
            lg = self.lm_head(x[s: s + 256]).float()
            tot += F.cross_entropy(lg, tgt[s: s + 256], reduction="sum").item()
        return tot / len(targets)


def fold_rows(q, n_kv):
    """[1, Hq, T, D] -> [Hkv, rep * T, D] (HF repeat_kv order: q head h uses KV head h // rep)."""
    _, hq, t, d = q.shape
    rep = hq // n_kv
    return q[0].reshape(n_kv, rep * t, d)


def unfold_rows(o, hq):
    """[Hkv, rep * T, Dv] -> [1, Hq, T, Dv]."""
    hk, rt, dv = o.shape
    rep = hq // hk
    return o.reshape(hq, rt // rep, dv)[None]


def causal_block_lse(q, k, v, scale):
    """Exact causal attention inside a block with its log-normaliser. q [H, R, D] folded rows (row r is block position
    r % T), k, v [H, T, D]. Returns (out [H, R, Dv], lse [H, R]) float32."""
    t = k.shape[1]
    s = torch.einsum("hrd,htd->hrt", q, k) * scale
    pos = torch.arange(q.shape[1]) % t
    s = s.masked_fill(torch.arange(t)[None, :] > pos[:, None], float("-inf"))
    lse = torch.logsumexp(s, -1)
    return torch.einsum("hrt,htd->hrd", torch.exp(s - lse[..., None]), v), lse


def merge_lse(o1, l1, o2, l2):
    m = torch.maximum(l1, l2)
    a, b = torch.exp(l1 - m), torch.exp(l2 - m)
    return (a[..., None] * o1 + b[..., None] * o2) / (a + b)[..., None], m + torch.log(a + b)


# ------------------------------------------------------------------------------------------------------------ operators

HSTA_VARIANTS = {
    "hsta": None,
    "hsta+A": GTreeOpts(jensen_logits=True, jensen_select=True),
    "hsta+A+B8": GTreeOpts(jensen_logits=True, jensen_select=True, vcorr_rank=8),
}


@dataclass
class Ctx:
    """Per-layer context: token-order K, V [H, N, D] (float32, CPU), page statistics and the HSTA tree."""

    K: torch.Tensor
    V: torch.Tensor
    scale: float
    kmin: torch.Tensor | None = None
    kmax: torch.Tensor | None = None
    pmk: torch.Tensor | None = None
    pmv: torch.Tensor | None = None
    tree: object = None


def make_ctx(K, V, scale, fanout=16, with_tree=True, vcorr_rank=8):
    h, n, d = K.shape
    assert n % PAGE == 0, n
    kp = K.reshape(h, n // PAGE, PAGE, d)
    vp = V.reshape(h, n // PAGE, PAGE, -1)
    ctx = Ctx(K=K, V=V, scale=scale, kmin=kp.amin(2), kmax=kp.amax(2), pmk=kp.mean(2), pmv=vp.mean(2))
    if with_tree:
        ctx.tree = gtree.to_leaf_layout(gtree.build_tree(K, V, leaf=PAGE, fanout=fanout, var=True, vcorr_rank=vcorr_rank))
    return ctx


@dataclass
class OpOut:
    out: torch.Tensor
    lse: torch.Tensor
    exact: torch.Tensor
    scored: float
    mask: torch.Tensor | None = None


def _softmax(s, v, s_sum=None, v_sum=None):
    if s_sum is None:
        lse = torch.logsumexp(s, -1)
        return torch.exp(s - lse[:, None]) @ v, lse
    lse = torch.logaddexp(torch.logsumexp(s, -1), torch.logsumexp(s_sum, -1))
    return torch.exp(s - lse[:, None]) @ v + torch.exp(s_sum - lse[:, None]) @ v_sum, lse


def exact_op(qc, ctx: Ctx, dtype=torch.float32, return_p=False):
    outs, lses, ps = [], [], []
    for h in range(qc.shape[0]):
        s = (qc[h].to(dtype) @ ctx.K[h].to(dtype).T) * ctx.scale
        o, l = _softmax(s, ctx.V[h].to(dtype))
        outs.append(o)
        lses.append(l)
        if return_p:
            ps.append(torch.exp(s - l[:, None]))
    return torch.stack(outs), torch.stack(lses), (torch.stack(ps) if return_p else None)


def streaming_op(qc, ctx: Ctx, budget, want_mask=False):
    n = ctx.K.shape[1]
    sel = torch.zeros(n, dtype=torch.bool)
    sel[:SINKS] = True
    sel[n - (budget - SINKS):] = True
    outs, lses = [], []
    for h in range(qc.shape[0]):
        o, l = _softmax((qc[h] @ ctx.K[h, sel].T) * ctx.scale, ctx.V[h, sel])
        outs.append(o)
        lses.append(l)
    hn, c = qc.shape[:2]
    return OpOut(torch.stack(outs), torch.stack(lses), torch.full((hn, c), int(sel.sum())), 0.0,
                 sel[None, None].expand(hn, c, n) if want_mask else None)


def page_op(qc, ctx: Ctx, budget, kind, want_mask=False, p_exact=None):
    """Contiguous pages of PAGE tokens. kind: 'quest' (elementwise min/max key bounds, upper-bound score, top pages exact,
    rest dropped), 'oracle' (top pages by true attention mass p_exact [H, C, N], rest dropped), 'flatmean' (top pages by
    scale q.mean_k + log PAGE exact, every other page a mean summary with logit scale q.mean_k + log PAGE and value
    mean_v)."""
    hn, n, d = ctx.K.shape
    npg = n // PAGE
    kpg = budget // PAGE
    c = qc.shape[1]
    outs, lses, masks = [], [], []
    for h in range(hn):
        q = qc[h]
        if kind == "quest":
            score = q.clamp(min=0) @ ctx.kmax[h].T + q.clamp(max=0) @ ctx.kmin[h].T
        elif kind == "oracle":
            score = p_exact[h].reshape(c, npg, PAGE).sum(-1)
        else:
            s_pg = (q @ ctx.pmk[h].T) * ctx.scale + math.log(PAGE)
            score = s_pg
        top = score.topk(kpg, dim=-1).indices
        psel = torch.zeros(c, npg, dtype=torch.bool).scatter_(-1, top, True)
        tsel = psel[:, :, None].expand(c, npg, PAGE).reshape(c, n)
        s = ((q @ ctx.K[h].T) * ctx.scale).masked_fill(~tsel, float("-inf"))
        if kind == "flatmean":
            o, l = _softmax(s, ctx.V[h], s_pg.masked_fill(psel, float("-inf")), ctx.pmv[h])
        else:
            o, l = _softmax(s, ctx.V[h])
        outs.append(o)
        lses.append(l)
        if want_mask:
            masks.append(tsel)
    return OpOut(torch.stack(outs), torch.stack(lses), torch.full((hn, c), kpg * PAGE), float(npg),
                 torch.stack(masks) if want_mask else None)


def hsta_beams(tree, budget):
    """Beams whose exact tokens match `budget`. When n_tokens is a multiple of leaf and a power-of-two leaf count,
    every leaf holds exactly `leaf` tokens, so leaf beam = budget // leaf matches page-based baselines identically."""
    n_leaves = tree.levels[0].count.shape[1]
    occ = (tree.levels[0].count > 0).float().sum(-1).mean().item()
    mean_fill = tree.n_tokens / max(occ, 1.0)
    e = max(1, min(n_leaves, int(round(budget / mean_fill))))
    return _beams_for_leaf_beam(tree, e)


def hsta_op(qc, tree, scale, beams, opts=None, want_mask=False):
    """HSTA on one row chunk through the library's gather path (gtree.attend._beam + _gather_chunk, i.e. what
    tree_attend(impl='gather') runs), also returning the log-normaliser including the Jensen logits (tree_attend_lse has
    no opts). Fix B changes only the output, not the normaliser."""
    h, c, _ = qc.shape
    beam = _beam(qc, tree, tuple(beams), scale, False, **({} if opts is None else {"opts": opts}))
    o, ex, lse = _gather_chunk(qc, tree, beam, scale, opts, return_lse=True)
    mask = None
    if want_mask:
        hidx = torch.arange(h)[:, None, None]
        rows = tree.levels[0].tok[hidx, beam.kept].reshape(h, c, -1)
        valid = rows >= 0
        if tree.order is None:
            tokens = rows.clamp_min(0)
        else:
            tokens = torch.gather(tree.order[:, None, :].expand(h, c, -1), 2, rows.clamp_min(0))
        m = torch.zeros(h, c, tree.n_tokens + 1, dtype=torch.bool)
        m.scatter_(2, torch.where(valid, tokens, torch.full_like(tokens, tree.n_tokens)), True)
        mask = m[..., :-1]
    return OpOut(o, lse, ex, beam.scored.float().mean().item(), mask)


def run_method(name, qc, ctx: Ctx, budget, want_mask=False, p_exact=None, beams_cache=None):
    if name == "streaming":
        return streaming_op(qc, ctx, budget, want_mask)
    if name in ("quest", "oracle", "flatmean"):
        return page_op(qc, ctx, budget, name, want_mask, p_exact)
    if name in HSTA_VARIANTS:
        beams = hsta_beams(ctx.tree, budget)
        return hsta_op(qc, ctx.tree, ctx.scale, beams, HSTA_VARIANTS[name], want_mask)
    raise ValueError(name)


# ----------------------------------------------------------------------------------------------------------- provenance


def provenance(**extra) -> dict:
    import transformers

    p = {
        "model": MODEL_ID,
        "model_dtype": "bfloat16 weights/activations on MPS; captured K/V/Q cast to float32; reference in float64",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "machine": "Apple M4, 16 GB unified memory (model forward on MPS, operator math on CPU)",
        "date": datetime.date.today().isoformat(),
    }
    p.update(extra)
    return p


def stats(x) -> dict:
    x = torch.as_tensor(x).double().flatten()
    return {"median": float(x.median()), "mean": float(x.mean()), "p90": float(torch.quantile(x, 0.9)), "n": int(x.numel())}
