"""HSTA: Hierarchical Summary-Tree Attention.

First-class branded interface over ``gtree``, exposing exact-partition hierarchical summary trees,
moment-matched far-field corrections (Fixes A/B) and mass-preserving learned sub-summaries (Fix E),
differentiable query-conditioned adaptive budgets, and the two-block split CUDA/SIMD engine.
"""

from __future__ import annotations

import gtree as _gtree
from gtree import *  # noqa: F401, F403

HSTATree = _gtree.GTree
HSTALevel = _gtree.GTreeLevel
HSTASpec = _gtree.GTreeSpec
HSTAOpts = _gtree.GTreeOpts
HSTAResourceReport = _gtree.GTreeResourceReport
parse_hsta = _gtree.parse_gtree
hsta_attend = _gtree.tree_attend
hsta_attend_lse = _gtree.tree_attend_lse
hsta_read = _gtree.tree_read
hsta_cross_attention = _gtree.tree_cross_attention
split_hsta_attend = _gtree.split_tree_attend

__version__ = "0.1.0"

__all__ = list(_gtree.__all__) + [
    "HSTATree",
    "HSTALevel",
    "HSTASpec",
    "HSTAOpts",
    "HSTAResourceReport",
    "parse_hsta",
    "hsta_attend",
    "hsta_attend_lse",
    "hsta_read",
    "hsta_cross_attention",
    "split_hsta_attend",
    "__version__",
]
