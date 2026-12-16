"""The read specification of the gtree cross modes: parse_gtree reads the mode strings ("gtree:b1,...,bD",
"gtree:auto:FRACTION", "gtree:tok:T" and the dynamic budgets of budget.py), and the beams of a mode on a tree
(GTreeSpec.resolve, auto_beams, tok_beams, check_beams)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .budget import HEAD_CAP_FACTOR, LOG_N0, MASS_CAP_TOKENS, log_budget
from .tree import GTree

BEAM_FLOOR = 4
"""gtree:auto keeps at least this many nodes at every upper level."""


# ------------------------------------------------------------------------------------------------------- beams and modes


@dataclass(frozen=True)
class GTreeSpec:
    """A parsed gtree cross mode: explicit beams (one width per level, top first, the last one for the leaves), an
    exact-token fraction, an exact-token budget (tok), or a dynamic budget of gtree/budget.py: mass (the coverage P
    of the mass rule), log ((B0, N0) of B(N)) or head ((B0, N0) of the learned budget). cap: the token cap of the mass and
    head modes (None: their defaults). The fraction and the budgets are turned into beams per tree (resolve); the dynamic
    ones keep their per-row choice on top of those beams (RowBudget)."""

    beams: tuple[int, ...] | None = None
    fraction: float | None = None
    tokens: int | None = None
    mass: float | None = None
    log: tuple[float, int] | None = None
    head: tuple[float, int] | None = None
    cap: int | None = None

    def head_cap(self, tree: GTree) -> int:
        """The token cap of a mass or head mode on this tree: cap if given, else MASS_CAP_TOKENS for mass and HEAD_CAP_FACTOR
        times the budget B(N) for head (the largest budget the head can give)."""
        if self.cap is not None:
            return self.cap
        if self.head is not None:
            return int(math.ceil(HEAD_CAP_FACTOR * log_budget(tree.n_tokens, *self.head)))
        return MASS_CAP_TOKENS

    def resolve(self, tree: GTree) -> tuple[int, ...]:
        """The beams to run on this tree (checked against it). For mass and head: the physical widths of the cap."""
        if self.beams is not None:
            return check_beams(tree, self.beams)
        if self.tokens is not None:
            return tok_beams(tree, self.tokens)
        if self.log is not None:
            return tok_beams(tree, log_budget(tree.n_tokens, *self.log))
        if self.mass is not None or self.head is not None:
            return _capped_beams(tree, self.head_cap(tree))
        return auto_beams(tree, self.fraction)

    def label(self) -> str:
        """The mode string that parse_gtree reads back as this spec."""
        if self.beams is not None:
            return "gtree:" + ",".join(map(str, self.beams))
        if self.tokens is not None:
            return f"gtree:tok:{self.tokens}"
        if self.mass is not None:
            return f"gtree:mass:{self.mass:g}" + ("" if self.cap is None else f":{self.cap}")
        if self.log is not None:
            return f"gtree:log:{self.log[0]:g}:{self.log[1]}"
        if self.head is not None:
            return f"gtree:head:{self.head[0]:g}:{self.head[1]}" + ("" if self.cap is None else f":{self.cap}")
        return f"gtree:auto:{self.fraction:g}"


BUDGET_KINDS = ("mass", "log", "head")
"""The dynamic budget modes of parse_gtree (gtree/budget.py)."""


def _int_arg(mode: str, parts: list[str], i: int, what: str) -> int | None:
    """The i-th argument of a gtree mode as an integer at least one, or None when it is not given."""
    if len(parts) <= i:
        return None
    try:
        value = int(parts[i])
    except ValueError:
        raise ValueError(f"bad gtree mode {mode!r}: {what} is not an integer") from None
    if value < 1:
        raise ValueError(f"bad gtree mode {mode!r}: {what} must be at least 1")
    return value


def _parse_budget(mode: str, arg: str) -> GTreeSpec:
    """The mass, log and head modes (the text after "gtree:"): gtree:mass:P[:CAP], gtree:log:B0[:N0] and
    gtree:head:B0[:N0[:CAP]]. Raises ValueError for a bad argument."""
    kind, _, rest = arg.partition(":")
    parts = rest.split(":") if rest else []
    usage = {"mass": "gtree:mass:P[:CAP]", "log": "gtree:log:B0[:N0]", "head": "gtree:head:B0[:N0[:CAP]]"}[kind]
    if not 1 <= len(parts) <= {"mass": 2, "log": 2, "head": 3}[kind] or not all(parts):
        raise ValueError(f"bad gtree mode {mode!r}: use {usage}")
    try:
        value = float(parts[0])
    except ValueError:
        raise ValueError(f"bad gtree mode {mode!r}: {'the mass' if kind == 'mass' else 'the budget B0'} is not a number") \
            from None
    if not math.isfinite(value):
        raise ValueError(f"bad gtree mode {mode!r}: the number is not finite")
    if kind == "mass":
        if not 0.0 < value <= 1.0:
            raise ValueError(f"bad gtree mode {mode!r}: the mass must be in (0, 1]")
        return GTreeSpec(mass=value, cap=_int_arg(mode, parts, 1, "the cap"))
    if value <= 0.0:
        raise ValueError(f"bad gtree mode {mode!r}: the budget B0 must be positive")
    n0 = _int_arg(mode, parts, 1, "N0") or LOG_N0
    if kind == "log":
        return GTreeSpec(log=(value, n0))
    return GTreeSpec(head=(value, n0), cap=_int_arg(mode, parts, 2, "the cap"))


def parse_gtree(mode: str) -> GTreeSpec:
    """"hsta:b1,...,bD" / "gtree:b1,...,bD" (beams, D = tree depth), "hsta:auto:FRACTION" (exact tokens about FRACTION),
    "hsta:tok:T" (exact tokens about T, whatever the context length), and the dynamic budgets of gtree/budget.py:
    "hsta:mass:P[:CAP]" (the mass rule), "hsta:log:B0[:N0]" (the log budget) and "hsta:head:B0[:N0[:CAP]]" (the learned
    budget). Both `hsta:` and `gtree:` prefixes are accepted."""
    name, _, arg = str(mode).partition(":")
    if name not in ("gtree", "hsta") or not arg:
        raise ValueError(f"bad hsta/gtree mode {mode!r}: use hsta:b1,...,bD, hsta:auto:FRACTION, hsta:tok:T, "
                         f"hsta:mass:P[:CAP], hsta:log:B0[:N0] or hsta:head:B0[:N0[:CAP]]")
    if arg.partition(":")[0] in BUDGET_KINDS:
        return _parse_budget(str(mode), arg)
    if arg.startswith("auto:"):
        try:
            frac = float(arg[len("auto:"):])
        except ValueError:
            raise ValueError(f"bad gtree mode {mode!r}: the fraction is not a number") from None
        if not (0.0 < frac <= 1.0) or not math.isfinite(frac):
            raise ValueError(f"bad gtree mode {mode!r}: the fraction must be in (0, 1]")
        return GTreeSpec(fraction=frac)
    if arg.startswith("tok:"):
        try:
            tokens = int(arg[len("tok:"):])
        except ValueError:
            raise ValueError(f"bad gtree mode {mode!r}: the token budget is not an integer") from None
        if tokens < 1:
            raise ValueError(f"bad gtree mode {mode!r}: the token budget must be at least 1")
        return GTreeSpec(tokens=tokens)
    try:
        beams = tuple(int(x) for x in arg.split(","))
    except ValueError:
        raise ValueError(f"bad gtree mode {mode!r}: beams are integers") from None
    if any(b < 1 for b in beams):
        raise ValueError(f"bad gtree mode {mode!r}: every beam must be at least 1")
    return GTreeSpec(beams=beams)


def check_beams(tree: GTree, beams: tuple[int, ...]) -> tuple[int, ...]:
    """Raises ValueError unless beams has one width per level and each width fits its candidates."""
    if len(beams) != tree.depth:
        raise ValueError(f"{len(beams)} beams for a tree of depth {tree.depth} (fanout {tree.fanout}, leaf {tree.leaf}); "
                         f"this context needs {tree.depth} widths, top level first")
    for i, (b, cap) in enumerate(zip(beams, tree.candidates(beams))):
        if b > cap:
            raise ValueError(f"beam {b} at level {i + 1} exceeds its {cap} candidates")
    return tuple(int(b) for b in beams)


def _leaf_beam(tree: GTree, leaves: float) -> int:
    """The leaf beam for a number of leaves: rounded, at least one, at most the leaves of the tree."""
    return max(1, min(tree.full_beams()[-1], round(leaves)))


def _beams_for_leaf_beam(tree: GTree, e: int) -> tuple[int, ...]:
    """The beams of every level for a leaf beam of e leaves: each upper width is ceil(e / fanout ** levels below it), at
    least BEAM_FLOOR and at most its candidates; the leaf beam is e, capped at the children of the last upper level."""
    full = tree.full_beams()
    d, f = tree.depth, tree.fanout
    beams = []
    for i in range(1, d):  # upper levels, top first; full[i - 1] is the number of nodes of level i
        want = max(BEAM_FLOOR, -(-e // (f ** (d - i))))
        beams.append(min(full[i - 1], want))
    # the leaf beam cannot exceed the children of the kept upper nodes
    beams.append(min(e, beams[-1] * f) if beams else e)
    return check_beams(tree, tuple(beams))


def auto_beams(tree: GTree, fraction: float) -> tuple[int, ...]:
    """Beams whose exact tokens are about fraction * N: the leaf beam is round(fraction * N / leaf) leaves (_leaf_beam),
    and the upper widths follow it (_beams_for_leaf_beam)."""
    return _beams_for_leaf_beam(tree, _leaf_beam(tree, fraction * tree.n_tokens / tree.leaf))


def tok_beams(tree: GTree, tokens: int) -> tuple[int, ...]:
    """Beams whose exact tokens are about `tokens` whatever the context length: the leaf beam is round(tokens / leaf)
    leaves (_leaf_beam), and the upper widths follow it as in auto_beams. A budget beyond the leaves of the tree reads
    every leaf, which is exact attention."""
    return _beams_for_leaf_beam(tree, _leaf_beam(tree, tokens / tree.leaf))


def _capped_beams(tree: GTree, tokens: int) -> tuple[int, ...]:
    """The physical beams of a dynamic budget (mass, head) whose rows may read at most `tokens` exact tokens: the beams
    of tok_beams for that many tokens. The budget rule keeps each row inside them (RowBudget)."""
    return _beams_for_leaf_beam(tree, _leaf_beam(tree, tokens / tree.leaf))
