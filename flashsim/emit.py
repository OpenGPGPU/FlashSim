from __future__ import annotations

import json
import os
import re
import sys
import zlib
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from io import StringIO
from itertools import chain, groupby
from pathlib import Path
from tempfile import TemporaryFile
from typing import Protocol, TextIO

from flashsim import dispatch, hold_filter
from flashsim.dispatch_plan import Plan
from flashsim.phase_timing import phase as observe_phase

from flashsim.ir import (
    ArrayConst,
    ArrayGet,
    ArrayInject,
    ArrayZeros,
    BinOp,
    ClockedAssertion,
    ClockedPrint,
    CMP_OPS,
    Concat,
    Const,
    DecimalFormat,
    Expr,
    Extract,
    Id,
    If,
    MemRead,
    Module,
    NbAssign,
    Signal,
    Stmt,
    Ternary,
    UnaryOp,
    expr_ids,
    observation_exprs,
    stmt_reads,
    stmt_writes,
)


class _LineSink(Protocol):
    def append(self, line: str, /) -> None: ...
    def extend(self, lines: Iterable[str], /) -> None: ...


def assign_map(mod: Module) -> dict[str, Expr]:
    return {a.lhs: a.rhs for a in mod.assigns}


def cone_leaves(root: str, assigns: dict[str, Expr], stop: set[str]) -> set[str]:
    found: set[str] = set()
    seen: set[str] = set()
    stack = [root]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in stop or name not in assigns:
            found.add(name)
            continue
        stack.extend(expr_ids(assigns[name], ordered=False))
    return found


@dataclass(slots=True)
class _LeafFrame:
    name: str
    children: Iterator[str]
    leaves: set[str] | frozenset[str] = frozenset()

    def add(self, leaf: str) -> None:
        if leaf not in self.leaves:
            if isinstance(self.leaves, frozenset):
                self.leaves = set(self.leaves)
            self.leaves.add(leaf)

    def merge(self, value: frozenset[str]) -> None:
        if not self.leaves:
            self.leaves = value
        elif self.leaves is not value and value:
            if isinstance(self.leaves, frozenset):
                if value <= self.leaves:
                    return
                self.leaves = set(self.leaves)
            self.leaves.update(value)


class _LeafMemo:
    """Bound intermediate answers by entries and total leaf references."""

    def __init__(self, entries: int, names: int):
        if min(entries, names) < 0:
            raise ValueError("leaf cache bounds must be nonnegative")
        self.entry_limit = entries
        self.name_limit = names
        self.large_limit = min(entries, 1024)
        self.answers: OrderedDict[str, frozenset[str]] = OrderedDict()
        self.large: OrderedDict[str, None] = OrderedDict()
        self.names = 0

    def get(self, name: str) -> frozenset[str] | None:
        answer = self.answers.get(name)
        if answer is not None:
            self.answers.move_to_end(name)
            if name in self.large:
                self.large.move_to_end(name)
        return answer

    def _evict(self, name: str) -> None:
        self.names -= len(self.answers.pop(name))
        self.large.pop(name, None)

    def remember(self, name: str, answer: frozenset[str]) -> None:
        size = len(answer)
        if not self.entry_limit or size > min(65536, self.name_limit):
            return
        if name in self.answers:
            self._evict(name)
        if size > 256 and len(self.large) == self.large_limit:
            self._evict(next(iter(self.large)))
        while len(self.answers) >= self.entry_limit or self.names + size > self.name_limit:
            self._evict(next(iter(self.answers)))
        self.answers[name] = answer
        self.names += size
        if size > 256:
            self.large[name] = None


def _cone_leaves_many(roots: set[str], assigns: dict[str, Expr], stop: set[str],
                      temporary_limit: int = 32768,
                      large_leaf_budget: int = 1048576) -> dict[str, frozenset[str]]:
    """Compute exact leaves for shared cones with bounded temporary caches.

    Equal root results share an immutable set. Bound both the memo and the
    active frame sets by leaf references, with the required root answers
    retained separately. Cycles and over-budget frontiers use an independent
    walk without retaining partial answers.
    """
    ordered = sorted(roots)
    results: dict[str, frozenset[str]] = {}
    interned: dict[frozenset[str], frozenset[str]] = {}
    memo = _LeafMemo(temporary_limit, large_leaf_budget)
    for root in ordered:
        if root in results:
            continue
        if root in stop or root not in assigns:
            value = frozenset((root,))
            results[root] = interned.setdefault(value, value)
            continue
        active = {root}
        stack = [_LeafFrame(root, iter(expr_ids(assigns[root], ordered=False)))]
        frontier_names = 0
        while stack:
            frame = stack[-1]
            name = frame.name
            try:
                child = next(frame.children)
            except StopIteration:
                value = frozenset(frame.leaves)
                frontier_names -= len(value)
                stack.pop()
                active.remove(name)
                if name in roots:
                    value = interned.setdefault(value, value)
                    results[name] = value
                else:
                    memo.remember(name, value)
                if not stack:
                    continue
                frame = stack[-1]
            else:
                value = results.get(child)
                if value is None:
                    value = memo.get(child)
                if value is None:
                    if child in stop or child not in assigns:
                        if child not in frame.leaves:
                            if frontier_names >= large_leaf_budget:
                                break
                            frame.add(child)
                            frontier_names += 1
                    elif child in active:
                        break
                    else:
                        active.add(child)
                        stack.append(_LeafFrame(child, iter(expr_ids(assigns[child], ordered=False))))
                    continue
            if value is not frame.leaves:
                # Reserve space before a union can copy a shared leaf set.
                if frontier_names + len(value) > large_leaf_budget:
                    break
                previous = len(frame.leaves)
                frame.merge(value)
                frontier_names += len(frame.leaves) - previous
        if stack:
            stack.clear()
            del frame
            value = frozenset(cone_leaves(root, assigns, stop))
            results[root] = interned.setdefault(value, value)
    return {root: results[root] for root in ordered}


def collect_regs(mod: Module) -> list[str]:
    return [n for n, s in mod.signals.items() if s.kind == "reg"]


def collect_inputs(mod: Module) -> list[str]:
    return [n for n, s in mod.signals.items() if s.kind == "input"]


def collect_outputs(mod: Module) -> list[str]:
    return [n for n, s in mod.signals.items() if s.kind == "output"]


def collect_mems(mod: Module) -> list[str]:
    return [n for n, s in mod.signals.items() if s.kind == "mem"]


def _is_array(sigs: dict[str, Signal], name: str) -> bool:
    return name in sigs and sigs[name].depth > 0


def seq_skip_roots(body: list[Stmt], gated: bool = False) -> set[str]:
    """Wires that need a skip cache in sequential code.

    Conditions are always cached. Assignment payloads are cached only when the
    write is not behind a hold-style `if (en)` (empty else). Gated payloads are
    emitted as locals in the taken branch so idle cycles skip them entirely.
    """
    names: set[str] = set()
    for stmt in body:
        if isinstance(stmt, If):
            names |= expr_ids(stmt.cond)
            if stmt.else_body:
                names |= seq_skip_roots(stmt.then_body, gated)
                names |= seq_skip_roots(stmt.else_body, gated)
            else:
                names |= seq_skip_roots(stmt.then_body, True)
        elif isinstance(stmt, NbAssign):
            if not gated:
                names |= expr_ids(stmt.rhs)
        else:
            raise TypeError(stmt)
    return names


def always_cond_reads(body: list[Stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in body:
        if isinstance(stmt, If):
            names |= expr_ids(stmt.cond)
            names |= always_cond_reads(stmt.then_body)
            names |= always_cond_reads(stmt.else_body)
    return names


def always_writes(body: list[Stmt]) -> list[str]:
    names: set[str] = set()
    for stmt in body:
        names |= stmt_writes(stmt)
    return sorted(names)


def cached_wires(mod: Module, assigns: dict[str, Expr]) -> set[str]:
    """Wires that need a skip cache: sequential roots, mem enables, and outputs.

    One round of shared-helper promotion: a non-SSA wire used by two skip roots
    gets its own `eval_*`. A fixpoint over SSA temps copies the whole decoder
    net into tens of thousands of methods on GPU-sized designs.

    GPU L2/CU path: also promote SSA temps whose expression trees are huge so
    they are not inlined into a single multi-megabyte `eval_*` (probe DRM
    hotspot). Cap the number promoted to keep method count bounded.

    Hold payloads are normally locals (idle skip). On always-busy draws those
    holds stay live and re-inline thousand-temp cones every cycle — promote
    bulky gated cones into skip-cached evals too.
    """
    names = seq_skip_roots(mod.always.body) | set(collect_outputs(mod))
    for assertion in mod.assertions:
        for expr in observation_exprs(assertion):
            names |= expr_ids(expr)
    for wr in mod.mem_writes:
        names |= expr_ids(wr.enable)
    cached = {n for n in names if n in assigns}
    users: dict[str, int] = defaultdict(int)
    for name in cached:
        for dep in expr_ids(assigns[name], ordered=False):
            if dep in assigns and dep not in cached:
                users[dep] += 1
    for dep, n in users.items():
        if n >= 2 and not _is_ssa_temp(dep):
            cached.add(dep)
    with observe_phase('emit.promote_large_wires'):
        _promote_large_gpu_ssa(assigns, cached)
    stop = set(collect_regs(mod)) | set(collect_inputs(mod)) | set(collect_mems(mod))
    with observe_phase('emit.promote_gated_wires'):
        _promote_bulky_gated_cones(mod.always.body, assigns, cached, stop)
    with observe_phase('emit.promote_shared_wires'):
        _promote_shared_inlines(mod.always.body, assigns, cached, stop)
    return cached


# Promote SSA boolean trees this large into their own skip-cached eval.
_LARGE_SSA_NODES = 48
# Hard cap so GpuHostSystemAxi does not grow unbounded method counts.
# Busy CU holds alone can need >1k SSA promotions (vectorCoalescer nests);
# allow enough headroom for several mega-holds.
_LARGE_SSA_PROMOTE_CAP = 16384
# Gated hold RHS whose uncached SSA cone exceeds this gets non-trivial temps
# promoted.
_BULKY_GATED_CONE = 48
# One-hot compares are cheaper as locals; only promote richer SSA temps.
_BULKY_TMP_NODES = 12
# Mega hold arms (merged coalescer cones) are almost all tiny compares — still
# promote mid fan-out temps so skip-cache can sleep across busy hold re-entries.
_MEGA_GATED_CONE = 256
_MEGA_TMP_NODES = 3
_MEGA_REGION_PROMOTE_CAP = 512
# Right-nested priority muxes this deep become separate skip-cached chunk evals
# (commandRouter / coalescer readData). Early arms skip later chunks.
# Coalescer line-match then-arms are ~63-deep; CHUNK must be < that so we get
# ≥2 chunks (else the whole mux stays one inline eval).
_DEEP_MUX_SPLIT = 32
_DEEP_MUX_CHUNK = 16
_DEEP_MUX_CAP = 4096
# One jump table for `idx == k` chains. Longer unique chains are cut into
# switch-sized chunks instead of 16-arm compare walks.
_INDEX_SWITCH_MAX = 4096
_INDEX_SWITCH_CHUNK = 256
# Flatten right-nested ternaries to else-if when at least this many arms and
# conditions are pure expressions (no demand stmts between else / if).
_FLAT_TERNARY_ARMS = 3
# A wire bound as a local inside this many cached evals / hold statements gets
# its own eval instead. Each inlining site recomputes the wire's whole uncached
# cone, and the sites all go stale together because they share its leaves.
_SHARED_INLINE_MIN = 16
_SHARED_INLINE_ROUNDS = 4
# GSIM extracts a shared expression when `cost * (sites - 1)` exceeds the
# cost of one more node (a generation check and a call). Counted in IR
# operators. Tiny trees still need `_SHARED_INLINE_MIN` sites; fatter ones
# qualify earlier. The extra cap is only those earlier promotions.
_EXTRACT_NODE_COST = int(os.environ.get("FLASHSIM_EXTRACT_NODE_COST", "15"))
_EXTRACT_MIN_COST = int(os.environ.get("FLASHSIM_EXTRACT_MIN_COST", "8"))
_EXTRACT_EXTRA_CAP = int(os.environ.get("FLASHSIM_EXTRACT_EXTRA_CAP", "2048"))


def _expr_node_count(expr: Expr) -> int:
    if isinstance(expr, (Id, Const)):
        return 1
    # Preserve expanded occurrence counts while computing shared children once.
    # The input graph keeps every child alive throughout this local query.
    counts: dict[int, int] = {}
    pending = [(expr, None)]
    while pending:
        node, children = pending.pop()
        key = id(node)
        if key in counts:
            continue
        if children is not None:
            counts[key] = 1 + sum(counts[id(child)] for child in children)
            continue
        if isinstance(node, (UnaryOp, Extract)):
            children = (node.a,)
        elif isinstance(node, BinOp):
            children = (node.a, node.b)
        elif isinstance(node, Ternary):
            children = (node.cond, node.a, node.b)
        elif isinstance(node, Concat):
            children = node.parts
        elif isinstance(node, ArrayGet):
            children = (node.arr, node.index)
        elif isinstance(node, ArrayInject):
            children = (node.arr, node.index, node.value)
        elif isinstance(node, MemRead):
            children = (node.addr,)
        else:
            counts[key] = 1
            continue
        pending.append((node, children))
        pending.extend((child, None) for child in reversed(children)
                       if id(child) not in counts)
    return counts[id(expr)]


def _is_gpu_hot_ssa(name: str) -> bool:
    """SSA nets under L2 slices / compute units — DRM probe hot path."""
    return (
        "l2_slices_" in name
        or "computeUnits_" in name
        or "vectorCoalescer_" in name
        or "missEngine_" in name
        or "commandRouter" in name
        or "copyEngine" in name
        or "fillEngine" in name
        or "strided" in name
    )


def _promote_large_gpu_ssa(assigns: dict[str, Expr], cached: set[str]) -> None:
    """Split mega inlined cones by giving large GPU SSA temps their own eval."""
    cands: list[tuple[int, str]] = []
    for name, expr in assigns.items():
        if name in cached or not _is_ssa_temp(name) or not _is_gpu_hot_ssa(name):
            continue
        n = _expr_node_count(expr)
        if n >= _LARGE_SSA_NODES:
            cands.append((n, name))
    cands.sort(reverse=True)
    for _, name in cands[:_LARGE_SSA_PROMOTE_CAP]:
        cached.add(name)


def _promote_bulky_gated_cones(
    body: list[Stmt],
    assigns: dict[str, Expr],
    cached: set[str],
    stop: set[str],
) -> None:
    """Cache non-trivial SSA temps from huge hold bodies.

    Tiny one-hot compares stay as locals (cheaper than eval+/__ok). Only temps
    with `_expr_node_count >= _BULKY_TMP_NODES` are promoted, and only from
    regions that would otherwise inline ≥ `_BULKY_GATED_CONE` SSA locals.
    """
    regions: set[tuple[int, tuple[str, ...]]] = set()
    collector = _UncachedTempCollector(cached, assigns, stop)

    @lru_cache(maxsize=32768)
    def node_cost(name: str) -> int:
        return _expr_node_count(assigns[name])

    def note_region(needed: AbstractSet[str]) -> None:
        hot_temps = [name for name in needed
                     if _is_ssa_temp(name) and _is_gpu_hot_ssa(name)]
        size = len(hot_temps)
        if size < _BULKY_GATED_CONE:
            return
        min_nodes = _MEGA_TMP_NODES if size >= _MEGA_GATED_CONE else _BULKY_TMP_NODES
        eligible = tuple(sorted(name for name in hot_temps if node_cost(name) >= min_nodes))
        if eligible:
            # The same ordered candidates can make further promotions only
            # once, because the cached set grows throughout selection.
            regions.add((size, eligible))

    def walk(stmts: list[Stmt], gated: bool, *, _recur) -> None:
        for stmt in stmts:
            if isinstance(stmt, If):
                # Both arms can host mega cones (merged same-cond holds keep
                # else). Promote either arm when it would inline a bulky SSA set.
                note_region(collector.collect(stmt.then_body))
                if stmt.else_body:
                    note_region(collector.collect(stmt.else_body))
                _recur(stmt.then_body, True, _recur=_recur)
                if stmt.else_body:
                    _recur(stmt.else_body, True, _recur=_recur)
            elif isinstance(stmt, NbAssign):
                if gated:
                    note_region(collector.expr(stmt.rhs))
            else:
                raise TypeError(stmt)

    walk(body, False, _recur=walk)
    # Size desc, then name list, so equal-size regions have a stable order.
    added = 0
    for size, temps in sorted(regions, key=lambda region: (-region[0], region[1])):
        # Prefer larger exprs first within a region; name breaks ties.
        ranked = sorted(temps, key=lambda name: (-node_cost(name), name))
        region_cap = (
            _MEGA_REGION_PROMOTE_CAP if size >= _MEGA_GATED_CONE else len(ranked)
        )
        for tmp in ranked[:region_cap]:
            if added >= _LARGE_SSA_PROMOTE_CAP:
                return
            if tmp in cached:
                continue
            cached.add(tmp)
            added += 1


def _worth_extracting(cost: int, sites: int) -> bool:
    """Whether a wire should be its own eval instead of being inlined.

    GSIM's test is `cost(f) * uses > cost(f) + cost_node`, i.e. the other
    sites recompute more than one node costs. Wires already shared at
    `_SHARED_INLINE_MIN` sites stay on that rule so one-bit compares do not
    move. A fatter tree qualifies with fewer sites.
    """
    if sites < 2:
        return False
    if sites >= _SHARED_INLINE_MIN:
        return True
    if cost < _EXTRACT_MIN_COST:
        return False
    return cost * (sites - 1) > _EXTRACT_NODE_COST


def _promote_shared_inlines(
    body: list[Stmt],
    assigns: dict[str, Expr],
    cached: set[str],
    stop: set[str],
) -> None:
    """Give a wire its own eval once it is inlined at `_SHARED_INLINE_MIN` sites.

    Uncached wires are bound as locals in every eval (and hold statement) that
    reaches them, so a decode net shared by a whole L2 slice was recomputed in
    ~14k evals per tick: 461k local bindings for 32k distinct wires. Promoting
    the widely inlined ones repeats until no wire crosses the threshold, since
    each promotion shrinks the cones that were counted against the others.
    """

    def stmt_exprs(stmts: list[Stmt], out: list[Expr], *, _recur) -> None:
        for stmt in stmts:
            if isinstance(stmt, NbAssign):
                out.append(stmt.rhs)
            elif isinstance(stmt, If):
                out.append(stmt.cond)
                _recur(stmt.then_body, out, _recur=_recur)
                _recur(stmt.else_body, out, _recur=_recur)
            else:
                raise TypeError(stmt)

    stmt_roots: list[list[Expr]] = []
    for stmt in body:
        exprs: list[Expr] = []
        stmt_exprs([stmt], exprs, _recur=stmt_exprs)
        stmt_roots.append(exprs)

    # Promotion changes which wires a site stops at. The direct references of
    # each binding are fixed across sites and rounds. Cache small lists after
    # the second visit and bound the retained names on large models.
    references: dict[str, tuple[str, ...]] = {}

    def count_site(expressions: Iterable[Expr], sites: dict[str, int]) -> None:
        seen: set[str] = set()
        for expr in expressions:
            pending = list(expr_ids(expr, ordered=False))
            while pending:
                name = pending.pop()
                if name in seen or name in cached or name in stop or name not in assigns:
                    continue
                count = sites.get(name, 0)
                if count == _SHARED_INLINE_MIN:
                    # The earlier sites reached this wire and all of its
                    # uncached dependencies. They already meet the threshold.
                    continue
                seen.add(name)
                sites[name] = count + 1
                children = references.get(name)
                if children is None:
                    dependencies = expr_ids(assigns[name], ordered=False)
                    if not count or len(dependencies) > 32:
                        pending.extend(dependencies)
                        continue
                    children = tuple(dependencies)
                    if len(references) >= 16384:
                        references.clear()
                    references[name] = children
                pending.extend(children)

    for _ in range(_SHARED_INLINE_ROUNDS):
        sites: dict[str, int] = {}
        # Each site contributes once up to the same saturation threshold.
        # The forced set and sorted cost ranking depend only on those counts.
        for name in cached:
            if name in assigns:
                count_site((assigns[name],), sites)
        for exprs in stmt_roots:
            count_site(exprs, sites)
        forced: list[str] = []
        extra: list[tuple[int, int, str]] = []
        for name, count in sites.items():
            if count < 2:
                # Extracting an expression used at one site saves no evaluation.
                continue
            if count >= _SHARED_INLINE_MIN:
                forced.append(name)
                continue
            cost = _expr_node_count(assigns[name])
            if _worth_extracting(cost, count):
                extra.append((cost * (count - 1), cost, name))
        if not forced and not extra:
            return
        extra.sort(key=lambda item: (-item[0], -item[1], item[2]))
        promote = set(forced)
        for _surplus, _cost, name in extra[:_EXTRACT_EXTRA_CAP]:
            promote.add(name)
        cached |= promote


def _right_ternary_arms(expr: Expr) -> tuple[list[tuple[Expr, Expr]], Expr]:
    """Decompose right-nested `c ? a : (c2 ? a2 : …)` into arms + default."""
    arms: list[tuple[Expr, Expr]] = []
    cur: Expr = expr
    while isinstance(cur, Ternary):
        arms.append((cur.cond, cur.a))
        cur = cur.b
    return arms, cur


def _make_ternary_chain(arms: list[tuple[Expr, Expr]], default: Expr) -> Expr:
    expr = default
    for cond, a in reversed(arms):
        expr = Ternary(cond, a, expr)
    return expr


def _max_ternary_nesting(expr: Expr) -> int:
    if isinstance(expr, Ternary):
        return max(
            _ternary_nesting(expr),
            _max_ternary_nesting(expr.cond),
            _max_ternary_nesting(expr.a),
            _max_ternary_nesting(expr.b),
        )
    if isinstance(expr, UnaryOp):
        return _max_ternary_nesting(expr.a)
    if isinstance(expr, BinOp):
        return max(_max_ternary_nesting(expr.a), _max_ternary_nesting(expr.b))
    if isinstance(expr, Extract):
        return _max_ternary_nesting(expr.a)
    if isinstance(expr, Concat):
        return max((_max_ternary_nesting(p) for p in expr.parts), default=0)
    if isinstance(expr, ArrayGet):
        return max(_max_ternary_nesting(expr.arr), _max_ternary_nesting(expr.index))
    if isinstance(expr, ArrayInject):
        return max(
            _max_ternary_nesting(expr.arr),
            _max_ternary_nesting(expr.index),
            _max_ternary_nesting(expr.value),
        )
    if isinstance(expr, MemRead):
        return _max_ternary_nesting(expr.addr)
    return 0


def _rewrite_deep_mux_expr(
    expr: Expr,
    *,
    prefix: str,
    counter: list[int],
    assigns: dict[str, Expr],
    sigs: dict[str, Signal],
    cached: set[str],
    budget: list[int],
) -> Expr:
    """Replace deep right-nested ternaries with cached chunk wires."""

    def rec(e: Expr) -> Expr:
        return _rewrite_deep_mux_expr(
            e,
            prefix=prefix,
            counter=counter,
            assigns=assigns,
            sigs=sigs,
            cached=cached,
            budget=budget,
        )

    if isinstance(expr, Ternary):
        arms, default = _right_ternary_arms(expr)
        arms = [(rec(c), rec(a)) for c, a in arms]
        default = rec(default)
        n = len(arms)
        # A unique equality select is one jump table. Chunking it would turn
        # the default arm into a chain of eval calls, one per 16 entries.
        wide_plan = _index_switch_plan(arms, sigs, limit=10**9)
        if wide_plan is not None and len(arms) <= _INDEX_SWITCH_MAX:
            return _make_ternary_chain(arms, default)
        chunk = _INDEX_SWITCH_CHUNK if wide_plan is not None else _DEEP_MUX_CHUNK
        n_chunks = (n + chunk - 1) // chunk
        if n < _DEEP_MUX_SPLIT or n_chunks < 2 or budget[0] < n_chunks:
            return _make_ternary_chain(arms, default)
        next_def = default
        for start in reversed(range(0, n, chunk)):
            chunk_arms = arms[start : start + chunk]
            body = _make_ternary_chain(chunk_arms, next_def)
            tmp = f"{prefix}_dmux{counter[0]}"
            counter[0] += 1
            width = _expr_width(chunk_arms[0][1], sigs)
            assigns[tmp] = body
            sigs[tmp] = Signal(name=tmp, width=width, kind="wire")
            cached.add(tmp)
            budget[0] -= 1
            next_def = Id(tmp)
        return next_def
    if isinstance(expr, UnaryOp):
        return UnaryOp(expr.op, rec(expr.a))
    if isinstance(expr, BinOp):
        return BinOp(expr.op, rec(expr.a), rec(expr.b))
    if isinstance(expr, Extract):
        return Extract(rec(expr.a), expr.low, expr.width)
    if isinstance(expr, Concat):
        return Concat(tuple(rec(p) for p in expr.parts))
    if isinstance(expr, ArrayGet):
        return ArrayGet(rec(expr.arr), rec(expr.index))
    if isinstance(expr, ArrayInject):
        return ArrayInject(rec(expr.arr), rec(expr.index), rec(expr.value))
    if isinstance(expr, MemRead):
        return MemRead(expr.mem, rec(expr.addr))
    return expr


def _extract_deep_mux_chunks(
    assigns: dict[str, Expr],
    sigs: dict[str, Signal],
    cached: set[str],
    body: list[Stmt] | None = None,
) -> tuple[int, list[Stmt] | None]:
    """Split mega priority-mux evals into skip-cached chunk methods.

    Returns (new_chunk_count, rewritten_body). Early mux arms skip later
    chunk `eval_*` calls (demand sits in the else path). Also rewrites mega
    NBA RHS (coalescer readData Concat trees) which never sit in `cached`.
    """
    budget = [_DEEP_MUX_CAP]
    counter = [0]
    before = budget[0]
    # Sorted, not set order: this loop spends a global chunk budget, so the
    # set of muxes that get chunked (and the _dmuxN numbering derived from the
    # visit order) would otherwise depend on PYTHONHASHSEED.
    for name in sorted(cached):
        if name not in assigns:
            continue
        if not _is_gpu_hot_ssa(name):
            continue
        expr = assigns[name]
        if _max_ternary_nesting(expr) < _DEEP_MUX_SPLIT:
            continue
        assigns[name] = _rewrite_deep_mux_expr(
            expr,
            prefix=name,
            counter=counter,
            assigns=assigns,
            sigs=sigs,
            cached=cached,
            budget=budget,
        )

    new_body: list[Stmt] | None = None
    if body is not None:

        def walk(stmts: list[Stmt], *, _recur) -> list[Stmt]:
            out: list[Stmt] = []
            for stmt in stmts:
                if isinstance(stmt, NbAssign):
                    if (
                        _is_gpu_hot_ssa(stmt.lhs)
                        and _max_ternary_nesting(stmt.rhs) >= _DEEP_MUX_SPLIT
                    ):
                        out.append(
                            NbAssign(
                                stmt.lhs,
                                _rewrite_deep_mux_expr(
                                    stmt.rhs,
                                    prefix=stmt.lhs,
                                    counter=counter,
                                    assigns=assigns,
                                    sigs=sigs,
                                    cached=cached,
                                    budget=budget,
                                ),
                            )
                        )
                    else:
                        out.append(stmt)
                elif isinstance(stmt, If):
                    out.append(
                        If(
                            stmt.cond,
                            _recur(stmt.then_body, _recur=_recur),
                            _recur(stmt.else_body, _recur=_recur),
                        )
                    )
                else:
                    out.append(stmt)
            return out

        new_body = walk(body, _recur=walk)
    return before - budget[0], new_body


def _ternary_chain_flat_ok(
    arms: list[tuple[Expr, Expr]], cached: set[str], sigs: dict[str, Signal]
) -> bool:
    """True when else-if flatten is safe (no stmts between else and if)."""
    for cond, _then in arms:
        if _needs_limb_emit(cond, sigs) or is_wide(_expr_width(cond, sigs)):
            return False
        if any(d in cached for d in expr_ids(cond)):
            return False
    return True


def _same_expr(a: Expr, b: Expr) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, Id):
        return a.name == b.name
    if isinstance(a, Const):
        return a.value == b.value and a.width == b.width
    if isinstance(a, Extract):
        return a.low == b.low and a.width == b.width and _same_expr(a.a, b.a)
    if isinstance(a, UnaryOp):
        return a.op == b.op and _same_expr(a.a, b.a)
    if isinstance(a, BinOp):
        return a.op == b.op and _same_expr(a.a, b.a) and _same_expr(a.b, b.b)
    return False


def _eq_index(cond: Expr) -> tuple[Expr, int] | None:
    """`idx == k` / `k == idx` with a non-negative constant index."""
    if not isinstance(cond, BinOp) or cond.op != "==":
        return None
    if isinstance(cond.b, Const) and cond.b.value >= 0:
        return cond.a, cond.b.value
    if isinstance(cond.a, Const) and cond.a.value >= 0:
        return cond.b, cond.a.value
    return None


def _index_switch_plan(
    arms: list[tuple[Expr, Expr]],
    sigs: dict[str, Signal],
    *,
    limit: int = _INDEX_SWITCH_MAX,
) -> tuple[Expr, list[tuple[int, Expr]]] | None:
    """Unique `idx == k` arms on one index, or None when if-else must stay.

    Duplicate indices stay on if-else: an earlier arm wins, and a jump table
    cannot represent that priority.
    """
    if len(arms) < 4 or len(arms) > limit:
        return None
    parsed: list[tuple[int, Expr]] = []
    idx: Expr | None = None
    seen: set[int] = set()
    for cond, value in arms:
        matched = _eq_index(cond)
        if matched is None:
            return None
        key, k = matched
        if k in seen or k > 1_000_000:
            return None
        try:
            if _expr_width(key, sigs) > 32:
                return None
        except (KeyError, TypeError):
            return None
        if idx is None:
            idx = key
        elif not _same_expr(idx, key):
            return None
        seen.add(k)
        parsed.append((k, value))
    assert idx is not None
    return idx, parsed


def _if_index_switch(
    stmt: If, sigs: dict[str, Signal]
) -> tuple[Expr, list[tuple[int, list[Stmt]]], list[Stmt]] | None:
    """Right-nested `if (idx==k) body else ...` with unique k, else the tail."""
    arms: list[tuple[int, list[Stmt]]] = []
    seen: set[int] = set()
    idx: Expr | None = None
    cur: Stmt = stmt
    default: list[Stmt] = []
    while isinstance(cur, If):
        matched = _eq_index(cur.cond)
        if matched is None:
            if not arms:
                return None
            default = [cur]
            break
        key, k = matched
        if k in seen or k > 1_000_000:
            return None
        try:
            if _expr_width(key, sigs) > 32:
                return None
        except (KeyError, TypeError):
            return None
        if idx is None:
            idx = key
        elif not _same_expr(idx, key):
            default = [cur]
            break
        seen.add(k)
        arms.append((k, cur.then_body))
        if len(cur.else_body) == 1 and isinstance(cur.else_body[0], If):
            cur = cur.else_body[0]
            continue
        default = list(cur.else_body)
        break
    if idx is None or len(arms) < 4 or len(arms) > _INDEX_SWITCH_MAX:
        return None
    return idx, arms, default


def _emit_index_switch(
    dest: str,
    expr: Ternary,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int],
    emit_arm,
) -> bool:
    """Emit `idx == k ? arm_k` as a switch so only the taken arm is evaluated.

    A right-nested equality chain is a jump table: the conditions are mutually
    exclusive, and the final else is the default. Duplicate indices keep the
    if-else so an earlier arm still wins.
    """
    arms, default = _right_ternary_arms(expr)
    plan = _index_switch_plan(arms, sigs)
    if plan is None:
        return False
    idx, parsed = plan
    _emit_demand(idx, cached, lines, indent)
    sp = " " * indent
    lines.append(f"{sp}switch ({emit_expr(idx, sigs)}) {{")
    for k, value in parsed:
        lines.append(f"{sp}case {k}u: {{")
        emit_arm(dest, value, indent + 2)
        lines.append(f"{sp}  break;")
        lines.append(f"{sp}}}")
    lines.append(f"{sp}default: {{")
    emit_arm(dest, default, indent + 2)
    lines.append(f"{sp}  break;")
    lines.append(f"{sp}}}")
    lines.append(f"{sp}}}")
    return True


def _emit_ternary_priority(
    dest: str,
    expr: Ternary,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int],
    emit_arm,
) -> None:
    """Emit priority chains without deep recursion or eager later arms."""
    if _emit_index_switch(dest, expr, cached, sigs, lines, indent, scratch, emit_arm):
        return
    arms, default = _right_ternary_arms(expr)
    sp = " " * indent
    if len(arms) >= _FLAT_TERNARY_ARMS and _ternary_chain_flat_ok(arms, cached, sigs):
        for i, (cond, then_e) in enumerate(arms):
            _emit_demand(cond, cached, lines, indent)
            kw = "if" if i == 0 else "else if"
            lines.append(
                f"{sp}{kw} ({_cond_code(cond, cached, sigs, lines, indent, scratch)}) {{"
            )
            emit_arm(dest, then_e, indent + 2)
            lines.append(f"{sp}}}")
        lines.append(f"{sp}else {{")
        emit_arm(dest, default, indent + 2)
        lines.append(f"{sp}}}")
        return
    if len(arms) >= _FLAT_TERNARY_ARMS:
        # Some conditions need demand calls or wide temporaries before they
        # can be tested, so they cannot be emitted in an else-if. A one-shot
        # loop keeps those operations lazy without nested Python or C++ blocks.
        lines.append(f"{sp}do {{")
        for cond, then_e in arms:
            _emit_demand(cond, cached, lines, indent + 2)
            code = _cond_code(cond, cached, sigs, lines, indent + 2, scratch)
            lines.append(f"{sp}  if ({code}) {{")
            emit_arm(dest, then_e, indent + 4)
            lines.append(f"{sp}    break;")
            lines.append(f"{sp}  }}")
        emit_arm(dest, default, indent + 2)
        lines.append(f"{sp}}} while (false);")
        return
    _emit_demand(expr.cond, cached, lines, indent)
    lines.append(
        f"{sp}if ({_cond_code(expr.cond, cached, sigs, lines, indent, scratch)}) {{"
    )
    emit_arm(dest, expr.a, indent + 2)
    lines.append(f"{sp}}} else {{")
    emit_arm(dest, expr.b, indent + 2)
    lines.append(f"{sp}}}")


class _UncachedTempCollector:
    """Collect NBA subtree cones with a bounded, per-walk identity cache.

    Callers keep the assignment map, cached wires and stop set unchanged for
    the collector's lifetime. Shared and nested arms can then reuse the same
    results without repeatedly walking all of their descendants.
    """

    def __init__(self, cached: set[str], assigns: dict[str, Expr], stop: set[str]):
        self.cached = cached
        self.assigns = assigns
        self.stop = stop
        self._expressions: dict[int, tuple[Expr, frozenset[str]]] = {}
        self._statements: OrderedDict[int, tuple[Stmt, frozenset[str]]] = OrderedDict()
        self._expression_names = 0
        self._statement_names = 0

    def expr(self, expr: Expr) -> frozenset[str]:
        entry = self._expressions.get(id(expr))
        if entry is not None:
            return entry[1]
        names = frozenset(_uncached_names(expr, self.assigns, self.cached, self.stop))
        if len(self._expressions) < 32768 and self._expression_names + len(names) <= 250000:
            self._expressions[id(expr)] = (expr, names)
            self._expression_names += len(names)
        return names

    def statement(self, stmt: Stmt) -> frozenset[str]:
        key = id(stmt)
        entry = self._statements.get(key)
        if entry is not None:
            self._statements.move_to_end(key)
            return entry[1]
        if isinstance(stmt, NbAssign):
            names = self.expr(stmt.rhs)
        elif isinstance(stmt, If):
            found = set(self.expr(stmt.cond))
            for child in stmt.then_body:
                found.update(self.statement(child))
            for child in stmt.else_body:
                found.update(self.statement(child))
            names = frozenset(found)
        else:
            raise TypeError(stmt)
        if isinstance(stmt, If) and len(names) <= 250000:
            while self._statements and (
                len(self._statements) >= 32768 or self._statement_names + len(names) > 250000
            ):
                _, (_, evicted) = self._statements.popitem(last=False)
                self._statement_names -= len(evicted)
            self._statements[key] = (stmt, names)
            self._statement_names += len(names)
        return names

    def collect(self, stmts: list[Stmt]) -> set[str]:
        names: set[str] = set()
        for stmt in stmts:
            names.update(self.statement(stmt))
        return names


def _order_ssa_temps(
    temps: set[str],
    assigns: dict[str, Expr],
    cached: set[str],
    stop: set[str],
) -> list[str]:
    """Dependency order for a set of SSA temps (deps before users)."""
    ordered: list[str] = []
    seen: set[str] = set()

    def visit(tmp: str, *, _recur) -> None:
        if tmp in seen or tmp not in temps:
            return
        for dep in _uncached_needed(assigns[tmp], assigns, cached, stop):
            if dep in temps:
                _recur(dep, _recur=_recur)
        seen.add(tmp)
        ordered.append(tmp)

    for tmp in sorted(temps):
        visit(tmp, _recur=visit)
    return ordered


def _emit_ssa_assign(
    tmp: str,
    cached: set[str],
    assigns: dict[str, Expr],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int],
) -> None:
    sp = " " * indent
    tw = sigs[tmp].width if tmp in sigs else 32
    td = sigs[tmp].depth if tmp in sigs else 0
    if td:
        _emit_array_assign(tmp, assigns[tmp], cached, sigs, lines, indent)
    elif is_wide(tw):
        _emit_wide_assign(tmp, assigns[tmp], cached, sigs, lines, indent, scratch)
    elif _needs_limb_emit(assigns[tmp], sigs):
        tmask = mask_expr(tw)
        _emit_assign(tmp, assigns[tmp], cached, sigs, lines, indent, tmask, scratch)
    else:
        tmask = mask_expr(tw)
        rhs = emit_expr(assigns[tmp], sigs)
        if tmask:
            lines.append(f"{sp}{tmp} = ({rhs}) & {tmask};")
        else:
            lines.append(f"{sp}{tmp} = {rhs};")


def _emit_ssa_binding(
    tmp: str,
    cached: set[str],
    assigns: dict[str, Expr],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    declared: set[str],
    scratch: list[int],
    branch_assigned: set[str] | None = None,
) -> None:
    if branch_assigned is not None and tmp in branch_assigned:
        return
    if tmp in declared:
        _emit_ssa_assign(tmp, cached, assigns, sigs, lines, indent, scratch)
        if branch_assigned is not None:
            branch_assigned.add(tmp)
        return
    declared.add(tmp)
    if branch_assigned is not None:
        branch_assigned.add(tmp)
    sp = " " * indent
    tw = sigs[tmp].width if tmp in sigs else 32
    td = sigs[tmp].depth if tmp in sigs else 0
    if td:
        lines.append(f"{sp}{_storage_decl(tmp, tw, td, init=False)}")
        _emit_array_assign(tmp, assigns[tmp], cached, sigs, lines, indent)
    elif is_wide(tw):
        lines.append(f"{sp}{_storage_decl(tmp, tw, init=False)}")
        _emit_wide_assign(tmp, assigns[tmp], cached, sigs, lines, indent, scratch)
    elif _needs_limb_emit(assigns[tmp], sigs):
        tmask = mask_expr(tw)
        lines.append(f"{sp}{c_type(tw)} {tmp};")
        _emit_assign(tmp, assigns[tmp], cached, sigs, lines, indent, tmask, scratch)
    else:
        tmask = mask_expr(tw)
        rhs = emit_expr(assigns[tmp], sigs)
        if tmask:
            lines.append(f"{sp}{c_type(tw)} {tmp} = ({rhs}) & {tmask};")
        else:
            lines.append(f"{sp}{c_type(tw)} {tmp} = {rhs};")


def _emit_branch_hoist(
    hoist: set[str],
    cached: set[str],
    assigns: dict[str, Expr],
    stop: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    declared: set[str],
    scratch: list[int],
    demanded: set[str],
    branch_assigned: set[str] | None = None,
) -> None:
    """Bind SSA temps shared by then/else once before the enclosing if."""
    if not hoist:
        return
    if branch_assigned is None:
        branch_assigned = set()
    order = _order_ssa_temps(hoist, assigns, cached, stop)
    demand: set[str] = set()
    for tmp in order:
        for dep in expr_ids(assigns[tmp]):
            if dep in cached:
                demand.add(dep)
    for dep in sorted(demand):
        if dep in demanded:
            continue
        demanded.add(dep)
        lines.append(_eval_invoke(dep, indent))
    for tmp in order:
        _emit_ssa_binding(
            tmp, cached, assigns, sigs, lines, indent, declared, scratch, branch_assigned
        )


def _collect_top_gate_demands(
    stmts: list[Stmt],
    cached: set[str],
    assigns: dict[str, Expr],
    stop: set[str],
) -> set[str]:
    """Cached wires needed only by top-level hold stmt gates / bare NBAs.

    Mega coalescer SSA under nested `if (arbiter)` stays out of the hold-entry
    eval list so a false outer gate does not pay hundreds of `__ok` checks;
    `_emit_nba_tree` still CSE-s those evals at first use inside the arm.
    """
    demand: set[str] = set()

    def note_expr(expr: Expr) -> None:
        for dep in expr_ids(expr):
            if dep in cached:
                demand.add(dep)
        for tmp in _uncached_needed(expr, assigns, cached, stop):
            for dep in expr_ids(assigns[tmp]):
                if dep in cached:
                    demand.add(dep)

    for stmt in stmts:
        if isinstance(stmt, NbAssign):
            note_expr(stmt.rhs)
        elif isinstance(stmt, If):
            note_expr(stmt.cond)
        else:
            raise TypeError(stmt)
    return demand


def internal_cone(
    root: str,
    assigns: dict[str, Expr],
    cached: set[str],
    stop: set[str],
) -> list[str]:
    """Topological internals used only to compute `root`."""
    needed: list[str] = []
    seen: set[str] = set()
    stack: list[tuple[str, bool]] = [(root, False)]
    while stack:
        name, expanded = stack.pop()
        if expanded:
            if name != root:
                needed.append(name)
            continue
        if name in seen or name in stop or name not in assigns:
            continue
        if name != root and name in cached:
            continue
        seen.add(name)
        stack.append((name, True))
        for dep in expr_ids(assigns[name]):
            stack.append((dep, False))
    return needed


def cached_deps(root: str, assigns: dict[str, Expr], cached: set[str], stop: set[str]) -> list[str]:
    deps: list[str] = []
    seen: set[str] = set()
    stack = [root]
    while stack:
        name = stack.pop()
        if name in seen or name in stop or name not in assigns:
            continue
        seen.add(name)
        if name != root and name in cached:
            deps.append(name)
            continue
        stack.extend(expr_ids(assigns[name]))
    return deps


def _is_ssa_temp(name: str) -> bool:
    suffix = name[name.rfind("_") + 1:]
    return len(suffix) > 1 and suffix[0] == "t" and suffix[1:].isdigit()


def skip_partition_key(name: str) -> str:
    """Coarsen skip activity the way ESSENT coarsens CCSS partitions.

    Per-wire invalidation stores explode on GPU-sized nets. Wires that share a
    Chisel instance prefix share one generation counter, so a leaf change bumps
    O(partitions) instead of O(wires). Strip SSA temps (`t12`) first so a
    decoder helper does not get its own partition.

    L2 slice SSA nets are special: after stripping `tN`, ~10k eval caches share
    a single `l2_slices_N` generation, so any slice activity re-evaluates the
    whole cone (dominant cost on the ARTI DRM path). Named submodules keep a
    4-token key; pure-SSA names under a slice are hashed into 64 buckets so
    related temps can skip independently without one part per wire.
    """
    toks = name.split("_")
    while toks and _is_ssa_temp(toks[-1]):
        toks.pop()
    if toks and toks[0] in {"system", "gpu"}:
        toks = toks[1:]
    if not toks:
        return name
    # vectorCoalescer / fmaAlu holds were one multi-100KB method each because
    # every reg shared `computeUnits_N_core_vectorCoalescer`. Bucket like L2
    # SSA so idle subtrees can sleep independently on the busy CU path.
    if (
        len(toks) >= 4
        and toks[0] == "computeUnits"
        and toks[2] == "core"
        and toks[3] == "vectorCoalescer"
    ):
        m = re.search(r"_t(\d+)$", name)
        b = int(m.group(1)) % 32 if m else (zlib.adler32(name.encode()) & 31)
        return f"computeUnits_{toks[1]}_core_vectorCoalescer_b{b}"
    if (
        len(toks) >= 5
        and toks[0] == "computeUnits"
        and toks[2] == "core"
        and toks[3] == "vector"
        and toks[4] == "fmaAlu"
    ):
        lane = toks[6] if len(toks) > 6 and toks[5] == "lanes" else "x"
        m = re.search(r"_t(\d+)$", name)
        b = int(m.group(1)) % 16 if m else (zlib.adler32(name.encode()) & 15)
        return f"computeUnits_{toks[1]}_core_vector_fmaAlu_l{lane}_b{b}"
    if toks[0] == "computeUnits" and len(toks) >= 7:
        return "_".join(toks[:7])
    if toks[0] == "l2":
        if len(toks) >= 4:
            return "_".join(toks[:4])
        # Pure `l2_slices_N` after SSA strip — bucket by the original temp id.
        # 64 buckets: enough to split the ~10k SSA caches without exploding
        # per-leaf invalidation fanout (256 buckets regressed probe wall clock).
        if len(toks) == 3 and toks[1] == "slices" and toks[2].isdigit():
            m = re.search(r"_t(\d+)$", name)
            if m:
                return f"l2_slices_{toks[2]}_b{int(m.group(1)) % 64}"
        return "_".join(toks)
    # Host AXI response fanout: keep bits/ready/valid in separate gens so a
    # single leaf bump does not invalidate the whole `memoryAxi_io_response`
    # family (tiny evals called from nearly every NBA shard).
    if toks[0] == "memoryAxi" and len(toks) >= 4:
        return "_".join(toks[:4])
    # Compute-unit pipeline stages: keep CU index + first submodule so a
    # scoreboard leaf does not invalidate the whole CU SSA fanout.
    if toks[0] == "computeUnits" and len(toks) >= 4:
        return "_".join(toks[:4])
    # `host_host_core_rp_*` is the fixed-function ROP / clipper / texture cone —
    # the scanout engine, and the hottest thing in the ARTI model. Profiling put
    # 52% of a scanout-active tick inside its 91 `eval_*` methods (0% with the
    # scanout off), and they all shared one generation counter. Splitting by
    # submodule + hash bucket takes the largest partition from 91 wires to 23
    # and measured 1.32x active / 1.73x idle.
    #
    # It does NOT explain the cost, though: re-profiling after the split moved
    # `host_host_*` only 52.3% -> 47.6%. These wires read a common set of
    # leaves, so one scanout state change still invalidates every sub-bucket.
    # The cone is genuinely recomputing wide pixel work each cycle; the lever
    # for that is the code the compiler sees, not the partition granularity.
    if toks[0] == "host" and len(toks) >= 4 and toks[1:3] == ["host", "core"]:
        m = re.search(r"_t(\d+)$", name)
        b = int(m.group(1)) % 16 if m else (zlib.adler32(name.encode()) & 15)
        return f"host_host_core_{toks[3]}_b{b}"
    if len(toks) >= 3:
        return "_".join(toks[:3])
    return "_".join(toks)


def _partition_maps(
    cached: set[str],
    wire_deps: dict[str, AbstractSet[str]],
    eager_of: dict[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, list[int]], int]:
    if len(cached) <= 128:
        uniq_sets = sorted(
            {frozenset(deps) for deps in wire_deps.values()},
            key=lambda s: tuple(sorted(s)),
        )
        part_id = {s: i for i, s in enumerate(uniq_sets)}
        wire_part = {w: part_id[frozenset(wire_deps[w])] for w in sorted(cached)}
    else:
        eager_of = eager_of or {}

        def key(w: str) -> str:
            r = eager_of.get(w)
            return skip_partition_key(w) if r is None else f"__eager{r}"

        keys = sorted({key(w) for w in cached})
        part_of = {k: i for i, k in enumerate(keys)}
        wire_part = {w: part_of[key(w)] for w in sorted(cached)}
    leaf_parts: dict[str, list[int]] = defaultdict(list)
    partition_of = wire_part.__getitem__
    wires = sorted(wire_part, key=partition_of)
    for part, group in groupby(wires, key=partition_of):
        # Eager wires often share the same leaves. Walk each distinct cone
        # once and append the partition ID only for its first occurrence.
        for leaves in {frozenset(wire_deps[wire]) for wire in group}:
            for leaf in leaves:
                parts = leaf_parts[leaf]
                if not parts or parts[-1] != part:
                    parts.append(part)
    return wire_part, dict(leaf_parts), max(wire_part.values(), default=-1) + 1


_EAGER = os.environ.get("FLASHSIM_EAGER", "1") != "0"
_EAGER_KEY_RE = re.compile(os.environ.get("FLASHSIM_EAGER_RE", r".*"))
_EAGER_CHUNK = 1024
_EAGER_SPLIT = os.environ.get("FLASHSIM_EAGER_SPLIT", "1") != "0"


def _eager_batch_size() -> int:
    value = os.environ.get("FLASHSIM_EAGER_BATCH", "0")
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError("FLASHSIM_EAGER_BATCH must be a nonnegative integer")
    limit = int(value)
    if limit and (not _EAGER or not _EAGER_SPLIT or _EAGER_KEY_RE.pattern != r".*"):
        raise ValueError("FLASHSIM_EAGER_BATCH requires all wires and split eager passes")
    return limit


def _batch_eager_passes(groups: list[list[str]], cdeps: dict[str, list[str]],
                        limit: int) -> list[list[str]]:
    """Combine adjacent passes without splitting a leaf set or reordering logic."""
    # All cached nodes must participate. Contracting contiguous intervals
    # of a topological order cannot introduce pass-level dependency cycles.
    seen: set[str] = set()
    batches: list[list[str]] = []
    for group in groups:
        for wire in group:
            if any(dep not in seen for dep in cdeps.get(wire, ())):
                raise ValueError("cannot batch passes with an unproven dependency order")
            seen.add(wire)
        if not batches or len(batches[-1]) + len(group) > limit:
            batches.append([])
        batches[-1].extend(group)
    return batches


def _ordered_leaf_sets(leaf_sets):
    """Order by (size, sorted contents) without sorting singleton-size keys."""
    by_size = defaultdict(list)
    for leaves in leaf_sets:
        by_size[len(leaves)].append(leaves)
    ordered = []
    for size in sorted(by_size):
        group = by_size[size]
        if len(group) > 1:
            group.sort(key=sorted)
        ordered.extend(group)
    return ordered


def _eager_members(cached: set[str], cdeps: dict[str, list[str]]) -> list[set[str]]:
    # The default selects every cached wire in one region. It cannot re-enter
    # across an outside cache, so skip the naming scan and reverse edges.
    if _EAGER_KEY_RE.pattern == r".*":
        return [cached]
    seeds: dict[str, set[str]] = defaultdict(set)
    for w in cached:
        m = _EAGER_KEY_RE.match(skip_partition_key(w))
        if m:
            seeds[m.group(1) if m.groups() else ""].add(w)
    users: dict[str, list[str]] = defaultdict(list)
    for w, ds in cdeps.items():
        for d in ds:
            users[d].append(w)
    def close(region: set[str]) -> set[str]:
        while True:
            below: set[str] = set()
            stack = [d for w in region for d in cdeps.get(w, ()) if d not in region]
            while stack:
                d = stack.pop()
                if d in below or d in region:
                    continue
                below.add(d)
                stack.extend(cdeps.get(d, ()))
            above: set[str] = set()
            stack = [u for w in region for u in users.get(w, ()) if u not in region]
            while stack:
                u = stack.pop()
                if u in above or u in region:
                    continue
                above.add(u)
                stack.extend(users.get(u, ()))
            loop = below & above
            if not loop:
                return region
            region |= loop

    # Slices that share a closure wire, or read each other, must be one pass:
    # a pass stamps itself done on entry, so a foreign pass reading it
    # mid-flight would see stale values.
    sets = [close(set(m)) for _k, m in sorted(seeds.items())]
    merged = True
    while merged:
        merged = False
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                a, b = sets[i], sets[j]
                a_reads_b = any(d in b for w in a for d in cdeps.get(w, ()))
                b_reads_a = any(d in a for w in b for d in cdeps.get(w, ()))
                if (a & b) or (a_reads_b and b_reads_a):
                    sets[i] = close(a | b)
                    del sets[j]
                    merged = True
                    break
            if merged:
                break
    return sets


def _eager_regions(
    cached: set[str],
    cdeps: dict[str, list[str]],
    wire_deps: dict[str, AbstractSet[str]],
) -> tuple[dict[str, int], list[list[str]]]:
    """Cached wires to evaluate as straight-line passes instead of lazily.

    Seeds are the cached wires whose skip key matches `FLASHSIM_EAGER_RE`
    (all of them by default; a capture group makes one region per match).
    On GpuHostSystemAxi an L2 slice's SSA cone reads the slice state regs
    almost everywhere, so one state change invalidated ~16k lazy evals at
    once; each paid a call and an `__ok` check and re-inlined the uncached
    temps it shares with its neighbours, ~11 MB of code per active fill
    cycle. A topologically ordered pass computes each shared temp once with
    no per-wire dispatch.

    Any outside wire that both feeds a region and reads it is pulled in, so a
    region never re-enters itself through a foreign eval.
    Each region is then split into one pass per exact leaf set, so a leaf
    change reruns only the wires that read it. A wire's deps read a subset
    of its leaves, so passes ordered by leaf-set size never re-enter.
    Returns (wire -> pass id, pass id -> wires in topological order).
    """
    batch = _eager_batch_size()
    if not _EAGER or len(cached) <= 128:
        return {}, []
    eager_of: dict[str, int] = {}
    regions: list[list[str]] = []
    for region in _eager_members(cached, cdeps):
        order: list[str] = []
        seen: set[str] = set()
        for root in sorted(region):
            if root in seen:
                continue
            stack2: list[tuple[str, bool]] = [(root, False)]
            while stack2:
                w, done = stack2.pop()
                if done:
                    order.append(w)
                    continue
                if w in seen:
                    continue
                seen.add(w)
                stack2.append((w, True))
                for d in cdeps.get(w, ()):
                    if d in region and d not in seen:
                        stack2.append((d, False))
        if not _EAGER_SPLIT:
            groups = [order]
        else:
            by_leaves: dict[frozenset[str], list[str]] = defaultdict(list)
            for w in order:
                by_leaves[frozenset(wire_deps[w])].append(w)
            groups = [
                by_leaves[k]
                for k in _ordered_leaf_sets(by_leaves)
            ]
            if batch:
                groups = _batch_eager_passes(groups, cdeps, batch)
        for group in groups:
            rid = len(regions)
            for w in group:
                eager_of[w] = rid
            regions.append(group)
    sizes = sorted((len(g) for g in regions), reverse=True) or [0]
    print(
        f"[eager] {sum(len(g) for g in regions)}/{len(cached)} cached wires in "
        f"{len(regions)} passes, largest {sizes[:8]}, "
        f"singletons {sum(1 for s in sizes if s == 1)}",
        file=sys.stderr,
    )
    return eager_of, regions


def _pass_inputs(
    regions: list[list[str]],
    eager_of: dict[str, int],
    assigns: dict[str, Expr],
    cached: set[str],
    stop: set[str],
    wire_deps: dict[str, AbstractSet[str]],
    cdeps: dict[str, list[str]],
) -> tuple[list[set[str]], dict[str, list[int]]]:
    """Per pass: leaves it reads other than through another pass, and for
    each pass wire the other passes that read it.

    A pass whose own page moved can still skip its work when none of those
    leaves changed and no upstream pass wire changed value.
    """
    direct: list[set[str]] = []
    consumers: dict[str, set[int]] = defaultdict(set)
    for r, order in enumerate(regions):
        leaves: set[str] = set()
        seen: set[str] = set()
        for w in order:
            stack = list(expr_ids(assigns[w])) if w in assigns else []
            while stack:
                name = stack.pop()
                if name in seen:
                    continue
                seen.add(name)
                if name in stop or name not in assigns:
                    leaves.add(name)
                elif name in cached:
                    q = eager_of.get(name)
                    if q is None:
                        leaves |= wire_deps[name]
                    elif q != r:
                        consumers[name].add(r)
                else:
                    stack.extend(expr_ids(assigns[name]))
        direct.append(leaves)
    return direct, {w: sorted(v) for w, v in consumers.items()}


_BUMP_INLINE = 6
# Hold wake sets are the widest invalidation edge in a GPU-sized design: a
# single L2 / host-bridge leaf can be read by a third of all hold groups, so
# the fanout runs into the thousands. Setting one bit per woken hold is then
# the widest invalidation edge in the commit path, and a set wider than the
# 64-bit word count of `_h_need` is cheaper to apply as a precomputed word
# mask (3.5x fewer ops on GpuHostSystemAxi, and it vectorises).
#
# Off by default: it measured dead neutral (1.003x geomean over 15 interleaved
# rounds) because commit only runs ~0.7 dirty slots per tick on a live design,
# so the whole wake-construction path is under 1% of a cycle. FLASHSIM_WAKE_PACK=1
# enables it; worth revisiting on a workload with real state churn, where that
# term stops being negligible.
_WAKE_PACK_WORDS = 0  # hold-word count, set by emit_cpp
_WAKE_PACK_DEFAULT = "0"


def _wake_pack_enabled() -> bool:
    return os.environ.get("FLASHSIM_WAKE_PACK", _WAKE_PACK_DEFAULT) != "0"


@dataclass(frozen=True, slots=True)
class _InvalidationTable:
    index: int
    size: int


_LeafPages = tuple[int, ...] | _InvalidationTable


def _freeze_invalidation_tables(
    pending: dict[str, list[int]],
) -> tuple[dict[str, _LeafPages], deque[tuple[int, ...]]]:
    # Sorted, not insertion order: leaf_parts is discovered by walking a set of
    # wire names, so its order follows PYTHONHASHSEED. Numbering the tables by
    # discovery order makes the emitted C++ differ between two runs of the same
    # input, which defeats ccache and makes a binary unreproducible from source.
    leaf_parts: dict[str, _LeafPages] = {}
    tables: dict[tuple[int, ...], _InvalidationTable] = {}
    for leaf in sorted(pending):
        # Take ownership of each list individually. Keeping both complete
        # collections alive would duplicate the page references.
        pages = tuple(pending.pop(leaf))
        if len(pages) > _BUMP_INLINE:
            # Each leaf needs only the emitted table's index and extent.
            leaf_parts[leaf] = tables.setdefault(
                pages, _InvalidationTable(len(tables), len(pages)))
        else:
            leaf_parts[leaf] = pages
    return leaf_parts, deque(tables)


def _cond_stop_leaves(
    cond: Expr,
    assigns: dict[str, Expr],
    stop: set[str],
    wire_deps: dict[str, AbstractSet[str]],
) -> set[str]:
    leaves: set[str] = set()
    for name in expr_ids(cond):
        if name in stop or name not in assigns:
            leaves.add(name)
        elif name in wire_deps:
            leaves |= wire_deps[name]
        else:
            leaves |= cone_leaves(name, assigns, stop)
    return leaves


def _stmt_stop_leaves(
    stmt: Stmt,
    assigns: dict[str, Expr],
    stop: set[str],
    wire_deps: dict[str, AbstractSet[str]],
) -> set[str]:
    """Leaves that can change what a hold statement does, data path included.

    Waking on condition leaves alone is unsound: `_h_busy` only survives while
    the body keeps changing a value, so a hold whose next value happens to
    repeat for one cycle goes to sleep and then misses every later data-path
    edge under a steady condition.
    """
    leaves: set[str] = set()

    def walk(stmts: list[Stmt], *, _recur) -> None:
        for s in stmts:
            if isinstance(s, NbAssign):
                leaves.update(_cond_stop_leaves(s.rhs, assigns, stop, wire_deps))
            elif isinstance(s, If):
                leaves.update(_cond_stop_leaves(s.cond, assigns, stop, wire_deps))
                _recur(s.then_body, _recur=_recur)
                _recur(s.else_body, _recur=_recur)
            else:
                raise TypeError(s)

    walk([stmt], _recur=walk)
    return leaves


_EMPTY_WAKE_DEPS: frozenset[str] = frozenset()


def _stmt_cut_leaves(
    stmt: Stmt,
    assigns: dict[str, Expr],
    stop: set[str],
    cut: set[str],
    memo: dict[str, tuple[frozenset[str], frozenset[str]]],
) -> tuple[set[str], set[str]]:
    """`_stmt_stop_leaves`, but a wire in `cut` is a dependency of its own.

    An eager pass wakes the holds that read a cut wire when its value moves,
    so the leaves behind it need no direct wake edge.
    Returns (leaves, cut wires).
    """

    def of(root: str) -> tuple[frozenset[str], frozenset[str]]:
        stack: list[tuple[str, bool]] = [(root, False)]
        while stack:
            name, expanded = stack.pop()
            if name in memo:
                continue
            if name in cut:
                memo[name] = (_EMPTY_WAKE_DEPS, frozenset((name,)))
                continue
            if name in stop or name not in assigns:
                memo[name] = (frozenset((name,)), _EMPTY_WAKE_DEPS)
                continue
            deps = expr_ids(assigns[name])
            if not expanded:
                stack.append((name, True))
                stack.extend((d, False) for d in deps if d not in memo)
                continue
            if len(deps) == 1:
                memo[name] = memo[next(iter(deps))]
                continue
            leaves: set[str] = set()
            wires: set[str] = set()
            for dep in deps:
                a, b = memo[dep]
                leaves |= a
                wires |= b
            memo[name] = (frozenset(leaves) if leaves else _EMPTY_WAKE_DEPS,
                          frozenset(wires) if wires else _EMPTY_WAKE_DEPS)
        return memo[root]

    leaves: set[str] = set()
    wires: set[str] = set()

    def note(expr: Expr) -> None:
        for name in expr_ids(expr):
            a, b = of(name)
            leaves.update(a)
            wires.update(b)

    def walk(stmts: list[Stmt], *, _recur) -> None:
        for s in stmts:
            if isinstance(s, NbAssign):
                note(s.rhs)
            elif isinstance(s, If):
                note(s.cond)
                _recur(s.then_body, _recur=_recur)
                _recur(s.else_body, _recur=_recur)
            else:
                raise TypeError(s)

    walk([stmt], _recur=walk)
    return leaves, wires


def _collect_hold_wakes(
    buckets: list[tuple[str, list[Stmt]]],
    assigns: dict[str, Expr],
    stop: set[str],
    cut: set[str],
    wire_deps: dict[str, AbstractSet[str]],
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    leaf_holds: dict[str, list[int]] = defaultdict(list)
    region_holds: dict[str, list[int]] = defaultdict(list)
    memo: dict[str, tuple[frozenset[str], frozenset[str]]] = {}

    # Deduplicate within the current bucket. Appending each index in order
    # keeps the full dependency tables sorted without a second copy.
    for index, (_, stmts) in enumerate(buckets):
        leaves: set[str] = set()
        wires: set[str] = set()
        for stmt in stmts:
            if cut:
                stmt_leaves, stmt_wires = _stmt_cut_leaves(stmt, assigns, stop, cut, memo)
                leaves.update(stmt_leaves)
                wires.update(stmt_wires)
            else:
                leaves.update(_stmt_stop_leaves(stmt, assigns, stop, wire_deps))
        for leaf in leaves:
            leaf_holds[leaf].append(index)
        for wire in wires:
            region_holds[wire].append(index)
    return dict(leaf_holds), dict(region_holds)


def _hold_wake_tables(leaf_holds: dict[str, list[int]]) -> dict[tuple[int, ...], int]:
    # Sorted for the same reproducibility reason as _freeze_invalidation_tables.
    tables: dict[tuple[int, ...], int] = {}
    for leaf in sorted(leaf_holds):
        key = tuple(leaf_holds[leaf])
        if len(key) > _BUMP_INLINE and key not in tables:
            tables[key] = len(tables)
    return tables


def _hold_wake_packed(
    leaf_holds: dict[str, list[int]], nw: int
) -> dict[tuple[int, ...], int]:
    """Wake sets to store as 64-bit word masks instead of bit lists."""
    if not nw:
        return {}
    tables: dict[tuple[int, ...], int] = {}
    for leaf in sorted(leaf_holds):
        key = tuple(leaf_holds[leaf])
        if len(key) <= nw or key in tables:
            continue
        tables[key] = len(tables)
    return tables


def _sparse_hold_masks(holds: tuple[int, ...]) -> list[tuple[int, int]]:
    words: dict[int, int] = defaultdict(int)
    for hold in holds:
        words[hold >> 6] |= 1 << (hold & 63)
    return sorted(words.items())


def _hold_wake_sparse(
    leaf_holds: dict[str, list[int]],
) -> dict[tuple[int, ...], tuple[int, int]]:
    """Dense hold sets as nonzero word-mask pairs, without scanning zero words.

    A pair of uint64 values occupies 16 bytes versus two bytes per legacy
    hold ID. Require at least eight IDs per
    touched word, keeping constant-table storage no larger than the ID list.
    """
    tables: dict[tuple[int, ...], tuple[int, int]] = {}
    for leaf in sorted(leaf_holds):
        holds = tuple(leaf_holds[leaf])
        if len(holds) <= _BUMP_INLINE or holds in tables:
            continue
        count = len(_sparse_hold_masks(holds))
        if count and 8 * count <= len(holds):
            tables[holds] = (len(tables), count)
    return tables


def _bump_sig(
    leaf: str, leaf_parts: Mapping[str, _LeafPages]
) -> tuple[_LeafPages, tuple[int, ...]]:
    """Invalidation + wake signature for a committed leaf."""
    return (leaf_parts.get(leaf, ()), tuple(_LEAF_HOLDS.get(leaf, ())))


def _emit_bump_sig(
    parts: _LeafPages,
    holds: tuple[int, ...],
    lines: _LineSink,
    indent: int,
    once: bool = False,
) -> None:
    sp = " " * indent
    if isinstance(parts, _InvalidationTable):
        i = parts.index
        if once:
            # Pages are only compared for equality, so registers sharing a
            # table need one bump per commit, not one each.
            gen = " _pg_gen++;" if _PAGE_GEN else ""
            lines.append(
                f"{sp}if (_bst[{i}] != _bep) {{ _bst[{i}] = _bep; "
                f"fs_bump(_pg, _inv{i}, {parts.size}u);{gen} }}"
            )
        else:
            lines.append(f"{sp}fs_bump(_pg, _inv{i}, {parts.size}u);")
            _note_page_gen(lines, indent)
    else:
        for p in parts:
            lines.append(f"{sp}_pg[{p}]++;")
            _note_page_gen(lines, indent)
    if not holds:
        return
    if len(holds) <= _BUMP_INLINE:
        # Must arm _h_any as well: the dispatch loop walks the summary, so a
        # direct _h_need update that skips it leaves the hold asleep forever.
        for k in holds:
            word, bit = k >> 6, k & 63
            lines.append(f"{sp}_h_need[{word}] |= 1ull << {bit};")
            lines.append(
                f"{sp}if (!_h_any[{word >> 6}]) ++_h_words; "
                f"_h_any[{word >> 6}] |= 1ull << {word & 63};"
            )
        return
    packed = _HOLD_WAKE_PACKED.get(holds)
    if packed is not None:
        lines.append(
            f"{sp}fs_wake_mask(_h_need, _h_any, &_h_words, _hwm{packed}, "
            f"{_WAKE_PACK_WORDS}u);"
        )
        return
    sparse = _HOLD_WAKE_SPARSE.get(holds)
    if sparse is not None:
        i, count = sparse
        lines.append(
            f"{sp}fs_wake_sparse(_h_need, _h_any, &_h_words, _hws{i}, {count}u);"
        )
        return
    i = _HOLD_WAKE_TABLES[holds]
    lines.append(
        f"{sp}fs_wake(_h_need, _h_any, &_h_words, _hw{i}, {len(holds)}u);"
    )


def _report_wake_locality(
    name: str,
    hold_buckets: list[tuple[str, list[Stmt]]],
    leaf_holds: dict[str, list[int]],
    always_body: list[Stmt],
) -> None:
    """FLASHSIM_WAKE_STATS=1: how much of the wake set is cross-partition.

    A hold is bucketed by its write partition, so a leaf in the same partition
    is a genuine dependency and a leaf in another one is a candidate false
    edge. On a GPU every slice also reads the shared interconnect and the
    host bridge, so the candidate share is the thing that decides whether a
    partition-scoped wake set is worth building.
    """
    if not os.environ.get("FLASHSIM_WAKE_STATS"):
        return
    wkeys = {_stmt_bucket_key(s) for s in always_body}
    hold_part = [skip_partition_key(k) for k, _ in hold_buckets]
    part_id = {k: i for i, k in enumerate(sorted(set(hold_part)))}
    same = cross = 0
    per_hold = Counter()
    for leaf, hs in leaf_holds.items():
        lp = part_id.get(skip_partition_key(leaf))
        for h in hs:
            if lp is None or lp == part_id[hold_part[h]]:
                same += 1
            else:
                cross += 1
                per_hold[hold_part[h]] += 1
    tot = same + cross
    edges = sum(len(v) for v in leaf_holds.values())
    print(
        f"[wakestats] {name}: stmts={len(always_body)} leaves={len(leaf_holds)} "
        f"distinct-write-keys={len(wkeys)} "
        f"holds={len(hold_buckets)} wake-edges={edges} "
        f"same-part={same} ({100.0*same/max(tot,1):.1f}%)"
    )
    for k, c in per_hold.most_common(8):
        print(f"    {k}: {c} cross edges")


def _bump_parts(
    leaf: str,
    leaf_parts: dict[str, _LeafPages],
    lines: _LineSink,
    indent: int,
    once: bool = False,
) -> None:
    parts, holds = _bump_sig(leaf, leaf_parts)
    _emit_bump_sig(parts, holds, lines, indent, once)
    _emit_pass_wake(_LEAF_PASSES.get(leaf, ()), lines, indent)


def _pass_summary_init(nwords: int) -> str:
    """One bit per `_p_need` word. The tail of the last word stays clear."""
    nsw = (nwords + 63) // 64
    parts: list[str] = []
    for sw in range(nsw):
        live = min(64, max(0, nwords - sw * 64))
        if live >= 64:
            parts.append("~0ull")
        elif live <= 0:
            parts.append("0ull")
        else:
            parts.append(f"{(1 << live) - 1:#x}ull")
    return ", ".join(parts)


def _drained_regions(regions: list[list[str]], eager_of: dict[str, int],
                     cdeps: dict[str, list[str]], pass_bit: dict[int, int]) -> set[int]:
    """Ready regions with a complete, earlier ready dependency closure.

    Custom eager grouping can place a producer after its consumer. Retain
    lazy evaluation for that domain rather than assume the ascending drain
    has refreshed dependencies that are not themselves scheduled.
    """
    drained: set[int] = set()
    for r in sorted(pass_bit):
        region = set(regions[r])
        foreign = {d for w in regions[r] for d in cdeps.get(w, ()) if d not in region}
        if all(eager_of.get(d) in drained for d in foreign):
            drained.add(r)
    return drained


def _force_wake_method(nparts: int, nholds: int, npasses: int,
                       page_generation: bool) -> list[str]:
    """Force a complete evaluation without leaving worklist summaries stale."""
    lines = ["  void _force_wake_all() {"]
    if nparts:
        lines.append(f"    for (unsigned i = 0; i < {nparts}u; ++i) ++_pg[i];")
    if page_generation:
        lines.append("    ++_pg_gen;")
    for count, pending, summary, summary_count in (
        (nholds, "_h_busy", "_h_any", "_h_words"),
        (npasses, "_p_need", "_p_any", "_p_words"),
    ):
        if not count:
            continue
        nwords = (count + 63) // 64
        lines.append(f"    for (unsigned i = 0; i < {nwords}u; ++i) {pending}[i] = ~0ull;")
        if count & 63:
            lines.append(f"    {pending}[{nwords - 1}] = {(1 << (count & 63)) - 1:#x}ull;")
        masks = _pass_summary_init(nwords).split(", ")
        for i, mask in enumerate(masks):
            lines.append(f"    {summary}[{i}] = {mask};")
        lines.append(f"    {summary_count} = {len(masks)}u;")
    lines.append("  }")
    lines.append("")
    return lines


def _emit_pass_wake(passes, lines: _LineSink, indent: int) -> None:
    words: dict[int, int] = defaultdict(int)
    for r in passes:
        words[_PASS_BIT[r] >> 6] |= 1 << (_PASS_BIT[r] & 63)
    for w, mask in sorted(words.items()):
        lines.append(f"{' ' * indent}_p_need[{w}] |= {mask:#x}ull;")
        # The dispatch loop walks `_p_any`, so a bare `_p_need` update leaves
        # the pass asleep until some other wake arms this word.
        lines.append(
            f"{' ' * indent}if (!_p_any[{w >> 6}]) ++_p_words; "
            f"_p_any[{w >> 6}] |= (1ull << {w & 63}u);"
        )


def _emit_pass_tables(lines: _LineSink, cls: str, pass_bit: dict[int, int],
                      drained: set[int], regions: list[list[str]],
                      wire_part: dict[str, int]) -> list[str] | None:
    """Share ready-pass guards while retaining lazy dependency fallbacks.

    Address-taking thousands of tiny `_pn` wrappers adds an instruction-cache
    and branch cost on active models. Their guards have identical structure;
    encode just their typed member pointers and page IDs in a table instead.
    Non-drained regions still invoke their complete original dependency walk.
    Keep the wrappers available for diagnostics and the legacy control mode.
    """
    passes = sorted(pass_bit)
    uniform = os.environ.get("FLASHSIM_UNIFORM_PASSES", "1") != "0" and bool(drained)
    lines.append(f"    using PassFn = void ({cls}::*)();")
    lines.append("    static const PassFn kPasses[] = {")
    for i, r in enumerate(passes):
        target = f"_eager{r}_0" if uniform and r in drained else f"_pn{r}"
        comma = "," if i + 1 < len(passes) else ""
        lines.append(f"      &{cls}::{target}{comma}")
    lines.append("    };")
    if not uniform:
        return None
    fallback = any(r not in drained for r in passes)
    lines.extend([
        "    struct PassGuard {",
        f"      uint32_t {cls}::*generation;",
        f"      uint32_t {cls}::*data;",
        f"      uint8_t {cls}::*pending;",
        "      unsigned page, data_page;",
        "    };",
        "    static const PassGuard kPassGuards[] = {",
    ])
    extra: list[str] = []
    for i, r in enumerate(passes):
        comma = "," if i + 1 < len(passes) else ""
        if r not in drained:
            lines.append(f"      {{nullptr, nullptr, nullptr, 0u, 0u}}{comma}")
            continue
        part = wire_part[regions[r][0]]
        lines.append(f"      {{&{cls}::_eg{r}, &{cls}::_ed{r}, &{cls}::_up{r}, "
                     f"{part}u, {_PASS_PAGE[r]}u}}{comma}")
        nchunks = (len(regions[r]) + _EAGER_CHUNK - 1) // _EAGER_CHUNK
        if nchunks > 1:
            # The bitmap index is not the region ID: unused regions leave gaps.
            extra.append(f"                case {i}u:")
            extra.extend(f"                  _eager{r}_{k}();" for k in range(1, nchunks))
            extra.append("                  break;")
    lines.append("    };")
    body = ["            const auto &guard = kPassGuards[i];"]
    if fallback:
        body.extend([
            "            if (!guard.generation) { (this->*kPasses[i])(); }",
            "            else {",
        ])
    body.extend([
        "            if (this->*guard.generation != _pg[guard.page]) {",
        # This write must happen even when the data guard skips evaluation.
        "              this->*guard.generation = _pg[guard.page];",
        "              if (this->*guard.data != _pg[guard.data_page] || this->*guard.pending) {",
        "                this->*guard.data = _pg[guard.data_page];",
        "                this->*guard.pending = 0;",
        "                (this->*kPasses[i])();",
    ])
    if extra:
        body.append("                switch (i) {")
        body.extend(extra)
        body.extend(["                  default: break;", "                }"])
    body.extend(["              }", "            }"])
    if fallback:
        body.append("            }")
    return body


def _emit_pass_dispatch(lines: _LineSink, npw: int, npass: int,
                        body: list[str] | None = None, *,
                        direct: dict[int, list[int]] | None = None,
                        profile: bool = False) -> None:
    """Drain woken passes through a summary-of-words bitmap.

    A flat scan re-reads every `_p_need` word on every tick. Passes are
    topological — a pass only wakes a later one — so one ascending drain
    that re-reads each word still sees every same-tick wake. The summary
    scan has to preserve that: re-read the current word (a later bit in
    the same word must run now) and merge summary bits above the cursor
    (a later word in this group may have been idle when the snapshot was
    taken). Earlier words are not revisited, matching the old scan.
    """
    nsw = (npw + 63) // 64
    # The loop body is several instructions per summary word. When every
    # word is idle, one OR is enough and the cursor machinery stays cold.
    lines.append("    if (_p_words) {")
    lines.append(f"    for (unsigned sw = 0; sw < {nsw}u; sw++) {{")
    lines.append("      uint64_t sw_bits = _p_any[sw];")
    lines.append("      while (sw_bits) {")
    lines.append("        unsigned si = (unsigned)__builtin_ctzll(sw_bits);")
    lines.append("        sw_bits &= sw_bits - 1ull;")
    lines.append("        unsigned w = (sw << 6) + si;")
    lines.append(f"        if (w >= {npw}u) break;")
    lines.append("        uint64_t bits;")
    if profile:
        lines.append("        ++_pass_visits[w];")
    if direct:
        lines.extend(dispatch.direct_calls(direct, hold=False))
    lines.append("        while ((bits = _p_need[w])) {")
    lines.append("          unsigned b = (unsigned)__builtin_ctzll(bits);")
    lines.append("          _p_need[w] = bits & (bits - 1ull);")
    lines.append("          unsigned i = (w << 6) + b;")
    if profile:
        lines.append(f"          if (i < {npass}u) ++_pass_slots[w];")
    if body is None:
        lines.append(f"          if (i < {npass}u) (this->*kPasses[i])();")
    else:
        lines.append(f"          if (i < {npass}u) {{")
        lines.extend(body)
        lines.append("          }")
    lines.append("        }")
    lines.append(
        "        if (!_p_need[w]) { _p_any[sw] &= ~(1ull << si); "
        "if (!_p_any[sw]) --_p_words; }"
    )
    # si == 63 has no higher bit; shifting a uint64_t by 64 is undefined.
    lines.append("        if (si < 63u) sw_bits |= _p_any[sw] & (~0ull << (si + 1u));")
    lines.append("      }")
    lines.append("    }")
    lines.append("    }")


_WIRE_PART: dict[str, int] = {}
_EAGER_OF: dict[str, int] = {}
_EAGER_DONE: set[str] = set()
_REGION_HOLDS: dict[str, list[int]] = {}
_PASS_CONSUMERS: dict[str, list[int]] = {}
_PASS_PAGE: list[int] = []
_PASS_BIT: dict[int, int] = {}
_LEAF_PASSES: dict[str, list[int]] = {}
_WRITE_INDEX: dict[str, int] = {}
_WRITE_WIDE: set[str] = set()
_LEAF_HOLDS: dict[str, list[int]] = {}
_HOLD_WAKE_TABLES: dict[tuple[int, ...], int] = {}
_HOLD_WAKE_PACKED: dict[tuple[int, ...], int] = {}
_HOLD_WAKE_SPARSE: dict[tuple[int, ...], tuple[int, int]] = {}
_ARRAY_INDEX: dict[str, int] = {}
_HOLD_TAKEN = ""
_LARGE = False
_LARGE_WRITES = 256
_HOLD_GROUP = 24
# Keep large models below compiler limits for implicit ctor initializer lists.
_BULK_CONSTRUCTOR_MIN_FIELDS = 65536
# When set, every page bump also increments `_pg_gen` so tick_nba can skip
# the eager-demand scan on ticks where no leaf changed.
_PAGE_GEN = False


def _note_page_gen(lines: _LineSink, indent: int) -> None:
    if _PAGE_GEN:
        lines.append(f"{' ' * indent}_pg_gen++;")

_CONSTRUCTOR_FIELD = re.compile(
    r"^  (?P<type_decl>(?:alignas\(\d+\) )?"
    r"(?P<type>uint(?:8|16|32|64)_t|unsigned __int128|unsigned|bool)) "
    r"(?P<declarators>[^;\n]+);\n?$"
)
_CONSTRUCTOR_DECLARATOR = re.compile(
    r"^(?P<name>\w+)(?P<dims>(?:\[[^\]\n]+\])*)"
    r"(?:\s*=\s*(?P<init>.+))?$"
)
_DECLARATOR_PUNCTUATION = re.compile(r"[\[\](){},]")


def _split_declarators(text: str) -> list[str]:
    # Scalar generation counters share a declaration. Array initializers
    # and parenthesized expressions may themselves contain commas.
    result, begin, nesting = [], 0, []
    for delimiter in _DECLARATOR_PUNCTUATION.finditer(text):
        char = delimiter[0]
        if char in "([{":
            nesting.append(char)
        elif char in ")]}":
            opening = nesting.pop() if nesting else None
            assert opening == {")": "(", "]": "[", "}": "{"}[char]
        elif char == "," and not nesting:
            pos = delimiter.start()
            result.append(text[begin:pos].strip())
            begin = pos + 1
    assert not nesting
    result.append(text[begin:].strip())
    return result


def _initialized_member(line: str, cls: str):
    match = _CONSTRUCTOR_FIELD.match(line)
    if match is None:
        return None
    declarations = [_CONSTRUCTOR_DECLARATOR.fullmatch(part)
                    for part in _split_declarators(match["declarators"])]
    assert all(declarations), (cls, line)
    count = sum(part["init"] is not None for part in declarations)
    if count:
        return match, declarations, count
    return None


def _strip_member_initializer(match, declarations, restore: StringIO) -> str:
    for part in declarations:
        initial = part["init"]
        if initial is None or initial.replace(" ", "").lower() in (
                "0", "0u", "0ull", "{}", "{0}", "{0u}"):
            continue
        if part["dims"]:
            name = "__bulk_initial_" + part["name"]
            restore.write(f"    static const {match['type']} {name}{part['dims']} = {initial};\n")
            restore.write(f"    memcpy({part['name']}, {name}, sizeof({part['name']}));\n")
        else:
            restore.write(f"    {part['name']} = {initial};\n")
    names = ", ".join(part["name"] + part["dims"] for part in declarations)
    return f"  {match['type_decl']} {names};\n"


def _bulk_constructor_start(cls: str) -> str:
    return f"  {cls}() {{\n    memset(static_cast<void*>(this), 0, sizeof(*this));\n"


def _bulk_state_constructor(cpp: str, cls: str,
                            min_fields: int = _BULK_CONSTRUCTOR_MIN_FIELDS) -> str:
    """Initialize generated arithmetic storage without a huge ctor init list."""
    start = cpp.index(f"struct {cls} {{")

    closing = None

    def initialized_members():
        nonlocal closing
        depth, offset = 0, start
        for line in _iter_lines(cpp, start):
            following = offset + len(line)
            if depth == 1 and (member := _initialized_member(line, cls)):
                yield offset, following, *member
            depth += line.count("{") - line.count("}")
            if depth == 0:
                closing = offset
                return
            offset = following

    # Buffer only enough declarations to decide whether rewriting is needed.
    # Product models can have millions of initialized fields.
    members = initialized_members()
    pending = []
    initialized = 0
    while initialized < min_fields:
        member = next(members, None)
        if member is None:
            return cpp
        pending.append(member)
        initialized += member[-1]

    def copy_text(output, begin, end):
        # An unchanged method or suffix may itself be larger than the
        # constructor. Avoid materializing it as a single substring.
        chunk = 1024 * 1024
        for offset in range(begin, end, chunk):
            output.write(cpp[offset:min(offset + chunk, end)])

    with StringIO() as output, StringIO() as restore:
        restore.write(_bulk_constructor_start(cls))
        written = 0
        for offset, following, match, declarations, _ in chain(pending, members):
            copy_text(output, written, offset)
            output.write(_strip_member_initializer(match, declarations, restore))
            written = following
        assert closing is not None
        copy_text(output, written, closing)
        output.write(restore.getvalue())
        output.write("  }\n")
        copy_text(output, closing, len(cpp))
        return output.getvalue()


def _eval_invoke(name: str, indent: int) -> str:
    sp = " " * indent
    # Inside an eager pass every region wire and every hoisted foreign dep is
    # already computed; an opaque call would only force clang to reload
    # every member after it.
    if name in _EAGER_DONE:
        return ""
    p = _WIRE_PART.get(name)
    if p is None:
        return f"{sp}eval_{name}();"
    r = _EAGER_OF.get(name)
    if r is not None:
        return f"{sp}if (_eg{r} != _pg[{p}]) _eager{r}();"
    return f"{sp}if ({name}__ok != _pg[{p}]) eval_{name}();"


def _mark_write(name: str, lines: _LineSink, indent: int) -> None:
    sp = " " * indent
    extra = f" {_HOLD_TAKEN}" if _HOLD_TAKEN else ""
    if _LARGE:
        idx = _WRITE_INDEX.get(name)
        if idx is None:
            return
        if name in _WRITE_WIDE:
            lines.append(
                f"{sp}if (memcmp({name}__n, {name}, sizeof({name}))) {{ _note({idx});{extra} }}"
            )
        else:
            lines.append(f"{sp}if ({name}__n != {name}) {{ _note({idx});{extra} }}")
        return
    lines.append(f"{sp}{name}__w = 1;")


def _stmt_names(stmt: Stmt) -> set[str]:
    acc: list[str] = []

    def walk(ss: list[Stmt], *, _recur) -> None:
        for s in ss:
            if isinstance(s, NbAssign):
                acc.append(s.lhs)
            elif isinstance(s, If):
                acc.extend(expr_ids(s.cond))
                _recur(s.then_body, _recur=_recur)
                _recur(s.else_body, _recur=_recur)

    if isinstance(stmt, NbAssign):
        acc.append(stmt.lhs)
    elif isinstance(stmt, If):
        acc.extend(expr_ids(stmt.cond))
        walk(stmt.then_body, _recur=walk)
        walk(stmt.else_body, _recur=walk)
    return set(acc)


def _stmt_bucket_key(stmt: Stmt) -> str:
    # Bucket by write target, not alphabetically-first wire read in the cond
    # (otherwise vectorTlb holds absorb sharedCachePort/coalescer cones).
    writes = stmt_writes(stmt)
    if writes:
        return max((skip_partition_key(w) for w in writes), key=len)
    names = _stmt_names(stmt)
    return skip_partition_key(sorted(names)[0]) if names else "_"


def c_type(width: int) -> str:
    if width <= 8:
        return "uint8_t"
    if width <= 16:
        return "uint16_t"
    if width <= 32:
        return "uint32_t"
    if width <= 64:
        return "uint64_t"
    if width <= 128:
        return "unsigned __int128"
    raise ValueError(f"width {width} > 128 needs limb storage")


def is_wide(width: int) -> bool:
    return width > 128


def limb_count(width: int) -> int:
    return (width + 63) // 64


def _field_layout(width: int) -> tuple[int, int]:
    """Size and alignment of one input word, matching `_storage_decl`."""
    if is_wide(width):
        return limb_count(width) * 8, 8
    if width <= 8:
        return 1, 1
    if width <= 16:
        return 2, 2
    if width <= 32:
        return 4, 4
    if width <= 64:
        return 8, 8
    return 16, 16


def _input_image_bytes(
    inputs: list[str], used: set[str], sigs: dict[str, Signal]
) -> int:
    """Bytes from the first input through the last input's prev copy.

    Inputs and their `__prev` shadows are declared as one contiguous run.
    A quiet host rewrites the same values, so one compare of that run
    replaces the per-port checks.
    """
    off = 0
    for name in inputs:
        sz, al = _field_layout(sigs[name].width)
        off = (off + al - 1) & ~(al - 1)
        off += sz
        if name in used:
            off = (off + al - 1) & ~(al - 1)
            off += sz
    return off


def _storage_decl(name: str, width: int, depth: int = 0, init: bool = True) -> str:
    suffix = " = {}" if init else ""
    zero = " = 0" if init else ""
    if is_wide(width):
        n = limb_count(width)
        if depth:
            return f"uint64_t {name}[{depth}][{n}]{suffix};"
        return f"uint64_t {name}[{n}]{suffix};"
    ty = c_type(width)
    if depth:
        return f"{ty} {name}[{depth}]{suffix};"
    return f"{ty} {name}{zero};"


def mask_expr(width: int) -> str | None:
    if width >= 128:
        return None
    if width >= 64:
        if width == 64:
            return None
        return f"((((unsigned __int128)1) << {width}) - 1)"
    return hex((1 << width) - 1)


def _bounded_index(index: str, depth: int) -> str:
    """Wrap memory indices without aliasing valid non-power-of-two entries."""
    if not depth:
        return index
    if (depth & (depth - 1)) == 0:
        return f"(({index}) & {depth - 1}u)"
    return f"(({index}) % {depth}u)"


def _emit_const(value: int, width: int) -> str:
    value &= (1 << width) - 1 if width < 128 else (1 << 128) - 1
    if width <= 32:
        return f"{value}u"
    if width <= 64:
        return f"{value}ull"
    lo = value & ((1 << 64) - 1)
    hi = value >> 64
    if hi == 0:
        return f"((unsigned __int128){lo}ull)"
    return f"((((unsigned __int128){hi}ull) << 64) | {lo}ull)"


def _zero_lit(width: int) -> str:
    if width <= 32:
        return "0u"
    if width <= 64:
        return "0ull"
    return "(unsigned __int128)0"


def _shift_call(op: str, src: str, amt: str, width: int) -> str:
    if width <= 32:
        fn = "shl" if op == "<<" else "shr"
    elif width <= 64:
        fn = "shl64" if op == "<<" else "shr64"
    else:
        fn = "shl128" if op == "<<" else "shr128"
    return f"{fn}({src}, {amt})"


def _signed_cast(code: str, width: int) -> str:
    # A full-width value needs no sign extension. Subtracting the signed
    # minimum after toggling its high bit would overflow on negative inputs.
    if width == 64:
        return f"((int64_t)(uint64_t)({code}))"
    if width == 128:
        return f"((__int128)(unsigned __int128)({code}))"
    sign = 1 << (width - 1)
    if width <= 64:
        sl = f"{sign}ull"
        return f"((int64_t)(((uint64_t)({code})) ^ {sl}) - (int64_t){sl})"
    sl = _emit_const(sign, 128)
    return (
        f"((__int128)(((unsigned __int128)({code})) ^ {sl}) - (__int128){sl})"
    )


def _slice_value(shifted: str, width: int) -> str:
    # A scalar source can be unsigned __int128. A 64-bit slice needs
    # truncation even when consumed inline, before a parent comparison.
    if width == 64:
        return f"((uint64_t)({shifted}))"
    mask = mask_expr(width)
    return f"(({shifted}) & {mask})" if mask else f"({shifted})"


def emit_expr(expr: Expr, sigs: dict[str, Signal]) -> str:
    if isinstance(expr, Id):
        return expr.name
    if isinstance(expr, Const):
        return _emit_const(expr.value, expr.width)
    if isinstance(expr, UnaryOp):
        inner = emit_expr(expr.a, sigs)
        width = _expr_width(expr, sigs)
        if expr.op in {"~", "!"} and width == 1:
            return f"(!{inner})"
        code = f"({expr.op}{inner})"
        mask = mask_expr(width)
        return f"({code} & {mask})" if mask else code
    if isinstance(expr, BinOp):
        if expr.op == "<<":
            w = _expr_width(expr.a, sigs)
            return _shift_call("<<", emit_expr(expr.a, sigs), emit_expr(expr.b, sigs), w)
        if expr.op == ">>":
            w = _expr_width(expr.a, sigs)
            return _shift_call(">>", emit_expr(expr.a, sigs), emit_expr(expr.b, sigs), w)
        if expr.op in {"s<", "s<=", "s>", "s>="}:
            op = {"s<": "<", "s<=": "<=", "s>": ">", "s>=": ">="}[expr.op]
            w = _expr_width(expr.a, sigs)
            left = _signed_cast(emit_expr(expr.a, sigs), w)
            right = _signed_cast(emit_expr(expr.b, sigs), w)
            return f"({left} {op} {right})"
        if expr.op in {"s/", "s%"}:
            op = {"s/": "/", "s%": "%"}[expr.op]
            w = _expr_width(expr.a, sigs)
            left = _signed_cast(emit_expr(expr.a, sigs), w)
            right = _signed_cast(emit_expr(expr.b, sigs), w)
            return f"({left} {op} {right})"
        code = f"({emit_expr(expr.a, sigs)} {expr.op} {emit_expr(expr.b, sigs)})"
        if expr.op in {"+", "-", "*"}:
            width = _expr_width(expr, sigs)
            mask = mask_expr(width)
            if mask:
                return f"({code} & {mask})"
        return code
    if isinstance(expr, Ternary):
        return f"({emit_expr(expr.cond, sigs)} ? {emit_expr(expr.a, sigs)} : {emit_expr(expr.b, sigs)})"
    if isinstance(expr, Extract):
        src = emit_expr(expr.a, sigs)
        if isinstance(expr.a, Id) and expr.a.name in sigs and is_wide(sigs[expr.a.name].width):
            return _load_bits(expr.a.name, expr.low, expr.width)
        if expr.low:
            src_w = _expr_width(expr.a, sigs)
            shifted = _shift_call(">>", src, f"{expr.low}u", src_w)
        else:
            shifted = src
        return _slice_value(shifted, expr.width)
    if isinstance(expr, Concat):
        total = sum(_expr_width(part, sigs) for part in expr.parts)
        acc = _zero_lit(total)
        for part in expr.parts:
            width = _expr_width(part, sigs)
            piece = emit_expr(part, sigs)
            mask = mask_expr(width)
            if mask:
                piece = f"(({piece}) & {mask})"
            acc = f"(({acc} << {width}) | {piece})"
        return acc
    if isinstance(expr, ArrayGet):
        arr = emit_expr(expr.arr, sigs)
        idx = emit_expr(expr.index, sigs)
        depth = _array_depth(expr.arr, sigs)
        idx = _bounded_index(idx, depth)
        return f"{arr}[{idx}]"
    if isinstance(expr, MemRead):
        depth = sigs[expr.mem].depth
        idx = emit_expr(expr.addr, sigs)
        idx = _bounded_index(idx, depth)
        return f"{expr.mem}[{idx}]"
    raise TypeError(type(expr))


def _expr_width(expr: Expr, sigs: dict[str, Signal]) -> int:
    if isinstance(expr, Const):
        return expr.width
    if isinstance(expr, Id):
        return sigs[expr.name].width
    if isinstance(expr, Extract):
        return expr.width
    if isinstance(expr, Concat):
        return sum(_expr_width(part, sigs) for part in expr.parts)
    if isinstance(expr, UnaryOp):
        return _expr_width(expr.a, sigs)
    if isinstance(expr, BinOp):
        if expr.op in CMP_OPS:
            return 1
        if expr.op in {"<<", ">>"}:
            return _expr_width(expr.a, sigs)
        return max(_expr_width(expr.a, sigs), _expr_width(expr.b, sigs))
    if isinstance(expr, Ternary):
        return _expr_width(expr.a, sigs)
    if isinstance(expr, ArrayGet):
        if isinstance(expr.arr, Id):
            return sigs[expr.arr.name].width
        return _expr_width(expr.arr, sigs)
    if isinstance(expr, MemRead):
        return sigs[expr.mem].width
    raise TypeError(type(expr))


def _array_depth(expr: Expr, sigs: dict[str, Signal]) -> int:
    if isinstance(expr, Id):
        return sigs[expr.name].depth
    if isinstance(expr, (ArrayZeros, ArrayConst)):
        return expr.depth
    if isinstance(expr, ArrayInject):
        return _array_depth(expr.arr, sigs)
    return 0


def _index_type_for_count(count: int) -> str:
    """Storage for indices from zero through count - 1, at least 16 bits."""
    if count < 0 or count >= 1 << 32:
        raise ValueError("index count must fit the unsigned C++ loop counters")
    return c_type(max(16, (count - 1).bit_length()))


def _dirty_tracking_declarations(count: int) -> list[str]:
    # A full GPU can have more than 2**16 independently committed signals.
    # The list and its insertion argument must both represent every index.
    index_type = _index_type_for_count(count)
    return [
        f"  uint8_t _w[{count}] = {{}};",
        f"  {index_type} _wl[{count}] = {{}};",
        "  unsigned _nw = 0;",
        f"  void _note({index_type} i) {{ if (!_w[i]) {{ _w[i] = 1; _wl[_nw++] = i; }} }}",
    ]


def _hold_group_size() -> int:
    try:
        group = int(os.environ.get("FLASHSIM_HOLD_GROUP", str(_HOLD_GROUP)))
    except ValueError as exc:
        raise ValueError("FLASHSIM_HOLD_GROUP must be a positive integer") from exc
    if group <= 0:
        raise ValueError("FLASHSIM_HOLD_GROUP must be a positive integer")
    return group


def emit_cpp(mod: Module) -> str:
    lines: list[str] = []
    _emit_cpp_lines(mod, lines)
    with observe_phase('emit.join_text'):
        lines.append("")
        cpp = "\n".join(lines)
        lines.clear()
    with observe_phase('emit.constructor'):
        return _bulk_state_constructor(cpp, f"{mod.name}Dut")


def _emit_cpp_lines(mod: Module, lines: _LineSink, *, plan: Plan | None = None) -> None:
    hold_group = _hold_group_size()
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
    assigns = assign_map(mod)
    regs = collect_regs(mod)
    mems = collect_mems(mod)
    observed_clocks = ([(a.clock, a.scope) for a in mod.assertions]
                       + [(p.clock, p.scope) for p in mod.clocked_processes])
    all_inputs = collect_inputs(mod)
    clock = mod.always.clock
    # A clock converted back to i1 may also be ordinary combinational data.
    # Keep it as a driven input in that case, not just for assertion clocks.
    clock_as_data = clock in all_inputs and not observed_clocks and (
        any(clock in expr_ids(expr) for expr in assigns.values()) or
        any(clock in stmt_reads(stmt) for stmt in mod.always.body + mod.reset_epilogue) or
        any(clock in expr_ids(expr) for wr in mod.mem_writes
            for expr in (wr.addr, wr.data, wr.enable)) or
        any(clock in expr_ids(expr) for item in mod.assertions
            for expr in observation_exprs(item)))
    inputs = [n for n in all_inputs
              if n != clock or observed_clocks or clock_as_data]
    outputs = collect_outputs(mod)
    sigs = mod.signals
    if observed_clocks:
        clock_signal = sigs.get(mod.always.clock)
        if not clock_signal or clock_signal.kind != "input" or clock_signal.width != 1:
            raise ValueError("clocked assertions require a one-bit top-level input clock")
        for clock, scope in observed_clocks:
            seen = set()
            while isinstance(clock, Id) and clock.name in assigns:
                if clock.name in seen:
                    raise ValueError("cyclic assertion clock alias")
                seen.add(clock.name)
                clock = assigns[clock.name]
            if clock != Id(mod.always.clock):
                raise ValueError("assertion clock differs from the model posedge clock: "
                                 + scope)
    stop = set(regs) | set(all_inputs) | set(mems)
    writes = always_writes(mod.always.body)
    if mod.reset_epilogue:
        # Reset-only registers leave the always body, but they still need
        # next-state storage and a commit slot.
        write_names = set(writes)
        for stmt in mod.reset_epilogue:
            write_names |= stmt_writes(stmt)
        writes = sorted(write_names)
    with observe_phase('emit.cached_wires'):
        cached = cached_wires(mod, assigns)
    with observe_phase('emit.deep_mux_chunks'):
        _, always_body = _extract_deep_mux_chunks(
            assigns, sigs, cached, body=mod.always.body
        )
    if always_body is None:
        always_body = mod.always.body
    with observe_phase('emit.leaf_dependencies'):
        wire_deps = _cone_leaves_many(cached, assigns, stop)
    with observe_phase('emit.cached_dependencies'):
        cdeps = {}
        for wire in sorted(cached):
            deps = cached_deps(wire, assigns, cached, stop)
            if deps:
                cdeps[wire] = deps
    with observe_phase('emit.eager_regions'):
        eager_of, eager_regions = _eager_regions(cached, cdeps, wire_deps)
    with observe_phase('emit.partitions'):
        wire_part, pending_leaf_parts, nparts = _partition_maps(cached, wire_deps, eager_of)
    large = len(writes) >= _LARGE_WRITES
    cut = {
        w for w in eager_of
        if w in sigs and not sigs[w].depth and not is_wide(sigs[w].width)
    } if large else set()
    # Pass dependencies use the leaf sets of non-eager cached wires.
    # Direct hold wakes keep the full map when there are no cut points.
    if eager_of and (cut or not large):
        wire_deps = {name: leaves for name, leaves in wire_deps.items()
                     if name not in eager_of}
    with observe_phase('emit.pass_inputs'):
        pass_direct, pass_consumers = _pass_inputs(
            eager_regions, eager_of, assigns, cached, stop, wire_deps, cdeps
        )
    pass_page = []
    for leaves in pass_direct:
        for leaf in leaves:
            pending_leaf_parts.setdefault(leaf, []).append(nparts)
        pass_page.append(nparts)
        nparts += 1
    global _PAGE_GEN
    _PAGE_GEN = nparts > 0
    leaf_parts, inv_tables = _freeze_invalidation_tables(pending_leaf_parts)
    del pending_leaf_parts
    write_flags = [n for n in writes if not sigs[n].depth]
    with observe_phase('emit.hold_wakes'):
        hold_buckets: list[tuple[str, list[Stmt]]] = []
        live_stmts: list[Stmt] = []
        leaf_holds: dict[str, list[int]] = {}
        region_holds: dict[str, list[int]] = {}
        if large:
            # Any statement can be skipped, not just holds: if nothing it reads
            # changed since it last ran, re-running it would recommit the value
            # already in the register. Statements with an else arm behave the
            # same way, so they are bucketed too.
            #
            # Do NOT also fuse buckets that share a hold-entry *guard* signature.
            # It looks like a large structural win and is not. On
            # GpuHostSystemAxi, 4334 hold methods share only 742 guard signatures
            # and one signature is shared by 1024 methods, so fusing them cut the
            # method count to 1432 and the wake-edge count 3.3x — and measured
            # 0.97x geomean over 15 interleaved rounds (Gpu 0.93x, GpuSystem
            # 1.04x, GpuHostAxi 0.91x, VectorBackend 0.99x). Waking one statement
            # then re-runs its whole fused bucket, and that coarser granularity
            # costs more than the saved calls. The mismatch is real and worth
            # knowing about; it is a dynamic-granularity problem, not a bucketing
            # one, so a coarser bucket is the wrong lever.
            grouped: dict[str, list[Stmt]] = defaultdict(list)
            for stmt in always_body:
                grouped[_stmt_bucket_key(stmt)].append(stmt)
            hold_buckets = []
            for key, stmts in sorted(grouped.items()):
                if len(stmts) <= hold_group:
                    hold_buckets.append((key, stmts))
                    continue
                for off in range(0, len(stmts), hold_group):
                    hold_buckets.append((f"{key}#{off // hold_group}", stmts[off : off + hold_group]))
            del grouped
            leaf_holds, region_holds = _collect_hold_wakes(
                hold_buckets, assigns, stop, cut, wire_deps
            )
            _report_wake_locality(
                mod.name, hold_buckets, leaf_holds, always_body,
            )
    del wire_deps, cut
    with observe_phase('emit.pass_wakes'):
        # Passes that can reach a hold-facing wire must run before hold dispatch
        # even when nothing demands them; wake just those, from their direct
        # leaves at commit and from upstream passes whose values changed.
        woken: set[int] = set()
        for r in range(len(eager_regions) - 1, -1, -1):
            if any(
                w in region_holds or any(q in woken for q in pass_consumers.get(w, ()))
                for w in eager_regions[r]
            ):
                woken.add(r)
        pass_bit = {r: i for i, r in enumerate(sorted(woken))}
        drained = _drained_regions(eager_regions, eager_of, cdeps, pass_bit)
        leaf_passes: dict[str, list[int]] = defaultdict(list)
        for r in sorted(woken):
            for leaf in pass_direct[r]:
                leaf_passes[leaf].append(r)
        used_inputs = {
            name
            for name in inputs
            if name in leaf_parts or name in leaf_holds or name in leaf_passes
        }
        array_writes = [n for n in writes if sigs[n].depth]
    del pass_direct
    global _WIRE_PART, _EAGER_OF, _REGION_HOLDS, _PASS_CONSUMERS, _PASS_PAGE, _PASS_BIT, _LEAF_PASSES, _WRITE_INDEX, _WRITE_WIDE, _LEAF_HOLDS, _HOLD_WAKE_TABLES, _HOLD_WAKE_PACKED, _HOLD_WAKE_SPARSE, _ARRAY_INDEX, _HOLD_TAKEN, _LARGE, _WAKE_PACK_WORDS, _EAGER_DONE
    _WIRE_PART = wire_part
    _EAGER_OF = eager_of
    _REGION_HOLDS = region_holds
    _PASS_CONSUMERS = pass_consumers
    _PASS_PAGE = pass_page
    _PASS_BIT = pass_bit
    _LEAF_PASSES = dict(leaf_passes)
    _WRITE_INDEX = {n: i for i, n in enumerate(write_flags)} if large else {}
    _WRITE_WIDE = {n for n in write_flags if is_wide(sigs[n].width)} if large else set()
    _LEAF_HOLDS = leaf_holds
    with observe_phase('emit.wake_tables'):
        wake_sets = {**leaf_holds, **region_holds}
        _HOLD_WAKE_TABLES = _hold_wake_tables(wake_sets)
        _HOLD_WAKE_SPARSE = _hold_wake_sparse(wake_sets)
        _WAKE_PACK_WORDS = (len(hold_buckets) + 63) // 64 if hold_buckets else 0
        _HOLD_WAKE_PACKED = (
            _hold_wake_packed(wake_sets, _WAKE_PACK_WORDS) if _wake_pack_enabled() else {}
        )
    page_index_type = _index_type_for_count(nparts)
    hold_index_type = _index_type_for_count(len(hold_buckets))
    _ARRAY_INDEX = {n: i for i, n in enumerate(array_writes)} if large else {}
    _LARGE = large
    schedule = dispatch.options()
    schedule.validate(len(pass_bit), len(hold_buckets))
    if plan is not None:
        if schedule != dispatch.Dispatch(False, (), (), False, False):
            raise ValueError("generate a dispatch plan with the default schedule")
        plan.npass, plan.nhold = len(pass_bit), len(hold_buckets)

    lines.extend([
        "#pragma once",
        "#include <cstdint>",
        "#include <cstring>",
        *(["#include <stdexcept>", "#include <string>"] if mod.assertions else []),
        *(["#include <cstdio>"] if schedule.profile or any(
            isinstance(a, ClockedPrint) for a in mod.assertions) else []),
        *(["#define FLASHSIM_HAS_DISPATCH_PROFILE 1"] if schedule.profile else []),
        "",
        "static inline uint32_t shl(uint32_t x, uint32_t n) {",
        "  return n >= 32u ? 0u : (x << n);",
        "}",
        "static inline uint32_t shr(uint32_t x, uint32_t n) {",
        "  return n >= 32u ? 0u : (x >> n);",
        "}",
        "static inline uint64_t shl64(uint64_t x, uint32_t n) {",
        "  return n >= 64u ? 0ull : (x << n);",
        "}",
        "static inline uint64_t shr64(uint64_t x, uint32_t n) {",
        "  return n >= 64u ? 0ull : (x >> n);",
        "}",
        "static inline unsigned __int128 shl128(unsigned __int128 x, uint32_t n) {",
        "  return n >= 128u ? (unsigned __int128)0 : (x << n);",
        "}",
        "static inline unsigned __int128 shr128(unsigned __int128 x, uint32_t n) {",
        "  return n >= 128u ? (unsigned __int128)0 : (x >> n);",
        "}",
        "static inline uint64_t fs_getbits(const uint64_t *w, unsigned low, unsigned width) {",
        "  unsigned li = low / 64u;",
        "  unsigned off = low % 64u;",
        "  uint64_t v = w[li] >> off;",
        "  if (off && (off + width > 64u)) v |= w[li + 1] << (64u - off);",
        "  return width >= 64u ? v : (v & ((1ull << width) - 1ull));",
        "}",
        "static inline void fs_setbits(uint64_t *w, unsigned low, unsigned width, uint64_t val) {",
        "  unsigned li = low / 64u;",
        "  unsigned off = low % 64u;",
        "  uint64_t mask = width >= 64u ? ~0ull : ((1ull << width) - 1ull);",
        "  val &= mask;",
        "  if (off + width <= 64u) {",
        "    w[li] = (w[li] & ~(mask << off)) | (val << off);",
        "    return;",
        "  }",
        "  unsigned lo_bits = 64u - off;",
        "  uint64_t lo_mask = (1ull << lo_bits) - 1ull;",
        "  w[li] = (w[li] & ~(lo_mask << off)) | ((val & lo_mask) << off);",
        "  unsigned hi_bits = width - lo_bits;",
        "  uint64_t hi_mask = (1ull << hi_bits) - 1ull;",
        "  w[li + 1] = (w[li + 1] & ~hi_mask) | (val >> lo_bits);",
        "}",
        "static inline void fs_copy_bits(uint64_t *d, unsigned dlow, const uint64_t *s, unsigned slow, unsigned width) {",
        "  unsigned done = 0;",
        "  while (done < width) {",
        "    unsigned chunk = width - done;",
        "    if (chunk > 64u) chunk = 64u;",
        "    fs_setbits(d, dlow + done, chunk, fs_getbits(s, slow + done, chunk));",
        "    done += chunk;",
        "  }",
        "}",
        "static inline void fs_shl_limbs(uint64_t *d, const uint64_t *s, unsigned n, unsigned sh) {",
        "  memset(d, 0, n * sizeof(uint64_t));",
        "  if (sh >= n * 64u) return;",
        "  unsigned w = sh / 64u, b = sh % 64u;",
        "  if (b == 0) {",
        "    for (unsigned i = 0; i + w < n; i++) d[i + w] = s[i];",
        "    return;",
        "  }",
        "  for (unsigned i = 0; i + w < n; i++) {",
        "    d[i + w] |= s[i] << b;",
        "    if (i + w + 1u < n) d[i + w + 1u] |= s[i] >> (64u - b);",
        "  }",
        "}",
        "static inline void fs_shr_limbs(uint64_t *d, const uint64_t *s, unsigned n, unsigned sh) {",
        "  memset(d, 0, n * sizeof(uint64_t));",
        "  if (sh >= n * 64u) return;",
        "  unsigned w = sh / 64u, b = sh % 64u;",
        "  if (b == 0) {",
        "    for (unsigned i = 0; i + w < n; i++) d[i] = s[i + w];",
        "    return;",
        "  }",
        "  for (unsigned i = 0; i + w < n; i++) {",
        "    d[i] = s[i + w] >> b;",
        "    if (i + w + 1u < n) d[i] |= s[i + w + 1u] << (64u - b);",
        "  }",
        "}",
        "static inline void fs_and_limbs(uint64_t *d, const uint64_t *a, const uint64_t *b, unsigned n) {",
        "  for (unsigned i = 0; i < n; i++) d[i] = a[i] & b[i];",
        "}",
        "static inline void fs_or_limbs(uint64_t *d, const uint64_t *a, const uint64_t *b, unsigned n) {",
        "  for (unsigned i = 0; i < n; i++) d[i] = a[i] | b[i];",
        "}",
        "static inline void fs_xor_limbs(uint64_t *d, const uint64_t *a, const uint64_t *b, unsigned n) {",
        "  for (unsigned i = 0; i < n; i++) d[i] = a[i] ^ b[i];",
        "}",
        "static inline void fs_add_limbs(uint64_t *d, const uint64_t *a, const uint64_t *b, unsigned n) {",
        "  unsigned char c = 0;",
        "  for (unsigned i = 0; i < n; i++) {",
        "    unsigned __int128 s = (unsigned __int128)a[i] + b[i] + c;",
        "    d[i] = (uint64_t)s;",
        "    c = (unsigned char)(s >> 64);",
        "  }",
        "}",
        "static inline void fs_sub_limbs(uint64_t *d, const uint64_t *a, const uint64_t *b, unsigned n) {",
        "  unsigned char br = 0;",
        "  for (unsigned i = 0; i < n; i++) {",
        "    unsigned __int128 x = a[i];",
        "    unsigned __int128 y = (unsigned __int128)b[i] + br;",
        "    br = (unsigned char)(x < y);",
        "    d[i] = (uint64_t)(x - y);",
        "  }",
        "}",
        "static inline void fs_mul_limbs(uint64_t *d, const uint64_t *a, const uint64_t *b, unsigned n) {",
        "  uint64_t tmp[64];",
        "  memset(tmp, 0, n * sizeof(uint64_t));",
        "  for (unsigned i = 0; i < n; i++) {",
        "    unsigned __int128 carry = 0;",
        "    for (unsigned j = 0; i + j < n; j++) {",
        "      unsigned __int128 t =",
        "          (unsigned __int128)a[i] * b[j] + tmp[i + j] + carry;",
        "      tmp[i + j] = (uint64_t)t;",
        "      carry = t >> 64;",
        "    }",
        "  }",
        "  memcpy(d, tmp, n * sizeof(uint64_t));",
        "}",
        "static inline int fs_ucmp_limbs(const uint64_t *a, const uint64_t *b, unsigned n) {",
        "  for (unsigned i = n; i-- > 0u; ) {",
        "    if (a[i] > b[i]) return 1;",
        "    if (a[i] < b[i]) return -1;",
        "  }",
        "  return 0;",
        "}",
        "static inline void fs_mask_limbs(uint64_t *d, unsigned n, unsigned width) {",
        "  unsigned full = width / 64u;",
        "  unsigned bits = width % 64u;",
        "  for (unsigned i = full + (bits ? 1u : 0u); i < n; i++) d[i] = 0;",
        "  if (bits && full < n) d[full] &= (1ull << bits) - 1ull;",
        "}",
        "static inline void fs_neg_limbs(uint64_t *d, const uint64_t *a, unsigned n) {",
        "  unsigned char br = 1;",
        "  for (unsigned i = 0; i < n; i++) {",
        "    unsigned __int128 t = (unsigned __int128)(uint64_t)(~a[i]) + br;",
        "    d[i] = (uint64_t)t;",
        "    br = (unsigned char)(t >> 64);",
        "  }",
        "}",
        "static inline int fs_zero_limbs(const uint64_t *a, unsigned n) {",
        "  for (unsigned i = 0; i < n; i++) if (a[i]) return 0;",
        "  return 1;",
        "}",
        "static inline void fs_divrem_limbs(uint64_t *d, const uint64_t *a, const uint64_t *b,",
        "    unsigned n, unsigned width, int is_signed, int want_quot) {",
        "  uint64_t ua[64], ub[64], rem[64], quot[64];",
        "  memcpy(ua, a, n * sizeof(uint64_t));",
        "  memcpy(ub, b, n * sizeof(uint64_t));",
        "  fs_mask_limbs(ua, n, width);",
        "  fs_mask_limbs(ub, n, width);",
        "  int sa = 0, sb = 0;",
        "  if (is_signed && width) {",
        "    unsigned sbit = width - 1u;",
        "    sa = (int)((ua[sbit / 64u] >> (sbit % 64u)) & 1u);",
        "    sb = (int)((ub[sbit / 64u] >> (sbit % 64u)) & 1u);",
        "    if (sa) { fs_neg_limbs(ua, ua, n); fs_mask_limbs(ua, n, width); }",
        "    if (sb) { fs_neg_limbs(ub, ub, n); fs_mask_limbs(ub, n, width); }",
        "  }",
        "  memset(quot, 0, n * sizeof(uint64_t));",
        "  memset(rem, 0, n * sizeof(uint64_t));",
        "  if (fs_zero_limbs(ub, n)) {",
        "    memset(d, 0xff, n * sizeof(uint64_t));",
        "    fs_mask_limbs(d, n, width);",
        "    return;",
        "  }",
        "  for (unsigned bit = width; bit-- > 0u; ) {",
        "    unsigned char c = (unsigned char)((ua[bit / 64u] >> (bit % 64u)) & 1u);",
        "    for (unsigned i = 0; i < n; i++) {",
        "      unsigned char next = (unsigned char)(rem[i] >> 63);",
        "      rem[i] = (rem[i] << 1) | c;",
        "      c = next;",
        "    }",
        "    if (fs_ucmp_limbs(rem, ub, n) >= 0) {",
        "      fs_sub_limbs(rem, rem, ub, n);",
        "      quot[bit / 64u] |= 1ull << (bit % 64u);",
        "    }",
        "  }",
        "  if (want_quot) {",
        "    if (sa ^ sb) fs_neg_limbs(quot, quot, n);",
        "    fs_mask_limbs(quot, n, width);",
        "    memcpy(d, quot, n * sizeof(uint64_t));",
        "  } else {",
        "    if (sa) fs_neg_limbs(rem, rem, n);",
        "    fs_mask_limbs(rem, n, width);",
        "    memcpy(d, rem, n * sizeof(uint64_t));",
        "  }",
        "}",
        f"static inline void fs_bump(uint32_t *pg, const {page_index_type} *ids, unsigned n) {{",
        "  for (unsigned i = 0; i < n; i++) pg[ids[i]]++;",
        "}",
        "static inline void fs_wake(uint64_t *need, uint64_t *any, unsigned *words,",
        f"                            const {hold_index_type} *ids, unsigned n) {{",
        "  for (unsigned i = 0; i < n; i++) {",
        "    unsigned k = ids[i];",
        "    need[k >> 6] |= 1ull << (k & 63);",
        "    if (!any[k >> 12]) ++*words;",
        "    any[k >> 12] |= 1ull << ((k >> 6) & 63);",
        "  }",
        "}",
        "static inline void fs_wake_sparse(uint64_t *need, uint64_t *any, unsigned *words,",
        "                                  const uint64_t (*m)[2], unsigned n) {",
        "  for (unsigned i = 0; i < n; i++) {",
        "    unsigned w = (unsigned)m[i][0];",
        "    need[w] |= m[i][1];",
        "    if (!any[w >> 6]) ++*words;",
        "    any[w >> 6] |= 1ull << (w & 63);",
        "  }",
        "}",
        "static inline void fs_wake_mask(uint64_t *need, uint64_t *any, unsigned *words,",
        "                             const uint64_t *m, unsigned n) {",
        "  for (unsigned i = 0; i < n; i++) {",
        "    if (!m[i]) continue;",
        "    need[i] |= m[i];",
        "    if (!any[i >> 6]) ++*words;",
        "    any[i >> 6] |= 1ull << (i & 63);",
        "  }",
        "}",
    ])
    inv_count = len(inv_tables)
    # Release each page tuple as soon as its C++ definition is rendered.
    for idx in range(inv_count):
        inner = ", ".join(map(str, inv_tables.popleft()))
        lines.append(f"static const {page_index_type} _inv{idx}[] = {{{inner}}};")
    for key, idx in sorted(_HOLD_WAKE_TABLES.items(), key=lambda kv: kv[1]):
        inner = ", ".join(str(p) for p in key)
        lines.append(f"static const {hold_index_type} _hw{idx}[] = {{{inner}}};")
    for key, (idx, _count) in sorted(_HOLD_WAKE_SPARSE.items(), key=lambda kv: kv[1][0]):
        entries = ", ".join(f"{{{word}u, {mask:#x}ull}}" for word, mask in _sparse_hold_masks(key))
        lines.append(f"static const uint64_t _hws{idx}[][2] = {{{entries}}};")
    nwm = _WAKE_PACK_WORDS
    for key, idx in sorted(_HOLD_WAKE_PACKED.items(), key=lambda kv: kv[1]):
        mask = [0] * nwm
        for k in key:
            mask[k >> 6] |= 1 << (k & 63)
        words = ", ".join(f"0x{w:016x}ull" for w in mask)
        lines.append(f"alignas(32) static const uint64_t _hwm{idx}[{nwm}u] = {{{words}}};")
    lines.extend(
        [
        "",
        f"struct {mod.name}Dut {{",
        *([f"  static constexpr uint64_t assertion_count = {sum(isinstance(a, ClockedAssertion) for a in mod.assertions)};"]
          if mod.assertions else []),
        ]
    )
    for name in regs:
        sig = sigs[name]
        lines.append(f"  {_storage_decl(name, sig.width, sig.depth)}")
    for name in mems:
        sig = sigs[name]
        lines.append(f"  {_storage_decl(name, sig.width, sig.depth)}")
    for name in inputs:
        width = sigs[name].width
        lines.append(f"  {_storage_decl(name, width)}")
        if name in used_inputs:
            lines.append(f"  {_storage_decl(name + '__prev', width)}")
    in_span = _input_image_bytes(inputs, used_inputs, sigs) if used_inputs else 0
    if in_span:
        lines.append(f"  uint8_t _in_snap[{in_span}] = {{}};")
    for name in sorted(cached):
        sig = sigs.get(name)
        width = sig.width if sig else 32
        depth = sig.depth if sig else 0
        lines.append(f"  {_storage_decl(name, width, depth)}")
        if name not in eager_of:
            lines.append(f"  uint32_t {name}__ok = 0;")
    for r in range(len(eager_regions)):
        lines.append(f"  uint32_t _eg{r} = 0, _ed{r} = 0;")
        lines.append(f"  uint8_t _up{r} = 0;")
    if pass_bit:
        npw = (len(pass_bit) + 63) // 64
        init = ", ".join("~0ull" for _ in range(npw))
        lines.append(f"  uint64_t _p_need[{npw}] = {{{init}}};")
        nsw = (npw + 63) // 64
        lines.append(
            f"  uint64_t _p_any[{nsw}] = {{{_pass_summary_init(npw)}}};"
        )
        lines.append(f"  unsigned _p_words = {nsw}u;")
    if nparts:
        lines.append(f"  uint32_t _pg[{nparts}];")
        lines.append(f"  uint32_t _seq_seen[{nparts}] = {{}};")
        # `_pg_gen` changes whenever any page does. `_demand_gen` is the
        # generation last scanned by the eager-demand helpers, so an idle
        # tick skips those compares entirely.
        lines.append("  uint32_t _pg_gen = 1;")
        lines.append("  uint32_t _demand_gen = 0;")
        if mod.mem_writes:
            # Last tick's mem-enable OR. Idle ticks with an unchanged page
            # generation skip the enable prelude entirely.
            lines.append("  uint8_t _we_any = 0;")
    if large:
        for name in writes:
            sig = sigs[name]
            if sig.depth:
                lines.append(f"  {_storage_decl(name + '__n', sig.width, sig.depth)}")
            else:
                lines.append(f"  {_storage_decl(name + '__n', sig.width)}")
        if write_flags:
            lines.extend(_dirty_tracking_declarations(len(write_flags)))
            if os.environ.get("FLASHSIM_COMMIT_PROFILE", "0") == "1":
                lines.append(f"  uint64_t _commit_counts[{len(write_flags)}] = {{}};")
                names_esc = ", ".join(f'"{n}"' for n in _WRITE_INDEX)
                lines.append(f"  static constexpr const char* _commit_names[{len(write_flags)}] = {{{names_esc}}};")
        if _ARRAY_INDEX:
            lines.append(f"  uint8_t _ac[{len(_ARRAY_INDEX)}] = {{}};")
            lines.append("  uint8_t _ac_any = 0;")
        if hold_buckets:
            nh = len(hold_buckets)
            nw = (nh + 63) // 64
            busy_init = ", ".join("~0ull" for _ in range(nw))
            lines.append(f"  alignas(32) uint64_t _h_need[{nw}] = {{}};")
            lines.append(f"  uint64_t _h_busy[{nw}] = {{{busy_init}}};")
            # One bit per hold word, so the dispatch loop iterates nsw entries
            # instead of nw. Arm it wherever a word is made non-empty.
            nsw = (nw + 63) // 64
            busy_sw = ", ".join(
                "~0ull" if (w < nw) else "0ull" for w in range(nsw)
            )
            lines.append(f"  uint64_t _h_any[{nsw}] = {{{busy_sw}}};")
            lines.append(f"  unsigned _h_words = {nsw}u;")
    lines.append("  uint8_t __inited = 0;")
    # Hosts set this when every driven input still holds the value poke last
    # recorded. A quiet tick then returns before the input-image compare.
    lines.append("  uint8_t _in_fresh = 0;")
    # Design-independent activity signal: how many state elements actually
    # changed in the last tick(). Hosts use it to run a model to quiescence
    # without knowing anything about the design's internals.
    lines.append("  uint32_t _chg = 0;")
    # Skip-kernel traffic counters. Design-independent and cheap (three
    # increments per tick, not per eval), but they separate "the commit path
    # is expensive" from "the wake set is too wide to skip" on a real host
    # workload, where wall clock alone cannot tell the two apart.
    lines.append("  uint64_t _nt = 0, _cc = 0, _hc = 0, _hb = 0;")
    if schedule.profile:
        lines.extend(dispatch.counters(len(pass_bit), len(hold_buckets)))
    if inv_count:
        lines.append(f"  uint64_t _bep = 0, _bst[{inv_count}] = {{}};")
    lines.append("")
    lines.append("  void poke_inputs() {")
    if in_span:
        # The image compare is the whole quiet-tick cost once the summaries
        # are already gated. Honor a host that knows the bytes did not change.
        lines.append("    if (__inited && _in_fresh) { _in_fresh = 0; return; }")
    lines.append("    if (!__inited) {")
    if nparts:
        lines.append(f"      for (unsigned i = 0; i < {nparts}u; i++) _pg[i] = 1;")
    for name in inputs:
        if name not in used_inputs:
            continue
        width = sigs[name].width
        if is_wide(width):
            lines.append(f"      memcpy({name}__prev, {name}, sizeof({name}));")
        else:
            lines.append(f"      {name}__prev = {name};")
    lines.append("      __inited = 1;")
    if in_span:
        lines.append(f"      memcpy(_in_snap, &{inputs[0]}, sizeof(_in_snap));")
    lines.append("      return;")
    lines.append("    }")
    if in_span:
        lines.append(
            f"    if (memcmp(&{inputs[0]}, _in_snap, sizeof(_in_snap)) == 0) return;"
        )
    for name in inputs:
        if name not in used_inputs:
            continue
        width = sigs[name].width
        if is_wide(width):
            lines.append(f"    if (memcmp({name}, {name}__prev, sizeof({name}))) {{")
        else:
            lines.append(f"    if ({name} != {name}__prev) {{")
        _bump_parts(name, leaf_parts, lines, 6)
        if is_wide(width):
            lines.append(f"      memcpy({name}__prev, {name}, sizeof({name}));")
        else:
            lines.append(f"      {name}__prev = {name};")
        lines.append("    }")
    if in_span:
        lines.append(f"    memcpy(_in_snap, &{inputs[0]}, sizeof(_in_snap));")
    lines.append("  }")
    lines.append("")
    lines.extend(_force_wake_method(nparts, len(hold_buckets), len(pass_bit), _PAGE_GEN))
    with observe_phase('emit.eager_bodies'):
        for name in sorted(cached):
            if name in eager_of:
                lines.append(f"  void eval_{name}() {{ {_eval_invoke(name, 0)} }}")
                continue
            _emit_eval_method(name, assigns, sigs, stop, cached, lines, wire_part[name])
        for r, order in enumerate(eager_regions):
            part = wire_part[order[0]]
            ready_body = _emit_eager_region(r, order, part, assigns, sigs, stop, cached, cdeps, lines)
            if r in pass_bit:
                region = set(order)
                foreign = {d for w in order for d in cdeps.get(w, ()) if d not in region}
                # Only this dispatch context has already drained every predecessor.
                # Lazy/output eager callers retain their complete dependency walk.
                if r in drained:
                    lines.append(f"  void _pn{r}() {{")
                    lines.append(f"    if (_eg{r} == _pg[{part}]) return;")
                    lines.extend(ready_body)
                    lines.append("  }")
                else:
                    lines.append(f"  void _pn{r}() {{ {_eval_invoke(order[0], 0)} }}")
        for name in outputs:
            if name not in cached:
                lines.append(f"  void eval_{name}() {{}}")
                lines.append("")
    del cdeps
    hold_rules = []
    if large:
        # tick_nba drains these passes in dependency order before dispatching
        # holds. NBA evaluation only writes next-state storage, so their
        # current-state combinational values stay fresh until commit.
        _EAGER_DONE = {name for name, region in eager_of.items() if region in drained}
        for i, (_key, stmts) in enumerate(hold_buckets):
            word, bit = i >> 6, i & 63
            mask = f"(1ull << {bit})"
            hold_lines = [
                f"  __attribute__((noinline)) void _nba_h{i}() {{",
                f"    _h_need[{word}] &= ~{mask};",
                f"    _h_busy[{word}] &= ~{mask};",
            ]
            # The dispatch loop re-checks the final state after the hold runs.
            # Delaying the summary clear until then avoids decrementing twice
            # when the hold body re-arms itself through `_HOLD_TAKEN`.
            _HOLD_TAKEN = (
                f"if (!_h_any[{word >> 6}]) ++_h_words; "
                f"_h_busy[{word}] |= {mask}; _h_any[{word >> 6}] |= 1ull << {word & 63};"
                " _hb++;"
            )
            # Hoist only top-level gate/NBA demands. Full-tree hoist forced mega
            # coalescer skip-evals even when outer enables were false.
            demanded = _collect_top_gate_demands(stmts, cached, assigns, stop)
            for dep in sorted(demanded):
                hold_lines.append(_eval_invoke(dep, 4))
            _emit_nba_tree(
                stmts,
                cached,
                assigns,
                stop,
                sigs,
                hold_lines,
                4,
                set(),
                [0],
                demanded,
            )
            _HOLD_TAKEN = ""
            hold_lines = _drop_dominated_eager_calls(hold_lines)
            if schedule.filter_holds or plan is not None:
                # Analyze the exact effects before sharding, then forget the
                # emitted method. Any unsupported effect breaks the run.
                rule = hold_filter.recognize(i, "\n".join(hold_lines[1:]))
                if rule is not None:
                    hold_rules.append(rule)
            lines.extend(hold_lines)
            del hold_lines
            lines.append("  }")
            lines.append("")
        if live_stmts:
            lines.append("  __attribute__((noinline)) void _nba_live() {")
            _emit_nba_tree(
                live_stmts, cached, assigns, stop, sigs, lines, 4, set(), [0]
            )
            lines.append("  }")
            lines.append("")
        _EAGER_DONE = set()
        if write_flags:
            hot_idx: set[int] = set()
            hot_spec = os.environ.get("FLASHSIM_COMMIT_HOT", "")
            if hot_spec:
                for name in hot_spec.split(","):
                    name = name.strip()
                    if name and name in _WRITE_INDEX:
                        hot_idx.add(_WRITE_INDEX[name])
                if len(hot_idx) > 8:
                    hot_idx = set()

            def _emit_case_body(name: str, idx: int, indent: int) -> None:
                sig = sigs[name]
                sp = " " * indent
                if is_wide(sig.width):
                    lines.append(f"{sp}if (memcmp({name}__n, {name}, sizeof({name}))) {{")
                    _bump_parts(name, leaf_parts, lines, indent + 2, True)
                    lines.append(f"{sp}  _chg++;")
                    lines.append(f"{sp}  memcpy({name}, {name}__n, sizeof({name}));")
                    lines.append(f"{sp}}}")
                else:
                    lines.append(f"{sp}if ({name}__n != {name}) {{")
                    _bump_parts(name, leaf_parts, lines, indent + 2, True)
                    lines.append(f"{sp}  _chg++;")
                    lines.append(f"{sp}  {name} = {name}__n;")
                    lines.append(f"{sp}}}")

            lines.append("  void _commit() {")
            lines.append("    _cc += _nw;")
            if inv_count:
                lines.append("    _bep++;")
            lines.append("    for (unsigned i = 0; i < _nw; i++) {")
            if hot_idx:
                hot_items = [(name, idx) for name, idx in sorted(_WRITE_INDEX.items(), key=lambda kv: kv[1]) if idx in hot_idx]
                lines.append("      unsigned _id = _wl[i];")
                lines.append("      bool _hot = false;")
                for name, idx in hot_items:
                    lines.append(f"      if (!_hot && _id == {idx}u) {{ _hot = true;")
                    _emit_case_body(name, idx, 8)
                    lines.append("      }")
                lines.append("      if (!_hot) switch (_id) {")
            else:
                lines.append("      switch (_wl[i]) {")
            for name, idx in _WRITE_INDEX.items():
                if idx in hot_idx:
                    continue
                sig = sigs[name]
                lines.append(f"      case {idx}u: {{")
                if os.environ.get("FLASHSIM_COMMIT_PROFILE", "0") == "1":
                    lines.append(f"        _commit_counts[{idx}u]++;")
                if is_wide(sig.width):
                    lines.append(
                        f"        if (memcmp({name}__n, {name}, sizeof({name}))) {{"
                    )
                    _bump_parts(name, leaf_parts, lines, 10, True)
                    lines.append("          _chg++;")
                    lines.append(f"          memcpy({name}, {name}__n, sizeof({name}));")
                    lines.append("        }")
                else:
                    lines.append(f"        if ({name}__n != {name}) {{")
                    _bump_parts(name, leaf_parts, lines, 10, True)
                    lines.append("          _chg++;")
                    lines.append(f"          {name} = {name}__n;")
                    lines.append("        }")
                lines.append("      } break;")
            lines.append("      }")
            lines.append("    }")
            lines.append("  }")
            lines.append("")
    seq_body_pre = live_stmts if large else always_body
    seq_cached_pre = always_cond_reads(seq_body_pre) & cached
    for wr in mod.mem_writes:
        seq_cached_pre |= expr_ids(wr.enable) & cached
    seq_calls: list[str] = []
    _emit_eval_calls(seq_cached_pre, cached, assigns, stop, seq_calls, indent=4)
    seq_tick_calls: list[str] = []
    _emit_eval_calls(seq_cached_pre, cached, assigns, stop, seq_tick_calls, indent=4,
                     satisfied_passes=set(pass_bit))
    mem_en_demanded: set[str] = set()
    for wr in mod.mem_writes:
        mem_en_demanded |= _cached_deps_for_expr(wr.enable, assigns, cached, stop)
    mem_calls = list(dict.fromkeys(
        call for dep in sorted(mem_en_demanded) if (call := _eval_invoke(dep, 4))
    ))
    # Holds only stage next-state values. Before prepare, the drained pass
    # worklist plus sequence demand has already satisfied these exact calls.
    # Do not discard calls nested inside a page guard.
    seq_invokes = set(seq_calls)
    satisfied_mem = {_eval_invoke(dep, 4) for dep in mem_en_demanded
                     if eager_of.get(dep) in pass_bit}
    mem_tick_calls = [call for call in mem_calls
                      if call not in seq_invokes and call not in satisfied_mem]
    gate_demand = _PAGE_GEN and bool(seq_calls or mem_calls)
    # Keep independently callable helpers complete. Inside tick_nba, inline
    # at most eight remaining lines after the worklist drains; larger demand
    # sets still use the helper to keep cold address work out of its prologue.
    # Their unchanged declarations and bodies also preserve compiler caches.
    if gate_demand and seq_calls:
        lines.append("  __attribute__((noinline)) void _demand_seq() {")
        lines.extend(seq_calls)
        lines.append("  }")
        lines.append("")
    if gate_demand and mem_calls:
        lines.append("  __attribute__((noinline)) void _demand_mem() {")
        lines.extend(mem_calls)
        lines.append("  }")
        lines.append("")
    if mod.assertions:
        # Bound the compiler's per-function control-flow graph for product
        # models with thousands of checks. Preserve their evaluation order.
        groups = [mod.assertions[i:i+64] for i in range(0,len(mod.assertions),64)]
        for group_index, group in enumerate(groups):
            _EAGER_DONE = set()
            method = ("_check_assertions" if len(groups)==1
                      else "_check_assertions_"+str(group_index))
            lines.append(f"  __attribute__((noinline)) void {method}() {{")
            roots = set().union(*(expr_ids(expr) for a in group
                                  for expr in observation_exprs(a))) & cached
            # Use each wire/pass's own guard, not the shared NBA demand marker.
            lines.extend(dict.fromkeys(_eval_invoke(name, 4) for name in sorted(roots)))
            # Each observation below reads the same pre-edge state. Their
            # cached roots were just demanded above, so don't emit another
            # validity guard for every use within the group.
            _EAGER_DONE = set(roots)
            for local_index, assertion in enumerate(group):
                condition = "_flashsim_check_"+str(group_index*64+local_index)
                while condition in sigs:
                    condition += "_"
                lines.append("    {")
                lines.append(f"      uint8_t {condition};")
                _emit_assign(condition,assertion.failure,cached,sigs,lines,6,"0x1u",[0])
                if isinstance(assertion, ClockedPrint):
                    if assertion.stream not in {"stdout", "stderr"}:
                        raise ValueError("unsupported clocked print stream")
                    message = "_flashsim_print_message"
                    while message in sigs:
                        message += "_"
                    lines.append(f"      if ({condition}) {{")
                    lines.append(f"        std::string {message};")
                    for piece_index, piece in enumerate(assertion.pieces):
                        if isinstance(piece, str):
                            data = piece.encode("utf-8")
                            escaped = "".join(f"\\{byte:03o}" for byte in data)
                            lines.append(f'        {message}.append("{escaped}", {len(data)});')
                            continue
                        value = "_flashsim_print_value_" + str(piece_index)
                        text = "_flashsim_print_text_" + str(piece_index)
                        while value in sigs:
                            value += "_"
                        while text in sigs:
                            text += "_"
                        lines.append(f"        uint64_t {value};")
                        mask = hex((1 << piece.width) - 1) + "ull"
                        _emit_assign(value,piece.value,cached,sigs,lines,8,mask,[0])
                        lines.append(f"        std::string {text} = std::to_string({value});")
                        field = (len(str((1 << piece.width) - 1))
                                 if piece.field_width is None else piece.field_width)
                        if field:
                            lines.append(f"        if ({text}.size() < {field}) "
                                         f"{message}.append({field} - {text}.size(), ' ');")
                        lines.append(f"        {message} += {text};")
                    lines.append(f"        std::fwrite({message}.data(), 1, {message}.size(), {assertion.stream});")
                    lines.append("      }")
                else:
                    label = json.dumps("FlashSim assertion " + assertion.scope + ": "
                                       + assertion.message + " (tick ")
                    lines.append(f"      if ({condition}) throw std::runtime_error(std::string({label})"
                                 ' + std::to_string(_nt) + ")");')
                lines.append("    }")
            lines.extend(["  }", ""])
            _EAGER_DONE = set()
        if len(groups)>1:
            lines.append("  __attribute__((noinline)) void _check_assertions() {")
            lines.extend(f"    _check_assertions_{i}();" for i in range(len(groups)))
            lines.extend(["  }", ""])
    lines.append("  void tick() {")
    lines.append("    _chg = 0;")
    lines.append("    poke_inputs();")
    lines.append("    tick_nba();")
    lines.append("  }")
    lines.append("")
    # Posedge body without re-scanning inputs (hosts may poke first).
    lines.append("  void tick_nba() {")
    if observed_clocks:
        # tick_nba represents a rising edge even for hosts that use an
        # implicit clock. Refresh clock-dependent combinational observers.
        lines.append(f"    if (!{mod.always.clock}) {{ {mod.always.clock} = 1; poke_inputs(); }}")
    lines.append("    _chg = 0;")
    lines.append("    _nt++;")
    if mod.assertions:
        lines.append("    _check_assertions();")
    # Region-mediated hold wakes fire inside the pass, so a woken pass must
    # run before the dispatch loop even if nothing else demands it. Pass bits
    # are in topological order and a pass only wakes later ones, so one
    # ascending drain that re-reads each word sees every wake.
    if pass_bit:
        cls = f"{mod.name}Dut"
        npw = (len(pass_bit) + 63) // 64
        dispatch_body = _emit_pass_tables(lines, cls, pass_bit, drained,
                                         eager_regions, wire_part)
        if plan is not None:
            plan.eligible = dispatch.eligible(range(len(pass_bit) // 64), pass_bit, drained,
                                              eager_regions, pass_consumers)
        direct = dispatch.eligible(schedule.passes, pass_bit, drained,
                                   eager_regions, pass_consumers)
        _emit_pass_dispatch(lines, npw, len(pass_bit), dispatch_body,
                            direct=direct, profile=schedule.profile)
    seq_body = live_stmts if large else always_body
    seq_cached = always_cond_reads(seq_body) & cached
    for wr in mod.mem_writes:
        seq_cached |= expr_ids(wr.enable) & cached
    if gate_demand:
        # Captured before holds. Holds do not bump pages; commit does, and
        # that bump must be visible on the next tick rather than this one.
        lines.append("    uint8_t _demand = _demand_gen != _pg_gen;")
        if seq_tick_calls:
            if len(seq_tick_calls) <= 8:
                lines.append("    if (_demand) {")
                lines.append("      _demand_gen = _pg_gen;")
                lines.extend("  " + call for call in seq_tick_calls)
                lines.append("    }")
            else:
                lines.append("    if (_demand) { _demand_gen = _pg_gen; _demand_seq(); }")
        else:
            lines.append("    if (_demand) _demand_gen = _pg_gen;")
    else:
        lines.extend(seq_tick_calls)
    if large:
        if write_flags:
            # Reset the dirty flags by walking the previous tick's list, not by
            # clearing the whole array. The array has one slot per written
            # signal (13369 on GpuHostSystemAxi) but a live tick dirties one or
            # two, so a per-tick memset is ~13 KB of stores to consume a couple
            # of bytes — measured at essentially the whole fixed per-tick
            # overhead of the ARTI model (~328 ns/tick idle, ~540 ns/tick with
            # the scanout running). Must run before any _note in this tick;
            # poke_inputs and the eval phase never note, so the top of
            # tick_nba is the right place and _wl still holds last tick's list.
            lines.append("    for (unsigned k = 0; k < _nw; k++) _w[_wl[k]] = 0;")
            lines.append("    _nw = 0;")
        if _ARRAY_INDEX:
            # The per-array memcmp chain is one predicted branch per memory.
            # `_ac_any` stays clear on a quiet tick, so both the clear and the
            # chain stay off the idle path. Holds set the flag with the byte.
            lines.append("    if (_ac_any) { memset(_ac, 0, sizeof(_ac)); _ac_any = 0; }")
        if hold_buckets:
            nh = len(hold_buckets)
            cls = f"{mod.name}Dut"
            nw = (nh + 63) // 64
            nsw = (nw + 63) // 64
            lines.append(f"    using HoldFn = void ({cls}::*)();")
            lines.append("    static const HoldFn kHolds[] = {")
            for i in range(nh):
                comma = "," if i + 1 < nh else ""
                lines.append(f"      &{cls}::_nba_h{i}{comma}")
            lines.append("    };")
            # Scan a summary-of-words bitmap instead of every hold word. The
            # flat scan ran `_h_need[w] | _h_busy[w]` for all `nw` words on
            # every tick, awake or not, and that loop was the single hottest
            # line in the model: 15.6% of an idle ARTI tick (70 iterations on
            # GpuHostSystemAxi) for a design that dispatches ~0.8 holds per
            # tick. `_h_any` has one bit per hold word, so the scan is nsw
            # iterations -- 2 here -- and a word is only touched when awake.
            lines.append("    if (_h_words) {")
            lines.append(f"    for (unsigned sw = 0; sw < {nsw}u; sw++) {{")
            lines.append("      uint64_t sw_bits = _h_any[sw];")
            lines.append("      while (sw_bits) {")
            lines.append("        unsigned si = (unsigned)__builtin_ctzll(sw_bits);")
            lines.append("        sw_bits &= sw_bits - 1ull;")
            lines.append("        unsigned w = (sw << 6) + si;")
            lines.append("        if (w >= %uu) break;" % nw)
            lines.append("        uint64_t bits = _h_need[w] | _h_busy[w];")
            if nh & 63:
                lines.append(
                    f"        if (w == {nw - 1}u) bits &= (1ull << {nh & 63}u) - 1ull;"
                )
            if hold_rules:
                mask = hold_filter.emit(hold_filter.group_rules(hold_rules))
                if plan is not None:
                    plan.mask = mask
                else:
                    lines.extend("        " + part for part in mask.splitlines())
            if schedule.profile:
                lines.append("        if (bits) ++_hold_visits[w];")
                lines.append("        _hold_slots[w] += __builtin_popcountll(bits);")
            if schedule.holds:
                groups = {w: list(range(w * 64, w * 64 + 64)) for w in schedule.holds}
                lines.extend(dispatch.direct_calls(groups, hold=True))
            lines.append("        while (bits) {")
            lines.append("          unsigned b = (unsigned)__builtin_ctzll(bits);")
            lines.append("          bits &= bits - 1ull;")
            lines.append("          _hc++;")
            lines.append("          (this->*kHolds[(w << 6) + b])();")
            lines.append("        }")
            lines.append(
                "        if (!(_h_need[w] | _h_busy[w])) { "
                "_h_any[sw] &= ~(1ull << si); "
                "if (!_h_any[sw]) --_h_words; }"
            )
            lines.append("      }")
            lines.append("    }")
            lines.append("    }")
        if live_stmts:
            lines.append("    _nba_live();")
        # After every hold, so a reset constant overrides next-state even when
        # the data update lives in another bucket.
        _emit_reset_epilogue(mod, cached, assigns, stop, sigs, lines)
    else:
        for name in writes:
            sig = sigs[name]
            if sig.depth:
                lines.append(f"    {_storage_decl(name + '__n', sig.width, sig.depth, init=False)}")
                lines.append(f"    memcpy({name}__n, {name}, sizeof({name}__n));")
            elif is_wide(sig.width):
                lines.append(f"    {_storage_decl(name + '__n', sig.width, init=False)}")
                lines.append(f"    uint8_t {name}__w = 0;")
            else:
                lines.append(f"    {c_type(sig.width)} {name}__n;")
                lines.append(f"    uint8_t {name}__w = 0;")
        # Like a large-model hold, this region only records next state.
        # No page can change before commit. Keep the first unconditional
        # demand and deduplicate only within this tree, never across ticks.
        tick_scratch = [0]
        next_state: list[str] = []
        _emit_nba_tree(
            always_body,
            cached,
            assigns,
            stop,
            sigs,
            next_state,
            indent=4,
            declared=set(),
            scratch=tick_scratch,
        )
        lines.extend(_drop_dominated_eager_calls(next_state))
        del next_state
        _emit_reset_epilogue(mod, cached, assigns, stop, sigs, lines)
    tick_scratch = [0]
    # Mem-write path is two-phase: evaluate enable cones every tick (cheap —
    # usually a handful of skip-cached wires), then only if any enable fires
    # pull data/addr cones. Quiet settle ticks otherwise paid hundreds of
    # unused __ok checks + wide pack temps every cycle. When no page has
    # changed since the last scan, the enable wires are still current.
    gate_we = gate_demand and bool(mod.mem_writes)
    # Scratch lives on the dut, and the enable/data/store work lives in
    # noinline helpers. Keeping the temps as tick_nba locals makes clang
    # zero the whole frame on the idle path that never reads them, and it
    # hoists every port address into the prologue.
    prepare: list[str] = []
    store: list[str] = []
    mem_members: list[str] = []
    phase = prepare if gate_we else lines
    decl_at = mem_members if gate_we else lines
    decl_sp = "  " if gate_we else "    "
    for i, wr in enumerate(mod.mem_writes):
        w = sigs[wr.mem].width
        decl_at.append(f"{decl_sp}uint8_t __we{i};")
        if is_wide(w):
            decl_at.append(f"{decl_sp}uint64_t __wd{i}[{limb_count(w)}];")
        else:
            decl_at.append(f"{decl_sp}{c_type(w)} __wd{i};")
        decl_at.append(f"{decl_sp}uint32_t __wa{i};")
    we_base = 4
    we_sp = " " * we_base
    if gate_demand and mem_tick_calls:
        if len(mem_tick_calls) <= 8:
            lines.append("    if (_demand) {")
            lines.extend("  " + call for call in mem_tick_calls)
            lines.append("    }")
        else:
            lines.append("    if (_demand) _demand_mem();")
    if gate_we:
        lines.append("    if (_demand || _we_any) _mem_prepare();")
    elif not gate_demand:
        for dep in sorted(mem_en_demanded):
            call = _eval_invoke(dep, 4)
            if call:
                lines.append(call)
    for i, wr in enumerate(mod.mem_writes):
        w = sigs[wr.mem].width
        _emit_compute(
            wr.enable,
            cached,
            assigns,
            stop,
            sigs,
            phase,
            we_base,
            set(),
            tick_scratch,
            set(mem_en_demanded),
        )
        phase.append(f"{we_sp}__we{i} = (uint8_t)({emit_expr(wr.enable, sigs)});")
        # Data and address are assigned below for every enabled port. Store
        # never reads them for a disabled port; clearing those fields here
        # adds hundreds of unrelated stores to each active GPU tick.
    if mod.mem_writes:
        we_or = " | ".join(f"__we{i}" for i in range(len(mod.mem_writes)))
        phase.append(f"{we_sp}if ({we_or}) {{")
        for i, wr in enumerate(mod.mem_writes):
            depth = sigs[wr.mem].depth
            w = sigs[wr.mem].width
            phase.append(f"{we_sp}  if (__we{i}) {{")
            port_demanded = mem_en_demanded.copy()
            for expr in (wr.data, wr.addr):
                port_demanded |= _cached_deps_for_expr(expr, assigns, cached, stop)
            # Data/address cones are needed only by their enabled port. The
            # generation checks still share cached results across ports.
            for call in dict.fromkeys(
                _eval_invoke(dep, we_base + 4)
                for dep in sorted(port_demanded - mem_en_demanded)
            ):
                if call:
                    phase.append(call)
            decl: set[str] = set()
            _emit_compute(
                wr.data,
                cached,
                assigns,
                stop,
                sigs,
                phase,
                we_base + 4,
                decl,
                tick_scratch,
                set(port_demanded),
            )
            _emit_compute(
                wr.addr,
                cached,
                assigns,
                stop,
                sigs,
                phase,
                we_base + 4,
                decl,
                tick_scratch,
                set(port_demanded),
            )
            if is_wide(w):
                _emit_wide_assign(
                    f"__wd{i}", wr.data, cached, sigs, phase, we_base + 4, tick_scratch
                )
            else:
                phase.append(f"{we_sp}    __wd{i} = {emit_expr(wr.data, sigs)};")
            phase.append(
                f"{we_sp}    __wa{i} = {_bounded_index(emit_expr(wr.addr, sigs), depth)};"
            )
            phase.append(f"{we_sp}  }}")
        phase.append(f"{we_sp}}}")
        if gate_we:
            phase.append(f"{we_sp}_we_any = ({we_or}) ? 1u : 0u;")
    ac_body: list[str] = []
    if large:
        if write_flags:
            # `_commit` is compiled at -O0 (the switch is too large for -O2).
            # Its prologue materializes the switch before it notices `_nw` is
            # zero, so an empty dirty list must not enter the function. `_bep`
            # still advances: it is the per-tick bump epoch, and a later
            # commit of the same signal has to see a new epoch.
            if inv_count:
                lines.append("    if (_nw) _commit(); else _bep++;")
            else:
                lines.append("    if (_nw) _commit();")
        # The memcmp chain names every array. Left inline, clang computes
        # those addresses in the tick_nba prologue even when `_ac_any` is
        # clear and the chain does not run.
        if _ARRAY_INDEX:
            lines.append("    if (_ac_any) _commit_ac();")
        for name, idx in _ARRAY_INDEX.items():
            ac_body.append(
                f"    if (_ac[{idx}] && memcmp({name}__n, {name}, sizeof({name}))) {{"
            )
            _bump_parts(name, leaf_parts, ac_body, 6)
            ac_body.append("      _chg++;")
            ac_body.append(f"      memcpy({name}, {name}__n, sizeof({name}));")
            ac_body.append("    }")
    else:
        for name in writes:
            sig = sigs[name]
            if sig.depth:
                lines.append(f"    if (memcmp({name}__n, {name}, sizeof({name}))) {{")
                _bump_parts(name, leaf_parts, lines, 6)
                lines.append("      _chg++;")
                lines.append(f"      memcpy({name}, {name}__n, sizeof({name}));")
                lines.append("    }")
            elif is_wide(sig.width):
                lines.append(f"    if ({name}__w && memcmp({name}__n, {name}, sizeof({name}))) {{")
                _bump_parts(name, leaf_parts, lines, 6)
                lines.append("      _chg++;")
                lines.append(f"      memcpy({name}, {name}__n, sizeof({name}));")
                lines.append("    }")
            else:
                lines.append(f"    if ({name}__w && {name}__n != {name}) {{")
                _bump_parts(name, leaf_parts, lines, 6)
                lines.append("      _chg++;")
                lines.append(f"      {name} = {name}__n;")
                lines.append("    }")
    if mod.mem_writes:
        we_or = " | ".join(f"__we{i}" for i in range(len(mod.mem_writes)))
        # `_we_any` remembers that every enable was false. The store helper
        # is only entered then, so it does not re-test the latch.
        sink = store if gate_we else lines
        if gate_we:
            lines.append("    if (_we_any) _mem_store();")
        else:
            sink.append(f"    if ({we_or}) {{")
        for i, wr in enumerate(mod.mem_writes):
            w = sigs[wr.mem].width
            sink.append(f"      if (__we{i}) {{")
            if is_wide(w):
                sink.append(
                    f"        if (memcmp({wr.mem}[__wa{i}], __wd{i}, sizeof(__wd{i}))) {{"
                )
            else:
                sink.append(f"        if ({wr.mem}[__wa{i}] != __wd{i}) {{")
            _bump_parts(wr.mem, leaf_parts, sink, 10)
            sink.append("          _chg++;")
            sink.append("        }")
            if is_wide(w):
                sink.append(
                    f"        memcpy({wr.mem}[__wa{i}], __wd{i}, sizeof(__wd{i}));"
                )
            else:
                sink.append(f"        {wr.mem}[__wa{i}] = __wd{i};")
            sink.append("      }")
        if not gate_we:
            sink.append("    }")
    lines.append("  }")
    if gate_we:
        lines.extend(mem_members)
        lines.append("  __attribute__((noinline)) void _mem_prepare() {")
        lines.extend(prepare)
        lines.append("  }")
        lines.append("  __attribute__((noinline)) void _mem_store() {")
        lines.extend(store)
        lines.append("  }")
    if ac_body:
        lines.append("  __attribute__((noinline)) void _commit_ac() {")
        lines.extend(ac_body)
        lines.append("  }")
    lines.append("};")
    lines.append("")
    _WIRE_PART = {}
    _EAGER_OF = {}
    _EAGER_DONE = set()
    _REGION_HOLDS = {}
    _PASS_CONSUMERS = {}
    _PASS_PAGE = []
    _PASS_BIT = {}
    _LEAF_PASSES = {}
    _WRITE_INDEX = {}
    _WRITE_WIDE = set()
    _ARRAY_INDEX = {}
    _LEAF_HOLDS = {}
    _HOLD_WAKE_TABLES = {}
    _HOLD_WAKE_PACKED = {}
    _HOLD_WAKE_SPARSE = {}
    _WAKE_PACK_WORDS = 0
    _LARGE = False
    _PAGE_GEN = False


# Methods that stay in the class body even when splitting: tiny helpers called
# from many NBA shards must remain visible without a cross-TU call.
_SPLIT_KEEP_INLINE = frozenset({"_note"})

# Keep tiny eval helpers in the header so cross-shard call sites can inline
# them. Profile of GpuHostSystemAxi: ~14k call sites of a 4-line
# `eval_memoryAxi_io_response_bits_fault` dominate samples via call/ret, not
# the body. Keep the threshold tight: inlining thousands of mid-size helpers
# into `tick_nba` makes clang -O2 hang on dut_0.
_SPLIT_INLINE_MAX_BYTES = 320

# Core control path — always shard 0 so arti_rtl_model's hot loop shares a TU
# with tick/poke when useful for inlining within that shard.
# `_commit` is intentionally NOT in core: the dirty-list switch is tens of
# thousands of lines and clang -O2 on it can hang for hours. It gets its own
# `dut_commit.cpp` translation unit (see split_dut_methods).
_SPLIT_CORE = frozenset(
    {
        "poke_inputs",
        "tick",
        "tick_nba",
        "_nba_live",
        "_mem_prepare",
        "_mem_store",
        "_commit_ac",
    }
)
_SPLIT_OWN_FILE = frozenset({"_commit"})

_METHOD_START_RE = re.compile(
    r"^  ((?:__attribute__\(\(noinline\)\) )?)void ([A-Za-z_][A-Za-z0-9_]*)\(\) \{(})?(?=\n*\Z)"
)
_CPP_STRING_LITERAL_RE = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''', re.VERBOSE)


def _method_brace_delta(line: str) -> int:
    # Diagnostics may contain unmatched braces and escaped quotes. They are
    # string contents, not method boundaries in the generated C++.
    if "{" not in line and "}" not in line:
        return 0
    if '"' in line or "'" in line:
        line = _CPP_STRING_LITERAL_RE.sub("", line)
    code = line.split("//", 1)[0]
    return code.count("{") - code.count("}")


def _shard_index(name: str, n_shards: int) -> int:
    """Choose a stable shard even when method names have similar suffixes."""
    if name in _SPLIT_CORE:
        return 0
    # Power-of-two shard counts use only the low bits. Adler-32's low bits
    # sum the name bytes, so generated index permutations crowded one shard.
    return zlib.crc32(name.encode()) % n_shards


def _outline_mem_ports(cls: str, body: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Keep cold per-port address/data work out of a large prepare prologue."""
    pattern = re.compile(r"^    if \(__we(\d+)\) \{\n$")
    if sum(bool(pattern.match(line)) for line in body) < 64:
        return body, [], []
    prepared: list[str] = []
    declarations: list[str] = []
    helpers: list[str] = []
    i = 0
    while i < len(body):
        match = pattern.match(body[i])
        if not match:
            prepared.append(body[i])
            i += 1
            continue
        port = match.group(1)
        name = f"_mem_port_{port}"
        inner: list[str] = []
        depth = 1
        i += 1
        while i < len(body) and depth:
            line = body[i]
            depth += line.count("{") - line.count("}")
            if depth:
                inner.append(line[4:] if line.startswith("    ") else line)
            i += 1
        if depth:
            raise ValueError("unterminated memory-port body")
        prepared.append(f"    if (__we{port}) {name}();\n")
        declarations.append(f"  __attribute__((noinline)) void {name}();\n")
        helpers.extend([f"void {cls}::{name}() {{\n", *inner, "}\n\n"])
    prepared = dispatch.specialize_ports(cls, prepared, dispatch.options())
    return prepared, declarations, helpers


def _outline_mem_stores(cls: str, body: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Bound optimizer work while keeping memory stores in their original order."""
    pattern = re.compile(r"^    if \(__we(\d+)\) \{\n$")
    if len(body) < 2 or body[-1].strip() != "}":
        return body, [], []
    ports: list[tuple[str, list[str]]] = []
    i = 1
    while i < len(body) - 1:
        match = pattern.match(body[i])
        if not match:
            return body, [], []
        start = i
        depth = 0
        while i < len(body) - 1:
            depth += _method_brace_delta(body[i])
            i += 1
            if depth == 0:
                break
        if depth:
            return body, [], []
        ports.append((match.group(1), body[start:i]))
    if len(ports) < 64:
        return body, [], []

    result = [body[0]]
    declarations: list[str] = []
    helpers: list[str] = []
    for index in range(0, len(ports), 32):
        chunk = ports[index:index + 32]
        name = f"_mem_store_part_{index // 32}"
        enabled = " || ".join(f"__we{port}" for port, _ in chunk)
        result.append(f"    if ({enabled}) {name}();\n")
        declarations.append(f"  __attribute__((noinline)) void {name}();\n")
        helpers.append(f"void {cls}::{name}() {{\n")
        for _, lines in chunk:
            helpers.extend(lines)
        helpers.append("}\n\n")
    result.append(body[-1])
    return result, declarations, helpers


_COMMIT_CHUNK_MIN_CASES = 4096
_COMMIT_CHUNK_CASES = 512


def _chunk_commit_switch(cls: str, body: str) -> str | None:
    """Bound each commit switch so the original typed cases can use -O2."""
    cases = list(re.finditer(r"^    case (\d+)u: \{\n(.*?)^    \} break;",
                             body, re.M | re.S))
    if len(cases) < _COMMIT_CHUNK_MIN_CASES:
        return None
    start = f"void {cls}::_commit() {{\n"
    marker = "  for (unsigned i = 0; i < _nw; i++) {"
    if start not in body or marker not in body:
        return None
    prefix, method = body.split(start, 1)
    prologue = method.split(marker, 1)[0]
    state = {"_pg", "_pg_gen", "_bst", "_bep", "_h_need", "_h_any",
             "_h_words", "_p_need", "_p_any", "_p_words", "_chg"}
    words = re.compile(r"\w+")

    def qualify(match: re.Match[str]) -> str:
        identifier = match[0]
        if identifier == name or identifier == next_name or identifier in state:
            return "d->" + identifier
        return identifier

    converted: list[str] = []
    for index, match in enumerate(cases):
        if int(match[1]) != index:
            return None
        lines = match[2].splitlines()
        if len(lines) < 4 or lines[-1].strip() != "}":
            return None
        first = lines[0].strip()
        scalar = re.fullmatch(r"if \((\w+)__n != \1\) \{", first)
        wide = re.fullmatch(r"if \(memcmp\((\w+)__n, \1, sizeof\(\1\)\)\) \{", first)
        if not (scalar or wide):
            return None
        name = (scalar or wide)[1]
        assignment = (f"{name} = {name}__n;" if scalar else
                      f"memcpy({name}, {name}__n, sizeof({name}));")
        if lines[-2].strip() != assignment:
            return None
        # Free helpers keep the DUT header and every unrelated shard stable.
        # These are exactly the data members used by emitted commit cases.
        next_name = name + "__n"
        # Each case has a different member name. Use one token matcher for
        # all cases so large switches do not repeatedly compile patterns.
        case = words.sub(qualify, match[0])
        converted.append(case + "\n")
    size = _COMMIT_CHUNK_CASES
    count = (len(cases) + size - 1) // size
    tag = f"{cls}_commit_part"
    out = [prefix]
    for index in range(count):
        out.append(f"static void {tag}{index}({cls} *d, unsigned k) {{\n"
                   "  switch (k) {\n")
        out.extend(converted[index * size:(index + 1) * size])
        out.append("  }\n}\n\n")
    out.append(start + prologue +
               f"  using Fn = void (*)({cls} *, unsigned);\n"
               "  static const Fn parts[] = {\n")
    out.extend(f"    {tag}{index},\n" for index in range(count))
    out.append("  };\n"
               "  for (unsigned i = 0; i < _nw; i++) {\n"
               "    unsigned k = _wl[i];\n"
               f"    if (k < {len(cases)}u) parts[k / {size}u](this, k);\n"
               "  }\n}\n")
    return "".join(out)


def _partition_commit_chunks(cls: str, body: str, count: int) -> list[tuple[str, str]]:
    """Put generated commit helpers in separate translation units on request.

    The dispatch table and the bodies stay in their original order. Helpers
    acquire external linkage so the unchanged dispatcher can call them. Only
    the emitter's own expected structure is accepted; fail rather than emit a
    partially transformed commit if that structure changes.
    """
    if count == 1:
        return [("dut_commit_chunks.cpp", body)]
    tag = f"{cls}_commit_part"
    pattern = re.compile(
        rf"^static void {re.escape(tag)}(\d+)\({re.escape(cls)} \*d, unsigned k\) \{{\n",
        re.M,
    )
    matches = list(pattern.finditer(body))
    if not matches or [int(match[1]) for match in matches] != list(range(len(matches))):
        raise ValueError("unexpected generated commit helper sequence")
    marker = f"void {cls}::_commit() {{\n"
    tail_start = body.find(marker, matches[-1].end())
    if tail_start < 0:
        raise ValueError("missing generated commit dispatcher")
    prefix, tail = body[:matches[0].start()], body[tail_start:]
    references = [int(value) for value in re.findall(rf"\b{re.escape(tag)}(\d+)\b", tail)]
    if references != list(range(len(matches))):
        raise ValueError("unexpected generated commit dispatch table")
    spans = [(match.start(), matches[i + 1].start() if i + 1 < len(matches) else tail_start)
             for i, match in enumerate(matches)]
    target = max(1, (sum(end - start for start, end in spans) + count - 1) // count)
    groups: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    size = 0
    for start, end in spans:
        if current and size >= target and len(groups) < count - 1:
            groups.append(current)
            current, size = [], 0
        current.append((start, end))
        size += end - start
    if current:
        groups.append(current)
    declarations = "".join(f"void {tag}{i}({cls} *, unsigned);\n"
                           for i in range(len(matches)))
    # The block transform can add large immutable tables to the prefix.
    # Each partition only needs the tables that its methods actually use.
    # Limit pruning to the emitter's simple generated prefix; unknown C++ or
    # preprocessor syntax retains the original prefix in every partition.
    table_line = re.compile(
        r"^static const uint(?:16|32)_t (_inv\d+_blocks)\[\] = \{[0-9, ]+\};\n$")
    extern_line = re.compile(
        r"extern void \w+\(uint32_t \*, const uint(?:16|32|64)_t \*, unsigned\);")
    pieces = []
    safe_prefix = True
    for line in _iter_lines(prefix):
        table = table_line.fullmatch(line)
        if table:
            pieces.append((table[1], line))
        else:
            if line.strip() and line.strip() != '#include "dut.h"' and not extern_line.fullmatch(line.strip()):
                safe_prefix = False
            pieces.append((None, line))

    def prefix_for(text: str) -> str:
        if not safe_prefix:
            return prefix
        needed = set(re.findall(r"\b_inv\d+_blocks\b", text))
        return "".join(line for name, line in pieces if name is None or name in needed)

    parts = [("dut_commit_chunks.cpp", prefix_for(tail) + declarations + "\n" + tail)]
    for i, group in enumerate(groups):
        helpers = "".join(body[start + len("static "):end] for start, end in group)
        parts.append((f"dut_commit_part{i:03d}.cpp", prefix_for(helpers) + helpers))
    return parts


def _invalidation_blocks(ids: list[int], *, max_index: int = 65535) -> tuple[list[int], int] | None:
    """Pack dense page increments into fixed 8/4-cell blocks and scalar tails.

    Counters are ordinary uint32 storage: addition modulo 2**32 commutes.
    Keep every occurrence, including duplicates, while moving scalar tails
    behind the vector blocks. Arbitrary/mutable ID lists keep the old helper.
    """
    if not ids or any(i < 0 or i > max_index for i in ids):
        return None
    blocks8: list[int] = []
    blocks4: list[int] = []
    scalars: list[int] = []
    start, count = ids[0], 1
    runs: list[tuple[int, int]] = []
    for i in ids[1:]:
        if i == start + count:
            count += 1
        else:
            runs.append((start, count))
            start, count = i, 1
    runs.append((start, count))
    for start, count in runs:
        while count >= 8:
            blocks8.append(start)
            start += 8
            count -= 8
        if count >= 4:
            blocks4.append(start)
            start += 4
            count -= 4
        scalars.extend(range(start, start + count))
    vector_cells = len(blocks8) * 8 + len(blocks4) * 4
    # Avoid extra stream setup for small or mostly scattered tables. These
    # bounds also keep both metadata header counts in the chosen storage.
    if (vector_cells < 16 or vector_cells * 2 < len(ids)
            or max(len(blocks8), len(blocks4), len(scalars)) > max_index):
        return None
    return [len(blocks8), len(blocks4), *blocks8, *blocks4, *scalars], len(scalars)


def _outline_static_commit_blocks(header: str, cls: str, body: str,
                                   *, enabled: bool | None = None) -> tuple[str, str | None]:
    """Specialize only literal immutable tables with no shadow/unknown uses.

    This post-split transform leaves the DUT header and unrelated shards
    byte-identical. Counting all name uses rejects members, local shadows,
    aliases and partial/dynamic lengths rather than assuming pointer identity
    proves immutable contents. The generic helper remains unchanged.
    """
    helper = f"{cls}_commit_bump"
    if enabled is None:
        enabled = os.environ.get("FLASHSIM_COMMIT_BLOCKS", "1") != "0"
    if (not enabled
            or helper + "(" not in body or helper + "_blocks" in header
            or helper + "_blocks" in body):
        return body, None
    if "'" in body:
        return body, None
    # Skip exact include strings without copying the generated method bodies.
    include = '#include "dut.h"'
    quote = body.find('"')
    while quote >= 0:
        start = quote - len('#include ')
        if start < 0 or not body.startswith(include, start):
            return body, None
        quote = body.find('"', start + len(include))

    # Search for literal prefixes first. Starting the regex with a line or
    # word boundary makes it inspect every position in large unrelated shards.
    declarations = [
        match for match in re.finditer(
            r"static const uint(?:16|32|64)_t (_inv\d+)\[\] = \{([0-9, ]+)\};$", header, re.M)
        if match.start() == 0 or header[match.start() - 1] == "\n"
    ]
    definitions = Counter(m[1] for m in declarations)

    def at_word_start(text: str, offset: int) -> bool:
        return offset == 0 or not (text[offset - 1].isalnum() or text[offset - 1] == "_")

    # Count without concatenating the (potentially huge) header and commit
    # body, and parse only one table at a time. A full product model can have
    # tens of millions of page IDs in these declarations.
    uses = Counter()
    reserved = set()
    for text in (header, body):
        for match in re.finditer(r"(_inv\d+)(_blocks)?\b", text):
            if not at_word_start(text, match.start()):
                continue
            if match[2]:
                reserved.add(match[1])
            else:
                uses[match[1]] += 1
    call_lengths: dict[str, dict[int, int]] = defaultdict(dict)
    for name in ("fs_bump", helper):
        call = re.compile(re.escape(name) + r"\(\s*(?:_pg|d->_pg)\s*,\s*"
                          r"(_inv\d+)\s*,\s*(\d+)u\s*\)")
        for text in (header, body):
            for match in call.finditer(text):
                if at_word_start(text, match.start()):
                    lengths = call_lengths[match[1]]
                    length = int(match[2])
                    lengths[length] = lengths.get(length, 0) + 1
    selected = {}
    for declaration in declarations:
        name = declaration[1]
        lengths = call_lengths.get(name, {})
        if (definitions[name] != 1 or name in reserved or len(lengths) != 1 or
                next(iter(lengths)) > 0xffffffff or
                uses[name] != 1 + sum(lengths.values())):
            continue
        values = declaration[2]
        if values.count(",") + 1 not in lengths:
            continue
        # The declaration only admits digits, spaces and commas. Parsing the
        # decimal fields also rejects empty fields or spaces within a number.
        try:
            ids = list(map(int, values.split(",")))
        except ValueError:
            continue
        max_id = max(ids)
        # Small wide tables did not improve the product prefix. Leave
        # them on the generic path; retain the existing 16-bit policy.
        if max_id > 65535 and len(ids) < 1024:
            continue
        encoded = _invalidation_blocks(ids, max_index=0xffffffff)
        if encoded is not None:
            words, scalars = encoded
            width = 16 if max(max_id, max(words)) <= 65535 else 32
            # Wide metadata can also be required by many small page IDs.
            if width == 32 and len(ids) < 1024:
                continue
            selected[name] = (words, scalars, width)
    used: set[str] = set()
    pattern = re.compile(rf"{re.escape(helper)}\((d->_pg|_pg), (_inv\d+), (\d+)u\)")

    def replace(match):
        name = match[2]
        if name not in selected:
            return match[0]
        used.add(name)
        fast = helper + ("_blocks" if selected[name][2] == 16 else "_blocks32")
        return f"{fast}({match[1]}, {name}_blocks, {selected[name][1]}u)"

    transformed = pattern.sub(replace, body)
    if not used:
        return body, None
    widths = sorted({selected[name][2] for name in used})
    prefix = [f"extern void {helper}_blocks{'32' if width == 32 else ''}"
              f"(uint32_t *, const uint{width}_t *, unsigned);" for width in widths]
    for name in sorted(used):
        values = ", ".join(map(str, selected[name][0]))
        prefix.append(f"static const uint{selected[name][2]}_t {name}_blocks[] = {{{values}}};")
    transformed = transformed.replace('#include "dut.h"\n',
        '#include "dut.h"\n' + "\n".join(prefix) + "\n", 1)
    source = '#include <cstdint>\n'
    for width in widths:
        fast = helper + ("_blocks" if width == 16 else "_blocks32")
        source += f'''void {fast}(uint32_t*pg,const uint{width}_t*data,unsigned scalars) {{
 unsigned n8=data[0],n4=data[1];data+=2;
 for(unsigned i=0;i<n8;i++) {{uint32_t*p=pg+data[i];p[0]++;p[1]++;p[2]++;p[3]++;p[4]++;p[5]++;p[6]++;p[7]++;}}
 data+=n8;
 for(unsigned i=0;i<n4;i++) {{uint32_t*p=pg+data[i];p[0]++;p[1]++;p[2]++;p[3]++;}}
 data+=n4;
 for(;scalars>=4;scalars-=4,data+=4){{pg[data[0]]++;pg[data[1]]++;pg[data[2]]++;pg[data[3]]++;}}
 for(unsigned i=0;i<scalars;i++)pg[data[i]]++;
}}
'''
    return transformed, source


_LINE_END_RE = re.compile(r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")


def _iter_lines(text: str, start: int = 0):
    """Yield splitlines(keepends=True) with bounded temporary line storage."""
    while start < len(text):
        end = min(start + 1024 * 1024, len(text))
        if end < len(text):
            # Generated C++ uses LF; find a complete line boundary cheaply.
            last_lf = text.rfind("\n", start, end)
            if last_lf >= start:
                end = last_lf + 1
            else:
                last = None
                for last in _LINE_END_RE.finditer(text, start, end):
                    pass
                if last is None:
                    last = _LINE_END_RE.search(text, end)
                end = last.end() if last else len(text)
                if text[end - 1:end + 1] == "\r\n":
                    end += 1
        yield from text[start:end].splitlines(keepends=True)
        start = end


_CPP_BLOCK_LINES = 8192
_CPP_SPOOL_BYTES = 64 * 1024 * 1024


class _CppBlocks:
    """Pack source lines and spill large intermediate text beside the outputs."""

    def __init__(self, spool_dir: Path | None = None) -> None:
        self._lines: list[str] = []
        self._blocks: deque[str] = deque()
        self._spool_dir = spool_dir
        self._spool: TextIO | None = None
        self._buffered_bytes = 0

    def append(self, line: str) -> None:
        self._lines.append(line)
        if len(self._lines) == _CPP_BLOCK_LINES:
            self._flush()

    def extend(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.append(line)

    def _flush(self) -> None:
        self._lines.append("")
        block = "\n".join(self._lines)
        self._lines.clear()
        if self._spool is not None:
            self._spool.write(block)
            return
        self._blocks.append(block)
        if self._spool_dir is not None:
            self._buffered_bytes += len(block) if block.isascii() else len(block.encode())
            if self._buffered_bytes >= _CPP_SPOOL_BYTES:
                self._spool = TemporaryFile(
                    mode="w+t", encoding="utf-8", newline="\n", dir=self._spool_dir)
                while self._blocks:
                    self._spool.write(self._blocks.popleft())

    def finish(self) -> deque[str]:
        if self._lines:
            self._flush()
        return self._blocks

    def lines(self, *, consume: bool = False) -> Iterator[str]:
        if self._spool is not None:
            self._spool.seek(0)
            while chunk := self._spool.read(1024 * 1024):
                if not chunk.endswith("\n"):
                    chunk += self._spool.readline()
                yield from chunk.splitlines(keepends=True)
            return
        if consume:
            while self._blocks:
                yield from _iter_lines(self._blocks.popleft())
            return
        for block in self._blocks:
            yield from _iter_lines(block)

    def close(self) -> None:
        if self._spool is not None:
            self._spool.close()


def _constructor_rows(lines: Iterator[str], cls: str):
    marker = f"struct {cls} {{"
    depth = None
    for line in lines:
        if depth is None:
            start = line.find(marker)
            if start < 0:
                yield line, None, False
                continue
            declaration = line[start:]
            depth = declaration.count("{") - declaration.count("}")
            member = None
        else:
            member = _initialized_member(line, cls) if depth == 1 else None
            depth += line.count("{") - line.count("}")
        yield line, member, depth == 0
        if depth == 0:
            return
    if depth is None:
        raise ValueError("substring not found")


def _needs_bulk_constructor(lines: Iterator[str], cls: str) -> bool:
    initialized = 0
    for _, member, _ in _constructor_rows(lines, cls):
        if member:
            initialized += member[-1]
            if initialized >= _BULK_CONSTRUCTOR_MIN_FIELDS:
                return True
    return False


def _bulk_constructor_lines(lines: Iterator[str], cls: str) -> Iterator[str]:
    with StringIO() as restore:
        for line, member, closing in _constructor_rows(lines, cls):
            if member:
                match, declarations, _ = member
                line = _strip_member_initializer(match, declarations, restore)
            if closing:
                yield from _iter_lines(_bulk_constructor_start(cls))
                yield from _iter_lines(restore.getvalue())
                yield "  }\n"
                yield line
                break
            yield line
        else:
            raise AssertionError(f"missing closing brace for {cls}")
    yield from lines


def emit_split_cpp(
    mod: Module, n_shards: int, *, spool_dir: Path | None = None,
    output_dir: Path | None = None, plan: Plan | None = None,
) -> tuple[str, list[tuple[str, str | Path]]]:
    """Emit sharded C++ with optional file-backed input and output buffers."""
    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    cls = f"{mod.name}Dut"
    with closing(_CppBlocks(spool_dir)) as output:
        with observe_phase('emit_cpp'):
            if plan is None:
                _emit_cpp_lines(mod, output)
            else:
                _emit_cpp_lines(mod, output, plan=plan)
            with observe_phase('emit.join_text'):
                output.finish()
            with observe_phase('emit.constructor'):
                bulk = _needs_bulk_constructor(output.lines(), cls)
        with observe_phase('split_dut_methods'):
            source = output.lines(consume=True)
            if bulk:
                source = _bulk_constructor_lines(source, cls)
            return _split_dut_lines(cls, source, n_shards, output_dir=output_dir)


_SPLIT_BUFFER_BYTES = 256 * 1024


class _SplitSink:
    """Buffer a source part in memory or write it to a scratch file in chunks."""

    def __init__(self, path: Path | None = None) -> None:
        self._text = StringIO() if path is None else None
        self._path = path
        self._buffer = bytearray()
        self._started = False

    def append(self, text: str) -> None:
        if self._text is not None:
            self._text.write(text)
        else:
            self._buffer.extend(text.encode())
            if len(self._buffer) >= _SPLIT_BUFFER_BYTES:
                self._flush()

    def extend(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.append(line)

    def _flush(self) -> None:
        assert self._path is not None
        mode = "ab" if self._started else "wb"
        with self._path.open(mode) as file:
            file.write(self._buffer)
        self._started = True
        self._buffer.clear()

    def finish(self) -> str | Path:
        if self._text is not None:
            result = self._text.getvalue()
            self._text.close()
            return result
        self._flush()
        assert self._path is not None
        return self._path


def split_dut_methods(
    cpp: str, n_shards: int = 8, *, output_dir: Path | None = None,
) -> tuple[str, list[tuple[str, str | Path]]]:
    """Move in-class method bodies into `n_shards` out-of-line .cpp files.

    Large FlashSim tops (GpuHostSystemAxi) are a ~300MB translation unit; clang
    -O2 never finishes on that. Splitting eval/NBA methods lets each shard
    compile at -O2 in parallel while arti_rtl_model.cpp stays a thin wrapper.

    Tiny methods (≤ `_SPLIT_INLINE_MAX_BYTES`) stay in the class body so the
    thousands of cross-shard early-return evals do not pay an out-of-line call.
    """
    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    m = re.search(r"^struct (\w+) \{", cpp, re.M)
    if not m:
        raise ValueError("dut header has no struct")
    return _split_dut_lines(m.group(1), _iter_lines(cpp), n_shards, output_dir=output_dir)


def _split_dut_lines(
    cls: str, lines: Iterator[str], n_shards: int, *, output_dir: Path | None = None,
) -> tuple[str, list[tuple[str, str | Path]]]:
    def shard_sink(name: str) -> _SplitSink:
        return _SplitSink(output_dir / name if output_dir is not None else None)

    # Commit helpers inspect the header for their index type and layout.
    out_lines = _SplitSink()
    shards = [shard_sink(f"dut_{i}.cpp") for i in range(n_shards)]
    own_files: dict[str, _SplitSink] = {}
    for s in shards:
        s.append(f'#include "dut.h"\n')
        s.append("\n")

    line = next(lines, None)
    while line is not None:
        mm = _METHOD_START_RE.match(line)
        if not mm:
            out_lines.append(line)
            line = next(lines, None)
            continue
        attr, name, empty = mm.group(1), mm.group(2), mm.group(3)
        if name in _SPLIT_KEEP_INLINE:
            out_lines.append(line)
            line = next(lines, None)
            continue
        # One-line empty body: keep inline (no cross-TU stub tax).
        if empty == "}":
            out_lines.append(line)
            line = next(lines, None)
            continue
        # Multi-line body: brace-match from this line's `{`
        depth = _method_brace_delta(line)
        body_lines = [line]
        line = next(lines, None)
        while line is not None and depth > 0:
            body_lines.append(line)
            depth += _method_brace_delta(line)
            line = next(lines, None)
        trailing_blank = ""
        if line is not None and line.strip() == "":
            trailing_blank = line
            line = next(lines, None)
        body_bytes = sum(len(bl) for bl in body_lines)
        # Tiny helpers: stay in-class (implicit inline across all shards).
        if body_bytes <= _SPLIT_INLINE_MAX_BYTES:
            out_lines.extend(body_lines)
            if trailing_blank:
                out_lines.append(trailing_blank)
            continue
        out_lines.append(f"  {attr}void {name}();\n")
        if trailing_blank:
            out_lines.append(trailing_blank)
        # The start match already covers the in-class signature. Reuse its
        # end offset so the original line ending follows the definition.
        first = f"void {cls}::{name}() {{" + body_lines[0][mm.end():]
        # Dedent body by 2 spaces (class indent)
        converted = [first]
        for bl in body_lines[1:]:
            if bl.startswith("  "):
                converted.append(bl[2:])
            else:
                converted.append(bl)
        if name == "_mem_prepare":
            converted, declarations, helpers = _outline_mem_ports(cls, converted)
            out_lines.extend(declarations)
            if helpers:
                if "_mem_ports" not in own_files:
                    own_files["_mem_ports"] = shard_sink("dut_mem_ports.cpp")
                    own_files["_mem_ports"].extend([f'#include "dut.h"\n', "\n"])
                bucket = own_files["_mem_ports"]
                bucket.extend(helpers)
        if name == "_mem_store":
            converted, declarations, helpers = _outline_mem_stores(cls, converted)
            out_lines.extend(declarations)
            if helpers:
                if "_mem_stores" not in own_files:
                    own_files["_mem_stores"] = shard_sink("dut_mem_stores.cpp")
                    own_files["_mem_stores"].extend([f'#include "dut.h"\n', "\n"])
                own_files["_mem_stores"].extend(helpers)
        if name in _SPLIT_OWN_FILE:
            if name not in own_files:
                # The commit switch is rewritten as a unit below.
                own_files[name] = _SplitSink()
                own_files[name].extend([f'#include "dut.h"\n', "\n"])
            bucket = own_files[name]
            bucket.extend(converted)
            if not converted[-1].endswith("\n"):
                bucket.append("\n")
            bucket.append("\n")
            continue
        shard_i = _shard_index(name, n_shards)
        shards[shard_i].extend(converted)
        if not converted[-1].endswith("\n"):
            shards[shard_i].append("\n")
        shards[shard_i].append("\n")

    header = out_lines.finish()
    assert isinstance(header, str)
    parts = [(f"dut_{k}.cpp", shards[k].finish()) for k in range(n_shards)]
    for name, sink in sorted(own_files.items()):
        body = sink.finish()
        if name != "_commit":
            parts.append((f"dut_{name.lstrip('_')}.cpp", body))
            continue
        assert isinstance(body, str)
        if "fs_bump(" in body:
            # The large commit switch stays at -O0 for bounded compile time.
            # Its page-invalidation loop is small but can dominate real GTK
            # draws when compiled at -O0. Give that loop a separate -O2 TU,
            # preserving the same ordered increments (including duplicate
            # page IDs and uint32_t wraparound). Other shards still inline
            # the original helper at their normal optimization level.
            helper = f"{cls}_commit_bump"
            signature = re.search(
                r"\bfs_bump\s*\(\s*uint32_t\s*\*\s*\w+\s*,\s*"
                r"const\s+(uint(?:16|32|64)_t)\s*\*", header
            )
            index_type = signature.group(1) if signature else "uint16_t"
            body = body.replace("fs_bump(", f"{helper}(")
            body = body.replace('#include "dut.h"\n',
                '#include "dut.h"\n'
                f"extern void {helper}(uint32_t *, const {index_type} *, unsigned);\n", 1)
            parts.append(("dut_commit_helpers.cpp",
                "#include <cstdint>\n\n"
                f"void {helper}(uint32_t *pg, const {index_type} *ids, unsigned n) {{\n"
                "  for (; n >= 4u; n -= 4u, ids += 4u) {\n"
                "    pg[ids[0]]++;\n"
                "    pg[ids[1]]++;\n"
                "    pg[ids[2]]++;\n"
                "    pg[ids[3]]++;\n"
                "  }\n"
                "  for (unsigned i = 0; i < n; i++) pg[ids[i]]++;\n"
                "}\n"))
        compact = _chunk_commit_switch(cls, body)
        transformed, block_helper = _outline_static_commit_blocks(
            header, cls, compact if compact else body)
        if block_helper is not None:
            parts.append(("dut_commit_blocks.cpp", block_helper))
            if compact:
                compact = transformed
            else:
                body = transformed
        if compact:
            # Bounded switches use normal -O2 without optimizing one giant CFG.
            try:
                commit_parts = int(os.environ.get("FLASHSIM_COMMIT_PARTS", "1"))
            except ValueError as exc:
                raise ValueError("FLASHSIM_COMMIT_PARTS must be an integer from 1 to 64") from exc
            if not 1 <= commit_parts <= 64:
                raise ValueError("FLASHSIM_COMMIT_PARTS must be an integer from 1 to 64")
            parts.extend(_partition_commit_chunks(cls, compact, commit_parts))
        else:
            parts.append((f"dut_{name.lstrip('_')}.cpp", body))
    return header, parts


_EAGER_CALL_RE = re.compile(r"^(\s*)if \(_eg\d+ != _pg\[\d+\]\) _eager\d+\(\);$")


def _drop_dominated_eager_calls(body: list[str]) -> list[str]:
    """Drop repeated demands dominated by an unconditional top-level call.

    Use only within one next-state tree with stable generation pages.
    An earlier conditional call cannot justify deleting a later demand.
    """
    out: list[str] = []
    seen: set[str] = set()
    for line in body:
        m = _EAGER_CALL_RE.match(line)
        if m:
            call = line.strip()
            if call in seen:
                continue
            if len(m.group(1)) == 4:
                seen.add(call)
        out.append(line)
    return out


def _emit_cone_temp(
    tmp: str,
    assigns: dict[str, Expr],
    sigs: dict[str, Signal],
    cached: set[str],
    lines: _LineSink,
    scratch: list[int],
) -> None:
    tw = sigs[tmp].width if tmp in sigs else 32
    td = sigs[tmp].depth if tmp in sigs else 0
    if td:
        lines.append(f"    {_storage_decl(tmp, tw, td, init=False)}")
        _emit_array_assign(tmp, assigns[tmp], cached, sigs, lines, 4)
    elif is_wide(tw):
        lines.append(f"    {_storage_decl(tmp, tw, init=False)}")
        _emit_wide_assign(tmp, assigns[tmp], cached, sigs, lines, 4, scratch)
    elif _needs_limb_emit(assigns[tmp], sigs):
        tmask = mask_expr(tw)
        lines.append(f"    {c_type(tw)} {tmp};")
        _emit_assign(tmp, assigns[tmp], cached, sigs, lines, 4, tmask, scratch)
    else:
        tmask = mask_expr(tw)
        rhs = emit_expr(assigns[tmp], sigs)
        if tmask:
            lines.append(f"    {c_type(tw)} {tmp} = ({rhs}) & {tmask};")
        else:
            lines.append(f"    {c_type(tw)} {tmp} = {rhs};")


def _emit_cached_value(
    name: str,
    assigns: dict[str, Expr],
    sigs: dict[str, Signal],
    cached: set[str],
    lines: _LineSink,
    scratch: list[int],
) -> None:
    expr = assigns[name]
    width = sigs[name].width if name in sigs else 32
    depth = sigs[name].depth if name in sigs else 0
    if depth:
        _emit_array_assign(name, expr, cached, sigs, lines, 4)
    elif is_wide(width):
        _emit_wide_assign(name, expr, cached, sigs, lines, 4, scratch)
    else:
        _emit_assign(name, expr, cached, sigs, lines, 4, mask_expr(width), scratch)


def _emit_eager_region(
    r: int,
    order: list[str],
    part: int,
    assigns: dict[str, Expr],
    sigs: dict[str, Signal],
    stop: set[str],
    cached: set[str],
    cdeps: dict[str, list[str]],
    lines: _LineSink,
) -> list[str]:
    """`_eager{r}()`: every wire of region r in dependency order.

    Foreign deps go first: the region closure guarantees none of them reads
    the region. Chunked so no single function is too large for clang -O2; an
    uncached temp shared across a chunk boundary is recomputed in the later
    chunk.
    """
    global _EAGER_DONE
    region = set(order)
    foreign = sorted({d for w in order for d in cdeps.get(w, ()) if d not in region})
    lines.append(f"  __attribute__((noinline)) void _eager{r}() {{")
    demanded: set[str] = set()
    for dep in foreign:
        call = _eval_invoke(dep, 4)
        if call not in demanded:
            demanded.add(call)
            lines.append(call)
    dp = _PASS_PAGE[r]
    ready_body = [
        f"    _eg{r} = _pg[{part}];",
        f"    if (_ed{r} == _pg[{dp}] && !_up{r}) return;",
        f"    _ed{r} = _pg[{dp}];",
        f"    _up{r} = 0;",
    ]
    nchunks = (len(order) + _EAGER_CHUNK - 1) // _EAGER_CHUNK
    for k in range(nchunks):
        ready_body.append(f"    _eager{r}_{k}();")
    lines.extend(ready_body)
    lines.append("  }")
    lines.append("")
    _EAGER_DONE = region | set(foreign)
    for k in range(nchunks):
        lines.append(f"  __attribute__((noinline)) void _eager{r}_{k}() {{")
        scratch = [0]
        done: set[str] = set()
        for name in order[k * _EAGER_CHUNK : (k + 1) * _EAGER_CHUNK]:
            for tmp in internal_cone(name, assigns, cached, stop):
                if tmp not in done:
                    done.add(tmp)
                    _emit_cone_temp(tmp, assigns, sigs, cached, lines, scratch)
            holds = _REGION_HOLDS.get(name)
            ups = _PASS_CONSUMERS.get(name, ())
            sig = sigs.get(name)
            scalar = sig is not None and not sig.depth and not is_wide(sig.width)
            track = bool(holds) or (bool(ups) and scalar)
            if track:
                lines.append(f"    const auto {name}__o = {name};")
            _emit_cached_value(name, assigns, sigs, cached, lines, scratch)
            if track:
                lines.append(f"    if ({name} != {name}__o) {{")
                if holds:
                    _emit_bump_sig((), tuple(holds), lines, 6)
                for q in ups:
                    lines.append(f"      _up{q} = 1;")
                _emit_pass_wake([q for q in ups if q in _PASS_BIT], lines, 6)
                lines.append("    }")
            elif ups:
                for q in ups:
                    lines.append(f"    _up{q} = 1;")
                _emit_pass_wake([q for q in ups if q in _PASS_BIT], lines, 4)
        lines.append("  }")
        lines.append("")
    _EAGER_DONE = set()
    return ready_body


def _emit_eval_method(
    name: str,
    assigns: dict[str, Expr],
    sigs: dict[str, Signal],
    stop: set[str],
    cached: set[str],
    lines: _LineSink,
    part: int,
) -> None:
    expr = assigns[name]
    width = sigs[name].width if name in sigs else 32
    depth = sigs[name].depth if name in sigs else 0
    mask = None if depth else mask_expr(width)
    scratch = [0]
    # Always inline hot L2 leaf evals to eliminate call overhead
    always_inline = (
        "l2_slices_" in name
        and part is not None
        and not depth
        and not is_wide(width)
        and len(cached_deps(name, assigns, cached, stop)) == 0
    )
    inline_attr = "[[gnu::always_inline]] " if always_inline else ""
    lines.append(f"  {inline_attr}void eval_{name}() {{")
    lines.append(f"    if ({name}__ok == _pg[{part}]) return;")
    for dep in cached_deps(name, assigns, cached, stop):
        lines.append(f"    eval_{dep}();")
    for tmp in internal_cone(name, assigns, cached, stop):
        tw = sigs[tmp].width if tmp in sigs else 32
        td = sigs[tmp].depth if tmp in sigs else 0
        if td:
            lines.append(f"    {_storage_decl(tmp, tw, td, init=False)}")
            _emit_array_assign(tmp, assigns[tmp], cached, sigs, lines, 4)
        elif is_wide(tw):
            lines.append(f"    {_storage_decl(tmp, tw, init=False)}")
            _emit_wide_assign(tmp, assigns[tmp], cached, sigs, lines, 4, scratch)
        elif _needs_limb_emit(assigns[tmp], sigs):
            tmask = mask_expr(tw)
            lines.append(f"    {c_type(tw)} {tmp};")
            _emit_assign(tmp, assigns[tmp], cached, sigs, lines, 4, tmask, scratch)
        else:
            tmask = mask_expr(tw)
            rhs = emit_expr(assigns[tmp], sigs)
            if tmask:
                lines.append(f"    {c_type(tw)} {tmp} = ({rhs}) & {tmask};")
            else:
                lines.append(f"    {c_type(tw)} {tmp} = {rhs};")
    if depth:
        _emit_array_assign(name, expr, cached, sigs, lines, 4)
    elif is_wide(width):
        _emit_wide_assign(name, expr, cached, sigs, lines, 4, scratch)
    else:
        _emit_assign(name, expr, cached, sigs, lines, 4, mask, scratch)
    lines.append(f"    {name}__ok = _pg[{part}];")
    lines.append("  }")
    lines.append("")


def _emit_assign(
    dest: str,
    expr: Expr,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    mask: str | None,
    scratch: list[int] | None = None,
) -> None:
    sp = " " * indent
    if scratch is None:
        scratch = [0]
    if isinstance(expr, (ArrayInject, ArrayZeros, ArrayConst)) or (
        isinstance(expr, Id) and _is_array(sigs, expr.name)
    ):
        _emit_array_assign(dest, expr, cached, sigs, lines, indent)
        return
    if _expr_width(expr, sigs) > 128:
        _emit_wide_assign(dest, expr, cached, sigs, lines, indent, scratch)
        return
    if isinstance(expr, Ternary):
        def arm(d: str, e: Expr, ind: int) -> None:
            _emit_assign(d, e, cached, sigs, lines, ind, mask, scratch)

        _emit_ternary_priority(
            dest, expr, cached, sigs, lines, indent, scratch, arm
        )
        return
    if _needs_limb_emit(expr, sigs):
        _emit_narrow_from_wide(
            dest, expr, _expr_width(expr, sigs), cached, sigs, lines, indent, scratch
        )
        if mask:
            lines.append(f"{sp}{dest} &= {mask};")
        return
    _emit_demand(expr, cached, lines, indent)
    rhs = emit_expr(expr, sigs)
    if mask:
        lines.append(f"{sp}{dest} = ({rhs}) & {mask};")
    else:
        lines.append(f"{sp}{dest} = {rhs};")


def _ternary_nesting(expr: Expr) -> int:
    n = 0
    while isinstance(expr, Ternary):
        n += 1
        expr = expr.b
    return n


def _needs_limb_emit(expr: Expr, sigs: dict[str, Signal], *, known_narrow: bool = False) -> bool:
    """True when emit_expr would apply C operators to limb arrays or deep muxes."""
    if isinstance(expr, Const):
        return False
    if isinstance(expr, Id):
        return False
    if isinstance(expr, Extract):
        if isinstance(expr.a, Id) and expr.a.name in sigs and is_wide(sigs[expr.a.name].width):
            return False
        return _expr_width(expr.a, sigs) >= 128 or _needs_limb_emit(expr.a, sigs, known_narrow=True)
    if isinstance(expr, Concat):
        if not known_narrow and sum(_expr_width(part, sigs) for part in expr.parts) >= 128:
            return True
        return any(_needs_limb_emit(part, sigs, known_narrow=True) for part in expr.parts)
    if isinstance(expr, UnaryOp):
        return ((not known_narrow and _expr_width(expr.a, sigs) >= 128)
                or _needs_limb_emit(expr.a, sigs, known_narrow=True))
    if isinstance(expr, BinOp):
        # Comparisons and shifts can have operands wider than their result.
        operands_narrow = known_narrow and expr.op not in CMP_OPS and expr.op not in {'<<', '>>'}
        if not operands_narrow and (_expr_width(expr.a, sigs) >= 128 or _expr_width(expr.b, sigs) >= 128):
            return True
        return (_needs_limb_emit(expr.a, sigs, known_narrow=True)
                or _needs_limb_emit(expr.b, sigs, known_narrow=True))
    if isinstance(expr, Ternary):
        if _ternary_nesting(expr) > 8:
            return True
        return (
            _needs_limb_emit(expr.cond, sigs)
            or _needs_limb_emit(expr.a, sigs, known_narrow=known_narrow)
            or _needs_limb_emit(expr.b, sigs)
        )
    if isinstance(expr, ArrayGet):
        return _needs_limb_emit(expr.arr, sigs) or _needs_limb_emit(expr.index, sigs)
    if isinstance(expr, MemRead):
        return expr.mem in sigs and is_wide(sigs[expr.mem].width)
    return False


def _cond_code(
    expr: Expr,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int] | None = None,
) -> str:
    """C expression for a 1-bit condition. Wide compares become temps."""
    if scratch is None:
        scratch = [0]
    if _needs_limb_emit(expr, sigs) or is_wide(_expr_width(expr, sigs)):
        name = f"__c{scratch[0]}"
        scratch[0] += 1
        sp = " " * indent
        lines.append(f"{sp}uint8_t {name};")
        _emit_assign(name, expr, cached, sigs, lines, indent, None, scratch)
        return name
    return emit_expr(expr, sigs)


def _load_bits(src: str, low: int, width: int) -> str:
    if width <= 64:
        return f"fs_getbits({src}, {low}u, {width}u)"
    lo = f"fs_getbits({src}, {low}u, 64u)"
    hi = f"fs_getbits({src}, {low + 64}u, {width - 64}u)"
    return f"(((unsigned __int128)({hi}) << 64) | (unsigned __int128)({lo}))"


def _bind_narrow(
    expr: Expr,
    width: int,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int],
) -> str:
    if isinstance(expr, Const) and not is_wide(expr.width):
        return _emit_const(expr.value, min(width, 128))
    if isinstance(expr, Id) and expr.name in sigs and not is_wide(sigs[expr.name].width):
        _emit_demand(expr, cached, lines, indent)
        return expr.name
    if not _needs_limb_emit(expr, sigs) and not is_wide(width):
        _emit_demand(expr, cached, lines, indent)
        return f"({emit_expr(expr, sigs)})"
    tmp = f"__ns{scratch[0]}"
    scratch[0] += 1
    lines.append(f"{' ' * indent}{c_type(width)} {tmp};")
    _emit_narrow_from_wide(tmp, expr, width, cached, sigs, lines, indent, scratch)
    return tmp


def _emit_narrow_from_wide(
    dest: str,
    expr: Expr,
    dest_w: int,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int],
) -> None:
    sp = " " * indent
    ty = c_type(dest_w)
    if isinstance(expr, Ternary):
        def arm(d: str, e: Expr, ind: int) -> None:
            _emit_narrow_from_wide(d, e, dest_w, cached, sigs, lines, ind, scratch)

        _emit_ternary_priority(
            dest, expr, cached, sigs, lines, indent, scratch, arm
        )
        return
    if isinstance(expr, Extract):
        aw = _expr_width(expr.a, sigs)
        if is_wide(aw):
            src = _materialize_limbs(expr.a, aw, cached, sigs, lines, indent, scratch)
            lines.append(f"{sp}{dest} = ({ty}){_load_bits(src, expr.low, expr.width)};")
            return
        src = _bind_narrow(expr.a, aw, cached, sigs, lines, indent, scratch)
        shifted = _shift_call(">>", src, f"{expr.low}u", aw)
        lines.append(f"{sp}{dest} = ({ty}){_slice_value(shifted, expr.width)};")
        return
    if isinstance(expr, BinOp) and expr.op in {"<<", ">>"}:
        aw = _expr_width(expr.a, sigs)
        if is_wide(aw):
            src = _materialize_limbs(expr.a, aw, cached, sigs, lines, indent, scratch)
            amt = _emit_shift_amt(expr.b, cached, sigs, lines, indent, scratch)
            tmp = _wtmp(lines, indent, limb_count(aw), scratch)
            fn = "fs_shl_limbs" if expr.op == "<<" else "fs_shr_limbs"
            lines.append(f"{sp}{fn}({tmp}, {src}, {limb_count(aw)}u, {amt});")
            lines.append(f"{sp}{dest} = ({ty}){_load_bits(tmp, 0, dest_w)};")
            return
        src = _bind_narrow(expr.a, aw, cached, sigs, lines, indent, scratch)
        amt = _emit_shift_amt(expr.b, cached, sigs, lines, indent, scratch)
        lines.append(f"{sp}{dest} = ({ty}){_shift_call(expr.op, src, amt, aw)};")
        return
    if isinstance(expr, BinOp) and expr.op in CMP_OPS:
        aw = _expr_width(expr.a, sigs)
        bw = _expr_width(expr.b, sigs)
        if is_wide(aw) or is_wide(bw):
            if expr.op.startswith("s"):
                raise TypeError(f"signed compare of width {max(aw, bw)}")
            n = max(limb_count(aw), limb_count(bw))
            left = _materialize_limbs(expr.a, n * 64, cached, sigs, lines, indent, scratch)
            right = _materialize_limbs(expr.b, n * 64, cached, sigs, lines, indent, scratch)
            cop = {"==": "==", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}[expr.op]
            lines.append(
                f"{sp}{dest} = ({ty})(fs_ucmp_limbs({left}, {right}, {n}u) {cop} 0);"
            )
            return
        left = _bind_narrow(expr.a, aw, cached, sigs, lines, indent, scratch)
        right = _bind_narrow(expr.b, bw, cached, sigs, lines, indent, scratch)
        if expr.op.startswith("s"):
            op = {"s<": "<", "s<=": "<=", "s>": ">", "s>=": ">="}[expr.op]
            left = _signed_cast(left, aw)
            right = _signed_cast(right, bw)
            lines.append(f"{sp}{dest} = ({ty})({left} {op} {right});")
            return
        lines.append(f"{sp}{dest} = ({ty})({left} {expr.op} {right});")
        return
    if isinstance(expr, BinOp):
        aw = _expr_width(expr.a, sigs)
        bw = _expr_width(expr.b, sigs)
        if is_wide(aw) or is_wide(bw):
            src = _materialize_limbs(expr, max(aw, bw), cached, sigs, lines, indent, scratch)
            lines.append(f"{sp}{dest} = ({ty}){_load_bits(src, 0, dest_w)};")
            return
        left = _bind_narrow(expr.a, aw, cached, sigs, lines, indent, scratch)
        right = _bind_narrow(expr.b, bw, cached, sigs, lines, indent, scratch)
        if expr.op in {"s/", "s%"}:
            op = {"s/": "/", "s%": "%"}[expr.op]
            left = _signed_cast(left, aw)
            right = _signed_cast(right, bw)
            lines.append(f"{sp}{dest} = ({ty})({left} {op} {right});")
            return
        lines.append(f"{sp}{dest} = ({ty})({left} {expr.op} {right});")
        return
    if isinstance(expr, Concat):
        total = _expr_width(expr, sigs)
        if is_wide(total):
            src = _materialize_limbs(expr, total, cached, sigs, lines, indent, scratch)
            lines.append(f"{sp}{dest} = ({ty}){_load_bits(src, 0, dest_w)};")
            return
        bit = 0
        first = True
        for part in reversed(expr.parts):
            pw = _expr_width(part, sigs)
            val = _bind_narrow(part, pw, cached, sigs, lines, indent, scratch)
            mask = mask_expr(pw)
            piece = f"(({val}) & {mask})" if mask else f"({val})"
            term = f"((({ty}){piece}) << {bit})"
            if first:
                lines.append(f"{sp}{dest} = {term};")
                first = False
            else:
                lines.append(f"{sp}{dest} |= {term};")
            bit += pw
        if first:
            lines.append(f"{sp}{dest} = 0;")
        return
    if isinstance(expr, UnaryOp):
        aw = _expr_width(expr.a, sigs)
        if is_wide(aw):
            src = _materialize_limbs(expr, aw, cached, sigs, lines, indent, scratch)
            lines.append(f"{sp}{dest} = ({ty}){_load_bits(src, 0, dest_w)};")
            return
        inner = _bind_narrow(expr.a, aw, cached, sigs, lines, indent, scratch)
        if expr.op in {"~", "!"} and dest_w == 1:
            lines.append(f"{sp}{dest} = ({ty})(!{inner});")
            return
        mask = mask_expr(dest_w)
        code = f"({expr.op}{inner})"
        lines.append(
            f"{sp}{dest} = ({ty})({code} & {mask});" if mask else f"{sp}{dest} = ({ty}){code};"
        )
        return
    if isinstance(expr, Id) and is_wide(_expr_width(expr, sigs)):
        _emit_demand(expr, cached, lines, indent)
        lines.append(f"{sp}{dest} = ({ty}){_load_bits(expr.name, 0, dest_w)};")
        return
    if isinstance(expr, Const):
        lines.append(f"{sp}{dest} = {_emit_const(expr.value, dest_w)};")
        return
    if isinstance(expr, MemRead) and is_wide(_expr_width(expr, sigs)):
        src = _materialize_limbs(expr, _expr_width(expr, sigs), cached, sigs, lines, indent, scratch)
        lines.append(f"{sp}{dest} = ({ty}){_load_bits(src, 0, dest_w)};")
        return
    _emit_demand(expr, cached, lines, indent)
    lines.append(f"{sp}{dest} = {emit_expr(expr, sigs)};")


def _wtmp(lines: _LineSink, indent: int, nlimbs: int, scratch: list[int]) -> str:
    i = scratch[0]
    scratch[0] += 1
    name = f"__wl{i}"
    lines.append(f"{' ' * indent}uint64_t {name}[{nlimbs}];")
    return name


def _try_fold_shift_amt(expr: Expr, sigs: dict[str, Signal]) -> str | None:
    if isinstance(expr, Const):
        return f"{expr.value}u"
    if isinstance(expr, Id):
        w = sigs[expr.name].width if expr.name in sigs else 32
        if w <= 32:
            return f"(unsigned)({expr.name})"
        return None
    if not isinstance(expr, Concat):
        return None
    bit = 0
    terms: list[str] = []
    for part in reversed(expr.parts):
        pw = _expr_width(part, sigs)
        if isinstance(part, Const):
            if part.value and bit < 32:
                terms.append(f"({part.value}u << {bit})")
        elif isinstance(part, Id) and pw <= 32:
            terms.append(f"((unsigned)({part.name}) << {bit})")
        else:
            return None
        bit += pw
        if bit >= 32:
            break
    return "(" + " | ".join(terms) + ")" if terms else "0u"


def _emit_shift_amt(
    expr: Expr,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int],
) -> str:
    folded = _try_fold_shift_amt(expr, sigs)
    if folded is not None:
        _emit_demand(expr, cached, lines, indent)
        return folded
    w = _expr_width(expr, sigs)
    if not is_wide(w):
        _emit_demand(expr, cached, lines, indent)
        return f"(unsigned)({emit_expr(expr, sigs)})"
    tmp = _wtmp(lines, indent, limb_count(w), scratch)
    _emit_wide_assign(tmp, expr, cached, sigs, lines, indent, scratch)
    return f"(unsigned)fs_getbits({tmp}, 0u, 32u)"


def _emit_setbits_scalar(
    dest: str,
    offset: int,
    width: int,
    src_c: str,
    lines: _LineSink,
    indent: int,
    scratch: list[int],
) -> None:
    """Write a ≤128-bit C integer into a limb array. 65–128 bits need two stores."""
    sp = " " * indent
    if width <= 64:
        lines.append(
            f"{sp}fs_setbits({dest}, {offset}u, {width}u, (uint64_t)({src_c}));"
        )
        return
    tmp = f"__i{scratch[0]}"
    scratch[0] += 1
    lines.append(f"{sp}unsigned __int128 {tmp} = (unsigned __int128)({src_c});")
    lines.append(f"{sp}fs_setbits({dest}, {offset}u, 64u, (uint64_t){tmp});")
    lines.append(
        f"{sp}fs_setbits({dest}, {offset + 64}u, {width - 64}u, "
        f"(uint64_t)({tmp} >> 64));"
    )


def _place_bits(
    dest: str,
    offset: int,
    part: Expr,
    width: int,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int],
) -> None:
    sp = " " * indent
    if width <= 0:
        return
    if isinstance(part, Const):
        if part.value == 0:
            return
        val = part.value
        done = 0
        while done < width:
            chunk = min(64, width - done)
            chunk_val = (val >> done) & ((1 << chunk) - 1 if chunk < 64 else (1 << 64) - 1)
            lines.append(
                f"{sp}fs_setbits({dest}, {offset + done}u, {chunk}u, {chunk_val}ull);"
            )
            done += chunk
        return
    if isinstance(part, Id) and not is_wide(_expr_width(part, sigs)):
        _emit_demand(part, cached, lines, indent)
        _emit_setbits_scalar(
            dest, offset, width, emit_expr(part, sigs), lines, indent, scratch
        )
        return
    src = _materialize_limbs(part, width, cached, sigs, lines, indent, scratch)
    lines.append(f"{sp}fs_copy_bits({dest}, {offset}u, {src}, 0u, {width}u);")


def _materialize_limbs(
    expr: Expr,
    width: int,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int],
) -> str:
    actual_width = _expr_width(expr, sigs)
    if (isinstance(expr, Id) and expr.name in sigs and is_wide(actual_width)
            and limb_count(actual_width) >= limb_count(width)):
        _emit_demand(expr, cached, lines, indent)
        return expr.name
    tmp = _wtmp(lines, indent, limb_count(width), scratch)
    if not is_wide(actual_width):
        # A comparison or other scalar expression can be an operand of a
        # wide mask/arithmetic operation. Evaluate it with scalar semantics,
        # then zero extend to the complete operand storage, never C pointers.
        value = _bind_narrow(expr, actual_width, cached, sigs, lines, indent, scratch)
        lines.append(f"{' ' * indent}memset({tmp}, 0, sizeof({tmp}));")
        _emit_setbits_scalar(tmp, 0, min(width, actual_width), value, lines, indent, scratch)
    elif limb_count(actual_width) < limb_count(width):
        # Evaluate memory reads and other smaller wide expressions at their
        # real size before padding; copying sizeof(tmp) could overread them.
        value = _materialize_limbs(expr, actual_width, cached, sigs, lines, indent, scratch)
        lines.append(f"{' ' * indent}memset({tmp}, 0, sizeof({tmp}));")
        lines.append(f"{' ' * indent}fs_copy_bits({tmp}, 0u, {value}, 0u, {actual_width}u);")
    else:
        _emit_wide_assign(tmp, expr, cached, sigs, lines, indent, scratch)
    return tmp


def _emit_wide_assign(
    dest: str,
    expr: Expr,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int] | None = None,
) -> None:
    if scratch is None:
        scratch = [0]
    sp = " " * indent
    width = _expr_width(expr, sigs)
    n = limb_count(width)
    if isinstance(expr, Ternary):
        def arm(d: str, e: Expr, ind: int) -> None:
            _emit_wide_assign(d, e, cached, sigs, lines, ind, scratch)

        _emit_ternary_priority(
            dest, expr, cached, sigs, lines, indent, scratch, arm
        )
        return
    lines.append(f"{sp}memset({dest}, 0, sizeof({dest}));")
    if isinstance(expr, Const):
        if expr.value:
            _place_bits(dest, 0, expr, width, cached, sigs, lines, indent, scratch)
        return
    if isinstance(expr, Id):
        src_w = sigs[expr.name].width if expr.name in sigs else width
        if is_wide(src_w):
            copy_w = min(width, src_w)
            lines.append(f"{sp}fs_copy_bits({dest}, 0u, {expr.name}, 0u, {copy_w}u);")
        else:
            _emit_demand(expr, cached, lines, indent)
            _emit_setbits_scalar(
                dest, 0, min(width, src_w), emit_expr(expr, sigs), lines, indent, scratch
            )
        return
    if isinstance(expr, MemRead):
        _emit_demand(expr, cached, lines, indent)
        depth = sigs[expr.mem].depth
        idx = emit_expr(expr.addr, sigs)
        idx = _bounded_index(idx, depth)
        mem_w = sigs[expr.mem].width
        if is_wide(mem_w):
            lines.append(f"{sp}memcpy({dest}, {expr.mem}[{idx}], sizeof({dest}));")
        else:
            _emit_setbits_scalar(
                dest, 0, mem_w, f"{expr.mem}[{idx}]", lines, indent, scratch
            )
        return
    if isinstance(expr, Concat):
        _emit_demand(expr, cached, lines, indent)
        offset = width
        for part in expr.parts:
            w = _expr_width(part, sigs)
            offset -= w
            _place_bits(dest, offset, part, w, cached, sigs, lines, indent, scratch)
        return
    if isinstance(expr, Extract):
        src_w = _expr_width(expr.a, sigs)
        src = _materialize_limbs(expr.a, src_w, cached, sigs, lines, indent, scratch)
        lines.append(
            f"{sp}fs_copy_bits({dest}, 0u, {src}, {expr.low}u, {expr.width}u);"
        )
        return
    if isinstance(expr, BinOp) and expr.op in {"<<", ">>"}:
        src_w = _expr_width(expr.a, sigs)
        src = _materialize_limbs(expr.a, src_w, cached, sigs, lines, indent, scratch)
        amt = _emit_shift_amt(expr.b, cached, sigs, lines, indent, scratch)
        src_n = limb_count(src_w)
        if src_n == n and dest != src:
            fn = "fs_shl_limbs" if expr.op == "<<" else "fs_shr_limbs"
            lines.append(f"{sp}{fn}({dest}, {src}, {src_n}u, {amt});")
            return
        tmp = _wtmp(lines, indent, src_n, scratch)
        fn = "fs_shl_limbs" if expr.op == "<<" else "fs_shr_limbs"
        lines.append(f"{sp}{fn}({tmp}, {src}, {src_n}u, {amt});")
        lines.append(f"{sp}fs_copy_bits({dest}, 0u, {tmp}, 0u, {width}u);")
        return
    if isinstance(expr, BinOp) and expr.op in {"&", "|", "^", "+", "-", "*"}:
        aw = _expr_width(expr.a, sigs)
        bw = _expr_width(expr.b, sigs)
        operand_width = max(aw, bw, width)
        left = _materialize_limbs(expr.a, operand_width, cached, sigs, lines, indent, scratch)
        right = _materialize_limbs(expr.b, operand_width, cached, sigs, lines, indent, scratch)
        fn = {
            "&": "fs_and_limbs",
            "|": "fs_or_limbs",
            "^": "fs_xor_limbs",
            "+": "fs_add_limbs",
            "-": "fs_sub_limbs",
            "*": "fs_mul_limbs",
        }[expr.op]
        use_n = max(limb_count(aw), limb_count(bw), n)
        if use_n == n:
            lines.append(f"{sp}{fn}({dest}, {left}, {right}, {n}u);")
        else:
            tmp = _wtmp(lines, indent, use_n, scratch)
            lines.append(f"{sp}{fn}({tmp}, {left}, {right}, {use_n}u);")
            lines.append(f"{sp}fs_copy_bits({dest}, 0u, {tmp}, 0u, {width}u);")
        return
    if isinstance(expr, BinOp) and expr.op in {"/", "s/", "%", "s%"}:
        aw = _expr_width(expr.a, sigs)
        bw = _expr_width(expr.b, sigs)
        operand_width = max(aw, bw, width)
        left = _materialize_limbs(expr.a, operand_width, cached, sigs, lines, indent, scratch)
        right = _materialize_limbs(expr.b, operand_width, cached, sigs, lines, indent, scratch)
        use_n = max(limb_count(aw), limb_count(bw), n)
        bit_w = max(aw, bw, width)
        signed = 1 if expr.op.startswith("s") else 0
        want_quot = 1 if expr.op in {"/", "s/"} else 0
        if use_n == n:
            lines.append(
                f"{sp}fs_divrem_limbs({dest}, {left}, {right}, {n}u, {bit_w}u, {signed}, {want_quot});"
            )
        else:
            tmp = _wtmp(lines, indent, use_n, scratch)
            lines.append(
                f"{sp}fs_divrem_limbs({tmp}, {left}, {right}, {use_n}u, {bit_w}u, {signed}, {want_quot});"
            )
            lines.append(f"{sp}fs_copy_bits({dest}, 0u, {tmp}, 0u, {width}u);")
        return
    if isinstance(expr, UnaryOp) and expr.op == "~":
        src_w = _expr_width(expr.a, sigs)
        src = _materialize_limbs(expr.a, src_w, cached, sigs, lines, indent, scratch)
        lines.append(f"{sp}for (unsigned __i = 0; __i < {n}u; __i++) {dest}[__i] = ~{src}[__i];")
        return
    if isinstance(expr, ArrayGet):
        _emit_demand(expr, cached, lines, indent)
        arr = emit_expr(expr.arr, sigs)
        idx = emit_expr(expr.index, sigs)
        depth = _array_depth(expr.arr, sigs)
        idx = _bounded_index(idx, depth)
        elem_w = _expr_width(expr, sigs)
        if is_wide(elem_w):
            lines.append(f"{sp}memcpy({dest}, {arr}[{idx}], sizeof({dest}));")
        else:
            _emit_setbits_scalar(
                dest, 0, elem_w, f"{arr}[{idx}]", lines, indent, scratch
            )
        return
    raise TypeError(f"wide assign {type(expr)} {getattr(expr, 'op', '')}")


def _emit_array_assign(
    dest: str,
    expr: Expr,
    cached: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    scratch: list[int] | None = None,
) -> None:
    if scratch is None:
        scratch = [0]
    sp = " " * indent
    if isinstance(expr, Ternary):
        def arm(d: str, e: Expr, ind: int) -> None:
            _emit_array_assign(d, e, cached, sigs, lines, ind, scratch)

        _emit_ternary_priority(
            dest, expr, cached, sigs, lines, indent, scratch, arm
        )
        return
    if isinstance(expr, ArrayZeros):
        lines.append(f"{sp}memset({dest}, 0, sizeof({dest}));")
        return
    if isinstance(expr, ArrayConst):
        lines.append(f"{sp}memset({dest}, 0, sizeof({dest}));")
        mask = (1 << expr.width) - 1
        for index, raw in enumerate(expr.values):
            value = raw & mask
            if is_wide(expr.width):
                for limb in range(limb_count(expr.width)):
                    word = (value >> (64 * limb)) & ((1 << 64) - 1)
                    if word:
                        lines.append(f"{sp}{dest}[{index}][{limb}] = {word}ull;")
            elif value:
                lines.append(f"{sp}{dest}[{index}] = {_emit_const(value, expr.width)};")
        return
    if isinstance(expr, Id):
        lines.append(f"{sp}memcpy({dest}, {expr.name}, sizeof({dest}));")
        return
    if isinstance(expr, ArrayInject):
        _emit_array_assign(dest, expr.arr, cached, sigs, lines, indent, scratch)
        _emit_demand(expr.index, cached, lines, indent)
        depth = _array_depth(expr, sigs)
        idx = emit_expr(expr.index, sigs)
        idx = _bounded_index(idx, depth)
        val_w = _expr_width(expr.value, sigs)
        if is_wide(val_w):
            # emit_expr keeps a value in unsigned __int128. A slot wider than
            # 128 bits is a limb array, so the source has to be one too.
            val = _materialize_limbs(
                expr.value, val_w, cached, sigs, lines, indent, scratch
            )
            lines.append(f"{sp}memcpy({dest}[{idx}], {val}, sizeof({dest}[{idx}]));")
        else:
            _emit_demand(expr.value, cached, lines, indent)
            val = emit_expr(expr.value, sigs)
            lines.append(f"{sp}{dest}[{idx}] = {val};")
        return
    raise TypeError(f"array assign {type(expr)}")


def _emit_eval_calls(
    names: set[str],
    cached: set[str],
    assigns: dict[str, Expr],
    stop: set[str],
    lines: _LineSink,
    indent: int,
    satisfied_passes: set[int] | None = None,
) -> None:
    seen: set[str] = set()
    ordered: list[str] = []
    passes: dict[int, str] = {}
    stack: list[tuple[str, bool]] = [(name, False) for name in reversed(sorted(names))]
    while stack:
        name, expanded = stack.pop()
        if name not in cached:
            continue
        if expanded:
            ordered.append(name)
            continue
        if name in seen:
            continue
        seen.add(name)
        r = _EAGER_OF.get(name)
        if r is not None:
            # A pass pulls its own upstream; one demand per pass is enough.
            # tick_nba drains these passes before reading any sequence or
            # memory-enable value. A broad page generation may still differ
            # even though its direct inputs and upstream values did not;
            # re-demanding the pass would only refresh that conservative tag.
            if not satisfied_passes or r not in satisfied_passes:
                passes.setdefault(r, name)
            continue
        stack.append((name, True))
        for dep in cached_deps(name, assigns, cached, stop):
            stack.append((dep, False))
    for r, name in sorted(passes.items()):
        lines.append(_eval_invoke(name, indent))
    if not _WIRE_PART:
        for name in ordered:
            lines.append(_eval_invoke(name, indent))
        return
    groups: dict[int, list[str]] = {}
    for name in ordered:
        groups.setdefault(_WIRE_PART[name], []).append(name)
    sp = " " * indent
    for p, group in sorted(groups.items()):
        lines.append(f"{sp}if (_seq_seen[{p}] != _pg[{p}]) {{")
        for name in group:
            lines.append(f"{sp}  eval_{name}();")
        lines.append(f"{sp}  _seq_seen[{p}] = _pg[{p}];")
        lines.append(f"{sp}}}")


def _emit_demand(
    expr: Expr,
    cached: set[str],
    lines: _LineSink,
    indent: int,
    demanded: set[str] | None = None,
) -> None:
    if demanded is None:
        demanded = set()
    seen: set[str] = set()
    for dep in expr_ids(expr):
        if dep in cached and dep not in seen:
            seen.add(dep)
            if dep in demanded:
                continue
            demanded.add(dep)
            lines.append(_eval_invoke(dep, indent))


def _cached_deps_for_expr(
    expr: Expr,
    assigns: dict[str, Expr],
    cached: set[str],
    stop: set[str],
) -> set[str]:
    """Skip-cached wires demanded to evaluate `expr` (including via SSA temps)."""
    out: set[str] = set()
    for dep in expr_ids(expr):
        if dep in cached:
            out.add(dep)
    for tmp in _uncached_needed(expr, assigns, cached, stop):
        for dep in expr_ids(assigns[tmp]):
            if dep in cached:
                out.add(dep)
    return out


def _uncached_needed(
    expr: Expr,
    assigns: dict[str, Expr],
    cached: set[str],
    stop: set[str],
) -> list[str]:
    needed: list[str] = []
    seen: set[str] = set()
    stack: list[tuple[str, bool]] = [(name, False) for name in expr_ids(expr)]
    while stack:
        name, expanded = stack.pop()
        if expanded:
            needed.append(name)
            continue
        if name in seen or name in stop or name in cached or name not in assigns:
            continue
        seen.add(name)
        stack.append((name, True))
        for dep in expr_ids(assigns[name]):
            stack.append((dep, False))
    return needed


def _uncached_names(
    expr: Expr,
    assigns: dict[str, Expr],
    cached: set[str],
    stop: set[str],
) -> set[str]:
    """Collect the same cone as _uncached_needed without ordering bindings."""
    names: set[str] = set()
    pending = list(expr_ids(expr, ordered=False))
    while pending:
        name = pending.pop()
        if name in names or name in cached or name in stop or name not in assigns:
            continue
        names.add(name)
        pending.extend(expr_ids(assigns[name], ordered=False))
    return names


def _emit_compute(
    expr: Expr,
    cached: set[str],
    assigns: dict[str, Expr],
    stop: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    declared: set[str],
    scratch: list[int] | None = None,
    demanded: set[str] | None = None,
    branch_assigned: set[str] | None = None,
) -> None:
    """Eval cached deps and bind uncached cone wires as locals."""
    if scratch is None:
        scratch = [0]
    if demanded is None:
        demanded = set()
    sp = " " * indent
    needed = _uncached_needed(expr, assigns, cached, stop)
    demand: set[str] = set()
    for dep in expr_ids(expr):
        if dep in cached:
            demand.add(dep)
    for tmp in needed:
        for dep in expr_ids(assigns[tmp]):
            if dep in cached:
                demand.add(dep)
    for dep in sorted(demand):
        if dep in demanded:
            continue
        demanded.add(dep)
        lines.append(_eval_invoke(dep, indent))
    for tmp in needed:
        _emit_ssa_binding(
            tmp, cached, assigns, sigs, lines, indent, declared, scratch, branch_assigned
        )


def _emit_reset_epilogue(
    mod: Module,
    cached: set[str],
    assigns: dict[str, Expr],
    stop: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
) -> None:
    """One shared reset check after next-state, GSIM's slow-path reset.

    Hold buckets are not source-ordered, so the constant arm cannot stay in
    the always body on a large design: a later data hold would clobber it.
    """
    if not mod.reset_epilogue:
        return
    _emit_nba_tree(
        mod.reset_epilogue,
        cached,
        assigns,
        stop,
        sigs,
        lines,
        indent=4,
        declared=set(),
        scratch=[0],
    )


def _emit_nba_tree(
    stmts: list[Stmt],
    cached: set[str],
    assigns: dict[str, Expr],
    stop: set[str],
    sigs: dict[str, Signal],
    lines: _LineSink,
    indent: int,
    declared: set[str],
    scratch: list[int] | None = None,
    demanded: set[str] | None = None,
    branch_assigned: set[str] | None = None,
    temp_collector: _UncachedTempCollector | None = None,
) -> None:
    if scratch is None:
        scratch = [0]
    if demanded is None:
        demanded = set()
    if temp_collector is None:
        temp_collector = _UncachedTempCollector(cached, assigns, stop)
    sp = " " * indent
    for stmt in stmts:
        if isinstance(stmt, NbAssign):
            tmp = f"{stmt.lhs}__n"
            _emit_compute(
                stmt.rhs,
                cached,
                assigns,
                stop,
                sigs,
                lines,
                indent,
                declared,
                scratch,
                demanded,
                branch_assigned,
            )
            if _is_array(sigs, stmt.lhs):
                aidx = _ARRAY_INDEX.get(stmt.lhs)
                if aidx is not None:
                    lines.append(f"{sp}_ac[{aidx}] = 1; _ac_any = 1;")
                    if _HOLD_TAKEN:
                        lines.append(f"{sp}{_HOLD_TAKEN}")
                _emit_array_assign(tmp, stmt.rhs, cached, sigs, lines, indent)
            elif is_wide(sigs[stmt.lhs].width):
                _emit_wide_assign(tmp, stmt.rhs, cached, sigs, lines, indent, scratch)
                _mark_write(stmt.lhs, lines, indent)
            elif _needs_limb_emit(stmt.rhs, sigs):
                mask = mask_expr(sigs[stmt.lhs].width)
                _emit_assign(tmp, stmt.rhs, cached, sigs, lines, indent, mask, scratch)
                _mark_write(stmt.lhs, lines, indent)
            else:
                rhs_c = emit_expr(stmt.rhs, sigs)
                mask = mask_expr(sigs[stmt.lhs].width)
                if mask:
                    lines.append(f"{sp}{tmp} = ({rhs_c}) & {mask};")
                else:
                    lines.append(f"{sp}{tmp} = {rhs_c};")
                _mark_write(stmt.lhs, lines, indent)
        elif isinstance(stmt, If):
            switched = _if_index_switch(stmt, sigs)
            if switched is not None:
                idx, idx_arms, idx_default = switched
                _emit_compute(
                    idx,
                    cached,
                    assigns,
                    stop,
                    sigs,
                    lines,
                    indent,
                    declared,
                    scratch,
                    demanded,
                    branch_assigned,
                )
                lines.append(f"{sp}switch ({emit_expr(idx, sigs)}) {{")
                for k, arm_body in idx_arms:
                    lines.append(f"{sp}case {k}u: {{")
                    _emit_nba_tree(
                        arm_body,
                        cached,
                        assigns,
                        stop,
                        sigs,
                        lines,
                        indent + 2,
                        set(declared),
                        scratch,
                        set(demanded),
                        set(),
                        temp_collector,
                    )
                    lines.append(f"{sp}  break;")
                    lines.append(f"{sp}}}")
                lines.append(f"{sp}default: {{")
                if idx_default:
                    _emit_nba_tree(
                        idx_default,
                        cached,
                        assigns,
                        stop,
                        sigs,
                        lines,
                        indent + 2,
                        set(declared),
                        scratch,
                        set(demanded),
                        set(),
                        temp_collector,
                    )
                lines.append(f"{sp}  break;")
                lines.append(f"{sp}}}")
                lines.append(f"{sp}}}")
                continue
            _emit_compute(
                stmt.cond,
                cached,
                assigns,
                stop,
                sigs,
                lines,
                indent,
                declared,
                scratch,
                demanded,
                branch_assigned,
            )
            if_branch_assigned: set[str] = set()
            if stmt.else_body:
                then_t = temp_collector.collect(stmt.then_body)
                else_t = temp_collector.collect(stmt.else_body)
                _emit_branch_hoist(
                    then_t & else_t,
                    cached,
                    assigns,
                    stop,
                    sigs,
                    lines,
                    indent,
                    declared,
                    scratch,
                    demanded,
                    if_branch_assigned,
                )
            lines.append(
                f"{sp}if ({_cond_code(stmt.cond, cached, sigs, lines, indent, scratch)}) {{"
            )
            # Branch-local demanded copies: then/else must not suppress each
            # other's eval calls (only one arm runs).
            _emit_nba_tree(
                stmt.then_body,
                cached,
                assigns,
                stop,
                sigs,
                lines,
                indent + 2,
                set(declared),
                scratch,
                set(demanded),
                if_branch_assigned,
                temp_collector,
            )
            if stmt.else_body:
                lines.append(f"{sp}}} else {{")
                _emit_nba_tree(
                    stmt.else_body,
                    cached,
                    assigns,
                    stop,
                    sigs,
                    lines,
                    indent + 2,
                    set(declared),
                    scratch,
                    set(demanded),
                    if_branch_assigned,
                    temp_collector,
                )
                lines.append(f"{sp}}}")
            else:
                lines.append(f"{sp}}}")
        else:
            raise TypeError(stmt)
