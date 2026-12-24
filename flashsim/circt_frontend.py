from __future__ import annotations

import gc
import hashlib
import heapq
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from io import BytesIO, TextIOWrapper
from multiprocessing import get_context
from pathlib import Path
from typing import BinaryIO

from flashsim.phase_timing import phase

from flashsim.ir import (
    AlwaysFF,
    ArrayConst,
    ArrayGet,
    ArrayInject,
    ArrayZeros,
    Assign,
    BinOp,
    ClockedProcess,
    Concat,
    Const,
    Expr,
    Extract,
    If,
    Id,
    MemRead,
    MemWrite,
    Module,
    NbAssign,
    Signal,
    Stmt,
    Ternary,
    UnaryOp,
    _LEAF_EXPR_TYPES,
    _expr_children,
    _rebuild_expr,
    map_observation,
)
from flashsim.toolchain import find_bin

_PORT = re.compile(
    r"(in|out)\s+%?([A-Za-z_][A-Za-z0-9_.:]*)\s*:\s*"
    r"(!llhd\.ref<i\d+>|!seq\.clock|i\d+)"
)
_MODULE = re.compile(
    r"hw\.module(?:\s+private)?\s+@([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)"
)
_CONST = re.compile(r"%(\S+)\s*=\s*hw\.constant\s+(\S+?)(?:\s*:\s*i(\d+))?\s*$")
_EXTRACT = re.compile(
    r"%(\S+)\s*=\s*comb\.extract\s+%(\S+)\s+from\s+(\d+)\s*:\s*\(i\d+\)\s*->\s*i(\d+)\s*$"
)
_CONCAT = re.compile(r"%(\S+)\s*=\s*comb\.concat\s+(.+?)\s*:\s*(.+)$")
_BIN = re.compile(
    r"%(\S+)\s*=\s*comb\.(add|xor|and|or|sub|mul|divu|divs|modu|mods|shl|shru|shrs)(?:\s+bin)?\s+(.+?)\s*:\s*i(\d+)\s*$"
)
_ICMP = re.compile(
    r"%(\S+)\s*=\s*comb\.icmp\s+([A-Za-z]+)\s+(.+?)\s*:\s*i(\d+)\s*$"
)
_REPLICATE = re.compile(
    r"%(\S+)\s*=\s*comb\.replicate\s+%(\S+)\s*:\s*\(i(\d+)\)\s*->\s*i(\d+)\s*$"
)
_MUX = re.compile(r"%(\S+)\s*=\s*comb\.mux(?:\s+bin)?\s+(.+?)\s*:\s*(.+)$")
_FIRREG = re.compile(
    r"%(\S+)\s*=\s*seq\.firreg\s+%(\S+)\s+clock\s+%(\S+)\s*"
    r"(?:\{[^}]*\}\s*)?:\s*(.+)$"
)
_FIRMEM = re.compile(
    r"%(\S+)\s*=\s*seq\.firmem\s+(\d+)\s*,\s*(\d+)\s*,.*<\s*(\d+)\s*x\s*(\d+)"
)
_READ = re.compile(
    r"%(\S+)\s*=\s*seq\.firmem\.read_port\s+%(\S+)\[%(\S+)\],\s*clock\s+%(\S+)"
)
_WRITE = re.compile(
    r"seq\.firmem\.write_port\s+%(\S+)\[%(\S+)\]\s*=\s*%(\S+),\s*clock\s+%(\S+)(?:\s+enable\s+%(\S+))?"
)
_ARRAY_GET = re.compile(
    r"%(\S+)\s*=\s*hw\.array_get\s+%(\S+)\[%(\S+)\]\s*:\s*!hw\.array<(\d+)xi(\d+)>"
)
_ARRAY_CREATE = re.compile(
    r"%(\S+)\s*=\s*hw\.array_create\s+(.+?)\s*:\s*i(\d+)\s*$"
)
_ARRAY_INJECT = re.compile(
    r"%(\S+)\s*=\s*hw\.array_inject\s+%(\S+)\[%(\S+)\],\s*%(\S+)\s*:\s*!hw\.array<(\d+)xi(\d+)>"
)
_AGG = re.compile(
    r"%(\S+)\s*=\s*hw\.aggregate_constant\s+\[(.*)\]\s*:\s*!hw\.array<\s*(\d+)\s*x\s*i(\d+)\s*>\s*$"
)
_AGG_ELEMENT = re.compile(r"(true|false|-?(?:0x[0-9A-Fa-f]+|[0-9]+))(?:\s*:\s*i(\d+))?\s*$")
_INSTANCE = re.compile(
    r"(?:((?:%\S+\s*,\s*)*%\S+)\s*=\s*)?hw\.instance\s+\"([^\"]+)\"\s+@"
    r"([A-Za-z_][A-Za-z0-9_]*)\((.*)\)\s*->\s*\((.*)\)"
)
# A module with no results still ends in `hw.output`. Operand-less is legal.
_OUTPUT = re.compile(r"hw\.output(?:\s+(.+))?$")
_CLOCK_CAST = re.compile(r"%(\S+)\s*=\s*seq\.(?:to_clock|from_clock)\s+%(\S+)$")
_SSA = re.compile(r"%([A-Za-z0-9_.:#-]+)")
_SSA_DEFINITION = re.compile(r"^\s*%([A-Za-z0-9_.:-]+)\s*=", re.M)
_ARRAY_TY = re.compile(r"!hw\.array<(\d+)xi(\d+)>")
_INT_TY = re.compile(r"i(\d+)$")
_REF_TY = re.compile(r"!llhd\.ref<(.*)>$")
_TIME = re.compile(r"%(\S+)\s*=\s*llhd\.constant_time\s+<([^>]+)>$")
_SIG = re.compile(r'%(\S+)\s*=\s*llhd\.sig(?:\s+name\s+"[^"]*")?(?:\s+%(\S+))?\s*:\s*(.*)$')
_PROBE = re.compile(r"%(\S+)\s*=\s*llhd\.prb\s+%(\S+)\s*:\s*(.*)$")
_ASSIGN_SIGNAL = re.compile(r"llhd\.assign\s+%(\S+),\s*%(\S+)"
                            r"(?:\s+if\s+%(\S+))?\s*:\s*(.*)$")
_DRIVE = re.compile(r"llhd\.drv\s+%(\S+),\s*%(\S+)\s+after\s+%(\S+)"
                    r"(?:\s+if\s+%(\S+))?\s*:\s*(.*)$")
_FORMAT = re.compile(r'%(\S+)\s*=\s*sim\.fmt\.literal\s+("(?:\\.|[^"\\])*")$')

_BIN_OPS = {
    "add": "+",
    "xor": "^",
    "and": "&",
    "or": "|",
    "sub": "-",
    "mul": "*",
    "divu": "/",
    "divs": "s/",
    "modu": "%",
    "mods": "s%",
    "shl": "<<",
    "shru": ">>",
    "shrs": ">>",
}
_ICMP_OPS = {
    "eq": "==",
    "ceq": "==",
    "weq": "==",
    "ne": "!=",
    "cne": "!=",
    "wne": "!=",
    "ult": "<",
    "ule": "<=",
    "ugt": ">",
    "uge": ">=",
    "slt": "s<",
    "sle": "s<=",
    "sgt": "s>",
    "sge": "s>=",
}


class CirctError(Exception):
    pass


def ssa_name(raw: str) -> str:
    raw = raw.lstrip("%")
    ident = re.sub(r"[^0-9A-Za-z_]", "_", raw)
    if ident[0].isdigit():
        ident = "t" + ident
    if ident in {"true", "false"}:
        return f"c_{ident}"
    return ident


def _const_value(text: str, width: int) -> int:
    if text == "true":
        return 1
    if text == "false":
        return 0
    value = int(text, 0)
    return value & ((1 << width) - 1)


def _parse_type(text: str) -> tuple[int, int]:
    text = text.strip()
    if m := _REF_TY.fullmatch(text):
        text = m.group(1)
    if text == "!seq.clock":
        return 1, 0
    if m := _INT_TY.match(text):
        return int(m.group(1)), 0
    if m := _ARRAY_TY.search(text):
        return int(m.group(2)), int(m.group(1))
    raise CirctError(f"unsupported type {text}")


def _replicate_expr(src: Id, in_w: int, out_w: int) -> Expr:
    if in_w < 1 or out_w < 1 or out_w % in_w != 0:
        raise CirctError(f"unsupported replicate {in_w} -> {out_w}")
    if in_w == 1:
        return Ternary(src, Const((1 << out_w) - 1, out_w), Const(0, out_w))
    copies = out_w // in_w
    return Concat(tuple(src for _ in range(copies)))


class _ParsedMod:
    def __init__(self, name: str, private: bool, ports_src: str, body: str):
        self.name = name
        self.private = private
        self.ports_src = ports_src
        self.body = body
        self.empty_calls: frozenset[str] = frozenset()


def _brace_delta(line: str) -> int:
    without_strings = re.sub(r'"(?:\\.|[^"\\])*"', "", line)
    return without_strings.count("{") - without_strings.count("}")


def _split_modules(src: str) -> list[_ParsedMod]:
    mods: list[_ParsedMod] = []
    coroutines: set[str] = set()
    empty_calls: set[str] = set()
    lines = src.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if re.match(r"^\s*hw\.module\b", line):
            header = line.strip()
            private = "private" in header.split("@", 1)[0]
            m = _MODULE.search(header)
            if not m:
                raise CirctError(f"bad hw.module header: {header}")
            depth = _brace_delta(line)
            body_lines: list[str] = []
            i += 1
            while i < len(lines) and depth > 0:
                cur = lines[i]
                depth += _brace_delta(cur)
                if depth > 0:
                    body_lines.append(cur)
                i += 1
            mods.append(_ParsedMod(m.group(1), private, m.group(2), "\n".join(body_lines)))
            continue
        # Non-formal builds sometimes replace an assertion with a call
        # to a Verilog task with an empty body. Require the definition,
        # not a particular task name, before eliding such a call.
        if line.lstrip().startswith("llhd.coroutine "):
            match = re.match(r"\s*llhd\.coroutine\s+(?:private\s+)?@([\w.$-]+)\(", line)
            if match:
                name = match[1]
                if name in coroutines:
                    raise CirctError("duplicate LLHD coroutine " + name)
                coroutines.add(name)
                if (line.strip() == f"llhd.coroutine private @{name}() {{"
                        and i + 2 < len(lines) and lines[i+1].strip() == "llhd.return"
                        and lines[i+2].strip() == "}"):
                    empty_calls.add(f"llhd.call_coroutine @{name}() : () -> ()")
        i += 1
    if empty_calls:
        calls = frozenset(empty_calls)
        for mod in mods:
            mod.empty_calls = calls
    return mods


def parse_hw_mlir(src: str | Path, top: str | None = None, *, preflatten_wires: bool = False) -> Module:
    """Lower CIRCT text or a cached MLIR file."""
    try:
        jobs = int(os.environ.get("FLASHSIM_MODULE_JOBS", "1"))
    except ValueError as exc:
        raise ValueError("FLASHSIM_MODULE_JOBS must be a positive integer") from exc
    if jobs < 1:
        raise ValueError("FLASHSIM_MODULE_JOBS must be a positive integer")
    with phase('parse.split_modules'):
        if isinstance(src, Path):
            src = src.read_text()
        src = re.sub(r"\{sv\.[^}]*\}", "", src)
        parsed = _split_modules(src)
    del src
    if not parsed:
        raise CirctError("no hw.module found in CIRCT output")
    default_top = next((m.name for m in reversed(parsed) if not m.private), parsed[-1].name)
    if preflatten_wires or jobs > 1:
        with phase('parse.prepare_modules'):
            by_name = _prepare_reachable_modules(
                parsed, top, default_top, preflatten_wires, min(jobs, len(parsed)),
            )
    else:
        with phase('parse.lower_modules'):
            by_name = {}
            parsed.reverse()
            while parsed:
                raw = parsed.pop()
                by_name[raw.name] = _lower_module(raw)
            del raw
    chosen = by_name[top] if top and top in by_name else by_name[default_top]
    remaining, reachable = _reachable_instances(chosen, by_name)
    # Unreachable modules cannot contribute to this top. Releasing their IR and
    # completed children reduces the peak cost of flattening large hierarchies.
    lib = {name: by_name[name] for name in reachable}
    del by_name
    with phase('parse.flatten'):
        return _flatten(chosen, lib, remaining)


def _prepare_module(raw: _ParsedMod, compact: bool) -> Module:
    mod = _lower_module(raw)
    if compact:
        from flashsim.preflatten import compact_module_wires
        mod = compact_module_wires(mod)
    return mod


def _initialize_module_worker(collect_cycles: bool, recursion_limit: int) -> None:
    if not collect_cycles:
        gc.disable()
    sys.setrecursionlimit(recursion_limit)
    # Parent timing covers the pool. Nested records from independent workers
    # would interleave on stderr and break the parser's phase hierarchy.
    os.environ.pop("FLASHSIM_PHASE_TIMINGS", None)


def _prepare_reachable_modules(
    parsed: list[_ParsedMod], top: str | None, default_top: str, compact: bool, jobs: int,
) -> dict[str, Module]:
    unvisited: dict[str, _ParsedMod] = {}
    shadowed: list[_ParsedMod] = []
    for raw in parsed:
        previous = unvisited.get(raw.name)
        if previous is not None:
            shadowed.append(previous)
        unvisited[raw.name] = raw
    parsed.clear()
    del raw, previous

    ready: list[tuple[int, str, _ParsedMod]] = []
    lib: dict[str, Module] = {}

    def enqueue(name: str) -> None:
        raw = unvisited.pop(name, None)
        if raw is not None:
            heapq.heappush(ready, (-len(raw.body), name, raw))

    def accept(mod: Module) -> None:
        lib[mod.name] = mod
        for _, _, callee, _ in getattr(mod, "instances", []):
            enqueue(callee)

    enqueue(top if top is not None and top in unvisited else default_top)
    # The top reveals the first independent modules. Keeping only compacted
    # results avoids accumulating the entire uncompressed library in memory.
    while ready and (jobs == 1 or len(ready) == 1):
        accept(_prepare_module(heapq.heappop(ready)[2], compact))
    if ready:
        pending: dict[Future[Module], _ParsedMod] = {}
        # The parent also lowers modules. Give it the largest available input
        # to reduce transfers and bound queued child results to one per process.
        with ProcessPoolExecutor(
            max_workers=jobs - 1, mp_context=get_context("spawn"),
            initializer=_initialize_module_worker,
            initargs=(gc.isenabled(), max(sys.getrecursionlimit(), 10000)),
        ) as pool:
            while ready or pending:
                completed = {future for future in pending if future.done()}
                if not ready and not completed:
                    completed = wait(pending, return_when=FIRST_COMPLETED).done
                while completed:
                    future = completed.pop()
                    raw = pending.pop(future)
                    try:
                        mod = future.result()
                    except RecursionError:
                        # Pickle has a depth limit even when the iterative
                        # compiler passes can handle the expression locally.
                        mod = _prepare_module(raw, compact)
                    accept(mod)
                    del future, raw, mod
                if ready:
                    raw = heapq.heappop(ready)[2]
                    while ready and len(pending) < jobs - 1:
                        child = heapq.heappop(ready)[2]
                        pending[pool.submit(_prepare_module, child, compact)] = child
                        del child
                    accept(_prepare_module(raw, compact))
                    del raw

    # Still validate all input modules, including definitions outside this
    # top. Their IR can be discarded immediately.
    while unvisited:
        _lower_module(unvisited.popitem()[1])
    while shadowed:
        _lower_module(shadowed.pop())
    return lib


def _disambiguate_output_values(body: str, signals: dict[str, Signal]) -> str:
    # A result's SSA name can equal the name of an output port (for example a
    # registered SRAM read). Keep the output port and internal value distinct.
    outputs = {name for name, signal in signals.items() if signal.kind == "output"}
    if not outputs:
        return body
    collisions: dict[str, str] = {}
    for match in _SSA_DEFINITION.finditer(body):
        name = match[1]
        ident = ssa_name(name)
        if ident in outputs:
            collisions[name] = ident
    if not collisions:
        return body

    # Only generated names based on a colliding port can block a rename.
    # Check that prefix before keeping any of the module's other SSA names.
    generated_suffix = "__flashsim_value"
    prefixes = {ident + generated_suffix for ident in collisions.values()}
    used = set(signals)
    for match in _SSA.finditer(body):
        name = match[1]
        if "flashsim" in name:
            ident = ssa_name(name)
            if ident.rstrip("_") in prefixes:
                used.add(ident)
    rename: dict[str, str] = {}
    for name, ident in sorted(collisions.items()):
        candidate = ident + generated_suffix
        while candidate in used:
            candidate += "_"
        used.add(candidate)
        rename[name] = candidate
    return _SSA.sub(lambda match: "%" + rename.get(match[1], match[1]), body)


def _lower_module(raw: _ParsedMod) -> Module:
    signals: dict[str, Signal] = {}
    ports: list[str] = []
    for direction, port, type_src in _PORT.findall(raw.ports_src):
        port = ssa_name(port)
        width, depth = _parse_type(type_src)
        kind = "input" if direction == "in" else "output"
        if port in signals:
            raise CirctError("colliding normalized port name " + port)
        signals[port] = Signal(port, width, kind, depth)
        ports.append(port)

    body_text = _disambiguate_output_values(raw.body, signals)
    value_refs: dict[str, Id] = {}

    def _ref(token: str) -> Id:
        node = value_refs.get(token)
        if node is None:
            value_refs[token] = node = Id(ssa_name(token))
        return node

    assigns: list[Assign] = []
    body: list[Stmt] = []
    mem_writes: list[MemWrite] = []
    instances: list[tuple[str, str, dict[str, str], str]] = []
    clock = next(
        (
            n
            for n in ("clk", "clock", "io_s_axi_aclk", "aclk")
            if n in signals and signals[n].kind == "input"
        ),
        "clk",
    )
    output_srcs: list[Id] = []
    saw_output = False
    processes = []
    combinational = []
    ordinary_lines = []
    lines = iter(body_text.splitlines())
    for raw_line in lines:
        is_process = bool(re.search(r"(?:^|=\s*)llhd\.process\b", raw_line.strip()))
        is_comb = bool(re.search(r"(?:^|=\s*)llhd\.combinational\b", raw_line.strip()))
        if not (is_process or is_comb):
            ordinary_lines.append(raw_line)
            continue
        process = [raw_line.strip()]
        depth = _brace_delta(raw_line)
        if depth != 1:
            raise CirctError("unsupported LLHD process header: " + raw_line)
        for process_line in lines:
            process.append(process_line.strip())
            depth += _brace_delta(process_line)
            if depth == 0:
                break
        if depth:
            raise CirctError("unterminated LLHD process")
        (processes if is_process else combinational).append(process)
    formats = {}
    times = {}
    references = set()
    driven = set()
    initializers = {}
    nba_drives = []

    for raw_line in ordinary_lines:
        line = raw_line.strip().rstrip(",")
        if not line or line.startswith("//") or line in {"}", "{"}:
            continue
        if m := _CLOCK_CAST.fullmatch(line):
            ident = ssa_name(m.group(1))
            signals[ident] = Signal(ident, 1, "wire")
            assigns.append(Assign(ident, _ref(m.group(2))))
            continue
        if m := _FORMAT.fullmatch(line):
            from flashsim.circt_assertions import decode_mlir_string
            formats[ssa_name(m.group(1))] = decode_mlir_string(m.group(2))
            continue
        if m := _TIME.fullmatch(line):
            times[ssa_name(m.group(1))] = m.group(2)
            continue
        if m := _SIG.fullmatch(line):
            ident = ssa_name(m.group(1))
            type_src = m.group(3).strip()
            # Recent CIRCT prints the referenced element as `<iN>` here.
            if type_src.startswith("<") and type_src.endswith(">"):
                type_src = type_src[1:-1]
            width, depth = _parse_type(type_src)
            signals[ident] = Signal(ident, width, "wire", depth)
            references.add(ident)
            initializers[ident] = ssa_name(m.group(2)) if m.group(2) else None
            continue
        if m := _PROBE.fullmatch(line):
            ident = ssa_name(m.group(1))
            width, depth = _parse_type(m.group(3))
            signals[ident] = Signal(ident, width, "wire", depth)
            assigns.append(Assign(ident, _ref(m.group(2))))
            continue
        if m := _ASSIGN_SIGNAL.fullmatch(line):
            ident = ssa_name(m.group(1))
            if m.group(3):
                raise CirctError("conditional immediate signal assignment is unsupported: " + line)
            if ident in driven:
                raise CirctError("multiple reference drivers: " + ident)
            driven.add(ident)
            assigns.append(Assign(ident, _ref(m.group(2))))
            continue
        if m := _DRIVE.fullmatch(line):
            ident = ssa_name(m.group(1))
            if ident in driven:
                raise CirctError("multiple reference drivers: " + ident)
            driven.add(ident)
            delay = times.get(ssa_name(m.group(3)), "").replace(" ", "")
            if delay == "0ns,0d,1e" and not m.group(4):
                assigns.append(Assign(ident, _ref(m.group(2))))
            elif delay in ("0ns,1d,0e", "0ns,1d"):
                nba_drives.append((ident,m.group(2),m.group(4)))
            else:
                raise CirctError("unsupported procedural reference drive: " + line)
            continue
        if m := _CONST.match(line):
            width = int(m.group(3) or 1)
            ident = ssa_name(m.group(1))
            signals[ident] = Signal(ident, width, "wire")
            assigns.append(Assign(ident, Const(_const_value(m.group(2), width), width)))
            continue
        if m := _EXTRACT.match(line):
            ident = ssa_name(m.group(1))
            width = int(m.group(4))
            signals[ident] = Signal(ident, width, "wire")
            assigns.append(Assign(ident, Extract(_ref(m.group(2)), int(m.group(3)), width)))
            continue
        if m := _CONCAT.match(line):
            ident = ssa_name(m.group(1))
            args = [_ref(tok) for tok in _SSA.findall(m.group(2))]
            widths = [int(w) for w in re.findall(r"i(\d+)", m.group(3))]
            width = sum(widths) if widths else 32
            signals[ident] = Signal(ident, width, "wire")
            assigns.append(Assign(ident, Concat(tuple(args))))
            continue
        if m := _ICMP.match(line):
            ident = ssa_name(m.group(1))
            pred = m.group(2)
            if pred not in _ICMP_OPS:
                raise CirctError(f"unsupported icmp predicate {pred}: {line}")
            op = _ICMP_OPS[pred]
            args = [_ref(tok) for tok in _SSA.findall(m.group(3))]
            if len(args) != 2:
                raise CirctError(f"icmp expects 2 args: {line}")
            signals[ident] = Signal(ident, 1, "wire")
            assigns.append(Assign(ident, BinOp(op, args[0], args[1])))
            continue
        if m := _REPLICATE.match(line):
            ident = ssa_name(m.group(1))
            src = _ref(m.group(2))
            in_w = int(m.group(3))
            out_w = int(m.group(4))
            signals[ident] = Signal(ident, out_w, "wire")
            assigns.append(Assign(ident, _replicate_expr(src, in_w, out_w)))
            continue
        if m := _MUX.match(line):
            ident = ssa_name(m.group(1))
            args = [_ref(tok) for tok in _SSA.findall(m.group(2))]
            if len(args) != 3:
                raise CirctError(f"mux expects 3 args: {line}")
            width, depth = _parse_type(m.group(3))
            signals[ident] = Signal(ident, width, "wire", depth)
            assigns.append(Assign(ident, Ternary(args[0], args[1], args[2])))
            continue
        if m := _BIN.match(line):
            ident = ssa_name(m.group(1))
            op = _BIN_OPS[m.group(2)]
            args = [_ref(tok) for tok in _SSA.findall(m.group(3))]
            width = int(m.group(4))
            expr: Expr = args[0]
            for rhs in args[1:]:
                expr = BinOp(op, expr, rhs)
            signals[ident] = Signal(ident, width, "wire")
            assigns.append(Assign(ident, expr))
            continue
        if m := _FIRREG.match(line):
            ident = ssa_name(m.group(1))
            width, depth = _parse_type(m.group(4))
            signals[ident] = Signal(ident, width, "reg", depth)
            body.append(NbAssign(ident, _ref(m.group(2))))
            continue
        if m := _FIRMEM.match(line):
            ident = ssa_name(m.group(1))
            read_lat = int(m.group(2))
            write_lat = int(m.group(3))
            if read_lat != 0 or write_lat != 1:
                raise CirctError(
                    f"unsupported firmem latencies read={read_lat} write={write_lat}"
                )
            depth = int(m.group(4))
            width = int(m.group(5))
            signals[ident] = Signal(ident, width, "mem", depth)
            continue
        if m := _READ.match(line):
            ident = ssa_name(m.group(1))
            mem = ssa_name(m.group(2))
            addr = _ref(m.group(3))
            width = signals[mem].width if mem in signals else 32
            signals[ident] = Signal(ident, width, "wire")
            assigns.append(Assign(ident, MemRead(mem, addr)))
            continue
        if m := _WRITE.match(line):
            mem = ssa_name(m.group(1))
            addr = _ref(m.group(2))
            data = _ref(m.group(3))
            enable = _ref(m.group(5)) if m.group(5) else Const(1, 1)
            mem_writes.append(MemWrite(mem, addr, data, enable))
            continue
        if m := _ARRAY_CREATE.match(line):
            ident = ssa_name(m.group(1))
            values = [_ref(tok) for tok in _SSA.findall(m.group(2))]
            if not values:
                raise CirctError(f"array_create requires an operand: {line}")
            width, depth = int(m.group(3)), len(values)
            signals[ident] = Signal(ident, width, "wire", depth)
            # CIRCT places its last operand at index zero.
            expr: Expr = ArrayZeros(depth, width)
            index_width = max(1, (depth - 1).bit_length())
            for index, value in enumerate(reversed(values)):
                expr = ArrayInject(expr, Const(index, index_width), value)
            assigns.append(Assign(ident, expr))
            continue
        if m := _ARRAY_GET.match(line):
            ident = ssa_name(m.group(1))
            width = int(m.group(5))
            signals[ident] = Signal(ident, width, "wire")
            assigns.append(Assign(ident, ArrayGet(_ref(m.group(2)), _ref(m.group(3)))))
            continue
        if m := _ARRAY_INJECT.match(line):
            ident = ssa_name(m.group(1))
            depth = int(m.group(5))
            width = int(m.group(6))
            signals[ident] = Signal(ident, width, "wire", depth)
            assigns.append(
                Assign(
                    ident,
                    ArrayInject(_ref(m.group(2)), _ref(m.group(3)), _ref(m.group(4))),
                )
            )
            continue
        if m := _AGG.match(line):
            ident = ssa_name(m.group(1))
            depth = int(m.group(3))
            width = int(m.group(4))
            elements = m.group(2).split(",")
            if depth < 1 or width < 1 or len(elements) != depth:
                raise CirctError("invalid aggregate constant shape: " + line)
            values = []
            limit = 1 << width
            for element in elements:
                item = _AGG_ELEMENT.fullmatch(element.strip())
                if not item:
                    raise CirctError("unsupported aggregate constant element: " + line)
                token, annotation = item.groups()
                if token in {"true", "false"}:
                    if width != 1 or annotation is not None:
                        raise CirctError("invalid aggregate boolean element: " + line)
                    value = int(token == "true")
                else:
                    if annotation is None or int(annotation) != width:
                        raise CirctError("invalid aggregate element type: " + line)
                    try:
                        value = int(token, 16 if token.lstrip("-").startswith("0x") else 10)
                    except ValueError as exc:
                        raise CirctError("invalid aggregate constant element: " + line) from exc
                    if value < -(limit >> 1) or value >= limit:
                        raise CirctError("aggregate constant element out of range: " + line)
                    value &= limit - 1
                values.append(value)
            signals[ident] = Signal(ident, width, "wire", depth)
            # As with hw.array_create, the last listed element has index zero.
            expr = ArrayConst(tuple(reversed(values)), width) if any(values) else ArrayZeros(depth, width)
            assigns.append(Assign(ident, expr))
            continue
        if m := _INSTANCE.match(line):
            results = [ssa_name(tok) for tok in _SSA.findall(m.group(1) or "")]
            result_ports = [port.strip() for port in m.group(5).split(",") if port.strip()]
            if len(results) != len(result_ports):
                raise CirctError("instance result type arity mismatch: " + line)
            # Clocked checks can observe a child output before hierarchy is
            # flattened. Retain the declared type now, just as for local SSA
            # values; the child's assignments supply its driver in _flatten.
            for ident, port in zip(results, result_ports):
                _, separator, type_src = port.partition(":")
                if not separator:
                    raise CirctError("missing instance result type: " + port)
                width, depth = _parse_type(type_src)
                signals[ident] = Signal(ident, width, "wire", depth)
            inst = m.group(2)
            callee = m.group(3)
            inputs: dict[str, str] = {}
            for pm in re.finditer(
                r"([A-Za-z_][A-Za-z0-9_.:]*)\s*:\s*%(\S+?)\s*:\s*"
                r"(?:!llhd\.ref<i\d+>|!seq\.clock|i\d+)", m.group(4)
            ):
                inputs[ssa_name(pm.group(1))] = ssa_name(pm.group(2))
            instances.append((results, inst, callee, inputs))
            continue
        if m := _OUTPUT.match(line):
            saw_output = True
            payload = m.group(1)
            output_srcs = [_ref(tok) for tok in _SSA.findall(payload)] if payload else []
            continue
        raise CirctError(f"unsupported CIRCT op: {line}")

    # Lowering below keeps only the decoded IR and the LLHD region text.
    del body_text, ordinary_lines, value_refs
    out_ports = [p for p in ports if signals[p].kind == "output"]
    if saw_output:
        if len(output_srcs) != len(out_ports):
            raise CirctError(
                f"hw.output arity {len(output_srcs)} != output ports {len(out_ports)}"
            )
        for port, src in zip(out_ports, output_srcs):
            if src.name != port:
                assigns.append(Assign(port, src))
    if references - driven:
        raise CirctError("undriven procedural references: " + ", ".join(sorted(references-driven)))
    assertions = []
    clocked_processes = []
    if processes or combinational:
        from flashsim.circt_assertions import (AssertionLoweringError, lower_process,
                                               lower_combinational, process_results)
        result_types = {}
        for process in processes:
            name,types = process_results(process[0])
            if name:
                result_types[ssa_name(name)] = types
        drives_by_process = {}
        constants = {a.lhs:a.rhs for a in assigns if isinstance(a.rhs,Const)}
        def result_operand(token):
            parts = token.rsplit("#",1)
            name = ssa_name(parts[0])
            index = int(parts[1]) if len(parts)==2 else 0
            if name not in result_types or not 0<=index<len(result_types[name]):
                raise CirctError("unowned LLHD process result: %"+token)
            return name,index
        for target,data,enabled in nba_drives:
            name,index = result_operand(data)
            if target not in references or _parse_type(result_types[name][index]) != (
                    signals[target].width,signals[target].depth):
                raise CirctError("LLHD state driver type mismatch: "+target)
            if constants.get(initializers[target]) != Const(0,signals[target].width):
                raise CirctError("nonzero or unknown LLHD state initializer: "+target)
            signals[target].kind = "reg"
            enable_index = None
            if enabled:
                if ssa_name(enabled) in constants:
                    enable_index = constants[ssa_name(enabled)]
                else:
                    enable_name,enable_index = result_operand(enabled)
                    if enable_name!=name or _parse_type(result_types[name][enable_index])!=(1,0):
                        raise CirctError("LLHD write enable requires the same clock process")
            drives_by_process.setdefault(name,[]).append((target,index,enable_index))
        comb_results = []
        for region in combinational:
            name,types = process_results(region[0].replace("llhd.combinational","llhd.process",1))
            names = [ssa_name(name+("#"+str(i) if len(types)>1 else ""))
                     for i in range(len(types))]
            for ident,type_src in zip(names,types):
                width,depth = _parse_type(type_src)
                signals[ident] = Signal(ident,width,"wire",depth)
            comb_results.append((names,types))
        global_values = {n: Id(n) for n in signals}
        global_values.update((a.lhs, a.rhs) for a in assigns if isinstance(a.rhs, (Const, Id)))

        def lower_pure(line):
            lowered = _lower_module(_ParsedMod("assertion_expr", False, "", line))
            if (len(lowered.assigns) != 1 or lowered.always.body or lowered.mem_writes
                    or lowered.assertions or lowered.clocked_processes
                    or getattr(lowered, "instances", [])):
                raise CirctError("unsupported assertion expression: " + line)
            assign = lowered.assigns[0]
            sig = lowered.signals[assign.lhs]
            return assign.lhs, assign.rhs, (sig.width,sig.depth)

        def make_materializer(prefix):
            def materialize(label,expr,width,depth):
                if isinstance(expr,Const):
                    return expr
                proposed = prefix+ssa_name(label)
                while proposed in signals:
                    proposed += "_"
                signals[proposed] = Signal(proposed,width,"wire",depth)
                assigns.append(Assign(proposed,expr))
                return Id(proposed)
            return materialize

        for index,region in enumerate(combinational):
            try:
                values = lower_combinational(region,globals=global_values,
                    lower_pure=lower_pure,normalize=ssa_name,dimensions=_parse_type,
                    materialize=make_materializer("_flashsim_comb_"+str(index)+"_"),
                    scope=raw.name+".comb"+str(index))
                names,_ = comb_results[index]
                for ident,value in zip(names,values):
                    assigns.append(Assign(ident,value))
                    global_values[ident] = value if isinstance(value,(Const,Id)) else Id(ident)
            except AssertionLoweringError as error:
                raise CirctError(raw.name+": "+str(error)) from error

        for index, process in enumerate(processes):
            try:
                name,_ = process_results(process[0])
                checks,updates,clocks = lower_process(process, globals=global_values,
                    formats=formats, scope=raw.name+".process"+str(index),
                    empty_calls=raw.empty_calls,
                    lower_pure=lower_pure, normalize=ssa_name,
                    drives=drives_by_process.get(ssa_name(name),[]) if name else [],
                    materialize=make_materializer("_flashsim_process_"+str(index)+"_"),
                    dimensions=_parse_type)
                assertions.extend(checks)
                body.extend(updates)
                clocked_processes.extend(clocks)
            except AssertionLoweringError as error:
                raise CirctError(raw.name + ": " + str(error)) from error
    elif nba_drives:
        raise CirctError("nonblocking reference driver has no clock process")
    mod = Module(raw.name, signals, assigns, AlwaysFF(clock, body), ports, mem_writes,
                 assertions,clocked_processes)
    mod.instances = instances  # type: ignore[attr-defined]
    return mod


def _reachable_instances(
    mod: Module, lib: dict[str, Module]
) -> tuple[Counter[str], set[str]]:
    remaining: Counter[str] = Counter()
    reachable: set[str] = set()
    pending = [mod.name]
    while pending:
        name = pending.pop()
        if name in reachable:
            continue
        if name not in lib:
            raise CirctError(f"missing callee @{name}")
        reachable.add(name)
        for _, _, callee_name, _ in getattr(lib[name], "instances", []):
            remaining[callee_name] += 1
            pending.append(callee_name)
    return remaining, reachable


def _flatten(mod: Module, lib: dict[str, Module], remaining: Counter[str]) -> Module:
    instances = getattr(mod, "instances", [])
    if not instances:
        return mod
    assigns = list(mod.assigns)
    signals = dict(mod.signals)
    body = list(mod.always.body)
    mem_writes = list(mod.mem_writes)
    assertions = list(mod.assertions)
    clocked_processes = list(mod.clocked_processes)
    for results, inst, callee_name, inputs in instances:
        if callee_name not in lib:
            raise CirctError(f"missing callee @{callee_name}")
        callee = _flatten(lib[callee_name], lib, remaining)
        lib[callee_name] = callee
        prefix = re.sub(r"[^0-9A-Za-z_]", "_", inst) + "_"
        out_ports = [p for p in callee.ports if callee.signals[p].kind == "output"]
        if len(results) != len(out_ports):
            raise CirctError(
                f"instance {inst} @{callee_name}: {len(results)} results, "
                f"{len(out_ports)} outputs"
            )
        out_map = dict(zip(out_ports, results))
        rename: dict[str, str] = {}
        # The parent signal dictionary is already the live set of occupied
        # names. Copy only the current instance's external names; copying the
        # whole parent once per instance is quadratic in large hierarchies.
        external = set(out_map.values()) | set(inputs.values())
        for n, sig in callee.signals.items():
            if n in inputs:
                mapped = inputs[n]
            elif n in out_map:
                mapped = out_map[n]
            else:
                mapped = prefix + n
                # A parent result such as left.q can normalize to the same
                # name as a prefixed private child wire. They are different
                # values, including when a bind makes the output a reference.
                while mapped in signals or mapped in external:
                    mapped += "__flashsim_local"
            rename[n] = mapped
            if n in inputs:
                continue
            if mapped not in signals:
                kind = "wire" if sig.kind in {"input", "output"} else sig.kind
                signals[mapped] = Signal(mapped, sig.width, kind, sig.depth)
        expr_memo = _RenameMemo()
        for a in callee.assigns:
            assigns.append(Assign(rename.get(a.lhs, a.lhs), _rename_expr(a.rhs, rename, expr_memo)))
        for stmt in callee.always.body:
            body.append(_rename_stmt(stmt, rename, expr_memo))
        for wr in callee.mem_writes:
            mem_writes.append(
                MemWrite(
                    rename.get(wr.mem, wr.mem),
                    _rename_expr(wr.addr, rename, expr_memo),
                    _rename_expr(wr.data, rename, expr_memo),
                    _rename_expr(wr.enable, rename, expr_memo),
                )
            )
        for assertion in callee.assertions:
            renamed = map_observation(assertion, lambda expr: _rename_expr(expr, rename, expr_memo))
            renamed.scope = inst+"."+assertion.scope
            assertions.append(renamed)
        for process in callee.clocked_processes:
            clocked_processes.append(ClockedProcess(
                _rename_expr(process.clock,rename,expr_memo),inst+"."+process.scope))
        del expr_memo, rename
        remaining[callee_name] -= 1
        if remaining[callee_name] == 0:
            del lib[callee_name]
        # An evicted child may be as large as the next sibling being expanded.
        del callee
    return Module(
        mod.name, signals, assigns, AlwaysFF(mod.always.clock, body), mod.ports,
        mem_writes, assertions, clocked_processes
    )


class _RenameMemo(dict):
    """One instance's composite identities and renamed immutable names.

    Constant leaves need no mapping. Equal Id leaves may share their renamed
    value, so a repeated SSA reference needs neither an identity entry nor a
    second output Id. Composite input identities still preserve DAG sharing.
    """
    def __init__(self):
        super().__init__()
        self.names = {}


def _rename_leaf(expr: Expr, rename: dict[str, str], names: dict[str, Id]) -> Expr:
    if not isinstance(expr, Id):
        return expr
    name = expr.name
    if (cached := names.get(name)) is not None:
        return cached
    if (mapped := rename.get(name)) is None:
        return expr
    renamed = Id(mapped)
    names[name] = renamed
    return renamed


def _rename_expr(expr: Expr, rename: dict[str, str], memo=None) -> Expr:
    if memo is None:
        memo = _RenameMemo()
    names = memo.names
    if isinstance(expr, _LEAF_EXPR_TYPES):
        return _rename_leaf(expr, rename, names)
    root_key = id(expr)
    if (cached := memo.get(root_key)) is not None:
        if cached[0] is not expr:
            raise ValueError("expression memo contains a foreign identity")
        return cached[1]
    active = set()
    stack = [(expr, None, None, False)]
    while stack:
        node, mapped, pending, changed = stack.pop()
        key = id(node)
        if mapped is None:
            if (cached := memo.get(key)) is not None:
                if cached[0] is not node:
                    raise ValueError("expression memo contains a foreign identity")
                continue
            # Resolve terminal operands when they are first seen. Only the
            # composite operand positions need work on the return visit.
            mapped = []
            pending = []
            for child in _expr_children(node):
                if isinstance(child, _LEAF_EXPR_TYPES):
                    renamed = _rename_leaf(child, rename, names)
                    changed = changed or renamed is not child
                else:
                    pending.append(len(mapped))
                    renamed = child
                mapped.append(renamed)
            if pending:
                if key in active:
                    raise ValueError("cyclic expression graph")
                active.add(key)
                stack.append((node, mapped, pending, changed))
                stack.extend((mapped[index], None, None, False) for index in reversed(pending))
                continue
        else:
            active.remove(key)
            for index in pending:
                child = mapped[index]
                renamed = memo[id(child)][1]
                mapped[index] = renamed
                changed = changed or renamed is not child
        rebuilt = _rebuild_expr(node, tuple(mapped)) if changed else node
        if isinstance(rebuilt, MemRead):
            rebuilt = MemRead(rename.get(rebuilt.mem, rebuilt.mem), rebuilt.addr)
        memo[key] = (node, rebuilt)
    return memo[root_key][1]


def _rename_stmt(stmt, rename: dict[str, str], memo=None):
    if memo is None:
        memo = _RenameMemo()
    if isinstance(stmt, NbAssign):
        lhs = rename.get(stmt.lhs, stmt.lhs)
        return NbAssign(lhs, _rename_expr(stmt.rhs, rename, memo))
    if isinstance(stmt, If):
        return If(
            _rename_expr(stmt.cond, rename, memo),
            [_rename_stmt(s, rename, memo) for s in stmt.then_body],
            [_rename_stmt(s, rename, memo) for s in stmt.else_body],
        )
    raise TypeError(stmt)


def _is_assertion_only(path: Path) -> bool:
    """Assertion-binding modules, not design logic.

    The gpu build drops a `<Module>_Verification_Assert.sv` beside each
    elaborated module. They only contain `bind`-style hierarchical references
    (`SomeModule.io_...`), so circt-verilog cannot resolve them without the
    whole design and Verilator's build never passes them either. Some output
    trees include them (63 in arti-work/.../generated/rtl) and some do not, so
    filter rather than rely on the caller.
    """
    return path.name.endswith("_Verification_Assert.sv")


def verilog_sources(path: Path, *, assertions: bool = False) -> list[Path]:
    """Synthesizable SystemVerilog for `path`.

    Prefer a sibling `filelist.f` (the Chisel emit list). Otherwise take
    `*.sv` next to the top. Skip `verification/` layers and assertion-only
    modules in both cases unless bound assertions are explicitly requested.
    """
    path = path.resolve()
    listed = path.parent / "filelist.f"
    files: list[Path] = []
    if listed.is_file():
        seen: set[Path] = set()
        for raw in listed.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            normalized = line.replace("\\", "/")
            if "verification/" in normalized and not assertions:
                continue
            candidate = (path.parent / line).resolve()
            if not candidate.is_file():
                if assertions:
                    raise CirctError("missing requested simulation source: " + str(candidate))
                continue
            if candidate in seen:
                continue
            if _is_assertion_only(candidate) and not assertions:
                continue
            seen.add(candidate)
            files.append(candidate)
        if path not in seen and path.is_file():
            files.append(path)
        if files:
            if assertions:
                # Chisel's emit list names the check modules but omits the
                # generated bind-layer files. Include those layers as well;
                # otherwise hierarchical observers are unbound top modules.
                seen = set(files)
                files.extend(p.resolve() for p in sorted(
                    (path.parent / "verification/assert").glob("layers-*.sv"))
                    if p.resolve() not in seen)
            return files
    files = sorted(
        p
        for p in path.parent.glob("*.sv")
        if p.is_file() and p.name != "filelist.f"
        and (assertions or not _is_assertion_only(p))
    )
    if assertions:
        files.extend(sorted((path.parent / "verification/assert").glob("*.sv")))
    return files if files else [path]


def circt_serial_import() -> bool:
    value = os.environ.get("FLASHSIM_CIRCT_SERIAL", "0")
    if value not in ("0", "1"):
        raise CirctError("FLASHSIM_CIRCT_SERIAL must be 0 or 1")
    return value == "1"


def circt_import_parallelism() -> int | None:
    """Return zero for serial, a positive worker limit, or the tool default."""
    serial = circt_serial_import()
    value = os.environ.get("FLASHSIM_CIRCT_THREADS")
    if value is None:
        return 0 if serial else None
    if not re.fullmatch(r"[0-9]{1,10}", value) or not 1 <= int(value) <= 0xFFFFFFFF:
        raise CirctError("FLASHSIM_CIRCT_THREADS must be a positive 32-bit integer")
    if serial:
        raise CirctError("FLASHSIM_CIRCT_THREADS conflicts with FLASHSIM_CIRCT_SERIAL=1")
    return int(value)


def circt_verilog_command(path: Path, *, assertions: bool = False) -> list[str]:
    tool = find_bin("circt-verilog")
    if tool is None:
        raise CirctError("circt-verilog not found; run python3 -m flashsim setup-circt")
    files = verilog_sources(path, assertions=assertions)
    includes = verilog_include_dirs(path, files) if assertions else []
    srcs = [str(p) for p in files]
    workers = circt_import_parallelism()
    threading_args = []
    if workers == 0:
        threading_args.append("--mlir-disable-threading")
    elif workers is not None:
        threading_args.append(f"--mlir-threads={workers}")
    largest_first = os.environ.get("FLASHSIM_CIRCT_LARGEST_FIRST", "0")
    if largest_first not in ("0", "1"):
        raise CirctError("FLASHSIM_CIRCT_LARGEST_FIRST must be 0 or 1")
    if largest_first == "1":
        threading_args.append("--mlir-pass-schedule-largest-first")
    # Bind layers recursively include one another. Their generated guards
    # must share a compilation unit rather than instantiate checks twice.
    return [str(tool), *threading_args,
            *(["--single-unit"] if assertions else []),
            *("-I"+directory for directory in includes), *srcs, "-o", "-"]


def circt_verilog_to_mlir(
    path: Path, *, assertions: bool = False, output: BinaryIO | None = None,
) -> str:
    """Return the MLIR text, or write it to the supplied binary stream."""
    proc = subprocess.run(
        circt_verilog_command(path, assertions=assertions),
        check=False,
        text=True,
        stdout=subprocess.PIPE if output is None else output,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise CirctError(proc.stderr or proc.stdout or "circt-verilog failed")
    return proc.stdout or ""


def verilog_include_dirs(path: Path, files: list[Path]) -> list[str]:
    directories = {p.parent for p in files}
    base = path.resolve().parent
    for source in files:
        if source.is_relative_to(base):
            directories.update(p for p in source.parents if p.is_relative_to(base))
    return sorted(map(str, directories))


_VERILOG_INCLUDE = re.compile(r'(?m)^\s*`include\s+"([^"]+)"')


def _verilog_includes(source: Path, hashes: dict[str, str] | None) -> list[str]:
    if hashes is None:
        return _VERILOG_INCLUDE.findall(source.read_text())
    digest = hashlib.sha256()
    marker = b"`include"
    edge = len(marker) - 1
    tail = b""
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            if marker in block or marker in tail + block[:edge]:
                # Include-bearing files need the text scan. Hash the very same
                # bytes so a concurrent edit cannot mix two snapshots here.
                stream.seek(0)
                contents = stream.read()
                hashes[str(source)] = hashlib.sha256(contents).hexdigest()
                with TextIOWrapper(BytesIO(contents)) as text:
                    return _VERILOG_INCLUDE.findall(text.read())
            digest.update(block)
            tail = block[-edge:]
    hashes[str(source)] = digest.hexdigest()
    return []


def verilog_dependencies(path: Path, *, hashes: dict[str, str] | None = None) -> list[Path]:
    """Return sources and literal includes, filling hashes when supplied."""
    sources = verilog_sources(path, assertions=True)
    directories = list(map(Path, verilog_include_dirs(path, sources)))
    pending = list(sources)
    seen = set()
    while pending:
        source = pending.pop().resolve()
        if source in seen:
            continue
        seen.add(source)
        for header in _verilog_includes(source, hashes):
            for directory in [source.parent, *directories]:
                candidate = (directory / header).resolve()
                if candidate.is_file():
                    pending.append(candidate)
                    break
    return sorted(seen)


def import_verilog_file(path: Path, *, assertions: bool = False) -> Module:
    return parse_hw_mlir(circt_verilog_to_mlir(path, assertions=assertions), top=path.stem)
