"""Conservative support masks for FlashSim's scalar nonblocking helpers.

Operates on the restricted emitted language, never on arbitrary user C++.
No target prefix, partition index, GPU port or numbering convention for
register names enters the recognizer. Unrecognized helpers are barriers.
"""
from dataclasses import dataclass
from itertools import groupby
import re


IDENT = r"[A-Za-z][A-Za-z0-9_]*"
DEMAND = re.compile(r"if \(_eg(\d+) != _pg\[(\d+)\]\) _eager\1\(\);")
EQUAL = re.compile(rf"\(({IDENT}) == (\d+)u\)")
# An active-low clear OR a qualified indexed invalidation. The generated
# inner ! produces a 0/1 value, so only the low bit of the other operand
# is significant. Do not apply De Morgan directly to wider bitwise inputs.
INVALIDATE = re.compile(
    rf"\(!\(({IDENT}) & \(!\(({IDENT}) & \(({IDENT}) == (\d+)u\)\)\)\)\)")
VALUE = rf"(?:{IDENT}|[0-9]+u(?:ll)?)"
WRITE = re.compile(rf"\(({VALUE})\) & 0x[0-9a-f]+(?:ull)?")
BINARY = re.compile(r" (?:==|!=|&|\||\^) ")


@dataclass(frozen=True)
class Atom:
    kind: str
    names: tuple
    value: int = 0

    def shape(self):
        # A vector of already decoded enables has different names per lane.
        return (self.kind, () if self.kind in ("enable", "disable") else self.names)


@dataclass(frozen=True)
class Rule:
    index: int
    deps: tuple
    arms: tuple

    def family(self):
        return self.deps, tuple(a.shape() for a in self.arms)


def factors(text, level=0):
    """Parse only generated scalar expressions. Flatten conjunctions only."""
    if level > 80 or "__n" in text:
        return None
    if re.fullmatch(VALUE, text):
        return [text]
    if not (text.startswith("(") and text.endswith(")")):
        return None
    if text.startswith("(!"):
        return [text] if factors(text[2:-1], level+1) else None
    depth = 0
    for n, ch in enumerate(text[1:-1], 1):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return None
        elif not depth and ch == " ":
            op = BINARY.match(text, n)
            if not op:
                return None
            lhs = factors(text[1:n], level+1)
            rhs = factors(text[op.end():-1], level+1)
            if not lhs or not rhs:
                return None
            return lhs + rhs if op[0] == " & " else [text]
    return None


def project(expr, target):
    """Choose one necessary condition for entering this update arm."""
    terms = factors(expr)
    if not terms:
        return None
    for x in terms:
        match = INVALIDATE.fullmatch(x)
        if match:
            return Atom("invalidate", match.groups()[:3], int(match[4]))
        match = EQUAL.fullmatch(x)
        if match:
            return Atom("index", (match[1],), int(match[2]))
    for x in reversed(terms):
        if x != target and re.fullmatch(IDENT, x):
            return Atom("enable", (x,))
        match = re.fullmatch(rf"\(!({IDENT})\)", x)
        if match and match[1] != target:
            return Atom("disable", (match[1],))
    return None


def recognize(index, body):
    """Accept only own-bit clears, guarded lazy calls and scalar NBA arms."""
    if len(body) > 6000:
        return None
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    word, bit = divmod(index, 64)
    mask = f"(1ull << {bit})"
    if lines[:2] != [f"_h_{k}[{word}] &= ~{mask};" for k in ("need", "busy")]:
        return None
    pos, deps, arms = 2, [], []
    while pos < len(lines) and (dep := DEMAND.fullmatch(lines[pos])):
        deps.append(dep.groups())
        pos += 1
    while pos < len(lines):
        if len(lines) - pos < 4 or len(arms) == 2:
            return None
        test, write, note, close = lines[pos:pos+4]
        pos += 4
        guard = re.fullmatch(r"if \((.*)\) \{", test)
        update = re.fullmatch(rf"({IDENT})__n = (.*);", write)
        if not guard or not update or close != "}" or not WRITE.fullmatch(update[2]):
            return None
        name = update[1]
        if "__n" in update[2] or "__n" in name:
            return None
        marker = re.search(r"_note\(\d+\);", note)
        if not marker or note != (
            f"if ({name}__n != {name}) {{ {marker[0]} if (!_h_any[{word//64}]) ++_h_words; "
            f"_h_busy[{word}] |= {mask}; _h_any[{word//64}] |= 1ull << {word%64}; _hb++; }}"):
            return None
        atom = project(guard[1], name)
        if atom is None:
            return None
        arms.append(atom)
    return Rule(index, tuple(deps), tuple(arms)) if arms else None


def group_rules(rows, minimum=12):
    """In emission order, gaps and changes to the read set are barriers."""
    runs = []
    for _, group in groupby(enumerate(rows), lambda pair: (pair[1].index - pair[0], pair[1].family())):
        run = [r for _, r in group]
        if len(run) >= minimum:
            runs.append(run)
    return runs


def mask_of(lanes):
    return sum(1 << (r.index % 64) for r in lanes)


def arm_mask(lanes, arm):
    """OR a superset of the writable slots into 'keep'."""
    first = lanes[0].arms[arm]
    if first.kind in ("enable", "disable"):
        flags = {}
        for row in lanes:
            flag = row.arms[arm].names[0]
            flags[flag] = flags.get(flag, 0) | (1 << (row.index % 64))
        sign = "!" if first.kind == "disable" else "!!"
        terms = [f"(uint64_t({sign}this->{name}) * {mask:#x}ull)" for name, mask in flags.items()]
        return "keep |= " + " |\n".join(terms) + ";"
    # A bounded table maps arbitrary selector values to possibly repeated lanes.
    values = [row.arms[arm].value for row in lanes]
    lo, hi = min(values), max(values)
    if hi - lo >= 1024 or hi >= 1 << 32:
        return None
    table = [0] * (hi-lo+1)
    for row, value in zip(lanes, values):
        table[value-lo] |= 1 << (row.index % 64)
    index = first.names[-1]
    block = ("{ static constexpr uint64_t lookup[] = {" +
             ",".join(hex(x)+"ull" for x in table) +
             f"}}; const auto key = this->{index};\n"
             f"if (key >= {lo}ull && key <= {hi}ull) keep |= lookup[key-{lo}ull]; }}")
    if first.kind == "invalidate":
        reset_n, valid, _ = first.names
        block = (f"if (!(this->{reset_n} & 1u)) keep |= {mask_of(lanes):#x}ull; "
                 f"else if (this->{valid} & 1u) " + block)
    return block


def emit(runs):
    """Only discard bits whose only effects would be clearing need and busy.

    All lazy prerequisites must already be current and the group must have
    no earlier pending work in this word. A later hold might wake this bit
    again, just as it could after a normal call. Keep the snapshot separate.
    """
    words = {}
    for run in runs:
        for word, it in groupby(run, lambda r: r.index >> 6):
            rows = list(it)
            masks = [arm_mask(rows, arm) for arm in range(len(rows[0].arms))]
            if None in masks:
                continue
            selected = mask_of(rows)
            before = (1 << (rows[0].index % 64)) - 1
            tests = [f"(bits & {selected:#x}ull)"]
            if before:
                tests.append(f"!(bits & {before:#x}ull)")
            tests.extend(f"_eg{a} == _pg[{b}]" for a, b in rows[0].deps)
            chunk = ["if (" + " && ".join(tests) + ") {", "uint64_t keep = 0;", *masks,
                     f"const uint64_t drop = bits & {selected:#x}ull & ~keep;",
                     "_h_need[w] &= ~drop;", "_h_busy[w] &= ~drop;", "bits &= ~drop;", "}"]
            words.setdefault(word, []).extend(chunk)
    if not words:
        return ""
    lines = ["if (bits & (bits - 1ull)) {",
             "switch (w) {"]
    for w, body in sorted(words.items()):
        lines.extend([f"case {w}: {{", *body, "break; }"])
    return "\n".join(lines + ["}", "}", ""])
