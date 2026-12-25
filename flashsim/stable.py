"""Sufficient conditions for a generated combinational pass to be a no-op.

This is a recognizer for FlashSim's own unsigned scalar assignments. Profile
values are hints. Every inference also holds for completely wrong hints.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

_TOKEN = re.compile(
    r"\s*(0x[0-9a-f]+(?:ull|u)?|[0-9]+(?:ull|u)?|[a-zA-Z_]\w*|==|!=|<=|>=|<<|>>|[(),!&|?^~:+*<>-])"
)
_PRECEDENCE = {
    "|": 1,
    "^": 2,
    "&": 3,
    "==": 4,
    "!=": 4,
    "<": 5,
    ">": 5,
    "<=": 5,
    ">=": 5,
    "<<": 6,
    ">>": 6,
    "+": 7,
    "-": 7,
    "*": 8,
}
_WAKE = re.compile(
    r"    (?:_h_need\[\d+\] \|= 1ull << \d+;|_up\d+ = 1;|_p_need\[\d+\] \|= 0x[\da-f]+ull;"
    r"|if \(!_h_any\[\d+\]\) \+\+_h_words; _h_any\[\d+\] \|= 1ull << \d+;"
    r"|if \(!_p_any\[\d+\]\) \+\+_p_words; _p_any\[\d+\] \|= \(1ull << \d+u\);"
    r"|fs_wake\(_h_need, _h_any, &_h_words, _hw\d+, \d+u\);)"
)


def _parse(src: str, names: set[str]):
    # Keep even unknown arithmetic operators in the tree with their true
    # precedence. Accept only pure expressions (including both mux arms).
    if any(token in src for token in ("++", "--", "&&", "||", "/*", "*/", "->")):
        raise ValueError("unsupported operator")
    tokens = []
    pos = 0
    while pos < len(src):
        match = _TOKEN.match(src, pos)
        if not match:
            raise ValueError("unrecognized token")
        tokens.append(match[1])
        pos = match.end()
    tokens.reverse()

    def expect(want):
        if tokens.pop() != want:
            raise ValueError("unexpected delimiter")

    def expression(priority=0):
        t = tokens.pop()
        if t == "(":
            a = expression()
            expect(")")
        elif t in ("!", "~"):
            a = (t, expression(9))
        elif t[0].isdigit():
            a = int(t.rstrip("ul"), 0)
            if a > 0xFFFFFFFFFFFFFFFF:
                raise ValueError("large literal")
        elif t in ("shr", "shl") and tokens and tokens[-1] == "(":
            tokens.pop()
            left = expression()
            expect(",")
            a = (t, left, expression())
            expect(")")
        elif t[0].isalpha() or t[0] == "_":
            names.add(t)
            a = t
        else:
            raise ValueError("unexpected operand")
        while tokens and _PRECEDENCE.get(tokens[-1], -1) >= priority:
            op = tokens.pop()
            a = (op, a, expression(_PRECEDENCE[op] + 1))
        if priority == 0 and tokens and tokens[-1] == "?":
            tokens.pop()
            left = expression()
            expect(":")
            a = ("?", a, left, expression())
        return a

    ast = expression()
    if tokens:
        raise ValueError("incomplete expression")
    return ast


def _value(node, env) -> int | None:
    """A known nonnegative integer or unknown. Never guess a branch."""
    if isinstance(node, int):
        return node
    if isinstance(node, str):
        return env.get(node)
    op = node[0]
    a = _value(node[1], env)
    if op == "!":
        return None if a is None else int(not a)
    if op == "~":
        return None
    b = _value(node[2], env)
    if op == "?":
        c = _value(node[3], env)
        if b == c:
            return b
        return None if a is None else b if a else c
    if op == "&" and (a == 0 or b == 0):
        return 0
    if a is None or b is None:
        return None
    if op == "&":
        return a & b
    if op == "|":
        return a | b
    if op == "^":
        return a ^ b
    if op == "==":
        return int(a == b)
    if op == "!=":
        return int(a != b)
    # FlashSim's shr takes two uint32_t arguments.
    if op == "shr" and b < 32:
        return (a & 0xFFFFFFFF) >> b
    return None


@dataclass
class Pass:
    assignments: list
    inputs: set[str]
    outputs: set[str]

    def evaluate(self, facts: dict[str, int]):
        env = dict(facts)
        for name, width, expr in self.assignments:
            # A long left-associative chain can parse iteratively but
            # exceed the recursive evaluator's depth. Keep the original.
            try:
                v = _value(expr, env)
            except RecursionError:
                return {key: None for key in self.outputs}
            env[name] = v if v is None else v & ((1 << width) - 1)
        return {name: env[name] for name in self.outputs}

    def guard(self, profile: dict[str, tuple[float, int]]):
        """Use high frequency values to find a small sufficient conjunction."""
        facts = {
            k: v
            for k, (frequency, v) in profile.items()
            if k in self.inputs and 0 <= v <= 0xFFFFFFFF and frequency >= 0.4
        }
        expected = self.evaluate(facts)
        if any(v is None or v > 0xFFFFFFFF for v in expected.values()):
            return {}
        # Drop assumptions only when all outputs still evaluate to the
        # exact same vector. Runtime compares that vector with old values.
        for k in sorted(facts, key=lambda k: (profile[k][0], k)):
            v = facts.pop(k)
            if self.evaluate(facts) != expected:
                facts[k] = v
        return {**facts, **expected}


def recognize(text: str, widths: dict[str, int]) -> Pass | None:
    """Accept straight-line locals, saved old outputs and guarded wakes only."""
    lines = [line for line in text.splitlines() if line.strip()][::-1]
    assignments = []
    locals_ = set()
    outputs = set()
    inputs = set()
    try:
        while lines:
            line = lines.pop()
            decl = re.fullmatch(r"  uint(8|16|32|64)_t (\w+) = (.*);", line)
            if decl:
                width, name, rhs = decl.groups()
                if name in widths or name in locals_ or name.endswith("__o"):
                    return None
            else:
                old = re.fullmatch(r"  const auto (\w+)__o = \1;", line)
                if not old:
                    return None
                name = old[1]
                if (
                    name not in widths
                    or name in outputs
                    or name in inputs
                    or name + "__o" in widths
                ):
                    return None
                width = widths[name]
                write = re.fullmatch(r"  (\w+) = (.*);", lines.pop())
                if not write or write[1] != name or lines.pop() != f"  if ({name} != {name}__o) {{":
                    return None
                rhs = write[2]
                while lines and _WAKE.fullmatch(lines[-1]):
                    lines.pop()
                if lines.pop() != "  }":
                    return None
            names = set()
            ast = _parse(rhs, names)
            for leaf in names - locals_ - outputs:
                if leaf not in widths or leaf == name:
                    return None
                inputs.add(leaf)
            if decl:
                locals_.add(name)
            else:
                outputs.add(name)
            assignments.append((name, int(width), ast))
    except (ValueError, IndexError, RecursionError):
        return None
    return Pass(assignments, inputs, outputs) if outputs else None
