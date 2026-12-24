"""Optional per-design specialization of frequent ready and hold words."""
from __future__ import annotations

from dataclasses import dataclass
import os
import re


@dataclass(frozen=True)
class Dispatch:
    profile: bool
    passes: tuple[int, ...]
    holds: tuple[int, ...]
    filter_holds: bool
    pack_ports: bool
    skip_zero_enables: bool = False

    def validate(self, npass: int, nhold: int) -> None:
        for kind, words, slots in (("PASS", self.passes, npass), ("HOLD", self.holds, nhold)):
            if words and max(words) >= slots // 64:
                raise ValueError(f"FLASHSIM_{kind}_WORDS requires complete words in this model")


def options() -> Dispatch:
    """Word numbers are hints, never C++ text or replacements for DUT state."""
    def words(name: str) -> tuple[int, ...]:
        value = os.environ.get(name, "")
        if not value:
            return ()
        if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", value):
            raise ValueError(f"{name} must be comma-separated nonnegative indices")
        return tuple(sorted(set(map(int, value.split(",")))))

    def enabled(name: str) -> bool:
        value = os.environ.get(name, "0")
        if value not in ("0", "1"):
            raise ValueError(f"{name} must be 0 or 1")
        return value == "1"

    result = Dispatch(enabled("FLASHSIM_DISPATCH_PROFILE"), words("FLASHSIM_PASS_WORDS"),
                      words("FLASHSIM_HOLD_WORDS"), enabled("FLASHSIM_FILTER_HOLDS"),
                      enabled("FLASHSIM_PACK_PORTS"), enabled("FLASHSIM_SKIP_ZERO_ENABLES"))
    if result.profile and (result.passes or result.holds):
        raise ValueError("collect a dispatch profile with both word lists unset")
    return result


def eligible(picks, pass_bit, drained, regions, consumers) -> dict[int, list[int]]:
    """Reject an entire word for lazy dependencies or backward/self wakes."""
    if not picks:
        return {}
    order = sorted(pass_bit, key=pass_bit.get)
    result = {}
    for word in picks:
        group = order[64 * word:64 * (word + 1)]
        if len(group) != 64 or any(r not in drained for r in group):
            continue
        if any(q in pass_bit and pass_bit[q] <= pass_bit[r]
               for r in group for wire in regions[r] for q in consumers.get(wire, ())):
            continue
        result[word] = group
    return result


def direct_calls(groups: dict[int, list[int]], *, hold: bool) -> list[str]:
    """Preserve the live ascending pass drain and the immutable hold snapshot."""
    if not groups:
        return []
    out = ["        switch (w) {"]
    for word, targets in groups.items():
        out.append(f"          case {word}u:")
        bits = "bits" if hold else f"_p_need[{word}]"
        for start in range(0, 64, 8):
            out.append(f"            if ({bits} & {0xff << start:#x}ull) {{")
            for b in range(start, start + 8):
                mask = f"{1 << b:#x}ull"
                target = targets[b]
                if hold:
                    body = f"++_hc; _nba_h{target}();"
                else:
                    # _pn retains the full existing guard, including all chunks.
                    body = f"{bits} &= ~{mask}; _pn{target}();"
                out.append(f"              if ({bits} & {mask}) {{ {body} }}")
            out.append("            }")
        if hold:
            out.append("            bits = 0;")
        out.append("            break;")
    out.append("        }")
    return out


def counters(npass: int, nhold: int) -> list[str]:
    """Emit a per-instance profile and print two reusable compiler settings."""
    fields = []
    report = ["  void report_dispatch(std::FILE *out, uint64_t minimum = 200000) const {"]
    for kind, size, density in (("pass", npass, 6), ("hold", nhold, 4)):
        if size:
            n = (size + 63) // 64
            fields.append(f"  uint64_t _{kind}_visits[{n}] = {{}}, _{kind}_slots[{n}] = {{}};")
        report.append(f'    std::fputs("FLASHSIM_{kind.upper()}_WORDS=", out);')
        if size >= 64:
            report.extend([
                "    {",
                "      bool first = true;",
                f"      for (unsigned i = 0; i < {size // 64}u; ++i) {{",
                f"        if (_{kind}_visits[i] && _{kind}_slots[i] >= minimum &&",
                f"            _{kind}_slots[i] / _{kind}_visits[i] >= {density}u) {{",
                '          std::fprintf(out, "%s%u", first ? "" : ",", i);',
                "          first = false;",
                "        }",
                "      }",
                "    }",
            ])
        report.append(r"    std::fputc('\n', out);")
    report.extend(["    (void)minimum;", "  }"])
    return fields + report


def guard_zero_enables(cls: str, body: list[str]) -> list[str]:
    """Skip a bank of redundant zero stores in the outlined prepare phase.

    Only this method writes the enable scratch fields and the OR latch.
    The latch starts at zero, so stores cannot read scratch until the first
    active prepare fills it. A zero latch after a write means all enables
    were cleared. If the new bytes are also zero, no port or store would
    run. Check the entire shape before inserting a return. In particular,
    never hoist an enable across a cone evaluation.
    """
    signature = f"void {cls}::_mem_prepare() {{\n"
    if body.count(signature) != 1:
        return body
    start = body.index(signature) + 1
    load = re.compile(r"  __we(\d+) = \(uint8_t\)\(([a-zA-Z_]\w*)\);\n")
    sources = {}
    n = 0
    while start + n < len(body) and (m := load.fullmatch(body[start + n])):
        if m[1] != str(n) or m[2].startswith(("__we", "_we_any")):
            return body
        sources[m[2]] = None
        n += 1
    if n < 64:
        return body
    flags = " | ".join(f"__we{i}" for i in range(n))
    tail = [f"  if ({flags}) {{\n",
            *(f"    if (__we{i}) _mem_port_{i}();\n" for i in range(n)),
            "  }\n", f"  _we_any = ({flags}) ? 1u : 0u;\n", "}\n"]
    if body[start + n:start + n + len(tail)] != tail:
        return body
    current = " |\n      ".join(f"(uint8_t)({s})" for s in sources)
    guard = f"  if (!_we_any && !({current})) return;\n"
    return body[:start] + guard.splitlines(keepends=True) + body[start:]


def specialize_ports(cls: str, body: list[str], settings: Dispatch) -> list[str]:
    if settings.skip_zero_enables:
        body = guard_zero_enables(cls, body)
    if settings.pack_ports:
        body = pack_port_calls(cls, body)
    return body


def pack_port_calls(cls: str, body: list[str]) -> list[str]:
    """Scan only set enables in an ordered, contiguous run of outlined ports.

    The original enable assignments, outer condition and store phase stay in
    place. No previous-enable cache is shared between instances or edges.
    """
    pattern = re.compile(r"    if \(__we(\d+)\) _mem_port_\1\(\);\n")
    sites = [(i, int(m[1])) for i, line in enumerate(body) if (m := pattern.fullmatch(line))]
    if len(sites) < 64:
        return body
    start = sites[0][0]
    n = len(sites)
    if any(pos != start + i or index != i for i, (pos, index) in enumerate(sites)):
        return body
    table = [f"    using PortFn = void ({cls}::*)();",
             "    static const PortFn kPorts[] = {"]
    table.extend(f"      &{cls}::_mem_port_{i}," for i in range(n))
    table.append("    };")
    for base in range(0, n, 64):
        table.append("    {")
        flags = [f"(uint64_t(__we{i} != 0) << {i-base})" for i in range(base, min(base+64, n))]
        table.extend(["      uint64_t enabled = " + " |\n          ".join(flags) + ";",
                      "      while (enabled) {",
                      f"        unsigned port = {base}u + __builtin_ctzll(enabled);",
                      "        enabled &= enabled - 1ull;",
                      "        (this->*kPorts[port])();",
                      "      }",
                      "    }"])
    return body[:start] + [line+"\n" for line in table] + body[start+n:]
