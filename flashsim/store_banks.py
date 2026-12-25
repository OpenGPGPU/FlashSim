"""Carry a transient write-bank summary across a split DUT's commit.

Use on matching, trusted FlashSim shards only. The generated prepare helper
owns the enable bytes, port helpers evaluate addresses and data, and only
store helpers modify memories. The original helper ABI stays intact.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from flashsim.dispatch import pack_port_calls


def _region(text: str, signature: str) -> str:
    marker = signature + " {\n"
    if text.count(marker) != 1:
        raise ValueError(f"expected one definition of {signature}")
    start = text.index(marker)
    return text[start : text.index("\n}\n", start) + 3]


def _check(core: str, stable: str, header: str) -> tuple[str, list[str]]:
    match = re.search(r"^void (\w+)::tick_nba\(\) \{$", core, re.MULTILINE)
    if not match:
        raise ValueError("expected split tick_nba")
    cls = match[1]
    init = f"  {cls}() {{\n    memset(static_cast<void*>(this), 0, sizeof(*this));\n"
    if header.count(init) != 1:
        raise ValueError("need zero-initialized write enables")
    ctor = header.split(init, 1)[1].split("\n  }", 1)[0]
    if re.search(r"\b(?:__we\d+|_we_any)\b", ctor):
        raise ValueError("nonzero enable initializer")
    prepare = f"void {cls}::_mem_prepare()"
    original = _region(core, prepare)
    sources = re.findall(r"^  __we\d+ = \(uint8_t\)\(([a-zA-Z_]\w*)\);$", original, re.MULTILINE)
    n = len(sources)
    if not 64 <= n <= 2048 or any(s.startswith(("__we", "_we_any")) for s in sources):
        raise ValueError("need 64..2048 simple independent enable loads")
    fields = set(re.findall(r"^  uint8_t (\w+);$", header, re.MULTILINE))
    if not fields.issuperset([*sources, "_we_any", *(f"__we{i}" for i in range(n))]):
        raise ValueError("expected byte fields in the matching DUT declaration")
    flags = " | ".join(f"__we{i}" for i in range(n))
    plain = [
        prepare + " {\n",
        *(f"  __we{i} = (uint8_t)({s});\n" for i, s in enumerate(sources)),
        f"  if ({flags}) {{\n",
        *(f"    if (__we{i}) _mem_port_{i}();\n" for i in range(n)),
        "  }\n",
        f"  _we_any = ({flags}) ? 1u : 0u;\n",
        "}\n",
    ]
    if original not in ("".join(plain), "".join(pack_port_calls(cls, plain))):
        raise ValueError("unsupported write preparation")
    store = f"void {cls}::_mem_store()"
    expected = [store + " {\n"]
    for base in range(0, n, 32):
        cond = " || ".join(f"__we{i}" for i in range(base, min(n, base + 32)))
        expected.append(f"    if ({cond}) _mem_store_part_{base // 32}();\n")
    if _region(stable, store) != "".join(expected) + "}\n":
        raise ValueError("unsupported write-bank order")
    return cls, sources


_PREPARE = "  if (_demand || _we_any) _mem_prepare();\n"
_COMMIT = (
    r"(?:  if \(_nw\) _commit\(\);(?: else _bep\+\+;)?\n)?(?:  if \(_ac_any\) _commit_ac\(\);\n)?"
)
_STORE = "  if (_we_any) _mem_store();\n"


def render(core: str, stable: str, header: str) -> str:
    """Specialize only tick_nba. Reject unfamiliar shapes instead of guessing."""
    cls, sources = _check(core, stable, header)
    tick = _region(core, f"void {cls}::tick_nba()")
    tail = tick[tick.rfind(_PREPARE) :]
    match = re.fullmatch(
        re.escape(_PREPARE) + "(" + _COMMIT + ")" + re.escape(_STORE + "}\n"), tail
    )
    if not match or tick.count(_PREPARE) != 1 or "_fs_banks" in tick or "_fs_banks" in header:
        raise ValueError("unsupported commit sequence")
    n = len(sources)
    groups = [range(i, min(n, i + 32)) for i in range(0, n, 32)]
    # A zero latch implies every scratch byte is zero, initially by the
    # constructor and then by the previous preparation. On the first edge
    # after ANY write, refresh even inactive banks to remove stale enables.
    lines = [
        "  uint64_t _fs_banks = 0;",
        "  if (_demand || _we_any) {",
        "    _fs_banks = [this]() __attribute__((noinline)) -> uint64_t {",
        f"      using PortFn = void ({cls}::*)();",
        "      static const PortFn ports[] = {",
        *(f"        &{cls}::_mem_port_{i}," for i in range(n)),
        "      };",
        "      uint64_t banks = 0;",
    ]
    for j, group in enumerate(groups):
        distinct = dict.fromkeys(sources[i] for i in group)
        any_byte = " |\n          ".join(f"(uint8_t)(this->{s})" for s in distinct)
        lines += [
            f"      const bool live{j} = ({any_byte}) != 0;",
            f"      if (_we_any || live{j}) {{",
            *(f"        __we{i} = (uint8_t)(this->{sources[i]});" for i in group),
            "      }",
            f"      if (live{j}) banks |= 1ull << {j};",
        ]
    # Take the entire snapshot before executing any address/data helper.
    for j, group in enumerate(groups):
        bits = " |\n            ".join(f"(uint32_t(__we{i} != 0) << {i % 32})" for i in group)
        lines += [
            f"      if (live{j}) {{",
            f"        uint32_t mask = {bits};",
            "        while (mask) {",
            f"          const unsigned index = {group.start}u + __builtin_ctz(mask);",
            "          mask &= mask - 1u;",
            "          const auto port = ports[index];",
            "          (this->*port)();",
            "        }",
            "      }",
        ]
    lines += [
        "      _we_any = banks != 0;",
        "      return banks;",
        "    }();",
        "  }",
        *match[1].splitlines(),
        "  if (_fs_banks) {",
        *(f"    if (_fs_banks & (1ull << {j})) _mem_store_part_{j}();" for j in range(len(groups))),
        "  }",
        "}",
    ]
    return core.replace(tick, tick[: -len(tail)] + "\n".join(lines) + "\n", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path, help="isolated dispatch translation unit")
    parser.add_argument("helpers", type=Path, help="directory with dut.h and dut_stable.cpp")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = render(
        args.core.read_text(),
        (args.helpers / "dut_stable.cpp").read_text(),
        (args.helpers / "dut.h").read_text(),
    )
    with args.output.open("x") as f:
        f.write(text)


if __name__ == "__main__":
    main()
