"""Profile and bypass provably redundant calls in a generated split dispatcher."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

from flashsim import stable

_CALL = "              (this->*kPasses[i])();"
_DIRECT = re.compile(r"\b_pn(\d+)\(\);")
_ENTRY = re.compile(
    r"^  void _pn(\d+)\(\) \{\n"
    r"    if \(_eg\1 == _pg\[(\d+)\]\) return;\n"
    r"    _eg\1 = _pg\[\2\];\n"
    r"    if \(_ed\1 == _pg\[(\d+)\] && !_up\1\) return;\n"
    r"    _ed\1 = _pg\[\3\];\n"
    r"    _up\1 = 0;\n"
    r"    _eager\1_0\(\);\n  \}$",
    re.M,
)


@dataclass(frozen=True)
class Site:
    region: int
    direct: tuple[int, int] | None
    program: stable.Pass
    length: int


def inspect(root: Path):
    core = (root / "dut_0.cpp").read_text()
    header = (root / "dut.h").read_text()
    (cls,) = re.findall(r"^void (\w+)::tick_nba\(\) \{$", core, re.M)
    if core.count(_CALL) != 1 or "FSStable" in header or "FSStable" in core:
        raise ValueError("expected an uninstrumented split pass dispatcher")
    start = "  static const PassFn kPasses[] = {\n"
    if core.count(start) != 1:
        raise ValueError("expected one pass table")
    table = core.split(start)[1].split("\n  };")[0]
    regions = []
    for line in table.splitlines():
        match = re.fullmatch("    &" + cls + r"::_eager(\d+)_0,?", line)
        if not match:
            raise ValueError("expected drained eager passes")
        regions.append(int(match[1]))
    slots = {n: i for i, n in enumerate(regions)}
    if len(slots) != len(regions):
        raise ValueError("duplicate region")
    direct = {int(n) for n in _DIRECT.findall(core)}
    entry = {int(n): (int(a), int(b)) for n, a, b in _ENTRY.findall(header)}
    more = set(map(int, re.findall(r"\bvoid _eager(\d+)_[1-9]\d*\(", header)))
    widths = {
        name: int(w)
        for w, name in re.findall(r"^  uint(8|16|32|64)_t (\w+)(?: = 0)?;$", header, re.M)
    }
    if widths.keys() & {"fs_stable", "fs_stable_check"}:
        raise ValueError("reserved instrumentation name")
    # Never shortcut an extra chunk. Only a recognized direct wrapper can
    # be expanded with its original staleness tests and writes.
    # If FlashSim changes a shift helper, reconsider its semantics first.
    shifts = {
        fn: f"static inline uint32_t {fn}(uint32_t x, uint32_t n) {{\n"
        f"  return n >= 32u ? 0u : (x {op} n);\n}}" in header
        for fn, op in (("shr", ">>"), ("shl", "<<"))
    }
    pattern = re.compile("^void " + cls + r"::_eager(\d+)_0\(\) \{\n(.*?)^\}", re.M | re.S)
    sites = {}
    seen = set()
    for file in sorted(root.glob("dut_*.cpp")):
        for m in pattern.finditer(file.read_text()):
            n = int(m[1])
            if n not in slots or n in more or (n in direct and n not in entry):
                continue
            if n in seen:
                raise ValueError("duplicate pass definition")
            seen.add(n)
            if any(
                not known and re.search(r"\b" + fn + r"\s*\(", m[2]) for fn, known in shifts.items()
            ):
                continue
            program = stable.recognize(m[2], widths)
            if program:
                sites[slots[n]] = Site(n, entry[n] if n in direct else None, program, len(m[2]))
    return cls, core, dict(sorted(sites.items()))


def read_profile(path: Path):
    result = {}
    for line in path.read_text().splitlines():
        if not line.startswith("FSStable "):
            continue
        _, slot, name, *nums = line.split()
        n, z, o, s, f = map(int, nums)
        if not (0 < n and 0 <= z <= z + o <= n and 0 < s <= n and 0 <= f < 1 << 64):
            raise ValueError("invalid sample")
        calls, fields = result.setdefault(int(slot), (n, {}))
        if n != calls or name in fields:
            raise ValueError("inconsistent or duplicate samples")
        fields[name] = max((z / n, 0), (o / n, 1), (s / n, f))
    if not result:
        raise ValueError("missing FSStable samples")
    return result


def choose(
    sites, profile, *, min_calls=3500, coverage=0.80, max_checks=10, min_bytes=0, direct_only=False
):
    if min_calls < 1 or not 0 <= coverage <= 1 or max_checks < 1 or min_bytes < 0:
        raise ValueError("invalid stable output selection limits")
    chosen = {}
    for i, site in sites.items():
        if i not in profile or (direct_only and not site.direct) or site.length < min_bytes:
            continue
        calls, fields = profile[i]
        if calls < min_calls:
            continue
        g = site.program.guard(fields)
        if not g or len(g) > max_checks:
            continue
        if any(k not in fields or fields[k][1] != v for k, v in g.items()):
            continue
        # Union bound on failed comparisons, used only as a cost hint.
        if 1 - sum(1 - fields[k][0] for k in sorted(g)) >= coverage:
            chosen[i] = g
    return chosen


def _expand(n, a, b, call):
    return (
        f"if (_eg{n} != _pg[{a}]) {{ _eg{n} = _pg[{a}]; "
        f"if (_ed{n} != _pg[{b}] || _up{n}) {{ _ed{n} = _pg[{b}]; _up{n} = 0; {call} }} }}"
    )


def _rewrite(core, sites, calls):
    direct = {}
    switch = []
    for i, call in sorted(calls.items()):
        site = sites[i]
        n = site.region
        if site.direct:
            direct[n] = _expand(n, *site.direct, call)
        else:
            switch.append(f"                case {i}u: {call} break;")
    core = _DIRECT.sub(lambda m: direct.get(int(m[1]), m[0]), core)
    if switch:
        core = core.replace(
            _CALL,
            "              switch (i) {\n"
            + "\n".join(switch)
            + "\n                default: (this->*kPasses[i])(); break;\n              }",
        )
    return core


def _compare(name, value):
    # DUT signals can share a name with locals in the scheduler or verifier.
    if name in {
        "i",
        "w",
        "si",
        "sw",
        "sw_bits",
        "bits",
        "b",
        "guard",
        "row",
        "kPasses",
        "kPassGuards",
    }:
        name = "this->" + name
    return f"({name} != {value}u)"


def render(core, sites, guards, *, verify=False):
    calls = {}
    for i, g in guards.items():
        site = sites[i]
        # Validate named operands before producing source, even for callers
        # supplying a saved selection instead of running choose().
        if not (
            site.program.outputs <= g.keys() <= site.program.inputs | site.program.outputs
            and all(type(v) is int and 0 <= v <= 0xFFFFFFFF for v in g.values())
            and site.program.evaluate(g) == {k: g[k] for k in site.program.outputs}
        ):
            raise ValueError("unproved output guard")
        test = " | ".join(_compare(s, val) for s, val in sorted(g.items()))
        run = f"_eager{site.region}_0();"
        if verify:
            post = " | ".join(_compare(s, g[s]) for s in sorted(site.program.outputs))
            calls[i] = (
                f"{{ auto &row = fs_stable_check.rows[{i}]; ++row.visits; "
                f"if ({test}) {{ {run} }} else {{ ++row.hits; {run} "
                f"if ({post}) std::abort(); }} }}"
            )
        else:
            calls[i] = f"if ({test}) {run}"
    if verify and calls:
        core = _prelude(core, _CHECK.replace("@NUM@", str(max(calls) + 1)))
    return _rewrite(core, sites, calls)


def _prelude(core, source):
    anchor = '#include "dut.h"'
    if core.count(anchor) != 1:
        raise ValueError("expected one DUT header")
    return core.replace(anchor, anchor + "\n" + source)


_CHECK = r"""
#include <cstdio>
#include <cstdlib>
namespace {
struct FSStableCheck {
  struct Counter { unsigned long long visits, hits; };
  Counter rows[@NUM@]{};
  ~FSStableCheck() {
    for (unsigned i=0; i<@NUM@; ++i) {
      const auto &r = rows[i];
      if (r.visits)
        std::fprintf(stderr, "FSStableCheck %u %llu %llu\n", i, r.visits, r.hits);
    }
  }
};
thread_local FSStableCheck fs_stable_check;
}
"""


_SAMPLE = r"""
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <vector>
namespace {
struct FSStableField { unsigned id; const char *name; size_t offset, bytes; };
static const FSStableField fields[] = {
@FIELDS@
};
static const unsigned starts[] = {@STARTS@};
template<class T> T fs_load(const unsigned char *p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
struct FSStableSamples {
  struct Row { unsigned long long n=0, zeros=0, ones=0, same=0, first=0; };
  std::vector<Row> rows;
  FSStableSamples() : rows(sizeof(fields)/sizeof(fields[0])) {}
  void sample(unsigned id, const @DUT@ *dut) {
    if (id >= @LIMIT@) return;
    for (unsigned i=starts[id]; i<starts[id+1]; ++i) {
      auto &r = rows[i];
      const auto *p = reinterpret_cast<const unsigned char *>(dut) + fields[i].offset;
      uint64_t v;
      switch (fields[i].bytes) {
        case 1: v = *p; break;
        case 2: v = fs_load<uint16_t>(p); break;
        case 4: v = fs_load<uint32_t>(p); break;
        default: v = fs_load<uint64_t>(p); break;
      }
      if (!r.n++) r.first = v;
      r.zeros += v==0; r.ones += v==1; r.same += v==r.first;
    }
  }
  ~FSStableSamples() {
    for (unsigned i=0; i<rows.size(); ++i) {
      const auto &r = rows[i];
      if (r.n)
        std::fprintf(stderr, "FSStable %u %s %llu %llu %llu %llu %llu\n",
                     fields[i].id, fields[i].name, r.n, r.zeros, r.ones, r.same, r.first);
    }
  }
};
thread_local FSStableSamples fs_stable;
}
"""


def instrument(cls, core, sites):
    """Measure inputs and old outputs immediately before actual calls."""
    if not sites:
        raise ValueError("no recognized scalar passes")
    refs = []
    starts = []
    calls = {}
    for i in range(max(sites) + 1):
        starts.append(len(refs))
        if i not in sites:
            continue
        site = sites[i]
        for name in sorted(site.program.inputs | site.program.outputs):
            refs.append(f'  {{{i}, "{name}", offsetof({cls}, {name}), sizeof({cls}::{name})}},')
        if site.direct:
            calls[i] = f"fs_stable.sample({i}, this); _eager{site.region}_0();"
    starts.append(len(refs))
    code = (
        _SAMPLE.replace("@FIELDS@", "\n".join(refs))
        .replace("@STARTS@", ",".join(map(str, starts)))
        .replace("@DUT@", cls)
        .replace("@LIMIT@", str(max(sites) + 1))
    )
    core = _rewrite(core, sites, calls)
    return _prelude(core.replace(_CALL, "              fs_stable.sample(i, this);\n" + _CALL), code)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="unmodified split model directory")
    parser.add_argument("output", type=Path, help="new dispatch shard outside the model")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--instrument", action="store_true")
    mode.add_argument("--profile", type=Path, help="single-threaded training run stderr")
    parser.add_argument(
        "--verify", action="store_true", help="run every guarded call and check predictions"
    )
    parser.add_argument("--min-calls", type=int, default=3500)
    parser.add_argument("--coverage", type=float, default=0.8)
    parser.add_argument("--min-bytes", type=int, default=0)
    parser.add_argument("--max-checks", type=int, default=10)
    parser.add_argument("--direct-only", action="store_true")
    args = parser.parse_args(argv)
    if args.instrument and args.verify:
        parser.error("--verify requires --profile")
    if args.output.resolve().is_relative_to(args.model.resolve()):
        parser.error("use a separate output directory")
    cls, core, sites = inspect(args.model)
    if args.instrument:
        result = instrument(cls, core, sites)
    else:
        guards = choose(
            sites,
            read_profile(args.profile),
            min_calls=args.min_calls,
            coverage=args.coverage,
            min_bytes=args.min_bytes,
            max_checks=args.max_checks,
            direct_only=args.direct_only,
        )
        result = render(core, sites, guards, verify=args.verify)
        print(f"{len(guards)} guarded passes out of {len(sites)} recognized")
    with args.output.open("x") as f:
        f.write(result)


if __name__ == "__main__":
    main()
