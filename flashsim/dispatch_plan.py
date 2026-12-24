"""Reuse a split DUT's checked scheduling decisions without repeating lowering.

The plan is a compiler artifact containing generated code, like the DUT itself.
Keep the original directory immutable. Only dut_0.cpp varies across schedules.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path

from flashsim import dispatch


def _fingerprint(root: Path) -> dict[str, str]:
    result = {}
    for path in [root / "dut.h", *sorted(root.glob("dut_*.cpp"))]:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        result[path.name] = h.hexdigest()
    if "dut_0.cpp" not in result:
        raise ValueError("missing split dispatch source")
    return result


@dataclass
class Plan:
    cls: str
    npass: int = 0
    nhold: int = 0
    eligible: dict[int, list[int]] = field(default_factory=dict)
    mask: str = ""

    def save(self, root: Path) -> None:
        data = dict(version=1, files=_fingerprint(root), plan=asdict(self))
        (root / "dut.dispatch.json").write_text(json.dumps(data, sort_keys=True) + "\n")

    @classmethod
    def load(cls, root: Path) -> Plan:
        data = json.loads((root / "dut.dispatch.json").read_text())
        if data["version"] != 1 or data["files"] != _fingerprint(root):
            raise ValueError("stale dispatch plan, regenerate the split model")
        plan = data["plan"]
        plan["eligible"] = {int(k): v for k, v in plan["eligible"].items()}
        return cls(**plan)

    def render(self, core: str, settings: dispatch.Dispatch, minimum: int = 200000) -> str:
        """Reproduce native specialization, or instrument one replay worker."""
        settings.validate(self.npass, self.nhold)
        if not 0 <= minimum < 1 << 64:
            raise ValueError("minimum must be a uint64")
        if settings.profile and (settings.passes or settings.holds):
            raise ValueError("profile with word lists unset")

        def before(site: str, lines: list[str]) -> None:
            nonlocal core
            if not lines:
                return
            if core.count(site) != 1:
                raise ValueError(f"expected one split dispatch site: {site.strip()}")
            core = core.replace(site, "".join(line + "\n" for line in lines) + site)

        if settings.pack_ports or settings.skip_zero_enables:
            core = "".join(dispatch.specialize_ports(self.cls, core.splitlines(keepends=True), settings))
        selected = {i: self.eligible[i] for i in settings.passes if i in self.eligible}
        holds = {i: list(range(64*i, 64*i+64)) for i in settings.holds}
        # Method bodies lose two spaces when moved out of the class.
        passes = [s[2:] for s in dispatch.direct_calls(selected, hold=False)]
        snapshot = ["      " + s for s in self.mask.splitlines()] if settings.filter_holds else []
        snapshot += [s[2:] for s in dispatch.direct_calls(holds, hold=True)]
        if settings.profile:
            # Do not change the class layout or share mutable counters between
            # threads. A single-thread replay reports one profile at thread exit.
            before(f"void {self.cls}::tick_nba() {{\n", [
                "#include <cstdio>",
                "namespace {", "struct DispatchCounts {",
                *dispatch.counters(self.npass, self.nhold),
                f"  ~DispatchCounts() {{ report_dispatch(stderr, {minimum}ull); }}",
                "};", "thread_local DispatchCounts dispatch_counts;", "}",
            ])
            if self.npass:
                passes.append("      ++dispatch_counts._pass_visits[w];")
                before("        unsigned i = (w << 6) + b;\n", [
                    f"        if (((w << 6) + b) < {self.npass}u) ++dispatch_counts._pass_slots[w];"])
            if self.nhold:
                snapshot.extend(["      if (bits) ++dispatch_counts._hold_visits[w];",
                                 "      dispatch_counts._hold_slots[w] += __builtin_popcountll(bits);"])
        before("      while ((bits = _p_need[w])) {\n", passes)
        before("      while (bits) {\n        unsigned b = (unsigned)__builtin_ctzll(bits);\n"
               "        bits &= bits - 1ull;\n        _hc++;\n", snapshot)
        return core


def isolate(core: str, cls: str) -> tuple[str, str]:
    """Separate the two schedule-dependent methods before instrumentation.

    Only operate on a pristine split shard. The splitter puts each method's
    final brace in column zero and indents the complete body. No class edits,
    extra calls or preprocessor defines are needed in either translation unit.
    """
    include = '#include "dut.h"\n'
    if not core.startswith(include):
        raise ValueError("expected a split DUT shard")
    hot = [include, "\n"]
    for name in ("tick_nba", "_mem_prepare"):
        signature = f"void {cls}::{name}() {{\n"
        if name == "_mem_prepare" and signature not in core:
            continue
        if core.count(signature) != 1:
            raise ValueError("expected one outlined " + name)
        begin = core.index(signature)
        end = core.find("\n}\n", begin)
        if end == -1 or "\nvoid " in core[begin:end]:
            raise ValueError("unterminated split method " + name)
        end += 3
        hot.extend([core[begin:end], "\n"])
        core = core[:begin] + core[end:]
    return "".join(hot), core


def render(root: Path, output: Path, minimum: int = 200000, *, rest: Path | None = None) -> None:
    for path in (output, rest):
        if path is not None and path.parent.resolve() == root.resolve() and path.match("dut_*.cpp"):
            raise ValueError("write replacement shards outside the input model")
    if rest is not None and (rest.exists() or rest.resolve() == output.resolve()):
        raise FileExistsError(rest)
    plan = Plan.load(root)
    core = (root / "dut_0.cpp").read_text()
    if rest is not None:
        core, stable = isolate(core, plan.cls)
    updated = plan.render(core, dispatch.options(), minimum)
    with output.open("x") as f:
        if rest is not None:
            with rest.open("x") as stream:
                stream.write(stable)
        f.write(updated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="original split model with dut.dispatch.json")
    parser.add_argument("output", type=Path, help="new dispatch translation unit")
    parser.add_argument("--minimum", type=int, default=200000, help="minimum slot visits in profile mode")
    parser.add_argument("--rest", type=Path, help="move unchanged methods to this new source")
    args = parser.parse_args()
    render(args.root, args.output, args.minimum, rest=args.rest)
