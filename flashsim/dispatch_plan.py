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

        if settings.pack_ports:
            core = "".join(dispatch.pack_port_calls(self.cls, core.splitlines(keepends=True)))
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


def render(root: Path, output: Path, minimum: int = 200000) -> None:
    plan = Plan.load(root)
    core = plan.render((root / "dut_0.cpp").read_text(), dispatch.options(), minimum)
    with output.open("x") as f:
        f.write(core)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="original split model with dut.dispatch.json")
    parser.add_argument("output", type=Path, help="new dispatch translation unit")
    parser.add_argument("--minimum", type=int, default=200000, help="minimum slot visits in profile mode")
    args = parser.parse_args()
    render(args.root, args.output, args.minimum)
