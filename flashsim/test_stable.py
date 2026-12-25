"""An incorrect profile must never substitute a stale output."""

from itertools import product
import subprocess

import pytest

from flashsim import emit, stable, stable_dispatch as sd
from flashsim.test_dispatch import circuit


def output(name, rhs):
    return f"""  const auto {name}__o = {name};
  {name} = {rhs};
  if ({name} != {name}__o) {{
    _up1 = 1;
  }}
"""


def test_control_dominance_and_old_value():
    text = (
        "  uint8_t local = valid ? payload : 256u;\n" + output("y", "local") + output("z", "y ^ 7u")
    )
    p = stable.recognize(text, dict(valid=8, payload=32, y=32, z=8))
    assert p.guard({"payload": (0.82, 42), "valid": (0.9, 0)}) == {"valid": 0, "y": 0, "z": 7}
    assert p.guard({"valid": (0.97, 1)}) == {}
    assert p.guard({"valid": (0.39, 0)}) == {}
    assert p.guard({"valid": (0.95, 1), "payload": (0.99, 513)}) == {
        "valid": 1,
        "payload": 513,
        "y": 1,
        "z": 6,
    }
    assert p.evaluate({"valid": 0, "y": 1}) == {"y": 0, "z": 7}


@pytest.mark.parametrize(
    "expression,oracle",
    [
        ("a ? b : c ? 7 : 7", lambda a, b, c: b if a else 7),
        ("a & b ^ c | 1u", lambda a, b, c: ((a & b) ^ c) | 1),
        ("a & (b + c)", lambda a, b, c: a & (b + c)),
        ("a != b & c", lambda a, b, c: (a != b) & c),
        ("!(a ^ b) ? c : a & b", lambda a, b, c: c if a == b else a & b),
        ("shr(0xffffffffull, a) & 15u", lambda a, b, c: (0xFFFFFFFF >> a) & 15),
        ("a ? (b ? c : 0) : !b", lambda a, b, c: (c if b else 0) if a else int(not b)),
    ],
)
def test_every_completion_of_partial_facts(expression, oracle):
    p = stable.recognize(output("y", expression), dict(a=8, b=8, c=8, y=8))
    assert p
    tested = 0
    for hints in product((None, 0, 1, 2, 3), repeat=3):
        g = p.guard({k: (0.9, v) for k, v in zip("abc", hints) if v is not None})
        if not g:
            continue
        for values in product(range(4), repeat=3):
            if all(k not in g or g[k] == v for k, v in zip("abc", values)):
                assert g["y"] == oracle(*values)
                tested += 1
    assert tested > 0


@pytest.mark.parametrize(
    "text",
    [
        output("y", "y"),
        output("y", "x++"),
        output("y", "x && 0"),
        output("y", "unknown(x) & 0"),
        output("y", "x ? 0u : ++x"),
        output("y", "x[1]"),
        output("y", "x") + output("y", "1"),
        output("y", "x") + output("x", "1"),
        output("y", "x").replace("!= ", "== "),
        output("y", "x") + "  ++_up2;\n",
        output("y", "x").replace("_up1 = 1;", "unrecognized();"),
        output("y", "x")[:-3],
    ],
)
def test_reject_unknown_effects(text):
    assert stable.recognize(text, dict(y=8, x=8)) is None


def test_extreme_expression_stays_conservative():
    import sys

    expression = " ^ ".join(["x"] * (sys.getrecursionlimit() + 1))
    p = stable.recognize(output("y", expression), dict(y=8, x=8))
    assert not p or not p.guard({"x": (1.0, 0)})


def test_untrusted_selection(tmp_path):
    p = stable.recognize(output("i", "a & b"), dict(i=8, a=8, b=8))
    sites = {5: sd.Site(99, None, p, 2000)}
    profile = tmp_path / "log"
    profile.write_text(
        "banner\nFSStable 5 i 10000 9500 100 9500 0\nFSStable 5 a 10000 9800 100 9800 0\n"
    )
    data = sd.read_profile(profile)
    g = sd.choose(sites, data)
    assert g == {5: {"i": 0, "a": 0}}
    assert sd.choose(sites, data, coverage=0.95) == {}
    assert sd.choose(sites, data, min_calls=10001) == {}
    assert sd.choose(sites, data, max_checks=1) == {}
    assert sd.choose(sites, data, min_bytes=2001) == {}
    assert sd.choose(sites, data, direct_only=True) == {}
    assert "this->i != 0u" in sd.render(sd._CALL, sites, g)
    for forged in (
        {"a": 0, "i": 1},
        {"a": 0},
        {"i": 0},
        {"a": 0, "i": 0, "junk": 0},
        {"a": 0, "i": False},
    ):
        with pytest.raises(ValueError):
            sd.render(sd._CALL, sites, {5: forged})
    profile.write_text(profile.read_text() * 2)
    with pytest.raises(ValueError):
        sd.read_profile(profile)
    profile.write_text("FSStable 5 i 100 110 8 2 3")
    with pytest.raises(ValueError):
        sd.read_profile(profile)


def test_emitted_direct_and_indirect_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(emit, "_LARGE_WRITES", 8)
    monkeypatch.setattr(emit, "cached_wires", lambda mod, assigns: set(assigns))
    monkeypatch.setenv("FLASHSIM_PASS_WORDS", "0")
    monkeypatch.setenv("FLASHSIM_HOLD_GROUP", "1")
    model = tmp_path / "model"
    model.mkdir()
    header, shards = emit.emit_split_cpp(circuit(145), 4)
    (model / "dut.h").write_text(header)
    for name, body in shards:
        (model / name).write_text(body)
    cls, core, sites = sd.inspect(model)
    # The last computation is inline in the header.
    assert len(sites) == 144 and sum(bool(s.direct) for s in sites.values()) == 64
    (model / "main.cpp").write_text(r"""
#include "dut.h"
#include <cstdio>
#include <new>
int main() {
  alignas(ReadyDut) unsigned char buf[sizeof(ReadyDut)]{};
  auto &d = *new (buf) ReadyDut{};
  for(unsigned i=0; i<180; ++i) {
    d.en=i%9>1; d.reset=i%42==0;
    d.data=i%8<5?0:i*7319;
    d.tick();
    if(std::fwrite(buf,sizeof(d),1,stdout)!=1) return 1;
  }
}
""")

    def build(label, source):
        src = tmp_path / (label + ".cpp")
        src.write_text(source)
        others = [x for x in model.glob("*.cpp") if x.name != "dut_0.cpp"]
        exe = tmp_path / label
        subprocess.run(
            ["clang++", "-std=c++17", "-O0", "-I", model, *others, src, "-o", exe], check=True
        )
        return subprocess.run([exe], capture_output=True, check=True)

    base = build("baseline", core)
    trainer = build("instrument", sd.instrument(cls, core, sites))
    assert base.stdout == trainer.stdout
    log = tmp_path / "training"
    log.write_bytes(trainer.stderr)
    profile = sd.read_profile(log)
    assert profile.keys() == sites.keys()
    # Fabricate identical constant inputs at every site, even ones whose
    # actual inputs vary. This deliberately predicts the wrong result.
    fake = {
        i: (10000, {x: (1.0, 0) for x in site.program.inputs | site.program.outputs})
        for i, site in sites.items()
    }
    guards = sd.choose(sites, fake)
    assert len(guards) == len(sites)
    shadow = build("checked", sd.render(core, sites, guards, verify=True))
    counts = [list(map(int, l.split()[1:])) for l in shadow.stderr.splitlines()]
    assert len(counts) == len(sites)
    assert 0 < sum(h for _, n, h in counts) < sum(n for _, n, h in counts)
    optimized = build("guarded", sd.render(core, sites, guards))
    assert base.stdout == shadow.stdout == optimized.stdout
    sd.main([str(model), str(tmp_path / "copy.cpp"), "--profile", str(log), "--min-calls", "1"])
    with pytest.raises(FileExistsError):
        sd.main([str(model), str(tmp_path / "copy.cpp"), "--instrument"])
    with pytest.raises(SystemExit):
        sd.main([str(model), str(model / "new.cpp"), "--instrument"])
    # Reject a changed wrapper and a split body.
    (model / "dut.h").write_text(
        header.replace("    _up0 = 0;", "    _up0 = 1;") + "\nvoid _eager2_1();\n"
    )
    assert sd.inspect(model)[2].keys() == sites.keys() - {0, 2}
