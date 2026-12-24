"""Exercise emitted profile settings, ready cascades and snapshot hold calls."""
from __future__ import annotations

import subprocess

import pytest

from flashsim import dispatch, emit, experiment
from flashsim.ir import AlwaysFF, Assign, BinOp, Const, Id, If, Module, NbAssign, Signal


def circuit(n):
    signals = {s: Signal(s, w, "input") for s, w in
               (("clock", 1), ("reset", 1), ("en", 1), ("data", 32))}
    assignments, stmts = [], []
    for i in range(n):
        reg = f"r{i}"
        wire = f"stage{i}_value"
        signals[reg] = Signal(reg, 32, "reg")
        signals[wire] = Signal(wire, 32, "wire")
        prev = f"stage{i-1}_value" if i else "data"
        assignments.append(Assign(wire, BinOp("^", Id(prev), Id(reg))))
        stmts.append(If(Id("reset"), [NbAssign(reg, Const(0, 32))], [
            If(Id("en"), [NbAssign(reg, BinOp("+", Id(wire), Const(i+1, 32)))])
        ]))
    return Module("Ready", signals, assignments, AlwaysFF("clock", stmts),
                  ["clock", "reset", "en", "data"])


def test_profile_and_rebuild_preserve_every_edge(tmp_path, monkeypatch):
    monkeypatch.setattr(emit, "_LARGE_WRITES", 8)
    monkeypatch.setattr(emit, "cached_wires", lambda mod, assigns: set(assigns))
    monkeypatch.setenv("FLASHSIM_HOLD_GROUP", "1")
    for key in ("FLASHSIM_DISPATCH_PROFILE", "FLASHSIM_PASS_WORDS", "FLASHSIM_HOLD_WORDS"):
        monkeypatch.delenv(key, raising=False)

    def run(label, split=False):
        source = emit.emit_cpp(circuit(145))
        root = tmp_path / label
        root.mkdir()
        sources = [root / "test.cpp"]
        if split:
            assert "_pn0();" in source and "++_hc; _nba_h0();" in source
            source, shards = emit.split_dut_methods(source, 2)
            for name, content in shards:
                sources.append(root / name)
                sources[-1].write_text(content)
        (root / "dut.h").write_text(source)
        sources[0].write_text(r'''
#include "dut.h"
#include <cstdio>
#include <new>
int main() {
    alignas(ReadyDut) unsigned char buf[sizeof(ReadyDut)]{};
    auto &d = *new (buf) ReadyDut{};
    for (unsigned t=0; t<600; ++t) {
        d.en = t%11 > 2;
        d.data = (t/4)*415009u;
        d.reset = (t==0 || t==371);
        d.tick();
#ifdef FLASHSIM_HAS_DISPATCH_PROFILE
        if (t==0) d.report_dispatch(stderr, 1);
#else
        if (std::fwrite(buf, sizeof(d), 1, stdout)!=1) return 1;
#endif
    }
#ifdef FLASHSIM_HAS_DISPATCH_PROFILE
    d.report_dispatch(stderr);
    return d._hold_slots[0]+d._hold_slots[1]+d._hold_slots[2]!=d._hc;
#endif
}
''')
        exe = root / "test"
        subprocess.run(["clang++", "-std=c++17", "-O1", *sources, "-o", exe], check=True)
        return subprocess.run([exe], capture_output=True, check=True)

    baseline = run("ordinary")
    monkeypatch.setenv("FLASHSIM_DISPATCH_PROFILE", "1")
    profile = run("profile")
    settings = profile.stderr.decode().splitlines()
    assert settings == ["FLASHSIM_PASS_WORDS=0,1", "FLASHSIM_HOLD_WORDS=0,1",
                        "FLASHSIM_PASS_WORDS=", "FLASHSIM_HOLD_WORDS="]
    monkeypatch.delenv("FLASHSIM_DISPATCH_PROFILE")
    for line in settings[:2]:
        key, value = line.split("=")
        monkeypatch.setenv(key, value)
    fast = run("specialized", split=True)
    assert baseline.stdout and baseline.stdout == fast.stdout


def test_incomplete_and_out_of_order_regions():
    passes = {2*i: i for i in range(64)}
    regions = [[str(i)] for i in range(128)]
    drained = set(passes)
    ok = {"0": [2], "2": [6], "6": [127]}
    assert dispatch.eligible([0], passes, drained, regions, ok) == {0: list(passes)}
    assert not dispatch.eligible([0], passes, drained-{6}, regions, ok)
    for target in (0, 6):
        assert not dispatch.eligible([0], passes, drained, regions, {"6": [target]})


def test_dispatch_options_invalidate_reuse(monkeypatch):
    for key in ("FLASHSIM_DISPATCH_PROFILE", "FLASHSIM_PASS_WORDS", "FLASHSIM_HOLD_WORDS"):
        monkeypatch.delenv(key, raising=False)
    old = experiment._emit_options()
    for env in ("FLASHSIM_PASS_WORDS", "FLASHSIM_HOLD_WORDS"):
        for bad in ("1,", "-1", "1.0", "pass", "1 2"):
            monkeypatch.setenv(env, bad)
            with pytest.raises(ValueError, match=env):
                dispatch.options()
        monkeypatch.setenv(env, "1,0,1")
        assert old != experiment._emit_options()
        dispatch.options().validate(128, 128)
        with pytest.raises(ValueError, match=env):
            dispatch.options().validate(127, 127)
        monkeypatch.setenv("FLASHSIM_DISPATCH_PROFILE", "1")
        with pytest.raises(ValueError, match="unset"):
            dispatch.options()
        monkeypatch.delenv(env)
        assert old != experiment._emit_options()
        monkeypatch.delenv("FLASHSIM_DISPATCH_PROFILE")
    monkeypatch.setenv("FLASHSIM_DISPATCH_PROFILE", "2")
    with pytest.raises(ValueError, match="FLASHSIM_DISPATCH_PROFILE"):
        dispatch.options()


def test_zero_enable_guard_is_opt_in_and_invalidates_reuse(monkeypatch):
    name = "FLASHSIM_SKIP_ZERO_ENABLES"
    monkeypatch.delenv(name, raising=False)
    original = experiment._emit_options()
    assert not original["skip_zero_enables"]
    monkeypatch.setenv(name, "1")
    assert experiment._emit_options() == dict(original, skip_zero_enables=True)
    monkeypatch.setenv(name, "true")
    with pytest.raises(ValueError, match=name):
        dispatch.options()


def test_unconditional_demand_dominates_only_later_calls():
    call = "    if (_eg4 != _pg[2]) _eager4();"
    inner = "  " + call
    branch = ["    if (a) {", inner, "    }"]
    assert emit._drop_dominated_eager_calls(branch + [call, call] + branch) == (
        branch + [call, branch[0], branch[-1]])
    assert emit._drop_dominated_eager_calls([call]) == [call]
