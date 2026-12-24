"""Compare one-shard rescheduling with independent full emissions."""
from __future__ import annotations

import subprocess

import pytest

from flashsim import dispatch, emit
from flashsim.compile import compile_file
from flashsim.dispatch_plan import Plan, isolate, render
from flashsim.test_dispatch import circuit
from flashsim.test_hold_filter import bank


def test_ready_and_hold_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(emit, "_LARGE_WRITES", 8)
    monkeypatch.setattr(emit, "cached_wires", lambda mod, assigns: set(assigns))
    monkeypatch.setenv("FLASHSIM_HOLD_GROUP", "1")
    plan = Plan("ReadyDut")
    header, shards = emit.emit_split_cpp(circuit(145), 4, plan=plan)
    assert (header, shards) == emit.emit_split_cpp(circuit(145), 4)
    assert plan.npass == plan.nhold == 145 and len(plan.eligible) == 2
    (tmp_path / "dut.h").write_text(header)
    for name, body in shards:
        (tmp_path / name).write_text(body)
    plan.save(tmp_path)
    assert Plan.load(tmp_path) == plan

    monkeypatch.setenv("FLASHSIM_DISPATCH_PROFILE", "1")
    profile = tmp_path / "profile.cpp"
    rest = tmp_path / "rest.cpp"
    render(tmp_path, profile, minimum=1, rest=rest)
    exe = tmp_path / "prof"
    subprocess.run(["c++", "-std=c++17", "-O1", profile, rest,
                    *(tmp_path / k for k, _ in shards if k != "dut_0.cpp"),
                    "-x", "c++", "-", "-o", exe], check=True, cwd=tmp_path, text=True,
                   input='#include "dut.h"\nint main(){ ReadyDut d{}; d.reset=1; d.tick(); }\n')
    result = subprocess.run([exe], check=True, capture_output=True, text=True)
    assert result.stderr.splitlines() == ["FLASHSIM_PASS_WORDS=0,1", "FLASHSIM_HOLD_WORDS=0,1"]
    monkeypatch.delenv("FLASHSIM_DISPATCH_PROFILE")
    for line in result.stderr.splitlines():
        key, value = line.split("=")
        monkeypatch.setenv(key, value)
    out = tmp_path / "specialized.cpp"
    render(tmp_path, out)
    hh, native = emit.emit_split_cpp(circuit(145), 4)
    assert hh == header and dict(native) == dict(dict(shards), **{"dut_0.cpp": out.read_text()})
    split = tmp_path / "timed.cpp"
    render(tmp_path, split, rest=tmp_path / "timed-rest.cpp")
    assert isolate(dict(native)["dut_0.cpp"], "ReadyDut") == (split.read_text(), rest.read_text())
    assert (tmp_path / "timed-rest.cpp").read_bytes() == rest.read_bytes()
    with pytest.raises(FileExistsError):
        render(tmp_path, out)
    conflict = tmp_path / "conflict.cpp"
    with pytest.raises(FileExistsError):
        render(tmp_path, conflict, rest=rest)
    assert not conflict.exists()
    with pytest.raises(ValueError, match="outside"):
        render(tmp_path, tmp_path / "dut_more.cpp")
    monkeypatch.setenv("FLASHSIM_PASS_WORDS", "2")
    with pytest.raises(ValueError, match="complete words"):
        render(tmp_path, tmp_path / "wrong.cpp")
    monkeypatch.delenv("FLASHSIM_PASS_WORDS")
    with pytest.raises(ValueError, match="default schedule"):
        emit.emit_split_cpp(circuit(145), 4, plan=Plan("ReadyDut"))
    (tmp_path / "dut_3.cpp").write_text("// changed helper body")
    with pytest.raises(ValueError, match="stale"):
        Plan.load(tmp_path)


def test_reuses_real_hold_masks(monkeypatch):
    def capture(module):
        return emit.emit_split_cpp(module, 3, plan=plan)
    plan = Plan("BankDut")
    with monkeypatch.context() as m:
        m.setattr(emit, "emit_cpp", capture)
        header, shards = bank()
    assert "const uint64_t drop" in plan.mask
    monkeypatch.setenv("FLASHSIM_FILTER_HOLDS", "1")
    monkeypatch.setenv("FLASHSIM_HOLD_WORDS", "0,2")
    hh, native = emit.split_dut_methods(bank(), 3)
    expected = dict(shards)
    expected["dut_0.cpp"] = plan.render(expected["dut_0.cpp"], dispatch.options())
    assert hh == header and dict(native) == expected


def test_sidecar_lifetime_and_guards(tmp_path, monkeypatch):
    source = tmp_path / "Gate.sv"
    source.write_text("""module Gate(input clock, input a, output y);
reg q;
assign y = q;
always @(posedge clock) q <= a;
endmodule
""")
    header = tmp_path / "dut.h"
    monkeypatch.setenv("FLASHSIM_DISPATCH_PLAN", "2")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        compile_file(source, header, frontend="native", split=2)
    monkeypatch.setenv("FLASHSIM_DISPATCH_PLAN", "1")
    with pytest.raises(ValueError, match="explicitly split"):
        compile_file(source, header, frontend="native", split=0)
    compile_file(source, header, frontend="native", split=2)
    assert Plan.load(tmp_path).cls == "GateDut"
    monkeypatch.delenv("FLASHSIM_DISPATCH_PLAN")
    compile_file(source, header, frontend="native", split=2)
    assert not (tmp_path / "dut.dispatch.json").exists()


def test_partition_with_packed_ports():
    prefix = '#include "dut.h"\n\n'
    stable = "void Demo::other() {\n}\n"
    tick = "void Demo::tick_nba() {\n  _nt++;\n}\n"
    ports = ("void Demo::_mem_prepare() {\n" +
             "".join(f"    if (__we{i}) _mem_port_{i}();\n" for i in range(130)) + "}\n")
    original = prefix + stable + tick + ports
    hot, cold = isolate(original, "Demo")
    assert cold == prefix + stable
    assert tick in hot and ports in hot and stable not in hot
    settings = dispatch.Dispatch(False, (), (), False, True)
    plan = Plan("Demo")
    assert "kPorts" in plan.render(hot, settings)
    assert isolate(plan.render(original, settings), "Demo") == (plan.render(hot, settings), cold)
    for invalid in (prefix, prefix + tick + tick, prefix + tick[:-2], stable):
        with pytest.raises(ValueError):
            isolate(invalid, "Demo")
