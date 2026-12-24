"""Coverage for conservative coarsening of exact leaf-set passes."""
import re
import shutil
import subprocess

import pytest

from flashsim import emit, experiment
from flashsim.ir import AlwaysFF, Assign, BinOp, Id, Module, NbAssign, Signal


def test_preserves_atomic_passes_and_dependency_order():
    groups = [["a"], ["b"], ["c", "d", "e"], ["f"]]
    deps = {"b": ["a"], "d": ["b", "c"], "f": ["a", "d"]}
    assert emit._batch_eager_passes(groups, deps, 2) == [["a", "b"], ["c", "d", "e"], ["f"]]
    assert groups[0] == ["a"]
    for dep in ("a", "f", "missing"):
        with pytest.raises(ValueError, match="dependency order"):
            emit._batch_eager_passes(groups, {"a": [dep]}, 16)


@pytest.mark.parametrize("value", ["bad", "-1", "", "1.5", " 2"])
def test_invalid_size(monkeypatch, value):
    monkeypatch.setenv("FLASHSIM_EAGER_BATCH", value)
    with pytest.raises(ValueError, match="nonnegative"):
        emit._eager_batch_size()


def test_reuse_tracks_actual_emission_settings(monkeypatch, tmp_path):
    rtl, dut = tmp_path / "top.v", tmp_path / "dut.h"
    rtl.write_text("// placeholder")
    dut.write_text("// generated")
    monkeypatch.setenv("FLASHSIM_EAGER_BATCH", "0")
    experiment._record_emit_options(dut)
    assert experiment._compiled_dut_fresh(rtl, dut)
    monkeypatch.setenv("FLASHSIM_EAGER_BATCH", "8")
    assert not experiment._compiled_dut_fresh(rtl, dut)
    for name, value in [("_EAGER", False), ("_EAGER_SPLIT", False),
                        ("_EAGER_KEY_RE", re.compile("x"))]:
        with monkeypatch.context() as context:
            context.setattr(emit, name, value)
            with pytest.raises(ValueError, match="requires"):
                emit._eager_batch_size()
            context.setenv("FLASHSIM_EAGER_BATCH", "0")
            assert not experiment._compiled_dut_fresh(rtl, dut)


def _design(n):
    signals = {"clk": Signal("clk", 1, "input"), "out": Signal("out", 8, "output")}
    ports, assigns, body = ["clk", "out"], [], []
    for i in range(n):
        x, w, q = f"x{i}", f"w{i}", f"q{i}"
        ports.append(x)
        signals[x] = Signal(x, 8, "input")
        signals[w] = Signal(w, 8, "wire")
        signals[q] = Signal(q, 8, "reg")
        prior = Id(f"w{i-1}") if i % 13 else Id(q)
        assigns.append(Assign(w, BinOp("^", Id(x), prior)))
        body.append(NbAssign(q, Id(w)))
    assigns.append(Assign("out", BinOp("^", Id("q1"), Id(f"w{n-1}"))))
    return Module("Batch", signals, assigns, AlwaysFF("clk", body), ports)


@pytest.mark.parametrize("n", [143, 260])
def test_lazy_output_and_nba_with_independent_leaf_changes(monkeypatch, tmp_path, n):
    if not shutil.which("c++"):
        pytest.skip("requires a C++ compiler")
    design = _design(n)
    monkeypatch.delenv("FLASHSIM_EAGER_BATCH", raising=False)
    default = emit.emit_cpp(design)
    monkeypatch.setenv("FLASHSIM_EAGER_BATCH", "0")
    assert default == emit.emit_cpp(design)
    monkeypatch.setenv("FLASHSIM_EAGER_BATCH", "16")
    model = emit.emit_cpp(design)
    assert 0 < model.count("void _eager") < default.count("void _eager")
    (tmp_path / "dut.h").write_text(model)
    set_inputs = "".join(f"d.x{i}=x[{i}];" for i in range(n))
    compare = "".join(f"if(d.q{i}!=q[{i}]) return 2;" for i in range(n))
    source = tmp_path / "test.cpp"
    source.write_text(f"""
#include "dut.h"
int main() {{
    BatchDut d;
    constexpr int n={n};
    uint8_t x[n]={{}}, q[n]={{}}, w[n]={{}};
    for (unsigned t=0;t<1400;t++) {{
        x[(t*31)%n] ^= (t%5) ? (t*7+1) : 0;
        {set_inputs}
        for (int i=0;i<n;i++) w[i]=x[i]^(i%13 ? w[i-1] : q[i]);
        if(t%3) {{
            d.poke_inputs(); d.eval_out();
            if(d.out!=(q[1]^w[n-1])) return 1;
        }}
        d.tick();
        memcpy(q,w,sizeof(q));
        {compare}
    }}
}}
""")
    exe = tmp_path / "check"
    subprocess.run(["c++", "-std=c++17", "-O1", source, "-o", exe], check=True)
    subprocess.run([exe], check=True)
