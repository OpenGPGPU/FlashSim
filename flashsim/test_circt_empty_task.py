"""Only an explicitly empty, private, void LLHD task can disappear."""
import shutil
import subprocess

import pytest

from flashsim.circt_frontend import CirctError, parse_hw_mlir
from flashsim.compile import compile_file
from flashsim.toolchain import find_bin


TASK = """llhd.coroutine private @stub() {
  llhd.return
}
"""
BODY = """hw.module @Top(in %clk : i1, in %enable : i1, out q : i1) {
  %true = hw.constant true
  llhd.process {
    cf.br ^wait
  ^wait:
    llhd.wait (%clk : i1), ^edge(%clk : i1)
  ^edge(%prev: i1):
    %low = comb.xor bin %prev, %true : i1
    %rise = comb.and bin %low, %clk : i1
    cf.cond_br %rise, ^gate, ^wait
  ^gate:
    cf.cond_br %enable, ^call, ^wait
  ^call:
    llhd.call_coroutine @stub() : () -> ()
    cf.br ^wait
  }
  hw.output %enable : i1
}
"""


@pytest.mark.parametrize("text", [BODY + TASK, TASK + BODY])
def test_empty_definition_may_follow_use(text):
    model = parse_hw_mlir(text)
    assert not model.always.body and not model.assertions and not model.clocked_processes
    assert any(a.lhs == "q" and a.rhs.name == "enable" for a in model.assigns)


@pytest.mark.parametrize("text", [
    BODY,
    BODY + TASK + TASK,
    BODY + TASK.replace("private ", ""),
    BODY + TASK.replace("llhd.return", "sim.terminate failure\n  llhd.return"),
    BODY + TASK.replace("@stub()", "@stub(%v: i1)"),
    BODY.replace("@stub()", "@stub(%enable)") + TASK,
    BODY.replace("@stub()", "@other()") + TASK,
    BODY.replace("^gate, ^wait", "^gate, ^call") + TASK,
    BODY.replace("  }\n  hw.output", "  ^hidden:\n    sim.terminate failure\n"
                 "    cf.br ^wait\n  }\n  hw.output") + TASK,
])
def test_reject_unknown_effects_signatures_and_invalid_control(text):
    with pytest.raises(CirctError):
        parse_hw_mlir(text)


def test_empty_task_preserves_writes_and_live_check(tmp_path):
    if not find_bin("circt-verilog") or not shutil.which("c++"):
        pytest.skip("requires circt-verilog and a C++ compiler")
    rtl = tmp_path / "Top.sv"
    rtl.write_text("""
module Top(input clk, reset, enable, bad, output reg [7:0] q);
  task automatic optional_check;
    begin end
  endtask
  always @(posedge clk)
    if (enable) optional_check;
  always @(posedge clk) begin
    if (reset) q <= 0;
    else if (enable) begin
      optional_check;
      q <= q + 1;
    end
    if (bad) $fatal(1, "kept");
  end
endmodule
""")
    model = compile_file(rtl, tmp_path / "dut.h", frontend="circt", assertions=True)
    assert len(model.assertions) == 1
    source = tmp_path / "test.cpp"
    source.write_text("""
#include "dut.h"
int main() {
    TopDut d;
    d.reset = 1; d.tick(); d.reset = 0;
    d.enable = 1; d.tick(); d.tick();
    d.enable = 0; d.tick(); d.eval_q();
    if (d.q != 2) return 1;
    d.bad = 1; d.enable = 1;
    try { d.tick(); }
    catch (const std::exception &e) {
        d.eval_q();
        return d.q != 2 || std::string(e.what()).find("kept") == std::string::npos;
    }
    return 2;
}
""")
    exe = tmp_path / "test"
    subprocess.run(["c++", "-std=c++17", source, "-o", exe], check=True)
    subprocess.run([exe], check=True)
