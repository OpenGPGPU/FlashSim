"""Scalar and limb-backed slices must have exactly their declared width."""

from __future__ import annotations

import subprocess

from flashsim.emit import emit_cpp
from flashsim.ir import AlwaysFF, Assign, BinOp, Const, Extract, Id, Module, NbAssign, Signal


def test_64_bit_slice_discards_upper_bits_before_comparison(tmp_path) -> None:
    # A 64-bit destination would hide the bug. Compare the slice inline, as
    # in the low-word occupancy check of an 82-bit priority encoder.
    signals = {
        "clock": Signal("clock", 1, "input"),
        "bits": Signal("bits", 82, "input"),
        "low": Signal("low", 1, "output"),
        "shifted": Signal("shifted", 1, "output"),
    }
    mod = Module(
        name="SliceFlags",
        signals=signals,
        assigns=[Assign(name, BinOp("!=", Extract(Id("bits"), offset, 64), Const(0, 64)))
                 for name, offset in (("low", 0), ("shifted", 17))],
        always=AlwaysFF("clock", []),
        ports=list(signals),
    )
    (tmp_path / "dut.h").write_text(emit_cpp(mod))
    (tmp_path / "check.cpp").write_text("""
#include "dut.h"
int main() {
  SliceFlagsDut d;
  for (int bit = 0; bit < 82; ++bit) {
    d.bits = (unsigned __int128)1 << bit;
    d.poke_inputs();
    d.eval_low();
    d.eval_shifted();
    if (d.low != (bit < 64)) return 1;
    if (d.shifted != (bit >= 17 && bit < 81)) return 2;
  }
}
""")
    subprocess.run(["c++", "-std=c++17", "check.cpp", "-o", "check"], cwd=tmp_path, check=True)
    subprocess.run(["./check"], cwd=tmp_path, check=True)


def test_75_bit_slice_from_wide_register(tmp_path) -> None:
    mod = Module(
        name="WideSlice",
        signals={
            "clock": Signal("clock", 1, "input"),
            "src": Signal("src", 162, "input"),
            "result": Signal("result", 75, "reg"),
        },
        assigns=[],
        always=AlwaysFF("clock", [NbAssign("result", Extract(Id("src"), 0, 75))]),
        ports=["clock", "src"],
    )
    (tmp_path / "dut.h").write_text(emit_cpp(mod))
    (tmp_path / "check.cpp").write_text(
        '#include "dut.h"\n'
        'int main() {\n'
        '  WideSliceDut d;\n'
        '  d.src[0] = 0xffffafffffffffffULL;\n'
        '  d.src[1] = 0x7ffULL;\n'
        '  d.tick();\n'
        '  return d.result == (((unsigned __int128)0x7ff << 64) | '
        '0xffffafffffffffffULL) ? 0 : 1;\n'
        '}\n'
    )
    subprocess.run(
        ["c++", "-std=c++17", str(tmp_path / "check.cpp"), "-o", str(tmp_path / "check")],
        check=True,
    )
    subprocess.run([str(tmp_path / "check")], check=True)
