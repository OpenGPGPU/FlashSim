"""Full-width sign extension must not subtract the signed minimum."""
import shutil
import subprocess

import pytest

from flashsim.emit import _emit_const, _signed_cast, emit_expr
from flashsim.ir import BinOp, Const, Id, Signal


def test_full_width_and_adjacent_casts_with_overflow_traps(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("a C++ compiler is required")
    code = ["#include <cstdint>", "int main() {"]
    for width in (1, 32, 63, 64, 65, 127, 128):
        sign = 1 << (width - 1)
        sigs = {"v": Signal("v", width, "input")}
        for value in sorted({0, 1, sign-1, sign, sign+1, 2*sign-1}):
            if value >= 2*sign:
                continue
            signed = value if value < sign else value - 2*sign
            ty = "uint64_t" if width <= 64 else "unsigned __int128"
            cast = _signed_cast("v", width)
            cmp = emit_expr(BinOp("s>", Id("v"), Const(2*sign-1, width)), sigs)
            code.extend(["{", f"volatile {ty} v = {_emit_const(value,width)};",
                         f"if ((unsigned __int128){cast} != {_emit_const(signed,128)}) return 1;",
                         f"if ({cmp} != {int(signed > -1)}) return 2;", "}"])
    code.append("}")
    source = tmp_path / "cast.cpp"
    source.write_text("\n".join(code))
    exe = tmp_path / "cast"
    for opt in ("-O0", "-O2"):
        subprocess.run([compiler, "-std=c++17", opt, "-ftrapv", source, "-o", exe], check=True)
        subprocess.run([exe], check=True)
