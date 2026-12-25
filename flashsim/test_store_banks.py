"""Differential test of pre-edge snapshots and same-address store priority."""

import subprocess

import pytest

from flashsim import emit, store_banks
from flashsim.dispatch_plan import isolate
from flashsim.ir import AlwaysFF, Assign, BinOp, Const, Id, MemRead, MemWrite, Module, Signal


def design():
    inputs = ["clock", "addr", "left", "middle", "right"]
    signals = {name: Signal(name, 2 if name == "addr" else 1, "input") for name in inputs}
    signals.update(m=Signal("m", 32, "mem", depth=4), old=Signal("old", 32, "output"))
    assigns = [Assign("old", MemRead("m", Id("addr")))]
    for name in inputs[2:]:
        signals[name + "_en"] = Signal(name + "_en", 1, "wire")
        assigns.append(Assign(name + "_en", Id(name)))
    return Module(
        name="Banks",
        signals=signals,
        assigns=assigns,
        always=AlwaysFF("clock", []),
        ports=inputs + ["old"],
        mem_writes=[
            MemWrite(
                "m",
                Id("addr"),
                BinOp("+", Id("old"), Const(i + 1)),
                Id(inputs[2 + i // 32] + "_en"),
            )
            for i in range(67)
        ],
    )


def split(monkeypatch, packed):
    monkeypatch.setenv("FLASHSIM_PACK_PORTS", str(int(packed)))
    monkeypatch.delenv("FLASHSIM_SKIP_ZERO_ENABLES", raising=False)
    header, parts = emit.split_dut_methods(
        emit._bulk_state_constructor(emit.emit_cpp(design()), "BanksDut", 1), n_shards=2
    )
    parts = dict(parts)
    core, stable = isolate(parts.pop("dut_0.cpp"), "BanksDut")
    return core, stable, header, parts


@pytest.mark.parametrize("packed", [False, True])
def test_cross_bank_order_and_clearing(tmp_path, monkeypatch, packed):
    core, stable, header, parts = split(monkeypatch, packed)
    banks = store_banks.render(core, stable, header)
    assert banks.count("while (mask)") == 3
    assert "_fs_banks" not in header
    (tmp_path / "dut.h").write_text(header)
    # Every combination follows every previous combination, including
    # successive clears, writes in the short last group and repeated writes.
    checks = "\n".join(f"    if (d.__we{i} != ((e >> {i // 32}) & 1)) return 3;" for i in range(67))
    main = (
        r"""#include "dut.h"
#include <cstdio>
int main() {
  BanksDut models[2];
  unsigned expected[2][4] = {};
  for (unsigned t=0; t<4096; ++t) {
    unsigned k=t&1, i=t/2;
    auto &d=models[k];
    unsigned e=((i >> (1+(i%2)*3)) ^ (k*7)) & 7;
    d.addr=(i/13)%4;
    d.left=e&1; d.middle=(e>>1)&1; d.right=e>>2;
    expected[k][d.addr] += d.right ? 67 : d.middle ? 64 : d.left ? 32 : 0;
    d.tick();
    for (unsigned j=0; j<4; ++j) if (d.m[j]!=expected[k][j]) return 1;
    if (d._we_any!=(e!=0)) return 2;
"""
        + checks
        + r"""
    if (std::fwrite(&d,sizeof(d),1,stdout)!=1) return 4;
  }
}"""
    )
    files = {**parts, "dut_stable.cpp": stable, "main.cpp": main}
    for name, text in files.items():
        (tmp_path / name).write_text(text)

    def run(code):
        (tmp_path / "dut_0.cpp").write_text(code)
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "dut_0.cpp", *files, "-o", "test"],
            cwd=tmp_path,
            check=True,
        )
        return subprocess.check_output([tmp_path / "test"])

    assert run(core) == run(banks)


@pytest.mark.parametrize(
    "index,old,new",
    [
        (0, "__we33 =", "__we32 ="),
        (0, "(left_en);", "(__we1);"),
        (0, "(middle_en);", "(eval_enable());"),
        (0, "if (_we_any) _mem_store();", "_mem_store();"),
        (0, "_mem_prepare();", "_mem_prepare(); extra();"),
        (0, "if (__we0) _mem_port_0();", "if (__we0) _mem_port_1();"),
        (1, "_mem_store_part_2();", "_mem_store_part_0();"),
        (1, "__we32 ||", "__we31 ||"),
        (2, "uint8_t left_en;", "uint8_t other_en;"),
        (2, "memset(static_cast", "other(static_cast"),
        (2, "_pg_gen = 1;", "__we0 = 1;"),
    ],
)
def test_reject_foreign_shapes(monkeypatch, index, old, new):
    args = list(split(monkeypatch, False)[:3])
    assert old in args[index]
    args[index] = args[index].replace(old, new, 1)
    with pytest.raises(ValueError):
        store_banks.render(*args)


@pytest.mark.parametrize(
    "commit",
    [
        "  if (_nw) _commit();\n",
        "  if (_ac_any) _commit_ac();\n",
        "  if (_nw) _commit(); else _bep++;\n  if (_ac_any) _commit_ac();\n",
    ],
)
def test_commit_remains_between_the_two_phases(monkeypatch, commit):
    core, stable, header, _ = split(monkeypatch, True)
    core = core.replace("  if (_we_any) _mem_store();", commit + "  if (_we_any) _mem_store();")
    result = store_banks.render(core, stable, header)
    assert result.count(commit) == 1
    assert (
        result.index("return banks;") < result.index(commit) < result.index("_mem_store_part_0();")
    )
