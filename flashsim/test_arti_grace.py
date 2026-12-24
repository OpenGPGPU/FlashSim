"""Replay-only ARTI calibration and boundary cases for the actual settle loop."""
import ast
import importlib.util
from pathlib import Path
import shutil
import subprocess

import pytest

path = Path(__file__).resolve().parents[1] / "scripts/arti_grace.py"
spec = importlib.util.spec_from_file_location("arti_grace", path)
grace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grace)
FULL = dict(calls=1519, ticks=489251, truncated_tail=False, warmup_calls=0, sample=0)
BASE = "ARTI_GRACE 515 6 0 0 76 512 128 0 500000 0 0"


def template():
    tree = ast.parse(Path(__file__).with_name("arti_model.py").read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "SYSTEM_SOURCE" for t in n.targets))


def test_observer_matches_every_short_stream(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler")
    full = grace.instrument(template())
    loop = full[full.index("namespace arti_grace {"):full.index(
        '\nextern "C" void arti_rtl_model_init(void)')]
    src = tmp_path / "test.cpp"
    src.write_text(r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
namespace arti_trace { static uint64_t reads, writes; }
static struct Dut {
  unsigned io_m_irq, _chg, io_m_axi_arvalid, io_m_axi_awvalid;
} dut, *g_rtl = &dut;
static std::deque<int> g_wbeats, g_bresp, g_rresp;
static int g_settle_quiet, g_arti_debug;
static unsigned g_arti_idle, g_chg_tail, g_hold_boost, g_stat_settles;
static uint64_t g_stat_active_ticks;
static unsigned sample, word, minimum, limit;
static unsigned idle_grace() { return 9; }
static unsigned settle_min() { return minimum; }
static unsigned hold_boost_ticks() { return 0; }
static unsigned chg_tail() { return 0; }
static unsigned mmio_advance() { return limit; }
static long settle_ns() { return 0; }
static long irq_pump_ns() { return 0; }
static void tick_pump() {
  unsigned op = word % 5;
  word /= 5;
  ++sample;
  if (op == 1) ++g_stat_active_ticks;
  if (op == 2) ++arti_trace::reads;
  if (op == 3) ++arti_trace::writes;
  if (op == 4) dut.io_m_irq ^= 1;
  if (op == 1) g_arti_idle = 0;
  else ++g_arti_idle;
}
""" + loop + r"""
int main() {
  limit = 32;
  // All sequences of six idle, active, read, write or IRQ-change edges.
  // Brute force the first threshold that reaches the last event.
  for (minimum=1; minimum<=7; ++minimum) for (unsigned bits=0; bits<15625; ++bits) {
    unsigned last=0, work=bits;
    for (unsigned i=1; i<=6; ++i, work/=5) if (work%5) last=i;
    unsigned candidate=0;
    for (;; ++candidate) {
      unsigned n=0, idle=0, stream=bits;
      do {
        idle = stream%5==1 ? 0 : idle+1;
        ++n;
        stream /= 5;
      } while (n < minimum || idle <= candidate);
      if (n >= last) break;
    }
    word=bits;
    sample=0;
    arti_grace::required[0]=arti_grace::required[1]=0;
    auto previous=arti_grace::eventful;
    auto active_before=g_stat_active_ticks;
    arti_model_settle();
    unsigned before=arti_grace::required[0], after=arti_grace::required[1];
    assert((before>after ? before : after)==candidate);
    if (bits%5==1) assert(!before);
    if (active_before==g_stat_active_ticks) assert(!after);
    assert(arti_grace::eventful==previous+(last!=0));
    assert(sample>=10 && sample<=16 && !arti_grace::capped);
  }
  limit=4;
  arti_model_settle();
  assert(arti_grace::capped==1);
}
""")
    exe = tmp_path / "test"
    subprocess.run([compiler, "-std=c++17", "-O1", src, "-o", exe], check=True)
    result = subprocess.run([exe], text=True, capture_output=True, check=True)
    assert result.stderr.count("ARTI_GRACE ") == 1
    assert grace.analyze(dict(FULL, calls=120000), result.stderr)["reason"] == "tick cap reached"


def test_profile_proposes_live_trials_only():
    assert grace.analyze(FULL, BASE)["candidates"] == [76, 128]
    wide = BASE.replace(" 0 76 512 ", " 1546 78 4096 ")
    assert grace.analyze(FULL, wide)["candidates"] == [1546, 2048]
    assert grace.analyze(FULL, BASE.replace(" 76 ", " 64 "))["candidates"] == [64]
    assert grace.analyze(FULL, BASE.replace(" 512 ", " 100 "))["candidates"] == [76]
    for report in (BASE.replace(" 76 ", " 512 "), BASE.replace(" 76 ", " 0 "),
                   BASE.replace(" 6 0 0 76 ", " 0 0 0 0 "), BASE.replace(" 6 0 ", " 6 1 "),
                   BASE[:-1] + "2", BASE[:-3] + "1 0"):
        result = grace.analyze(FULL, report)
        assert not result["candidates"] and result["reason"]


@pytest.mark.parametrize("bad", [dict(truncated_tail=True), dict(warmup_calls=1),
                                 dict(sample=3), dict(calls=0), dict(ticks=0)])
def test_require_full_trace(bad):
    with pytest.raises(ValueError):
        grace.analyze(dict(FULL, **bad), BASE)


def test_reject_unknown_template_and_malformed_reports():
    for text in ("", template().replace("> idle_grace()", ">= idle_grace()")):
        with pytest.raises(ValueError):
            grace.instrument(text)
    for report in ("", BASE + "\n" + BASE, BASE + " 1", BASE.replace("76", "513")):
        with pytest.raises(ValueError):
            grace.analyze(FULL, report)
