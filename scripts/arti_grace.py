#!/usr/bin/env python3
"""Propose idle grace candidates from one complete ARTI diagnostic replay.

The bound covers events observed within each original settle, starting from its
original state. Validate the candidates in fresh live guests before use.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess


REPORT = "ARTI_GRACE "
# Only the private replay translation unit sees these counters. In particular
# the DMA markers come from the strict trace callbacks, not internal DUT paths.
PROFILER = r"""
namespace arti_grace {
static unsigned long long settles, eventful, capped;
static unsigned required[2];
static void report() {
  std::fprintf(stderr, "ARTI_GRACE %llu %llu %llu %u %u %u %u %u %u %ld %ld\n",
      settles, eventful, capped, required[0], required[1], idle_grace(), settle_min(),
      chg_tail(), mmio_advance(), settle_ns(), irq_pump_ns());
}
struct Window {
  unsigned peak[2]{};
  bool seen = false;
  const uint64_t initial = g_stat_active_ticks;
  uint64_t active = initial;
  uint64_t dma = arti_trace::reads + arti_trace::writes;
  unsigned irq = g_rtl->io_m_irq;

  Window() {
    if (settles++ == 0 && std::atexit(report)) std::abort();
  }
  void sample(unsigned n) {
    const uint64_t now = arti_trace::reads + arti_trace::writes;
    if (active != g_stat_active_ticks || dma != now || irq != g_rtl->io_m_irq) {
      if (!seen) ++eventful;
      seen = true;
      for (unsigned j = 0; j < 2; ++j)
        if (required[j] < peak[j]) required[j] = peak[j];
    }
    active = g_stat_active_ticks;
    dma = now;
    irq = g_rtl->io_m_irq;
    // The original stop check follows tick_pump(). A stop on the final
    // event itself includes that event, so only earlier peaks constrain it.
    unsigned &high = peak[active != initial];
    if (n >= settle_min() && g_arti_idle > high) high = g_arti_idle;
  }
};
}  // namespace arti_grace
"""
FIELDS = ("settles", "eventful", "capped", "before_active", "after_active", "reference", "minimum",
          "change_tail", "advance", "settle_ns", "irq_pump_ns")


def instrument(source):
    """Adapt a copy of the current GpuHostSystemAxi wrapper, or fail closed."""
    signature = "static void arti_model_settle(void)\n{"
    loop = "  for (i = 0; i < mmio_advance(); i++) {\n    tick_pump();"
    stop = "    if (i + 1 >= settle_min() && g_arti_idle > idle_grace())\n      break;"
    end = "  g_settle_quiet = 0;"
    if source.count(signature) != 1:
        raise ValueError("expected a GpuHostSystemAxi settle function")
    head, body = source.split(signature)
    body, sep, tail = body.partition("\n}")
    if not sep or body.count(loop + "\n" + stop) != 1 or body.count(end) != 1:
        raise ValueError("unsupported ARTI settle loop")
    body = body.replace(loop, "  arti_grace::Window window;\n" + loop +
                        "\n    window.sample(i + 1);")
    body = body.replace(end, "  if (i == mmio_advance()) ++arti_grace::capped;\n" + end)
    return head + PROFILER + signature + body + sep + tail


def analyze(replay, stderr):
    """Return local lower bound and power-of-two candidate, or abstain."""
    if (replay["truncated_tail"] is not False or replay["warmup_calls"] or
            replay["sample"] or replay["calls"] <= 0 or replay["ticks"] <= 0):
        raise ValueError("need one complete, nonempty replay from reset")
    reports = [s[len(REPORT):] for s in stderr.splitlines() if s.startswith(REPORT)]
    if len(reports) != 1:
        raise ValueError("expected one grace report, use --profile-grace and a trace with MMIO")
    values = list(map(int, reports[0].split()))
    if len(values) != len(FIELDS) or min(values) < 0:
        raise ValueError("invalid grace report")
    p = dict(zip(FIELDS, values))
    bound = p["required"] = max(p["before_active"], p["after_active"])
    reference = p["reference"]
    if (not 0 < p["settles"] <= replay["calls"] or p["eventful"] > p["settles"] or
            p["capped"] > p["settles"] or bound > reference or (bound and not p["eventful"]) or
            not reference or
            not p["minimum"] or not p["advance"]):
        raise ValueError("inconsistent grace report")
    result = dict(profile=p, candidates=[], reason=None)
    if p["settle_ns"] or p["irq_pump_ns"]:
        result["reason"] = "wall clock limit enabled"
    elif p["capped"]:
        result["reason"] = "tick cap reached"
    elif not p["eventful"] or not bound:
        result["reason"] = "no positive observed bound"
    elif bound == reference:
        result["reason"] = "reference already at observed bound"
    else:
        rounded = 1 << (bound - 1).bit_length()
        result["candidates"] = sorted({v for v in (bound, rounded) if v < reference})
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("replay", type=Path, help="replay built with --profile-grace")
    cli.add_argument("trace", type=Path, help="full local trace with checked guest output")
    a = cli.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith("ARTI_")}
    run = subprocess.run([a.replay.resolve(), a.trace.resolve()], env=env,
                         capture_output=True, text=True)
    if run.returncode:
        cli.error(f"replay failed ({run.returncode}) {run.stderr[-500:]}")
    try:
        row = json.loads(run.stdout)
        decision = analyze(row, run.stderr)
    except (KeyError, TypeError, ValueError) as e:
        cli.error(str(e))
    print(json.dumps(dict(replay=row, **decision), indent=2))


if __name__ == "__main__":
    main()
