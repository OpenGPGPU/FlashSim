# FlashSim

Cycle-accurate RTL simulation that must match Verilator at DUT ports, and beat
it by skipping inactive combinational cones. The skip kernel is frozen at the
go/no-go; `GpuHostAxi` / `GpuHostSystemAxi` are the QEMU/ARTI control tops.

## Goal

| Constraint | Rule |
|---|---|
| Gold model | Same Verilog, same stimulus, same per-cycle `dout` as Verilator |
| Speed (unit) | Low-activity ≥ 2× **1-thread** Verilator; busy ≥ 0.8×. Also report `--threads 8`. |
| Speed (ARTI) | Real QEMU/Linux GPU paths (bind, sparse MMIO, DRM jobs) must beat the Verilator-linked QEMU on **wall clock**. Microbench-only wins do not count. |
| CIRCT | Official release binaries, not a git submodule |

CIRCT lowers RTL (`firtool` / `circt-opt` / `circt-verilog`). FlashSim imports
HW/Comb/Seq, restores skip-friendly mux/`if` form, and emits C++. Skip caches
use ESSENT-style coarsened generation counters. GPU-sized nets split hold-style
updates into skipped `noinline` methods, flatten nested reset/set `if`s, wrap
idle `x <= y` copies as holds, wake those methods from changed leaves
(GSIM-style), and commit through a write worklist. Const updates are
self-gated, arrays are copy-on-write, and hold dispatch is a 64-bit bitmask
so idle ticks do not memcpy, re-clear, or scan hundreds of skip flags. Do
not fork CIRCT unless a pass must land in-tree. `--frontend native` is a
Verilog-subset fallback when CIRCT is not installed.

CIRCT still emits a terminator after it removes every result of a module. The
frontend accepts a bare `hw.output` when that module has no output ports, and a
child with no results written as `hw.instance "name" @Callee(...) -> ()`.
`GpuHostSystemAxi` contains both: `TexturedFragStage` keeps clock, reset, the
three inverse-W inputs, and ready, and `RenderPipeline` instantiates it with an
empty result list. A bare `hw.output` on a module that still declares output
ports is an error. Cover the three cases with:

```bash
python3 -m pytest flashsim/test_circt_empty_output.py
```

The CIRCT frontend also lowers integer `hw.array_create` and
`hw.aggregate_constant` arrays in CIRCT index order, including nonzero and
wide elements; unsupported aggregate shapes or elements are rejected.
Registered outputs whose SSA names match their ports are retained. Clock-typed
ports and `seq.to_clock`/
`seq.from_clock` casts retain their one-bit value, including when used as data.
For the newer LLHD syntax, unconditionally assigned signal references and
zero-initialized clocked captures are supported; conditional immediate drives
and clocked state with unknown initialization remain rejected. Flattening
retains reusable child modules only until their last reachable instance,
reducing intermediate memory
without merging instance state. A specialized expression renamer reduces
traversal overhead while retaining memory names and unchanged subtrees.
Single-use expression inlining tracks its
dependency graph and expands substitutions iteratively; rewrites reuse
unchanged immutable branches. Generated signal widths use a shared lookup
instead of repeatedly copying large tables. Eager dependency ordering sorts
contents only when multiple sets have the same size, preserving pass IDs and
generated C++ while avoiding unused lexicographic keys. Optional AND reassociation leaves
excessively deep expressions unchanged if hashing or ordering reaches Python's
recursion limit. Cone selection and sequential branch hoisting reuse nested
statement cones with bounded caches. Deep priority muxes keep later condition
demands lazy without recursively nesting the generated code. Invalidation-page
and hold-wake tables widen their indices when the design exceeds 65,536
entries. Exercise these cases with:

```bash
python3 -m pytest flashsim/test_circt_array_create.py flashsim/test_circt_aggregate_constants.py \
  flashsim/test_circt_output_register.py flashsim/test_circt_hierarchy_reuse.py \
  flashsim/test_flatten_rename.py \
  flashsim/test_ir_structural_sharing.py flashsim/test_opt_deep_literals.py \
  flashsim/test_opt_inline_worklist.py flashsim/test_opt_signal_lookup.py \
  flashsim/test_emit_cone_memo.py flashsim/test_eager_leaf_order.py \
  flashsim/test_emit_deep_priority.py \
  flashsim/test_emit_temp_cache.py flashsim/test_emit_page_indices.py \
  flashsim/test_emit_commit_helpers.py flashsim/test_commit_blocks.py \
  flashsim/test_compile_options.py flashsim/test_build_scheduling.py \
  flashsim/test_partition_clocked.py
```

By default CIRCT source discovery skips `verification/` and
`_Verification_Assert.sv` files. To include bound clocked checks, use:

```bash
python3 -m flashsim compile path/to/Top.sv -o build/dut.h --frontend circt --assertions
python3 -m flashsim arti-model path/to/GpuHostSystemAxi.sv -o build/arti --frontend circt --assertions
python3 -m pytest flashsim/test_clocked_assertions.py
```

The library equivalent is `compile_file(..., assertions=True)`. Supported
checks wait on the model's single rising-edge clock and terminate on a fatal
condition. Generated bind layers are included even when absent from Chisel's
file list, sharing their preprocessing guards in one compilation unit.
For `arti-model`, checks are opt-in and the C++ bridge prints the failure and
aborts before an exception can unwind through QEMU's C code. Loading or building
the model alone does not prove that an ARTI guest has exercised the checks.
Reference bindings and every fatal control-flow path survive
flattening and optimization. Checks sample settled current state before NBA
updates; a failure raises a native exception with the instance path, diagnostic
and tick. Split C++ models retain the same behavior. The generated DUT exposes
`assertion_count` when checks are present. Assertion mode and the content hashes
of sources and included headers prevent reuse of an assertion-free or stale
frontend cache.

When CIRCT folds all effects of a check, its residual result-free wait loop
is accepted only if it contains no state drivers, persistent wait arguments,
extra operations or hidden blocks. Live checks and pre-NBA updates remain
checked alongside it. Reproduce with
`python3 -B -m pytest flashsim/test_circt_empty_process.py flashsim/test_clocked_assertions.py -q`.

Some non-formal RTL configurations expand a check into an empty task.
The importer accepts a private, argument-free LLHD coroutine whose only
instruction is a void return. It validates the clocked branches around the
call and retains live checks and register writes. Missing definitions and
calls with effects remain unsupported. Run
`python3 -m pytest flashsim/test_circt_empty_task.py` to exercise this path.

Reference-based combinational selectors and zero-initialized clocked capture
state are retained as well. SSA joins merge conditional updates without
enumerating combinations of independent register enables; large selectors
use balanced joins. Large check sets use bounded C++ helpers, and diagnostic
braces remain string contents during method splitting. Clocked nonfatal prints
to standard output or standard error preserve their text and unsigned decimal
values up to 64 bits, including default or explicit field widths. Dynamic file
descriptors, signed formats and other format operations are rejected. Other events,
nonzero LLHD state initialization, persistent process-local wait state,
and unsupported effects are rejected. This is not
general event-driven or temporal SVA simulation. Native failure probes,
reset/mask cases and actual host trace/image comparisons remain necessary
before product qualification;
an assertion-free FlashSim screen cannot replace that evidence.

Large `GpuHostSystemAxi` models are emitted as C++ method shards and compiled
in parallel. Set `FLASHSIM_CIRCT_SERIAL=1` to disable CIRCT's internal
threading during RTL import when memory is constrained. A `circt-verilog`
build that supports `--mlir-threads` can use `FLASHSIM_CIRCT_THREADS=4` to
bound parallel import and lowering. Select either serial mode or a worker
limit. The threading choice is part of the imported MLIR cache identity,
and asserted imports still use `--single-unit`.

Set `FLASHSIM_CIRCT_LARGEST_FIRST=1` with a CIRCT build that supports
`--mlir-pass-schedule-largest-first`. Parallel MLIR passes dispatch larger
modules first and report diagnostics in source order.

File-based generation streams CIRCT stdout into a temporary MLIR file.
FlashSim publishes the cache after the tool succeeds and rechecks the input
fingerprint for asserted imports. Use the same CIRCT environment to prepare
an asserted import ahead of model generation:

```sh
python3 -B - "$TOP_SV" "$OUT/hw.mlir" <<'PY'
import sys
from pathlib import Path
from flashsim.compile import prepare_circt_mlir

prepare_circt_mlir(Path(sys.argv[1]), Path(sys.argv[2]), assertions=True)
PY
```

Transporting the same 243.7 MB dual-CU MLIR through subprocess stdout on
ARM64 macOS reduced the measured Python process peak RSS from 837 to 28 MiB.
Two alternating pairs of fresh Python 3.14.7 processes wrote and verified
identical bytes. This isolates transfer and file writing from CIRCT lowering,
MLIR parsing and C++ emission.

Assertion-cache checks hash include-free RTL in bounded blocks. For a source
with literal includes, header discovery uses the same bytes as the digest.
On the asserted 640×480 dual-CU OpenGPU owner prepared at `4d468f439`, two
alternating pairs against FlashSim `59155c1` took a median of 3.16 s before and
1.42 s after the change. Median Python peak RSS was 261 MiB and 65 MiB on
ARM64 macOS with Python 3.14.7. These measurements cover a prepared cache hit.
Reuse the original RTL path, cache directory and four-worker setting.

```sh
FLASHSIM_CIRCT_THREADS=4 FLASHSIM_CIRCT_LARGEST_FIRST=1 \
  /usr/bin/time -l python3 -B - "$RTL_TOP" "$OWNER_MLIR" <<'PY'
from pathlib import Path
import sys
from time import monotonic
from flashsim import compile

def unexpected_import(*args, **kwargs):
    raise RuntimeError("expected a hit on the existing asserted CIRCT cache")

compile.circt_verilog_to_mlir = unexpected_import
start = monotonic()
compile.prepare_circt_mlir(Path(sys.argv[1]), Path(sys.argv[2]), assertions=True)
print(monotonic() - start)
PY
```

`FLASHSIM_GC_POLICY=defer` optionally defers automatic Python cyclic garbage
collection during `compile_verilog` and `compile_file`, including shard emission.
Reference counting remains active; the caller's enabled/disabled GC state is
restored on success or failure, without forcing a collection or changing GC
thresholds. The default `normal` preserves existing behavior. Use this option
in an isolated model-generation process because cyclic GC is process-wide;
retained cycles can increase peak memory.

The compiler releases parsed CIRCT text after lowering and transfers its private
frontend model into optimization, so obsolete input graphs can be released as
passes replace them. The public `optimize(Module)` interface continues to retain
the caller's input unchanged. Weak-reference checks cover both frontends,
successful and failed optimization, and exception propagation with cyclic GC
disabled. Reproduce them with
`python3 -B -m pytest flashsim/test_compile_model_lifetime.py -q`.
These checks establish input lifetime, not complete GPU generation memory use.

File-based generation releases the cached MLIR text after splitting and each
module body as lowering finishes. Two alternating pairs on the same
assertion-enabled 640×480 dual-CU OpenGPU checked-uniform MLIR lowered 1,430
modules with identical signal, assignment, sequential and assertion counts.
On ARM64 macOS, the median peak process footprint reported by
`/usr/bin/time -l` went from 1.95 to 1.58 GiB. Median peak RSS went from
2.63 to 2.60 GiB. Both revisions reached the flatten handoff in about 44 s.

With Python 3.14.7 and that cached MLIR, run once per checkout with
`text` at `bae89bb` and `file` with the updated parser.

```sh
PYTHONHASHSEED=73 /usr/bin/time -l python3 -B - "$OWNER_MLIR" file <<'PY'
import gc
from pathlib import Path
import sys
from flashsim import circt_frontend

def stop_at_flatten(top, library, remaining):
    print(top.name, len(library))
    return top

gc.disable()
circt_frontend._flatten = stop_at_flatten
path = Path(sys.argv[1])
source = path.read_text() if sys.argv[2] == 'text' else path
circt_frontend.parse_hw_mlir(source, top='GpuHostSystemAxi')
PY
```

`FLASHSIM_MODULE_JOBS=2` lets the Python compiler and one spawned worker
lower independent CIRCT modules together. With `FLASHSIM_PREFLATTEN_WIRES=1`,
each reachable module is compacted immediately after lowering. The worker
returns compacted IR and the parent keeps the largest ready module local.
The default job count is one. Use the CLI or a Python entry point with
the multiprocessing main guard when enabling extra jobs.

On ARM64 macOS with Python 3.14.7, the assertion-enabled dual-CU OpenGPU
`4d468f439` MLIR produced the same compacted IR for 1,430 modules and 3,791
assertions. Timing stops at the flatten handoff. The memory measurement
covers the whole process tree.

| Module preparation | Time | Sampled peak |
| --- | ---: | ---: |
| `53a1507` (median of two runs) | 87.06 s | 2.90 GiB |
| One Python job | 77.43 s | 2.10 GiB |
| Two Python jobs | 68.75 s | 2.30 GiB |

A separate `GpuComputeUnitCore` hierarchy generated the same 48.8 MB of C++
with 173 assertions. Its sampled peak was 1.14 GiB at `53a1507` and 1.29 GiB
with two jobs. Use one job when the extra process memory matters more.

Run the following in each checkout with `FLASHSIM_MODULE_JOBS` set to
`1` or `2`, the same cached MLIR, and `run_owner_bounded.py` from OpenGPU.

```sh
PYTHONHASHSEED=73 FLASHSIM_MODULE_JOBS="${FLASHSIM_MODULE_JOBS:-2}" \
  python3 -B "$GPU_CHECKOUT/scripts/run_owner_bounded.py" \
  --memory-mib 4096 --timeout-seconds 380 -- python3 -B -c '
import gc, sys
from pathlib import Path
from time import perf_counter
from flashsim import circt_frontend as frontend

def stop_at_flatten(top, library, remaining):
    print(top.name, len(library), perf_counter() - start, flush=True)
    return top

gc.disable()
frontend._flatten = stop_at_flatten
start = perf_counter()
frontend.parse_hw_mlir(Path(sys.argv[1]), top="GpuHostSystemAxi", preflatten_wires=True)
' "$OWNER_MLIR"
```

Verify the compiler output in both modes with
`python3 -B -m pytest -q flashsim/test_preflatten.py`.

Memoized expression mapping visits terminal nodes directly without scheduling
a second traversal pass. Shared roots retain the same identity memo and visitor
semantics. On the actual 32850-bit-waiter `L2MshrTable` (328653 flattened signals),
five isolated flatten repetitions had a median of 2.514 seconds before and
1.823 seconds after this change. Serialized IR, including sharing, was identical.
This measures that flatten step, not complete generation or simulation speed;
no memory reduction is claimed. All 430 tests passed. With the same Python,
`hw.mlir` and hash seed, run once per selected source checkout:

```sh
PYTHONHASHSEED=73 python3 -B scripts/bench_flatten_leaves.py "$OWNER_MLIR" \
  --module L2MshrTable --repeat 5 --flashsim "$FLASH_CHECKOUT"
```

Hierarchy renaming now memoizes composite identities and reuses immutable
renamed signal references by name within each instance. Constant leaves need
no identity entries. Composite sharing, independent instance names/state,
memories and live checks are preserved. On the original 423033-signal
`SharedL2Slice` hierarchy, three repetitions reduced median flatten time from
3.674 to 3.434 seconds (6.5%). All thirteen checks and the complete 17,908,507-byte
emitted C++ were identical. Externally observed peak aggregate RSS for the whole
benchmark, including parsing, optimization and emission, fell from 1.645 to
1.531 GB (7.0%). This establishes that subtree's result; complete-host generation,
C++ compilation and simulation gains remain unmeasured. All 424 available tests
passed, with 22 skipped. With Python 3.14.7 and the same existing IR/hash seed,
run once per selected checkout under the same resource guard:

```sh
PYTHONHASHSEED=73 python3 -B scripts/bench_hierarchy_rename.py "$OWNER_MLIR" \
  --module SharedL2Slice --repeat 3 --flashsim "$FLASH_CHECKOUT"
```

This benchmark writes no model or result files. It compares emitted C++ rather
than serialized object identities because equal immutable signal references
now share more objects.

`FLASHSIM_PREFLATTEN_WIRES=1` optionally removes dead private wires and inlines
bounded single-use expressions in each reachable CIRCT module before copying
its instances. The default is off. Ports, register/memory state, arrays,
instance connections, clocked checks/prints and process clocks remain roots;
sequential bodies and reset ordering are unchanged. The ordinary optimizer
still runs after flattening. Changing the option invalidates emitted-model
reuse, as do changes to the frontend or compaction source.

One off/on pair on the same complete `GpuHostSystemAxi` IR with Python 3.14.7,
hash seed 73 and automatic GC disabled gives these frontend-only results:

| Mode | Compaction + flatten | Whole benchmark peak RSS | Flattened signals |
| --- | ---: | ---: | ---: |
| Off | 823.441 s | 16.453 GB | 19,775,108 |
| On | 707.671 s | 9.772 GB | 9,147,628 |

The 14.1% stage-time reduction includes 36.718 seconds of compaction. Peak
aggregate RSS falls 40.6%; total externally bounded process time is
862.557 → 744.792 seconds. Both runs exit zero under the same 16-GiB/900-second
guard. Register/memory width/depth signatures, 878961 registers, 2746 memory
arrays (112756 elements) and all 17278 checks match the original hierarchy.
This is a single controlled pair, not a repeated median. It does not qualify
whole-model optimization/emission, C++ compilation or simulation performance.

All 439 available tests pass, with 22 optional checks skipped. Native C++
ASan/UBSan cases cover independent reused instances, reset/memory behavior and
failing pre-edge assertions in both modes. Root-only observation/print cones,
option selection and cache invalidation also have focused checks. Reproduce
with the same existing IR and an external resource guard:

```sh
python3 -B -m pytest flashsim -q
PYTHONHASHSEED=73 python3 -B scripts/bench_hierarchy_rename.py "$OWNER_MLIR" \
  --module GpuHostSystemAxi --repeat 1 --frontend-only
PYTHONHASHSEED=73 python3 -B scripts/bench_hierarchy_rename.py "$OWNER_MLIR" \
  --module GpuHostSystemAxi --repeat 1 --frontend-only --preflatten-wires
```

The benchmark writes no models or raw results. `--frontend-only` excludes the
ordinary optimizer and emitter; omit it for a separately bounded complete
subtree compilation. No full-GPU behavioral equivalence is claimed from state
counts alone.

Signal-dependency queries collect terminal names and constants directly while
retaining identity deduplication for composite DAG nodes and canonical name
ordering. Three repetitions on the original 423033-signal `SharedL2Slice`
hierarchy, including its child instances, gave median optimization times of
22.173 seconds before and 21.660 seconds after this change (about 2.3%). Complete
optimized IR, including sharing, was identical. This measures that subtree's
optimization; no memory, complete-host generation, C++ build or simulation
speed gain is established. With the same Python, `hw.mlir` and hash seed:

```sh
PYTHONHASHSEED=73 python3 -B scripts/bench_narrow_pass.py "$OWNER_MLIR" \
  --module SharedL2Slice --hierarchy --repeat 3 --flashsim "$FLASH_CHECKOUT"
```

Single-use inlining counts assignment dependencies once and stores singleton
dependencies and users as names. Only references within the assignment graph
need bookkeeping; sequential and memory roots still contribute use counts.
The dependency graph leaves scope before substitution expansion allocates
rewritten expressions, including with cyclic GC disabled. Expanded occurrence
counts, worklist order, observed roots and the 512-node inline budget are
preserved. `FLASHSIM_PHASE_TIMINGS=1` reports graph construction, worklist and
expansion separately.

With Python 3.14.7 on ARM64 macOS, 100,000 independent alias/output pairs
produced identical optimized expressions while peak additional traced Python
allocations fell from 83.6 to 32.0 MiB (62%). Each revision ran in a fresh
process with automatic cyclic collection disabled. This measures inline
bookkeeping, not complete GPU memory use or compilation throughput. Compare
the baseline at `1df7bc33cb0a12e192b074f6cd0575348422467c` with this checkout:

```bash
python3 -B scripts/bench_inline_graph.py --flashsim "$BASELINE_CHECKOUT" --pairs 100000
python3 -B scripts/bench_inline_graph.py --flashsim "$PWD" --pairs 100000
python3 -B -m pytest flashsim/test_inline_graph_lifetime.py flashsim/test_opt_inline_worklist.py flashsim/test_phase_timing.py -q
```

The benchmark writes no model or result files; its digest is only for immediate
result comparison. Both pre-expansion lifetime cases fail on the baseline and
pass after the fix, covering success and original-exception propagation with
forced collection forbidden.

Local recursive visitors in the affected optimizer, emitter and clocked-process
partitioning passes use explicit `_recur` arguments. Reference counting can
release their input maps, temporary results and target mappings after a return
or exception, including with cyclic GC disabled. Traversal order, optimization
limits and the selected GC policy are preserved. Reproduce the completed,
early-return and failed-walk lifetime checks with
`python3 -B -m pytest flashsim/test_recursive_lifetime.py -q`. These checks do
not establish complete GPU generation memory use or throughput.

Reproduce the synthetic comparison with
`python3 -B scripts/bench_compile_gc.py --registers 8192 --repeat 3`. With ARM64
macOS and Python 3.14.7, median native-frontend generation time was 2.222 seconds
with normal GC and 2.142 seconds with deferred GC; maximum worker peak RSS was
167.8 and 165.6 MiB, respectively. All six workers emitted byte-identical
8,554,441-byte C++. The benchmark writes no model or measurement files. This
synthetic result does not establish complete GPU generation speed, memory use
or simulation throughput.

Slice cost comparisons also reuse pure node counts and leaf-name sets within
the pass. Counts retain expanded occurrence values; use-count multiplicity is
unchanged. Each metadata cache has at most 8,192 composite entries. Leaf sets
retain at most 32,768 name references in total, with at most 1,024 names per
entry; larger sets are computed without retaining that entry. Cache eviction
or skipped entries can require repeated work. The budgets bound cached
metadata, not input size or all temporary working sets. Run
`python -B -m pytest flashsim/test_opt_slice_costs.py flashsim/test_opt_generated_slices.py`
for overlapping DAG roots, every expression kind, memory names, retention
budgets, immediate release and unchanged generated-wire/side-effect results.

The four inline-size decisions only need to know whether their combined
expanded occurrence count exceeds 16. They reuse available exact counts and
otherwise visit at most 17 occurrences, with lazy child iterators for wide
concatenations and deep expressions. They retain no additional metadata;
exact comparisons between original and sliced costs are unchanged. Tests
include 32,768-part concatenations, 6,000-level chains and shared DAGs.

Compare one real CIRCT leaf's optimization and narrowing costs with the same
Python, existing `hw.mlir` and hash seed, once per selected source checkout:

```sh
PYTHONHASHSEED=73 python3 -B scripts/bench_narrow_pass.py "$OWNER_MLIR" \
  --module L2MshrTable --repeat 3 --flashsim "$FLASH_CHECKOUT"
```

It reports the complete optimized IR identity and writes no model or result
files. This measures one leaf; complete-host generation, native compilation
and simulation throughput require their own checks.

On ARM64 macOS with Python 3.14.7 and seed 73, three repetitions on the real
328,653-signal `L2MshrTable` produced identical optimized IR before and after
the inline threshold change. Median optimization times were 16.634 and
16.292 seconds; narrowing times were 2.039 and 2.008 seconds. This small
sequential comparison does not establish a reliable speed improvement or
complete-model performance. The bounded traversal is the demonstrated
algorithmic improvement.


Multi-CU RTL is detected from the generated source and uses a
32-way split by default; set `FLASHSIM_DUT_SHARDS` to pin the split count for
machines with a smaller memory or compiler parallelism budget. Set
`FLASHSIM_COMPILE_JOBS` to limit parallel shard compilation (including the
ARTI `build_embedded.sh` path); completed shard objects are reused between the
correctness and performance builds. Set
`FLASHSIM_REUSE_EMIT=1` when rerunning a benchmark against an unchanged
generated DUT to reuse the emitted C++ and skip the Python lowering pass. The
reuse check includes the hold-group setting. Set `FLASHSIM_HOLD_GROUP=8` during
model generation to try finer activity-skipping groups (the default is 24;
any positive integer is accepted). Smaller groups can reduce unnecessary work
on some designs while increasing dispatch overhead on others, so measure the
actual workload. For example:

```sh
FLASHSIM_HOLD_GROUP=8 python -m flashsim arti-model design.sv -o model --frontend circt
```

### Calibrating pass granularity

For designs with more than 128 cached wires, the default eager schedule
splits on exact leaf sets. `FLASHSIM_EAGER_BATCH=16` joins adjacent
passes up to 16 wires per group, leaving larger leaf sets intact. The
emitter checks that all cached dependencies occur earlier in the order
before combining passes. This trades fewer guards for potentially more
work per changed input. Zero disables batching. Positive limits require
the default eager settings and full wire coverage. A separate candidate
with `FLASHSIM_EAGER_SPLIT=0` coalesces the whole region. Build each
configuration in a fresh process and directory. Generate new dispatch
profiles after changing granularity because the pass IDs can change.

Use `flashsim.autotune.calibrate` with any independently checked DUT
harness. For example, let `run_checked(name)` run the named simulator,
check its outputs, and return a dictionary containing its elapsed
`seconds` and a `signature` string covering the same work and observations
as the reference.

```python
from flashsim.autotune import calibrate

report = calibrate(["default", "batch16", "batch64", "whole"],
                   run_checked, reference_signature, rounds=8)
selected = report["choice"]["selected"]
```

The first configuration is the fallback. Balanced trials must all match
the reference. A change needs a median reduction of at least 3% and
wins in at least 75% of paired trials. Within 2% of the fastest eligible
median, the listed order breaks ties. Preserve the report, measure on a
different workload, and include build and training costs in the comparison.
The result applies to these candidates, RTL, compiler, workload and host.
When one build must handle several workloads, supply one checked
reference signature per input. Choose usage weights and a per-input
slowdown limit before calibration. For example, a development loop might
run eight short probes per render.

```python
from flashsim.autotune import calibrate_suite, select_suite

labels = ["default", "packed", "guarded", "banks"]
expected = {"probe": probe_signature, "render": render_signature}
report = calibrate_suite(labels, run_checked_workload, expected, rounds=8,
                         weights={"probe": 8, "render": 1}, max_slowdown=0.02)
selected = report["choice"]["selected"]
blocked = report["choice"]["blocked"]
```

The callback takes `(candidate, workload)` and returns the same fields
as the single-input harness. The workload order rotates between blocks.
For every candidate the tuner sums weighted durations within each block,
then applies the original median, win and tie rules to those totals.
A candidate is ineligible if any calibration input exceeds the fallback
median by more than the specified fraction. A small weight does not
remove this check. Equal weights and a 2% limit are the defaults.
The limit describes the measured medians, with no guarantee on unseen
inputs or individual runs.

To recompute a choice, call `select_suite(labels, report["workloads"],
expected, weights=..., max_slowdown=...)`. Use matching block and
candidate schedules across all inputs. Evaluate the frozen choice on
independent traffic and keep those observations out of calibration.

### Stop when the calibration choice is fixed

For expensive simulations, declare the full number of blocks up front.
The optional `budget` module uses the same trial interface and policy.

```python
from flashsim import budget

report = budget.calibrate(labels, run_checked_workload, expected, rounds=16,
                          weights={"probe": 8, "render": 1})
decision = report["decision"]
selected = decision["selected"]
blocks_run = decision["blocks"]
assert decision == budget.certify(labels, report["workloads"], expected,
                                  rounds=16, weights=report["weights"])
```

The tuner examines balanced prefixes of at least four blocks. If there
are `m` blocks left, the final win count lies between the observed wins
and that count plus `m`. The median is monotone in every duration. Giving
the remaining observations their lower and upper bounds of zero and
infinity therefore bounds each final median, including weighted totals.
The tuner checks the slowdown limit, wins, median improvement and the
ordered 2% tie rule over these bounds. It returns early only if every
valid completion would pick the same label. Otherwise it runs another
rotation and eventually calls the full selector at the declared horizon.

`certify` returns an undecided result on an inconclusive prefix. Its
`possible` and `certain` lists bound **eligibility** for the final ranking.
A short run establishes neither the unseen work signatures nor the final
timings. Keep correctness checks on each executed trial and report
performance on separate, complete test inputs. Use `calibrate_suite` when
all trials must execute or all medians must be measured.

Run `python3 -m pytest flashsim/test_eager_batch.py flashsim/test_autotune.py flashsim/test_budget.py flashsim/test_workloads.py`.

### Reusing read positions across polling policies

Include `flashsim/polling.hpp` in a C++17 replay harness. A driver first
checks a sticky completion bit. After each unsuccessful check it issues
`k` other reads whose results it discards. To evaluate many values of `k`
on a common finite input schedule, start just before the first check.

```cpp
using namespace flashsim::polling;
auto result = certify(snapshot, slots.size(), max_k, independent_clocks,
                      step, same_state);
for (auto k : candidates) {
    if (auto position = result.position(k)) record(k, *position);
    else run_full_trial(k);
}
```

`step(State&, size_t index, Role) -> Read` runs the whole zero-based read
slot, including clock service. Branch only on the register address.
Set `consistent` only after checking every effect that can change later
inputs against the recording, including handshakes, interrupt effects,
memory requests and timing. The result of `Role::heartbeat` is discarded.
Use independent, deterministic copies with no external side effects.
`same_state` must imply identical future behavior, including memory and
any bridge state left free by the recording. Pointer identity or comparing
a subset of outputs is insufficient. Set `independent_clocks` whenever
service can advance between reads, even on a trace with no such events.

The check admits at most two states per position, one per last address.
Both predecessors must agree on a check's ready bit and reach equal
successors for each given next address. This costs at most four complete
read transitions per position. It can cost more than separate replays for
small sweeps. `position` returns the one-based first successful read,
counting both kinds of read. It returns an empty optional on rejection
or insufficient coverage. This is a conditional statement about the
recorded schedule only. Validate the selected policy on the live system
and check its data separately.

For finite lists of strictly increasing gaps, include
`flashsim/polling_sweep.hpp`. `Method::prefix` shares the first check
and its following status reads. Each branch then runs independently to
completion, without assuming that the completion bit stays set.
`Method::merge` uses the state comparison above. `Method::automatic`
estimates their transition counts using the first success in an
all-check recording as a cost hint. Pass zero for an unknown hint.

```cpp
auto batch = sweep(snapshot, slots.size(), gaps, independent_clocks,
                   Method::automatic, first_observed, step, same_state);
if (batch) {
    for (std::size_t i = 0; i < gaps.size(); ++i)
        record(gaps[i], batch->positions[i]);
} else {
    for (auto gap : gaps) run_full_trial(gap);
}
```

The hint affects the choice of method only. Both methods simulate the
required histories or reject the entire batch. `batch->used` identifies
the selected method. The estimate ignores state-copy and comparison
costs. Measure both fixed methods on representative recordings before
relying on it for performance.

A long read may have an early response followed by many clock edges.
With `flashsim/polling_split.hpp`, try merging equivalent states as
soon as the response is known.

```cpp
auto result = flashsim::polling::certify_split(
    snapshot, slots.size(), max_k, independent_clocks,
    issue_and_check_response, check_remaining_clocks, same_state);
```

`issue_and_check_response(state, index, role)` returns `Read`.
`check_remaining_clocks(state, index, role)` returns a boolean indicating
whether the remaining effects match the schedule. Each callback advances
its own portion of a slot. For a given next read, equal states after the
response allow a single execution of the remaining clocks. If they
differ, both paths run through the end of the slot and are compared
there. Include pending memory, bridge state and progress within the slot
in equality unless they are fixed by the validated inputs and effects.
Both callbacks must operate on independent copies. Preserve the response
check even if the successor states agree. Extra comparisons can be
expensive if reads are short or if their states converge late.

Run `python3 -m pytest flashsim/test_polling.py flashsim/test_polling_split.py`
to exercise the headers.

### Compilation controls

Set `FLASHSIM_SHARD_OPT=-O0`/`-O1` for a quick multi-CU smoke build; the default is
`-O2`; the generated `dut_commit.cpp` shard is kept at O0 because it is a
large dirty-list switch with little effect on the normal runtime path.
Numbered shards use CRC32 to spread methods with similar generated names.
In an assertion-enabled four-bank OpenGPU tessellation build, assigning the
same 160,696 methods across 64 numbered files reduced the largest file from
144.6 MiB to 67.9 MiB. This measurement covers generated C++ file sizes.
Regeneration changes numbered shard contents and refreshes affected native
cache entries.

For particularly large models, `FLASHSIM_CONSERVATIVE_ALIAS=1` passes
`-fno-strict-aliasing`, and `FLASHSIM_COMMIT_CHUNKS_OPT=-O0` can shorten a
smoke build of a large split commit shard. `FLASHSIM_COMMIT_PARTS=16` can also
divide a large chunked commit shard into up to 16 independently compiled
pieces; use `FLASHSIM_COMPILE_JOBS` to fit the available memory. These options
are opt-in; measure simulator runtime for the workload before selecting them
for performance runs. Shard cache keys include the compiler choices.

For Clang ARTI builds, generate the model with the current FlashSim and set
`FLASHSIM_PRECOMPILED_HEADER=1` when running `build_embedded.sh`. The builder
creates a temporary precompiled `dut.h` for each optimization level, with the
same alias, flex-array and PGO flags as its shards; the wrapper is still built
normally. It disables ccache for that build and removes the temporary headers
on exit. This option needs temporary disk and memory and rejects older,
unguarded generated headers. For example:

```sh
FLASHSIM_COMMIT_PARTS=16 python -m flashsim arti-model design.sv -o model --frontend circt
QEMU_SRC=/path/to/qemu FLASHSIM_PRECOMPILED_HEADER=1 FLASHSIM_COMPILE_JOBS=2 \
  FLASHSIM_COMMIT_CHUNKS_OPT=-O0 bash model/build_embedded.sh
```

In one isolated Clang experiment on a 23 MB commit shard from a 32x32 four-CU
host, compiling a 625 MB header into a PCH took 54 seconds; compiling that
shard then took 10.7 seconds versus 536.9 seconds normally, with identical
object bytes. This measures one shard, not full-build or simulation speed.

An existing split DUT can also be resharded without regenerating it from RTL:

```sh
python -m flashsim.reshard create --source model --output model-resharded \
  --max-mib 16 --commit-parts 16
python -m flashsim.reshard verify --source model --output model-resharded
```

For a model with outlined memory stores, `--local-store-helpers` on `create`
keeps each store group's original guard and body in a local noinline closure.
The derived header no longer declares those helpers, and verification checks
the declarations, guard order, complete bodies and transformed method stream
against the original model. The option requires a compiler supporting GNU
`noinline` attributes. It can preserve header identity with an older model,
but does not itself cache objects or guarantee faster simulation.

For an older model with an unpartitioned generic commit dispatcher, add
`--commit-blocks` to apply the current immutable-table specialization without
re-emitting RTL or changing the input. Unknown or ineligible tables retain the
generic helper. The option rejects unsupported preprocessor directives and
already-specialized or already-partitioned commit inputs. The manifest records
the choice, and `verify` regenerates and checks every derived commit source.

For large headers, `--outline-invalidation-mib 24` moves the generated
invalidation arrays into data-only translation units of at most 24 MiB.
The header declares each array with its original type and extent. Verification
reconstructs the declarations and every initializer from the original C++.
Include the data units when linking the model.

On the assertion-enabled 640×480 dual-CU OpenGPU `8a1919172` model this moved
78,666 tables into 60 data units. The generated header fell from 2.22 GB to
0.73 GB. The complete derivation and verification took 68.8 seconds with
72 MiB peak aggregate memory. The byte comparison covers the original tables
and method bodies.

Reshard verification hashes the original header while reconstructing the
derived header and data tables. It hashes each method shard while checking
its boundaries and reconstructing the original method stream.
For plain splits, verification compares the reconstructed method stream with
the original file as it checks the parts. One SHA-256 digest binds the shared
stream. Verification also checks each part's digest and the original end of
file. On the model above, this avoids a separate digest of 8.49 GB of numbered
method sources.

Two pairs on ARM64 macOS with Python 3.14.7 verified the same complete header,
all invalidation data and the six largest method groups from OpenGPU
`8a1919172`. Median verification time went from 12.33 to 11.80 seconds.
The sample saves 4.20 GB of repeated reads. The corresponding header and
method files in the complete model contain 10.72 GB.

The plain-split comparison was measured against `99a22e8` on the complete
OpenGPU model with 86 original files and 285 derived files. Both revisions
verified the same bytes in two alternating pairs on ARM64 macOS with Python
3.14.7. Median verification fell from 30.59 to 26.75 seconds, and the new
verifier used about 64 MiB peak RSS.

Generation compares and writes C++ files in bounded UTF-8 chunks. On an
unchanged 314,872,973-byte commit shard from the same model, temporary Python
allocations during the comparison fell from 601 to 3.1 MiB in two alternating
pairs against `bae89bb`. This measurement starts after the generated text is
in memory. Start `tracemalloc` at that point and measure
`tracemalloc.get_traced_memory()[1]` after calling `_write_generated` with
the existing shard and its text. Exact UTF-8 bytes, suffix replacement and
unchanged modification times are covered by
`python3 -B -m pytest flashsim/test_compile_incremental.py -q`.

Sharded compilation buffers regular translation units in 256 KiB UTF-8
chunks and writes them to scratch files. Publishing compares the finished
bytes against existing outputs so identical shards retain their timestamps.
On ARM64 macOS with Python 3.13.12, splitting 97.7 MiB of synthetic C++ into
64 regular shards reduced sampled peak RSS from 126.2 to 57.3 MiB. The two
split runs took 0.74 and 0.96 seconds, and all 65 output file digests matched.
Run `python3 -B -m pytest flashsim/test_split_streaming.py flashsim/test_compile_incremental.py -q`
to check byte equality, constructor handling, Unicode and unchanged output
timestamps.

To reproduce, create a derived directory with each tool revision and time its
verification on the same original C++ input:

```sh
python3 -B -m flashsim.reshard create --source "$ORIGINAL" --output "$DERIVED" \
  --max-mib 48 --outline-invalidation-mib 24
time python3 -B -m flashsim.reshard verify --source "$ORIGINAL" --output "$DERIVED"
```

For models with exceptionally large individual methods, pass
`--optnone-mib 8` to `create` to disable optimization only for methods over
8 MiB. This derived model requires Clang. Other methods keep the compiler
flags selected for the build. The manifest records the threshold and marked
methods, and verification checks each annotation against the original method
size and reconstructs the original source. Compilation may become faster at
the expense of runtime; validate the resulting model against a reference for
the intended workload before drawing performance conclusions.

On the assertion-enabled dual-CU OpenGPU `8a1919172` model, Apple Clang 16
compiled `dut_extra_49_0002.cpp` in 665.0 seconds. Applying `optnone` to its
single 63,504-line method took 48.2 seconds with the same precompiled header
and `-O2` for the other methods. The variant used 3.70 GiB peak aggregate
memory. Both objects exported the same 5,499 definitions, and the object
size increased from 3.27 to 4.27 MB. This comparison covers one translation
unit. Selecting these flags for a workload also requires measuring the
linked simulator.

The output directory must be new. The transformer splits complete generated
methods and, when requested, an existing chunked commit dispatcher. It adds a
header guard if needed and records hashes of the original and derived files
and transformer in `flashsim-reshard.json`. Verification reconstructs the
original method bytes, or the specified local-store transformation, and checks
the commit partition. Build all derived DUT objects and the wrapper against
the same header. Reuse an existing object only after checking the complete
header, source, compiler, flags, relevant environment and object integrity.
The output is derived C++, not a fresh RTL emission. These checks do not replace
running and validating the target simulation.

For compilers that support it, `FLASHSIM_STRICT_FLEX_ARRAYS=1` passes
`-fstrict-flex-arrays=1`. This can reduce Clang's compile time on generated
models with very large classes and many fixed-size arrays. It treats trailing
arrays of two or more elements as fixed-size, so enable it only when generated
code does not access those arrays beyond their declared bounds. It is opt-in;
compare simulation results for the target model before relying on it.

For a generated module with one exceptionally large posedge process, the
optional preparation command below writes a derived file with separate
processes, keeping all assignments to each target in their original order:

```bash
python -m flashsim.partition_clocked StreamingTypedTileColorLanes.sv \
  /path/to/scratch/StreamingTypedTileColorLanes.sv --groups 128 \
  --assume-default-initialization --assume-no-instance-drivers \
  --assume-stable-edge-inputs
```

This narrow parser accepts plain nonblocking assignments and pure `if`/`else`
expressions, and rejects unsupported statements and detectable outside writes.
The assumptions mean that random and custom initializer macros are off,
reset is set before the first clock, no instance output or inout drives a
partitioned target, and guard/RHS inputs stay stable throughout each clock
event; verify those conditions for the source and build profile.
The source file is never changed. On the current H6 color module, the derived
128-way output matched the previously screened local split byte-for-byte;
the bounded trace and 32×32 scene matched Verilator. Enable bound verification
checks separately with `--assertions` and validate the resulting native model.

`FLASHSIM_DATA_REGION_FIELDS=1024` optionally groups the primitive storage
prefix of large, bulk-initialized DUTs into data-only base classes. This bounds
the compiler's type/alias metadata search while retaining member names and
byte positions. It is off by default. Cuts avoid base tail padding, and
compile-time size, alignment and position checks reject incompatible layouts.
Grouping runs after method splitting, so evaluator shard sources stay unchanged.
It also supports the static assertion count on assertion-enabled models.
Rebuild every object and wrapper against the same generated header; never mix
flat-header and grouped-header objects. This is a compile-time experiment,
not a claimed simulator-runtime improvement.

Ready eager passes share a typed guard table in the worklist dispatcher,
reducing calls through thousands of small per-region wrappers. The dispatcher
preserves generation/data cache updates, pending flags and every eager chunk's
order. Regions outside the already-drained dependency closure retain their
complete lazy evaluation path. Set `FLASHSIM_UNIFORM_PASSES=0` when generating
a model to select the legacy wrappers for a controlled comparison.

On the qualified four-CU desktop model, balanced same-work O2/PGO measurements
save **3.13%** on an actual Mesa64 trace and **3.72–4.92%** on native renders.
Idle throughput is about 2% lower. All native RAM and counters match, and the
full 640×480 desktop, redraw and strict trace pass. Only the dispatcher source
changes; the header and 36 other compiled objects are reused unchanged. See
the [qualification and all timing samples](docs/uniform-pass-dispatch-2026-10-17.json).

### Profiling active dispatch

The default small-model emitter removes a repeated eager demand if a
top-level check already dominates it in the same next-state tree. The
generation pages stay stable there until commit. Calls inside a branch
cannot establish a fact for its sibling or for the next edge.

Large models can specialize hot groups of 64 worklist entries. Collect a
profile with `FLASHSIM_DISPATCH_PROFILE=1` during emission, rebuild all model
objects, and run representative inputs. Call `dut.report_dispatch(stderr)`
once at the end of the run. The ARTI GpuHostSystemAxi wrapper does this on
normal exit. The report prints `FLASHSIM_PASS_WORDS` and
`FLASHSIM_HOLD_WORDS` assignments. Use their comma-separated values during
a fresh emission with profiling disabled. An empty value keeps ordinary
dispatch. For example, if the report selected pass words 2 and 5 and hold
word 1, a new build can use the following environment.

```sh
export FLASHSIM_DISPATCH_PROFILE=0
export FLASHSIM_PASS_WORDS=2,5
export FLASHSIM_HOLD_WORDS=1
```

Collect a separate profile after changing the design or grouping. Profiling
adds per-instance counters. Only complete words with at least 200,000 slot
visits and mean occupancy of six passes or four holds are recommended. The
emitter checks the actual dependency graph before using ordered direct
calls. A lazy dependency or backward wake keeps the ordinary pass scan.
Ready passes observe forward wakes as they run. Holds use the original
snapshot and leave new wakes pending. An invalid index fails generation.

Three independent options are off by default. Set them during emission
and compare checked results and elapsed time against the original model.

- `FLASHSIM_FILTER_HOLDS=1` groups adjacent scalar update helpers with
  matching dependencies. A slot whose write guards cannot fire may clear
  its pending bits without calling the helper. Earlier pending work, stale
  prerequisites and unrecognized effects retain the call. This changes
  the diagnostic hold invocation count. Use the same setting for
  profiling and for the final run.
- `FLASHSIM_PACK_PORTS=1` scans enabled memory ports in order in split
  models with at least 64 contiguous outlined write ports. Address and data
  evaluation still precede stores. All enable assignments remain per DUT.
- `FLASHSIM_SKIP_ZERO_ENABLES=1` avoids rewriting an inactive bank of
  at least 64 outlined write enables. It checks the previous per-instance
  write latch and the current enable bytes. A transition from active to
  inactive still clears the bank. Only a complete sequence of simple loads
  qualifies. Expressions and intervening cone evaluations keep the usual
  code. This works with either port dispatcher. Check both quiet and
  write-heavy workloads because the extra test can cost time.

These options change evaluator code only. They leave the number of clock
edges and ARTI interrupt service policy under the caller's control. A
profile is a candidate for measurement. Compare total build and run time
on a different workload before keeping a choice.

#### Reusing split objects across schedules

For a large explicitly split build, set `FLASHSIM_DISPATCH_PLAN=1` during
the initial `compile_file` or ARTI generation with all scheduling
options at their defaults. The ordinary sources stay unchanged. Keep the
generated `dut.dispatch.json`, header and all source shards together.
The plan contains the eligible pass groups and generated hold masks. It
checks the hashes of the header and **every** shard before use, including
the helpers that justify those masks. Treat it as generated C++ and use
only trusted build artifacts.

For a single-threaded replay, generate a replacement for `dut_0.cpp`
with the following command. Compile it with the original include directory
and compiler flags. Link it **in place of** the original core object,
keeping all the other objects. Use a fresh output path for each variant.

```sh
FLASHSIM_DISPATCH_PROFILE=1 FLASHSIM_FILTER_HOLDS=1 \
  python3 -m flashsim.dispatch_plan model profile.cpp
```

This profiling mode counts all instances on the calling thread together.
Each worker reports its own recommendations on normal thread exit.
Use the original per-instance profiler when measuring several DUTs
independently. Keep counters out of timed runs. For example, if replay
selected pass words 2 and 5 and hold word 1, generate the timed variant
with the following command.

```sh
FLASHSIM_PASS_WORDS=2,5 FLASHSIM_HOLD_WORDS=1 FLASHSIM_FILTER_HOLDS=1 \
  python3 -m flashsim.dispatch_plan model specialized.cpp
```

If the original core also has many unrelated methods, pass
`--rest stable.cpp` to both the profile and timed builds using separate
output directories. Each run places only the outlined `tick_nba` and
`_mem_prepare` (when present) in the requested output. Compile the
remaining methods in `stable.cpp` once and reuse that object when its
contents, includes and compiler settings match. Link both objects in place
of the original core. Measure a baseline with the same separation because
translation unit boundaries can change inlining and code placement.

Changing the model, a helper, the grouping or the header requires a new
plan. Changing compiler flags may also require rebuilding the other objects.

### Skipping stable combinational outputs

For a split model with a pass table, try a second specialization after
choosing the dispatch order. The tool reads the trusted, unmodified
`dut.h` and `dut_*.cpp` files in the same directory. Each invocation
writes a new replacement for `dut_0.cpp` outside that directory. Compile
and link each replacement with the matching header and other objects.
The default emitter and scheduler are unchanged.

```sh
python3 -m flashsim.stable_dispatch model sample.cpp --instrument
# Link sample.cpp in place of dut_0.cpp. Run a single-threaded training
# replay to normal exit, redirecting stderr to sample.log.
python3 -m flashsim.stable_dispatch model check.cpp --profile sample.log --direct-only --verify
python3 -m flashsim.stable_dispatch model fast.cpp --profile sample.log --direct-only
```

The training run counts how often each input and old output is zero,
one, or equal to its first value. The compiler uses these frequencies
to propose constants. For example, when a mux selects zero, its data
input can be ignored. The compiler must derive every output using the
remaining input facts. The runtime tests those facts **and** every old
output after the usual pending and generation updates. A mismatch runs
the entire original computation. This only applies to recognized scalar
assignments whose wakeups are conditional on output changes. It never
advances the clock or coalesces device requests.

Use the verification build on independent traffic. It runs every body,
aborts if a predicted stable output changes and prints per-slot visits
and hits on stderr at thread exit. In the timed build, a hit skips the
body. Compare edge values and final state against the original model.
Reprofile after changing the model or schedule.

The defaults require 3,500 visits, at most ten comparisons and an
estimated hit fraction of at least 0.80. The estimate subtracts the sum
of individual miss fractions from one. It only ranks candidates on the
training workload. Adjust `--min-calls`, `--max-checks`, `--coverage`
and `--min-bytes` (generated body length) for a different design.
Omitting `--direct-only` also specializes indirect calls with a switch.
Include the unguarded control in calibration because extra branches,
code size and profile collection can outweigh the avoided work.

### Reusing write enables across a commit

For a split design with many memory write ports, the prepare step
already knows which groups of ports will write. Carry one bit for each
32-port group in a local variable until the store step. This avoids
scanning every enable again after committing registers. It also avoids
writing zeros to inactive groups when the previous edge had no writes.
The first preparation after a write refreshes every group so that no
old enable can survive.

Use the isolated dispatcher and its matching, trusted helper directory.
The input can use the ordinary port calls or `FLASHSIM_PACK_PORTS=1`.
A prior stable-output specialization is compatible.

```sh
python3 -m flashsim.store_banks model/dut_0.cpp model banks.cpp
```

Build `banks.cpp` in place of `dut_0.cpp`. The helper directory must
contain the original `dut.h` and `dut_stable.cpp`. The tool checks the
bulk zero constructor, the complete preparation and store layouts and
the intervening commit sequence. It requires 64 to 2,048 simple loads
from byte fields. Leave `FLASHSIM_SKIP_ZERO_ENABLES` unset for this comparison.
Unsupported shapes raise an error without replacing any files.

Each edge snapshots all enables before the first address or data
calculation. Calls and stores preserve port order, including multiple
writes to one address. This relies on the generated helpers leaving
the enable scratch fields untouched. The class layout and other
translation units are unchanged. This option adds branches and a
second copy of preparation code. Compare the result with the existing
dispatcher on the same stimulus and confirm both state and timing
before adopting it.

### Commit invalidations

Dense immutable commit-invalidation lists use predecoded eight/four-cell blocks
plus scalar remainders, allowing portable counter increments to vectorize.
Duplicates and unsigned wraparound are preserved; unknown, mutable, partial or
shadowed lists keep the generic helper. Packed tables use 16-bit or 32-bit
entries as needed; 32-bit tables require at least 1,024 IDs. Partitioned commit
files retain only the packed tables their own methods reference. Set
`FLASHSIM_COMMIT_BLOCKS=0` during generation
for the legacy path. This host optimization is independent of RTL lanes and
shader VLEN. The 32-bit path matched final memory and the observed bus trace over a
one-million-cycle 1280×720 desktop prefix; this is not a full-frame result.
On the earlier four-CU model, final balanced measurements
save another **5.08%** on Mesa64 and **1.80–3.96%** on native renders, with
identical RAM, cycles and counters. Both host changes together save **8.21%**
on that fixed Mesa64 trace. The actual full desktop and redraw, strict replay,
120 package tests and 4,103 sanitized reference cases pass. See the
[qualification and all final samples](docs/invalidation-blocks-2026-10-17.json).

For large designs with overlapping page lists, try commit-local grouping
on a **copy of the commit translation unit**. Keep the generated input
directory unchanged.

```sh
python3 -m flashsim.commit_groups model grouped.cpp --minimum 768 --width 64
```

Compile `grouped.cpp` with the original flags and `-Imodel`, then replace
`dut_commit_chunks.o` when linking. If using compiler feedback, train
the changed source again. The tool expects an unpartitioned commit file,
the matching header and 16-bit packed tables. It rejects an unsupported
shape or a plan outside the range of 1 to 64 groups. The original model
remains usable. Normal generation and linking are unchanged.

A table with at least `--minimum` page IDs (default 512) and no repeated
indices can contribute to a group. Pages appearing in exactly the same
set of at least two candidate tables form a group when there are at least
`--width` such pages (default 64). Each executed table adds one to the
corresponding local counters. On return from the generated commit loop
each group adds its count to every member page. This preserves multiplicity
and unsigned wraparound. Direct increments, other tables, wakeups and
register writes stay in place. The transform relies on the compiler's
write-only interval for page generations and checks the generated code
before delaying increments.

Benchmark the unmodified object alongside each choice with the same trace.
More groups can add work even when they reduce page updates. Use
`flashsim.autotune` on complete simulations with checked work signatures,
then validate the choice on an independent workload.

Dead-code elimination uses a worklist to visit each reachable assignment once.
This avoids repeatedly scanning the growing live set on deep dependency chains.
The change preserves assignment order and every output, sequential-read and
memory-write root. On the full four-CU desktop model, the optimized IR is
byte-identical to the previous optimizer's captured output. This improves model
generation; generated simulation behavior and runtime code remain unchanged.

Shared combinational leaf dependencies reuse immutable answers within each
emission pass. The temporary cache holds up to 32,768 answers and 1,048,576
leaf references across small and large answers. A cached answer holds up
to 65,536 names, and up to 1,024 answers can exceed 256 names. The active
DFS frontier has its own 1,048,576-reference limit. It releases partial
frames before using the exact per-root walk for a cycle or an oversized
frontier. The complete root answers retain their full capacity.

The focused tests compare leaves with independent walks and compare emitted
C++ bytes and simulation results for memory and mixed eager/lazy models.
On ARM64 macOS with Python 3.14.7, a synthetic 3,000-level frontier with
700 shared leaves and one distinct leaf per level used 113.53 MiB in
`20ee9d9` and 47.47 MiB with the frontier limit, measured with
`tracemalloc`. Both runs returned the same 3,701 leaves. The measurement
covers the dependency traversal.

```bash
PYTHONHASHSEED=73 python3 -m pytest flashsim/test_emit_leaf_cones.py flashsim/test_emit_leaf_dependencies.py
```

GSIM/arcilator-style used-bits and dedup shrink the busy path. `usedBits`
propagates low-bit demand backwards from outputs/registers/memory writes
(ADD/SUB/MUL/AND/OR/XOR narrow to the demand, compares/division keep full
width, shifts and concat distribute), shrinks internal scalar wires to the
demanded width, and truncates their RHS so wide limb ops do less work
(e.g. FMA 107→48 bits). `commonExpr`/`dedup` merges structurally identical
scalar wires to the lexicographically smallest canonical name. Small
1-bit functions (≤6 input bits, ≥20 nodes) are precomputed once to a
lookup table (`(table >> index) & 1`), like arcilator `arc.make-tables`:
static exhaustive caching beats the boolean tree when the inputs change
every tick. All three are on by default and opt out with
`FLASHSIM_USED_BITS=0` / `FLASHSIM_DEDUP=0` / `FLASHSIM_LUT=0` (or
`FLASHSIM_LUT_MIN_NODES` to retune).

Idle write gates compare against the state at the start of a clock edge. A
later nonblocking write that restores that value must still override an
earlier pending write. Constant-clear and sticky-copy gates therefore retain
later writes to a previously written register, including across nested
conditions and the reset epilogue. Reset hoisting also stays within registers
with one top-level writer. Seven native C++ regressions cover repeated reset,
conditional clear, reset/write ordering and restoring copies; all seven fail
on the preceding implementation and pass after this fix. These checks do not
establish complete GPU qualification or a performance gain. The complete suite
passes 431 tests with 22 optional checks skipped on Python 3.14.7. Reproduce with:

```sh
python3 -B -m pytest flashsim/test_pending_nba_priority.py flashsim/test_opt_gsim.py flashsim/test_opt_mux.py -q
python3 -B -m pytest flashsim -q
```

For a future compilation, `FLASHSIM_PHASE_TIMINGS=1` writes flushed
`[flashsim-phase]` JSON begin/end records to stderr for frontend, parsing,
optimization, emission and shard splitting. Optimizer records include DCE,
SOP merging, reassociation, deduplication, used-bit demand, the following
folds and LUT conversion. End records contain wall seconds and success/error
status. Diagnostics retain no IR or caller frames and create no evidence
files; they do not enable tracing in an already running process. Small native
and stub-CIRCT tests confirm identical generated model/shard bytes with the
flag off/on, including unchanged compilation exceptions:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q -p no:cacheprovider \
  flashsim/test_phase_timing.py flashsim/test_compile_incremental.py
```

Unit GPU benches (Apple M4 Max, alternating baseline/candidate runs) keep
every `dout` identical to 1-thread Verilator and lift the geomean, with
`VectorBackend` +14%, `Gpu` +9%/`InstructionCache` +7% from tables alone
on top of dedup; see the unit table below rather than the ARTI wall
clock, which was not re-measured in this tree.

Trace-guided tuning uses the same runs: `FLASHSIM_COMMIT_PROFILE=1`
emits `_commit_counts/names` (per-ID `_wl` hits) to find hot writes
(`GpuSystem` `cycleCount/activeCuCycleCount` 99.99% of 2M commits).
`FLASHSIM_COMMIT_HOT=cycleCount,activeCuCycleCount` hoists those IDs
ahead of the cold switch (opt-in per model; warm median +0.1% on
`GpuSystem`, correctness kept, default off until tuned per RTL/workload).
`python3 scripts/commit_profile.py GpuSystem` automates that loop
(profile, pick top-2, rebuild with `HOT`, warm-median compare).
For `ARTI` wall clock, `scripts/pgo_arti.sh MODEL_DIR -- <training>`
automates the two-phase `PGO` build around `build_embedded.sh`
(instrument, train with `LLVM_PROFILE_FILE`, merge, rebuild); train on
a representative `pipe_desktop` window covering scanout+raster+shader,
not `arti_smoke`, and keep the profile outside the tree with its trace
manifest.

ARTI A/B (needs a probe initramfs under `$WORK/initramfs.cpio.gz`; build via
`arti-work` probe setup or copy from a prior run):

```bash
./scripts/bench_arti_backends.sh
ROUNDS=3 ./scripts/bench_arti_backends.sh              # quieter mean wall
ARTI_MODEL_STATS=1 ./scripts/bench_arti_backends.sh   # tick/active counters
FLASHSIM_QEMU=/tmp/qemu-fs-new ./scripts/bench_arti_backends.sh
```

**GpuHostSystemAxi / OpenGPU probe** (real QEMU/Linux MMIO + job-queue self-test;
this is the go/no-go wall clock, not microbench MHz).

Measured 2026-09-17, quiet machine, `ROUNDS=3`,
`FLASHSIM_QEMU=/tmp/qemu-fs-new` (dmux-chunk embed at `b658f9b`) vs
`qemu-system-aarch64.verilator`:

| Backend | Mean wall | Per-round wall | Guest self-test |
|---|---|---|---|
| FlashSim | **6.3 s** | 8 / 6 / 5 s | 4.57 / 3.38 / 3.55 s |
| Verilator-linked QEMU | **19.0 s** | 19 / 19 / 19 s | 11.22 / 11.61 / 11.02 s |
| Speedup | **3.0×** | (VL wall / FS wall) | |

The 2026-10-27 unit-suite refresh does not replace this probe. The local
FlashSim QEMU binary is from 2026-10-15 and the Verilator QEMU binary is from
2026-10-14, so rerunning them would not measure this tree.

First FlashSim round is often cold (I-cache / codesign); warm rounds land
around 5–6 s wall / ~3.4–3.6 s guest (~3.2–3.8×). Re-run `ROUNDS=3` before
claiming a regression — single-run noise is ±1 s.

Recent GPU emit/opt wins on this path (correctness-checked vs Verilator on
unit benches):

- **O(dirty) dirty-flag reset** — the write worklist cleared its whole flag
  array every tick (`memset(_w, 0, 13369)` on `GpuHostSystemAxi`) to consume
  the one or two slots a live tick actually dirties. Resetting by walking the
  previous tick's list instead is O(dirty), not O(signals). Measured: idle
  ARTI path 328 → 175 ns/tick, scanout-active 540 → 426 ns/tick, unit benches
  +1.32x geomean (Gpu 1.44x, VectorBackend 1.32x, GpuHostAxi 1.33x,
  GpuSystem 1.18x).
- **Top-gate demand hoist** — hold entry evals only wires needed by outer
  gates/NBAs; mega coalescer SSA stays inside the arm.
- **Absorb `v & (…|v|…)`** — instruction-cache one-hot gates (~7 KB → ~110 B).
- **Sibling `&`/`|` prefix CSE** — L2 long-if spines (12k → 2.5k nodes).
- **Mux chunk on NBA RHS** — coalescer `readData` is 8×63-deep priority muxes
  inline in holds; split into skip-cached `_dmux` chunks (SPLIT=32 / CHUNK=16)
  so early arms skip later evals.

### Measuring the active phase

The unit benches and the ARTI wall clock are different machines. Every
speedup number above comes from a stimulus that leaves the GPU idle, and
holding the command stream open does not change that: `FLASHSIM_HOT=1`
resubmits the same kernel every cycle and measures 0.99–1.02x cold, because one
CU running `addi; fadd.s; cease` idles between launches either way. The
fixed-function scanout is what dominates the ARTI present phase, and it is
free-running by construction.

`arti_rtl_model_skip_stats()` exposes per-tick skip traffic (ticks, commit
slots, hold invocations, holds that wrote) so a driver can separate "the commit
path is expensive" from "the wake set is too wide to skip anything" without
knowing anything about the design. Driving the scanout registers over the
model's own MMIO path with it gives, on this machine:

| phase | ns/tick | commit/tick | holds/tick | holds that wrote/tick |
|---|---|---|---|---|
| quiescent | 152 | 0.00 | 0.00 | 0.00 |
| scanout running (64×64) | 385 | 1.00 | 2.00 | 1.00 |

Note the skip kernel is doing its job in the active phase — 2 hold
invocations and 1 commit per tick while the scanout runs — so the active cost
is the tick skeleton, not wasted re-evaluation.

### Where the ARTI wall clock is actually lost

Both ARTI backends expose the same C API and were built from the same RTL, so
linking one driver against each gives a like-for-like per-tick cost. Measured
on the scanout workload above (`TICKS` advanced exactly, not by timing
`check_irq`, which advances one tick on the Verilator backend but up to
`ARTI_MODEL_IRQ_PUMP` on this one):

| workload | FlashSim | Verilator (8 regions) | ratio |
|---|---|---|---|
| scanout running | **405 ns/tick** | 11,492 ns/tick | **~28×** |
| scanout disabled | **153 ns/tick** | 14,737 ns/tick | **~96×** |

The Verilator figure is the ARTI backend built by the normal flow, so it has 8
compiled eval regions; its runtime pool defaults to all cores
(`VerilatedContext::m_threads = getProcessDefaultParallelism()`), not to
`ARTI_VERILATOR_THREADS`, which only affects codegen.

Verilator's cost is flat at ~11.5 µs whether or not the GPU is doing anything,
because it re-evaluates the whole cone every cycle; FlashSim varies 3× with
activity. **So the end-to-end ARTI loss is not per-tick cost** — it is the
number of cycles advanced per host access. One guest MMIO read advances:

| scanout | ticks per MMIO read |
|---|---|
| disabled | 130 (settle early-exits at `SETTLE_MIN`) |
| running | 500,002 (the full `ARTI_MODEL_MMIO_ADVANCE_CYCLES` cap) |

`gpu_active()` was true whenever `_chg != 0`, and a free-running scanout commits
one state element per tick and issues **zero** AXI traffic, so activity never
went false and **every** settle burned its full 500k budget. Activity is now
`axi_busy() || (_chg && tail < ARTI_MODEL_CHG_TAIL)`: externally visible AXI
traffic keeps a real job alive indefinitely, while state changes get only a
bounded, per-settle budget to drain. The budget is reset at the start of every
settle — leaving it global lets it saturate once and starve every later settle,
silently capping a long AXI-free job at `SETTLE_MIN`.

| ticks advanced per guest MMIO read | before | after |
|---|---|---|
| scanout disabled | 258 | 258 (unchanged) |
| scanout running | 500,002 | **4,114** (122×) |

`ARTI_MODEL_SETTLE_NS` (default 0) additionally bounds one settle in wall-clock
time, so no activity policy can hold QEMU's BQL for a whole tick cap.

Note what this does and does not buy: it cuts *latency per host read* and the
per-read tick count, not the total simulated cycles a job needs. Total wall
clock is still (cycles the job needs) × (ns/tick). That is measured end to end
below.

### End to end: the Debian present workload

The scanout micro-benchmark above is fixed-function and leaves most of the GPU
cold. The real workload is `opengpu_pipe_blit` then `opengpu_pipe_present` on the
`debian-320x240` display profile, which has both shader cores on. Both backends
come from the same RTL and run the same ISO, timed over the serial console:

| stage | FlashSim | Verilator (8 regions) | ratio |
|---|---|---|---|
| blit | **0.130 s** | 22.777 s | **175×** |
| present | **129.606 s** | 353.030 s | **2.72×** |
| GPU test phase | **129.737 s** | 375.807 s | **2.90×** |
| whole run | 169.925 s | 422.461 s | 2.49× |

Both report `OPENGPU PIPE PRESENT PASS: 320x240 painted=38160 tint` and
`BENCH_RC=0`, so the two backends agree on the rendered pixels, not just on the
timing. The whole-run figure is the weakest one: past ~40 s it is measuring
Linux boot, not the GPU.

Present is 99.9% of the GPU test phase, so this is where the remaining work is,
and it is a real remaining loss rather than a measurement artifact. Two earlier
comparisons that looked far better were not: they ran a `pipe_present` that
failed immediately with `EOPNOTSUPP` on *both* backends, so they timed how long
each took to give up. The display profile turns the vertex core on by default,
and the driver rejects any submit whose vertex flag does not match the hardware
(`driver/opengpu_compute.c`), so `pipe_present` has to go through the vertex
path to draw anything at all.

The present phase is bound by per-tick cost, not by how fast the host can drive
the model. The ARTI device polls the model from a `QEMU_CLOCK_HOST` timer and
gives the model one tick per poll, so the poll rate looks like a floor on
wall clock. It is not — sweeping it over a 16× range moves the phase by 1.2%,
which is noise:

| IRQ poll interval | present |
|---|---|
| 25 µs | 137.83 s |
| 100 µs (default) | 139.44 s |
| 400 µs | 138.35 s |

Sweeping it required relinking the driver, which first produced a binary linked
against a stale model archive and a present phase that never finished; the
control run is what caught that. A model relink has to check that the archive in
`hw/misc/` is the one the build actually produced — `build_embedded.sh` only
copies it when the bytes differ, so a tree can keep serving an older model.

### Where the tick actually goes

Profiling the ARTI model under `sample` (scanout registers driven over MMIO,
same RTL as the integration build):

| | total samples | `tick_nba` | `host_host_*` evals |
|---|---|---|---|
| scanout running | 6614 | 33.3% | **52.3%** |
| scanout disabled | 6822 | 79.9% | **0.0%** |

The fixed-function cone is `host_host_core_rp_*` (ROP / clipper / texture).
`skip_partition_key` bucketed it by `host_host` alone, so **91 wires shared one
generation counter**: every leaf the display path touches invalidated all 91
`eval_*` methods, every tick. Switch the scanout off and they skip perfectly.
Splitting that cone by submodule plus a hash bucket takes the largest partition
from 91 wires to 23, costs 18 extra entries in the per-tick guard walk
(94 -> 112 partitions), and measured 1.32x on the scanout-active path and 1.73x
idle — but re-profiling moved `host_host_*` only 52.3% -> 47.6%, so the bucket
size was a symptom, not the cause. Those wires read a common set of leaves, so
one scanout state change invalidates every sub-bucket: the cone is genuinely
recomputing wide pixel work each cycle, and the lever there is the code the
compiler sees, not the invalidation granularity.

### Attributing the tick skeleton

`tick_nba` is 33% of a scanout-active tick and 80% of an idle one. Rebuilt one
shard with line tables and re-profiled; the self time resolves to:

| share of tick_nba | what |
|---|---|
| 15.6% | the hold dispatch scan: `for (w = 0; w < 70u; w++) bits = _h_need[w] \| _h_busy[w];` — every word, every tick, for a design that dispatches ~0.8 holds per tick |
| ~7% | guarded eval sites `if (X__ok != _pg[p]) eval_X();` |
| 4.7% | `if (__we0 \| __we1 \| ... \| __we108)` — a 109-way OR of mem-write enables, evaluated unconditionally before knowing whether any write can fire |
| 2.2% | `_commit()` |
| 0.6% | the O(dirty) dirty-flag reset |

The dispatch scan is now a summary-of-words bitmap (`_h_any`, one bit per hold
word), so the loop runs `ceil(nw/64)` iterations — 2 instead of 70 — and a word
is only touched when awake. Measured 1.13x idle, 1.05x scanout-active.

That change also exposed a gap in the test suite worth recording: the 14-bench
Verilator byte-diff **passed 14/14 on a build where the inline wake path
updated `_h_need` without arming `_h_any`** — every hold woken through a set of
at most `_BUMP_INLINE` holds simply never ran, and the ARTI scanout reported
inactive. The unit benches never wake a hold that way. `test_emit_wake.py` now
asserts the invariant directly (and the assertion is checked to fail when the
fix is removed).

Tried and **reverted** (no net win, measured not guessed):

- **Guard-homogeneous hold fusion.** Buckets are split by write partition but
  woken by guard partition, and on `GpuHostSystemAxi` 4334 hold methods share
  only 742 guard signatures (one signature is shared by 1024 methods), so
  fusing them cut the method count to 1432 and the wake-edge count 3.3x — and
  measured 0.97x geomean over 15 interleaved rounds (Gpu 0.93x, GpuSystem
  1.04x, GpuHostAxi 0.91x, VectorBackend 0.99x). Waking one statement then
  re-runs its whole fused bucket, and that coarser granularity costs more than
  the saved calls. The mismatch is real; a coarser bucket is the wrong lever.
- **Packed 64-bit word wake masks** (`FLASHSIM_WAKE_PACK`, off by default) —
  3.5x fewer wake-construction ops, measured 1.003x geomean, because commit
  only runs ~1 slot per tick so the whole path is under 1% of a cycle.
- **`-O2` for `dut_commit.cpp`** — `-O1`/`-O2` there compile in 50/70s, not
  "hours", so the stated rationale for the `-O0` is wrong. On the `vertex_draw`
  replay it is neutral: commit runs 0.67 slots/tick there. But "neutral" is
  workload-specific, and on the *scanout* path that a present actually spends
  its time in it is a large regression. Measured on the 320x240 model with the
  scanout free-running (1.00 commit/tick, the free-running-display case), Apple
  clang 16, M4 Max, ns/tick over three runs each:

  | `dut_commit.cpp` | idle | scanout active |
  |---|---|---|
  | `-O0` (current) | 180.7 | **199.4** |
  | `-O1` | 111.5 (-38%) | 190.1 (**+33% worse**) |
  | `-O2` | 114.3 (-37%) | 234.8 (**+64% worse**) |

  So `-O0` stays, and for a different reason than "compile time": raising it
  buys a large idle win and pays a much larger active loss, because the commit
  body bloats the hot tick path. Quote the workload with any commit-path
  number. (`-O3` on the shards is also a slight loss on this codegen: idle
  181.1 → 186.6, active 199.8 → 205.6.)
- cond-ranked mega promote, hold-bucket 64, fanout-ranked promote, SETTLE_MIN=128 default, noinline outline
  of coalescer hold arms, global dmux SPLIT=16 / CHUNK=8, Concat-part-only hoist
  of vectorTlb `writeData` 16-deep lanes, heavy-hold isolation by ternary size,
  threading `demanded` through wide/ternary emit (I-cache only), deferring deep
  mux select demands out of `_emit_compute` / Concat entry (noisy win, quiet lose),
  vectorDataCache 32-bucket skip partitions (+1.0 s wall vs dmux baseline),
  L2 SSA shard colocation by `tid%65` (wall tie), L2 `always_inline` (clang -O2 hang),
  vector ALU 32-bucket skip partitions (multiplyAlu/…; +1.0 s wall).

Also tried against the present workload above. These were measured by recording
a full guest run's model calls and replaying them against a candidate model,
checking every return value and every written byte against the recording, so a
behavioural regression shows up as a mismatch rather than as a faster number.
The recording was taken on the `vertex_draw` workload: 21.6 M ticks, 1.31 G hold
invocations, and the baseline candidate replays it at 7.85 µs/tick with zero
mismatches.

- **The giant `sharers` hold ladders.** Sixteen holds are ~6,100 lines each with
  864 `sharers_n =` assignments, and "body lines × executions" makes them look
  like half the cost. They are **0.8%**. They are nested `if`s: the outer
  condition is a large disjunction, so when it is false the whole ladder is
  skipped in O(1), and lines are not executions. Profiling the standalone replay
  binary instead of QEMU gives `tick_nba` 87.65%, all `_eager*` 10.42%, all
  holds 0.8%. Cost proxies only work on straight-line code.
- **`-O3` on the shards, and `-O2` for `dut_commit.cpp`** — 7.85 → 7.79 and
  7.85 → 7.76 µs/tick. Both noise against this replay, and the `-O2` costs 10.5
  minutes of compile. Re-measured against the scanout path rather than this
  replay, both are small losses — see the `dut_commit.cpp` entry above.
- **Smaller `_EAGER_CHUNK` (1024 → 256) for instruction locality** — exactly
  0%. A 10,711-line pass becomes four chunks of ≤2,689 and nothing moves.
- **Skipping the sequential guard list when nothing was invalidated.** Every
  guard is "has my page moved since I last ran", so a tick that invalidates
  nothing can skip all 878 of them behind one compare. Measured 7.85 → 7.81:
  pages are invalidated on essentially every tick (27.4 of 4,240 passes re-run),
  so the gate never fires.
- **Trimming the coarse `_up` wake channel.** 94 passes are woken when one L2
  state decode flips; 73 genuinely depend on it. The 21 spurious ones are small,
  so the reachable win is under 1%.
- **Within-function CSE of repeated wire expressions.** 21.5% of assignments are
  structurally repeated inside their function, but 53.6% of those repeats are
  single-operator (`!x`), where sharing costs the load it saves. The profitable
  bucket is the two-operator one, and it adds ~66k locals to a function that is
  already 24,000 cycles.
- **Bit-parallel evaluation.** The design does have lane structure — 91
  isomorphic families, 89 of them 256-way, from the L2 tag ways — but they cover
  only **10.5%** of wires (19.4% inside the hottest passes). Arithmetic would
  drop to ~0.9×, i.e. a 1.11× ceiling, in exchange for widening the expression
  layer's type system and validating lane correspondence.

That list is the shape of the remaining problem. Change detection is close to
optimal: 27.4 of 4,240 passes re-run per tick (0.6%), and the ones that re-run
have to. One L2 state decode bit has 111,005 transitive consumers and gates 4,083
of the 4,322 wires in the hottest pass, so that cone genuinely recomputes when
it changes — the dependency is dense and real, not an artifact of coarse
invalidation. At ~0.9 cycles per wire the emitted code is close to what scalar
bitwise evaluation costs.

Going further therefore means changing what has to be evaluated, not how fast it
is evaluated: `l2.slices[*].sharers` and `valid` are dynamically indexed
register vectors that firtool expands into hundreds of per-entry enable chains,
and modelling them as array-indexed writes is a frontend change. Nothing in
this file can substitute for it.

### Compile the commit invalidation helper separately

The 2026-10-15 GTK trace on the current 640x480 shader-core model found
`fs_bump`, the page-invalidation loop called by `_commit`, was the largest
active function in the host CPU sample. The model had 28,896 pages, so the
earlier commit-path measurements above do not describe this workload.
The splitter now emits the loop in `dut_commit_helpers.cpp`, which uses the
default shard `-O2`, while the large commit switch stays at `-O0`. Its ordered
increments, duplicate page IDs, and uint32 wraparound semantics are preserved;
other shards still inline their original helper.

On the same generated RTL, 32 KiB clears improved from 51.235 to 44.709 ms
(12.7%, medians of three alternating runs of 20 clears). The existing GLES
reproducer drawing a 160x120 rectangle in native 640x480 mode improved from
63.750 to 60.000 s (5.9%). The first eight Weston draws at 64x64, including
preparation and waiting, took 85.074 versus 70.138 s (17.6%). Guest timings
are single paired runs and include queue/scheduling effects; these numbers
are not a full-screen 640x480 redraw benchmark. Both builds pass GLES pixel
assertions and GTK idle/active readback plus the existing scanout gate.
All 44 host tests pass, including cross-TU helper linkage, duplicate IDs,
zero-length invalidation, and generation-counter wraparound. PGO was disabled
for this comparison.

### PGO is available and is the only flag-level win left

The embedded build (`arti_model.py`'s `BUILD_EMBEDDED` template) uses plain
`-O2` on the shards, `-O0` on `dut_commit.cpp`, `-O1` on the wrapper, and no
`-march`/`-mcpu`. Of those, only the optimisation *level* has anything left in
it, and it is negative: `-O3` on the shards is a slight loss (see above), and
`-mcpu=native` measured inside the noise on the scanout path (active
210.0 → 203.3 ns/tick, idle unchanged) while costing build portability.

Two-phase PGO is the one thing that does pay. Compiling the shards with
`-fprofile-generate`, running the model, merging with `llvm-profdata`, then
recompiling with `-fprofile-use` measured (Apple clang 16, M4 Max, ns/tick,
three runs each, scanout free-running plus a quiet-MMIO phase):

| model | phase | `-O2` | PGO | delta |
|---|---|---:|---:|---:|
| 320x240 (shader cores on) | idle | 180.7 | 166.6 | **-7.8%** |
| 320x240 | scanout active | 199.4 | 184.2 | **-7.6%** |
| GpuHostSystemAxi 64x64 | idle | 123.9 | 115.5 | **-6.8%** |
| GpuHostSystemAxi 64x64 | scanout active | 143.4 | 132.6 | **-7.6%** |

PGO is opt-in because it doubles shard compile time (two full passes over
~90 MB of emitted C++) and needs a representative training workload.
`arti_smoke.cpp` is not one: it reads
`GPU_ID`, writes `color_base` and checks an IRQ, so a profile from it would
describe almost nothing. Training has to cover the paths that dominate a real
run (the free-running scanout, the raster/fragment path, the shader path), and
picking that workload is a design decision, not a build default. PGO also does
not threaten the byte-identical emitter output claimed below, since it changes
only the compiler's decisions, not the emitted C++.

Anyone wiring it up should train on more than the scanout alone: the scanout
path and the shader path barely share a hot branch, and a scanout-only profile
is what the numbers above actually are.

The embedded build supports both phases without changing the default build:

```sh
FLASHSIM_PGO_GENERATE=1 ./build_embedded.sh
# Run the representative QEMU workload with LLVM_PROFILE_FILE=/path/%m.profraw.
llvm-profdata merge -output=/path/merged.profdata /path/*.profraw
FLASHSIM_PGO_PROFILE=/path/to/merged.profdata ./build_embedded.sh
```

For the training build, the script configures QEMU's final linker with
`-fprofile-instr-generate` (`objc_link_args` on macOS, `c_link_args` on Linux)
so the instrumented model can write `.profraw` files. When the optimized build
follows, it removes the temporary linker flag. With `SKIP_QEMU_REBUILD=1`,
the caller remains responsible for configuring that link flag before training.

The profile must come from the same generated model and a representative
workload. The option applies `-fprofile-instr-use` to every model translation
unit; the wrapper and shard optimization levels remain unchanged.

For the 640x480 tile-binned Debian model, a profile collected from the complete
`pipe_desktop` proof reduced the same proof from 464.7 s to 363.1 s on an M4
Max (21.9% faster), with identical desktop pixels. The profile was collected
from an instrumented QEMU and is kept outside the source tree because it is
tied to the exact generated RTL and workload.

### Replaying real ARTI traffic

AXI writes retain eight-byte memory callbacks by default. Whole-beat callbacks
up to 64 bytes are available with `FLASHSIM_WRITE_CALLBACK_BYTES=64` (wrapper
compiler define `ARTI_MODEL_WRITE_CALLBACK_BYTES=64`), preserving byte strobes
and sticky burst errors. In a clean six-guest four-CU GLES experiment, 64-byte
callbacks were 1.2% slower, so they are not the default
([experiment data](docs/write-callback-experiment-2026-10-16.json)). Pass the matching
`--write-callback-bytes` value to the trace builder when overriding the limit.
Callback boundaries must match the trace; this option does not change RTL cycles.

`scripts/build_arti_trace.py MODEL OUTPUT` builds a recorder archive and a
standalone `OUTPUT/replay` executable, reusing the generated DUT objects. It
replaces only the wrapper in the output archive and leaves the input model
and QEMU staging directory untouched. Link the output archive into a separate
QEMU executable and run the normal guest proof with
`ARTI_MODEL_TRACE=/absolute/path/work.trace`. Then run:

```sh
OUTPUT/replay /absolute/path/work.trace
```

Replay checks the ordered MMIO/IRQ results, DMA request addresses, sizes,
transaction IDs, write strobes, and every DMA write byte. Recorded DMA reads
supply the guest memory inputs. Clock observations are recorded too: the
wrapper's wall-clock limits stop at the original tick even when a candidate
executes faster. Wrapper policy environment variables are restored from the
trace header. This permits comparisons of identical shader/texture/scanout
work without repeatedly booting Debian. It does not measure QEMU/TCG overhead;
accepted candidates still need the full guest pixel and scanout proof.

The tool prints JSON containing elapsed time, ticks, calls, and DMA counts.
Compare repeated, alternating baseline/candidate replays built from the same
RTL. The trace format is local native-endian data. Each API call is stored as
a block; if QEMU is killed while writing, replay uses complete preceding
blocks and reports `truncated_tail`. Keep the full guest proof and build hashes
alongside the trace. The builder writes input hashes to
`trace-build-manifest.json`. A corruption test verifies that modified DMA
output causes replay to fail.

#### Calibrating the MMIO idle grace

For a GpuHostSystemAxi model, capture a complete passing workload with a
generous reference grace. For example, export `ARTI_MODEL_IDLE_GRACE=512`
when recording. Match the original build flags on both links. Use the same
change tail throughout a sweep. The wrapper treats an environment value
of zero for that setting as the compiled default. Use `--change-tail 0`
on both builds if the measurement specifically calls for an AXI-only policy.

```sh
python3 scripts/build_arti_trace.py MODEL DIAG --profile-grace
python3 scripts/arti_grace.py DIAG/replay /absolute/path/work.trace
```

Only the standalone replay gets the observer. The recorder archive and live
wrapper keep their original sampling behavior. For each MMIO settle, the
observer tracks the largest idle count eligible for a stop strictly before
the last active tick, DMA callback or IRQ level change in that settle. The
maximum across the trace is the smallest grace that would have reached
those events **from each recorded starting state**. The wrapper stops
on a strict greater-than test. The tool proposes that value and its next
power of two when below the reference. The report separates quiet time
before the first active tick from gaps after activity has begun. A high
`before_active` value can identify a command with a long startup delay.
It abstains on a tick cap, wall
clock limits or lack of positive evidence. A short capture can hide later
events even when the trace format is intact.

Keep the reference as a control. Try the candidates via
`ARTI_MODEL_IDLE_GRACE` in fresh live guests with the same RTL, driver and
service settings. Check progress, outputs and wall time on additional
inputs. A shorter settle can change the next request and the device state
seen by software. A replay covers neither that feedback nor unseen device
events. The diagnostic runtime includes observation overhead.

For repeated measurements of a later phase, warm up once and fork identical
replay windows instead of paying the prefix cost for every sample:

```sh
ARTI_REPLAY_WINDOW_START=36545 ARTI_REPLAY_WINDOW_CALLS=6000 \
ARTI_REPLAY_WINDOW_REPEATS=7 ARTI_REPLAY_WINDOW_PREHEAT=256 \
OUTPUT/replay /absolute/path/work.trace
```

The start index is specific to the trace. Each child opens its own input file
and inherits the warmed model and AXI queues. Its first 256 calls are verified
but excluded from timing, avoiding copy-on-write startup costs. It then
verifies and measures the same 6000 calls. Output is one JSON record per child,
with tick/DMA deltas and the absolute `warmup_calls` index. Choose a window
that contains active simulation; idle IRQ polls can advance zero ticks.
This mode requires POSIX `fork`. Full-trace replay and the fresh guest proof
remain necessary for final qualification.

### Reproducible builds

The emitter used to be **non-deterministic**: two runs on identical input
produced C++ differing by ~64k lines, because set iteration over strings
follows `PYTHONHASHSEED` and that order reached the output through the signal
dict, the SSA-promotion caps, the deep-mux chunk budget, the invalidation
table indices and `eval_*` emission order. That guarantees a ccache miss on
every ARTI rebuild and makes a binary unreproducible from source. Fixed at the
sources (`IdSet` in `ir.py` iterates sorted; explicit `sorted()` at the cap and
index sites); `Gpu` and `GpuSystem` are now byte-identical across
`PYTHONHASHSEED=0/999/4242`. Cost of the fix: 0.994x geomean on unit benches,
with `GpuHostAxi` 0.949x because the promotion cap now breaks ties by name
instead of arbitrarily.

`hw.mlir` is cached in the *output directory* and freshness was judged by
source mtime alone, so compiling a second design into a directory that already
had a cache found every source older than the cache and silently reused the
wrong design. It is now keyed on the top module via a `hw.mlir.top` sidecar
(`compile.py:_mlir_matches`).


## Setup

```bash
# Verilator gold (already used as the functional oracle)
verilator --version

# Optional CIRCT toolchain, pinned to firtool-1.158.0
python3 -m flashsim setup-circt
python3 -m flashsim which-circt
```

Release tarballs go to `third_party/circt-release/` (gitignored). Override with
`FLASHSIM_CIRCT`.

## Experiment

```bash
python3 -m flashsim experiment
python3 -m flashsim experiment --frontend native   # skip CIRCT
# GPU_SIM=flashsim ../gpu/scripts/run_arti_gpu.sh  # QEMU embeds FlashSim instead of Verilator
```

The synthetic benches are included with FlashSim. GPU RTL belongs to the GPU
checkout and is supplied separately. For example, emit a draw FIFO and the
ARTI control top using OpenGPU (with its documented Java and CIRCT setup):

```bash
gpu_rtl=/tmp/opengpu-flashsim-rtl
cd /path/to/OpenGPU
sbt "runMain opengpu.elaboration.EmitPpaRtl draw-fifo $gpu_rtl/draw-fifo" \
    "runMain opengpu.elaboration.EmitGpuHostAxi $gpu_rtl/host-axi --width 16 --height 16"
cd /path/to/FlashSim
python3 -m flashsim experiment --frontend circt --gpu-rtl-dir "$gpu_rtl"
python3 -m flashsim qemu-smoke --rtl "$gpu_rtl/host-axi/GpuHostAxi.sv"
python3 -m flashsim arti-model "$gpu_rtl/host-axi/GpuHostAxi.sv" -o build/GpuHostAxi
python3 scripts/commit_profile.py DrawContextFifo --gpu-rtl-dir "$gpu_rtl"
```

The optional GPU directory can contain any subset of the slices listed below;
the experiment prints the number found. A specified directory with no
recognized tops is an error. Omit `--gpu-rtl-dir` to run only synthetic benches.
Each slice is expected in a subdirectory such as `draw-fifo/` or `host-axi/`,
with all generated SystemVerilog dependencies next to its top.

`experiment` uses CIRCT when `circt-verilog` is on `PATH` (or under
`third_party/circt-release/`). This generates circuits, compiles FlashSim and
Verilator, diffs 4096 cycles, then measures 1e6 cycles. The PASS gate is vs
1-thread Verilator (QEMU in-process eval is single-thread). The summary also
builds Verilator `--threads 8`. More threads is not always faster: on the
2026-10-27 run, `GpuSystem` at 8 threads was slower than one thread
(0.071 MHz versus 0.115 MHz).

Skip / activity benches:

- `gated_pipe` — expensive `assign` mix sampled only when valid
- `sticky_input` — mix always sampled, `din` rarely changes
- `busy_alu` — mix always live, `din` changes every cycle
- `counter` — tiny, always-active control

Structural benches (CIRCT frontend; they exercise memory, `icmp`, hierarchy,
and register arrays):

- `sync_fifo` — 8-deep sync FIFO, `seq.firmem`, multiple outputs
- `cmp_acc` — `comb.icmp` / conditional update
- `hier_pipe` — `hw.instance` flattened into the parent
- `mini_rf` — 16×32 register file (`hw.array` + `seq.firreg`)

Optional externally generated GPU slices (still compared to Verilator):

- `DrawContextFifo` — depth-4 draw-context queue, `clock`/`reset`, Decoupled ports
- `TriangleRasterizer` — 128×128 triangle setup/scan, 64-bit edges, widths up to 67 bits
- `WarpScheduler` — 4-warp round-robin issue/resume/finish
- `GpuCommandRouter` — host command/completion queues (491-bit packed descriptors)
- `BankedSharedMemory` — 4-lane 256-byte shared memory with atomics
- `GpuFrontend` — launch / fetch / decode pipe (open-loop IMEM)
- `InstructionCache` — 16-set 2-way fetch cache with MSHR, 8-byte lines
- `ScalarBackend` — integer execute pipe, RF, scoreboard (512-bit cache ports idle)
- `FrontendICache` — GpuFrontend fetch port wired to the 16×2 instruction cache
- `VectorBackend` — RVV execute pipe, vector RF, integer/FPU ALUs (memory/tex idle)
- `FpuBackend` — scalar FP32 issue / FMA / exact (memory idle)
- `FrontendScalar` — frontend fetch/decode wired to I$ and the scalar execute pipe
- `FrontendScalarFpu` — same closed loop plus the scalar FP32 FMA/exact pipe
- `Gpu` — one FlashSim-sized compute unit: kernel launch, GpuCore (scalar+vector+FPU+shared mem), 16×2 I$
- `GpuSystem` — command processor + one CU + shared L2 + idle DMA; DRAM refill at 64-byte lines
- `GpuHostAxi` — ARTI/QEMU control top: AXI4 slave + `m_irq`; one ID-register read, mem ports idle

`gated_pipe` and `sticky_input` must be ≥ 2× 1-thread Verilator. Other benches
must not be slower than 0.8× 1-thread. All must match Verilator at the dumped
ports.

Measured 2026-10-27 on an Apple M4 Max (14 cores), CIRCT `firtool-1.158.0`,
Verilator 5.050, Apple clang 16 `-O3`, 12 stages × 8 mix rounds, 1e6 cycles.
The GPU rows used the historical RTL snapshot formerly in this repository;
newly generated RTL may differ and must be measured again.
Ports match for 4096 cycles. Every bench passed the 1-thread gate.
`python3 -m flashsim experiment --stages 12 --rounds 8` prints the MHz behind
these ratios. On the small benches Verilator `--threads 8` is slower than one
thread, so that column is thread overhead there.

| bench | vs vlt 1T | vs vlt 8T | flash MHz | vlt 1T MHz |
|---|---:|---:|---:|---:|
| gated_pipe | **4.38×** | 374.06× | 57.979 | 13.225 |
| sticky_input | **5.71×** | 338.38× | 129.262 | 22.645 |
| busy_alu | **1.21×** | 61.17× | 17.679 | 14.665 |
| counter | **25.65×** | 38.29× | 790.331 | 30.808 |
| sync_fifo | **2.89×** | 63.13× | 80.112 | 27.715 |
| cmp_acc | **3.35×** | 6.42× | 103.623 | 30.895 |
| hier_pipe | **23.33×** | 43.56× | 711.280 | 30.483 |
| mini_rf | **7.66×** | 64.33× | 169.111 | 22.073 |
| DrawContextFifo | **0.91×** | 42.15× | 10.918 | 12.047 |
| TriangleRasterizer | **2.58×** | 291.13× | 35.518 | 13.750 |
| WarpScheduler | **2.34×** | 113.51× | 31.214 | 13.349 |
| GpuCommandRouter | **1.06×** | 55.23× | 6.296 | 5.954 |
| BankedSharedMemory | **1.12×** | 137.33× | 8.652 | 7.747 |
| GpuFrontend | **1.60×** | 64.25× | 12.529 | 7.816 |
| InstructionCache | **1.18×** | 194.10× | 13.781 | 11.712 |
| FrontendICache | **1.83×** | 83.85× | 6.876 | 3.749 |
| ScalarBackend | **3.41×** | 84.91× | 9.000 | 2.640 |
| VectorBackend | **80.26×** | 357.66× | 36.839 | 0.459 |
| FpuBackend | **29.74×** | 649.27× | 64.278 | 2.161 |
| FrontendScalar | **23.14×** | 1244.63× | 83.390 | 3.603 |
| FrontendScalarFpu | **48.96×** | 615.78× | 71.430 | 1.459 |
| Gpu | **363.89×** | 595.10× | 57.130 | 0.157 |
| GpuSystem | **89.67×** | 145.24× | 10.312 | 0.115 |
| GpuHostAxi | **56.61×** | 916.17× | 105.360 | 1.861 |

`DrawContextFifo` is the closest bench to the 0.8× gate. `GpuSystem` at 8
threads ran at 0.071 MHz. Absolute MHz depends on CU count, generated
configuration and active logic per tick. These low-activity system tests
benefit from skipping completed or idle engines. For desktop workloads, report
the current model's active rendering, idle and complete-trace rates separately,
together with elapsed time and tick counts. Measure backend speedups with the
same RTL and stimulus on both sides.

```bash
python3 -m flashsim compile build/benches/counter.v -o /tmp/counter.h
python3 -m flashsim compile "$gpu_rtl/draw-fifo/DrawContextFifo.sv" -o /tmp/fifo.h --frontend circt
```

Pure expression rewrites use an explicit iterative, identity-memoized visitor.
Hierarchy renaming shares one memo within each instance; constant folding and
other pure rewrites preserve shared operands. Constant folding reuses unchanged
immutable scalar, array and memory-expression nodes, retaining their sharing
with other expression roots. A no-op fold of a 41-node shared graph returns the
original graph. The ordinary `map_expr` visitor still visits every occurrence.
Signal queries traverse distinct nodes, while
use counts propagate exact path multiplicities (a shared operand used twice
still counts twice). Width queries retain their existing operand selection.

Recursive bit-slice attempts share a bounded result memo within one narrowing
pass. Its keys include the source, slice range, recursion fuel and visited IDs.
Publishing a shared wire invalidates contextual results; unresolved widths stay
retryable. The iterative width query retains support for deep expressions. A
41-node failed-slice diamond takes at most 81 recursive calls; the previous
implementation exceeds 4096 calls before completing the same query.

Within that pass, width queries also retain nested operand widths in the
bounded 8192-entry cache. Query-local results survive cache eviction during a
deep walk. Querying all 1000 overlapping prefixes reads their two input widths
once, rather than once per prefix; a 10000-level expression still needs no
recursive Python frames. Operand selection, unknown-width retries and
concatenation multiplicities match the original width rules. Cache ownership
ends with the pass, including when cyclic GC is disabled.

Three repetitions on the original 328653-signal `L2MshrTable` produced identical
complete optimized IR. Median narrowing time was 2.009 / 2.009 seconds and total
optimization was 16.408 / 16.572 seconds before/after this change. This establishes
no real-module speed or memory gain; it removes repeated-prefix work. Complete
host generation, C++ compilation and simulation throughput remain unqualified.
Reproduce with the same existing `hw.mlir` and Python, selecting each checkout:

```sh
python3 -B -m pytest -q flashsim/test_opt_slice_width_dag.py
PYTHONHASHSEED=73 python3 -B scripts/bench_narrow_pass.py "$OWNER_MLIR" \
  --module L2MshrTable --repeat 3 --flashsim "$FLASH_CHECKOUT"
```

Emitter promotion costs count expanded occurrences with an iterative identity
memo. A 41-node diamond still counts as `2**41 - 1` occurrences, using at most
80 operand reads; deep counts do not require recursive Python frames.
`FLASHSIM_PHASE_TIMINGS=1` also reports coarse emitter cache, dependency,
partition, wake-table, eager-body, text-join and constructor scopes. Observations contain scalar metadata
on stderr and preserve generated model bytes.

After joining the emitted C++, the emitter releases its original line buffer
before constructor rewriting. It preserves the trailing newlines without
copying the complete model to append one. In one fresh Python 3.14.7 process
per revision, a synthetic 150,000-register bank produced identical 78,107,626-byte
C++ output while peak traced Python allocations fell from 868 to 718 MiB
(17%). This measures text-emission allocations, not complete GPU generation
memory or simulator throughput. Compare a baseline checkout at
`669a36934dde2c738147365c7a7167651f096e71` with the current checkout using:

```bash
python3 -B scripts/bench_emit_buffers.py --flashsim "$BASELINE_CHECKOUT" --registers 150000
python3 -B scripts/bench_emit_buffers.py --flashsim "$PWD" --registers 150000
```

The benchmark writes no model files. Its digest is for immediate byte comparison;
keep only final results and reproduction commands after the comparison ends.

Explicit sharding consumes bounded C++ blocks. It releases the emitter's
original lines as it packs them, then releases each input block as the
constructor rewrite feeds the splitter. The constructor timing covers the
threshold check. The rewrite is included in the split timing.

On the assertion-enabled `BankedShaderPayloadStore` hierarchy from OpenGPU
`8a1919172`, one Python 3.14.7 pair took 9.24 and 8.00 seconds for C++ emission
and splitting. All 43,651,684 output bytes, including the header and every
shard, matched. The measurement covers this hierarchy's code generation.

```sh
PYTHONHASHSEED=73 FLASHSIM_COMMIT_PARTS=16 FLASHSIM_PHASE_TIMINGS=1 \
  python3 -B scripts/bench_narrow_pass.py "$OWNER_MLIR" \
  --module BankedShaderPayloadStore --hierarchy --preflatten-wires \
  --emit-cpp --shards 64 --repeat 1 --flashsim "$FLASH_CHECKOUT"
```

Use the same script and MLIR with `FLASH_CHECKOUT` set to baseline `fb2802c`
and the current checkout.

The C++ splitter reuses the parsed method signature when writing out-of-line
definitions. A 48.7 MB sample of 2,745 methods from the assertion-enabled
dual-CU OpenGPU `8a1919172` model took 0.352 seconds at `9ccf025` and
0.225 seconds with signature reuse. The medians use three fresh Python 3.14.7
processes per revision on ARM64 macOS. The reconstructed header and all 64
shards matched byte for byte. The timing covers splitting those methods.

Run this command in each FlashSim checkout against the same resharded model:

```sh
python3 -B - "$RESHARDED_DUT" <<'PY'
import hashlib
from pathlib import Path
import sys
from time import monotonic
from flashsim.emit import _split_dut_lines

directory = Path(sys.argv[1])
cls = 'GpuHostSystemAxiDut'
prefix = 'void ' + cls + '::'

def methods():
    yield f'struct {cls} {{\n'
    for name in ('dut_10.cpp', 'dut_12.cpp', 'dut_extra_49_0002.cpp'):
        with (directory / name).open() as stream:
            assert stream.readline() == '#include "dut.h"\n'
            for line in stream:
                if line.startswith(prefix):
                    yield '  void ' + line[len(prefix):]
                elif line != '\n':
                    yield '  ' + line
                else:
                    yield line
    yield '};\n'

started = monotonic()
header, shards = _split_dut_lines(cls, methods(), 64)
print(monotonic() - started)
print([hashlib.sha256(text.encode()).hexdigest()
       for _, text in [('dut.h', header), *shards]])
PY
```

Explicitly sharded emission packs each block of C++ lines as it is generated.
The default eager selector starts from one region containing all cached wires
and skips constructing reverse dependencies for that case. Region traversal
and final partition order are unchanged.

Two alternating pairs against `c5c40a9` on Python 3.14.7 measured 79.09 to
56.36 MiB of peak Python allocations while buffering 500,000 generated lines.
The packed 57,777,780 bytes matched. For 120,000 cached wires with 16 disjoint
dependency chains, peak Python allocations during eager planning fell from
33.36 to 11.62 MiB. Median CPU time with allocation tracing disabled fell
from 0.532 to 0.102 seconds. All 16 plans retained the same ordered wires.

To measure allocations, run the following code from each checkout with
`PYTHONHASHSEED=73 python3 -B -`. For CPU time, run separately with the
`tracemalloc` calls removed.

```python
import hashlib
import time
import tracemalloc
from flashsim import emit

def lines(count=500_000):
    for index in range(count):
        yield (f"    system_computeUnits_0_core_vectorCoalescer_memoryReturn_orderedPayloadWord{index}"
               f" = current_payload_word_{index};")

tracemalloc.start()
if hasattr(emit, "_CppBlocks"):
    output = emit._CppBlocks()
    output.extend(lines())
    blocks = output.finish()
else:
    blocks = emit._pack_cpp_blocks(list(lines()))
print(tracemalloc.get_traced_memory()[1] / 2**20)
tracemalloc.stop()
print(hashlib.sha256("".join(blocks).encode()).hexdigest())
del blocks

names = [f"system_computeUnits_0_core_vectorCoalescer_memoryReturn_t{i}" for i in range(120_000)]
cached = set(names)
edges = {name: [names[i - 16]] for i, name in enumerate(names) if i >= 16}
inputs = [frozenset((f"input_{i}",)) for i in range(16)]
leaves = {name: inputs[i % 16] for i, name in enumerate(names)}
tracemalloc.start()
started = time.process_time()
_, regions = emit._eager_regions(cached, edges, leaves)
print(time.process_time() - started, tracemalloc.get_traced_memory()[1] / 2**20)
tracemalloc.stop()
print(hashlib.sha256("".join(name + "\n" for region in regions for name in region).encode()).hexdigest())
```

The assertion-enabled OpenGPU `4d468f439` MLIR produced identical optimized IR
and C++ shards for `SharedL2Slice` and `GpuComputeUnitCore` in both checkouts.
Total emission time varied under concurrent host memory pressure. The 499
FlashSim tests selected below passed. Whole-host generation, native build time
and simulator throughput require separate measurements.

```sh
PYTHONHASHSEED=73 FLASHSIM_COMMIT_PARTS=16 FLASHSIM_PHASE_TIMINGS=1 \
  python3 -B scripts/bench_narrow_pass.py "$OWNER_MLIR" --module "$MODULE" \
  --hierarchy --preflatten-wires --emit-cpp --shards 64 --repeat 1 --flashsim "$FLASH_CHECKOUT"
python3 -B -m pytest flashsim -q -k 'not matches_verilator'
```

With explicit shards, `compile_file` also spills intermediate C++ to a
temporary file beside the requested header when its buffered text reaches
64 MiB. The file closes at the end of splitting. Disk use during this stage
can reach the size of the intermediate text. Two alternating pairs that
buffered and consumed 2,000,000 generated lines measured 224.22 to 65.42 MiB
of peak Python allocations. All 233,777,780 bytes matched. A 1 MiB threshold
forced the temporary-file path on the two real hierarchies above and produced
the same C++ shards.

To reproduce the buffer comparison, reuse `lines` from the example above and
run the following with the current emitter.

```python
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as work:
    for spill in (False, True, True, False):
        tracemalloc.start()
        with closing(emit._CppBlocks(Path(work) if spill else None)) as output:
            output.extend(lines(2_000_000))
            output.finish()
            digest = hashlib.sha256()
            for line in output.lines(consume=True):
                digest.update(line.encode())
            print(spill, tracemalloc.get_traced_memory()[1] / 2**20, digest.hexdigest())
        tracemalloc.stop()
```

SOP simplification follows dependencies reachable from candidate OR
assignments and reuses bounded width results. Constant folding updates the
optimizer's private assignment table in place. Final validation reuses the
dependencies gathered for signal selection. The emitter reuses small direct
dependency lists across inline sites and promotion rounds.

One fresh-process pair per hierarchy used the assertion-enabled OpenGPU
`8a1919172` MLIR and Python 3.14.7. The serialized optimized IR and every
generated C++ shard matched in both pairs.

| Hierarchy | SOP before → after | Cached-wire selection before → after | C++ generation before → after |
| --- | ---: | ---: | ---: |
| `GpuComputeUnitCore` | 0.63 → 0.29 s | 2.41 → 2.22 s | 9.76 → 9.54 s |
| `BankedShaderPayloadStore` | 0.27 → 0.13 s | 1.92 → 1.55 s | 7.85 → 7.53 s |

An isolated fold of 500,000 identifier bindings eliminated 22 MiB of transient
Python allocations for copying the binding table. Whole-host peak memory and
simulation throughput require separate measurements.

Used-bit analysis now seeds demands while walking statements. The LUT pass
replaces eligible values in the optimizer's private assignment map. Two
alternating pairs against `59155c1` removed 34.5 MiB and 22.0 MiB of temporary
Python allocations respectively. Each isolated measurement started
`tracemalloc` after creating the input. Call `_apply_used_bits` on 500,000
assignments to one 8-bit register from one 8-bit input and call `_apply_lut`
on 500,000 8-bit wire bindings to that input. Read
`tracemalloc.get_traced_memory()[1]` immediately after each pass.

On the `4d468f439` owner MLIR, optimized IR and emitted C++ for
`GpuComputeUnitCore` and `TexturePairPipeline_1` matched `59155c1` byte for byte.
Run the benchmark from each checkout with the same cached MLIR and module name.

```sh
PYTHONHASHSEED=73 python3 -B scripts/bench_narrow_pass.py "$OWNER_MLIR" \
  --module "$MODULE" --hierarchy --preflatten-wires --emit-cpp --repeat 1
```

Bit-slice narrowing counts uses of assigned values only up to two. Small
expressions use a direct walk and larger shared cones retain exact DAG
multiplicity for the remaining paths. The expression mapper builds a new
operand tuple only when a child changes.

Two alternating pairs of fresh Python 3.14.7 processes used the same
assertion-enabled dual-CU OpenGPU `8a1919172` MLIR and seed 73. The optimized
IR and every C++ shard matched before and after for both hierarchies.

| Hierarchy | Bit-slice narrowing | Total optimization |
| --- | ---: | ---: |
| `L2MshrTable` | 1.25 → 0.86 s | 11.06 → 8.95 s |
| `GpuComputeUnitCore` | 8.01 → 7.53 s | 20.63 → 18.43 s |

Peak aggregate memory varied across the pairs. Reproduce with each checkout
at baseline `270f623` and the current revision, using the same existing MLIR:

```sh
PYTHONHASHSEED=73 FLASHSIM_COMMIT_PARTS=16 python3 -B scripts/bench_narrow_pass.py \
  "$OWNER_MLIR" --module "$MODULE" --hierarchy --preflatten-wires \
  --emit-cpp --shards 64 --repeat 1 --flashsim "$FLASH_CHECKOUT"
```

Slice queries reuse their memo while the generated bindings are stable.
Concatenation offsets are computed as the parts are examined, and the
inline-size check bounds its worklist before adding children. Two alternating
pairs against `bae89bb` used the same assertion-enabled OpenGPU `8a1919172`
MLIR and Python 3.14.7. Each hierarchy's optimized IR and emitted C++ matched.

| Hierarchy | Bit-slice narrowing | Total optimization |
| --- | ---: | ---: |
| `TexturePairPipeline_1` | 3.43 → 3.05 s | 5.44 → 5.05 s |
| `GpuComputeUnitCore` | 7.54 → 6.81 s | 18.41 → 17.88 s |

Use the command above with the two hierarchy names and omit `--shards 64`
and `FLASHSIM_COMMIT_PARTS=16` to reproduce these measurements.

The emitter releases each mutable leaf list as it freezes the invalidation
pages. Leaves that use the same long list share its table index and extent.
Writing each numbered table releases its page sequence. Table numbering
follows sorted leaf names, and each table preserves page order and duplicates.

The complete dual-CU OpenGPU `8a1919172` model emitted 187,187,963
invalidation page entries. A second 64-bit reference for each entry occupies
1.39 GiB. In an allocation comparison using 1,519 of those real tables with
2,001,303 entries, the container peak went from 30.86 to 16.10 MiB. That
measurement covers the leaf and table containers. Complete-model generation
peak and simulator throughput require their own measurements.

On 6,842 real tables with 3,125,565 entries from the same model, releasing
table payloads during emission reduced peak traced Python allocations from
50.35 to 29.57 MiB. The table definitions and every commit reference matched.
This allocation measurement covers the table containers and their rendered
text. In a separate timing on the same inputs, freezing, writing and freeing
the tables and emitting their commit references took 0.269 and 0.222 CPU
seconds, using medians of three fresh processes per revision.

The complete C++ output and optimized IR of the
`GpuComputeUnitCore` and `BankedShaderPayloadStore` hierarchies also matched
the baseline `3db345b`. Use the `bench_narrow_pass.py` command above on both
checkouts with each hierarchy name.

Measure table emission on the same resharded model with Python 3.14.7. Pass
`keep` on the baseline checkout and `release` on the current checkout.

```sh
python3 -B - "$RESHARDED_DUT/dut_invalidation_part0000.cpp" release <<'PY'
from pathlib import Path
import re
import sys
import tracemalloc
from flashsim.emit import _freeze_invalidation_tables

pattern = re.compile(rb'extern const uint32_t _inv\d+\[\d+\] = \{([0-9, ]+)\};\n')
pending = {}
with Path(sys.argv[1]).open('rb') as stream:
    for line in stream:
        if (match := pattern.fullmatch(line)):
            pending[f'{len(pending):08}'] = list(map(int, match[1].split(b',')))
tracemalloc.start()
by_leaf, tables = _freeze_invalidation_tables(pending)
tracemalloc.reset_peak()
lines = []
if sys.argv[2] == 'keep':
    for pages, index in sorted(tables.items(), key=lambda item: item[1]):
        inner = ', '.join(str(page) for page in pages)
        lines.append(f'static const uint32_t _inv{index}[] = {{{inner}}};')
else:
    for index in range(len(tables)):
        inner = ', '.join(map(str, tables.popleft()))
        lines.append(f'static const uint32_t _inv{index}[] = {{{inner}}};')
print(tracemalloc.get_traced_memory()[1] / 1048576)
PY
python3 -B -m pytest flashsim/test_emit_wake.py -q
```

The commit-table transform locates literal prefixes before checking token and
line boundaries. It also parses the decimal fields once and checks quotes
without copying the commit body. On a 96 MiB prefix of the generated dual-CU
header with one added eligible table and call, three alternating pairs took
1.98 and 0.64 seconds median. Both returned the same rewritten C++ and helper.

Select `GpuComputeUnitCore` or `BankedShaderPayloadStore` as `MODULE` and run
the same command with baseline `39c920f` and the updated checkout.

```sh
PYTHONHASHSEED=73 FLASHSIM_COMMIT_PARTS=16 FLASHSIM_PHASE_TIMINGS=1 \
  python3 -B scripts/bench_narrow_pass.py "$OWNER_MLIR" \
  --module "$MODULE" --hierarchy --preflatten-wires --emit-cpp --shards 64 \
  --repeat 1 --flashsim "$FLASH_CHECKOUT"
```

The memoized expression visitor carries each node's children through its
postorder rewrite and calls the visitor directly for an isolated leaf.
On the assertion-enabled `L2MshrTable` hierarchy from OpenGPU `8a1919172`,
three alternating pairs reduced median optimization time from 13.806 s to
12.727 s (7.8%). Lowering, wire compaction, optimization and C++ emission took
30.274 s and 28.910 s (4.5%). The optimized IR and 9,910,802 bytes of generated
C++ matched in all six runs. These measurements cover the selected hierarchy.

Compare baseline `670b3a9` and the candidate in fresh processes using the same
CIRCT output. The command reports the optimization time and the IR digest.

```sh
PYTHONHASHSEED=73 python3 -B scripts/bench_narrow_pass.py "$OWNER_MLIR" \
  --module L2MshrTable --hierarchy --preflatten-wires --repeat 1 \
  --flashsim "$FLASH_CHECKOUT"
```

Bit-slice rewriting stops at the first data operand that cannot be narrowed.
The optimizer also compares expression sizes before collecting leaf sets for
the equal-or-larger case. Three alternating pairs against `af91081` used the
assertion-enabled 640×480 dual-CU OpenGPU `8a1919172` CIRCT output and
Python 3.14.7 on ARM64 macOS.

| Original hierarchy | Median optimization before | Median optimization after |
| --- | ---: | ---: |
| `BlendArithmeticVector` | 10.994 s | 5.876 s |
| `TexturePairPipeline_1` | 12.906 s | 6.708 s |
| `GpuComputeUnitCore` | 47.027 s | 29.524 s |

Each hierarchy produced the same optimized IR and generated C++ as its
baseline. The hierarchy renamer now retains discovered children through the
postorder walk and returns memoized roots directly. Three alternating pairs
on `SharedL2Slice` reduced median flattening from 3.784 s to 3.020 s. All 13
assertions and all generated C++ bytes matched. These measurements cover the
named stages and hierarchies. Full-host generation, native C++ compilation
and simulation throughput remain separate checks.

One fresh-process pair on the complete 640×480 dual-CU HW MLIR reduced Python
hierarchy flattening from 1,019.785 s to 820.285 s. Both runs used preflatten
wire compaction and produced 11,964,861 signals and 11,083,125 assignments.
Run `parse_hw_mlir` with `top="GpuHostSystemAxi"`, `preflatten_wires=True` and
`FLASHSIM_PHASE_TIMINGS=1` on the same HW MLIR to observe the flatten phase.
CIRCT import had already finished. Both runs reached the 12 GiB ceiling in the
subsequent Python optimizer with C++ emission still pending.

Select each checkout in alternating pairs with the same toolchain and MLIR:

```sh
PYTHONHASHSEED=73 python3 -B scripts/bench_narrow_pass.py "$OWNER_MLIR" \
  --module "$MODULE" --hierarchy --preflatten-wires --emit-cpp --repeat 1 \
  --flashsim "$FLASH_CHECKOUT"
PYTHONHASHSEED=73 python3 -B scripts/bench_hierarchy_rename.py "$OWNER_MLIR" \
  --module SharedL2Slice --repeat 1 --flashsim "$FLASH_CHECKOUT"
```

A 19-node shared sum stays at 19 nodes through renaming and folding, instead of
expanding into hundreds of thousands of nodes. This does not establish complete
GPU generation time or simulator throughput. Reproduce the graph regressions
with `python3 -m pytest flashsim/test_shared_expression_mapping.py -q`; use
`python3 -m pytest flashsim -q` for the complete suite with CIRCT, C++, Icarus and
Verilator available. Keep temporary test outputs outside tracked source.

Wire deduplication preserves shared expression graphs while counting expanded
occurrences, finding equal structures and rewriting aliases. It retains exact
node-count thresholds, smallest-name canonicalization, all expression fields,
observer and memory effects, and conservative deep-walk fallback. Alias rewrites
share a pass-local memo through the dedicated DAG mapper; ordinary `map_expr`
visitors retain their per-occurrence behavior. No GC policy change is required.

The default two-node threshold checks the root's immediate children. Higher
thresholds cap the shared occurrence counts at the threshold. The alias
rewrite starts after releasing the structural index. In a Python 3.14 arm64
run with 110,000 thirteen-operation wire chains, 220 duplicates, and their
output aliases, deduplication took 12.00 s before the change and 8.99 s
afterward. Peak RSS fell from 2.14 GiB to 0.97 GiB and the alias results
matched. The focused tests below also cover shared subexpressions, name
selection, and updates to memories and assertions.

Validation with Python 3.14.7 and CIRCT, C++, Icarus and Verilator available:
423 tests passed under each of the `normal` and `defer` compilation GC policies,
with no skips (193.80 and 202.51 seconds, respectively). Each complete run had
a 600-second/6144-MiB sampled aggregate process-tree ceiling, charging the larger
of resident memory and physical footprint per process on macOS, including
compressed memory. The 14 policy
cases include nested success/failure state restoration, byte-identical CIRCT
split/monolithic output and actual reset, pre-NBA and both-instance assertion
fault checks. Fourteen lifetime cases check immediate release of input maps and
names on completed, early-return and failed walks with cyclic collection
disabled and forced collection forbidden. Four text-buffer cases check release
before constructor rewriting with cyclic GC disabled, including memory-store
aliases, large-write helper closures and constructor exceptions. All four fail
on the baseline above. Reproduce with:

```bash
python3 -B -m pytest flashsim/test_opt_shared_dag.py flashsim/test_opt_deep_dedup.py -q
python3 -B -m pytest flashsim/test_opt_fold_shared_dag.py -q
python3 -B -m pytest flashsim/test_opt_slice_context.py flashsim/test_opt_generated_slices.py flashsim/test_shared_narrowing.py -q
python3 -B -m pytest flashsim/test_emit_node_counts.py flashsim/test_phase_timing.py -q
python3 -B -m pytest flashsim/test_emit_buffer_lifetime.py flashsim/test_emit_bulk_constructor.py -q
python3 -B -m pytest flashsim/test_gc_policy.py -q
python3 -B -m pytest flashsim/test_recursive_lifetime.py -q
python3 -B -m pytest flashsim/test_inline_graph_lifetime.py flashsim/test_opt_inline_worklist.py -q
FLASHSIM_GC_POLICY=normal python3 -B -m pytest flashsim -q
FLASHSIM_GC_POLICY=defer python3 -B -m pytest flashsim -q
```

These are compiler checks; complete GPU model qualification and simulation
throughput still require their own runs.

### Ordered nonblocking writes

Idle gating walks the clocked body with one set of earlier writes. Each
conditional arm rolls back its additions before the other arm starts. Later
statements still see every possible target of the original conditional, which
preserves the priority of writes that can cancel a pending update.

On ARM64 macOS with Python 3.14.7, one fresh-process pair with 32,000 distinct
conditional writes reduced the combined time for constant idle gating and
sticky writes from 19.60 s to 0.28 s. Both rewritten bodies matched exactly.
The full `StreamingTypedTileColorLanes` hierarchy from the asserted dual-CU
RTL matched in optimized IR and all 97,217,662 generated C++ bytes, including
126 assertions. Its optimizer time was 111.83 s and 110.99 s, respectively.
The synthetic timings isolate the two earlier-write passes.

Run the following from each FlashSim checkout to compare those passes.

```sh
PYTHONHASHSEED=73 python3 -B - <<'PY'
from hashlib import sha256
from time import perf_counter
from flashsim.ir import Const, Id, If, NbAssign, Signal
from flashsim.opt import _self_gate_const_holds, _wrap_sticky_nbas

sigs = {f"r{i}": Signal(f"r{i}", 8, "reg") for i in range(32000)}
body = [If(Id("enable"), [NbAssign(name, Const(0, 8))], []) for name in sigs]
for transform in (_self_gate_const_holds, _wrap_sticky_nbas):
    started = perf_counter()
    result = transform(body, sigs)
    print(transform.__name__, perf_counter() - started, sha256(repr(result).encode()).hexdigest())
PY
python3 -B -m pytest -q flashsim/test_pending_nba_priority.py
```
