"""Checks for exact, commit-local factoring of shared generation updates."""

from collections import Counter
import random
import subprocess

import pytest

from flashsim import commit_groups as cg, emit


def test_partition_random_incidence_and_duplicate_ids():
    rng = random.Random(29)
    for _ in range(30):
        arrays = {i: rng.sample(range(64), rng.randrange(4, 64)) for i in range(8)}
        arrays[0] = [1, 1, 2, 3, 4, 5]
        groups, changes = cg.partition(arrays, 5, 1)
        assert 0 not in changes
        used = [p for group in groups for p in group]
        assert len(set(used)) == len(used)
        expected, actual, delta = Counter(), Counter(), Counter()
        for _ in range(80):
            i = rng.randrange(len(arrays))
            expected.update(arrays[i])
            ids = Counter(arrays[i])
            for k in changes.get(i, ()):
                ids.subtract(groups[k])
                assert min(ids.values()) >= 0
                delta[k] += 1
            actual.update(ids)
        for k, n in delta.items():
            for j in groups[k]:
                actual[j] += n
        assert expected == actual
    with pytest.raises(ValueError, match="positive"):
        cg.partition({}, 0, 4)


def fixture(monkeypatch):
    monkeypatch.setattr(emit, "_COMMIT_CHUNK_MIN_CASES", 2)
    monkeypatch.setattr(emit, "_COMMIT_CHUNK_CASES", 2)
    ids = [
        list(range(36)) + [47],
        list(range(36)) + [52],
        list(range(12, 36)),
        list(range(24)) + [17, 17],
    ]
    header = "#include <cstdint>\n"
    for i, pages in enumerate(ids):
        header += cg._data(f"_inv{i}", pages)
    header += """struct CheckDut {
  uint32_t _pg[64];
  unsigned _wl[4], _nw, _cc, _bep, _pg_gen;
  unsigned r0, r1, r2, r3, r0__n, r1__n, r2__n, r3__n;
  void _commit();
};
"""
    body = """#include "dut.h"
extern void CheckDut_commit_bump(uint32_t *, const uint16_t *, unsigned);

void CheckDut::_commit() {
  _cc += _nw;
  _bep++;
  for (unsigned i = 0; i < _nw; i++) {
    switch (_wl[i]) {
"""
    for i, pages in enumerate(ids):
        body += f"""    case {i}u: {{
      if (r{i}__n != r{i}) {{
        CheckDut_commit_bump(_pg, _inv{i}, {len(pages)}u);
        _pg[0]++;
        _pg_gen++;
        r{i} = r{i}__n;
      }}
    }} break;
"""
    body += "    }\n  }\n}\n"
    chunks = emit._chunk_commit_switch("CheckDut", body)
    packed, helper = emit._outline_static_commit_blocks(header, "CheckDut", chunks, enabled=True)
    return header, packed, helper


def test_differential_all_subsets_wrap_and_instances(monkeypatch, tmp_path):
    header, body, helper = fixture(monkeypatch)
    new, stats = cg.transform(header, body, 16, 8)
    assert stats == dict(groups=2, tables=3, shared=36, factored=96)
    assert "++fs_delta" in new
    (tmp_path / "dut.h").write_text(header)
    (tmp_path / "chunks.cpp").write_text(new)
    (tmp_path / "blocks.cpp").write_text(helper)
    (tmp_path / "main.cpp").write_text(r"""
#include "dut.h"
#include <cassert>
struct Model {
  CheckDut d{};
  uint32_t expected[64]{};
  Model() {
    for (unsigned i=0; i<64; ++i) expected[i]=d._pg[i]=UINT32_MAX-i;
  }
  template<unsigned N> void add(const uint16_t (&p)[N]) {
    for (auto i:p) expected[i]++;
    expected[0]++;
  }
  void step(unsigned bits) {
    d._nw=0;
    if (bits&1) { d._wl[d._nw++]=0; ++d.r0__n; add(_inv0); }
    if (bits&4) { d._wl[d._nw++]=2; ++d.r2__n; add(_inv2); }
    if (bits&2) { d._wl[d._nw++]=1; ++d.r1__n; add(_inv1); }
    if (bits&8) { d._wl[d._nw++]=3; ++d.r3__n; add(_inv3); }
    d._commit();
    d._commit(); // stale work list and no changed registers
    for (int i=0; i<64; ++i) assert(d._pg[i]==expected[i]);
  }
};
int main() {
  Model a,b;
  for(unsigned t=0;t<256;t++) { a.step(t); b.step(~t); }
}
""")
    subprocess.run(
        ["c++", "-O2", "-std=c++17", "main.cpp", "blocks.cpp", "chunks.cpp", "-o", "check"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([tmp_path / "check"], check=True)


def test_reject_partial_shadow_escape_and_page_reads(monkeypatch):
    header, body, _ = fixture(monkeypatch)
    with pytest.raises(ValueError, match="groups"):
        cg.transform(header, body)
    for change in (
        "if (d->_pg[0]) break;",
        "probe(d);",
        "return;",
        "audit();",
        "uint16_t _inv1_blocks[8];",
        "d->_pg[1] = 0;",
        "goto done;",
        "d->r0 = d->_pg[0]++;",
    ):
        with pytest.raises(ValueError):
            cg.transform(header, body.replace("d->_pg[0]++;", change, 1), 16, 8)
    for changed in (
        body.replace("_inv0_blocks, 1u", "_inv0_blocks, 8u"),
        body.replace("](this, k);", "](this, k); return;"),
        body.replace("static void CheckDut_commit_part", "void CheckDut_commit_part"),
        body.replace("#include", "#define _pg other\n#include"),
    ):
        with pytest.raises(ValueError):
            cg.transform(header, changed, 16, 8)
