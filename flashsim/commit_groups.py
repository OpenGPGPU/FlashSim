"""Factor common page updates in a split DUT's single commit translation unit."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from flashsim.emit import _invalidation_blocks


def partition(tables: dict[str, list[int]], minimum: int, width: int):
    """Partition pages by identical membership in the selected large tables.

    Tables with repeated indices are left intact. Disregarding a small or
    unselected table is safe because it keeps all of its original increments.
    """
    if minimum < 1 or width < 1:
        raise ValueError("minimum and width must be positive")
    incidence = defaultdict(list)
    for name, ids in tables.items():
        if len(ids) >= minimum and len(set(ids)) == len(ids):
            for page in ids:
                incidence[page].append(name)
    classes = defaultdict(list)
    for page, names in incidence.items():
        if len(names) > 1:
            classes[tuple(names)].append(page)
    groups = []
    changes = defaultdict(list)
    for names, pages in classes.items():
        if len(pages) >= width:
            for name in names:
                changes[name].append(len(groups))
            groups.append(sorted(pages))
    return groups, dict(changes)


def _encode(ids):
    packed = _invalidation_blocks(ids)
    return packed if packed else ([0, 0, *ids], len(ids))


def _data(name, words):
    return f"static const uint16_t {name}[] = {{" + ", ".join(map(str, words)) + "};\n"


def _flush(cls, groups):
    name = cls + "_commit_add"
    text = f"""static void {name}(uint32_t *pg, const uint16_t *p, unsigned n, uint32_t delta) {{
  unsigned n8 = p[0], n4 = p[1];
  p += 2;
  for (unsigned i = 0; i < n8; ++i, ++p)
    for (unsigned j = 0; j < 8; ++j) pg[*p + j] += delta;
  for (unsigned i = 0; i < n4; ++i, ++p)
    for (unsigned j = 0; j < 4; ++j) pg[*p + j] += delta;
  for (unsigned i = 0; i < n; ++i) pg[p[i]] += delta;
}}
"""
    calls = []
    for i, pages in enumerate(groups):
        words, n = _encode(pages)
        text += _data(f"fs_pages{i}", words)
        calls.append(f"  if (fs_delta[{i}]) {name}(_pg, fs_pages{i}, {n}u, fs_delta[{i}]);\n")
    return text, "".join(calls)


def transform(header: str, body: str, minimum: int = 512, width: int = 64):
    """Return replacement C++ and counts. Require the generator's commit shape."""
    names = re.findall(r"^void (\w+)::_commit\(\) \{$", body, re.M)
    if len(names) != 1:
        raise ValueError("expected one generated commit method")
    (cls,) = names
    tag = cls + "_commit_part"
    bump = cls + "_commit_bump_blocks"
    decl = f"extern void {bump}(uint32_t *, const uint16_t *, unsigned);"
    sig = f"({cls} *d, unsigned k) {{\n  switch (k) {{"
    count = body.count(sig)
    marker = f"void {cls}::_commit() {{\n"
    fn = f"  using Fn = void (*)({cls} *, unsigned);\n"
    if (
        not count
        or body.count(decl) != 1
        or body.count(fn) != 1
        or body.count("](this, k);") != 1
        or not body.endswith("  }\n}\n")
        or any(
            token in source
            for source in (body, header)
            for token in ("fs_delta", "fs_pages", cls + "_commit_add")
        )
    ):
        raise ValueError("expected unpartitioned commit chunks with 16-bit blocks")
    page_count = re.findall(r"^  uint32_t _pg\[(\d+)\];$", header, re.M)
    if len(page_count) != 1:
        raise ValueError("expected a uint32_t page array")
    prefix, methods = body.split("static void " + tag + "0", 1)
    methods = "static void " + tag + "0" + methods
    chunks, footer = methods.split(marker)
    _validate(cls, chunks, footer, count)
    data = re.compile(r"^static const uint16_t (_inv\d+_blocks)\[\] = \{([0-9, ]+)\};\n", re.M)
    call = re.compile(r"\b" + re.escape(bump) + r"\(d->_pg, (_inv\d+_blocks), (\d+)u\);")
    lengths = {}
    for m in call.finditer(chunks):
        if lengths.setdefault(m[1], int(m[2])) != int(m[2]):
            raise ValueError("inconsistent table lengths")
    generic = f"extern void {cls}_commit_bump(uint32_t *, const uint16_t *, unsigned);"
    rest = data.sub("", prefix)
    if rest not in (f'#include "dut.h"\n{decl}\n{generic}\n\n', f'#include "dut.h"\n{decl}\n\n'):
        raise ValueError("unrecognized commit preamble")
    blocks = r"\b_inv\d+_blocks\b"
    if (
        re.search(blocks, header)
        or re.search(blocks, call.sub("", chunks))
        or re.search(r"^\s*#\s*define\s+(?:_pg|_inv\d+_blocks|fs_delta)\b", header, re.M)
    ):
        raise ValueError("unrecognized table use or shadow")
    tables = {}
    for m in data.finditer(prefix):
        name = m[1]
        if name not in lengths or name in tables:
            raise ValueError("unexpected table definition")
        words = list(map(int, m[2].split(", ")))
        if len(words) < 2 or len(words) != 2 + words[0] + words[1] + lengths[name]:
            raise ValueError("invalid block table")
        k = 2
        ids = []
        for n, size in ((words[0], 8), (words[1], 4)):
            for start in words[k : k + n]:
                ids.extend(range(start, start + size))
            k += n
        ids.extend(words[k:])
        if (
            not ids
            or max(words) > 65535
            or max(ids) >= min(int(page_count[0]), 65536)
            or _data(name, words) != m[0]
        ):
            raise ValueError("invalid page indices")
        tables[name] = ids
    if lengths.keys() != tables.keys():
        raise ValueError("missing table definition")
    groups, changes = partition(tables, minimum, width)
    if not changes or len(groups) > 64:
        raise ValueError("expected between one and 64 common groups")
    rest = {}
    for name, indices in changes.items():
        shared = {p for i in indices for p in groups[i]}
        rest[name] = _encode(sorted(set(tables[name]) - shared))

    def replace(m):
        name = m[1]
        if name not in changes:
            return m[0]
        actions = [f"++fs_delta[{i}];" for i in changes[name]]
        words, n = rest[name]
        if len(words) > 2:
            actions.append(f"{bump}(d->_pg, {name}, {n}u);")
        return "{ " + " ".join(actions) + " }"

    prefix = data.sub(lambda m: _data(m[1], rest[m[1]][0]) if m[1] in rest else m[0], prefix)
    chunks = call.sub(replace, chunks).replace(
        sig, sig.replace("unsigned k)", "unsigned k, uint32_t *fs_delta)")
    )
    extra, flush = _flush(cls, groups)
    footer = footer.replace(
        fn,
        f"  uint32_t fs_delta[{len(groups)}] = {{}};\n"
        + fn.replace("unsigned);", "unsigned, uint32_t *);"),
    )
    footer = footer.replace("](this, k);", "](this, k, fs_delta);")
    result = prefix + extra + chunks + marker + footer[:-2] + flush + "}\n"
    stats = dict(
        groups=len(groups),
        tables=len(changes),
        shared=sum(map(len, groups)),
        factored=sum(len(groups[i]) for indices in changes.values() for i in indices),
    )
    return result, stats


def _validate(cls, chunks, footer, count):
    # Only accept a write-only interval. No reads of generations can move
    # across the delayed increments. Keep all wake and register writes in order.
    tag = cls + "_commit_part"
    parts = "".join(f"    {tag}{i},\n" for i in range(count))
    expected = (
        "  _cc += _nw;\n  _bep++;\n"
        f"  using Fn = void (*)({cls} *, unsigned);\n"
        "  static const Fn parts[] = {\n" + parts + "  };\n  for (unsigned i = 0; i < _nw; i++) {\n"
        "    unsigned k = _wl[i];\n"
    )
    tail = r"    if \(k < \d+u\) parts\[k / [1-9]\d*u\]\(this, k\);\n  \}\n\}\n"
    if not footer.startswith(expected) or not re.fullmatch(tail, footer[len(expected) :]):
        raise ValueError("unrecognized commit loop")
    helper = re.escape(cls) + r"_commit_bump"
    # An increment used as an expression would read an intermediate value.
    direct = re.compile(r"^ +d->_pg\[\d+\]\+\+;$", re.M)
    page = re.compile(
        r"^ +(?:if \(d->_bst\[(\d+)\] != d->_bep\) \{ "
        r"d->_bst\[\1\] = d->_bep; )?"
        + helper
        + r"(?:_blocks)?\(d->_pg, _inv\d+(?:_blocks)?, \d+u\);"
        r"(?(1) d->_pg_gen\+\+; \}|)$",
        re.M,
    )
    clean = page.sub("", direct.sub("", chunks))
    if (
        "_pg" in clean.replace("d->_pg_gen++;", "")
        or any(token in chunks for token in ("#", '"', "'", "/*", "//", "\\", "(*", "->*"))
        or re.search(r"\b(?:return|goto|throw|asm|this|auto)\b", chunks)
    ):
        raise ValueError("unrecognized page use or control flow")
    # The generated free functions use d only to access fields. Reject
    # aliases, indirect calls, escapes, and unexpected calls between bumps.
    if re.search(r"\bd\b(?!->)", clean.replace(" *d, unsigned k)", "")):
        raise ValueError("escaping commit receiver")
    calls = Counter(re.findall(r"\b(\w+)\s*\(", clean))
    if any(calls.pop(f"{tag}{i}", 0) != 1 for i in range(count)):
        raise ValueError("unexpected commit helper")
    allowed = {"if", "switch", "fs_wake", "fs_wake_sparse", "memcpy", "memcmp", "sizeof"}
    if set(calls) - allowed or re.search(r"[\])]\s*\(", clean):
        raise ValueError("unrecognized commit call")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="immutable split model directory")
    parser.add_argument("output", type=Path, help="new replacement commit source")
    parser.add_argument("--minimum", type=int, default=512, help="minimum table size in page IDs")
    parser.add_argument("--width", type=int, default=64, help="minimum shared pages in a group")
    args = parser.parse_args()
    text, stats = transform(
        (args.root / "dut.h").read_text(),
        (args.root / "dut_commit_chunks.cpp").read_text(),
        args.minimum,
        args.width,
    )
    with args.output.open("x") as f:
        f.write(text)
    print(stats)


if __name__ == "__main__":
    main()
