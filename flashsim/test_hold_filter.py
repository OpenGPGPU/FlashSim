"""Check rejection paths, generation barriers and register-bank filtering."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from flashsim import hold_filter as g


def method(i, clause="go"):
    w, b = divmod(i, 64)
    return f"""
  _h_need[{w}] &= ~(1ull << {b});
  _h_busy[{w}] &= ~(1ull << {b});
  if (_eg19 != _pg[42]) _eager19();
  if ({clause}) {{
    dst{i}__n = (src) & 0xff;
    if (dst{i}__n != dst{i}) {{ _note({i}); if (!_h_any[{w//64}]) ++_h_words; _h_busy[{w}] |= (1ull << {b}); _h_any[{w//64}] |= 1ull << {w%64}; _hb++; }}
  }}
"""


class Discovery(unittest.TestCase):
    def test_no_projection(self):
        for expr in ("(a & b | c)", "(a | b)", "(a & (fn() == 2u))", "(!changed__n)",
                     "(_nt & a)", "++a", "a++", "(a & (d = 0u))", "(a & b ? c : d)",
                     "dst", "(!dst)", "(!(!dst))", "(x && y)", "((a & b) || c)"):
            with self.subTest(expr=expr):
                self.assertIsNone(g.project(expr, "dst"))

    def test_projection(self):
        self.assertEqual(g.project("((!ok) & (dst != data))", "dst").kind, "disable")
        self.assertEqual(g.project("((ok & (dst != data)) & (!dst))", "dst").names, ("ok",))
        self.assertEqual(g.project("(go & (key == 32u))", "dst"), g.Atom("index", ("key",), 32))
        inv = "(!(alive & (!(response & (key == 84u)))))"
        self.assertEqual(g.project(inv, "dst"), g.Atom("invalidate", ("alive","response","key"), 84))

    def test_barriers(self):
        rows = [g.recognize(i, method(i)) for i in range(57, 70)]
        self.assertEqual(len(g.group_rules(rows)[0]), 13)
        self.assertFalse(g.group_rules(rows[:6] + rows[7:]))
        for x, y in [("_note(63);", "_note(63); extra();"), ("(src)", "(call())"),
                     ("_eg19", "_eg21"), ("(1ull << 63)", "(1ull << 6)"),
                     ("if (go)", "effect();\n  if (go)"), ("  }", "  } else { use(); }"),
                     ("dst63__n = ", "dst63__n = _nt + ")]:
            with self.subTest(x=x):
                self.assertIsNone(g.recognize(63, method(63).replace(x, y)))

    def test_sparse_table_bound(self):
        rows = [g.recognize(i, method(i, f"(k == {i*1024}u)")) for i in range(20)]
        self.assertEqual(g.emit(g.group_rules(rows)), "")

    @unittest.skipUnless(shutil.which("clang++"), "requires clang++")
    def test_lazy_order_and_invalidation(self):
        # A partial word with repeated addresses, shared and per-lane enables.
        a = g.Atom
        group = [g.Rule(64+j, (("19", "42"),),
                        (a("invalidate", ("alive", "valid", "key"), (j-6)//2),
                         a("enable", (f"en{j%8}",)))) for j in range(6,58)]
        flags = ", ".join("en"+str(i) for i in range(8))
        source = """
#include <cstdint>
#include <random>
struct Test {
    uint8_t alive, valid, key, """ + flags + """;
    uint32_t _eg19, _pg[43] = {};
    uint64_t _h_busy[2], _h_need[2];
    uint64_t run(uint64_t bits, unsigned w) {
""" + g.emit([group]) + """
        return bits;
    }
    bool check() {
        std::mt19937_64 rnd(3103);
        for (unsigned trial=0; trial<10000; ++trial) {
            alive=rnd(); valid=rnd(); key=rnd()%40;
            uint8_t en[8];
            for(auto &x:en) x=rnd()%3;
""" + "\n".join(f"en{i} = en[{i}];" for i in range(8)) + """
            _eg19 = trial%5 == 0;
            uint64_t mask = trial%7 == 0 ? ~0ull : ~63ull;
            uint64_t need = _h_need[1] = mask & rnd();
            uint64_t busy = _h_busy[1] = mask & rnd();
            uint64_t bits = busy|need;
            if (trial%11==0) { bits=need=_h_need[1]=1ull << (6+trial%52); busy=_h_busy[1]=0; }
            uint64_t ref = bits;
            if (!_eg19 && !(bits&63) && (bits&(bits-1))) {
                for (unsigned i=6;i<58;++i)
                    if (!( !(alive & !(valid & (key == (i-6)/2))) || en[i%8] )) ref &= ~(1ull<<i);
            }
            if (run(bits, 1)!=ref || _h_busy[1]!=(ref&busy) || _h_need[1]!=(ref&need)) return false;
        }
        return true;
    }
};
int main() { Test t{}; return !t.check(); }
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"mask"
            subprocess.run(["clang++", "-std=c++17", "-O1", "-x", "c++", "-", "-o", path],
                           input=source, text=True, check=True)
            subprocess.run([path], check=True)


COUNT = 300
EDGES = 16384


def bank():
    from flashsim.ir import Signal, Id, Const, BinOp, UnaryOp, If, NbAssign, Module, AlwaysFF
    from flashsim.emit import emit_cpp
    widths = dict(clock=1, flush=1, slot=10, word=8)
    signals = {n: Signal(n, w, "input") for n, w in widths.items()}
    body = []
    for i in range(COUNT):
        name = f"line{i:03}"
        signals[name] = Signal(name, 8, "reg")
        # Aliases and nonmonotone addresses, including gaps.
        address = 3 + 2*((i*7+11) % 277)
        hit = BinOp("==", Id("slot"), Const(address, 10))
        body.append(If(Id("flush"), [NbAssign(name, Const(0, 8))]))
        body.append(If(BinOp("&", UnaryOp("!", Id("flush")), hit), [NbAssign(name, Id("word"))]))
    return emit_cpp(Module("Bank", signals, [], AlwaysFF("clock", body), list(widths)))


def harness(raw, optimized):
    # Two distinct generated classes. Static initialization keeps padding
    # zero on this compiler for the additional complete-byte comparison.
    def wrap(ns, source):
        return "namespace "+ns+" {\n"+"\n".join(
            line for line in source.splitlines() if not line.startswith(("#include", "#pragma once"))
        )+"\n}\n"
    fields = ",".join(f"&a.line{i:03}" for i in range(COUNT))
    return ("""#include <cstdint>
#include <cstring>
#include <cstdio>
#include <random>
""" + wrap("ordinary", raw) + wrap("filtered", optimized) + """
static ordinary::BankDut a{};
static filtered::BankDut b{};
static_assert(sizeof(a) == sizeof(b));
int main() {
    uint8_t *cells[] = {""" + fields + """};
    uint8_t expected[300] = {};
    std::mt19937 rnd(79451);
    uint64_t dispatches = 0, selected = 0;
    for (unsigned k = 0; k < """ + str(EDGES) + """; ++k) {
        a.flush = b.flush = (k % 97 == 0 || k % 541 == 0);
        if (k % 4 || k < 1024) a.slot = b.slot = k < 1024 ? k : rnd() % 1024;
        if (k % 11) a.word = b.word = rnd();
        if (k % 31 == 0) { a._force_wake_all(); b._force_wake_all(); }
        a.tick();
        b.tick();
        for (unsigned i = 0; i < 300; ++i) {
            if (a.flush) expected[i] = 0;
            else if (a.slot == 3+2*((i*7+11)%277)) expected[i] = a.word;
            if (*cells[i] != expected[i]) return 1;
        }
        dispatches += a._hc;
        selected += b._hc;
        a._hc = b._hc = 0;
        if (memcmp(&a, &b, sizeof(a))) {
            fprintf(stderr, "state mismatch on edge %u\\n", k+1);
            return 2;
        }
    }
    printf("%llu %llu\\n", (unsigned long long)dispatches, (unsigned long long)selected);
    return selected >= dispatches;
}
""")


def test_generated_bank_matches_all_state_except_dispatch_count(tmp_path, monkeypatch):
    monkeypatch.delenv("FLASHSIM_FILTER_HOLDS", raising=False)
    raw = bank()
    monkeypatch.setenv("FLASHSIM_FILTER_HOLDS", "1")
    monkeypatch.setenv("FLASHSIM_HOLD_WORDS", "0,2")
    optimized = bank()
    assert "const uint64_t drop =" in optimized
    exe = tmp_path / "bank"
    subprocess.run(["c++", "-std=c++17", "-O1", "-x", "c++", "-", "-o", exe],
                   input=harness(raw, optimized), text=True, check=True)
    subprocess.run([exe], check=True)
