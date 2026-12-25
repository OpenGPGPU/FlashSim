"""Exercise the installed C++ polling interface without a generated DUT."""

from pathlib import Path
import os
import shlex
import subprocess


def test_polling(tmp_path):
    source = tmp_path / "check.cpp"
    source.write_text(r"""
#include "flashsim/polling.hpp"
#include <cassert>
#include <functional>
using namespace flashsim::polling;

int main() {
    const auto eq = std::equal_to<unsigned>{};
    const auto max = std::numeric_limits<std::size_t>::max();
    unsigned calls = 0;
    unsigned seed = 0;
    auto fixed = [&](unsigned& s, std::size_t i, Role op) {
        ++calls;
        s = op == Role::check ? 1 : 2;
        return Read{true, i >= 2 && op == Role::check};
    };
    auto r = certify(seed, 8, 5, true, fixed, eq);
    assert(r.stop == Stop::independent_clocks && !r.position(0) && !calls);
    r = certify(seed, 8, 5, false, fixed, eq);
    assert(seed == 0 && calls == 2 + 4 * 7);
    assert(r.stop == Stop::complete && r.first == 3 && r.through == 8);
    assert(r.position(0) == 3 && r.position(1) == 3 && r.position(5) == 7);
    assert(!r.position(7) && !r.position(max));
    r = certify(seed, 7, 5, false, fixed, eq);
    assert(r.stop == Stop::horizon && r.first == 3 && !r.position(0));
    assert(certify(seed, 0, 0, false, fixed, eq).stop == Stop::horizon);
    assert(certify(seed, 2, 0, false, fixed, eq).stop == Stop::horizon);
    assert(certify(seed, 3, 0, false, fixed, eq).position(0) == 3);
    r = certify(seed, 1, max, false, [](auto&, auto, auto) { return Read{true, true}; }, eq);
    assert(r.position(max) == 1);
    r = {Stop::complete, max, max};
    assert(r.position(0) == max && r.position(max - 2) == max && !r.position(max - 1));

    auto reject = [&](Stop expected, auto step) {
        auto bad = certify(seed, 8, 5, false, step, eq);
        assert(bad.stop == expected && !bad.position(0));
    };
    reject(Stop::nonsticky, [](auto&, auto i, auto) { return Read{true, i == 2}; });
    for (Role changed : {Role::check, Role::heartbeat}) {
        reject(Stop::environment, [=](auto& s, auto, auto op) {
            bool ok = s != 2 || op != changed;
            s = op == Role::check ? 1 : 2;
            return Read{ok, false};
        });
        reject(Stop::history, [=](auto& s, auto, auto op) {
            s = s == 2 && op == changed ? 3 : (op == Role::check ? 1 : 2);
            return Read{true, false};
        });
    }
    reject(Stop::history, [](auto& s, auto, auto op) {
        bool ready = s == 2;
        s = op == Role::check ? 1 : 2;
        return Read{true, ready};
    });

    // All three-state machines with two input symbols and a ready bit
    // per state gated by a two-slot latency. Enumerate *every* history
    // for accepted machines, including histories after a successful read.
    unsigned accepted = 0;
    for (unsigned table = 0; table < 729; ++table) {
        unsigned next[6], t = table;
        for (auto& x : next) { x = t % 3; t /= 3; }
        for (unsigned bits = 0; bits < 8; ++bits) {
            auto step = [&](unsigned& s, std::size_t i, Role op) {
                bool ready = i >= 2 && ((bits >> s) & 1);
                s = next[2*s + (op == Role::heartbeat)];
                return Read{true, ready};
            };
            r = certify(seed, 6, 3, false, step, eq);
            if (r.stop != Stop::complete) { assert(!r.position(0)); continue; }
            ++accepted;
            for (unsigned word = 0; word < (1u << r.through); ++word) {
                unsigned s = seed;
                for (unsigned j = 0; j < r.through; ++j) {
                    const bool check = (word >> j) & 1;
                    const Read v = step(s, j, check ? Role::check : Role::heartbeat);
                    if (check) assert(v.ready == (j + 1 >= r.first));
                }
            }
            for (unsigned k = 0; k < 4; ++k) {
                unsigned s = seed, pos = 0;
                for (unsigned j = 0; j < 6; ++j) {
                    const bool check = (j % (1+k)) == 0;
                    const Read v = step(s, j, check ? Role::check : Role::heartbeat);
                    if (check && v.ready) { pos = j + 1; break; }
                }
                assert(pos && r.position(k) == pos);
            }
        }
    }
    assert(accepted && accepted < 729*8);
}
""")
    exe = tmp_path / "check"
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++17",
            "-O2",
            "-I",
            Path(__file__).resolve().parents[1],
            source,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
