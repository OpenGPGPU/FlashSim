"""Exercise the installed C++ polling interface without a generated DUT."""

from pathlib import Path
import os
import shlex
import subprocess


def test_polling(tmp_path):
    source = tmp_path / "check.cpp"
    source.write_text(r"""
#include "flashsim/polling_sweep.hpp"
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

    calls = 0;
    const std::vector<std::size_t> short_list{0, 2, 5};
    auto result = sweep(seed, 8, short_list, false, Method::automatic, 3, fixed, eq);
    assert(result && result->used == Method::prefix && calls == 10);
    assert((result->positions == std::vector<std::size_t>{3, 4, 7}));
    // If the first check succeeds no second check is needed, even at SIZE_MAX.
    auto immediate = [](auto&, auto, auto) { return Read{true, true}; };
    result = sweep(seed, 1, {0, max}, false, Method::prefix, 0, immediate, eq);
    assert(result && (result->positions == std::vector<std::size_t>{1, 1}));
    calls = 0;
    for (auto m : {Method::prefix, Method::merge, Method::automatic}) {
        assert(!sweep(seed, 8, short_list, true, m, 3, fixed, eq));
        assert(!sweep(seed, 8, {}, false, m, 3, fixed, eq));
        assert(!sweep(seed, 8, {1, 1}, false, m, 3, fixed, eq));
        assert(!sweep(seed, 8, {2, 1}, false, m, 3, fixed, eq));
        assert(!sweep(seed, 0, {0}, false, m, 3, fixed, eq));
    }
    assert(!calls);
    assert(!sweep(seed, 8, {max}, false, Method::automatic, max, fixed, eq));
    assert(!sweep(seed, 6, short_list, false, Method::prefix, 3, fixed, eq));
    assert(!sweep(seed, 2, {0}, false, Method::prefix, 3, fixed, eq));
    for (unsigned bad = 0; bad < 7; ++bad) {
        auto mismatch = [&](unsigned& s, std::size_t i, Role op) {
            auto v = fixed(s, i, op);
            v.consistent = i != bad;
            return v;
        };
        assert(!sweep(seed, 8, short_list, false, Method::prefix, 3, mismatch, eq));
    }
    std::vector<std::size_t> many;
    for (unsigned k = 0; k < 32; ++k) many.push_back(k);
    auto slow = [](unsigned& s, std::size_t i, Role op) {
        s = op == Role::check;
        return Read{true, i >= 23};
    };
    // Deliberately wrong hints select either method. Neither changes the answer.
    auto merged = sweep(seed, 128, many, false, Method::automatic, 32, slow, eq);
    auto prefix = sweep(seed, 128, many, false, Method::automatic, 1, slow, eq);
    assert(merged && prefix && merged->used == Method::merge && prefix->used == Method::prefix);
    assert(merged->positions == prefix->positions && merged->positions.front() == 24);
    assert(merged->positions.back() == 33 && seed == 0);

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
            // Prefix sharing also works without the single-threshold property.
            std::vector<std::size_t> exact;
            for (unsigned k = 0; k < 4; ++k) {
                unsigned s = seed;
                for (unsigned j = 0; j < 6; ++j) {
                    const bool check = (j % (1+k)) == 0;
                    const Read v = step(s, j, check ? Role::check : Role::heartbeat);
                    if (check && v.ready) { exact.push_back(j+1); break; }
                }
            }
            auto only_prefix = sweep(seed, 6, {0,1,2,3}, false, Method::prefix, 0, step, eq);
            assert(only_prefix.has_value() == (exact.size() == 4));
            if (only_prefix) assert(only_prefix->positions == exact);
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
            assert(exact.size() == 4);
            for (unsigned k = 0; k < 4; ++k) assert(r.position(k) == exact[k]);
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
