"""Differential tests for state merging between a read response and clock service."""

import os
from pathlib import Path
import shlex
import subprocess


def test_split_matches_complete_reads(tmp_path):
    program = tmp_path / "split.cpp"
    program.write_text(r"""
#include "flashsim/polling_split.hpp"
#include <cassert>
#include <functional>
using namespace flashsim::polling;

int main() {
    const auto eq = std::equal_to<unsigned>{};
    const unsigned seed = 0;
    unsigned calls=0, finishes=0;
    auto head = [&](unsigned& s, std::size_t i, Role op) {
        ++calls;
        s = unsigned(op);
        return Read{true, i>=2};
    };
    auto tail = [&](unsigned&, std::size_t, Role) { ++finishes; return true; };
    auto r = certify_split(seed, 8, 5, true, head, tail, eq);
    assert(r.stop==Stop::independent_clocks && !calls && !finishes);
    r = certify_split(seed, 8, 5, false, head, tail, eq);
    assert(r.position(5)==7 && calls==30 && finishes==16);
    // Heads disagree. Suffixes can still bring them to the same state.
    auto keep = [](unsigned&, std::size_t i, Role) { return Read{true,i>=2}; };
    auto settle = [&](unsigned& s, std::size_t, Role op) {
        ++finishes;
        s=unsigned(op);
        return true;
    };
    finishes=0;
    r = certify_split(seed, 8, 5, false, keep, settle, eq);
    assert(r.position(5)==7 && finishes==30);
    for (auto fail_role : {Role::check,Role::heartbeat}) {
        for (unsigned fail_from : {0u,1u}) {
            auto bad_tail = [=](unsigned& s, std::size_t i, Role op) {
                if (i==2 && s==fail_from && op==fail_role) return false;
                s=unsigned(op);
                return true;
            };
            auto bad_head = [=](unsigned& s, std::size_t i, Role op) {
                return Read{!(i==2 && s==fail_from && op==fail_role),i>=2};
            };
            auto a=certify_split(seed,8,5,false,keep,bad_tail,eq);
            auto b=certify_split(seed,8,5,false,bad_head,settle,eq);
            assert(a.stop==Stop::environment && b.stop==a.stop && !a.position(0));
        }
    }
    auto pulse=[](auto&, auto i, auto) { return Read{true,i==1}; };
    assert(certify_split(seed,8,3,false,pulse,tail,eq).stop==Stop::nonsticky);
    // Enumerate all 3-state head/tail transition functions and ready masks.
    for (unsigned x=0;x<729;++x) {
        unsigned a[6],t=x;
        for(auto &v:a){v=t%3;t/=3;}
        for (unsigned y=0;y<729;++y) {
            unsigned b[6];t=y;
            for(auto &v:b){v=t%3;t/=3;}
            for(unsigned mask=0;mask<8;++mask) {
                auto first=[&](unsigned& s, std::size_t i, Role op) {
                    bool ready=i>=2 && ((mask>>s)&1);
                    s=a[2*s+unsigned(op)];
                    return Read{true,ready};
                };
                auto last=[&](unsigned& s, std::size_t, Role op) {
                    s=b[2*s+unsigned(op)];
                    return true;
                };
                auto full=[&](unsigned& s, std::size_t i, Role op) {
                    Read v=first(s,i,op);
                    v.consistent=last(s,i,op);
                    return v;
                };
                auto whole=certify(seed,6,3,false,full,eq);
                auto split=certify_split(seed,6,3,false,first,last,eq);
                assert(split.stop==whole.stop && split.first==whole.first &&
                       split.through==whole.through);
            }
        }
    }
}
""")
    exe = tmp_path / "split"
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++17",
            "-O2",
            "-I",
            Path(__file__).resolve().parents[1],
            program,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
