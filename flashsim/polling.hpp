#pragma once

#include <cstddef>
#include <limits>
#include <optional>

namespace flashsim::polling {

// A step consumes a complete read, including its clock service. "consistent"
// covers all observations used by the environment to supply future inputs.
// Only a check returns progress information to the driver.
enum class Role { check, heartbeat };
struct Read {
    bool consistent;
    bool ready;
};

enum class Stop {
    complete, independent_clocks, environment, history, nonsticky, horizon
};

struct Result {
    Stop stop;
    std::size_t through; // last fully checked read position, inclusive
    std::size_t first;   // first ready position, zero if not observed

    // Driver checks first, then inserts k heartbeats after each failed check.
    // A partial or rejected certificate must never yield a prediction.
    std::optional<std::size_t> position(std::size_t k) const {
        if (stop != Stop::complete || first == 0 || first > through)
            return std::nullopt;
        if (first == 1) return 1;
        if (k == std::numeric_limits<std::size_t>::max()) return std::nullopt;
        const auto stride = k + 1;
        const auto failed = 1 + (first - 2) / stride;
        if (failed > (through - 1) / stride) return std::nullopt;
        return 1 + failed * stride;
    }
};

// Finite replay only. Each read slot has a fixed input schedule independent
// of the driver's choice. Step must check that schedule on every transition.
// State copies must be independent and equal must imply identical future
// behavior given identical inputs. Include bridge state unless the validated
// replay schedule already fixes it. Side effects must stay in the copy.
template<class State, class Step, class Equal>
Result certify(const State& initial, std::size_t horizon, std::size_t max_k,
               bool independent_clocks, Step step, Equal equal) {
    if (independent_clocks) return {Stop::independent_clocks, 0, 0};
    State a = initial;
    State b = initial;
    bool two = false;
    std::size_t first = 0;
    for (std::size_t index = 0; index < horizon; ++index) {
        // Each prefix can end in at most two different states, one per
        // last address. For each current address check that both incoming
        // states have the same successor. This preserves the invariant.
        State other_a = a;
        State other_b = b;
        const Read ca = step(a, index, Role::check);
        const Read ha = step(other_a, index, Role::heartbeat);
        if (!ca.consistent || !ha.consistent)
            return {Stop::environment, index, first};
        if (two) {
            const Read cb = step(b, index, Role::check);
            const Read hb = step(other_b, index, Role::heartbeat);
            if (!cb.consistent || !hb.consistent)
                return {Stop::environment, index, first};
            if (ca.ready != cb.ready || !equal(a, b) || !equal(other_a, other_b))
                return {Stop::history, index, first};
        }
        const auto position = index + 1;
        if (ca.ready && !first) first = position;
        if (first && !ca.ready) return {Stop::nonsticky, index, first};
        // The next check is at most max_k slots after first.
        if (first && (first == 1 || position - first >= max_k))
            return {Stop::complete, position, first};
        two = !equal(a, other_a);
        if (two) b = other_a;
    }
    return {Stop::horizon, horizon, first};
}

} // namespace flashsim::polling
