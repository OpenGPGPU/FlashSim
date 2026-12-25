#pragma once

#include "polling.hpp"

namespace flashsim::polling {

// A read may finish its response long before the end of clock service.
// begin(state, index, role) -> Read checks through the response.
// finish(state, index, role) -> bool checks the remaining service.
// For a given index and role, equal states at the split must imply the
// same remaining inputs, effects, consistency and successor. This includes
// the bridge, memory and any cursor not fixed by the validated schedule.
// The isolated-copy and deterministic-step requirements of certify apply.
template<class State, class Begin, class Finish, class Equal>
Result certify_split(const State& initial, std::size_t horizon, std::size_t max_k,
                     bool independent_clocks, Begin begin, Finish finish, Equal equal) {
    if (independent_clocks) return {Stop::independent_clocks, 0, 0};
    State check = initial;
    State heartbeat = initial;
    std::size_t first = 0;
    bool two = false;
    for (std::size_t i = 0; i < horizon; ++i) {
        State other_check = check;
        State other_heartbeat = heartbeat;
        // Fork by next address. Compare predecessors only after issuing
        // the SAME operation. The U data must agree even on a merge.
        const Read a = begin(check, i, Role::check);
        const Read b = begin(other_check, i, Role::heartbeat);
        if (!a.consistent || !b.consistent) return {Stop::environment, i, first};
        bool same_ready = true;
        if (two) {
            const Read c = begin(heartbeat, i, Role::check);
            const Read d = begin(other_heartbeat, i, Role::heartbeat);
            if (!c.consistent || !d.consistent) return {Stop::environment, i, first};
            same_ready = a.ready == c.ready;
        }

        // A failed early comparison does not imply different successors.
        // Execute both suffixes in that case, then compare again.
        const bool retry_check = two && !equal(check, heartbeat);
        const bool retry_other = two && !equal(other_check, other_heartbeat);
        if (!finish(check, i, Role::check) ||
            !finish(other_check, i, Role::heartbeat) ||
            (retry_check && !finish(heartbeat, i, Role::check)) ||
            (retry_other && !finish(other_heartbeat, i, Role::heartbeat)))
            return {Stop::environment, i, first};
        if (!same_ready || (retry_check && !equal(check, heartbeat)) ||
            (retry_other && !equal(other_check, other_heartbeat)))
            return {Stop::history, i, first};

        const auto position = i + 1;
        if (a.ready && !first) first = position;
        if (first && !a.ready) return {Stop::nonsticky, i, first};
        if (first && (first == 1 || position - first >= max_k))
            return {Stop::complete, position, first};
        two = !equal(check, other_check);
        if (two) heartbeat = other_check;
    }
    return {Stop::horizon, horizon, first};
}

} // namespace flashsim::polling
