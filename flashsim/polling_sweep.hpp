#pragma once

#include "polling.hpp"
#include <vector>

namespace flashsim::polling {

enum class Method { prefix, merge, automatic };

struct Sweep {
    Method used;
    std::vector<std::size_t> positions;
};

namespace detail {
// A potentially inaccurate latency hint may affect work or coverage. It
// never supplies a result. Use floating point only to compare costs so
// even very large horizons cannot cause an integer overflow.
inline Method choose(std::size_t horizon, std::size_t hint,
                     const std::vector<std::size_t>& gaps) {
    const auto last = gaps.back();
    if (hint <= 1 || hint > horizon || last > horizon - hint)
        return Method::prefix;
    const Result estimated{Stop::complete, horizon, hint};
    double prefix = 1.0 + last;
    for (auto k : gaps) {
        const auto pos = estimated.position(k);
        if (!pos) return Method::prefix;
        prefix += *pos - k - 1;
    }
    const double merged = 4.0 * (hint + last) - 2.0;
    return merged < prefix ? Method::merge : Method::prefix;
}
} // namespace detail

// Gaps are strictly increasing. Use the same fixed schedule and isolated
// deterministic state as certify(). A missing answer for any gap rejects
// the whole sweep. The prefix path only checks the requested histories.
template<class State, class Step, class Equal>
std::optional<Sweep> sweep(const State& initial, std::size_t horizon,
                           const std::vector<std::size_t>& gaps,
                           bool independent_clocks, Method method,
                           std::size_t latency_hint, Step step, Equal equal) {
    if (independent_clocks || !horizon || gaps.empty()) return std::nullopt;
    for (std::size_t i = 1; i < gaps.size(); ++i)
        if (gaps[i] <= gaps[i - 1]) return std::nullopt;
    if (method == Method::automatic)
        method = detail::choose(horizon, latency_hint, gaps);

    Sweep result{method, {}};
    result.positions.reserve(gaps.size());
    if (method == Method::merge) {
        const auto checked = certify(initial, horizon, gaps.back(), false, step, equal);
        for (const auto k : gaps) {
            const auto pos = checked.position(k);
            if (!pos) return std::nullopt;
            result.positions.push_back(*pos);
        }
        return result;
    }
    if (method != Method::prefix) return std::nullopt;

    State prefix = initial;
    const Read first = step(prefix, 0, Role::check);
    if (!first.consistent) return std::nullopt;
    if (first.ready) {
        result.positions.assign(gaps.size(), 1);
        return result;
    }
    if (gaps.back() >= horizon - 1) return std::nullopt;

    // The histories for two distinct gaps diverge at the second check
    // for the smaller gap. Visit each common prefix exactly once.
    std::size_t length = 1;
    for (const auto k : gaps) {
        while (length <= k) {
            if (!step(prefix, length, Role::heartbeat).consistent) return std::nullopt;
            ++length;
        }
        State branch = prefix;
        std::size_t remaining = 0;
        bool done = false;
        for (std::size_t i = length; i < horizon; ++i) {
            const auto role = remaining ? Role::heartbeat : Role::check;
            const Read r = step(branch, i, role);
            if (!r.consistent) return std::nullopt;
            if (role == Role::check && r.ready) {
                result.positions.push_back(i + 1);
                done = true;
                break;
            }
            remaining = remaining ? remaining - 1 : k;
        }
        if (!done) return std::nullopt;
    }
    return result;
}

} // namespace flashsim::polling
