#include "scene/AliasTable.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace vcpt::scene {

Result<std::vector<shared::GpuAliasBin>> buildAliasTable(std::span<const float> weights) {
    if (weights.empty()) {
        return makeError("an alias table needs at least one weight");
    }
    double sum = 0.0;
    for (const float weight : weights) {
        if (!(weight >= 0.0F) || !std::isfinite(weight)) {
            return makeError("alias table weights must be finite and non-negative, got {}", weight);
        }
        sum += weight;
    }
    if (!(sum > 0.0)) {
        return makeError("alias table weights sum to zero");
    }

    const size_t n = weights.size();
    std::vector<shared::GpuAliasBin> bins(n);
    struct Outcome {
        double scaled; // p · n
        uint32_t index;
    };
    std::vector<Outcome> under;
    std::vector<Outcome> over;
    for (size_t i = 0; i < n; ++i) {
        const double p = weights[i] / sum;
        bins[i].pmf = static_cast<float>(p);
        const Outcome outcome{.scaled = p * static_cast<double>(n), .index = static_cast<uint32_t>(i)};
        (outcome.scaled < 1.0 ? under : over).push_back(outcome);
    }
    while (!under.empty() && !over.empty()) {
        const Outcome small = under.back();
        under.pop_back();
        const Outcome large = over.back();
        over.pop_back();
        bins[small.index].q = static_cast<float>(small.scaled);
        bins[small.index].alias = large.index;
        // The large outcome gives the small bin what it lacks, and goes back on a list with what's left.
        const Outcome rest{.scaled = small.scaled + large.scaled - 1.0, .index = large.index};
        (rest.scaled < 1.0 ? under : over).push_back(rest);
    }
    // Whatever remains is within rounding of 1: those bins keep their own outcome.
    for (const std::vector<Outcome>* list : {&under, &over}) {
        for (const Outcome& outcome : *list) {
            bins[outcome.index].q = 1.0F;
            bins[outcome.index].alias = outcome.index;
        }
    }
    return bins;
}

uint32_t sampleAliasTable(std::span<const shared::GpuAliasBin> bins, float u) {
    const auto n = static_cast<uint32_t>(bins.size());
    const float scaled = u * static_cast<float>(n);
    const uint32_t bin = std::min(static_cast<uint32_t>(scaled), n - 1);
    const float remainder = scaled - static_cast<float>(bin);
    return remainder < bins[bin].q ? bin : bins[bin].alias;
}

std::vector<double> aliasTableProbabilities(std::span<const shared::GpuAliasBin> bins) {
    const auto n = static_cast<double>(bins.size());
    std::vector<double> probabilities(bins.size(), 0.0);
    for (size_t i = 0; i < bins.size(); ++i) {
        probabilities[i] += bins[i].q / n;
        probabilities[bins[i].alias] += (1.0 - bins[i].q) / n;
    }
    return probabilities;
}

} // namespace vcpt::scene
