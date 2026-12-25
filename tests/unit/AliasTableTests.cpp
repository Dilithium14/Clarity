// The emitters' alias table (scene/AliasTable): exact probabilities, stratified sampling frequencies, and rejection
// of unusable weights.

#include "scene/AliasTable.h"

#include <doctest/doctest.h>

#include <cmath>
#include <limits>
#include <random>
#include <vector>

using namespace vcpt;

TEST_CASE("the alias table's outcomes have exactly the weights' probabilities") {
    std::mt19937 random(3);
    std::uniform_real_distribution<float> weight(0.0F, 10.0F);
    std::vector<float> weights;
    weights.reserve(257);
    for (int i = 0; i < 257; ++i) {
        weights.push_back(i % 7 == 0 ? 0.0F : (i % 11 == 0 ? 1000.0F * weight(random) : weight(random)));
    }
    const auto bins = scene::buildAliasTable(weights);
    REQUIRE(bins.has_value());
    double total = 0.0;
    for (const float w : weights) {
        total += w;
    }
    const std::vector<double> probabilities = scene::aliasTableProbabilities(*bins);
    double pmfSum = 0.0;
    for (size_t i = 0; i < weights.size(); ++i) {
        CAPTURE(i);
        CHECK((*bins)[i].pmf == doctest::Approx(weights[i] / total).epsilon(1e-6));
        CHECK(probabilities[i] == doctest::Approx(weights[i] / total).epsilon(1e-5));
        if (weights[i] == 0.0F) {
            CHECK(probabilities[i] < 1e-7); // an emitter that weighs nothing is (all but) never picked
        }
        pmfSum += (*bins)[i].pmf;
    }
    CHECK(pmfSum == doctest::Approx(1.0).epsilon(1e-6));
}

TEST_CASE("the alias table samples each outcome in proportion, for stratified u") {
    const std::vector<float> weights = {1.0F, 2.0F, 3.0F, 0.0F, 4.0F};
    const auto bins = scene::buildAliasTable(weights);
    REQUIRE(bins.has_value());
    constexpr int kSamples = 100000;
    std::vector<int> counts(weights.size(), 0);
    for (int k = 0; k < kSamples; ++k) {
        ++counts[scene::sampleAliasTable(*bins, (static_cast<float>(k) + 0.5F) / kSamples)];
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        CAPTURE(i);
        CHECK(static_cast<double>(counts[i]) / kSamples == doctest::Approx(weights[i] / 10.0).epsilon(1e-3));
    }
    CHECK(counts[3] == 0);
    // One weight: always that outcome.
    const auto single = scene::buildAliasTable(std::vector<float>{0.3F});
    REQUIRE(single.has_value());
    CHECK(scene::sampleAliasTable(*single, 0.0F) == 0);
    CHECK(scene::sampleAliasTable(*single, 0.999F) == 0);
}

TEST_CASE("the alias table rejects weights it can't sample") {
    CHECK_FALSE(scene::buildAliasTable(std::vector<float>{}).has_value());
    CHECK_FALSE(scene::buildAliasTable(std::vector<float>{0.0F, 0.0F}).has_value());
    CHECK_FALSE(scene::buildAliasTable(std::vector<float>{1.0F, -1.0F}).has_value());
    CHECK_FALSE(scene::buildAliasTable(std::vector<float>{1.0F, std::numeric_limits<float>::quiet_NaN()}).has_value());
    CHECK_FALSE(scene::buildAliasTable(std::vector<float>{1.0F, std::numeric_limits<float>::infinity()}).has_value());
}
