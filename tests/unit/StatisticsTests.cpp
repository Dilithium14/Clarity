// The test statistics library against closed forms, tabulated quantiles and synthetic histograms.

#include "common/Statistics.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <vector>

using namespace vcpt::test;

TEST_CASE("the regularized incomplete gamma function matches its closed forms") {
    for (const double x : {0.0, 0.01, 0.5, 1.0, 2.0, 7.5, 30.0}) {
        CAPTURE(x);
        // P(1, x) = 1 - e^-x, P(1/2, x) = erf(sqrt(x)), P(2, x) = 1 - (1 + x) e^-x.
        CHECK(regularizedGammaP(1.0, x) == doctest::Approx(-std::expm1(-x)).epsilon(1e-12));
        CHECK(regularizedGammaP(0.5, x) == doctest::Approx(std::erf(std::sqrt(x))).epsilon(1e-12));
        CHECK(regularizedGammaP(2.0, x) == doctest::Approx(1.0 - ((1.0 + x) * std::exp(-x))).epsilon(1e-12));
        CHECK(regularizedGammaP(3.5, x) + regularizedGammaQ(3.5, x) == doctest::Approx(1.0).epsilon(1e-14));
    }
    // Far in the tail, Q keeps its relative precision where 1 - P would round to zero.
    CHECK(regularizedGammaQ(1.0, 50.0) == doctest::Approx(std::exp(-50.0)).epsilon(1e-10));
}

TEST_CASE("the log-gamma function matches factorials and the half-integer value") {
    // Γ(n) = (n - 1)!, Γ(1/2) = √π, and large arguments against Stirling's series to three terms.
    double factorial = 1.0;
    for (int n = 1; n < 30; ++n) {
        CHECK(logGamma(static_cast<double>(n)) == doctest::Approx(std::log(factorial)).epsilon(1e-13));
        factorial *= n;
    }
    CHECK(logGamma(0.5) == doctest::Approx(0.5 * std::log(std::numbers::pi)).epsilon(1e-14));
    CHECK(logGamma(1.5) == doctest::Approx(std::log(0.5 * std::sqrt(std::numbers::pi))).epsilon(1e-13));
    CHECK(logGamma(0.1) == doctest::Approx(2.252712651734206).epsilon(1e-13));
    const double x = 600.0;
    const double stirling = ((x - 0.5) * std::log(x)) - x + (0.5 * std::log(2.0 * std::numbers::pi)) +
                            (1.0 / (12.0 * x)) - (1.0 / (360.0 * x * x * x));
    CHECK(logGamma(x) == doctest::Approx(stirling).epsilon(1e-14));
}

TEST_CASE("the chi-square upper tail matches tabulated 5% critical values") {
    // Critical values of the chi-square distribution at the 5% level, for 1, 10 and 100 degrees of freedom.
    CHECK(chiSquareSurvival(3.841458820694124, 1.0) == doctest::Approx(0.05).epsilon(1e-9));
    CHECK(chiSquareSurvival(18.307038053275146, 10.0) == doctest::Approx(0.05).epsilon(1e-9));
    CHECK(chiSquareSurvival(124.34211340400407, 100.0) == doctest::Approx(0.05).epsilon(1e-9));
    CHECK(chiSquareSurvival(0.0, 4.0) == 1.0);
}

TEST_CASE("the regularized incomplete beta function matches its closed forms") {
    for (const double x : {0.0, 0.1, 0.37, 0.5, 0.9, 1.0}) {
        CAPTURE(x);
        CHECK(regularizedBeta(1.0, 1.0, x) == doctest::Approx(x).epsilon(1e-13));
        CHECK(regularizedBeta(3.0, 1.0, x) == doctest::Approx(x * x * x).epsilon(1e-13));
        CHECK(regularizedBeta(1.0, 4.0, x) == doctest::Approx(1.0 - std::pow(1.0 - x, 4.0)).epsilon(1e-13));
        // The symmetry the implementation switches on.
        CHECK(regularizedBeta(2.5, 7.0, x) + regularizedBeta(7.0, 2.5, 1.0 - x) == doctest::Approx(1.0).epsilon(1e-13));
    }
    for (const double a : {0.5, 2.0, 15.5, 300.0}) {
        CHECK(regularizedBeta(a, a, 0.5) == doctest::Approx(0.5).epsilon(1e-12));
    }
}

TEST_CASE("Student t quantiles match tabulated values") {
    // Two-sided 5% and 1% critical values; with one degree of freedom it's the Cauchy distribution, tan(pi (p - 1/2)).
    CHECK(studentTQuantile(0.975, 1.0) == doctest::Approx(std::tan(std::numbers::pi * 0.475)).epsilon(1e-10));
    CHECK(studentTQuantile(0.975, 31.0) == doctest::Approx(2.0395134463964077).epsilon(1e-10));
    CHECK(studentTQuantile(0.995, 10.0) == doctest::Approx(3.169272672616951).epsilon(1e-10));
    CHECK(studentTQuantile(0.025, 31.0) == doctest::Approx(-2.0395134463964077).epsilon(1e-10));
    // Many degrees of freedom approach the normal distribution's 1.959964.
    CHECK(studentTQuantile(0.975, 1e7) == doctest::Approx(1.959963984540054).epsilon(1e-6));
    for (const double p : {0.6, 0.9, 0.999, 1.0 - 1e-7}) {
        CHECK(studentTCdf(studentTQuantile(p, 31.0), 31.0) == doctest::Approx(p).epsilon(1e-12));
    }
}

TEST_CASE("the furnace bound for a few hundred checks is the plan's 5.5 to 5.7 standard errors") {
    // Plan, Testing › Furnace tests: K = 32 replicates, 0.1% chance of any false failure per run.
    const double bound = furnaceQuantile(1e-3, 300, 32);
    CHECK(bound > 5.5);
    CHECK(bound < 5.7);
    CHECK(furnaceQuantile(1e-3, 600, 32) > bound);
}

TEST_CASE("multiple-test corrections") {
    CHECK(sidakLevel(0.01, 1) == doctest::Approx(0.01).epsilon(1e-14));
    // Šidák: the chance that none of n tests fails is exactly 1 - level.
    CHECK(std::pow(1.0 - sidakLevel(0.01, 50), 50.0) == doctest::Approx(0.99).epsilon(1e-12));
    CHECK(bonferroniLevel(0.01, 50) == doctest::Approx(0.0002).epsilon(1e-14));
    CHECK(bonferroniLevel(0.01, 50) < sidakLevel(0.01, 50));
}

namespace {

// A histogram of `samples` draws from the discrete distribution `probabilities`, with a fixed seed.
std::vector<double> drawHistogram(const std::vector<double>& probabilities, uint32_t samples, uint64_t seed) {
    std::mt19937_64 random(seed);
    std::discrete_distribution<size_t> distribution(probabilities.begin(), probabilities.end());
    std::vector<double> histogram(probabilities.size(), 0.0);
    for (uint32_t i = 0; i < samples; ++i) {
        histogram[distribution(random)] += 1.0;
    }
    return histogram;
}

} // namespace

TEST_CASE("the chi-square test accepts a matching histogram and rejects a mismatched one") {
    // A skewed distribution with a long thin tail, so pooling has work to do.
    std::vector<double> probabilities;
    probabilities.reserve(200);
    for (int i = 0; i < 200; ++i) {
        probabilities.push_back(std::exp(-0.05 * i));
    }
    double total = 0.0;
    for (const double p : probabilities) {
        total += p;
    }
    constexpr uint32_t kSamples = 100000;
    std::vector<double> expected;
    expected.reserve(probabilities.size());
    for (const double p : probabilities) {
        expected.push_back(p / total * kSamples);
    }

    const ChiSquareResult accepted = chiSquareTest(drawHistogram(probabilities, kSamples, 1), expected, 0.01);
    INFO(accepted.message);
    CHECK_FALSE(accepted.rejected);
    CHECK(accepted.pooledCells > 0);
    CHECK(accepted.dof > 50);

    // A 10% excess over the first 20 cells (after renormalizing, about +4% there and -6% elsewhere), against the same
    // expectation: about 200 more chi-square than its 138 degrees of freedom, rejected.
    std::vector<double> skewed = probabilities;
    for (size_t i = 0; i < 20; ++i) {
        skewed[i] *= 1.1;
    }
    const ChiSquareResult rejected = chiSquareTest(drawHistogram(skewed, kSamples, 2), expected, 0.01);
    INFO(rejected.message);
    CHECK(rejected.rejected);
    CHECK(rejected.pValue < 1e-4);
}

TEST_CASE("the chi-square test rejects samples where none are expected, beyond the tolerance") {
    std::vector<double> expected(20, 500.0);
    expected[7] = 0.0;
    std::vector<double> observed = expected;
    observed[7] = 3.0; // 3 of 9,503 samples: more than 1e-5 of them
    observed[0] -= 3.0;
    const ChiSquareResult result = chiSquareTest(observed, expected, 0.01);
    CHECK(result.rejected);
    CHECK(result.message.find("expects no samples") != std::string::npos);
    // With a looser tolerance, the stray samples are ignored.
    CHECK_FALSE(chiSquareTest(observed, expected, 0.01, 5.0, 1e-3).rejected);
}
