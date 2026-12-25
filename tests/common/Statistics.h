#pragma once

// The statistics the BSDF and furnace tests decide with (the design notes, "Tests"): special functions,
// distribution functions and quantiles, the pooled chi-square goodness-of-fit test, and multiple-test corrections. All
// in double precision; the GPU produces samples, these judge them.

#include <cstdint>
#include <span>
#include <string>

namespace vcpt::test {

// ln Γ(x) for x > 0, thread safe (std::lgamma isn't, on POSIX).
double logGamma(double x);

// The regularized lower incomplete gamma function P(a, x) = γ(a, x) / Γ(a), and its complement Q = 1 - P computed
// without cancellation. a > 0, x >= 0.
double regularizedGammaP(double a, double x);
double regularizedGammaQ(double a, double x);

// The regularized incomplete beta function I_x(a, b). a, b > 0, x in [0, 1].
double regularizedBeta(double a, double b, double x);

// The chi-square distribution's upper tail: the probability of a statistic at least `statistic` with `dof` degrees
// of freedom.
double chiSquareSurvival(double statistic, double dof);

// The Student t distribution with `dof` degrees of freedom: its CDF, and its quantile for p in (0, 1).
double studentTCdf(double t, double dof);
double studentTQuantile(double p, double dof);

// The per-test significance level that keeps the chance of any false failure among `tests` independent tests at
// `level`: Šidák's 1 - (1 - level)^(1 / tests), and Bonferroni's level / tests (conservative for dependent tests).
double sidakLevel(double level, uint32_t tests);
double bonferroniLevel(double level, uint32_t tests);

// The plan's furnace bound (Testing › Furnace tests): the Student t quantile for a two-sided test at overall level
// `level` across `checks` checks, each estimated from `replicates` independent replicates. Multiply by the standard
// error of the replicates' mean.
double furnaceQuantile(double level, uint32_t checks, uint32_t replicates);

struct ChiSquareResult {
    bool rejected = false; // the null hypothesis (the histogram follows the expected frequencies) is rejected
    double statistic = 0.0;
    int32_t dof = 0;
    double pValue = 0.0;
    uint32_t pooledCells = 0; // cells merged because their expected count was below the minimum
    std::string message;      // why it was rejected, or a summary
};

// Pearson's chi-square goodness-of-fit test of a histogram against expected counts, cell by cell. Cells expecting
// fewer than `minExpected` samples are pooled, in increasing order of expectation, until the pool reaches it. A cell
// expecting nothing that received more than `zeroCellTolerance` of the samples rejects outright (float rounding can
// put a stray sample there). The test rejects when the p-value is below `level` or isn't finite.
// Source: the pooling and rejection rules of pbrt-v4 (src/pbrt/bsdfs_test.cpp, Chi2Test) and Mitsuba 3
// (python/chi2.py), after Jakob's original Mitsuba test.
ChiSquareResult chiSquareTest(std::span<const double> observed, std::span<const double> expected, double level,
                              double minExpected = 5.0, double zeroCellTolerance = 1e-5);

} // namespace vcpt::test
