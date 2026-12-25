#include "common/Statistics.h"

#include "core/Assert.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <numeric>
#include <vector>

namespace vcpt::test {

namespace {

constexpr int kMaxIterations = 1000;
constexpr double kEpsilon = 1e-15;
// Lentz's method replaces a zero denominator with this, so the continued fraction never divides by zero.
constexpr double kTiny = 1e-300;

// P(a, x) by its power series, for x < a + 1, where it converges fast.
// Source: Press, Teukolsky, Vetterling and Flannery, "Numerical Recipes", 3rd edition (2007), section 6.2, eq. 6.2.5.
double gammaSeries(double a, double x) {
    double term = 1.0 / a;
    double sum = term;
    for (int n = 1; n < kMaxIterations; ++n) {
        term *= x / (a + n);
        sum += term;
        if (std::abs(term) < std::abs(sum) * kEpsilon) {
            break;
        }
    }
    return sum * std::exp((-x) + (a * std::log(x)) - logGamma(a));
}

// Q(a, x) by its continued fraction (modified Lentz), for x >= a + 1.
// Source: Numerical Recipes, 3rd edition, section 6.2, eq. 6.2.7, and section 5.2 (Lentz's method).
double gammaContinuedFraction(double a, double x) {
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i < kMaxIterations; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = (an * d) + b;
        if (std::abs(d) < kTiny) {
            d = kTiny;
        }
        c = b + (an / c);
        if (std::abs(c) < kTiny) {
            c = kTiny;
        }
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1.0) < kEpsilon) {
            break;
        }
    }
    return std::exp((-x) + (a * std::log(x)) - logGamma(a)) * h;
}

// The continued fraction of I_x(a, b) (modified Lentz), which converges for x < (a + 1) / (a + b + 2).
// Source: Numerical Recipes, 3rd edition, section 6.4, eq. 6.4.5.
double betaContinuedFraction(double a, double b, double x) {
    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - (qab * x / qap);
    if (std::abs(d) < kTiny) {
        d = kTiny;
    }
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m < kMaxIterations; ++m) {
        const int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + (aa * d);
        if (std::abs(d) < kTiny) {
            d = kTiny;
        }
        c = 1.0 + (aa / c);
        if (std::abs(c) < kTiny) {
            c = kTiny;
        }
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + (aa * d);
        if (std::abs(d) < kTiny) {
            d = kTiny;
        }
        c = 1.0 + (aa / c);
        if (std::abs(c) < kTiny) {
            c = kTiny;
        }
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1.0) < kEpsilon) {
            break;
        }
    }
    return h;
}

} // namespace

// ln Γ(x) for x > 0 by the Lanczos approximation with g = 7 and nine coefficients (relative error near 1e-15), and the
// reflection formula below 1/2. Written out because std::lgamma isn't thread safe on POSIX (it sets signgam).
// Source: Lanczos, "A Precision Approximation of the Gamma Function", SIAM J. Numer. Anal. B 1 (1964); the
// coefficients are Godfrey's for g = 7, n = 9 (Numerical Recipes, 3rd edition, section 6.1, discusses the method).
double logGamma(double x) {
    VCPT_ASSERT(x > 0.0);
    constexpr std::array kCoefficients = {
        0.99999999999980993, 676.5203681218851,    -1259.1392167224028,   771.32342877765313,    -176.61502916214059,
        12.507343278686905,  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
    };
    if (x < 0.5) {
        // Γ(x) Γ(1 − x) = π / sin(πx), with sin(πx) > 0 for x in (0, 1/2).
        return std::log(std::numbers::pi / std::sin(std::numbers::pi * x)) - logGamma(1.0 - x);
    }
    const double z = x - 1.0;
    double sum = kCoefficients[0];
    for (size_t i = 1; i < kCoefficients.size(); ++i) {
        sum += kCoefficients[i] / (z + static_cast<double>(i));
    }
    const double t = z + 7.5;
    return (0.5 * std::log(2.0 * std::numbers::pi)) + ((z + 0.5) * std::log(t)) - t + std::log(sum);
}

double regularizedGammaP(double a, double x) {
    VCPT_ASSERT(a > 0.0 && x >= 0.0);
    if (x == 0.0) {
        return 0.0;
    }
    return x < a + 1.0 ? gammaSeries(a, x) : 1.0 - gammaContinuedFraction(a, x);
}

double regularizedGammaQ(double a, double x) {
    VCPT_ASSERT(a > 0.0 && x >= 0.0);
    if (x == 0.0) {
        return 1.0;
    }
    return x < a + 1.0 ? 1.0 - gammaSeries(a, x) : gammaContinuedFraction(a, x);
}

double regularizedBeta(double a, double b, double x) {
    VCPT_ASSERT(a > 0.0 && b > 0.0 && x >= 0.0 && x <= 1.0);
    if (x == 0.0 || x == 1.0) {
        return x;
    }
    // The prefactor x^a (1 - x)^b / (a B(a, b)), through logarithms.
    const double front =
        std::exp(logGamma(a + b) - logGamma(a) - logGamma(b) + (a * std::log(x)) + (b * std::log1p(-x)));
    // The continued fraction converges fast on one side of the mean; use the symmetry I_x(a, b) = 1 - I_(1-x)(b, a)
    // on the other.
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return front * betaContinuedFraction(a, b, x) / a;
    }
    return 1.0 - (front * betaContinuedFraction(b, a, 1.0 - x) / b);
}

double chiSquareSurvival(double statistic, double dof) {
    VCPT_ASSERT(dof > 0.0);
    return statistic <= 0.0 ? 1.0 : regularizedGammaQ(0.5 * dof, 0.5 * statistic);
}

// For t > 0, P(T > t) = I_(dof / (dof + t²))(dof / 2, 1 / 2) / 2.
// Source: Abramowitz and Stegun, "Handbook of Mathematical Functions" (1964), 26.7.1 with 26.5.27.
double studentTCdf(double t, double dof) {
    VCPT_ASSERT(dof > 0.0);
    const double tail = 0.5 * regularizedBeta(0.5 * dof, 0.5, dof / (dof + (t * t)));
    return t >= 0.0 ? 1.0 - tail : tail;
}

double studentTQuantile(double p, double dof) {
    VCPT_ASSERT(p > 0.0 && p < 1.0 && dof > 0.0);
    if (p < 0.5) {
        return -studentTQuantile(1.0 - p, dof);
    }
    // The CDF is monotonic: bracket the quantile, then bisect to double precision. Slow but exact enough, and only
    // called a few times per test.
    double low = 0.0;
    double high = 1.0;
    while (studentTCdf(high, dof) < p) {
        low = high;
        high *= 2.0;
    }
    for (int i = 0; i < 200 && high - low > 1e-14 * high; ++i) {
        const double middle = 0.5 * (low + high);
        (studentTCdf(middle, dof) < p ? low : high) = middle;
    }
    return 0.5 * (low + high);
}

double sidakLevel(double level, uint32_t tests) {
    VCPT_ASSERT(tests > 0);
    return -std::expm1(std::log1p(-level) / static_cast<double>(tests));
}

double bonferroniLevel(double level, uint32_t tests) {
    VCPT_ASSERT(tests > 0);
    return level / static_cast<double>(tests);
}

double furnaceQuantile(double level, uint32_t checks, uint32_t replicates) {
    VCPT_ASSERT(replicates > 1);
    return studentTQuantile(1.0 - (0.5 * bonferroniLevel(level, checks)), static_cast<double>(replicates - 1));
}

ChiSquareResult chiSquareTest(std::span<const double> observed, std::span<const double> expected, double level,
                              double minExpected, double zeroCellTolerance) {
    VCPT_ASSERT(observed.size() == expected.size());
    ChiSquareResult result;
    const double sampleCount = std::accumulate(observed.begin(), observed.end(), 0.0);

    std::vector<size_t> order(observed.size());
    std::ranges::iota(order, size_t{0});
    std::ranges::sort(order, [&](size_t a, size_t b) { return expected[a] < expected[b]; });

    double pooledObserved = 0.0;
    double pooledExpected = 0.0;
    for (const size_t cell : order) {
        if (!(observed[cell] >= 0.0) || !std::isfinite(observed[cell]) || !(expected[cell] >= 0.0)) {
            result.rejected = true;
            result.message = std::format("cell {} has an invalid count: observed {}, expected {}", cell, observed[cell],
                                         expected[cell]);
            return result;
        }
        if (expected[cell] == 0.0) {
            if (observed[cell] > sampleCount * zeroCellTolerance) {
                result.rejected = true;
                result.message =
                    std::format("cell {} expects no samples but received {} of {}", cell, observed[cell], sampleCount);
                return result;
            }
        } else if (expected[cell] < minExpected || (pooledExpected > 0.0 && pooledExpected < minExpected)) {
            pooledObserved += observed[cell];
            pooledExpected += expected[cell];
            ++result.pooledCells;
        } else {
            const double difference = observed[cell] - expected[cell];
            result.statistic += difference * difference / expected[cell];
            ++result.dof;
        }
    }
    if (pooledExpected > 0.0) {
        const double difference = pooledObserved - pooledExpected;
        result.statistic += difference * difference / pooledExpected;
        ++result.dof;
    }
    // Every expected count is known in advance, so only the total is a constraint.
    --result.dof;
    if (result.dof < 1) {
        result.rejected = true;
        result.message = std::format("too few degrees of freedom ({})", result.dof);
        return result;
    }
    result.pValue = chiSquareSurvival(result.statistic, result.dof);
    result.rejected = !(result.pValue >= level);
    result.message =
        std::format("chi-square {:.2f} with {} degrees of freedom, p = {:.4g} (level {:.3g}, {} cells pooled)",
                    result.statistic, result.dof, result.pValue, level, result.pooledCells);
    return result;
}

} // namespace vcpt::test
