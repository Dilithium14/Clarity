#include "common/BsdfReference.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace vcpt::test::reference {

namespace {

double sinSquared(const Direction& w) {
    return (w.x * w.x) + (w.y * w.y);
}

double tanSquared(const Direction& w) {
    return sinSquared(w) / (w.z * w.z);
}

double simpsonStep(const std::function<double(double)>& f, double a, double b, double fa, double fm, double fb,
                   double whole, double epsilon, int depth) {
    const double m = 0.5 * (a + b);
    const double lm = 0.5 * (a + m);
    const double rm = 0.5 * (m + b);
    const double flm = f(lm);
    const double frm = f(rm);
    const double left = (m - a) / 6.0 * (fa + (4.0 * flm) + fm);
    const double right = (b - m) / 6.0 * (fm + (4.0 * frm) + fb);
    const double delta = left + right - whole;
    if (depth <= 0 || std::abs(delta) <= 15.0 * epsilon) {
        return left + right + (delta / 15.0);
    }
    return simpsonStep(f, a, m, fa, flm, fm, left, 0.5 * epsilon, depth - 1) +
           simpsonStep(f, m, b, fm, frm, fb, right, 0.5 * epsilon, depth - 1);
}

} // namespace

double ggxD(const Direction& m, double alpha) {
    if (m.z <= 0.0) {
        return 0.0;
    }
    const double cos2 = m.z * m.z;
    const double e = tanSquared(m) / (alpha * alpha);
    return 1.0 / (std::numbers::pi * alpha * alpha * cos2 * cos2 * (1.0 + e) * (1.0 + e));
}

double ggxLambda(const Direction& w, double alpha) {
    return 0.5 * (std::sqrt(1.0 + (alpha * alpha * tanSquared(w))) - 1.0);
}

double ggxG1(const Direction& w, double alpha) {
    return 1.0 / (1.0 + ggxLambda(w, alpha));
}

double ggxG2(const Direction& wo, const Direction& wi, double alpha) {
    return 1.0 / (1.0 + ggxLambda(wo, alpha) + ggxLambda(wi, alpha));
}

double fresnelDielectric(double cosThetaI, double eta) {
    cosThetaI = std::clamp(cosThetaI, -1.0, 1.0);
    if (cosThetaI < 0.0) {
        eta = 1.0 / eta;
        cosThetaI = -cosThetaI;
    }
    const double sin2ThetaT = (1.0 - (cosThetaI * cosThetaI)) / (eta * eta);
    if (sin2ThetaT >= 1.0) {
        return 1.0;
    }
    const double cosThetaT = std::sqrt(1.0 - sin2ThetaT);
    const double parallel = ((eta * cosThetaI) - cosThetaT) / ((eta * cosThetaI) + cosThetaT);
    const double perpendicular = (cosThetaI - (eta * cosThetaT)) / (cosThetaI + (eta * cosThetaT));
    return 0.5 * ((parallel * parallel) + (perpendicular * perpendicular));
}

double roughDielectric(const Direction& wi, const Direction& wo, double alpha, double eta) {
    if (wi.z == 0.0 || wo.z == 0.0) {
        return 0.0;
    }
    const bool reflection = wi.z * wo.z > 0.0;
    const double etaI = wi.z > 0.0 ? 1.0 : eta;
    const double etaO = wo.z > 0.0 ? 1.0 : eta;
    Direction h = reflection ? Direction{.x = wi.x + wo.x, .y = wi.y + wo.y, .z = wi.z + wo.z}
                             : Direction{.x = -((etaI * wi.x) + (etaO * wo.x)),
                                         .y = -((etaI * wi.y) + (etaO * wo.y)),
                                         .z = -((etaI * wi.z) + (etaO * wo.z))};
    const double length = std::sqrt((h.x * h.x) + (h.y * h.y) + (h.z * h.z));
    if (length == 0.0) {
        return 0.0;
    }
    const double sign = h.z < 0.0 ? -1.0 : 1.0;
    h = {.x = sign * h.x / length, .y = sign * h.y / length, .z = sign * h.z / length};
    const double iDotH = (wi.x * h.x) + (wi.y * h.y) + (wi.z * h.z);
    const double oDotH = (wo.x * h.x) + (wo.y * h.y) + (wo.z * h.z);
    if (iDotH * wi.z <= 0.0 || oDotH * wo.z <= 0.0) {
        return 0.0;
    }
    // Fresnel at the microfacet, from wo's side: the IOR across it is the far side's over wo's.
    const double fresnel = fresnelDielectric(oDotH * (wo.z > 0.0 ? 1.0 : -1.0), wo.z > 0.0 ? eta : 1.0 / eta);
    const double dg = ggxD(h, alpha) * ggxG2(wo, wi, alpha);
    if (reflection) {
        return dg * fresnel / std::abs(4.0 * wi.z * wo.z);
    }
    const double denominator = (etaI * iDotH) + (etaO * oDotH);
    return std::abs(iDotH * oDotH) * etaO * etaO * (1.0 - fresnel) * dg /
           (std::abs(wi.z * wo.z) * denominator * denominator);
}

double fresnelSchlick(double f0, double mu) {
    return f0 + ((1.0 - f0) * std::pow(1.0 - mu, 5.0));
}

namespace {

constexpr double kF82Mu = 1.0 / 7.0;

// The F82 correction's scale: (F_Schlick(μ̄) − tint F_Schlick(μ̄)) / (μ̄(1 − μ̄)⁶).
double f82Scale(double f0, double tint) {
    return (1.0 - tint) * fresnelSchlick(f0, kF82Mu) / (kF82Mu * std::pow(1.0 - kF82Mu, 6.0));
}

} // namespace

double fresnelF82(double f0, double tint, double mu) {
    return std::max(fresnelSchlick(f0, mu) - (mu * std::pow(1.0 - mu, 6.0) * f82Scale(f0, tint)), 0.0);
}

double fresnelF82Average(double f0, double tint) {
    return std::max(f0 + ((1.0 - f0) / 21.0) - (f82Scale(f0, tint) / 126.0), 0.0);
}

double integrate(const std::function<double(double)>& f, double a, double b, double epsilon) {
    const double fa = f(a);
    const double fb = f(b);
    const double fm = f(0.5 * (a + b));
    const double whole = (b - a) / 6.0 * (fa + (4.0 * fm) + fb);
    return simpsonStep(f, a, b, fa, fm, fb, whole, epsilon, 50);
}

} // namespace vcpt::test::reference
