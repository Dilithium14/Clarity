#!/usr/bin/env python3
"""Checks shaders/bsdf/SpreadCosine.slang against the exact integral: the clamped cosine convolved with a von
Mises-Fisher lobe of normals (the design notes, step 1), the diffuse shading of a normal map texel
whose normals spread.

  python tools/lutgen/spread_cosine.py

g(mu, s) = E[max(0, n . l)] over n ~ vMF(mu_axis, kappa), with mu = mu_axis . l, s = sqrt(1 - r) the cooker's normal
spread and r = coth(kappa) - 1/kappa the lobe's mean length (kappa solved exactly here, by Newton's method). At s = 0 it
is max(0, mu); at s = 1 (r = 0, normals uniform over the sphere) it is 1/4. Its integral over the sphere of l is pi
whatever s is (convolution keeps the constant band), which r * max(0, mu) doesn't.

The azimuth integral is closed-form: with a = t mu and b = sqrt(1 - t^2) sqrt(1 - mu^2), the mean of max(0, a + b
cos(phi)) over phi is a when a >= b, 0 when a <= -b, else (a acos(-a / b) + sqrt(b^2 - a^2)) / pi. The polar integral
over t = n . mu_axis, whose density is kappa exp(kappa (t - 1)) / (1 - exp(-2 kappa)), is a midpoint rule on its
inverse CDF.

It prints the shader's fit (Hill's SG irradiance with Banerjee et al.'s kappa) against the exact integral, and what the
shader's floor on mu (kSpreadCosineFloor) bounds and loses.
Source: Han, Sun, Ramamoorthi and Grinspun, "Frequency Domain Normal Map Filtering", SIGGRAPH 2007 (the convolution;
the vMF's mean length, eq. 16).
"""
import math

import numpy as np

QUADRATURE = 20000
FLOOR = 0.05  # kSpreadCosineFloor


def kappa_from_r(r):
    """kappa with coth(kappa) - 1/kappa = r, for 0 < r < 1."""
    k = (3.0 * r - r ** 3) / (1.0 - r * r)  # Banerjee et al.'s approximation, then Newton
    for _ in range(50):
        if k > 300.0:
            a = 1.0 - 1.0 / k
            da = 1.0 / (k * k)
        else:
            a = 1.0 / math.tanh(k) - 1.0 / k
            da = -1.0 / math.sinh(k) ** 2 + 1.0 / (k * k)
        step = (a - r) / da
        k = max(k - step, 1e-6)
        if abs(step) < 1e-12 * k:
            break
    return k


def spread_cosine(mu, s):
    """The exact g(mu, s)."""
    r = 1.0 - s * s
    if s <= 0.0:
        return max(mu, 0.0)
    if r <= 0.0:
        return 0.25
    kappa = kappa_from_r(r)
    v = (np.arange(QUADRATURE) + 0.5) / QUADRATURE
    # Inverse CDF of u = 1 - t on [0, 2]: density kappa exp(-kappa u) / (1 - exp(-2 kappa)).
    u = -np.log1p(-v * -np.expm1(-2.0 * kappa)) / kappa
    t = np.clip(1.0 - u, -1.0, 1.0)
    a = t * mu
    b = np.sqrt(np.maximum(1.0 - t * t, 0.0)) * math.sqrt(max(1.0 - mu * mu, 0.0))
    ratio = np.where(np.abs(a) < b, -a / np.where(b > 0.0, b, 1.0), 0.0)
    partial = (a * np.arccos(np.clip(ratio, -1.0, 1.0)) + np.sqrt(np.maximum(b * b - a * a, 0.0))) / math.pi
    value = np.where(a >= b, a, np.where(a <= -b, 0.0, partial))
    return float(value.mean())


def shader_fit(mu, s):
    """bsdf.SpreadCosine's spreadCosine, line for line."""
    r = 1.0 - s * s
    kappa = max((3.0 * r - r ** 3) / (1.0 - r * r), 1e-4) if r * r < 1.0 else 1e9
    c0 = 0.36
    c1 = 1.0 / (4.0 * c0)
    eml = math.exp(-kappa)
    em2l = eml * eml
    rl = 1.0 / kappa
    scale = 1.0 + 2.0 * em2l - rl
    bias = (eml - em2l) * rl - em2l
    x = math.sqrt(max(1.0 - scale, 0.0))
    x0 = c0 * mu
    x1 = c1 * x
    y = (x0 + x1) ** 2 / max(x, 1e-12) if abs(x0) <= x1 else min(max(mu, 0.0), 1.0)
    return scale * y + bias


def main():
    print("s     mu=0.05            mu=0.2             mu=0.5             mu=1     (exact / shader)")
    for s in (0.1, 0.25, 0.5, 0.8):
        cells = [f"{spread_cosine(mu, s):.4f}/{shader_fit(mu, s):.4f}" for mu in (0.05, 0.2, 0.5, 1.0)]
        print(f"{s:<5} " + "   ".join(f"{c:16s}" for c in cells))
    worst = (0.0, 0.0, 0.0)
    for s in np.linspace(0.02, 0.8, 40):
        for mu in np.linspace(0.5, 1.0, 21):
            exact = spread_cosine(mu, s)
            worst = max(worst, (abs(shader_fit(mu, s) - exact) / exact, mu, s))
    print(f"shader's worst relative error for mu >= 0.5: {worst[0]:.2%} at mu {worst[1]:.2f}, s {worst[2]:.2f}")
    mus = np.linspace(0.0, 1.0, 401)
    for s in (0.1, 0.3, 0.6):
        exact = np.array([spread_cosine(m, s) for m in mus])
        floored = np.where(mus < FLOOR, spread_cosine(FLOOR, s) / FLOOR * mus, exact)
        print(f"s = {s}: the floor bounds g / mu at {spread_cosine(FLOOR, s) / FLOOR:.2f} and keeps "
              f"{np.trapezoid(floored, mus) / np.trapezoid(exact, mus):.2%} of the hemisphere's light from all around")


if __name__ == "__main__":
    main()
