#!/usr/bin/env python3
"""Renders the Mitsuba 3 references the reference path tracer is cross-validated against (plan: Reference path tracer >
Cross-validation against an offline renderer; the design notes, "Step 7 in detail"; decision
0017).

Reads the generated glTF scenes directly (assets/generated/) and builds the same scene in Mitsuba: the same triangles
and normals, camera, one-sided emitters in stored radiance units (1.0 = 100 cd/m^2), and the materials both renderers
express identically: Lambertian without a specular layer as `diffuse`, and white F = 1 conductors as `roughconductor`, or
as `conductor` where smooth (a delta, decision 0096).
Emission textures become Mitsuba bitmaps of the same radiance (decoded to linear, times the emissive factor and
strength, bilinear and repeating as the engine samples them). It refuses anything else, and other textures.

For each scene it renders R independent replicates (Mitsuba's seed) of three path tracer runs, which split the image as
the reference does (invariant 1):
- max_depth 1: emission the camera sees
- max_depth 2 with hide_emitters: light arriving at the primary hit straight from emitters (direct)
- max_depth 65: everything, with the reference's 64-bounce cap (Mitsuba counts path segments)
and indirect = total - emission - direct, per replicate. It writes into tests/baselines/mitsuba/ (Git LFS):
- <scene>.exr: the replicates' mean as the reference's layers: total (unprefixed R, G, B), emission, direct, indirect
- <scene>.json: what was rendered (Mitsuba's version, samples, replicates, resolution, the glTF file's hash) and
  each replicate's block means, from which the comparison test estimates Mitsuba's standard error

Dispersive glass (M10 step 7, decision 0199) renders in Mitsuba's spectral variant: the scene must then be colorless
(gray reflectances and white emitters, as flat spectra), its glass a dispersive dielectric written here (Mitsuba's own
takes one IOR), and the sensor's three channels the reference's RGB response to each wavelength (core.Spectral), so
both renderers estimate the same integral over the spectrum.

Usage: python tools/scenes/export_mitsuba.py [scene ...] [--spp N] [--replicates R] [--size W H] [--variant V]
"""

import argparse
import base64
import json
import math
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "assets" / "generated"
OUTPUT = ROOT / "tests" / "baselines" / "mitsuba"
VALIDATION_SCENES = ["cornell_box", "thin_wall", "grazing_emitter", "tiny_emitter", "mirror_corridor", "many_lights",
                     "textured_emitter", "glass_spheres", "glass_spheres_smooth_shaded", "thin_glass", "colored_glass",
                     "dispersive_glass", "brushed_metal", "clear_coat", "brilliant_diamond"]

# The reference's constants: tests/gpu/MitsubaComparisonTests.cpp and the shaders must agree.
MAX_DEPTH = 65             # renderer::kReferenceMaxBounces + 1 segments
MIN_ALPHA = 0.002          # bsdf.Ggx kMinAlpha
SMOOTH_ALPHA = 1e-3        # bsdf.Ggx kSmoothAlpha: below it the lobe is a delta (decision 0096)
STORED_UNIT_NITS = 100.0   # invariant 6: stored radiance 1.0 = 100 cd/m^2
BLOCKS = 4                 # the comparison's blocks per side
COMPONENTS = ["emission", "direct", "indirect", "total"]

FLOAT = 5126
UINT32 = 5125
UINT16 = 5123


class Unsupported(Exception):
    pass


def text_hash(path):
    """FNV-1a (64-bit) of a text file with CRLF read as LF, as the comparison test computes it with scene::fnv1a64: a
    checkout's line endings don't make a reference stale."""
    value = 0xCBF29CE484222325
    for byte in path.read_bytes().replace(b"\r\n", b"\n"):
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


# --- glTF reading ------------------------------------------------------------------------------------------------------

def read_gltf(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    buffers = []
    for buffer in doc.get("buffers", []):
        uri = buffer["uri"]
        prefix = "data:application/octet-stream;base64,"
        if not uri.startswith(prefix):
            raise Unsupported(f"{path.name}: only embedded buffers are supported")
        buffers.append(base64.b64decode(uri[len(prefix):]))
    return doc, buffers


def accessor(doc, buffers, index):
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    code = {FLOAT: "f", UINT32: "I", UINT16: "H"}[a["componentType"]]
    size = struct.calcsize(code)
    stride = view.get("byteStride", width * size)
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    data = buffers[view["buffer"]]
    rows = [struct.unpack_from("<" + code * width, data, start + i * stride) for i in range(a["count"])]
    return np.array(rows, dtype=np.float64 if code == "f" else np.int64)


def quaternion_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def local_matrix(node):
    m = np.eye(4)
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T  # glTF stores column-major
    m[:3, :3] = quaternion_matrix(node.get("rotation", [0, 0, 0, 1])) @ np.diag(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def world_matrices(doc):
    world = {}

    def visit(index, parent):
        node = doc["nodes"][index]
        world[index] = parent @ local_matrix(node)
        for child in node.get("children", []):
            visit(child, world[index])

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    return world


# --- Materials ---------------------------------------------------------------------------------------------------------

def emission_bitmap(mi, doc, info, radiance, name, work_dir):
    """A Mitsuba bitmap texture of the radiance an emission texture gives: the image decoded to linear (the engine's BC7
    sRGB sampler decodes the same way) times the factor-times-strength `radiance`, written as float EXR, filtered and
    wrapped as the engine samples emission at mip 0: bilinear, repeating."""
    if info.get("texCoord", 0) != 0 or "extensions" in info:
        raise Unsupported(f"material '{name}': only TEXCOORD_0 without KHR_texture_transform")
    texture = doc["textures"][info["index"]]
    sampler = doc.get("samplers", [{}])[texture["sampler"]] if "sampler" in texture else {}
    if sampler.get("wrapS", 10497) != 10497 or sampler.get("wrapT", 10497) != 10497:
        raise Unsupported(f"material '{name}': the engine always repeats")
    uri = doc["images"][texture["source"]]["uri"]
    prefix = "data:image/png;base64,"
    if not uri.startswith(prefix):
        raise Unsupported(f"material '{name}': only embedded PNG images")
    png_path = work_dir / f"emission{info['index']}.png"
    png_path.write_bytes(base64.b64decode(uri[len(prefix):]))
    bitmap = mi.Bitmap(str(png_path)).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, srgb_gamma=False)
    linear = np.array(bitmap, dtype=np.float64)[:, :, :3] * np.array(radiance)
    exr_path = work_dir / f"emission{info['index']}_{len(list(work_dir.glob('*.exr')))}.exr"
    mi.Bitmap(np.ascontiguousarray(linear.astype(np.float32)), mi.Bitmap.PixelFormat.RGB).write(str(exr_path))
    return {"type": "bitmap", "filename": str(exr_path), "raw": True, "filter_type": "bilinear",
            "wrap_mode": "repeat"}


# --- Spectral (M10 step 7) --------------------------------------------------------------------------------------------

WAVELENGTH_MIN = 360.0  # core.Spectral's range, pbrt-v4's
WAVELENGTH_MAX = 830.0
XYZ_TO_LINEAR_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                               [0.0556434, -0.2040259, 1.0572252]])


def cie_xyz(wavelength):
    """core.Spectral's cieXyz: Wyman, Sloan and Shirley's multi-lobe fit (JCGT 2013) of the CIE 1931 2 degree
    matching functions."""
    def g(x, mu, below, above):
        t = (x - mu) / np.where(x < mu, below, above)
        return np.exp(-0.5 * t * t)
    x = 1.056 * g(wavelength, 599.8, 37.9, 31.0) + 0.362 * g(wavelength, 442.0, 16.0, 26.7) - 0.065 * g(
        wavelength, 501.1, 20.4, 26.2)
    y = 0.821 * g(wavelength, 568.8, 46.9, 40.5) + 0.286 * g(wavelength, 530.9, 16.3, 31.1)
    z = 1.217 * g(wavelength, 437.0, 11.8, 36.0) + 0.681 * g(wavelength, 459.0, 26.0, 13.8)
    return np.stack([x, y, z])


def rgb_response(wavelength):
    """core.Spectral's wavelengthResponse: linear sRGB of each wavelength, negative lobes clamped, each channel
    normalized to integrate to 1 over the range (the shader's kResponseIntegral, recomputed here)."""
    fine = np.linspace(WAVELENGTH_MIN, WAVELENGTH_MAX, 470001)
    integral = np.maximum(XYZ_TO_LINEAR_SRGB @ cie_xyz(fine), 0.0).sum(axis=1) * (fine[1] - fine[0])
    return np.maximum(XYZ_TO_LINEAR_SRGB @ cie_xyz(wavelength), 0.0) / integral[:, None]


def response_film(width, height):
    """Mitsuba's specfilm with the reference's three response curves as its channels (R, G, B in that order): each
    pixel is the integral of the radiance spectrum against them, the reference's estimate."""
    wavelengths = np.linspace(WAVELENGTH_MIN, WAVELENGTH_MAX, 941)
    response = rgb_response(wavelengths)
    film = {"type": "specfilm", "width": width, "height": height, "rfilter": {"type": "box"},
            "component_format": "float32"}
    for index, channel in enumerate(("c0_red", "c1_green", "c2_blue")):
        film[channel] = {"type": "irregular", "wavelengths": ",".join(f"{w:.6g}" for w in wavelengths),
                         "values": ",".join(f"{v:.9g}" for v in response[index])}
    return film


def register_dispersive_dielectric(mi):
    """A smooth dielectric whose IOR follows the reference's Cauchy fit through the Abbe number (core.Spectral's
    dispersedIor), for Mitsuba's spectral variants, whose `dielectric` takes one IOR. A refraction follows one of the
    ray's four wavelengths, chosen uniformly, and ends the others (its weight 4 on the one it keeps), so it's unbiased
    whatever earlier crossings did; a reflection keeps all four, each by its own Fresnel term. Written after Mitsuba's
    dielectric.cpp (sample()), with pbrt-v4's termination of secondary wavelengths at a dispersive refraction."""
    import drjit as dr

    class DispersiveDielectric(mi.BSDF):
        def __init__(self, props):
            mi.BSDF.__init__(self, props)
            self.ior = props["ior"]
            self.dispersion = props["dispersion"]
            sides = mi.BSDFFlags.FrontSide | mi.BSDFFlags.BackSide
            reflection = mi.BSDFFlags.DeltaReflection | sides
            transmission = mi.BSDFFlags.DeltaTransmission | sides | mi.BSDFFlags.NonSymmetric
            self.m_components = [reflection, transmission]
            self.m_flags = reflection | transmission

        def eta(self, wavelength):
            lambda_d, lambda_f, lambda_c = 0.5876, 0.4861, 0.6563
            fac = 1.0 / (1.0 / (lambda_f * lambda_f) - 1.0 / (lambda_c * lambda_c))
            b = (self.ior - 1.0) * (self.dispersion / 20.0) * fac
            a = self.ior - b / (lambda_d * lambda_d)
            micrometers = wavelength * 1e-3
            return a + b / (micrometers * micrometers)

        def sample(self, ctx, si, sample1, sample2, active):
            cos_theta_i = mi.Frame3f.cos_theta(si.wi)
            lanes = 4
            fresnel = [mi.fresnel(cos_theta_i, mi.Float(self.eta(si.wavelengths[j]))) for j in range(lanes)]
            chosen = mi.UInt32(dr.minimum(sample2.x * lanes, lanes - 1))

            def pick(values):
                result = values[lanes - 1]
                for j in range(lanes - 2, -1, -1):
                    result = dr.select(chosen == j, values[j], result)
                return result

            r_i = pick([f[0] for f in fresnel])
            cos_theta_t = pick([f[1] for f in fresnel])
            eta_it = pick([f[2] for f in fresnel])
            eta_ti = pick([f[3] for f in fresnel])
            selected_r = sample1 <= r_i
            bs = dr.zeros(mi.BSDFSample3f)
            bs.wo = dr.select(selected_r, mi.reflect(si.wi), mi.refract(si.wi, cos_theta_t, eta_ti))
            bs.pdf = dr.select(selected_r, r_i, 1.0 - r_i)
            bs.eta = dr.select(selected_r, 1.0, eta_it)
            bs.sampled_component = dr.select(selected_r, mi.UInt32(0), mi.UInt32(1))
            bs.sampled_type = dr.select(selected_r, mi.UInt32(+mi.BSDFFlags.DeltaReflection),
                                        mi.UInt32(+mi.BSDFFlags.DeltaTransmission))
            values = []
            for j in range(lanes):
                reflected = dr.select(r_i > 0.0, fresnel[j][0] / r_i, 0.0)
                # Radiance's (eta_ti)^2 across the boundary, as Mitsuba's dielectric in radiance mode.
                transmitted = dr.select(chosen == j, lanes * dr.square(eta_ti), 0.0)
                values.append(dr.select(selected_r, reflected, transmitted))
            value = mi.Spectrum(values[0], values[1], values[2], values[3])
            return bs, dr.select(active & (bs.pdf > 0.0), value, 0.0)

        def eval(self, ctx, si, wo, active):
            return mi.Spectrum(0.0)

        def pdf(self, ctx, si, wo, active):
            return mi.Float(0.0)

        def eval_pdf(self, ctx, si, wo, active):
            return mi.Spectrum(0.0), mi.Float(0.0)

        def to_string(self):
            return f"DispersiveDielectric[ior={self.ior}, dispersion={self.dispersion}]"

    mi.register_bsdf("vcpt_dispersive", lambda props: DispersiveDielectric(props))


def ggx_energy_table(alpha, size=256, samples=512):
    """E(mu) for mu = 0 to 1 in `size` steps: the share of light single-scattering GGX with F = 1 (height-correlated
    Smith masking) reflects, by visible normal sampling, where each sample's weight is G2 / G1(wo). Independent of the
    engine's own table (tools/lutgen)."""
    u, v = np.meshgrid((np.arange(samples) + 0.5) / samples, (np.arange(samples) + 0.5) / samples)

    def smith_lambda(z):
        z2 = np.maximum(z * z, 1e-12)
        return 0.5 * (np.sqrt(1.0 + alpha * alpha * (1.0 - z2) / z2) - 1.0)

    energies = []
    for mu in np.linspace(0.0, 1.0, size):
        mu = max(mu, 1e-4)
        wo = np.array([math.sqrt(1.0 - mu * mu), 0.0, mu])
        # Heitz 2018, "Sampling the GGX Distribution of Visible Normals", JCGT 7(4).
        vh = np.array([alpha * wo[0], 0.0, wo[2]])
        vh /= np.linalg.norm(vh)
        t1 = np.array([0.0, 1.0, 0.0]) if vh[2] > 0.9999 else np.array([-vh[1], vh[0], 0.0]) / math.hypot(vh[0], vh[1])
        t2 = np.cross(vh, t1)
        r, phi = np.sqrt(u), 2.0 * math.pi * v
        p1, p2 = r * np.cos(phi), r * np.sin(phi)
        s = 0.5 * (1.0 + vh[2])
        p2 = (1.0 - s) * np.sqrt(np.maximum(0.0, 1.0 - p1 * p1)) + s * p2
        p3 = np.sqrt(np.maximum(0.0, 1.0 - p1 * p1 - p2 * p2))
        n = p1[..., None] * t1 + p2[..., None] * t2 + p3[..., None] * vh
        m = np.stack([alpha * n[..., 0], alpha * n[..., 1], np.maximum(n[..., 2], 0.0)], axis=-1)
        m /= np.linalg.norm(m, axis=-1, keepdims=True)
        wi = 2.0 * (m @ wo)[..., None] * m - wo
        z = wi[..., 2]
        weight = np.where(z > 0.0, (1.0 + smith_lambda(wo[2])) / (1.0 + smith_lambda(wo[2]) + smith_lambda(z)), 0.0)
        energies.append(weight.mean())
    return np.array(energies)


def register_clear_coat(mi):
    """KHR_materials_clearcoat over a nested BSDF, written from the extension's formulas: the layers below times
    1 - c F, plus c F times a GGX lobe, F = 0.04 + 0.96 (1 - V.N)^5, the lobe (height-correlated Smith) divided by its
    energy at the view so it reflects exactly c F (the engine's one departure from the extension, whose rough coats lose
    a little light). Roughness below SMOOTH_ALPHA's is a delta. No normal map: the coat's normal is the shading one."""
    import drjit as dr

    class ClearCoat(mi.BSDF):
        def __init__(self, props):
            mi.BSDF.__init__(self, props)
            self.weight = props["weight"]
            self.alpha = props["alpha"]
            self.smooth = self.alpha < SMOOTH_ALPHA
            self.base = props["base"]
            coat = (mi.BSDFFlags.DeltaReflection if self.smooth else mi.BSDFFlags.GlossyReflection) | \
                mi.BSDFFlags.FrontSide
            self.m_components = [coat] + [self.base.flags(i) for i in range(self.base.component_count())]
            self.m_flags = coat | self.base.flags()
            self.energies = mi.Float(np.ones(2) if self.smooth else ggx_energy_table(max(self.alpha, MIN_ALPHA)))

        def share(self, mu):
            return self.weight * (0.04 + 0.96 * dr.power(dr.clip(1.0 - mu, 0.0, 1.0), 5))

        def energy(self, mu):
            last = dr.width(self.energies) - 1
            x = dr.clip(mu, 0.0, 1.0) * last
            i = dr.minimum(mi.UInt32(x), last - 1)
            return dr.lerp(dr.gather(mi.Float, self.energies, i), dr.gather(mi.Float, self.energies, i + 1),
                           x - mi.Float(i))

        def distribution(self):
            return mi.MicrofacetDistribution(mi.MicrofacetType.GGX, max(self.alpha, MIN_ALPHA), True)

        def lobe(self, wi, wo):
            """D G2 / (4 cos cos) times cos(wo)."""
            a2 = max(self.alpha, MIN_ALPHA) ** 2
            h = dr.normalize(wi + wo)

            def smith_lambda(z):
                return 0.5 * (dr.sqrt(1.0 + a2 * (1.0 - z * z) / (z * z)) - 1.0)

            g2 = 1.0 / (1.0 + smith_lambda(wi.z) + smith_lambda(wo.z))
            return self.distribution().eval(h) * g2 / (4.0 * wi.z)

        def coat_pdf(self, wi, wo):
            h = dr.normalize(wi + wo)
            return self.distribution().pdf(wi, h) / (4.0 * dr.dot(wo, h))

        def eval_pdf(self, ctx, si, wo, active):
            valid = active & (si.wi.z > 0.0) & (wo.z > 0.0)
            value, pdf = self.base.eval_pdf(ctx, si, wo, valid)
            share = self.share(si.wi.z)
            value = value * (1.0 - share)
            pdf = pdf * 0.5
            if not self.smooth:
                value += share * self.lobe(si.wi, wo) / self.energy(si.wi.z)
                pdf += 0.5 * self.coat_pdf(si.wi, wo)
            return dr.select(valid, value, 0.0), dr.select(valid, pdf, 0.0)

        def eval(self, ctx, si, wo, active):
            return self.eval_pdf(ctx, si, wo, active)[0]

        def pdf(self, ctx, si, wo, active):
            return self.eval_pdf(ctx, si, wo, active)[1]

        def sample(self, ctx, si, sample1, sample2, active):
            """The coat or the layers below, half the time each; the weight by the summed density, but for deltas."""
            active = active & (si.wi.z > 0.0)
            coat = sample1 < 0.5
            below, below_weight = self.base.sample(ctx, si, dr.clip(2.0 * sample1 - 1.0, 0.0, 1.0 - 1e-7), sample2,
                                                   active & ~coat)
            bs = dr.zeros(mi.BSDFSample3f)
            if self.smooth:
                coat_wo = mi.reflect(si.wi)
            else:
                m, _ = self.distribution().sample(si.wi, sample2)
                coat_wo = mi.reflect(si.wi, m)
            bs.wo = dr.select(coat, coat_wo, below.wo)
            bs.eta = 1.0
            bs.sampled_component = dr.select(coat, mi.UInt32(0), below.sampled_component + 1)
            bs.sampled_type = dr.select(coat, mi.UInt32(+self.m_components[0]), below.sampled_type)
            value, pdf = self.eval_pdf(ctx, si, bs.wo, active)
            weight = dr.select(pdf > 0.0, value / pdf, 0.0)
            if self.smooth:
                bs.pdf = dr.select(coat, 0.5, pdf)
                weight = dr.select(coat, mi.Spectrum(self.share(si.wi.z) / 0.5), weight)
            else:
                bs.pdf = pdf
            active &= (bs.wo.z > 0.0) & (bs.pdf > 0.0)
            return bs, dr.select(active, weight, 0.0)

        def to_string(self):
            return f"ClearCoat[weight={self.weight}, alpha={self.alpha}, base={self.base}]"

    mi.register_bsdf("vcpt_clear_coat", lambda props: ClearCoat(props))


def has_dispersion(gltf_path):
    """Whether a material is glass with dispersion: the scene then renders in a spectral variant."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    return any(m.get("extensions", {}).get("KHR_materials_dispersion", {}).get("dispersion", 0.0) > 0.0
               for m in doc.get("materials", []))


def flat(values, what, name):
    """A gray color as Mitsuba's flat spectrum, for the spectral variants; Unsupported otherwise."""
    if max(values) - min(values) > 1e-6:
        raise Unsupported(f"material '{name}': a spectral scene holds only gray {what} (flat spectra)")
    return {"type": "uniform", "value": values[0]}


def anisotropy(material):
    """KHR_materials_anisotropy's (strength, rotation in radians); textures aren't cross-validated."""
    extension = material.get("extensions", {}).get("KHR_materials_anisotropy", {})
    if "anisotropyTexture" in extension:
        raise Unsupported("anisotropy textures aren't cross-validated")
    return extension.get("anisotropyStrength", 0.0), extension.get("anisotropyRotation", 0.0)


def anisotropic_uvs(uvs, rotation):
    """UVs whose u runs along the direction `rotation` counterclockwise from the original u, so Mitsuba's dp/du is the
    stretch's direction: the bitangent is -dp/dv (v runs down the image, the tangent frame's y up it)."""
    c, s = math.cos(rotation), math.sin(rotation)
    return np.stack([uvs[:, 0] * c - uvs[:, 1] * s, uvs[:, 0] * s + uvs[:, 1] * c], axis=1)


def material_dicts(mi, doc, material, name, work_dir, spectral=False):
    """(bsdf, radiance or None) for one glTF material, or Unsupported. The radiance is a Mitsuba texture dict. In a
    spectral variant, colors must be gray and glass may disperse."""
    pbr = material.get("pbrMetallicRoughness", {})
    extensions = material.get("extensions", {})
    for key in ("baseColorTexture", "metallicRoughnessTexture"):
        if key in pbr:
            raise Unsupported(f"material '{name}': textures other than emission aren't cross-validated")
    for key in ("normalTexture", "occlusionTexture"):
        if key in material:
            raise Unsupported(f"material '{name}': textures other than emission aren't cross-validated")
    if material.get("alphaMode", "OPAQUE") != "OPAQUE":
        raise Unsupported(f"material '{name}': only opaque materials")
    if "emissionOuterAngle" in material.get("extras", {}):
        raise Unsupported(f"material '{name}': Mitsuba has no emission profiles (they're tested for consistency)")
    base = pbr.get("baseColorFactor", [1, 1, 1, 1])[:3]
    metallic = pbr.get("metallicFactor", 1.0)
    roughness = pbr.get("roughnessFactor", 1.0)
    transmission = extensions.get("KHR_materials_transmission", {}).get("transmissionFactor", 0.0)
    thickness = extensions.get("KHR_materials_volume", {}).get("thicknessFactor", 0.0)
    if "transmissionTexture" in extensions.get("KHR_materials_transmission", {}):
        raise Unsupported(f"material '{name}': textured transmission (the cooker shades it opaque)")
    if transmission >= 0.999 and thickness <= 0.0:
        # Thin glass (M10 step 3): the cooker's rule, full transmission without a volume, as Mitsuba's thindielectric
        # (the same slab, its straight-through transmission a null interaction), smooth only; the base color tints
        # what passes, as its specular_transmittance.
        if roughness * roughness >= SMOOTH_ALPHA or metallic != 0.0:
            raise Unsupported(f"material '{name}': only smooth thin glass")
        ior = extensions.get("KHR_materials_ior", {}).get("ior", 1.5)
        bsdf = {"type": "thindielectric", "int_ior": ior, "ext_ior": 1.0}
        if base != [1.0, 1.0, 1.0]:
            bsdf["specular_transmittance"] = {"type": "rgb", "value": base}
        return bsdf, None
    if transmission > 0.0:
        # Solid glass (M10 step 2): the cooker's rule, full transmission through a volume. Colored glass (M10 step 7):
        # each crossing tints by the square root of the base color (Cycles' Principled BSDF), Mitsuba's
        # specular_transmittance; the volume's attenuation is an absorbing interior medium (volume_medium).
        if transmission < 0.999 or thickness <= 0.0 or metallic != 0.0:
            raise Unsupported(f"material '{name}': only solid glass (transmission 1 through a volume)")
        ior = extensions.get("KHR_materials_ior", {}).get("ior", 1.5)
        dispersion = extensions.get("KHR_materials_dispersion", {}).get("dispersion", 0.0)
        if dispersion > 0.0:
            if not spectral or roughness * roughness >= SMOOTH_ALPHA or base != [1.0, 1.0, 1.0]:
                raise Unsupported(f"material '{name}': only smooth, clear dispersive glass, in a spectral variant")
            return {"type": "vcpt_dispersive", "ior": ior, "dispersion": dispersion}, None
        if roughness * roughness < SMOOTH_ALPHA:
            bsdf = {"type": "dielectric", "int_ior": ior, "ext_ior": 1.0}
        else:
            # The reference's validation mode matches it: separable masking, no energy compensation (decision 0017).
            bsdf = {"type": "roughdielectric", "distribution": "ggx", "alpha": max(roughness * roughness, MIN_ALPHA),
                    "int_ior": ior, "ext_ior": 1.0, "sample_visible": True}
        if base != [1.0, 1.0, 1.0]:
            if spectral:
                raise Unsupported(f"material '{name}': a spectral scene holds only clear glass")
            bsdf["specular_transmittance"] = {"type": "rgb", "value": [math.sqrt(c) for c in base]}
        return bsdf, None
    if metallic == 1.0:
        tint = material.get("extras", {}).get("f82Tint", [1.0, 1.0, 1.0])
        if base != [1.0, 1.0, 1.0] or tint != [1.0, 1.0, 1.0]:
            raise Unsupported(f"material '{name}': only white conductors (F0 = 1, no tint) have F = 1")
        if roughness * roughness < SMOOTH_ALPHA:
            # A smooth conductor is a delta (decision 0096), as Mitsuba's `conductor`.
            bsdf = {"type": "conductor", "material": "none"}
        else:
            alpha = max(roughness * roughness, MIN_ALPHA)
            bsdf = {"type": "roughconductor", "material": "none", "distribution": "ggx", "sample_visible": True}
            strength, _ = anisotropy(material)
            if strength > 0.0:
                # KHR_materials_anisotropy's alphas. Mitsuba's alpha_u lies along dp/du: write_ply's UVs are turned to
                # the material's direction (anisotropic_uvs).
                bsdf.update({"alpha_u": alpha + (1.0 - alpha) * strength * strength, "alpha_v": alpha})
            else:
                bsdf["alpha"] = alpha
    elif metallic == 0.0:
        specular = extensions.get("KHR_materials_specular", {}).get("specularFactor", 1.0)
        if specular != 0.0:
            raise Unsupported(f"material '{name}': a dielectric needs KHR_materials_specular 0 to be Lambertian")
        bsdf = {"type": "diffuse", "reflectance": flat(base, "reflectances", name) if spectral else
                {"type": "rgb", "value": base}}
    else:
        raise Unsupported(f"material '{name}': metallic must be 0 or 1")
    coat = extensions.get("KHR_materials_clearcoat", {})
    if coat.get("clearcoatFactor", 0.0) > 0.0:
        if any("Texture" in key for key in coat) or material.get("doubleSided", False):
            raise Unsupported(f"material '{name}': only an untextured, one-sided clear coat")
        coat_roughness = coat.get("clearcoatRoughnessFactor", 0.0)
        bsdf = {"type": "vcpt_clear_coat", "weight": coat["clearcoatFactor"],
                "alpha": coat_roughness * coat_roughness, "base": bsdf}
    if material.get("doubleSided", False):
        bsdf = {"type": "twosided", "material": bsdf}

    factor = material.get("emissiveFactor", [0.0, 0.0, 0.0])
    strength = extensions.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)
    radiance = [c * strength / STORED_UNIT_NITS for c in factor]
    if not any(c > 0.0 for c in radiance):
        return bsdf, None
    if "emissiveTexture" in material:
        if spectral:
            raise Unsupported(f"material '{name}': a spectral scene holds no emission textures")
        return bsdf, emission_bitmap(mi, doc, material["emissiveTexture"], radiance, name, work_dir)
    if spectral:
        # A white emitter as a flat spectrum, not Mitsuba's RGB illuminant (D65-shaped).
        return bsdf, flat(radiance, "emitters", name)
    return bsdf, {"type": "rgb", "value": radiance}


# --- Scene -------------------------------------------------------------------------------------------------------------

def volume_medium(material):
    """Solid glass's absorbing interior (M10 step 7), or None: KHR_materials_volume's attenuation as a homogeneous
    medium of albedo 0 and sigma_t = -ln(color) / distance per channel, the cooker's absorption coefficient."""
    volume = material.get("extensions", {}).get("KHR_materials_volume", {})
    distance = volume.get("attenuationDistance")
    color = volume.get("attenuationColor", [1.0, 1.0, 1.0])
    if distance is None or color == [1.0, 1.0, 1.0]:
        return None
    sigma = [-math.log(min(max(c, 1e-6), 1.0)) / distance for c in color]
    # Mitsuba reads an RGB sigma_t as a reflectance, within [0, 1]: normalized, its largest value the medium's scale.
    largest = max(sigma)
    return {"type": "homogeneous", "scale": largest, "sigma_t": {"type": "rgb", "value": [c / largest for c in sigma]},
            "albedo": {"type": "rgb", "value": [0.0, 0.0, 0.0]}}


def has_media(gltf_path):
    """Whether a material is glass with an absorbing interior (volume_medium)."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    return any(volume_medium(material) is not None for material in doc.get("materials", []))


def write_ply(path, positions, normals, uvs, faces):
    """A binary PLY; `uvs` may be None. Mitsuba reads u and v as they are: v = 0 is the image's top row, as in glTF."""
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(positions)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property float nx\nproperty float ny\nproperty float nz\n"
              + ("property float u\nproperty float v\n" if uvs is not None else "")
              + f"element face {len(faces)}\nproperty list uchar uint vertex_indices\nend_header\n")
    with open(path, "wb") as file:
        file.write(header.encode("ascii"))
        for i, (p, n) in enumerate(zip(positions, normals)):
            file.write(struct.pack("<6f", *p, *n))
            if uvs is not None:
                file.write(struct.pack("<2f", *uvs[i]))
        for f in faces:
            file.write(struct.pack("<B3I", 3, *f))


def build_scene(mi, gltf_path, mesh_dir, width, height, spp, spectral=False):
    doc, buffers = read_gltf(gltf_path)
    world = world_matrices(doc)
    scene = {"type": "scene"}
    camera = None
    shapes = 0
    for index, node in enumerate(doc["nodes"]):
        if index not in world:
            continue
        m = world[index]
        if "camera" in node:
            if camera is not None:
                continue  # the first camera, as the reference's tests use
            perspective = doc["cameras"][node["camera"]]["perspective"]
            origin = m[:3, 3]
            forward = m[:3, :3] @ np.array([0.0, 0.0, -1.0])
            up = m[:3, :3] @ np.array([0.0, 1.0, 0.0])
            camera = {
                "type": "perspective",
                "fov": math.degrees(perspective["yfov"]),
                "fov_axis": "y",
                "near_clip": perspective.get("znear", 0.01),
                "to_world": mi.ScalarTransform4f().look_at(origin=origin.tolist(), target=(origin + forward).tolist(),
                                                           up=up.tolist()),
                "film": response_film(width, height) if spectral else
                {"type": "hdrfilm", "width": width, "height": height, "rfilter": {"type": "box"},
                 "pixel_format": "rgb", "component_format": "float32"},
                "sampler": {"type": "independent", "sample_count": spp},
            }
        if "mesh" not in node:
            continue
        normal_matrix = np.linalg.inv(m[:3, :3]).T
        for p_index, primitive in enumerate(doc["meshes"][node["mesh"]]["primitives"]):
            if primitive.get("mode", 4) != 4:
                raise Unsupported(f"{gltf_path.name}: only triangle lists")
            positions = accessor(doc, buffers, primitive["attributes"]["POSITION"])
            normals = accessor(doc, buffers, primitive["attributes"]["NORMAL"])
            faces = accessor(doc, buffers, primitive["indices"]).reshape(-1, 3)
            uv_accessor = primitive["attributes"].get("TEXCOORD_0")
            uvs = accessor(doc, buffers, uv_accessor) if uv_accessor is not None else None
            positions = (m[:3, :3] @ positions.T).T + m[:3, 3]
            normals = (normal_matrix @ normals.T).T
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            material = doc["materials"][primitive["material"]]
            name = material.get("name", f"material {primitive['material']}")
            bsdf, radiance = material_dicts(mi, doc, material, name, mesh_dir, spectral)
            strength, rotation = anisotropy(material)
            if strength > 0.0:
                uvs = anisotropic_uvs(uvs, rotation)
            sides = [(faces, normals)]
            if radiance is not None and material.get("doubleSided", False):
                # Mitsuba's area emitter is one-sided: a double-sided emitter is two shapes, one flipped (plan:
                # Cross-validation, point 4).
                sides.append((faces[:, ::-1], -normals))
            for side, (side_faces, side_normals) in enumerate(sides):
                path = mesh_dir / f"node{index}_primitive{p_index}_side{side}.ply"
                write_ply(path, positions, side_normals, uvs, side_faces)
                shape = {"type": "ply", "filename": str(path), "bsdf": bsdf}
                medium = volume_medium(material)
                if medium is not None:
                    shape["interior"] = medium
                if radiance is not None:
                    shape["emitter"] = {"type": "area", "radiance": radiance}
                scene[f"shape{shapes}"] = shape
                shapes += 1
    if camera is None:
        raise Unsupported(f"{gltf_path.name}: no camera")
    scene["sensor"] = camera
    return scene


# --- Rendering ---------------------------------------------------------------------------------------------------------

def block_means(image, blocks):
    """The mean of each of blocks x blocks equal blocks, row by row from the top, per channel."""
    h, w, c = image.shape
    return image.reshape(blocks, h // blocks, blocks, w // blocks, c).mean(axis=(1, 3)).reshape(blocks * blocks, c)


def write_exr(mi, path, layers):
    channels, names = [], []
    for layer, image in layers.items():
        prefix = "" if layer == "total" else layer + "."
        for k, channel in enumerate("RGB"):
            channels.append(image[:, :, k])
            names.append(prefix + channel)
    data = np.ascontiguousarray(np.stack(channels, axis=-1).astype(np.float32))
    bitmap = mi.Bitmap(data, mi.Bitmap.PixelFormat.MultiChannel, names)
    bitmap.write(str(path))


def has_thin_glass(gltf_path):
    """Whether a material is thin glass: full transmission without a volume (material_dicts refuses textured)."""
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    for material in doc.get("materials", []):
        extensions = material.get("extensions", {})
        if (extensions.get("KHR_materials_transmission", {}).get("transmissionFactor", 0.0) >= 0.999
                and extensions.get("KHR_materials_volume", {}).get("thicknessFactor", 0.0) <= 0.0):
            return True
    return False


def render_scene(mi, name, args):
    gltf_path = SCENES / f"{name}.gltf"
    # Thin glass's panes are null interactions to Mitsuba: `volpath` carries a shadow ray through them by their
    # transmittance (its eval_null), as the reference does, and counts no crossing as a bounce. `path` tests shadow
    # rays for any hit. Other scenes keep `path`, which volpath matches on surfaces.
    # An absorbing glass interior is a medium, which only volpath traces.
    integrator_type = "volpath" if has_thin_glass(gltf_path) or has_media(gltf_path) else "path"
    width, height = args.size
    if width % BLOCKS or height % BLOCKS:
        raise SystemExit(f"the size must divide into {BLOCKS} x {BLOCKS} blocks")
    spectral = has_dispersion(gltf_path)
    mi.set_variant(args.variant.replace("_rgb", "_spectral") if spectral else args.variant)
    if spectral:
        register_dispersive_dielectric(mi)
    register_clear_coat(mi)
    with tempfile.TemporaryDirectory() as mesh_dir:
        scene = mi.load_dict(build_scene(mi, gltf_path, Path(mesh_dir), width, height, args.spp, spectral))
        integrators = {
            "emission": mi.load_dict({"type": integrator_type, "max_depth": 1}),
            "direct": mi.load_dict({"type": integrator_type, "max_depth": 2, "hide_emitters": True}),
            "total": mi.load_dict({"type": integrator_type, "max_depth": MAX_DEPTH}),
        }
        sums = {c: np.zeros((height, width, 3)) for c in COMPONENTS}
        blocks = {c: [] for c in COMPONENTS}
        start = time.perf_counter()
        for replicate in range(args.replicates):
            images = {}
            for component, integrator in integrators.items():
                # Distinct seeds per run, so the three components' noise is independent.
                seed = replicate * len(integrators) + list(integrators).index(component)
                images[component] = np.array(mi.render(scene, integrator=integrator, seed=seed, spp=args.spp),
                                             dtype=np.float64)
            images["indirect"] = images["total"] - images["emission"] - images["direct"]
            for component in COMPONENTS:
                sums[component] += images[component]
                blocks[component].append(block_means(images[component], BLOCKS).tolist())
        seconds = time.perf_counter() - start
    means = {c: sums[c] / args.replicates for c in COMPONENTS}

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_exr(mi, OUTPUT / f"{name}.exr", {"total": means["total"], "emission": means["emission"],
                                           "direct": means["direct"], "indirect": means["indirect"]})
    record = {
        "scene": f"assets/generated/{name}.gltf",
        "gltfHash": text_hash(gltf_path),
        "mitsuba": {"version": mi.__version__, "variant": mi.variant(), "integrator": integrator_type,
                    "maxDepth": {"emission": 1, "direct": 2, "total": MAX_DEPTH}, "hideEmittersForDirect": True,
                    "sampler": "independent", "filter": "box",
                    **({"film": "specfilm, the reference's RGB response (core.Spectral)",
                        "glass": "dispersive dielectric (export_mitsuba.py)"} if spectral else {})},
        "width": width,
        "height": height,
        "samplesPerReplicate": args.spp,
        "replicates": args.replicates,
        "units": "stored radiance, 1.0 = 100 cd/m^2",
        "blocks": BLOCKS,
        "blockMeans": {
            "layout": "[replicate][block, row by row from the top][channel R, G, B]",
            **blocks,
        },
        "renderSeconds": round(seconds, 1),
    }
    (OUTPUT / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{name}: {args.replicates} x {args.spp} spp at {width}x{height} in {seconds:.1f} s; mean total "
          f"{means['total'].mean():.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="*", default=VALIDATION_SCENES)
    parser.add_argument("--spp", type=int, default=4096, help="samples per pixel per replicate")
    parser.add_argument("--replicates", type=int, default=32)
    parser.add_argument("--size", type=int, nargs=2, default=[128, 128], metavar=("W", "H"))
    parser.add_argument("--variant", default="cuda_ad_rgb")
    args = parser.parse_args()

    import mitsuba as mi
    for name in args.scenes:
        render_scene(mi, name, args)


if __name__ == "__main__":
    main()
