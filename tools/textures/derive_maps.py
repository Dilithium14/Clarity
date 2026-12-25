#!/usr/bin/env python3
"""Normal, roughness and height maps derived from a printed-paper albedo (the Backrooms wallpaper scan), by image
processing only: no generative models.

  python tools/textures/derive_maps.py <albedo> <out_prefix> [--normal-strength 1.0] [--preview]

The model is printed ink on paper, which is what a wallpaper scan shows:
- **Ink coverage:** how far each pixel's color is from the paper's (the brightest common color, the scan's 90th
  percentile of luminance among low-saturation pixels), smoothed slightly. Ink sits a little proud of the paper, so it
  raises the height.
- **Paper grain:** the scan's own fine luminance detail, high-passed (the paper's fibers show as faint streaks). It is
  kept where there is paper, not ink, and inverted (a darker fiber is a groove).
- **Height:** ink relief plus grain, each with its own weight. It exists only to build the normal map. No ambient
  occlusion map is written: the path tracer computes occlusion itself, so a baked one would darken twice.
- **Normal:** from the height by central differences, in OpenGL's convention (+Y up), which glTF uses.
- **Roughness:** paper and ink each get a base value, mixed by ink coverage, plus a little of the grain.

Every filter wraps around the edges (FFT Gaussian blurs, rolled differences), so a tileable scan gives tileable maps.
The scan is first resampled to power-of-two sides (each to the nearest; --size overrides), since the cooker's box-
filtered mips need them (DirectXTex), with Lanczos taps that wrap too; the maps are then derived at that size.
Writes <prefix>_Color.png (the albedo, lossless), _Normal.png, _Roughness.png and _Height.png (16-bit), and with
--preview a grazing-light rendering of the normal map over the albedo, for judging strength.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def gaussian(image, sigma):
    """A periodic Gaussian blur of a 2D array: multiplication by the Gaussian's transform, so the edges wrap."""
    if sigma <= 0:
        return image
    fy = np.fft.fftfreq(image.shape[0])[:, None]
    fx = np.fft.fftfreq(image.shape[1])[None, :]
    kernel = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy))
    return np.real(np.fft.ifft2(np.fft.fft2(image) * kernel))


def nearest_power_of_two(n):
    return 1 << max(0, round(np.log2(n)))


def resample_wrapped(image, size):
    """Lanczos resampling of a tileable image whose filter taps wrap around: the source is padded with its own
    opposite edges, and only the original area is resampled."""
    if image.size == size:
        return image
    pad = 16
    pixels = np.asarray(image)
    padded = Image.fromarray(np.pad(pixels, ((pad, pad), (pad, pad), (0, 0)), mode="wrap"))
    return padded.resize(size, Image.LANCZOS, box=(pad, pad, pad + image.width, pad + image.height))


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def derive(albedo, args):
    linear = srgb_to_linear(albedo)
    luma = linear @ np.array([0.2126, 0.7152, 0.0722])
    saturation = albedo.max(axis=2) - albedo.min(axis=2)
    paper_pixels = (saturation < 0.08) & (luma > np.percentile(luma, 50))
    paper = np.median(albedo[paper_pixels], axis=0)
    # Ink: distance from the paper's color, in display values (how a print differs), soft-thresholded.
    distance = np.linalg.norm(albedo - paper, axis=2)
    ink = np.clip((distance - args.ink_floor) / (args.ink_full - args.ink_floor), 0.0, 1.0)
    ink = np.clip(gaussian(ink, args.ink_soften), 0.0, 1.0)
    # Grain: the luminance's fine detail, where the paper shows.
    detail = luma - gaussian(luma, args.grain_sigma)
    detail /= max(np.percentile(np.abs(detail[ink < 0.2]), 99), 1e-6)
    grain = np.clip(detail, -1.0, 1.0) * (1.0 - ink)
    height = args.ink_height * ink + args.grain_height * grain  # in texels' worth of relief
    # Normal: central differences of height, wrapped; +X right, +Y up (OpenGL), image rows grow downward.
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    dy = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5
    n = np.dstack([-dx * args.normal_strength, -dy * args.normal_strength, np.ones_like(height)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    roughness = args.paper_roughness + (args.ink_roughness - args.paper_roughness) * ink
    roughness = np.clip(roughness - args.grain_roughness * grain, 0.0, 1.0)
    return paper, ink, height, n, roughness


def preview(albedo, normal, path):
    """The albedo lit by a grazing light from the upper left, plus a crop at 2x, to judge the normal's strength."""
    light = np.array([-0.6, 0.6, 0.53])
    light /= np.linalg.norm(light)
    shade = np.clip(normal @ light, 0.0, 1.0) / light[2]
    lit = np.clip(srgb_to_linear(albedo) * shade[..., None], 0.0, 1.0)
    out = np.where(lit <= 0.0031308, lit * 12.92, 1.055 * lit ** (1 / 2.4) - 0.055)
    image = Image.fromarray((out * 255 + 0.5).astype(np.uint8))
    crop = image.crop((0, 0, 512, 512)).resize((1024, 1024), Image.NEAREST)
    canvas = Image.new("RGB", (1024 + 1024, 1024))
    canvas.paste(image.resize((1024, round(1024 * image.height / image.width))), (0, 0))
    canvas.paste(crop, (1024, 0))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("albedo")
    parser.add_argument("out_prefix")
    parser.add_argument("--ink-floor", type=float, default=0.06, help="color distance below which a pixel is paper")
    parser.add_argument("--ink-full", type=float, default=0.25, help="color distance at which a pixel is fully ink")
    parser.add_argument("--ink-soften", type=float, default=1.0, help="blur of the ink coverage, texels")
    parser.add_argument("--ink-height", type=float, default=1.0, help="ink relief, texels")
    parser.add_argument("--grain-sigma", type=float, default=3.0, help="what counts as grain: detail under this, texels")
    parser.add_argument("--grain-height", type=float, default=0.35, help="paper grain relief, texels")
    parser.add_argument("--normal-strength", type=float, default=1.0)
    parser.add_argument("--paper-roughness", type=float, default=0.75)
    parser.add_argument("--ink-roughness", type=float, default=0.6)
    parser.add_argument("--grain-roughness", type=float, default=0.03)
    parser.add_argument("--size", type=int, nargs=2, metavar=("W", "H"),
                        help="output size (default: each side to its nearest power of two)")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    source = Image.open(args.albedo).convert("RGB")
    size = tuple(args.size) if args.size else (nearest_power_of_two(source.width), nearest_power_of_two(source.height))
    source = resample_wrapped(source, size)
    albedo = np.asarray(source, dtype=np.float64) / 255.0
    paper, ink, height, normal, roughness = derive(albedo, args)
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    source.save(f"{prefix}_Color.png")
    Image.fromarray(((normal * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8)).save(f"{prefix}_Normal.png")
    Image.fromarray((roughness * 255 + 0.5).astype(np.uint8)).save(f"{prefix}_Roughness.png")
    h = (height - height.min()) / max(height.max() - height.min(), 1e-9)
    Image.fromarray((h * 65535 + 0.5).astype(np.uint16)).save(f"{prefix}_Height.png")
    if args.preview:
        preview(albedo, normal, f"{prefix}_preview.png")
    print(f"paper color {np.round(paper, 3)}, ink covers {ink.mean():.1%}, roughness {roughness.min():.2f} to "
          f"{roughness.max():.2f} (mean {roughness.mean():.2f})")


if __name__ == "__main__":
    main()
