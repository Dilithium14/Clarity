# Spatiotemporal blue noise

`fast_noise.bin` holds FAST blue noise textures (Donnelly, Wolfe, Bütepage and Valdés, "Filter-Adapted Spatio-Temporal Sampling for Real-Time Rendering", I3D 2024) for ReSTIR DI's sampling decisions (M6 step 11; decision 0045; format in `tools/noise/pack_fast.py` and `src/renderer/BlueNoise.cpp`). It's packed from EA SEED's published textures, never edited by hand. The textures are BSD-3-Clause; the license is in `third_party/fastnoise/`.

## Regenerating

Download `noise.zip` from [electronicarts/fastnoise](https://github.com/electronicarts/fastnoise) at the commit in `third_party/README.md`, then, from the repository root:

```powershell
python tools/noise/pack_fast.py <path to noise.zip>
```

Python's standard library only. It decodes the PNGs itself.

## The current file

Packed 2026-10-14 from commit `2cf53e4bb510d07511fe63a312556d2a2e108c70`: two sets of 128 × 128 × 32 RGBA8 texels, each a uniform 3-vector per texel optimized for a Gaussian (σ = 1) in space and an exponential moving average (α = 0.1) over time, the filters combined as a product (set 0) or added, half each (set 1).
