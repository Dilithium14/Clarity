# BSDF lookup tables

`bsdf_tables.bin` holds the tables the BSDF's Kulla-Conty compensation and diffuse layering read (decision 0014; layout in `shaders/shared/BsdfTables.h`, format in `src/renderer/BsdfTables.cpp`). It's generated, never edited by hand.

## Regenerating

Run after any change to the shader code the tables integrate (comments and layout don't count); the unit test "the checked-in BSDF tables were generated from the current shader code" fails until you do. Build first (any preset), then, from the repository root:

```powershell
out/build/windows-msvc-debug/tools/lutgen/vcpt_lutgen.exe data/luts/bsdf_tables.bin
```

It takes about 30 seconds on the RTX 4060 Ti, runs under validation, and prints the measured errors. The defaults are the settings the checked-in file was made with; `--strata`, `--replicates`, `--mu`, `--roughness`, `--eta` and `--warp-per-mille` exist for experiments.

## The current file

Generated 2026-10-03 with the defaults; regenerated 2026-10-28 for decision 0096's smooth (delta) lobes (only the header's source hash differed), and on 2026-12-02 for M10 step 2's glass tables (format version 3: the glass blocks and their own ε_LUT appended; every earlier value byte-identical), on 2026-12-23 for a source hash that leaves comments out (only the hash differed), and on 2026-12-18 for M10 step 6's anisotropic table (format version 4: the table, its averages and its own ε_LUT appended; every earlier value byte-identical):
- **Axes:** μ 64 nodes (warped per row, c_min = 0.05), roughness 48 from √0.002 to 1 (format version 2), IOR 24 over [1.25, 3] (decision 0015). The glass tables use the same axes, μ being |cos θo| from either side.
- **Sampling:** 256 × 256 jittered strata per entry, 8 replicates; the glass tables 32 replicates, since refraction and total internal reflection vary more. About 30 s on the RTX 4060 Ti.
- **Measured (reflection tables):** worst standard error 5.6e-5. Worst interpolation error 0.0099 for μ below 0.05, 0.0027 for 0.05 to 0.2, and 0.0020 from 0.2 up. **ε_LUT by band:** 0.0101, 0.0029, 0.0022. The interpolation error plus four standard errors.
- **Measured (glass tables):** worst standard error 2.7e-4. Worst interpolation error 0.0099 for μ below 0.05, 0.0022 for 0.05 to 0.2, and 0.0041 from 0.2 up (from inside, at the critical angle). **Glass ε_LUT by band:** 0.0109, 0.0032, 0.0051.
- **Anisotropic table (decision 0236):** the GGX lobe's energy with F = 1 over √α_x and √α_y (16 nodes each, from √0.002 to 1), the view's azimuth from the stretch (12, even in √|cos φ|) and μ (16, even in √μ), 49,152 values, plus 256 averages. **ε_LUT by band**, over lobes stretched along x only (the only ones read): 0.057, 0.014, 0.0043; the worst is a lobe near α 1 along and 0.006 across, seen at μ 0.01.
