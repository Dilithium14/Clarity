#ifndef VCPT_SHARED_CACHE_CONSTANTS_H
#define VCPT_SHARED_CACHE_CONSTANTS_H

// The radiance cache's hash grid (plan: Real-time frame pipeline, pass 9;
// the design notes, "The hash grid"; decisions 0047 and 0051): its constants, shared by
// core.HashGrid and its host copy core/HashGrid.h. Macros only, so every module that includes it, directly or through
// shared/RadianceCache.h, agrees without declaring a type twice.

// Entries: 2^21 to start (decision 0047), grown to 2^22 if occupancy passes about 50% while moving.
#define VCPT_CACHE_CAPACITY_LOG2 21U
// Slots a key may take, from its home slot on (linear probing). A full window leaves the vertex unfiltered.
#define VCPT_CACHE_PROBE_WINDOW 8U
// A cell at level l is 2^l / c wide, with l = floor(log2(distance to the camera)), so 1/2c to 1/c of its distance; c
// comes from the pixel footprint, so a cell at distance 2^l spans VCPT_CACHE_PIXELS_PER_CELL pixels' footprint
// (decision 0054): c = 1 / (pixels · the pixel's spread angle), about 50 at 1440p with a 60-degree view (SHaRC's
// default scale, decision 0047), and cells of 13 to 25 pixels at any resolution, so the training paths' 4% of pixels
// reach each visible cell as often. RealtimeSettings::cachePixelsPerCell. Tuned against bias and the thin wall's leak.
#define VCPT_CACHE_PIXELS_PER_CELL 25.0
// The lowest and highest levels: distances below 2^-3 m take level -3 (cells of 2.5 mm, the minimum size), and
// distances past 2^15 m level 15.
#define VCPT_CACHE_MIN_LEVEL (-3)
#define VCPT_CACHE_MAX_LEVEL 15
// A normal component counts as positive above -VCPT_CACHE_OCTANT_BIAS, so an axis-aligned normal's zero components,
// which rounding leaves slightly either side of 0, keep one octant.
#define VCPT_CACHE_OCTANT_BIAS 1e-3
// No entry: a find that missed, or an insert into a full window.
#define VCPT_NO_CACHE_ENTRY 0xFFFFFFFFU

// --- Accumulation in fixed point (decision 0052) ---

// One named scale: a pre-exposed sample (radiance times this frame's exposure) adds round(v · 2^12) per channel, so
// display white is 4096 and dithered rounding keeps far dimmer light unbiased.
#define VCPT_CACHE_FIXED_SCALE_LOG2 12U
// A sample adds at most 2^22 - 1 per channel to its entry's 32-bit sums (1024 times display white; decision 0054 raised
// it from 64, which cost lit Sponza 4.6% of its indirect light): with the per-sample
// clamp on, the clamp keeps it there (scaling the color by its largest channel); with it off, the part above goes to
// the entry's overflow sums at 2^-22 of the scale.
#define VCPT_CACHE_SAMPLE_BOUND_LOG2 22U
// An entry takes at most 2^10 samples a frame (a visible cell gets about 25 at 1440p): the count is added first, and
// a sample whose count found the cap is dropped. So no 32-bit sum can pass 2^10 · (2^22 - 1) < 2^32.
#define VCPT_CACHE_COUNT_CAP_LOG2 10U
// Squared luminances (for the noise estimate) add round(l² · 2^2), bounded by 2^22 - 1 as well (l up to 1024 times
// display white fits).
#define VCPT_CACHE_SQUARE_SCALE_LOG2 2U

// --- Resolve (decision 0052) ---

// History is an exponential window of this many frames: each frame its weight (in samples) shrinks by 1/32 before
// the frame's samples join it, so a steady entry holds 32 frames' worth.
#define VCPT_CACHE_HISTORY_FRAMES 32U
// An entry without samples for this many frames is evicted.
#define VCPT_CACHE_STALE_FRAMES 64U

// --- Light changes (M7 step 7) ---

// Entries trained this frame within a light change's influence (decision 0040's records) carry these bits in
// GpuRadianceCache::cuts, VCPT_CACHE_CUT_BITS an entry, VCPT_CACHE_CUTS_PER_WORD entries a word; the resolve caps
// their history and clears them.
#define VCPT_CACHE_CUT_GROUP 1U    // a light group changed
#define VCPT_CACHE_CUT_MOVED 2U    // emitters moved
#define VCPT_CACHE_CUT_OCCLUDER 4U // geometry moved (decision 0097)
#define VCPT_CACHE_CUT_BITS 4U
#define VCPT_CACHE_CUTS_PER_WORD 8U

// Words per entry in the accumulation buffer (r, g, b, count) and the overflow buffer (r, g, b, unused).
#define VCPT_CACHE_ACCUMULATION_WORDS 4U

// --- Training (pass 8a, decision 0053) ---

// One training path per tile of this many pixels on a side, at one offset per frame (4% of pixels: NRC's tiling,
// SHaRC's density), plus a second where the shared reprojection found no history (the disocclusion boost).
#define VCPT_CACHE_TRAINING_TILE 5U
// A training path writes its first this many vertices (registers hold one record each), and continues by Russian
// roulette up to the reference's bounce limit, so the light it writes isn't cut short (decision 0053).
#define VCPT_CACHE_TRAINING_RECORDS 8U
#define VCPT_CACHE_TRAINING_MAX_VERTICES 64U
// Cache training's Russian roulette (decision 0204): on the whole path's throughput from its start (pbrt-v4's, a
// pixel's rule), on the throughput since the last vertex that writes a cell, or none.
#define VCPT_TRAINING_ROULETTE_PATH 0U
#define VCPT_TRAINING_ROULETTE_VERTEX 1U
#define VCPT_TRAINING_ROULETTE_OFF 2U
// RestirParams::dispersionFlags (decisions 0202 and 0205).
#define VCPT_DISPERSION_SLABS 1U
#define VCPT_DISPERSION_TRAINING 2U
#define VCPT_DISPERSION_PATHS 4U
#define VCPT_DISPERSION_GLOSSY 8U
#define VCPT_DISPERSION_BROAD 16U    // decision 0214
#define VCPT_DISPERSION_LEFTOVER 32U // decision 0225: the glass's reflections inside
// A caustic cell's samples are divided by the surface's albedo (causticCellAlbedo), at least this much per
// channel (decision 0047).
#define VCPT_CACHE_MIN_ALBEDO 0.01

// --- Termination (pass 8c, decision 0054) ---

// The indirect path ends in an entry only once it holds this much history (in samples): below it the camera has just
// revealed its cell, so the path continues instead (plan: Disocclusion). One sample is enough with self-training
// (decision 0104), whose samples are means, not random walks; and a path that ends in a cell doesn't write it, so cells
// only paths reach hold little history, and a threshold of 4 sent the room's indirect paths on past them: 5.8 ms.
#define VCPT_CACHE_MIN_SAMPLES 1.0
// The coarser cell behind a noisy one (decision 0105): this many levels wider along the surface. A read takes
// n / (n + handover) of a cell with n samples and the rest of the coarser one, the handover being the coarser cell's
// squared coefficient of variation over the contrast squared. A path whose footprint is too narrow for the coarser
// cell goes on past a cell with fewer samples than the minimum, to a vertex where it's wide enough.
#define VCPT_CACHE_COARSE_LEVELS 3
#define VCPT_CACHE_COARSE_CONTRAST 0.5
#define VCPT_CACHE_COARSE_MIN_SAMPLES 128.0
#define VCPT_CACHE_COARSE_SETTLE_FRAMES 32U // still frames over which reads fade off the coarser cell
// RestirParams::cacheCoarse's bit for thinning its training samples to the frame cap (decision 0230).
#define VCPT_CACHE_COARSE_THINNING_BIT 0x100U
// An entry's moments word y: frames without samples in bits 0 to 7 (up to VCPT_CACHE_STALE_FRAMES), its last frame's
// sample count over 2^VCPT_CACHE_FRAME_COUNT_SHIFT, rounded up (saturating at 255) in bits 8 to 15, and its age from
// bit 16. The count is of the samples that arrived: dropped at the cap or thinned, they count (passes.CacheResolve).
// Thinning keeps a sample with probability VCPT_CACHE_THIN_TARGET over that count where the count passed it.
#define VCPT_CACHE_FRAME_COUNT_SHIFT 6U
#define VCPT_CACHE_THIN_TARGET 640U
// The indirect path ends early (by its footprint) only where a cell's one value can stand for the vertex's reflected
// light: an entry holds one value per cell, not per direction, and a glossy lobe's light depends on where it's seen
// from (the mirror corridor's glossy wall). So only at vertices at least this rough (GGX α; roughness 0.55), or whose
// specular albedo is at most VCPT_CACHE_TERMINATION_SPECULAR of their albedo (a dielectric's coat over its diffuse
// light). Other vertices don't count against the bounce limit then, up to VCPT_CACHE_GLOSSY_VERTICES vertices in all,
// so glossy chains are traced through to a surface the cache can stand for. At the limit the path reads the cache
// anywhere but at a near-mirror, where it would otherwise lose its deeper light.
#define VCPT_CACHE_TERMINATION_ALPHA 0.3
#define VCPT_CACHE_TERMINATION_SPECULAR 0.25
#define VCPT_CACHE_GLOSSY_VERTICES 8U

// Words of the cache's per-frame statistics: live entries after the resolve, inserts that found their window full,
// samples written, training paths traced, entries whose frame count passed the cap, and the samples they dropped
// (whether coarse cells reach the cap, decision 0230).
#define VCPT_CACHE_STAT_LIVE 0U
#define VCPT_CACHE_STAT_OVERFLOWS 1U
#define VCPT_CACHE_STAT_SAMPLES 2U
#define VCPT_CACHE_STAT_PATHS 3U
#define VCPT_CACHE_STAT_CAPPED 4U
#define VCPT_CACHE_STAT_DROPPED 5U
#define VCPT_CACHE_STAT_WORDS 6U

#endif
