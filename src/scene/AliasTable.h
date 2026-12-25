#pragma once

// An alias table for O(1) sampling of a discrete distribution, built on the host and read by shaders through
// shared::GpuAliasBin (plan: Emissive triangle lighting › Light selection, the first stage).

#include "core/Error.h"
#include "shared/Scene.h"

#include <cstdint>
#include <span>
#include <vector>

namespace vcpt::scene {

// Bins for `weights` (non-negative, with a positive sum). Fails on an empty, negative, non-finite or all-zero list.
// Source: Vose, "A Linear Algorithm for Generating Random Numbers with a Given Distribution", IEEE TSE 17(9), 1991;
// pbrt-v4, AliasTable.
Result<std::vector<shared::GpuAliasBin>> buildAliasTable(std::span<const float> weights);

// The outcome for u in [0, 1): u · n picks a bin, and the remainder keeps it below q or takes its alias.
uint32_t sampleAliasTable(std::span<const shared::GpuAliasBin> bins, float u);

// Each outcome's exact probability under sampleAliasTable: (q_i + Σ over bins aliasing to i of (1 − q_j)) / n. It must
// equal the bins' pmf; tests check the construction this way.
std::vector<double> aliasTableProbabilities(std::span<const shared::GpuAliasBin> bins);

} // namespace vcpt::scene
