// The standard BSDF on the GPU (the design notes, "The BSDF" and "Tests"; decision 0013): the numerical
// white and gray furnace with the plan's Student t criterion and the tables' ε_LUT, reciprocity, and chi-square of the
// full lobe mix against its summed PDF.

#include "GhostingSuite.h"
#include "GpuContext.h"
#include "GpuKernels.h"
#include "common/BsdfReference.h"
#include "common/Statistics.h"
#include "renderer/BsdfTables.h"
#include "shared/BsdfTestStructs.h"
#include "shared/BsdfValidation.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace vcpt;
using shared::BsdfMaterialParams;
using vcpt::test::createKernel;
using vcpt::test::GpuContext;
using vcpt::test::readbackBuffer;
using vcpt::test::readBuffer;
using vcpt::test::requireOk;
using vcpt::test::runGpuTest;
using vcpt::test::runKernel;
using vcpt::test::uploadBuffer;

namespace {

constexpr double kPi = std::numbers::pi;

renderer::BsdfTables loadTables() {
    return requireOk(renderer::readBsdfTables(std::filesystem::path(VCPT_DATA_DIR) / "luts" / "bsdf_tables.bin"));
}

BsdfMaterialParams material(float3 baseColor, float metallic, float roughness, float ior = 1.5F,
                            float specularWeight = 1.0F, float3 f82Tint = float3{1.0F, 1.0F, 1.0F},
                            uint32_t validation = 0) {
    return {.baseColor = baseColor,
            .metallic = metallic,
            .roughness = roughness,
            .ior = ior,
            .specularWeight = specularWeight,
            .validation = validation,
            .f82Tint = f82Tint,
            .normalSpread = 0.0F,
            .sheenColor = float3{0.0F, 0.0F, 0.0F},
            .sheenRoughness = 0.0F,
            .anisotropy = 0.0F,
            .coatWeight = 0.0F,
            .coatRoughness = 0.0F,
            .pad0 = 0,
            .coatNormal = float3{0.0F, 0.0F, 1.0F},
            .pad1 = 0};
}

// A material under a clear coat (addCoat; KHR_materials_clearcoat), its normal tilted `tilt` radians toward +x.
BsdfMaterialParams withCoat(BsdfMaterialParams bsdf, float weight, float roughness, float tilt = 0.0F) {
    bsdf.coatWeight = weight;
    bsdf.coatRoughness = roughness;
    bsdf.coatNormal = float3{std::sin(tilt), 0.0F, std::cos(tilt)};
    return bsdf;
}

// A material with its specular lobes stretched along x (stretch; KHR_materials_anisotropy's strength).
BsdfMaterialParams withAnisotropy(BsdfMaterialParams bsdf, float strength) {
    bsdf.anisotropy = strength;
    return bsdf;
}

// A material with a sheen layer (addSheen) over it.
BsdfMaterialParams withSheen(BsdfMaterialParams bsdf, float3 color, float roughness) {
    bsdf.sheenColor = color;
    bsdf.sheenRoughness = roughness;
    return bsdf;
}

float3 viewDirection(double mu, double phi) {
    const double sinTheta = std::sqrt(std::max(0.0, 1.0 - (mu * mu)));
    return float3{static_cast<float>(sinTheta * std::cos(phi)), static_cast<float>(sinTheta * std::sin(phi)),
                  static_cast<float>(mu)};
}

// The GPU side of these tests: the tables uploaded once, and tests.BsdfStandard (or another kernel with its modes, such
// as tests.BsdfDielectric) run in any mode.
class StandardBsdfRunner {
public:
    explicit StandardBsdfRunner(GpuContext& gpu, const char* kernel = "tests.BsdfStandard")
        : m_gpu(gpu)
        , m_tables(loadTables())
        , m_tableBuffer(uploadBuffer(gpu, std::span<const float>(m_tables.gpuValues()), "bsdf tables"))
        , m_pipeline(createKernel(gpu, kernel)) {}
    StandardBsdfRunner(const StandardBsdfRunner&) = delete;
    StandardBsdfRunner& operator=(const StandardBsdfRunner&) = delete;
    StandardBsdfRunner(StandardBsdfRunner&&) = delete;
    StandardBsdfRunner& operator=(StandardBsdfRunner&&) = delete;
    ~StandardBsdfRunner() { m_gpu.resources->destroy(m_tableBuffer); }

    const renderer::BsdfTables& tables() const { return m_tables; }

    struct Run {
        uint32_t mode = 0;
        uint32_t count = 0;
        std::span<const float4> inputs;
        float3 wo{0.0F, 0.0F, 1.0F};
        uint32_t seed = 1;
        uint32_t samplesPerThread = 0;
        uint32_t phiCells = 0;
        uint32_t cosCells = 0;
        uint32_t subdivisions = 0;
    };

    std::vector<float4> run(const BsdfMaterialParams& bsdf, const Run& run) {
        const std::vector<float4> dummy(1);
        const rhi::BufferHandle inputBuffer =
            uploadBuffer(m_gpu, run.inputs.empty() ? std::span<const float4>(dummy) : run.inputs, "bsdf inputs");
        const rhi::BufferHandle outputBuffer = readbackBuffer(m_gpu, uint64_t{run.count} * sizeof(float4), "bsdf out");
        const shared::BsdfStandardTestParams params{
            .tables = m_tables.describe(m_gpu.resources->buffer(m_tableBuffer).address),
            .material = bsdf,
            .inputs = m_gpu.resources->buffer(inputBuffer).address,
            .outputs = m_gpu.resources->buffer(outputBuffer).address,
            .wo = run.wo,
            .mode = run.mode,
            .count = run.count,
            .seed = run.seed,
            .samplesPerThread = run.samplesPerThread,
            .phiCells = run.phiCells,
            .cosCells = run.cosCells,
            .subdivisions = run.subdivisions,
            .pad0 = 0,
            .pad1 = 0,
        };
        runKernel(m_gpu, m_pipeline, params, run.count, {m_tableBuffer, inputBuffer}, {outputBuffer});
        std::vector<float4> outputs = readBuffer<float4>(m_gpu, outputBuffer, run.count);
        m_gpu.resources->destroy(inputBuffer);
        m_gpu.resources->destroy(outputBuffer);
        return outputs;
    }

private:
    GpuContext& m_gpu;
    renderer::BsdfTables m_tables;
    rhi::BufferHandle m_tableBuffer;
    rhi::PipelineHandle m_pipeline;
};

// One furnace check's estimate: 32 replicate means of the albedo's luminance-free channels, and their summary.
struct FurnaceEstimate {
    float3 mean;
    float3 standardError;
};

constexpr uint32_t kReplicates = 32;
constexpr uint32_t kThreadsPerReplicate = 16;
constexpr uint32_t kSamplesPerThread = 256;

// Directional albedo estimates of one material at each of `mus` (azimuth `phi`), each from 32 independent replicates.
std::vector<FurnaceEstimate> albedos(StandardBsdfRunner& runner, const BsdfMaterialParams& bsdf,
                                     std::span<const double> mus, uint32_t seed, double phi = 0.7) {
    const uint32_t threadsPerCheck = kReplicates * kThreadsPerReplicate;
    std::vector<float4> inputs;
    inputs.reserve(mus.size() * threadsPerCheck);
    for (const double mu : mus) {
        const float3 wo = viewDirection(mu, phi);
        inputs.insert(inputs.end(), threadsPerCheck, float4{wo.x, wo.y, wo.z, 0.0F});
    }
    const std::vector<float4> sums = runner.run(bsdf, {.mode = VCPT_BSDF_TEST_ALBEDO,
                                                       .count = static_cast<uint32_t>(inputs.size()),
                                                       .inputs = inputs,
                                                       .seed = seed,
                                                       .samplesPerThread = kSamplesPerThread});
    std::vector<FurnaceEstimate> estimates;
    const double samplesPerReplicate = double{kThreadsPerReplicate} * kSamplesPerThread;
    for (size_t c = 0; c < mus.size(); ++c) {
        std::array<std::array<double, 3>, kReplicates> means{};
        for (uint32_t r = 0; r < kReplicates; ++r) {
            for (uint32_t t = 0; t < kThreadsPerReplicate; ++t) {
                const float4& sum = sums[(c * threadsPerCheck) + (size_t{r} * kThreadsPerReplicate) + t];
                means[r][0] += sum.x / samplesPerReplicate;
                means[r][1] += sum.y / samplesPerReplicate;
                means[r][2] += sum.z / samplesPerReplicate;
            }
        }
        std::array<double, 3> mean{};
        std::array<double, 3> error{};
        for (size_t k = 0; k < 3; ++k) {
            for (const auto& m : means) {
                mean[k] += m[k] / kReplicates;
            }
            double variance = 0.0;
            for (const auto& m : means) {
                variance += (m[k] - mean[k]) * (m[k] - mean[k]);
            }
            error[k] = std::sqrt(variance / (kReplicates - 1) / kReplicates);
        }
        estimates.push_back(
            {.mean = float3{static_cast<float>(mean[0]), static_cast<float>(mean[1]), static_cast<float>(mean[2])},
             .standardError =
                 float3{static_cast<float>(error[0]), static_cast<float>(error[1]), static_cast<float>(error[2])}});
    }
    return estimates;
}

// The furnace's view cosines: head on to 88 degrees.
constexpr std::array kFurnaceMus = {1.0, 0.8, 0.6, 0.4, 0.25, 0.1, 0.035};

} // namespace

TEST_CASE("the standard BSDF passes the numerical white furnace: albedo 1 at every angle and roughness") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        const float3 white{1.0F, 1.0F, 1.0F};
        // White metal (F0 = 1, no edge tint), and a dielectric specular layer over a white base at specular weights
        // 0, 0.5 and 1 with glass's IOR, plus water's and diamond's at full weight.
        struct Family {
            const char* name;
            float metallic;
            float ior;
            float specularWeight;
        };
        const std::array families = {
            Family{.name = "white metal", .metallic = 1.0F, .ior = 1.5F, .specularWeight = 1.0F},
            Family{.name = "dielectric, weight 0", .metallic = 0.0F, .ior = 1.5F, .specularWeight = 0.0F},
            Family{.name = "dielectric, weight 0.5", .metallic = 0.0F, .ior = 1.5F, .specularWeight = 0.5F},
            Family{.name = "dielectric, weight 1", .metallic = 0.0F, .ior = 1.5F, .specularWeight = 1.0F},
            Family{.name = "water over white", .metallic = 0.0F, .ior = 1.33F, .specularWeight = 1.0F},
            Family{.name = "diamond over white", .metallic = 0.0F, .ior = 2.42F, .specularWeight = 1.0F},
        };
        constexpr uint32_t kRoughnessSteps = 11;
        const auto checks = static_cast<uint32_t>(families.size() * kRoughnessSteps * kFurnaceMus.size());
        // Plan, Testing › Furnace tests: a 0.1% chance of any false failure across every check of the run.
        const double quantile = vcpt::test::furnaceQuantile(1e-3, checks, kReplicates);
        // float32 sums and estimates; see the weak furnace test.
        constexpr double kFloatTolerance = 1e-5;
        double worst = 0.0;
        uint32_t seed = 100;
        for (const Family& family : families) {
            for (uint32_t step = 0; step < kRoughnessSteps; ++step) {
                const float roughness = static_cast<float>(step) / (kRoughnessSteps - 1);
                const BsdfMaterialParams bsdf =
                    material(white, family.metallic, roughness, family.ior, family.specularWeight);
                const std::vector<FurnaceEstimate> estimates = albedos(runner, bsdf, kFurnaceMus, seed++);
                for (size_t c = 0; c < kFurnaceMus.size(); ++c) {
                    CAPTURE(family.name);
                    CAPTURE(roughness);
                    CAPTURE(kFurnaceMus[c]);
                    const double tolerance = runner.tables().record().toleranceAt(kFurnaceMus[c]) + kFloatTolerance;
                    // A white BSDF reflects the same in every channel; check the first, and that the others agree.
                    const double mean = estimates[c].mean.x;
                    const double error = estimates[c].standardError.x;
                    CAPTURE(mean);
                    CAPTURE(error);
                    CHECK(std::abs(mean - 1.0) <= (quantile * error) + tolerance);
                    CHECK(estimates[c].mean.y == doctest::Approx(mean).epsilon(1e-6));
                    CHECK(estimates[c].mean.z == doctest::Approx(mean).epsilon(1e-6));
                    worst = std::max(worst, std::abs(mean - 1.0));
                }
            }
        }
        MESSAGE("white furnace: ", checks, " checks, t bound ", quantile, " standard errors, worst |albedo - 1| ",
                worst);
    });
}

// An anisotropic lobe's energy (stretch; KHR_materials_anisotropy; M10 step 6), seen from along, between and across the
// stretch. White metal reflects 1 within the two-alpha table's own tolerance: one isotropic alpha, the geometric mean,
// lost up to 46% of its light. The dielectric layer over white estimates its albedo from the isotropic table
// (StandardBsdf's layerAlbedo), so it is held to what that estimate measured (2026-12-18: 0.979 to 1.059 at mu 0.035
// and 0.1, 0.990 to 1.013 at 0.25 and up, the worst across a full-strength stretch), not to a table's tolerance.
TEST_CASE("the standard BSDF's anisotropic lobes pass the white furnace along and across their stretch") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        const std::array roughnesses = {0.1F, 0.3F, 0.5F, 0.7F};
        const std::array strengths = {0.3F, 0.6F, 1.0F};
        const std::array azimuths = {0.0, 0.25 * kPi, 0.5 * kPi};
        const auto checks =
            static_cast<uint32_t>(2 * roughnesses.size() * strengths.size() * azimuths.size() * kFurnaceMus.size());
        const double quantile = vcpt::test::furnaceQuantile(1e-3, checks, kReplicates);
        uint32_t seed = 4000;
        std::array<double, 2> worst{};
        for (const bool metal : {true, false}) {
            for (const float roughness : roughnesses) {
                for (const float strength : strengths) {
                    for (const double phi : azimuths) {
                        const BsdfMaterialParams bsdf =
                            withAnisotropy(material({1.0F, 1.0F, 1.0F}, metal ? 1.0F : 0.0F, roughness), strength);
                        const std::vector<FurnaceEstimate> estimates = albedos(runner, bsdf, kFurnaceMus, seed++, phi);
                        for (size_t c = 0; c < kFurnaceMus.size(); ++c) {
                            const double mu = kFurnaceMus[c];
                            CAPTURE(metal);
                            CAPTURE(roughness);
                            CAPTURE(strength);
                            CAPTURE(phi);
                            CAPTURE(mu);
                            const double mean = estimates[c].mean.x;
                            const double tolerance = metal ? runner.tables().record().anisotropicToleranceAt(mu)
                                                           : (mu < 0.2 ? 0.065 : 0.015);
                            CAPTURE(mean);
                            CHECK(std::abs(mean - 1.0) <= (quantile * estimates[c].standardError.x) + tolerance);
                            worst[metal ? 0 : 1] = std::max(worst[metal ? 0 : 1], std::abs(mean - 1.0));
                        }
                    }
                }
            }
        }
        MESSAGE("anisotropic white furnace: ", checks, " checks, worst |albedo - 1| metal ", worst[0], ", dielectric ",
                worst[1]);
    });
}

// The clear coat (M10 step 6; addCoat): over a BSDF that passes the white furnace it keeps the albedo at 1, since its
// lobe reflects exactly the share of light the layers below lose, smooth (a delta) or rough. Over black it reflects
// that share alone, weight times Schlick's Fresnel at the view.
TEST_CASE("the clear coat reflects its Fresnel share, and over a white BSDF keeps the white furnace's 1") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        const float3 black{0.0F, 0.0F, 0.0F};
        const float3 white{1.0F, 1.0F, 1.0F};
        const std::array coatRoughnesses = {0.0F, 0.1F, 0.4F, 0.8F};
        const std::array weights = {0.5F, 1.0F};
        const auto checks = static_cast<uint32_t>(coatRoughnesses.size() * weights.size() * kFurnaceMus.size() * 3);
        const double quantile = vcpt::test::furnaceQuantile(1e-3, checks, kReplicates);
        uint32_t seed = 5000;
        double worst = 0.0;
        for (const float coatRoughness : coatRoughnesses) {
            CAPTURE(coatRoughness);
            for (const float weight : weights) {
                CAPTURE(weight);
                const std::vector<FurnaceEstimate> alone =
                    albedos(runner, withCoat(material(black, 0.0F, 0.5F, 1.5F, 0.0F), weight, coatRoughness),
                            kFurnaceMus, seed++);
                const std::vector<FurnaceEstimate> overDiffuse =
                    albedos(runner, withCoat(material(white, 0.0F, 0.4F, 1.5F, 1.0F), weight, coatRoughness),
                            kFurnaceMus, seed++);
                const std::vector<FurnaceEstimate> overMetal =
                    albedos(runner, withCoat(material(white, 1.0F, 0.4F, 1.5F, 1.0F), weight, coatRoughness),
                            kFurnaceMus, seed++);
                for (size_t c = 0; c < kFurnaceMus.size(); ++c) {
                    CAPTURE(kFurnaceMus[c]);
                    const double share = weight * (0.04 + (0.96 * std::pow(1.0 - kFurnaceMus[c], 5.0)));
                    const double tolerance = runner.tables().record().toleranceAt(kFurnaceMus[c]) + 1e-4;
                    CAPTURE(share);
                    CAPTURE(alone[c].mean.x);
                    CHECK(std::abs(alone[c].mean.x - share) <=
                          (quantile * alone[c].standardError.x) + (share * tolerance) + 1e-6);
                    for (const FurnaceEstimate& over : {overDiffuse[c], overMetal[c]}) {
                        CAPTURE(over.mean.x);
                        CHECK(std::abs(over.mean.x - 1.0) <= (quantile * over.standardError.x) + tolerance);
                        worst = std::max(worst, std::abs(over.mean.x - 1.0));
                    }
                }
            }
        }
        MESSAGE("a clear coat over white: worst |albedo - 1| ", worst);
    });
}

// The sheen layer (M10 step 5, decision 0192; bsdf.Sheen). Alone (a black base without specular), its albedo is the
// table's R(μo) times its color: its sampling draws its density exactly, so this checks that eval, pdf and sample agree
// and that the table reaches the GPU as the host reads it. Over a BSDF that passes the white furnace, white sheen keeps
// the albedo at 1: R + (1 − R) × 1, so the scale of the layers below and the lobe choice's mixture are exact too.
TEST_CASE("the sheen layer reflects its tabulated albedo, and over a white BSDF keeps the white furnace's 1") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        const float3 black{0.0F, 0.0F, 0.0F};
        const float3 white{1.0F, 1.0F, 1.0F};
        // Whole 127ths and 255ths: StandardBsdf keeps the sheen's color as 7-bit unorms, its roughness as an 8-bit one.
        const float3 tint{102.0F / 127.0F, 76.0F / 127.0F, 25.0F / 127.0F};
        const std::array sheenRoughnesses = {0.2F, 0.4F, 0.6F, 0.8F, 1.0F}; // whole 255ths too
        const auto checks = static_cast<uint32_t>(sheenRoughnesses.size() * kFurnaceMus.size() * 3);
        const double quantile = vcpt::test::furnaceQuantile(1e-3, checks, kReplicates);
        constexpr double kFloatTolerance = 1e-4; // float table reads and interpolation against the host's double
        uint32_t seed = 900;
        double worstWhite = 0.0;
        for (const float sheenRoughness : sheenRoughnesses) {
            CAPTURE(sheenRoughness);
            // Alone, tinted.
            const std::vector<FurnaceEstimate> alone = albedos(
                runner, withSheen(material(black, 0.0F, 0.5F, 1.5F, 0.0F), tint, sheenRoughness), kFurnaceMus, seed++);
            for (size_t c = 0; c < kFurnaceMus.size(); ++c) {
                CAPTURE(kFurnaceMus[c]);
                const std::array<double, 3> ltc = renderer::BsdfTables::sheen(kFurnaceMus[c], sheenRoughness);
                // Cycles' cut (bsdf.Sheen's kSheenMinimum): no layer where a or R is under 1e-5.
                const double albedo = std::abs(ltc[0]) < 1e-5 || ltc[2] < 1e-5 ? 0.0 : ltc[2];
                CAPTURE(albedo);
                CAPTURE(alone[c].mean.x);
                CHECK(std::abs(alone[c].mean.x - (tint.x * albedo)) <=
                      (quantile * alone[c].standardError.x) + kFloatTolerance);
                CHECK(std::abs(alone[c].mean.z - (tint.z * albedo)) <=
                      (quantile * alone[c].standardError.z) + kFloatTolerance);
            }
            // White, over the white furnace's dielectric over a white base and over white metal.
            for (const float metallic : {0.0F, 1.0F}) {
                CAPTURE(metallic);
                const std::vector<FurnaceEstimate> over =
                    albedos(runner, withSheen(material(white, metallic, 0.4F, 1.5F, 1.0F), white, sheenRoughness),
                            kFurnaceMus, seed++);
                for (size_t c = 0; c < kFurnaceMus.size(); ++c) {
                    CAPTURE(kFurnaceMus[c]);
                    CAPTURE(over[c].mean.x);
                    const double tolerance = runner.tables().record().toleranceAt(kFurnaceMus[c]) + kFloatTolerance;
                    CHECK(std::abs(over[c].mean.x - 1.0) <= (quantile * over[c].standardError.x) + tolerance);
                    worstWhite = std::max(worstWhite, std::abs(over[c].mean.x - 1.0));
                }
            }
        }
        MESSAGE("sheen over white: worst |albedo - 1| ", worstWhite);
    });
}

TEST_CASE("the standard BSDF passes the numerical gray furnace: a 0.5 base without specular reflects 0.5") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        const float3 gray{0.5F, 0.5F, 0.5F};
        const double quantile =
            vcpt::test::furnaceQuantile(1e-3, static_cast<uint32_t>(kFurnaceMus.size() * 3), kReplicates);
        for (const float roughness : {0.0F, 0.5F, 1.0F}) {
            const std::vector<FurnaceEstimate> estimates =
                albedos(runner, material(gray, 0.0F, roughness, 1.5F, 0.0F), kFurnaceMus, 7);
            for (size_t c = 0; c < kFurnaceMus.size(); ++c) {
                CAPTURE(roughness);
                CAPTURE(kFurnaceMus[c]);
                CAPTURE(estimates[c].mean.x);
                // Lambertian, so no table and no rounding beyond float sums.
                CHECK(std::abs(estimates[c].mean.x - 0.5) <= (quantile * estimates[c].standardError.x) + 1e-6);
            }
        }
    });
}

namespace {

// The directional albedo of the uncompensated single-scattering GGX lobe with F = 1, by quadrature over reflected
// directions in double precision: ∫ D(h) G(wo, wi) / (4 cos θo) dωi with dωi = d(cos θi) dφi. Over wi the horizon is
// the domain's edge; over microfacet normals it would cut through the domain, a jump adaptive Simpson misses. The
// ranges break around the mirror direction, where D peaks. The masking term is the separable G1(wo) G1(wi) or the
// height-correlated G2.
double uncompensatedAlbedo(double mu, double phi, double alpha, bool separable) {
    using namespace vcpt::test::reference;
    const double sinTheta = std::sqrt(1.0 - (mu * mu));
    const Direction wo{.x = sinTheta * std::cos(phi), .y = sinTheta * std::sin(phi), .z = mu};
    const auto integrand = [&](double cosine, double azimuth) {
        const double sine = std::sqrt(std::max(0.0, 1.0 - (cosine * cosine)));
        const Direction wi{.x = sine * std::cos(azimuth), .y = sine * std::sin(azimuth), .z = cosine};
        Direction h{.x = wo.x + wi.x, .y = wo.y + wi.y, .z = wo.z + wi.z};
        const double length = std::sqrt((h.x * h.x) + (h.y * h.y) + (h.z * h.z));
        if (!(length > 0.0) || cosine <= 0.0) {
            return 0.0;
        }
        h = {.x = h.x / length, .y = h.y / length, .z = h.z / length};
        const double masking = separable ? ggxG1(wo, alpha) * ggxG1(wi, alpha) : ggxG2(wo, wi, alpha);
        return ggxD(h, alpha) * masking / (4.0 * wo.z);
    };
    const auto split = [&](const std::function<double(double)>& f, double low, double high, double peak,
                           double epsilon) {
        std::vector<double> breaks = {low, high};
        for (const double offset : {-4.0 * alpha, -alpha, 0.0, alpha, 4.0 * alpha}) {
            if (peak + offset > low && peak + offset < high) {
                breaks.push_back(peak + offset);
            }
        }
        std::ranges::sort(breaks);
        double sum = 0.0;
        for (size_t i = 0; i + 1 < breaks.size(); ++i) {
            sum += integrate(f, breaks[i], breaks[i + 1], epsilon);
        }
        return sum;
    };
    // The mirror direction has cos θi = mu and azimuth phi + π.
    return split(
        [&](double cosine) {
            return split([&](double azimuth) { return integrand(cosine, azimuth); }, phi, phi + (2.0 * kPi), phi + kPi,
                         1e-10);
        },
        0.0, 1.0, mu, 1e-9);
}

} // namespace

// The cross-validation switches (decision 0017) turn the white conductor into Mitsuba 3's roughconductor with F = 1:
// separable masking and no compensation. Its albedo must then be the plain single-scattering integral with the
// separable term, which is measurably below the height-correlated one, and below 1.
TEST_CASE("with the validation switches, the conductor reflects as the uncompensated separable GGX lobe") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        const std::array roughnesses = {0.3F, 0.5F, 0.7F, 1.0F};
        const std::array mus = {1.0, 0.6, 0.25, 0.1};
        const auto checks = static_cast<uint32_t>(roughnesses.size() * mus.size());
        const double quantile = vcpt::test::furnaceQuantile(1e-3, checks, kReplicates);
        // float32 sums, and the quadrature's tolerance.
        constexpr double kTolerance = 1e-5;
        uint32_t seed = 900;
        for (const float roughness : roughnesses) {
            const double alpha = double{roughness} * roughness;
            const BsdfMaterialParams bsdf = material(float3{1.0F, 1.0F, 1.0F}, 1.0F, roughness, 1.5F, 1.0F,
                                                     float3{1.0F, 1.0F, 1.0F}, VCPT_BSDF_VALIDATION_MITSUBA);
            const std::vector<FurnaceEstimate> estimates = albedos(runner, bsdf, mus, seed++);
            for (size_t c = 0; c < mus.size(); ++c) {
                const double separable = uncompensatedAlbedo(mus[c], 0.7, alpha, true);
                const double correlated = uncompensatedAlbedo(mus[c], 0.7, alpha, false);
                const double mean = estimates[c].mean.x;
                const double error = estimates[c].standardError.x;
                CAPTURE(roughness);
                CAPTURE(mus[c]);
                CAPTURE(mean);
                CAPTURE(error);
                CAPTURE(separable);
                CAPTURE(correlated);
                CHECK(std::abs(mean - separable) <= (quantile * error) + kTolerance);
                // Separable masking shadows at least as much as height-correlated (equally head on, where G1(wo) is
                // 1): without compensation, energy is lost.
                CHECK(separable <= correlated + 1e-9);
                CHECK(mean < 1.0);
            }
        }
        // The switch is visible where masking matters most: rough and grazing.
        const BsdfMaterialParams rough = material(float3{1.0F, 1.0F, 1.0F}, 1.0F, 1.0F, 1.5F, 1.0F,
                                                  float3{1.0F, 1.0F, 1.0F}, VCPT_BSDF_VALIDATION_MITSUBA);
        const std::array grazing = {0.1};
        const FurnaceEstimate estimate = albedos(runner, rough, grazing, 999).front();
        const double correlated = uncompensatedAlbedo(0.1, 0.7, 1.0, false);
        CAPTURE(estimate.mean.x);
        CAPTURE(correlated);
        CHECK(correlated - estimate.mean.x > quantile * estimate.standardError.x);
    });
}

TEST_CASE("the standard BSDF is reciprocal: eval(wi, wo) = eval(wo, wi)") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        std::mt19937 random(11);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        const auto direction = [&] {
            return viewDirection(0.02 + (0.98 * unit(random)), 2.0 * kPi * unit(random));
        };
        const std::array materials = {
            material({1.0F, 0.8F, 0.3F}, 1.0F, 0.3F, 1.5F, 1.0F, {0.9F, 0.7F, 0.6F}),
            material({0.6F, 0.2F, 0.1F}, 0.0F, 0.0F, 1.5F, 1.0F),
            material({0.3F, 0.5F, 0.9F}, 0.0F, 0.7F, 2.0F, 0.6F),
            material({0.8F, 0.8F, 0.8F}, 0.4F, 1.0F, 1.33F, 1.0F),
            // Anisotropic: metal, and a mix whose dielectric layer estimates its albedo per direction.
            withAnisotropy(material({1.0F, 0.8F, 0.3F}, 1.0F, 0.3F, 1.5F, 1.0F, {0.9F, 0.7F, 0.6F}), 0.8F),
            withAnisotropy(material({0.8F, 0.8F, 0.8F}, 0.4F, 0.4F, 1.5F, 1.0F), 0.6F),
        };
        for (const BsdfMaterialParams& bsdf : materials) {
            std::vector<float4> inputs;
            for (int k = 0; k < 2000; ++k) {
                const float3 a = direction();
                const float3 b = direction();
                inputs.push_back(float4{a.x, a.y, a.z, 0.0F});
                inputs.push_back(float4{b.x, b.y, b.z, 0.0F});
                inputs.push_back(float4{b.x, b.y, b.z, 0.0F});
                inputs.push_back(float4{a.x, a.y, a.z, 0.0F});
            }
            const std::vector<float4> values =
                runner.run(bsdf, {.mode = VCPT_BSDF_TEST_EVAL, .count = 4000, .inputs = inputs});
            for (size_t k = 0; k < 4000; k += 2) {
                const float4& forward = values[k];
                const float4& backward = values[k + 1];
                CAPTURE(k);
                CHECK(std::isfinite(forward.x));
                CHECK(forward.x >= 0.0F);
                CHECK(std::abs(forward.x - backward.x) <= (1e-4F * std::abs(forward.x)) + 1e-6F);
                CHECK(std::abs(forward.y - backward.y) <= (1e-4F * std::abs(forward.y)) + 1e-6F);
                CHECK(std::abs(forward.z - backward.z) <= (1e-4F * std::abs(forward.z)) + 1e-6F);
            }
        }
    });
}

// Decision 0096: below the smooth cutoff (raw alpha 1e-3, roughness about 0.032) the specular lobes are one delta.
// A smooth metal samples only the mirror direction, each sample flagged; a smooth dielectric layer over a diffuse base
// samples the mirror direction (flagged) or its cosine lobe (not); neither evaluates the mirror direction to more than
// its diffuse part, so eval and pdf never see the delta. Just above the cutoff (roughness 0.04) nothing is a delta.
TEST_CASE("a smooth BSDF's specular lobe is a delta: sampled only in the mirror direction, never evaluated") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        constexpr uint32_t kSamples = 1U << 14U;
        const float3 wo = viewDirection(0.6, 0.7);
        const float3 mirror{-wo.x, -wo.y, wo.z};
        const auto isMirror = [&](const float4& s) {
            return std::abs(s.x - mirror.x) < 1e-5F && std::abs(s.y - mirror.y) < 1e-5F &&
                   std::abs(s.z - mirror.z) < 1e-5F;
        };
        const auto deltaShare = [&](const BsdfMaterialParams& bsdf, bool& mirrorWhenDelta) {
            const std::vector<float4> samples =
                runner.run(bsdf, {.mode = VCPT_BSDF_TEST_SAMPLE, .count = kSamples, .wo = wo, .seed = 7});
            uint32_t delta = 0;
            mirrorWhenDelta = true;
            for (const float4& s : samples) {
                if (s.w == 2.0F) {
                    ++delta;
                    mirrorWhenDelta = mirrorWhenDelta && isMirror(s);
                }
            }
            return static_cast<double>(delta) / kSamples;
        };
        bool mirrored = false;
        CHECK(deltaShare(material({0.9F, 0.8F, 0.7F}, 1.0F, 0.0F), mirrored) == 1.0);
        CHECK(mirrored);
        const double layered = deltaShare(material({0.5F, 0.5F, 0.5F}, 0.0F, 0.0F, 1.5F, 1.0F), mirrored);
        MESSAGE("smooth dielectric over a 0.5 base: ", layered, " of samples delta");
        CHECK(layered > 0.0);
        CHECK(layered < 1.0);
        CHECK(mirrored);
        CHECK(deltaShare(material({0.9F, 0.8F, 0.7F}, 1.0F, 0.04F), mirrored) == 0.0);
        CHECK(deltaShare(material({0.5F, 0.5F, 0.5F}, 0.0F, 0.04F, 1.5F, 1.0F), mirrored) == 0.0);

        // The mirror direction evaluates to the diffuse base alone: 0 for the metal, the cosine lobe's for the layer.
        const std::array inputs = {float4{mirror.x, mirror.y, mirror.z, 0.0F}, float4{wo.x, wo.y, wo.z, 0.0F}};
        const float4 metal = runner.run(material({0.9F, 0.8F, 0.7F}, 1.0F, 0.0F),
                                        {.mode = VCPT_BSDF_TEST_EVAL, .count = 1, .inputs = inputs})[0];
        CHECK(metal.x == 0.0F);
        CHECK(metal.y == 0.0F);
        CHECK(metal.z == 0.0F);
        CHECK(metal.w == 0.0F);
        const float4 layer = runner.run(material({0.5F, 0.5F, 0.5F}, 0.0F, 0.0F, 1.5F, 1.0F),
                                        {.mode = VCPT_BSDF_TEST_EVAL, .count = 1, .inputs = inputs})[0];
        const float4 diffuseOnly = runner.run(material({0.5F, 0.5F, 0.5F}, 0.0F, 0.0F, 1.5F, 0.0F),
                                              {.mode = VCPT_BSDF_TEST_EVAL, .count = 1, .inputs = inputs})[0];
        MESSAGE("smooth layer at the mirror direction: f ", layer.x, ", pdf ", layer.w, "; without the layer f ",
                diffuseOnly.x);
        CHECK(layer.x > 0.0F);
        CHECK(layer.x < diffuseOnly.x); // the layer takes its share from the base, and adds no peak
        CHECK(layer.w > 0.0F);
        CHECK(layer.w < static_cast<float>(mirror.z / kPi));
    });
}

TEST_CASE("the standard BSDF's samples follow its summed PDF, mixed and lobe by lobe (chi-square, PDF integral)") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        constexpr uint32_t kSamples = 1U << 20U;
        constexpr uint32_t kPhiCells = 160;
        constexpr uint32_t kCosCells = 80;
        constexpr size_t kCells = size_t{kPhiCells} * kCosCells;
        // 64 × 64 composite Simpson per cell, one GPU thread per row. The summed PDF jumps at the horizon and peaks at
        // low roughness, and expected counts converge slowly: at 8 × 8, 3 of 12 early cases failed (p down to 2e-5); at
        // 16 × 16 the smallest p was 0.0016, at 32 × 32 0.006. With bounded VNDF sampling, glossy metal seen at 87
        // degrees gave p = 1.3e-4 at 32 × 32 and 0.0099 at 64 × 64. About 10 s for every case.
        constexpr uint32_t kSubdivisions = 64;
        constexpr size_t kSimpsonRows = kSubdivisions + 1;
        const std::array materials = {
            // Mixes.
            material({0.5F, 0.5F, 0.5F}, 0.0F, 0.4F, 1.5F, 1.0F),
            material({0.2F, 0.6F, 0.3F}, 0.5F, 0.7F, 1.8F, 0.7F),
            material({0.9F, 0.9F, 0.9F}, 0.0F, 1.0F, 1.33F, 1.0F),
            // One lobe family each: tinted metal; the dielectric specular layer over a black base; the diffuse base
            // without specular.
            material({1.0F, 0.8F, 0.3F}, 1.0F, 0.5F, 1.5F, 1.0F, {0.9F, 0.7F, 0.6F}),
            material({0.0F, 0.0F, 0.0F}, 0.0F, 0.3F, 1.5F, 1.0F),
            material({0.7F, 0.4F, 0.2F}, 0.0F, 0.5F, 1.5F, 0.0F),
            // Glossy metal (α = 0.0625), as smooth as the grid resolves; the weak furnace and the value tests cover
            // the roughness floor.
            material({0.95F, 0.95F, 0.95F}, 1.0F, 0.25F, 1.5F, 1.0F),
            // Sheen (decision 0192): alone, and over a mix, as the Backrooms' ceiling tiles.
            withSheen(material({0.0F, 0.0F, 0.0F}, 0.0F, 0.5F, 1.5F, 0.0F), {1.0F, 1.0F, 1.0F}, 0.3F),
            withSheen(material({0.6F, 0.6F, 0.55F}, 0.0F, 0.8F, 1.5F, 1.0F), {1.0F, 1.0F, 1.0F}, 0.5F),
            // Anisotropic (M10 step 6): metal, and a mix.
            withAnisotropy(material({0.95F, 0.95F, 0.95F}, 1.0F, 0.4F, 1.5F, 1.0F), 0.7F),
            withAnisotropy(material({0.5F, 0.3F, 0.2F}, 0.3F, 0.5F, 1.5F, 1.0F), 0.5F),
            // A clear coat (M10 step 6): over a mix, about a normal of its own, and under sheen.
            withCoat(material({0.5F, 0.1F, 0.1F}, 0.5F, 0.6F, 1.5F, 1.0F), 1.0F, 0.3F),
            withCoat(material({0.3F, 0.3F, 0.3F}, 1.0F, 0.7F, 1.5F, 1.0F), 1.0F, 0.35F, 0.3F),
            withSheen(withCoat(material({0.2F, 0.3F, 0.4F}, 0.0F, 0.8F, 1.5F, 1.0F), 0.8F, 0.5F), {0.5F, 0.5F, 0.5F},
                      0.5F),
        };
        const std::array viewDegrees = {20.0, 60.0, 80.0, 87.0};
        const double level = vcpt::test::sidakLevel(0.01, static_cast<uint32_t>(materials.size() * viewDegrees.size()));
        uint32_t seed = 3;
        for (size_t m = 0; m < materials.size(); ++m) {
            for (const double degrees : viewDegrees) {
                CAPTURE(m);
                CAPTURE(degrees);
                const float3 wo = viewDirection(std::cos(degrees * kPi / 180.0), 0.3);
                const std::vector<float4> samples = runner.run(
                    materials[m], {.mode = VCPT_BSDF_TEST_SAMPLE, .count = kSamples, .wo = wo, .seed = seed++});
                const std::vector<float4> rows =
                    runner.run(materials[m], {.mode = VCPT_BSDF_TEST_PDF_GRID,
                                              .count = static_cast<uint32_t>(kCells * kSimpsonRows),
                                              .wo = wo,
                                              .phiCells = kPhiCells,
                                              .cosCells = kCosCells,
                                              .subdivisions = kSubdivisions});
                std::vector<double> observed(kCells, 0.0);
                size_t nonFinite = 0;
                size_t accepted = 0;
                for (const float4& s : samples) {
                    accepted += s.w != 0.0F ? 1 : 0;
                    if (s.w == 0.0F) {
                        continue; // rejected: below the horizon, which the summed PDF's missing mass accounts for
                    }
                    if (!std::isfinite(s.x) || !std::isfinite(s.y) || !std::isfinite(s.z)) {
                        ++nonFinite;
                        continue;
                    }
                    const double phi = std::atan2(s.y, s.x);
                    const auto i =
                        std::min(static_cast<uint32_t>((phi + kPi) / (2.0 * kPi) * kPhiCells), kPhiCells - 1);
                    const auto j =
                        std::min(static_cast<uint32_t>((std::clamp(static_cast<double>(s.z), -1.0, 1.0) + 1.0) / 2.0 *
                                                       kCosCells),
                                 kCosCells - 1);
                    observed[(size_t{j} * kPhiCells) + i] += 1.0;
                }
                std::vector<double> expected;
                expected.reserve(kCells);
                double total = 0.0;
                for (size_t cell = 0; cell < kCells; ++cell) {
                    double probability = 0.0;
                    for (size_t a = 0; a < kSimpsonRows; ++a) {
                        probability += rows[(cell * kSimpsonRows) + a].x;
                    }
                    total += probability;
                    expected.push_back(probability * kSamples);
                }
                // PDF integral (plan: BSDF unit tests): the PDF covers the upper hemisphere and loses exactly the
                // reflections that leave below it, so it integrates to the sampler's acceptance rate, within the
                // binomial noise of 2^20 samples (5 standard deviations) and the cell integration.
                const double acceptance = static_cast<double>(accepted) / kSamples;
                CAPTURE(total);
                CAPTURE(acceptance);
                CHECK(total <= 1.0 + 2e-3);
                CHECK(std::abs(total - acceptance) <=
                      (5.0 * std::sqrt(acceptance * (1.0 - acceptance) / kSamples)) + 2e-3);
                CHECK(nonFinite == 0);
                const vcpt::test::ChiSquareResult result = vcpt::test::chiSquareTest(observed, expected, level);
                INFO(result.message);
                CHECK_FALSE(result.rejected);
            }
        }
    });
}

TEST_CASE("the standard BSDF never reflects more than it receives, for colored and partly metallic materials") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        std::mt19937 random(23);
        std::uniform_real_distribution<float> unit(0.0F, 1.0F);
        std::mt19937 sheenRandom(29);
        std::uniform_real_distribution<float> sheenUnit(0.0F, 1.0F);
        constexpr int kMaterials = 24;
        const auto checks = static_cast<uint32_t>(kMaterials * kFurnaceMus.size());
        // One-sided: the albedo may fall short of 1 (absorption), never exceed it.
        const double quantile = vcpt::test::furnaceQuantile(2e-3, checks, kReplicates);
        double highest = 0.0;
        for (int m = 0; m < kMaterials; ++m) {
            const float3 baseColor{unit(random), unit(random), unit(random)};
            const float3 tint{unit(random), unit(random), unit(random)};
            const float metallic = std::array{0.0F, 0.5F, 1.0F, unit(random)}[m % 4];
            const float roughness = m % 6 == 0 ? 0.0F : unit(random);
            const float ior = 1.0F + (2.5F * unit(random)); // beyond the tables' range on both sides
            BsdfMaterialParams bsdf = material(baseColor, metallic, roughness, ior, unit(random), tint);
            if (m % 3 == 1) {
                // Sheen over a third of them (decision 0192), from its own generator so the others stay as they were.
                bsdf = withSheen(bsdf, {sheenUnit(sheenRandom), sheenUnit(sheenRandom), sheenUnit(sheenRandom)},
                                 sheenUnit(sheenRandom));
            }
            const std::vector<FurnaceEstimate> estimates = albedos(runner, bsdf, kFurnaceMus, 500 + m);
            for (size_t c = 0; c < kFurnaceMus.size(); ++c) {
                CAPTURE(m);
                CAPTURE(kFurnaceMus[c]);
                const double tolerance = runner.tables().record().toleranceAt(kFurnaceMus[c]) + 1e-5;
                for (const auto& [mean, error] : {std::pair{estimates[c].mean.x, estimates[c].standardError.x},
                                                  std::pair{estimates[c].mean.y, estimates[c].standardError.y},
                                                  std::pair{estimates[c].mean.z, estimates[c].standardError.z}}) {
                    CAPTURE(mean);
                    CHECK(std::isfinite(mean));
                    CHECK(mean >= 0.0F);
                    CHECK(mean <= 1.0 + (quantile * error) + tolerance);
                    highest = std::max(highest, static_cast<double>(mean));
                }
            }
        }
        MESSAGE("albedo bound: ", checks, " checks, highest albedo ", highest);
    });
}

TEST_CASE("the standard BSDF stays finite and non-negative at every edge of its parameters") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        // Directions from exactly grazing to head on, at a few azimuths, above and below the surface.
        std::vector<float3> directions;
        for (const double mu : {-0.5, 0.0, 1e-7, 1e-4, 1e-2, 0.3, 0.9, 1.0}) {
            for (const double phi : {0.0, 1.3, 4.0}) {
                directions.push_back(viewDirection(mu, phi));
                if (mu < 0.0) {
                    directions.back().z = static_cast<float>(mu);
                }
            }
        }
        std::vector<float4> pairs;
        for (const float3& wi : directions) {
            for (const float3& wo : directions) {
                pairs.push_back(float4{wi.x, wi.y, wi.z, 0.0F});
                pairs.push_back(float4{wo.x, wo.y, wo.z, 0.0F});
            }
        }
        const auto pairCount = static_cast<uint32_t>(pairs.size() / 2);
        std::vector<float4> sampleViews;
        for (const float3& wo : directions) {
            sampleViews.insert(sampleViews.end(), 16, float4{wo.x, wo.y, wo.z, 0.0F});
        }
        size_t materials = 0;
        size_t failures = 0;
        for (const float roughness : {0.0F, 1e-4F, 0.0447F, 0.5F, 1.0F}) {
            for (const float ior : {1.0F, 1.25F, 1.5F, 3.0F, 4.0F}) {
                for (const float metallic : {0.0F, 0.5F, 1.0F}) {
                    for (const float extreme : {0.0F, 1.0F}) {
                        // Black or white base, tint and specular weight together.
                        const float3 color{extreme, extreme, extreme};
                        // Every other one at full anisotropy.
                        BsdfMaterialParams bsdf =
                            withAnisotropy(material(color, metallic, roughness, ior, extreme, color),
                                           materials % 2 == 1 ? 1.0F : 0.0F);
                        // Two of every three under a coat, smooth or glossy, about a normal far from the base's.
                        if (materials % 3 != 0) {
                            bsdf = withCoat(bsdf, 1.0F, materials % 3 == 1 ? 0.0F : 0.1F, 1.2F);
                        }
                        ++materials;
                        const std::vector<float4> values =
                            runner.run(bsdf, {.mode = VCPT_BSDF_TEST_EVAL, .count = pairCount, .inputs = pairs});
                        for (const float4& v : values) {
                            const bool good = std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
                                              std::isfinite(v.w) && v.x >= 0.0F && v.y >= 0.0F && v.z >= 0.0F &&
                                              v.w >= 0.0F;
                            if (!good && failures < 5) {
                                const auto k = static_cast<size_t>(&v - values.data());
                                MESSAGE("eval failure: roughness ", roughness, " ior ", ior, " metallic ", metallic,
                                        " extreme ", extreme, " wi.z ", pairs[2 * k].z, " wo.z ", pairs[(2 * k) + 1].z,
                                        " -> ", v.x, " ", v.w);
                            }
                            failures += good ? 0 : 1;
                        }
                        // Sampling: every view at once, 16 threads × 16 samples each; a non-finite or negative weight
                        // poisons its thread's sum.
                        const std::vector<float4> sums =
                            runner.run(bsdf, {.mode = VCPT_BSDF_TEST_ALBEDO,
                                              .count = static_cast<uint32_t>(sampleViews.size()),
                                              .inputs = sampleViews,
                                              .seed = 9,
                                              .samplesPerThread = 16});
                        for (const float4& sum : sums) {
                            const bool good = std::isfinite(sum.x) && std::isfinite(sum.y) && std::isfinite(sum.z) &&
                                              sum.x >= 0.0F && sum.y >= 0.0F && sum.z >= 0.0F;
                            if (!good && failures < 10) {
                                const auto k = static_cast<size_t>(&sum - sums.data());
                                MESSAGE("sample failure: roughness ", roughness, " ior ", ior, " metallic ", metallic,
                                        " extreme ", extreme, " wo.z ", sampleViews[k].z, " -> ", sum.x, " ", sum.w);
                            }
                            failures += good ? 0 : 1;
                        }
                    }
                }
            }
        }
        INFO(materials, " materials, ", pairCount, " direction pairs and ", directions.size(), " sampled views each");
        CHECK(failures == 0);
    });
}

namespace {

// core.Scene's adaptShadingNormal (decision 0020) on the host, in float as the shader computes it, the geometric
// normal +z: a normal whose mirror reflection of wo dips below the surface becomes the halfway vector between wo and
// that reflection raised to the threshold.
// Source: Keller et al., "The Iray Light Transport Simulation and Rendering System", 2017, arXiv:1705.01263; the
// threshold as Blender Cycles' ensure_valid_specular_reflection.
float3 bentNormal(const float3& normal, const float3& wo) {
    const float3 reflection = (2.0F * dot(wo, normal) * normal) - wo;
    const float threshold = std::min(0.9F * wo.z, 0.01F);
    if (reflection.z >= threshold) {
        return normal;
    }
    const float3 raised = normalize(reflection + float3{0.0F, 0.0F, threshold - reflection.z});
    return normalize(wo + raised);
}

// Unit normals from a von Mises-Fisher lobe around +z with concentration kappa.
// Source: Wood, "Simulation of the von Mises Fisher distribution", Communications in Statistics 23(1), 1994 (the
// inverse CDF of the cosine in three dimensions).
std::vector<float3> vmfNormals(double kappa, size_t count, uint32_t seed) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<float3> normals;
    normals.reserve(count);
    for (size_t k = 0; k < count; ++k) {
        const double u = unit(random);
        const double w = 1.0 + (std::log(u + ((1.0 - u) * std::exp(-2.0 * kappa))) / kappa);
        const double sine = std::sqrt(std::max(0.0, 1.0 - (w * w)));
        const double phi = 2.0 * kPi * unit(random);
        normals.push_back(float3{static_cast<float>(sine * std::cos(phi)), static_cast<float>(sine * std::sin(phi)),
                                 static_cast<float>(w)});
    }
    return normals;
}

// A set of normals' s = sqrt(1 - r), r the length of their mean (the cooker's NormalSpread).
double normalSetSpread(std::span<const float3> normals) {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    for (const float3& n : normals) {
        x += n.x;
        y += n.y;
        z += n.z;
    }
    const auto count = static_cast<double>(normals.size());
    return std::sqrt(std::max(0.0, 1.0 - (std::sqrt((x * x) + (y * y) + (z * z)) / count)));
}

// A direction in the BSDF's local frame for a shading normal, as core.Scene's shadingFrame builds it from tangent +x.
float3 toLocal(const float3& v, const float3& normal) {
    const float3 seed{1.0F, 0.0F, 0.0F};
    const float3 projected = seed - (normal * dot(normal, seed));
    const float3 tangent = length(projected) > 1e-6F ? normalize(projected) : float3{0.0F, 1.0F, 0.0F};
    const float3 bitangent = cross(normal, tangent);
    return float3{dot(v, tangent), dot(v, bitangent), dot(v, normal)};
}

float luminanceOf(const float4& f) {
    return luminance(float3{f.x, f.y, f.z});
}

} // namespace

// M10 step 1, the near floor's round 2 (the design notes): how a normal map texel's bumps shade
// against its flat filtered normal, as the reference shades them (mip 0, each normal bent by decision 0020), and as B
// models them (the flat normal with spreadNormals). The ratio bumps / flat by view and light elevation is the view term
// B lacks; if a von Mises-Fisher set at the same s gives a map's ratios, a fit h(mu_o, s) holds beyond that map.
// VCPT_NORMALS_FILE names 4096 raw float32 xyz unit normals (a normal map's mip-0 texels) to measure beside the sets.
TEST_CASE("bent normal-map bumps against the flat filtered normal (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu);
        constexpr size_t kNormals = 4096;
        // The Backrooms carpet's means: roughness 0.79, linear base color (0.50, 0.44, 0.30).
        const BsdfMaterialParams carpet = material(float3{0.50F, 0.44F, 0.30F}, 0.0F, 0.79F);

        struct NormalSet {
            std::string name;
            std::vector<float3> normals;
        };
        std::vector<NormalSet> sets;
        if (const std::optional<std::string> path = test::ghosting::environmentVariable("VCPT_NORMALS_FILE")) {
            std::ifstream file(*path, std::ios::binary);
            std::vector<float3> normals(kNormals);
            const auto bytes = static_cast<std::streamsize>(normals.size() * sizeof(float3));
            file.read(reinterpret_cast<char*>(normals.data()), bytes); // NOLINT(*-reinterpret-cast): raw floats
            REQUIRE(file.gcount() == bytes);
            sets.push_back({.name = "file", .normals = std::move(normals)});
        }
        for (const double s : {0.10, 0.18, 0.255, 0.35}) {
            const double r = 1.0 - (s * s);
            const double kappa = ((3.0 * r) - (r * r * r)) / (1.0 - (r * r)); // spreadConcentration's inversion
            sets.push_back({.name = std::format("vMF {:.3f}", s), .normals = vmfNormals(kappa, kNormals, 7)});
        }

        constexpr std::array kViewMus = {0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0};
        // Lights in groups: one per elevation, then a uniform sky (light from all around), cosine-distributed over
        // 16 bands so each direction weighs 1 / mu.
        constexpr std::array kLightMus = {0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 0.95};
        constexpr size_t kSkyBands = 16;
        constexpr size_t kGroups = kLightMus.size() + 1;
        constexpr size_t kAzimuths = 12;
        struct Light {
            float3 direction;
            size_t group = 0;
            double weight = 1.0;
        };
        std::vector<Light> lights;
        const auto ring = [&](double mu, size_t group, double weight) {
            for (size_t a = 0; a < kAzimuths; ++a) {
                lights.push_back(
                    {.direction = viewDirection(mu, 2.0 * kPi * (static_cast<double>(a) + 0.5) / kAzimuths),
                     .group = group,
                     .weight = weight});
            }
        };
        for (size_t m = 0; m < kLightMus.size(); ++m) {
            ring(kLightMus[m], m, 1.0);
        }
        for (size_t b = 0; b < kSkyBands; ++b) {
            const double mu = std::sqrt((static_cast<double>(b) + 0.5) / kSkyBands);
            ring(mu, kLightMus.size(), 1.0 / mu);
        }
        const auto push = [](std::vector<float4>& inputs, const float3& wi, const float3& wo) {
            inputs.push_back(float4{wi.x, wi.y, wi.z, 0.0F});
            inputs.push_back(float4{wo.x, wo.y, wo.z, 0.0F});
        };
        const size_t perView = lights.size();

        for (const NormalSet& set : sets) {
            const double s = normalSetSpread(set.normals);
            BsdfMaterialParams spread = carpet;
            spread.normalSpread = static_cast<float>(s);
            MESSAGE(std::format("{}: s {:.4f}; per light mu in (0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 0.95), then the sky: "
                                "bent/flat unbent/flat B/flat",
                                set.name, s));
            for (const double muO : kViewMus) {
                const float3 wo = viewDirection(muO, 0.0);
                // Per light the flat normal first, then each normal bent and unbent.
                std::vector<float4> inputs;
                inputs.reserve(2 * perView * (1 + (2 * set.normals.size())));
                for (const Light& light : lights) {
                    push(inputs, light.direction, wo);
                }
                std::vector<float3> bentNormals;
                bentNormals.reserve(set.normals.size());
                for (const float3& n : set.normals) {
                    const float3 bent = bentNormal(n, wo);
                    bentNormals.push_back(bent);
                    for (const Light& light : lights) {
                        push(inputs, toLocal(light.direction, bent), toLocal(wo, bent));
                        push(inputs, toLocal(light.direction, n), toLocal(wo, n));
                    }
                }
                const auto count = static_cast<uint32_t>(inputs.size() / 2);
                const std::vector<float4> f =
                    runner.run(carpet, {.mode = VCPT_BSDF_TEST_EVAL, .count = count, .inputs = inputs});
                const std::vector<float4> fSpread = runner.run(
                    spread, {.mode = VCPT_BSDF_TEST_EVAL, .count = static_cast<uint32_t>(perView), .inputs = inputs});

                std::array<double, kGroups> flat{};
                std::array<double, kGroups> flatSpread{};
                std::array<double, kGroups> bentSum{};
                std::array<double, kGroups> unbentSum{};
                for (size_t l = 0; l < perView; ++l) {
                    const Light& light = lights[l];
                    const double weight = light.weight * light.direction.z;
                    flat[light.group] += luminanceOf(f[l]) * weight;
                    flatSpread[light.group] += luminanceOf(fSpread[l]) * weight;
                    for (size_t k = 0; k < set.normals.size(); ++k) {
                        const size_t at = perView + (2 * ((k * perView) + l));
                        bentSum[light.group] += luminanceOf(f[at]) * light.weight *
                                                std::max(0.0F, toLocal(light.direction, bentNormals[k]).z);
                        unbentSum[light.group] += luminanceOf(f[at + 1]) * light.weight *
                                                  std::max(0.0F, toLocal(light.direction, set.normals[k]).z);
                    }
                }
                const auto normals = static_cast<double>(set.normals.size());
                std::string row = std::format("  mu_o {:.2f}:", muO);
                for (size_t g = 0; g < kGroups; ++g) {
                    row += std::format("  {:.4f} {:.4f} {:.4f}", bentSum[g] / normals / flat[g],
                                       unbentSum[g] / normals / flat[g], flatSpread[g] / flat[g]);
                }
                MESSAGE(row);
            }
        }
    });
}

namespace {

namespace reference = vcpt::test::reference;

// M10 step 2's rough dielectric (bsdf.Dielectric, the design notes, "Tests, before anything
// renders"): its single-scattering lobe, from outside and from inside.

float3 directionAt(double degrees, double phi, bool inside) {
    const float3 w = viewDirection(std::cos(degrees * kPi / 180.0), phi);
    return inside ? float3{w.x, w.y, -w.z} : w;
}

reference::Direction toReference(const float3& w) {
    return {.x = w.x, .y = w.y, .z = w.z};
}

// One chi-square case over the whole sphere for a kernel with tests.BsdfStandard's modes (the rough dielectric's and
// the glass's): 2^20 samples from wo against 160 × 80 equal-area cells of the PDF, each by 64 × 64 Simpson, and the PDF
// integral against the sampler's acceptance.
void checkSphereChiSquare(StandardBsdfRunner& runner, const BsdfMaterialParams& lobe, const float3& wo, uint32_t seed,
                          double level) {
    constexpr uint32_t kSamples = 1U << 20U;
    constexpr uint32_t kPhiCells = 160;
    constexpr uint32_t kCosCells = 80;
    constexpr size_t kCells = size_t{kPhiCells} * kCosCells;
    constexpr uint32_t kSubdivisions = 64;
    constexpr size_t kSimpsonRows = kSubdivisions + 1;
    const std::vector<float4> samples =
        runner.run(lobe, {.mode = VCPT_BSDF_TEST_SAMPLE, .count = kSamples, .wo = wo, .seed = seed});
    const std::vector<float4> rows = runner.run(lobe, {.mode = VCPT_BSDF_TEST_PDF_GRID,
                                                       .count = static_cast<uint32_t>(kCells * kSimpsonRows),
                                                       .wo = wo,
                                                       .phiCells = kPhiCells,
                                                       .cosCells = kCosCells,
                                                       .subdivisions = kSubdivisions});
    std::vector<double> observed(kCells, 0.0);
    size_t nonFinite = 0;
    size_t accepted = 0;
    size_t transmitted = 0;
    for (const float4& sample : samples) {
        if (sample.w == 0.0F) {
            continue; // rejected: a reflection that left the surface's side, or a refraction that didn't
        }
        ++accepted;
        if (!std::isfinite(sample.x) || !std::isfinite(sample.y) || !std::isfinite(sample.z)) {
            ++nonFinite;
            continue;
        }
        transmitted += (sample.z * wo.z < 0.0F) ? 1 : 0;
        const double phi = std::atan2(sample.y, sample.x);
        const auto i = std::min(static_cast<uint32_t>((phi + kPi) / (2.0 * kPi) * kPhiCells), kPhiCells - 1);
        const auto j = std::min(
            static_cast<uint32_t>((std::clamp(static_cast<double>(sample.z), -1.0, 1.0) + 1.0) / 2.0 * kCosCells),
            kCosCells - 1);
        observed[(size_t{j} * kPhiCells) + i] += 1.0;
    }
    std::vector<double> expected;
    expected.reserve(kCells);
    double total = 0.0;
    for (size_t cell = 0; cell < kCells; ++cell) {
        double probability = 0.0;
        for (size_t a = 0; a < kSimpsonRows; ++a) {
            probability += rows[(cell * kSimpsonRows) + a].x;
        }
        total += probability;
        expected.push_back(probability * kSamples);
    }
    const double acceptance = static_cast<double>(accepted) / kSamples;
    CAPTURE(total);
    CAPTURE(acceptance);
    CAPTURE(transmitted);
    CHECK(total <= 1.0 + 2e-3);
    CHECK(std::abs(total - acceptance) <= (5.0 * std::sqrt(acceptance * (1.0 - acceptance) / kSamples)) + 2e-3);
    CHECK(nonFinite == 0);
    const vcpt::test::ChiSquareResult result = vcpt::test::chiSquareTest(observed, expected, level);
    INFO(result.message);
    CHECK_FALSE(result.rejected);
}

// The views every sphere chi-square runs: from inside, 60 and 80 degrees are past the critical angle for every IOR
// here, where only microfacets tilted toward the view refract.
constexpr std::array kSphereViews = {std::pair{20.0, false}, std::pair{60.0, false}, std::pair{87.0, false},
                                     std::pair{20.0, true},  std::pair{60.0, true},  std::pair{80.0, true}};

} // namespace

TEST_CASE("the rough dielectric's samples follow its PDF over the sphere, from outside and inside (chi-square, PDF "
          "integral)") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu, "tests.BsdfDielectric");
        // Roughness 0.3 (α 0.09) is as glossy as the grid resolves, as for the standard BSDF's glossy metal.
        const std::array materials = {
            material({1.0F, 1.0F, 1.0F}, 0.0F, 0.3F, 1.5F), material({1.0F, 1.0F, 1.0F}, 0.0F, 0.6F, 1.5F),
            material({1.0F, 1.0F, 1.0F}, 0.0F, 1.0F, 1.5F), material({1.0F, 1.0F, 1.0F}, 0.0F, 0.5F, 1.33F),
            material({1.0F, 1.0F, 1.0F}, 0.0F, 0.5F, 2.4F),
        };
        const double level =
            vcpt::test::sidakLevel(0.01, static_cast<uint32_t>(materials.size() * kSphereViews.size()));
        uint32_t seed = 11;
        for (size_t m = 0; m < materials.size(); ++m) {
            for (const auto& [degrees, inside] : kSphereViews) {
                CAPTURE(m);
                CAPTURE(degrees);
                CAPTURE(inside);
                checkSphereChiSquare(runner, materials[m], directionAt(degrees, 0.3, inside), seed++, level);
            }
        }
    });
}

TEST_CASE("the rough dielectric matches the double-precision reference and is reciprocal across the interface") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu, "tests.BsdfDielectric");
        std::mt19937 random(7);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const auto randomDirection = [&] {
            const double z = (2.0 * uniform(random)) - 1.0;
            const double phi = 2.0 * kPi * uniform(random);
            const double r = std::sqrt(std::max(0.0, 1.0 - (z * z)));
            return float3{static_cast<float>(r * std::cos(phi)), static_cast<float>(r * std::sin(phi)),
                          static_cast<float>(z)};
        };
        constexpr size_t kPairs = 4096;
        for (const float roughness : {0.2F, 0.5F, 1.0F}) {
            for (const float ior : {1.33F, 1.5F, 2.4F}) {
                CAPTURE(roughness);
                CAPTURE(ior);
                std::vector<float4> inputs;
                inputs.reserve(4 * kPairs);
                for (size_t k = 0; k < kPairs; ++k) {
                    const float3 wi = randomDirection();
                    const float3 wo = randomDirection();
                    inputs.push_back(float4{wi.x, wi.y, wi.z, 0.0F});
                    inputs.push_back(float4{wo.x, wo.y, wo.z, 0.0F});
                    inputs.push_back(float4{wo.x, wo.y, wo.z, 0.0F});
                    inputs.push_back(float4{wi.x, wi.y, wi.z, 0.0F});
                }
                const BsdfMaterialParams lobe = material({1.0F, 1.0F, 1.0F}, 0.0F, roughness, ior);
                const std::vector<float4> values = runner.run(
                    lobe, {.mode = VCPT_BSDF_TEST_EVAL, .count = static_cast<uint32_t>(2 * kPairs), .inputs = inputs});
                const double alpha = std::max(static_cast<double>(roughness) * roughness, 0.002);
                size_t referenceMisses = 0;
                size_t reciprocityMisses = 0;
                size_t transmissions = 0;
                for (size_t k = 0; k < kPairs; ++k) {
                    const float3 wi{inputs[4 * k].x, inputs[4 * k].y, inputs[4 * k].z};
                    const float3 wo{inputs[(4 * k) + 1].x, inputs[(4 * k) + 1].y, inputs[(4 * k) + 1].z};
                    const double forward = values[2 * k].x;
                    const double backward = values[(2 * k) + 1].x;
                    const double expected = reference::roughDielectric(toReference(wi), toReference(wo), alpha, ior);
                    transmissions += (wi.z * wo.z < 0.0F && expected > 0.0) ? 1 : 0;
                    // Float32 against double: refraction from grazing incidence into a dense side cancels in the
                    // denominator (η_i wi·h + η_o wo·h), where float32 alone moves f by about 1% (η 2.4, wi at 83
                    // degrees: 4.56e-4 in float32 against 4.60e-4 in double, the same formula). So every pair within
                    // 3%, and at most 0.5% of them past 0.2%.
                    const double difference = std::abs(forward - expected);
                    referenceMisses += difference > (2e-3 * expected) + 1e-6 ? 1 : 0;
                    if (difference > (3e-2 * expected) + 1e-6) {
                        INFO(std::format("wi ({}, {}, {}) wo ({}, {}, {}): {} against {}", wi.x, wi.y, wi.z, wo.x, wo.y,
                                         wo.z, forward, expected));
                        CHECK(difference <= (3e-2 * expected) + 1e-6);
                    }
                    // f(wi, wo) / η_o² = f(wo, wi) / η_i², η_x the IOR on x's side.
                    const double etaI = wi.z > 0.0F ? 1.0 : ior;
                    const double etaO = wo.z > 0.0F ? 1.0 : ior;
                    const double left = forward / (etaO * etaO);
                    const double right = backward / (etaI * etaI);
                    if (std::abs(left - right) > (2e-3 * std::max(left, right)) + 1e-6) {
                        ++reciprocityMisses;
                    }
                    CHECK((std::isfinite(forward) && forward >= 0.0));
                }
                CAPTURE(transmissions);
                CHECK(referenceMisses <= kPairs / 200);
                CHECK(reciprocityMisses <= kPairs / 200);
                CHECK(transmissions >
                      kPairs / 32); // random pairs refract through a valid microfacet 7 to 10% of the time
            }
        }
    });
}

TEST_CASE("the rough dielectric scatters at most what it receives, and a smooth or index-matched one is a pair of "
          "lossless deltas") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu, "tests.BsdfDielectric");
        constexpr uint32_t kThreads = 1024;
        constexpr uint32_t kPerThread = 256;
        constexpr double kSamples = double{kThreads} * kPerThread;
        std::vector<float3> views;
        for (const bool inside : {false, true}) {
            for (const double degrees : {0.0, 30.0, 45.0, 60.0, 75.0, 85.0, 89.0}) {
                views.push_back(directionAt(degrees, 0.7, inside));
            }
        }
        for (const float roughness : {0.0F, 0.05F, 0.3F, 0.6F, 1.0F}) {
            for (const float ior : {1.0F, 1.33F, 1.5F, 2.4F}) {
                const BsdfMaterialParams lobe = material({1.0F, 1.0F, 1.0F}, 0.0F, roughness, ior);
                // Smooth below raw α 1e-3 (decision 0096) or index matched: every sample a delta, losing nothing.
                const bool smooth = roughness * roughness < 1e-3F || ior == 1.0F;
                for (const float3& wo : views) {
                    CAPTURE(roughness);
                    CAPTURE(ior);
                    CAPTURE(wo.z);
                    const std::vector<float4> inputs(kThreads, float4{wo.x, wo.y, wo.z, 0.0F});
                    const std::vector<float4> sums = runner.run(lobe, {.mode = VCPT_BSDF_TEST_ALBEDO,
                                                                       .count = kThreads,
                                                                       .inputs = inputs,
                                                                       .seed = 5,
                                                                       .samplesPerThread = kPerThread});
                    double energy = 0.0;
                    double squared = 0.0;
                    double deltas = 0.0;
                    for (const float4& sum : sums) {
                        const double perThread = sum.x / kPerThread;
                        energy += perThread;
                        squared += perThread * perThread;
                        deltas += sum.y;
                    }
                    const double mean = energy / kThreads;
                    const double deviation =
                        std::sqrt(std::max(0.0, (squared / kThreads) - (mean * mean)) / (kThreads - 1.0));
                    CAPTURE(mean);
                    CAPTURE(deviation);
                    REQUIRE(std::isfinite(mean));
                    if (smooth) {
                        CHECK(deltas == kSamples);
                        CHECK(std::abs(mean - 1.0) < 1e-4);
                    } else {
                        CHECK(deltas == 0.0);
                        CHECK(mean >= 0.0);
                        CHECK(mean <= 1.0 + (5.0 * deviation) + 1e-4);
                    }
                }
            }
        }
    });
}

TEST_CASE("rough glass passes the white furnace from outside and inside: energy 1 at every angle, roughness and IOR") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu, "tests.BsdfGlass");
        constexpr uint32_t kThreads = 1024;
        constexpr uint32_t kPerThread = 256;
        const renderer::BsdfTableRecord& record = runner.tables().record();
        for (const float roughness : {0.05F, 0.2F, 0.4F, 0.6F, 0.8F, 1.0F}) {
            for (const float ior : {1.33F, 1.5F, 2.0F, 2.4F}) {
                const BsdfMaterialParams lobe = material({1.0F, 1.0F, 1.0F}, 0.0F, roughness, ior);
                for (const bool inside : {false, true}) {
                    for (const double degrees : {0.0, 30.0, 45.0, 60.0, 75.0, 85.0}) {
                        const float3 wo = directionAt(degrees, 0.7, inside);
                        CAPTURE(roughness);
                        CAPTURE(ior);
                        CAPTURE(inside);
                        CAPTURE(degrees);
                        const std::vector<float4> inputs(kThreads, float4{wo.x, wo.y, wo.z, 0.0F});
                        const std::vector<float4> sums = runner.run(lobe, {.mode = VCPT_BSDF_TEST_ALBEDO,
                                                                           .count = kThreads,
                                                                           .inputs = inputs,
                                                                           .seed = 21,
                                                                           .samplesPerThread = kPerThread});
                        double energy = 0.0;
                        double squared = 0.0;
                        for (const float4& sum : sums) {
                            const double perThread = sum.x / kPerThread;
                            energy += perThread;
                            squared += perThread * perThread;
                        }
                        const double mean = energy / kThreads;
                        const double deviation =
                            std::sqrt(std::max(0.0, (squared / kThreads) - (mean * mean)) / (kThreads - 1.0));
                        const double tolerance = record.glassToleranceAt(std::abs(wo.z));
                        CAPTURE(mean);
                        CAPTURE(deviation);
                        CAPTURE(tolerance);
                        CHECK(std::abs(mean - 1.0) <= (5.0 * deviation) + tolerance);
                    }
                }
            }
        }
    });
}

TEST_CASE("rough glass's samples follow its summed PDF over the sphere, and its transmission stays reciprocal") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu, "tests.BsdfGlass");
        const std::array materials = {material({1.0F, 1.0F, 1.0F}, 0.0F, 0.4F, 1.5F),
                                      material({1.0F, 1.0F, 1.0F}, 0.0F, 1.0F, 1.5F),
                                      material({1.0F, 1.0F, 1.0F}, 0.0F, 0.7F, 2.4F)};
        const double level =
            vcpt::test::sidakLevel(0.01, static_cast<uint32_t>(materials.size() * kSphereViews.size()));
        uint32_t seed = 101;
        for (size_t m = 0; m < materials.size(); ++m) {
            for (const auto& [degrees, inside] : kSphereViews) {
                CAPTURE(m);
                CAPTURE(degrees);
                CAPTURE(inside);
                checkSphereChiSquare(runner, materials[m], directionAt(degrees, 0.3, inside), seed++, level);
            }
        }
        // f(wi, wo) / η_o² = f(wo, wi) / η_i² for the whole compensated BSDF.
        std::mt19937 random(13);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        constexpr size_t kPairs = 4096;
        for (const BsdfMaterialParams& lobe : materials) {
            std::vector<float4> inputs;
            inputs.reserve(4 * kPairs);
            for (size_t k = 0; k < kPairs; ++k) {
                std::array<float3, 2> w{};
                for (float3& d : w) {
                    const double z = (2.0 * uniform(random)) - 1.0;
                    const double phi = 2.0 * kPi * uniform(random);
                    const double r = std::sqrt(std::max(0.0, 1.0 - (z * z)));
                    d = float3{static_cast<float>(r * std::cos(phi)), static_cast<float>(r * std::sin(phi)),
                               static_cast<float>(z)};
                }
                inputs.push_back(float4{w[0].x, w[0].y, w[0].z, 0.0F});
                inputs.push_back(float4{w[1].x, w[1].y, w[1].z, 0.0F});
                inputs.push_back(float4{w[1].x, w[1].y, w[1].z, 0.0F});
                inputs.push_back(float4{w[0].x, w[0].y, w[0].z, 0.0F});
            }
            const std::vector<float4> values = runner.run(
                lobe, {.mode = VCPT_BSDF_TEST_EVAL, .count = static_cast<uint32_t>(2 * kPairs), .inputs = inputs});
            size_t misses = 0;
            for (size_t k = 0; k < kPairs; ++k) {
                const double etaI = inputs[4 * k].z > 0.0F ? 1.0 : lobe.ior;
                const double etaO = inputs[(4 * k) + 1].z > 0.0F ? 1.0 : lobe.ior;
                const double left = values[2 * k].x / (etaO * etaO);
                const double right = values[(2 * k) + 1].x / (etaI * etaI);
                misses += std::abs(left - right) > (2e-3 * std::max(left, right)) + 1e-6 ? 1 : 0;
                CHECK((std::isfinite(left) && left >= 0.0));
            }
            CAPTURE(lobe.roughness);
            CAPTURE(lobe.ior);
            CHECK(misses <= kPairs / 200);
        }
    });
}

// Thin glass (M10 step 3): the slab's reflectance r' against both closed forms, Mitsuba's 2r / (1 + r) and pbrt's
// series r + t² r / (1 − r²), from a double-precision Fresnel; r' + t' = 1 (no loss inside the slab); η = 1 invisible.
TEST_CASE("thin glass's slab reflects 2r / (1 + r), transmits the rest, and vanishes at an IOR of 1") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu, "tests.BsdfThinGlass");
        constexpr uint32_t kCosines = 257;
        std::vector<float4> inputs;
        for (uint32_t k = 0; k < kCosines; ++k) {
            const float cosine = -1.0F + (2.0F * static_cast<float>(k) / static_cast<float>(kCosines - 1));
            inputs.push_back(float4{cosine, 0.0F, 0.0F, 0.0F});
        }
        for (const float ior : {1.0F, 1.33F, 1.5F, 1.52F, 2.4F}) {
            const std::vector<float4> slabs =
                runner.run(material({1.0F, 1.0F, 1.0F}, 0.0F, 0.0F, ior),
                           {.mode = VCPT_BSDF_TEST_EVAL, .count = kCosines, .inputs = inputs});
            for (uint32_t k = 0; k < kCosines; ++k) {
                // Index-matched, no interface (the Fresnel function reads total reflection at exactly grazing light).
                const double r =
                    ior > 1.0F ? reference::fresnelDielectric(std::abs(static_cast<double>(inputs[k].x)), ior) : 0.0;
                const double t = 1.0 - r;
                const double series = r < 1.0 ? r + (t * t * r / (1.0 - (r * r))) : 1.0;
                const double closed = 2.0 * r / (1.0 + r);
                CAPTURE(ior);
                CAPTURE(inputs[k].x);
                CHECK(std::abs(series - closed) < 1e-12);
                CHECK(std::abs(slabs[k].x - closed) < 2e-6);
                CHECK(std::abs((slabs[k].x + slabs[k].y) - 1.0) < 1e-6);
                if (ior == 1.0F) {
                    CHECK(slabs[k].x == 0.0F);
                }
            }
        }
    });
}

// Thin glass's sampling: the mirror direction or straight through, reflection chosen with probability r' (a binomial
// test at 5 standard deviations), each branch's weight after its probability 1 or the tint; with a white tint every
// sample's weight is exactly 1 (energy conserved), from either side.
TEST_CASE("thin glass samples the mirror or straight through by the slab's reflectance, tinting what passes") {
    runGpuTest([](GpuContext& gpu) {
        StandardBsdfRunner runner(gpu, "tests.BsdfThinGlass");
        constexpr uint32_t kSamples = 1U << 16U;
        const float3 tint{0.8F, 0.5F, 0.2F};
        for (const float ior : {1.33F, 1.5F, 2.4F}) {
            for (const bool inside : {false, true}) {
                for (const double degrees : {0.0, 45.0, 75.0, 88.0}) {
                    const float3 wo = directionAt(degrees, 0.4, inside);
                    CAPTURE(ior);
                    CAPTURE(inside);
                    CAPTURE(degrees);
                    const double r = reference::fresnelDielectric(std::abs(static_cast<double>(wo.z)), ior);
                    const double reflectance = 2.0 * r / (1.0 + r);
                    const std::vector<float4> samples =
                        runner.run(material(tint, 0.0F, 0.0F, ior),
                                   {.mode = VCPT_BSDF_TEST_SAMPLE, .count = kSamples, .wo = wo, .seed = 77});
                    uint32_t reflections = 0;
                    for (const float4& s : samples) {
                        const bool reflected = s.w == 1.0F;
                        reflections += reflected ? 1 : 0;
                        const float3 expected = reflected ? float3{-wo.x, -wo.y, wo.z} : float3{-wo.x, -wo.y, -wo.z};
                        CHECK(s.w > 0.0F);
                        CHECK(std::abs(s.x - expected.x) < 1e-6F);
                        CHECK(std::abs(s.y - expected.y) < 1e-6F);
                        CHECK(std::abs(s.z - expected.z) < 1e-6F);
                    }
                    const double share = static_cast<double>(reflections) / kSamples;
                    const double deviation = std::sqrt(reflectance * (1.0 - reflectance) / kSamples);
                    CHECK(std::abs(share - reflectance) <= (5.0 * deviation) + 1e-6);

                    // The weights: white, every sample 1; tinted, the mean r' + t' tint per channel.
                    constexpr uint32_t kThreads = 256;
                    constexpr uint32_t kPerThread = 256;
                    const std::vector<float4> directions(kThreads, float4{wo.x, wo.y, wo.z, 0.0F});
                    const std::vector<float4> white =
                        runner.run(material({1.0F, 1.0F, 1.0F}, 0.0F, 0.0F, ior), {.mode = VCPT_BSDF_TEST_ALBEDO,
                                                                                   .count = kThreads,
                                                                                   .inputs = directions,
                                                                                   .seed = 5,
                                                                                   .samplesPerThread = kPerThread});
                    for (const float4& sum : white) {
                        CHECK(sum.x == static_cast<float>(kPerThread));
                        CHECK(sum.y == static_cast<float>(kPerThread));
                        CHECK(sum.z == static_cast<float>(kPerThread));
                    }
                    const std::vector<float4> tinted =
                        runner.run(material(tint, 0.0F, 0.0F, ior), {.mode = VCPT_BSDF_TEST_ALBEDO,
                                                                     .count = kThreads,
                                                                     .inputs = directions,
                                                                     .seed = 6,
                                                                     .samplesPerThread = kPerThread});
                    std::array<double, 3> mean{};
                    for (const float4& sum : tinted) {
                        mean[0] += sum.x / (static_cast<double>(kThreads) * kPerThread);
                        mean[1] += sum.y / (static_cast<double>(kThreads) * kPerThread);
                        mean[2] += sum.z / (static_cast<double>(kThreads) * kPerThread);
                    }
                    const std::array<double, 3> tintValues{tint.x, tint.y, tint.z};
                    for (size_t c = 0; c < 3; ++c) {
                        // Each sample is 1 or the tint: the mean's spread is the binomial share's times (1 − tint).
                        const double expected = reflectance + ((1.0 - reflectance) * tintValues[c]);
                        const double spread =
                            (1.0 - tintValues[c]) *
                            std::sqrt(reflectance * (1.0 - reflectance) / (static_cast<double>(kThreads) * kPerThread));
                        CAPTURE(c);
                        CHECK(std::abs(mean[c] - expected) <= (5.0 * spread) + 1e-5);
                    }
                }
            }
        }
    });
}

// An anisotropic lobe's brush direction in the reuse surface (core.Scene's packLineAngle): 720 normals around the z
// axis, 8 directions across each, within a step of the angle's 0.7 degrees. The normal's packing can change the sign of
// a z near 0, where perpendicularUnit jumps: measured from the unpacked normal's perpendicular, the direction came back
// turned.
TEST_CASE("a brushed lobe's direction survives the reuse surface's packing") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kCount = 720 * 8;
        const rhi::PipelineHandle kernel = test::createKernel(gpu, "tests.LineAngle");
        for (const uint32_t height : {0U, 1U, 2U}) {
            const rhi::BufferHandle output = test::readbackBuffer(gpu, kCount * sizeof(uint32_t), "line angles");
            const shared::WriteValuesParams params{
                .output = gpu.resources->buffer(output).address, .value = height, .count = kCount};
            test::runKernel(gpu, kernel, params, kCount, {}, {output});
            const std::vector<uint32_t> turned = test::readBuffer<uint32_t>(gpu, output, kCount);
            const uint32_t worst = std::ranges::max(turned);
            const auto wrong = std::ranges::count_if(turned, [](uint32_t t) { return t > 1000; });
            MESSAGE(std::format("normals with z {}: {} of {} directions turned by over a degree, the worst by {:.2f}",
                                std::array{"0", "0.3", "-1e-6"}[height], wrong, kCount, worst / 1000.0));
            CHECK(worst <= 1000);
            gpu.resources->destroy(output);
        }
    });
}
