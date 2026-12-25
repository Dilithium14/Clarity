#ifndef VCPT_SHARED_BSDF_VALIDATION_H
#define VCPT_SHARED_BSDF_VALIDATION_H

// StandardBsdf::validation bits (decision 0017; the design notes, "Step 7 in detail"): they make
// the BSDF's conductor match Mitsuba 3's roughconductor for the cross-validation renders, and nothing else ever sets
// them.
// - SEPARABLE_MASKING: G2 = G1(wo) G1(wi) in place of the height-correlated form
// - NO_COMPENSATION: both Kulla-Conty multiple-scattering lobes are zero

#define VCPT_BSDF_VALIDATION_SEPARABLE_MASKING 1U
#define VCPT_BSDF_VALIDATION_NO_COMPENSATION 2U
#define VCPT_BSDF_VALIDATION_MITSUBA (VCPT_BSDF_VALIDATION_SEPARABLE_MASKING | VCPT_BSDF_VALIDATION_NO_COMPENSATION)

#endif
