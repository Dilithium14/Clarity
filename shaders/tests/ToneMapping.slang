// Test shader: applies one of core.ToneMapping's functions, or core.Color's YCoCg, to each input, for the GPU tests
// that hold the GT7 port to Polyphony Digital's sample (third_party/gt7), check the comparison tone mappers, and round
// trip the final resolve's YCoCg.

import core.Color;
import core.ToneMapping;

#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform ToneMappingTestParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const float3 input = params.inputs[threadId.x].xyz;
    float3 output = float3(0.0);
    if (params.function == VCPT_TONE_TEST_GT7_SDR) {
        output = gt7Sdr().apply(input);
    } else if (params.function == VCPT_TONE_TEST_GT7_HDR) {
        output = gt7Hdr(params.peakLuminance).apply(input);
    } else if (params.function == VCPT_TONE_TEST_REC709_ROUNDTRIP) {
        output = rec2020ToRec709(rec709ToRec2020(input));
    } else if (params.function == VCPT_TONE_TEST_AGX) {
        output = agxToneMap(input);
    } else if (params.function == VCPT_TONE_TEST_PBR_NEUTRAL) {
        output = pbrNeutralToneMap(input);
    } else if (params.function == VCPT_TONE_TEST_YCOCG) {
        output = rgbToYCoCg(input);
    } else if (params.function == VCPT_TONE_TEST_YCOCG_ROUNDTRIP) {
        output = yCoCgToRgb(rgbToYCoCg(input));
    }
    params.outputs[threadId.x] = float4(output, 1.0);
}
