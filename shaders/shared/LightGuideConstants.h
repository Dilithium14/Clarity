#ifndef VCPT_SHARED_LIGHT_GUIDE_CONSTANTS_H
#define VCPT_SHARED_LIGHT_GUIDE_CONSTANTS_H

// The light guide's constants (core.LightGuide, passes.LightGuideResolve, renderer::RealtimeFrame; the design notes), apart from shared/Realtime.h's structs so core.LightGuide can include them
// without declaring those structs a second time. Starting values, for the design's step 5 to tune.

#define VCPT_GUIDE_CAPACITY (1U << 16U) // keys: four times the light grid's cells in a frame, since keys outlive frames
#define VCPT_GUIDE_ENTRIES 16U          // emitters listed per key
#define VCPT_GUIDE_MAX_OBSERVATIONS 64.0 // an entry's history holds at most this many observations
#define VCPT_GUIDE_DECAY 0.98            // per frame, for an entry nobody observed
#define VCPT_GUIDE_EVICT 0.5             // an entry holding fewer observations leaves

#endif
