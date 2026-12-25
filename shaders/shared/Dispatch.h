#ifndef VCPT_SHARED_DISPATCH_H
#define VCPT_SHARED_DISPATCH_H

// Included by both C++ and Slang.
//
// Vulkan guarantees 65,535 work groups in each dimension of a dispatch (the minimum of maxComputeWorkGroupCount);
// NVIDIA reports far more, so a larger count passes on the dev machine and fails elsewhere. A one-dimensional
// dispatch over a list or buffer that can pass it runs in rows of this many groups (renderer::rowedGroups on the C++
// side, core.ThreadTiling's rowedGroups and rowedThread in Slang). Kept out of the headers passes.Reference reads, so
// it doesn't key the ghosting suite's references.
#define VCPT_DISPATCH_ROW_GROUPS 32768U

#endif
