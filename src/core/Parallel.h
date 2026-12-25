#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace vcpt {

// The threads a parallel startup step uses: one per hardware thread.
inline uint32_t hardwareThreads() {
    return std::max(1U, std::thread::hardware_concurrency());
}

// Calls function(index) for every index below `count`, on up to `threads` threads (the calling one among them), each
// taking the next index from a shared counter. Calls for different indices must be safe to run at once. Returns once
// every call has returned.
template <typename Function>
void parallelFor(size_t count, uint32_t threads, const Function& function) {
    std::atomic<size_t> next{0};
    const auto work = [&] {
        for (size_t index = next++; index < count; index = next++) {
            function(index);
        }
    };
    const size_t helpers = std::min<size_t>(std::max(threads, 1U), std::max<size_t>(count, 1)) - 1;
    std::vector<std::jthread> pool;
    pool.reserve(helpers);
    for (size_t helper = 0; helper < helpers; ++helper) {
        pool.emplace_back(work);
    }
    work();
} // the helpers join here

} // namespace vcpt
