#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>

namespace vcpt::rhi {

// Destroys GPU objects once the GPU has finished every frame that used them. Each entry carries the frame timeline
// value whose completion makes destruction safe. Values never decrease, so the queue stays in FIFO order.
class DeletionQueue {
public:
    void push(uint64_t retireValue, std::move_only_function<void()> deleter);

    // Runs, oldest first, every deleter whose retire value the timeline has reached.
    void collect(uint64_t completedValue);

    // Runs every remaining deleter. Only valid once the device is idle.
    void flush();

    size_t size() const { return m_entries.size(); }

private:
    struct Entry {
        uint64_t retireValue = 0;
        std::move_only_function<void()> deleter;
    };

    std::deque<Entry> m_entries;
};

} // namespace vcpt::rhi
