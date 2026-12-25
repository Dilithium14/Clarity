#include "rhi/DeletionQueue.h"

#include "core/Assert.h"

#include <limits>
#include <utility>

namespace vcpt::rhi {

void DeletionQueue::push(uint64_t retireValue, std::move_only_function<void()> deleter) {
    VCPT_ASSERT(m_entries.empty() || retireValue >= m_entries.back().retireValue);
    m_entries.push_back({.retireValue = retireValue, .deleter = std::move(deleter)});
}

void DeletionQueue::collect(uint64_t completedValue) {
    while (!m_entries.empty() && m_entries.front().retireValue <= completedValue) {
        // Taken out before running, so a deleter that pushes new entries can't invalidate the one running.
        std::move_only_function<void()> deleter = std::move(m_entries.front().deleter);
        m_entries.pop_front();
        deleter();
    }
}

void DeletionQueue::flush() {
    collect(std::numeric_limits<uint64_t>::max());
}

} // namespace vcpt::rhi
