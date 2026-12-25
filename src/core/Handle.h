#pragma once

// Generational handles: the plan's replacement for pointers to textures, buffers, meshes and materials. A handle is
// a slot index plus the generation the slot had when the handle was issued. Removing an object bumps its slot's
// generation, so every handle to it goes stale, and a stale handle is detected instead of dereferenced, even after
// the slot holds a new object.

#include "core/Assert.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace vcpt {

template <typename T, typename Tag>
class HandlePool;

// Tag is any type, usually an empty struct, that keeps handles to different kinds of object apart:
// `struct BufferTag; using BufferHandle = Handle<BufferTag>;`. A default-constructed handle is null.
template <typename Tag>
class Handle {
public:
    constexpr Handle() = default;

    constexpr bool isNull() const { return m_generation == 0; }
    constexpr uint32_t index() const { return m_index; }
    constexpr uint32_t generation() const { return m_generation; }

    friend constexpr bool operator==(Handle, Handle) = default;

private:
    template <typename T, typename PoolTag>
    friend class HandlePool;

    constexpr Handle(uint32_t index, uint32_t generation) : m_index(index), m_generation(generation) {}

    uint32_t m_index = 0;
    uint32_t m_generation = 0; // never issued, so it marks the null handle
};

// Owns objects of type T and hands out Handle<Tag> to them. Lookups of null or stale handles return nullptr, and
// removing through one returns nullopt. Freed slots are reused, newest first. References to an object stay valid
// until it's removed, however many objects are inserted meanwhile.
template <typename T, typename Tag = T>
class HandlePool {
public:
    using HandleType = Handle<Tag>;

    HandleType insert(T value) {
        uint32_t index = 0;
        if (!m_freeList.empty()) {
            index = m_freeList.back();
            m_freeList.pop_back();
        } else {
            VCPT_ASSERT(m_slots.size() < std::numeric_limits<uint32_t>::max());
            index = static_cast<uint32_t>(m_slots.size());
            m_slots.emplace_back();
        }
        Slot& slot = m_slots[index];
        VCPT_ASSERT(!slot.value.has_value());
        slot.value.emplace(std::move(value));
        ++m_count;
        return HandleType(index, slot.generation);
    }

    // Removes the object and returns it, so the caller can defer its destruction (GPU objects wait for their last
    // frame to retire). Every handle to it goes stale.
    std::optional<T> remove(HandleType handle) {
        Slot* slot = find(handle);
        if (slot == nullptr) {
            return std::nullopt;
        }
        std::optional<T> removed = std::move(slot->value);
        slot->value.reset();
        --m_count;
        // A slot whose generation would wrap to the null value is retired rather than reused, so a handle can never
        // match a later object in the same slot.
        if (slot->generation == std::numeric_limits<uint32_t>::max()) {
            slot->generation = 0;
        } else {
            ++slot->generation;
            m_freeList.push_back(handle.index());
        }
        return removed;
    }

    T* get(HandleType handle) {
        Slot* slot = find(handle);
        return slot != nullptr ? &*slot->value : nullptr;
    }

    const T* get(HandleType handle) const {
        const Slot* slot = find(handle);
        return slot != nullptr ? &*slot->value : nullptr;
    }

    bool contains(HandleType handle) const { return find(handle) != nullptr; }
    size_t size() const { return m_count; }
    bool empty() const { return m_count == 0; }

    // Calls function(handle, object) for every live object, in slot order.
    template <typename Function>
    void forEach(Function&& function) const {
        for (size_t index = 0; index < m_slots.size(); ++index) {
            const Slot& slot = m_slots[index];
            if (slot.value.has_value()) {
                function(HandleType(static_cast<uint32_t>(index), slot.generation), *slot.value);
            }
        }
    }

    template <typename Function>
    void forEach(Function&& function) {
        for (size_t index = 0; index < m_slots.size(); ++index) {
            Slot& slot = m_slots[index];
            if (slot.value.has_value()) {
                function(HandleType(static_cast<uint32_t>(index), slot.generation), *slot.value);
            }
        }
    }

private:
    struct Slot {
        std::optional<T> value;
        uint32_t generation = 1; // 0 is the null handle's generation, and marks a retired slot
    };

    Slot* find(HandleType handle) { return const_cast<Slot*>(std::as_const(*this).find(handle)); }

    const Slot* find(HandleType handle) const {
        if (handle.isNull() || handle.index() >= m_slots.size()) {
            return nullptr;
        }
        const Slot& slot = m_slots[handle.index()];
        if (slot.generation != handle.generation() || !slot.value.has_value()) {
            return nullptr;
        }
        return &slot;
    }

    // A deque, not a vector: growing it never moves existing objects, so a reference or pointer to an object stays
    // valid until that object is removed.
    std::deque<Slot> m_slots;
    std::vector<uint32_t> m_freeList;
    size_t m_count = 0;
};

} // namespace vcpt
