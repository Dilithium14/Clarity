#include "core/Handle.h"

#include <doctest/doctest.h>

#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

using vcpt::Handle;
using vcpt::HandlePool;

namespace {

struct TextureTag;
struct BufferTag;

} // namespace

TEST_CASE("handles of different kinds are different types") {
    static_assert(!std::is_same_v<Handle<TextureTag>, Handle<BufferTag>>);
    static_assert(!std::is_convertible_v<Handle<TextureTag>, Handle<BufferTag>>);
    static_assert(sizeof(Handle<TextureTag>) == 8);
}

TEST_CASE("a default handle is null and finds nothing") {
    HandlePool<std::string, TextureTag> pool;
    const Handle<TextureTag> null;
    CHECK(null.isNull());
    CHECK(pool.get(null) == nullptr);
    CHECK_FALSE(pool.remove(null).has_value());

    // Null stays null even once slot 0 is occupied.
    const auto first = pool.insert("first");
    CHECK(first.index() == 0);
    CHECK(pool.get(null) == nullptr);
}

TEST_CASE("inserted objects are found through their handles") {
    HandlePool<std::string, TextureTag> pool;
    const auto a = pool.insert("a");
    const auto b = pool.insert("b");
    CHECK(a != b);
    CHECK_FALSE(a.isNull());
    REQUIRE(pool.get(a) != nullptr);
    CHECK(*pool.get(a) == "a");
    CHECK(*pool.get(b) == "b");
    CHECK(pool.size() == 2);

    *pool.get(a) = "changed";
    CHECK(*pool.get(a) == "changed");
}

TEST_CASE("removing an object makes its handle stale, even after the slot is reused") {
    HandlePool<std::string, TextureTag> pool;
    const auto old = pool.insert("old");
    const auto removed = pool.remove(old);
    REQUIRE(removed.has_value());
    CHECK(*removed == "old");
    CHECK(pool.empty());

    CHECK(pool.get(old) == nullptr);
    CHECK_FALSE(pool.contains(old));
    CHECK_FALSE(pool.remove(old).has_value());

    const auto reused = pool.insert("new");
    CHECK(reused.index() == old.index());
    CHECK(reused.generation() != old.generation());
    CHECK(pool.get(old) == nullptr);
    REQUIRE(pool.get(reused) != nullptr);
    CHECK(*pool.get(reused) == "new");
}

TEST_CASE("every earlier handle stays stale across many reuses of one slot") {
    HandlePool<int, BufferTag> pool;
    std::vector<Handle<BufferTag>> history;
    for (int i = 0; i < 1000; ++i) {
        const auto handle = pool.insert(i);
        REQUIRE(handle.index() == 0);
        history.push_back(handle);
        REQUIRE(pool.remove(handle).has_value());
    }
    const auto current = pool.insert(-1);
    for (const auto& handle : history) {
        REQUIRE(pool.get(handle) == nullptr);
    }
    CHECK(*pool.get(current) == -1);
    CHECK(pool.size() == 1);
}

TEST_CASE("a handle from another pool's slots isn't found") {
    HandlePool<int, BufferTag> large;
    HandlePool<int, BufferTag> small;
    Handle<BufferTag> last;
    for (int i = 0; i < 4; ++i) {
        last = large.insert(i);
    }
    CHECK(small.get(last) == nullptr);
}

TEST_CASE("pools hold move-only objects and visit only live ones") {
    HandlePool<std::unique_ptr<int>, BufferTag> pool;
    const auto a = pool.insert(std::make_unique<int>(1));
    const auto b = pool.insert(std::make_unique<int>(2));
    const auto c = pool.insert(std::make_unique<int>(3));
    std::optional<std::unique_ptr<int>> removed = pool.remove(b);
    REQUIRE(removed.has_value());
    CHECK(**removed == 2);

    std::vector<int> visited;
    pool.forEach([&](Handle<BufferTag> handle, const std::unique_ptr<int>& value) {
        CHECK(pool.contains(handle));
        visited.push_back(*value);
    });
    CHECK(visited == std::vector<int>{1, 3});
    CHECK(pool.contains(a));
    CHECK(pool.contains(c));
}

TEST_CASE("references to pooled objects survive later inserts") {
    HandlePool<std::string, TextureTag> pool;
    const auto first = pool.insert("first");
    const std::string* address = pool.get(first);
    for (int i = 0; i < 10000; ++i) {
        pool.insert(std::to_string(i));
    }
    CHECK(pool.get(first) == address);
    CHECK(*address == "first");
}
