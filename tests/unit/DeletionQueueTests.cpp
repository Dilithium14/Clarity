#include "rhi/DeletionQueue.h"

#include <doctest/doctest.h>

#include <cstdint>
#include <vector>

TEST_CASE("the deletion queue runs entries only once their timeline value completes, oldest first") {
    vcpt::rhi::DeletionQueue queue;
    std::vector<int> ran;
    queue.push(1, [&ran] { ran.push_back(1); });
    queue.push(2, [&ran] { ran.push_back(2); });
    queue.push(2, [&ran] { ran.push_back(3); });
    queue.push(5, [&ran] { ran.push_back(4); });

    queue.collect(0);
    CHECK(ran.empty());
    CHECK(queue.size() == 4);

    queue.collect(2);
    CHECK(ran == std::vector<int>{1, 2, 3});
    CHECK(queue.size() == 1);

    queue.collect(4);
    CHECK(queue.size() == 1);

    queue.flush();
    CHECK(ran == std::vector<int>{1, 2, 3, 4});
    CHECK(queue.size() == 0);
}

TEST_CASE("a deleter may defer more work without disturbing the queue") {
    vcpt::rhi::DeletionQueue queue;
    int ran = 0;
    queue.push(1, [&queue, &ran] {
        ++ran;
        queue.push(3, [&ran] { ++ran; });
    });
    queue.collect(1);
    CHECK(ran == 1);
    CHECK(queue.size() == 1);
    queue.collect(3);
    CHECK(ran == 2);
}
