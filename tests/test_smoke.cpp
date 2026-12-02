#include "pricer/version.hpp"
#include <gtest/gtest.h>

TEST(SmokeTest, VersionIsNonEmpty) {
    EXPECT_FALSE(pricer::version().empty());
    EXPECT_EQ(pricer::version(), "0.1.0-phase0");
}

// TEST(SmokeTest, IntentionalBufferOverflow) {
//     auto* arr = new int[4]{1, 2, 3, 4};
//     volatile int bad = arr[4]; // Out-of-bounds read by 1 element!
//     (void)bad;
//     delete[] arr;
// }