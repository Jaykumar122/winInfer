#pragma once
// WinInfer Test Assertion Helper (active in both Debug and Release)
// Owner: Agent A (Architecture and Integration)

#include <cstdlib>
#include <iostream>

#define WININFER_CHECK(cond)                                                     \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "CHECK FAILED: " << #cond << " at " << __FILE__ << ":"  \
                      << __LINE__ << "\n";                                       \
            std::exit(1);                                                        \
        }                                                                        \
    } while (false)
