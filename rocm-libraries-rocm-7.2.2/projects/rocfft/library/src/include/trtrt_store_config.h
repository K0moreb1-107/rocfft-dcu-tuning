// SPDX-License-Identifier: MIT
// Generated from the gfx936 EXP-145 packed-store code objects by emit-store-config.py.
#pragma once

#include "function_pool.h"
#include <algorithm>
#include <initializer_list>
#include <iterator>

inline unsigned int gfx936_packed_store_rows(size_t length, const FFTKernel& kernel)
{
    struct Entry
    {
        size_t                        length;
        unsigned int                  tpt;
        unsigned int                  rows;
        std::initializer_list<size_t> factors;
    };
    static const Entry table[] = {
        {625, 125, 4, {5, 5, 5, 5}},
        {867, 51, 4, {17, 17, 3}},
        {1274, 182, 2, {2, 13, 7, 7}},
        {1309, 119, 2, {17, 7, 11}},
        {1445, 85, 2, {17, 5, 17}},
        {1452, 132, 2, {11, 3, 11, 4}},
        {1458, 243, 2, {6, 3, 3, 3, 3, 3}},
        {1521, 117, 4, {13, 3, 3, 13}},
        {1666, 119, 2, {17, 2, 7, 7}},
        {1694, 154, 2, {11, 2, 11, 7}},
        {1700, 170, 2, {17, 10, 10}},
        {1701, 63, 4, {3, 3, 3, 3, 3, 7}},
        {1715, 245, 2, {5, 7, 7, 7}},
        {1734, 102, 2, {17, 17, 6}},
        {1750, 175, 2, {2, 5, 5, 7, 5}},
        {1764, 126, 4, {2, 2, 3, 3, 7, 7}},
        {1785, 119, 2, {17, 3, 5, 7}},
        {1792, 224, 2, {4, 4, 4, 4, 7}},
        {1820, 182, 2, {10, 13, 7, 2}},
        {1859, 169, 2, {13, 11, 13}},
        {1890, 126, 2, {2, 3, 3, 3, 7, 5}},
        {1904, 119, 2, {17, 2, 2, 7, 4}},
        {1944, 243, 2, {3, 3, 3, 3, 8, 3}},
        {2000, 125, 2, {5, 5, 5, 16}},
        {2002, 182, 2, {2, 13, 7, 11}},
        {2023, 119, 2, {17, 7, 17}},
        {2048, 256, 2, {16, 16, 8}},
        {2197, 169, 2, {13, 13, 13}},
        {2250, 90, 2, {10, 3, 5, 3, 5}},
        {2304, 192, 2, {6, 6, 4, 4, 4}},
        {2400, 240, 2, {4, 10, 10, 6}},
        {2430, 81, 2, {10, 3, 3, 3, 3, 3}},
        {2500, 250, 2, {10, 5, 10, 5}},
        {2560, 128, 2, {4, 4, 4, 10, 4}},
        {2700, 90, 2, {3, 10, 10, 3, 3}},
        {2916, 243, 2, {6, 6, 3, 3, 3, 3}},
        {3000, 100, 2, {10, 3, 10, 10}},
        {3072, 256, 2, {6, 4, 4, 4, 4, 2}},
        {3240, 108, 2, {3, 3, 10, 6, 6}},
        {3375, 225, 2, {5, 5, 5, 3, 3, 3}},
        {3600, 120, 2, {10, 10, 6, 6}},
        {3750, 125, 2, {3, 5, 5, 10, 5}},
        {3840, 128, 2, {10, 6, 2, 2, 2, 2, 2, 2}},
        {4096, 256, 2, {16, 16, 16}},
    };
    auto it = std::lower_bound(
        std::begin(table), std::end(table), length, [](const Entry& e, size_t n) { return e.length < n; });
    if(it == std::end(table) || it->length != length
       || it->tpt != static_cast<unsigned int>(kernel.threads_per_transform[0])
       || it->factors.size() != kernel.factors.size()
       || !std::equal(it->factors.begin(), it->factors.end(), kernel.factors.begin()))
        return 0;
    return it->rows;
}
