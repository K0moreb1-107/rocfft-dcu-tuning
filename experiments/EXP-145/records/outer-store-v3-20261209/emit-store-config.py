"""Emit the gfx936 packed-store kernel table from the compiled device resource records."""
import json
import math
from pathlib import Path


def render(rows):
    entries = []
    for item in sorted(rows, key=lambda x: x["n"]):
        n, tpt, factors, tile = (item[k] for k in ("n", "tpt", "factors", "largest_clean_tile"))
        assert n == math.prod(factors)
        for width in (4, 2):
            if n * 8 * width > 65536 or tpt * width > 1024:
                continue
            both = item["tested"][str(width)]
            assert set(both) == {"-1", "1"}
            clean = all(not any(a[k] for k in ("private_bytes", "vgpr_spills", "sgpr_spills"))
                        for a in both.values())
            if clean:
                assert width == tile
                entries.append("        {%d, %d, %d, {%s}}," %
                               (n, tpt, tile, ", ".join(map(str, factors))))
                break
        else:
            assert tile == 0
    template = """// SPDX-License-Identifier: MIT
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
ENTRIES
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
"""
    return template.replace("ENTRIES", "\n".join(entries))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4]
    survey = json.loads(Path(__file__).with_name("row-resource-survey.json").read_text())
    assert survey["architecture"] == "gfx936:sramecc+:xnack-"
    dest = root / "rocm-libraries-rocm-7.2.2/projects/rocfft/library/src/include/trtrt_store_config.h"
    dest.write_text(render(survey["rows"]))
