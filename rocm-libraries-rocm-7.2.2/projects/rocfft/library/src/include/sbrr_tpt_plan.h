// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#pragma once

#include "../../../shared/arithmetic.h"
#include "function_pool.h"
#include "tree_node.h"
#include <algorithm>
#include <set>
#include <tuple>
#include <vector>

struct SbrrTptPlan
{
    unsigned int workgroup_size        = 0;
    unsigned int threads_per_transform = 0;
    unsigned int transforms_per_block  = 0;
    bool         promoted_tpt          = false;
};

namespace sbrr_tpt_detail
{
    inline unsigned int compute_nregisters(unsigned int               length,
                                           const std::vector<size_t>& factors,
                                           unsigned int               threads_per_transform)
    {
        unsigned int max_registers = 0;
        for(const auto factor : factors)
        {
            const auto width = static_cast<unsigned int>(factor);
            const auto nbfly = length / width;
            const auto groups
                = (nbfly + threads_per_transform - 1u) / threads_per_transform;
            const auto n = groups * width;
            if(n > max_registers)
                max_registers = n;
        }
        return max_registers;
    }

    inline unsigned int vgprs_per_complex(rocfft_precision precision)
    {
        switch(precision)
        {
        case rocfft_precision_double:
            return 4u;
        case rocfft_precision_single:
            return 2u;
        case rocfft_precision_half:
            return 1u;
        }
        return 4u;
    }

    inline unsigned int count_register_local_passes(const std::vector<size_t>& factors,
                                                    unsigned int               tpt)
    {
        unsigned int count     = 0;
        size_t       cumheight = 1;
        for(size_t i = 0; i + 1 < factors.size(); ++i)
        {
            if(cumheight % tpt == 0)
                ++count;
            cumheight *= factors[i];
        }
        return count;
    }
}

inline SbrrTptPlan ResolveSbrrTptPlan(ComputeScheme          scheme,
                                      rocfft_precision       precision,
                                      EmbeddedType           ebtype,
                                      RealBlockRole          real_role,
                                      BluesteinFuseType      fuseBlue,
                                      size_t                 large1D,
                                      DirectRegType          dir2regMode,
                                      const hipDeviceProp_t& deviceProp,
                                      const FFTKernel&       kernel)
{
    SbrrTptPlan plan;
    plan.workgroup_size        = static_cast<unsigned int>(kernel.workgroup_size);
    plan.threads_per_transform = static_cast<unsigned int>(kernel.threads_per_transform[0]);
    plan.transforms_per_block  = static_cast<unsigned int>(kernel.transforms_per_block);

    if(scheme != CS_KERNEL_STOCKHAM || ebtype != EmbeddedType::NONE
       || real_role != RealBlockRole::None || fuseBlue != BFT_NONE || large1D
       || kernel.factors.size() < 2 || !kernel.direct_to_from_reg
       || dir2regMode != DirectRegType::TRY_ENABLE_IF_SUPPORT
       || !plan.threads_per_transform || !plan.transforms_per_block)
        return plan;

    unsigned int length     = 1;
    unsigned int max_factor = 0;
    for(const auto factor : kernel.factors)
    {
        const auto f = static_cast<unsigned int>(factor);
        length *= f;
        if(f > max_factor)
            max_factor = f;
    }

    const unsigned int orig_tpt  = plan.threads_per_transform;
    const unsigned int orig_tpb  = plan.transforms_per_block;
    const unsigned int orig_nreg = sbrr_tpt_detail::compute_nregisters(
        length, kernel.factors, orig_tpt);
    if(orig_nreg <= max_factor)
        return plan;

    const size_t       cbytes   = complex_type_size(precision);
    const unsigned int vpe      = sbrr_tpt_detail::vgprs_per_complex(precision);
    const unsigned int r_vgprs  = orig_nreg * vpe;
    const size_t       lds_cap  = deviceProp.sharedMemPerBlock;
    const size_t       unit_lds = kernel.half_lds ? (static_cast<size_t>(length) * cbytes / 2)
                                                  : (static_cast<size_t>(length) * cbytes);
    if(unit_lds == 0 || unit_lds > lds_cap)
        return plan;

    // Two-tier hardware-resource trigger:
    //  1) Heavy spill risk (DP R_vgpr >= 144, or FP32 nR >= 48 && R_vgpr >= 96 with max_factor <= 12):
    //     eligible regardless of orig_tpb.
    //  2) High register pressure on single-transform blocks (orig_tpb == 1 && R_vgpr >= 120):
    //     protects multi-TPB zero-spill kernels (e.g. TPB >= 3 with R_vgpr <= 136).
    const bool heavy_spill_risk
        = (r_vgprs >= 144u) || (orig_nreg >= 48u && r_vgprs >= 96u && max_factor <= 12u);
    const bool high_press_single = (orig_tpb == 1u && r_vgprs >= 120u);
    if(!heavy_spill_risk && !high_press_single)
        return plan;

    const unsigned int warp_size
        = deviceProp.warpSize > 0 ? static_cast<unsigned int>(deviceProp.warpSize) : 64u;
    const unsigned int max_wgs
        = deviceProp.maxThreadsPerBlock > 0
              ? static_cast<unsigned int>(deviceProp.maxThreadsPerBlock)
              : 1024u;

    // Non-spill single-block tier requires crossing into the <= 48 R_vgpr tier
    // (guarantees actual VGPR <= 128 on gfx936) to avoid adding barriers without occupancy gain.
    const unsigned int max_cand_rv
        = heavy_spill_risk ? (max_factor >= 17u ? 84u : 80u) : 48u;
    const unsigned int max_tpt         = std::min(512u, max_wgs);
    const unsigned int soft_active_tpt = std::min(length / 2u, 2u * (length / max_factor));
    const unsigned int max_active_tpt
        = std::min(length / 2u, ((length / max_factor) * 5u) / 2u);

    std::set<unsigned int> prods{1u};
    for(const auto factor : kernel.factors)
    {
        const auto                f = static_cast<unsigned int>(factor);
        std::vector<unsigned int> next;
        next.reserve(prods.size());
        for(const auto p : prods)
        {
            if(p <= length / f)
                next.push_back(p * f);
        }
        prods.insert(next.begin(), next.end());
    }

    bool         found    = false;
    unsigned int best_tpt = orig_tpt;
    unsigned int best_tpb = orig_tpb;
    std::tuple<unsigned int, unsigned int, unsigned int, int, unsigned int> best_score{};

    for(const auto cand_tpt : prods)
    {
        if(cand_tpt <= orig_tpt || cand_tpt > max_tpt || cand_tpt > max_active_tpt)
            continue;
        const unsigned int cand_nreg
            = sbrr_tpt_detail::compute_nregisters(length, kernel.factors, cand_tpt);
        const unsigned int cand_rv = cand_nreg * vpe;
        if(cand_nreg >= orig_nreg || cand_rv > max_cand_rv)
            continue;
        // Only allow pushing cand_tpt past 2*(L/max_factor) when it unlocks the <= 48 R_vgpr tier.
        if(cand_tpt > soft_active_tpt && cand_rv > 48u)
            continue;

        unsigned int cand_tpb = 1u;
        if(orig_tpb > 1u)
        {
            const unsigned int max_tpb_lds
                = std::max(1u, static_cast<unsigned int>((lds_cap / 2u) / unit_lds));
            const unsigned int max_tpb_wgs = std::max(1u, max_tpt / cand_tpt);
            cand_tpb = std::max(1u, std::min({orig_tpb, max_tpb_lds, max_tpb_wgs}));
        }

        const unsigned int wgs    = cand_tpt * cand_tpb;
        const unsigned int waves  = (wgs + warp_size - 1u) / warp_size;
        const unsigned int eff_bp = (wgs * 10000u) / (waves * warp_size);
        const unsigned int vgpr_tier
            = (cand_rv <= 32u) ? 2u : ((cand_rv <= 48u) ? 1u : 0u);
        const unsigned int rl
            = sbrr_tpt_detail::count_register_local_passes(kernel.factors, cand_tpt);

        // Occupancy-first ranking: lower VGPR tier (unlocks 4w/2w per SIMD),
        // highest wave lane efficiency, most register-local passes, fewest registers, more waves.
        const auto score
            = std::make_tuple(vgpr_tier, eff_bp, rl, -static_cast<int>(cand_nreg), waves);
        if(!found || score > best_score)
        {
            found      = true;
            best_score = score;
            best_tpt   = cand_tpt;
            best_tpb   = cand_tpb;
        }
    }

    if(found)
    {
        plan.threads_per_transform = best_tpt;
        plan.transforms_per_block  = best_tpb;
        plan.workgroup_size        = best_tpt * best_tpb;
        plan.promoted_tpt          = true;
    }

    return plan;
}

inline SbrrTptPlan ResolveSbrrTptPlan(const LeafNode& node, const FFTKernel& kernel)
{
    return ResolveSbrrTptPlan(node.scheme,
                              node.precision,
                              node.ebtype,
                              node.real_io.role,
                              node.fuseBlue,
                              node.large1D,
                              node.dir2regMode,
                              node.deviceProp,
                              kernel);
}
