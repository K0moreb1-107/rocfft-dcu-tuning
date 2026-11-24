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

struct SbrrExecutionPlan
{
    unsigned int workgroup_size        = 0;
    unsigned int threads_per_transform = 0;
    unsigned int transforms_per_block  = 0;
    unsigned int lds_buffers           = 1;
    bool         half_lds              = false;
    bool         ping_pong_streaming   = false;
    bool         promoted_tpt          = false;
};

namespace sbrr_streaming_detail
{
    inline unsigned int compute_nregisters(unsigned int                     length,
                                           const std::vector<size_t>&       factors,
                                           unsigned int                     threads_per_transform)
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

inline SbrrExecutionPlan ResolveSbrrExecutionPlan(ComputeScheme          scheme,
                                                  rocfft_precision       precision,
                                                  EmbeddedType           ebtype,
                                                  RealBlockRole          real_role,
                                                  BluesteinFuseType      fuseBlue,
                                                  size_t                 large1D,
                                                  DirectRegType          dir2regMode,
                                                  const hipDeviceProp_t& deviceProp,
                                                  const FFTKernel&       kernel)
{
    SbrrExecutionPlan plan;
    plan.workgroup_size        = static_cast<unsigned int>(kernel.workgroup_size);
    plan.threads_per_transform = static_cast<unsigned int>(kernel.threads_per_transform[0]);
    plan.transforms_per_block  = static_cast<unsigned int>(kernel.transforms_per_block);
    plan.half_lds              = kernel.half_lds;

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
    const unsigned int orig_nreg = sbrr_streaming_detail::compute_nregisters(
        length, kernel.factors, orig_tpt);
    if(orig_nreg <= max_factor)
        return plan;

    const size_t       cbytes      = complex_type_size(precision);
    const unsigned int vpe         = sbrr_streaming_detail::vgprs_per_complex(precision);
    const unsigned int r_vgprs     = orig_nreg * vpe;
    const size_t       lds_cap     = deviceProp.sharedMemPerBlock;
    const unsigned int warp_size
        = deviceProp.warpSize > 0 ? static_cast<unsigned int>(deviceProp.warpSize) : 64u;
    const unsigned int max_wgs
        = deviceProp.maxThreadsPerBlock > 0
              ? static_cast<unsigned int>(deviceProp.maxThreadsPerBlock)
              : 1024u;

    const unsigned int lds_bufs      = kernel.factors.size() >= 3 ? 2u : 1u;
    const size_t       single_pp_lds = static_cast<size_t>(lds_bufs) * length * cbytes;

    // Layer B: Radix-width streaming with Ping-Pong complex LDS.
    const bool spill_risk
        = (r_vgprs >= 144u) || (orig_nreg >= 48u && r_vgprs >= 96u && max_factor <= 12u);
    const bool high_press = (r_vgprs >= 104u && max_factor <= 12u);
    const size_t wg_budget = spill_risk ? lds_cap : (high_press ? (lds_cap / 2) : 0);

    if(wg_budget > 0 && single_pp_lds > 0 && single_pp_lds <= wg_budget)
    {
        const unsigned int max_tpb_lds = static_cast<unsigned int>(wg_budget / single_pp_lds);
        const unsigned int max_tpb_wgs = std::min(max_wgs, 256u) / orig_tpt;
        const unsigned int max_tpb
            = std::max(1u, std::min({orig_tpb, max_tpb_lds, std::max(1u, max_tpb_wgs)}));

        unsigned int best_tpb   = 1u;
        size_t       best_t_cu  = 0;
        size_t       best_simds = 0;

        for(unsigned int tpb = 1u; tpb <= max_tpb; ++tpb)
        {
            const size_t wg_lds = static_cast<size_t>(tpb) * single_pp_lds;
            if(wg_lds > lds_cap)
                continue;
            const size_t wgs_cu = std::min<size_t>(lds_cap / wg_lds, 16u);
            const size_t t_cu   = static_cast<size_t>(tpb) * wgs_cu;
            const size_t simds  = std::min<size_t>(wgs_cu, 4u);
            if(std::tie(t_cu, simds, tpb) > std::tie(best_t_cu, best_simds, best_tpb))
            {
                best_tpb   = tpb;
                best_t_cu  = t_cu;
                best_simds = simds;
            }
        }

        bool accept = spill_risk;
        if(!accept)
        {
            const size_t base_lds
                = kernel.half_lds ? (static_cast<size_t>(orig_tpb) * length * cbytes / 2)
                                  : (static_cast<size_t>(orig_tpb) * length * cbytes);
            const size_t base_wgs_cu
                = base_lds > 0 ? std::min<size_t>(lds_cap / base_lds, 16u) : 16u;
            const size_t base_t_cu = static_cast<size_t>(orig_tpb) * base_wgs_cu;
            accept                 = (best_t_cu >= base_t_cu);
        }

        if(accept)
        {
            plan.ping_pong_streaming  = true;
            plan.half_lds             = false;
            plan.lds_buffers          = lds_bufs;
            plan.transforms_per_block = best_tpb;
            plan.workgroup_size       = orig_tpt * best_tpb;
            return plan;
        }
    }

    // Layer C: Dynamic high-TPT promotion for large transforms exceeding Ping-Pong LDS.
    if(single_pp_lds > lds_cap && r_vgprs >= 120u)
    {
        const size_t unit_lds = kernel.half_lds ? (static_cast<size_t>(length) * cbytes / 2)
                                                : (static_cast<size_t>(length) * cbytes);
        if(unit_lds <= lds_cap)
        {
            std::set<unsigned int> prods{1u};
            for(const auto factor : kernel.factors)
            {
                const auto             f = static_cast<unsigned int>(factor);
                std::vector<unsigned int> next;
                next.reserve(prods.size());
                for(const auto p : prods)
                {
                    if(p <= length / f)
                        next.push_back(p * f);
                }
                prods.insert(next.begin(), next.end());
            }

            const unsigned int max_tpt = std::min(512u, max_wgs);
            const unsigned int max_active_tpt
                = std::min(length / 2u, 2u * (length / max_factor));

            bool         found    = false;
            unsigned int best_tpt = orig_tpt;
            std::tuple<unsigned int, unsigned int, unsigned int, int, int> best_score{};

            for(const auto cand_tpt : prods)
            {
                if(cand_tpt <= orig_tpt || cand_tpt > max_tpt || cand_tpt > max_active_tpt)
                    continue;
                const unsigned int cand_nreg = sbrr_streaming_detail::compute_nregisters(
                    length, kernel.factors, cand_tpt);
                if(cand_nreg >= orig_nreg || cand_nreg * vpe > 80u)
                    continue;

                const unsigned int waves = (cand_tpt + warp_size - 1u) / warp_size;
                const unsigned int eff_bp
                    = (cand_tpt * 10000u) / (waves * warp_size);
                const unsigned int tier64 = (cand_nreg * vpe <= 64u) ? 1u : 0u;
                const unsigned int rl
                    = sbrr_streaming_detail::count_register_local_passes(kernel.factors, cand_tpt);
                const auto score = std::make_tuple(
                    tier64, eff_bp, rl, -static_cast<int>(waves), -static_cast<int>(cand_nreg));
                if(!found || score > best_score)
                {
                    found      = true;
                    best_score = score;
                    best_tpt   = cand_tpt;
                }
            }

            if(found)
            {
                plan.threads_per_transform = best_tpt;
                plan.transforms_per_block  = 1u;
                plan.workgroup_size        = best_tpt;
                plan.promoted_tpt          = true;
                return plan;
            }
        }
    }

    return plan;
}

inline SbrrExecutionPlan ResolveSbrrExecutionPlan(const LeafNode& node, const FFTKernel& kernel)
{
    return ResolveSbrrExecutionPlan(node.scheme, node.precision, node.ebtype, node.real_io.role,
                                    node.fuseBlue, node.large1D, node.dir2regMode, node.deviceProp, kernel);
}
