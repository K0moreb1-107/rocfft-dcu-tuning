#include "rtc_stockham_gen.h"
#include "sbrr_tpt_plan.h"
#include "device/generator/stockham_gen.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct PlanCase
{
    const char*         name;
    rocfft_precision    prec;
    std::vector<size_t> factors;
    unsigned int        orig_tpt;
    unsigned int        orig_tpb;
    unsigned int        orig_wgs;
    bool                half_lds;
    bool                expect_promo;
    unsigned int        expect_tpt;
    unsigned int        expect_tpb;
    unsigned int        expect_wgs;
};

static hipDeviceProp_t make_gfx936_prop()
{
    hipDeviceProp_t p{};
    p.sharedMemPerBlock  = 65536;
    p.warpSize           = 64;
    p.maxThreadsPerBlock = 1024;
    return p;
}

static void emit_real_rtc(const std::string&         out_dir,
                          const std::string&         tag,
                          rocfft_precision           prec,
                          int                        dir,
                          rocfft_result_placement    place,
                          const SbrrTptPlan&         plan,
                          bool                       half_lds,
                          const std::vector<size_t>& factors_sz)
{
    std::vector<unsigned int> factors(factors_sz.begin(), factors_sz.end());
    std::vector<unsigned int> precisions = {static_cast<unsigned int>(prec)};
    StockhamGeneratorSpecs specs(factors, {}, precisions, plan.workgroup_size, "CS_KERNEL_STOCKHAM");
    specs.threads_per_transform = plan.threads_per_transform;
    specs.half_lds              = half_lds;
    specs.direct_to_from_reg    = true;
    specs.wgs_is_derived        = true;
    specs.static_dim            = 1;
    StockhamPartialPassParams pp;
    auto CI = rocfft_array_type_complex_interleaved;
    std::string kname = stockham_rtc_kernel_name(
        specs, specs, CS_KERNEL_STOCKHAM, dir, prec, place,
        CI, CI, true, 0, 0, false,
        DirectRegType::TRY_ENABLE_IF_SUPPORT,
        IntrinsicAccessType::DISABLE_BOTH, SBRC_TRANSPOSE_TYPE::NONE,
        CallbackType::NONE, BFT_NONE, PPT_NONE, pp, std::nullopt, std::nullopt);
    std::string src = stockham_rtc(
        specs, specs, pp, nullptr, kname, CS_KERNEL_STOCKHAM, dir, prec, place,
        CI, CI, true, 0, 0, false,
        DirectRegType::TRY_ENABLE_IF_SUPPORT,
        IntrinsicAccessType::DISABLE_BOTH, SBRC_TRANSPOSE_TYPE::NONE,
        CallbackType::NONE, BFT_NONE, PPT_NONE, std::nullopt, std::nullopt);
    std::ofstream ofs(out_dir + "/" + tag + ".hip");
    ofs << src;
}

int main(int argc, char** argv)
{
    std::string out_dir = argc > 1 ? argv[1] : ".";
    hipDeviceProp_t prop = make_gfx936_prop();

    const std::vector<PlanCase> cases = {
        // 15 DP Layer-C promotions
        {"595_dp",  rocfft_precision_double, {7,17,5},           17,  3,  51, true,  true,  35, 3, 105},
        {"1925_dp", rocfft_precision_double, {7,11,5,5},         55,  1,  55, true,  true, 385, 1, 385},
        {"1960_dp", rocfft_precision_double, {4,7,2,7,5},        56,  1,  56, true,  true, 490, 1, 490},
        {"2160_dp", rocfft_precision_double, {10,6,6,6},         60,  1,  60, true,  true, 360, 1, 360},
        {"2250_dp", rocfft_precision_double, {10,3,5,3,5},       90,  1,  90, true,  true, 250, 1, 250},
        {"2401_dp", rocfft_precision_double, {7,7,7,7},          49,  1,  49, true,  true, 343, 1, 343},
        {"2430_dp", rocfft_precision_double, {10,3,3,3,3,3},     81,  1,  81, true,  true, 243, 1, 243},
        {"2700_dp", rocfft_precision_double, {3,10,10,3,3},      90,  1,  90, true,  true, 300, 1, 300},
        {"2880_dp", rocfft_precision_double, {10,6,6,2,2,2},     96,  1,  96, true,  true, 360, 1, 360},
        {"3000_dp", rocfft_precision_double, {10,3,10,10},      100,  1, 100, true,  true, 300, 1, 300},
        {"3240_dp", rocfft_precision_double, {3,3,10,6,6},      108,  1, 108, true,  true, 360, 1, 360},
        {"3600_dp", rocfft_precision_double, {10,10,6,6},       120,  1, 120, true,  true, 360, 1, 360},
        {"3750_dp", rocfft_precision_double, {3,5,5,10,5},      125,  1, 125, true,  true, 375, 1, 375},
        {"3840_dp", rocfft_precision_double, {10,6,2,2,2,2,2,2},128,  1, 128, true,  true, 384, 1, 384},
        {"4050_dp", rocfft_precision_double, {10,5,3,3,3,3},    135,  1, 135, true,  true, 405, 1, 405},
        // 1 SP Layer-C promotion
        {"2401_sp", rocfft_precision_single, {7,7,7,7},          49,  3, 147, true,  true, 343, 1, 343},
        // 11 negative guards (must NOT promote)
        {"150_dp",  rocfft_precision_double, {10,5,3},            5, 12,  60, true,  false,  5, 12,  60},
        {"357_dp",  rocfft_precision_double, {17,3,7},           17, 11, 187, true,  false, 17, 11, 187},
        {"408_dp",  rocfft_precision_double, {17,3,8},           17,  3,  51, true,  false, 17,  3,  51},
        {"425_dp",  rocfft_precision_double, {17,5,5},           17,  3,  51, true,  false, 17,  3,  51},
        {"480_dp",  rocfft_precision_double, {10,8,6},           16,  4,  64, true,  false, 16,  4,  64},
        {"512_dp",  rocfft_precision_double, {8,8,8},            64,  1,  64, true,  false, 64,  1,  64},
        {"1024_dp", rocfft_precision_double, {8,8,4,4},         128,  1, 128, true,  false,128,  1, 128},
        {"1375_dp", rocfft_precision_double, {11,5,5,5},         55,  1,  55, true,  true, 275,  1, 275},
        {"1377_dp", rocfft_precision_double, {17,3,9,3},         51,  1,  51, true,  false, 51,  1,  51},
        {"1683_dp", rocfft_precision_double, {17,3,11,3},        51,  1,  51, true,  false, 51,  1,  51},
        {"595_sp",  rocfft_precision_single, {7,17,5},           17,  3,  51, true,  false, 17,  3,  51},
    };

    printf("=== 3. C++ ResolveSbrrTptPlan Unit Tests (%zu + 3 guard cases) ===\n", cases.size());
    for(const auto& c : cases)
    {
        FFTKernel k{};
        k.factors                  = c.factors;
        k.threads_per_transform[0] = c.orig_tpt;
        k.transforms_per_block     = c.orig_tpb;
        k.workgroup_size           = c.orig_wgs;
        k.half_lds                 = c.half_lds;
        k.direct_to_from_reg       = true;

        auto plan = ResolveSbrrTptPlan(CS_KERNEL_STOCKHAM,
                                       c.prec,
                                       EmbeddedType::NONE,
                                       RealBlockRole::None,
                                       BFT_NONE,
                                       0,
                                       DirectRegType::TRY_ENABLE_IF_SUPPORT,
                                       prop,
                                       k);
        bool ok = (plan.promoted_tpt == c.expect_promo)
                  && (plan.threads_per_transform == c.expect_tpt)
                  && (plan.transforms_per_block == c.expect_tpb)
                  && (plan.workgroup_size == c.expect_wgs);
        printf("  %-8s promo=%d tpt=%3u tpb=%2u wgs=%3u [%s]\n",
               c.name, (int)plan.promoted_tpt, plan.threads_per_transform,
               plan.transforms_per_block, plan.workgroup_size, ok ? "PASS" : "FAIL");
        fflush(stdout); assert(ok);

        if(c.expect_promo)
        {
            emit_real_rtc(out_dir, std::string("real_") + c.name + "_fwd_op",
                          c.prec, -1, rocfft_placement_notinplace, plan, c.half_lds, c.factors);
            if(std::string(c.name) == "595_dp" || std::string(c.name) == "1925_dp" || std::string(c.name) == "1960_dp")
            {
                emit_real_rtc(out_dir, std::string("real_") + c.name + "_back_ip",
                              c.prec, 1, rocfft_placement_inplace, plan, c.half_lds, c.factors);
            }
        }
    }

    FFTKernel k595{};
    k595.factors = {7, 17, 5};
    k595.threads_per_transform[0] = 17;
    k595.transforms_per_block = 3;
    k595.workgroup_size = 51;
    k595.half_lds = true;
    k595.direct_to_from_reg = true;
    assert(!ResolveSbrrTptPlan(CS_KERNEL_STOCKHAM, rocfft_precision_double, EmbeddedType::Real2C_POST,
                               RealBlockRole::None, BFT_NONE, 0, DirectRegType::TRY_ENABLE_IF_SUPPORT, prop, k595).promoted_tpt);
    assert(!ResolveSbrrTptPlan(CS_KERNEL_STOCKHAM, rocfft_precision_double, EmbeddedType::NONE,
                               RealBlockRole::FoldedPackedColumns, BFT_NONE, 0, DirectRegType::TRY_ENABLE_IF_SUPPORT, prop, k595).promoted_tpt);
    assert(!ResolveSbrrTptPlan(CS_KERNEL_STOCKHAM, rocfft_precision_double, EmbeddedType::NONE,
                               RealBlockRole::None, BFT_NONE, 1024, DirectRegType::TRY_ENABLE_IF_SUPPORT, prop, k595).promoted_tpt);
    printf("  Extra guard checks (ebtype/real_io/large1D): PASS\n");
    return 0;
}
