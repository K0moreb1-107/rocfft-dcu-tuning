
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cassert>
#include "rtc_stockham_gen.h"
#include "sbrr_streaming_plan.h"
#include "device/generator/stockham_gen.h"

static void test_plan_resolver()
{
    std::cout << "=== 2. C++ ResolveSbrrExecutionPlan Unit Tests ===\n";
    hipDeviceProp_t prop{};
    prop.sharedMemPerBlock  = 65536;
    prop.warpSize           = 64;
    prop.maxThreadsPerBlock = 1024;

    struct Case {
        const char* name;
        rocfft_precision prec;
        std::vector<size_t> factors;
        int wgs, tpt, tpb;
        bool half_lds, dir_reg;
        bool exp_pp, exp_promo;
        unsigned int exp_tpt, exp_tpb, exp_wgs, exp_bufs;
    };
    std::vector<Case> cases = {
        {"595_dp",  rocfft_precision_double, {7,17,5},             51,  17, 3, true, true,  true,  false,  17, 1,  17, 2},
        {"1960_dp", rocfft_precision_double, {4,7,2,7,5},          56,  56, 1, true, true,  true,  false,  56, 1,  56, 2},
        {"1925_dp", rocfft_precision_double, {7,11,5,5},           55,  55, 1, true, true,  true,  false,  55, 1,  55, 2},
        {"2401_dp", rocfft_precision_double, {7,7,7,7},            49,  49, 1, true, true,  false, true,  343, 1, 343, 1},
        {"2401_sp", rocfft_precision_single, {7,7,7,7},           147,  49, 3, true, true,  true,  false,  49, 1,  49, 2},
        {"2700_dp", rocfft_precision_double, {3,10,10,3,3},        90,  90, 1, true, true,  false, true,  300, 1, 300, 1},
        {"2880_dp", rocfft_precision_double, {10,6,6,2,2,2},       96,  96, 1, true, true,  false, true,  360, 1, 360, 1},
        {"3240_dp", rocfft_precision_double, {3,3,10,6,6},        108, 108, 1, true, true,  false, true,  360, 1, 360, 1},
        {"3600_dp", rocfft_precision_double, {10,10,6,6},         120, 120, 1, true, true,  false, true,  360, 1, 360, 1},
        {"3840_dp", rocfft_precision_double, {10,6,2,2,2,2,2,2},  128, 128, 1, true, true,  false, true,  384, 1, 384, 1},
        {"480_dp",  rocfft_precision_double, {10,8,6},             64,  16, 4, true, true,  false, false,  16, 4,  64, 1},
        {"408_dp",  rocfft_precision_double, {17,3,8},             51,  17, 3, true, true,  false, false,  17, 3,  51, 1},
        {"150_dp",  rocfft_precision_double, {10,5,3},             60,   5,12, true, true,  false, false,   5,12,  60, 1},
        {"1377_dp", rocfft_precision_double, {17,3,9,3},           51,  51, 1, true, true,  false, false,  51, 1,  51, 1},
        {"512_dp",  rocfft_precision_double, {8,8,8},              64,  64, 1, true, true,  false, false,  64, 1,  64, 1},
        {"1024_dp", rocfft_precision_double, {8,8,4,4},           128, 128, 1, true, true,  false, false, 128, 1, 128, 1},
        {"595_sp",  rocfft_precision_single, {7,17,5},             51,  17, 3, true, true,  false, false,  17, 3,  51, 1},
    };

    for(const auto& c : cases)
    {
        FFTKernel k{};
        k.workgroup_size = c.wgs;
        k.transforms_per_block = c.tpb;
        k.factors = c.factors;
        k.threads_per_transform = {c.tpt, 0};
        k.half_lds = c.half_lds;
        k.direct_to_from_reg = c.dir_reg;
        auto p = ResolveSbrrExecutionPlan(CS_KERNEL_STOCKHAM, c.prec, EmbeddedType::NONE,
            RealBlockRole::None, BFT_NONE, 0, DirectRegType::TRY_ENABLE_IF_SUPPORT, prop, k);
        bool ok = (p.ping_pong_streaming == c.exp_pp) && (p.promoted_tpt == c.exp_promo)
                  && (p.threads_per_transform == c.exp_tpt) && (p.transforms_per_block == c.exp_tpb)
                  && (p.workgroup_size == c.exp_wgs) && (p.lds_buffers == c.exp_bufs);
        std::cout << "  " << c.name << ": pp=" << p.ping_pong_streaming << " promo=" << p.promoted_tpt
                  << " tpt=" << p.threads_per_transform << " tpb=" << p.transforms_per_block
                  << " wgs=" << p.workgroup_size << " bufs=" << p.lds_buffers
                  << " half=" << p.half_lds << (ok ? " [PASS]\n" : " [FAIL]\n");
        assert(ok);
    }
}

static void emit_real_rtc(const std::string& out_dir,
                          const std::string& tag,
                          rocfft_precision prec,
                          int dir,
                          rocfft_result_placement place,
                          rocfft_array_type in_type,
                          rocfft_array_type out_type,
                          bool unit_stride,
                          CallbackType cbtype,
                          unsigned int wgs,
                          unsigned int tpt,
                          bool ping_pong,
                          bool half_lds,
                          std::vector<unsigned int> factors)
{
    std::vector<unsigned int> precisions = {static_cast<unsigned int>(prec)};
    StockhamGeneratorSpecs specs(factors, {}, precisions, wgs, "CS_KERNEL_STOCKHAM");
    specs.threads_per_transform = tpt;
    specs.half_lds = half_lds;
    specs.ping_pong_streaming = ping_pong;
    specs.direct_to_from_reg = true;
    specs.wgs_is_derived = true;
    specs.static_dim = 1;
    StockhamPartialPassParams pp;
    std::string kname = stockham_rtc_kernel_name(
        specs, specs, CS_KERNEL_STOCKHAM, dir, prec, place,
        in_type, out_type, unit_stride, 0, 0, false,
        DirectRegType::TRY_ENABLE_IF_SUPPORT,
        IntrinsicAccessType::DISABLE_BOTH, SBRC_TRANSPOSE_TYPE::NONE,
        cbtype, BFT_NONE, PPT_NONE, pp, std::nullopt, std::nullopt);
    std::string src = stockham_rtc(
        specs, specs, pp, nullptr, kname, CS_KERNEL_STOCKHAM, dir, prec, place,
        in_type, out_type, unit_stride, 0, 0, false,
        DirectRegType::TRY_ENABLE_IF_SUPPORT,
        IntrinsicAccessType::DISABLE_BOTH, SBRC_TRANSPOSE_TYPE::NONE,
        cbtype, BFT_NONE, PPT_NONE, std::nullopt, std::nullopt);
    std::ofstream ofs(out_dir + "/" + tag + ".hip");
    ofs << src;
    std::cout << "  EMIT " << tag << " -> " << kname << " (" << src.size() << " bytes)\n";
}

int main(int argc, char** argv)
{
    if(argc != 2)
        return 2;
    test_plan_resolver();
    std::string out_dir = argv[1];
    std::cout << "=== 3. Emitting REAL Production RTC Kernels ===\n";
    auto CI = rocfft_array_type_complex_interleaved;
    auto CP = rocfft_array_type_complex_planar;
    auto OP = rocfft_placement_notinplace;
    auto IP = rocfft_placement_inplace;
    auto DP = rocfft_precision_double;
    auto SP = rocfft_precision_single;
    auto NO_CB = CallbackType::NONE;
    auto US_CB = CallbackType::USER_LOAD_STORE;

    emit_real_rtc(out_dir, "real_595_dp_fwd_op",        DP, -1, OP, CI, CI, true,  NO_CB, 17, 17, true,  false, {7,17,5});
    emit_real_rtc(out_dir, "real_595_dp_back_ip",       DP,  1, IP, CI, CI, true,  NO_CB, 17, 17, true,  false, {7,17,5});
    emit_real_rtc(out_dir, "real_595_dp_fwd_op_nonu",   DP, -1, OP, CI, CI, false, NO_CB, 17, 17, true,  false, {7,17,5});
    emit_real_rtc(out_dir, "real_595_dp_back_op_planar",DP,  1, OP, CP, CP, true,  NO_CB, 17, 17, true,  false, {7,17,5});
    emit_real_rtc(out_dir, "real_595_dp_fwd_op_cb",     DP, -1, OP, CI, CI, true,  US_CB, 17, 17, true,  false, {7,17,5});
    emit_real_rtc(out_dir, "real_1960_dp_fwd_op",       DP, -1, OP, CI, CI, true,  NO_CB, 56, 56, true,  false, {4,7,2,7,5});
    emit_real_rtc(out_dir, "real_1960_dp_back_ip",      DP,  1, IP, CI, CI, true,  NO_CB, 56, 56, true,  false, {4,7,2,7,5});
    emit_real_rtc(out_dir, "real_1925_dp_fwd_op",       DP, -1, OP, CI, CI, true,  NO_CB, 55, 55, true,  false, {7,11,5,5});
    emit_real_rtc(out_dir, "real_1925_dp_back_ip",      DP,  1, IP, CI, CI, true,  NO_CB, 55, 55, true,  false, {7,11,5,5});
    emit_real_rtc(out_dir, "real_2401_sp_fwd_op",       SP, -1, OP, CI, CI, true,  NO_CB, 49, 49, true,  false, {7,7,7,7});
    emit_real_rtc(out_dir, "real_34_dp_p2_back_ip",     DP,  1, IP, CI, CI, false, NO_CB, 17, 17, true,  false, {17,2});
    emit_real_rtc(out_dir, "real_595_dp_t85_guard",     DP, -1, OP, CI, CI, true,  NO_CB, 85, 85, true,  false, {7,17,5});
    emit_real_rtc(out_dir, "real_2401_dp_c343_fwd_op",  DP, -1, OP, CI, CI, true,  NO_CB,343,343, false, true,  {7,7,7,7});
    emit_real_rtc(out_dir, "real_2700_dp_c300_fwd_op",  DP, -1, OP, CI, CI, true,  NO_CB,300,300, false, true,  {3,10,10,3,3});
    emit_real_rtc(out_dir, "real_2880_dp_c360_fwd_op",  DP, -1, OP, CI, CI, true,  NO_CB,360,360, false, true,  {10,6,6,2,2,2});
    emit_real_rtc(out_dir, "real_3240_dp_c360_fwd_op",  DP, -1, OP, CI, CI, true,  NO_CB,360,360, false, true,  {3,3,10,6,6});
    emit_real_rtc(out_dir, "real_3600_dp_c360_fwd_op",  DP, -1, OP, CI, CI, true,  NO_CB,360,360, false, true,  {10,10,6,6});
    emit_real_rtc(out_dir, "real_3840_dp_c384_fwd_op",  DP, -1, OP, CI, CI, true,  NO_CB,384,384, false, true,  {10,6,2,2,2,2,2,2});
    return 0;
}
