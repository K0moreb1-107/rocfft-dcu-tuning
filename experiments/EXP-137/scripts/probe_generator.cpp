// Host generator probe for the selected inverse rows and representative controls.
#include "rtc_stockham_gen.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

struct ProbeCase
{
    const char*               label;
    RealBlockRole             role;
    unsigned int              columns;
    unsigned int              rows;
    unsigned int              threads;
    unsigned int              transforms_per_block;
    std::vector<unsigned int> factors;
};

int main(int argc, char** argv)
try
{
    if(argc != 3)
        return 2;
    const auto        output    = std::filesystem::path(argv[1]);
    const bool        reference = std::string(argv[2]) == "reference";
    const ProbeCase   cases[]   = {
        {"q625-baseline", RealBlockRole::PackedInverseRows, 256, 625, 125, 1, {5, 5, 5, 5}},
        {"q625-odd", RealBlockRole::PackedOddInverseRows, 256, 625, 125, 1, {5, 5, 5, 5}},
        {"q1331-baseline", RealBlockRole::PackedInverseRows, 512, 1331, 121, 1, {11, 11, 11}},
        {"q1331-odd", RealBlockRole::PackedOddInverseRows, 512, 1331, 121, 1, {11, 11, 11}},
        {"even-inverse", RealBlockRole::PackedInverseRows, 1024, 512, 128, 4, {8, 8, 8}},
        {"odd-multirow", RealBlockRole::PackedInverseRows, 243, 243, 27, 8, {3, 3, 3, 3, 3}},
        {"forward", RealBlockRole::FoldedSpectrumRows, 256, 625, 125, 1, {5, 5, 5, 5}},
        {"inverse-column", RealBlockRole::FoldedPackedColumns, 512, 1331, 64, 4, {8, 8, 8}},
    };
    for(const auto& shape : cases)
    {
        const auto  role   = shape.role;
        const bool  odd    = role == RealBlockRole::PackedOddInverseRows;
        const bool  column = role == RealBlockRole::FoldedPackedColumns;
        const bool  inverse = role != RealBlockRole::FoldedSpectrumRows;
        const auto  scheme = column ? CS_KERNEL_STOCKHAM_BLOCK_CC : CS_KERNEL_STOCKHAM_BLOCK_RC;
        const auto  transpose
            = column ? NONE : (shape.columns % shape.transforms_per_block ? TILE_UNALIGNED : TILE_ALIGNED);
        const auto  n = 2ul * shape.columns * shape.rows;
        const auto  precision = rocfft_precision_double;
        const auto  placement = rocfft_placement_notinplace;
        const auto  type      = rocfft_array_type_complex_interleaved;
        const auto  direct    = DirectRegType::TRY_ENABLE_IF_SUPPORT;
        const auto  intrinsic = IntrinsicAccessType::DISABLE_BOTH;
        const int   direction = inverse ? 1 : -1;
        if(reference && odd)
            continue;
        StockhamGeneratorSpecs specs(
            shape.factors, {}, {static_cast<unsigned int>(precision)},
            shape.threads * shape.transforms_per_block, PrintScheme(scheme));
        specs.threads_per_transform       = shape.threads;
        specs.wgs_is_derived              = true;
        specs.half_lds                    = column;
        specs.direct_to_from_reg          = true;
        specs.static_initial_reg_load     = true;
        specs.static_initial_reg_load_linear = !column;
        specs.static_dim                  = 2;
        specs.real_io = {role, RealBlockLoad::LDS, n, shape.columns, shape.rows};
        if(column || !inverse || RealBlockIO::CanRegisterPre(shape.rows, shape.factors.front(), shape.threads))
            specs.real_io.load = RealBlockLoad::Registers;
        const bool expected_odd = !column && inverse && shape.rows % 2
                                  && RealBlockIO::CanUseSingleRowOutput(shape.rows, shape.factors.back(),
                                                                       shape.threads, shape.transforms_per_block);
        if(odd && (!expected_odd || specs.real_io.SmallPhaseLength(direction)
                   || !specs.real_io.IsOutputBoundary() || !specs.real_io.IsCCLocal()
                   || specs.real_io.load != RealBlockLoad::LDS))
            throw std::runtime_error("invalid odd inverse role");
        if(!column && inverse && !odd && specs.real_io.SmallPhaseLength(direction) != shape.rows)
            throw std::runtime_error("baseline inverse phase length");
        const size_t                  base  = column ? 8 : 0;
        const size_t                  steps = column ? 3 : 0;
        const StockhamGeneratorSpecs  empty({}, {}, {}, 0, "");
        const StockhamPartialPassParams pp;
        for(const bool callbacks : {false, true})
        {
            auto cb = CallbackType::NONE;
            if(callbacks)
                cb = !column && inverse ? CallbackType::USER_LOAD_STORE_C2R : CallbackType::USER_LOAD_STORE;
            StoreOps store;
            if(callbacks)
                store.scale_factor = .375;
            const auto name = stockham_rtc_kernel_name(specs, empty, scheme, direction, precision,
                                                       placement, type, type, !column, base, steps, false,
                                                       direct, intrinsic, transpose, cb, BFT_NONE,
                                                       PPT_NONE, pp, std::nullopt, store);
            const auto code = stockham_rtc(specs, empty, pp, nullptr, name, scheme, direction,
                                           precision, placement, type, type, !column, base, steps,
                                           false, direct, intrinsic, transpose, cb, BFT_NONE,
                                           PPT_NONE, std::nullopt, store);
            const auto file = output / (std::string(shape.label) + (callbacks ? "-callback" : "") + ".cpp");
            std::ofstream stream(file);
            stream.exceptions(std::ios::failbit | std::ios::badbit);
            stream << code;
        }
    }
    return 0;
}
catch(const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
