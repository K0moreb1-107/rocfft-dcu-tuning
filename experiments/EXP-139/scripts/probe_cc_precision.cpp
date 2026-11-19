#include "function_pool.h"
#include "rtc_stockham_gen.h"
#include "arithmetic.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

// Exercise each CC boundary role with the candidate generator and the registered kernel geometry.
static void generate(const std::filesystem::path& out,
                     const function_pool& pool,
                     rocfft_precision precision,
                     unsigned int columns,
                     unsigned int rows,
                     bool column,
                     bool inverse)
{
    const auto n = 2ul * columns * rows;
    const auto scheme = column ? CS_KERNEL_STOCKHAM_BLOCK_CC : CS_KERNEL_STOCKHAM_BLOCK_RC;
    const auto length = column ? columns : rows;
    auto tile = column ? NONE : TILE_ALIGNED;
    if(!column && columns % pool.get_kernel(FMKey(rows, precision, scheme, tile)).transforms_per_block)
        tile = TILE_UNALIGNED;
    const auto kernel = pool.get_kernel(FMKey(length, precision, scheme, tile));
    const auto threads = kernel.threads_per_transform[0];
    auto role = column ? (inverse ? RealBlockRole::FoldedPackedColumns : RealBlockRole::LocalPostColumns)
                       : (inverse ? RealBlockRole::PackedInverseRows : RealBlockRole::FoldedSpectrumRows);
    if(!column && inverse && rows % 2
       && RealBlockIO::CanUseSingleRowOutput(rows, kernel.factors.back(), threads, kernel.transforms_per_block))
        role = RealBlockRole::PackedOddInverseRows;
    StockhamGeneratorSpecs specs({kernel.factors.begin(), kernel.factors.end()}, {},
                                 {static_cast<unsigned>(precision)}, kernel.workgroup_size, PrintScheme(scheme));
    specs.threads_per_transform = threads;
    specs.wgs_is_derived = true;
    specs.half_lds = kernel.half_lds;
    specs.direct_to_from_reg = true;
    specs.static_initial_reg_load = true;
    specs.static_initial_reg_load_linear = !column;
    specs.static_dim = 2;
    specs.real_io = {role, RealBlockLoad::Registers, n, columns, rows};
    if(specs.real_io.IsPackedInverseRows() && !RealBlockIO::CanRegisterPre(rows, kernel.factors.front(), threads))
        specs.real_io.load = RealBlockLoad::LDS;
    if(role == RealBlockRole::FoldedSpectrumRows && !RealBlockIO::CanRegisterInput(threads, kernel.workgroup_size))
        specs.real_io.load = RealBlockLoad::LDS;
    size_t base = 0, steps = 0;
    if(column && inverse)
    {
        // Every shape in this probe has n >= 65536. The small 3-step table has base 6 here.
        base = kernel.use_3steps_for_length(n) ? 6 : 8;
        steps = DivRoundingUp<size_t>(CeilPo2(n), base);
    }
    const auto type = rocfft_array_type_complex_interleaved;
    const auto placement = rocfft_placement_notinplace;
    const auto direct = DirectRegType::TRY_ENABLE_IF_SUPPORT;
    const auto intrinsic = IntrinsicAccessType::DISABLE_BOTH;
    const int dir = inverse ? 1 : -1;
    const StockhamGeneratorSpecs empty({}, {}, {}, 0, "");
    const StockhamPartialPassParams pp;
    for(bool callbacks : {false,true})
    {
        auto cb = CallbackType::NONE;
        if(callbacks)
            cb = role == RealBlockRole::LocalPostColumns ? CallbackType::USER_LOAD_STORE_R2C
                 : specs.real_io.IsPackedInverseRows() ? CallbackType::USER_LOAD_STORE_C2R
                                                      : CallbackType::USER_LOAD_STORE;
        StoreOps store;
        if(callbacks && specs.real_io.IsOutputBoundary())
            store.scale_factor = 0.375;
        const auto name = stockham_rtc_kernel_name(specs, empty, scheme, dir, precision, placement, type,
                             type, !column, base, steps, false, direct, intrinsic, tile, cb, BFT_NONE,
                             PPT_NONE, pp, std::nullopt, store);
        const auto code = stockham_rtc(specs, empty, pp, nullptr, name, scheme, dir, precision, placement,
                             type, type, !column, base, steps, false, direct, intrinsic, tile, cb,
                             BFT_NONE, PPT_NONE, std::nullopt, store);
        const std::string label = precision == rocfft_precision_half ? "fp16"
                                      : precision == rocfft_precision_single ? "fp32" : "fp64";
        const auto file = out / (label + "-" + std::to_string(n) + "-role" + std::to_string(int(role))
                                + (callbacks ? "-callback" : "") + ".cpp");
        std::ofstream stream(file);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream << "#include <hip/hip_runtime.h>\n" << code;
    }
}

int main(int argc, char** argv)
try
{
    if(argc != 2)
        return 2;
    function_pool pool(65536);
    for(auto precision : {rocfft_precision_half, rocfft_precision_single, rocfft_precision_double})
        for(auto shape : {std::pair<unsigned,unsigned>{60,1331}, {72,1331}, {1024,1331},
                          {1024,625}, {81,512}, {243,243}})
            for(bool column : {false,true})
                for(bool inverse : {false,true})
                    generate(argv[1], pool, precision, shape.first, shape.second, column, inverse);
    return 0;
}
catch(const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
