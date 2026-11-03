#include "rtc_stockham_gen.h"
#include "rtc_transpose_gen.h"
#include <fstream>
#include <iostream>
#include <sstream>

int main(int argc, char** argv)
{
    if(argc != 3)
        return 2;
    std::ifstream matrix(argv[1]);
    std::string kind, id, factors_text;
    size_t l, r;
    int role, direction, callbacks, half;
    unsigned int tpt, wgs;
    while(matrix >> kind >> id >> l >> r >> role >> direction >> callbacks
                 >> factors_text >> tpt >> wgs >> half)
    {
        RealBlockIO io{static_cast<RealBlockRole>(role), RealBlockLoad::Registers, 2*l*r, l, r};
        CallbackType cb = CallbackType::NONE;
        if(callbacks)
            cb = role == 8 && direction == -1 ? CallbackType::USER_LOAD_STORE_R2C
               : role == 10 && direction == 1 ? CallbackType::USER_LOAD_STORE_C2R
                                             : CallbackType::USER_LOAD_STORE;
        std::string name, code;
        if(kind == "transpose")
        {
            size_t steps = 0;
            if(role == 9)
                for(size_t v = io.n - 1; v; v >>= 8)
                    ++steps;
            TransposeSpecs specs{32, 32, 2, rocfft_precision_double,
                                 rocfft_array_type_complex_interleaved,
                                 rocfft_array_type_complex_interleaved,
                                 steps, direction, false, false, cb, {}, {}, false, io};
            name = transpose_rtc_kernel_name(specs);
            code = transpose_rtc(name, specs);
        }
        else
        {
            std::vector<unsigned int> factors;
            std::stringstream text(factors_text);
            std::string value;
            while(std::getline(text, value, ','))
                factors.push_back(std::stoul(value));
            StockhamGeneratorSpecs specs(factors, {}, {rocfft_precision_double}, wgs, "CS_KERNEL_STOCKHAM");
            specs.threads_per_transform = tpt;
            specs.half_lds = half;
            specs.direct_to_from_reg = true;
            specs.wgs_is_derived = true;
            specs.static_dim = 2;
            specs.real_io = io;
            StockhamPartialPassParams partial;
            name = stockham_rtc_kernel_name(specs, specs, CS_KERNEL_STOCKHAM,
                      direction, rocfft_precision_double, rocfft_placement_notinplace,
                      rocfft_array_type_complex_interleaved, rocfft_array_type_complex_interleaved,
                      false, 0, 0, false, DirectRegType::TRY_ENABLE_IF_SUPPORT,
                      IntrinsicAccessType::DISABLE_BOTH, NONE, cb, BFT_NONE, PPT_NONE, partial, {}, {});
            code = stockham_rtc(specs, specs, partial, nullptr, name, CS_KERNEL_STOCKHAM,
                      direction, rocfft_precision_double, rocfft_placement_notinplace,
                      rocfft_array_type_complex_interleaved, rocfft_array_type_complex_interleaved,
                      false, 0, 0, false, DirectRegType::TRY_ENABLE_IF_SUPPORT,
                      IntrinsicAccessType::DISABLE_BOTH, NONE, cb, BFT_NONE, PPT_NONE, {}, {});
        }
        std::ofstream(std::string(argv[2]) + "/" + id + ".cpp") << code;
        std::cout << id << ' ' << name << ' ' << code.size() << '\n';
    }
}
