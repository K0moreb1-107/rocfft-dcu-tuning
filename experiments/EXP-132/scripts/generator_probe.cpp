#include <functional>
using namespace std::placeholders;

#include "generator.h"
#include "stockham_gen_cc.h"
#include "stockham_gen_cr.h"
#include "stockham_gen_rc.h"
#include "stockham_gen_rr.h"
#include <iostream>
#include <memory>
#include <sstream>

int main()
{
    std::string id, scheme, factor_list;
    unsigned int tpt, wgs, precision, half, direct, write_guard;
    while(std::cin >> id >> scheme >> factor_list >> tpt >> wgs >> precision >> half >> direct
          >> write_guard)
    {
        std::vector<unsigned int> factors;
        std::stringstream input(factor_list);
        std::string factor;
        while(std::getline(input, factor, ','))
            factors.push_back(std::stoul(factor));
        StockhamGeneratorSpecs specs(factors, {}, {precision}, wgs, scheme);
        specs.threads_per_transform = tpt;
        specs.half_lds = half;
        specs.direct_to_from_reg = direct;
        specs.wgs_is_derived = true;
        std::unique_ptr<StockhamKernel> kernel;
        if(scheme == "CS_KERNEL_STOCKHAM_BLOCK_CC")
            kernel = std::make_unique<StockhamKernelCC>(specs, false, false);
        else if(scheme == "CS_KERNEL_STOCKHAM_BLOCK_RC")
            kernel = std::make_unique<StockhamKernelRC>(specs, false);
        else if(scheme == "CS_KERNEL_STOCKHAM_BLOCK_CR")
            kernel = std::make_unique<StockhamKernelCR>(specs);
        else
            kernel = std::make_unique<StockhamKernelRR>(specs);
        kernel->writeGuard = write_guard;
        const auto code = kernel->generate_device_function().render();
        std::cout << id << ' ' << code.size() << '\n' << code << '\n';
    }
}
