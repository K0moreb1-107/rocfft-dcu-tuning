// Check the ordinary SBRR in-place, with strided batches, and with a store callback.
#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>
#include "rocfft_complex.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Complex = rocfft_complex<double>;

__device__ void scaled_store(Complex* buffer, size_t offset, Complex value, void*, void*)
{
    buffer[offset] = {2 * value.x, 2 * value.y};
    return;
}

__device__ auto store_pointer = scaled_store;

static void check(hipError_t status)
{
    if(status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

static void check(rocfft_status status)
{
    if(status != rocfft_status_success)
        throw std::runtime_error("rocFFT status " + std::to_string(status));
}

int main(int argc, char** argv) try
{
    if(argc != 2)
        throw std::runtime_error("Expected inplace, strided, or callback");
    const std::string mode = argv[1];
    const bool inplace = mode == "inplace", strided = mode == "strided", callback = mode == "callback";
    if(!inplace && !strided && !callback)
        throw std::runtime_error("Unrecognized layout");

    const size_t n = 1377, batch = strided ? 3 : 1;
    const size_t in_stride = strided ? 2 : 1, out_stride = strided ? 3 : 1;
    const size_t in_offset = strided ? 5 : 0, out_offset = strided ? 7 : 0;
    const size_t in_dist = n * in_stride + (strided ? 11 : 0);
    const size_t out_dist = n * out_stride + (strided ? 13 : 0);
    const size_t in_count = in_offset + batch * in_dist, out_count = out_offset + batch * out_dist;
    const Complex sentinel{173.0, -81.0};
    std::vector<Complex> input(in_count, sentinel), output(out_count, sentinel), expected(out_count, sentinel);
    const double tau = 2 * std::acos(-1.0);
    for(size_t b = 0; b < batch; ++b)
    {
        const size_t position = 7 + 2 * b;
        const double real = 0.375 + 0.25 * b, imag = -0.25;
        for(size_t k = 0; k < n; ++k)
        {
            input[in_offset + b * in_dist + k * in_stride] = k == position ? Complex{real, imag} : Complex{0, 0};
            const double angle = -tau * k * position / n, scale = callback ? 2 : 1;
            expected[out_offset + b * out_dist + k * out_stride]
                = {scale * (real * std::cos(angle) - imag * std::sin(angle)),
                   scale * (real * std::sin(angle) + imag * std::cos(angle))};
        }
    }

    check(rocfft_setup());
    rocfft_plan_description desc{};
    check(rocfft_plan_description_create(&desc));
    check(rocfft_plan_description_set_data_layout(desc,
        rocfft_array_type_complex_interleaved, rocfft_array_type_complex_interleaved,
        &in_offset, &out_offset, 1, &in_stride, in_dist, 1, &out_stride, out_dist));
    rocfft_plan plan{};
    check(rocfft_plan_create(&plan, inplace ? rocfft_placement_inplace : rocfft_placement_notinplace,
        rocfft_transform_type_complex_forward, rocfft_precision_double, 1, &n, batch, desc));
    rocfft_execution_info info{};
    check(rocfft_execution_info_create(&info));
    if(callback)
    {
        void *fn = nullptr, *data = nullptr;
        check(hipMemcpyFromSymbol(&fn, HIP_SYMBOL(store_pointer), sizeof(fn)));
        check(rocfft_execution_info_set_store_callback(info, &fn, &data, 0));
    }
    void *dev_in = nullptr, *dev_out = nullptr, *work = nullptr;
    size_t bytes = 0;
    check(rocfft_plan_get_work_buffer_size(plan, &bytes));
    if(bytes)
    {
        check(hipMalloc(&work, bytes));
        check(rocfft_execution_info_set_work_buffer(info, work, bytes));
    }
    check(hipMalloc(&dev_in, input.size() * sizeof(Complex)));
    check(hipMemcpy(dev_in, input.data(), input.size() * sizeof(Complex), hipMemcpyHostToDevice));
    if(inplace)
        dev_out = dev_in;
    else
    {
        check(hipMalloc(&dev_out, output.size() * sizeof(Complex)));
        check(hipMemcpy(dev_out, output.data(), output.size() * sizeof(Complex), hipMemcpyHostToDevice));
    }
    check(rocfft_execute(plan, &dev_in, inplace ? nullptr : &dev_out, info));
    check(hipDeviceSynchronize());
    check(hipMemcpy(output.data(), dev_out, output.size() * sizeof(Complex), hipMemcpyDeviceToHost));
    for(size_t i = 0; i < output.size(); ++i)
    {
        const double error = std::hypot(expected[i].x - output[i].x, expected[i].y - output[i].y);
        if(!(error < 1e-9))
            throw std::runtime_error("Incorrect result or overwritten padding at " + std::to_string(i));
    }
    if(work)
        check(hipFree(work));
    if(!inplace)
        check(hipFree(dev_out));
    check(hipFree(dev_in));
    check(rocfft_execution_info_destroy(info));
    check(rocfft_plan_destroy(plan));
    check(rocfft_plan_description_destroy(desc));
    check(rocfft_cleanup());
    std::cout << mode << " passed\n";
    return 0;
}
catch(const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
