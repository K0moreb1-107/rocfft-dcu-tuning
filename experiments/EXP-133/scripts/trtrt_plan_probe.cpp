#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

// Print the actual internal plan through one untimed zero-input execution.
// The public plan-print API only prints the user's transform description.
int main(int argc, char** argv)
{
    try
    {
        if(argc != 3)
            return 2;
        const size_t n = std::stoull(argv[1]);
        const std::string kind = argv[2];
        const auto type = kind == "d2z_1d" ? rocfft_transform_type_real_forward
                        : kind == "z2d_1d" ? rocfft_transform_type_real_inverse
                                            : rocfft_transform_type_complex_forward;
        auto fft = [](rocfft_status status) {
            if(status != rocfft_status_success)
                throw std::runtime_error("rocFFT status " + std::to_string(status));
        };
        auto hip = [](hipError_t status) {
            if(status != hipSuccess)
                throw std::runtime_error(hipGetErrorString(status));
        };
        fft(rocfft_setup());
        rocfft_plan plan = nullptr;
        fft(rocfft_plan_create(&plan, rocfft_placement_notinplace, type,
                               rocfft_precision_double, 1, &n, 1, nullptr));
        size_t work_bytes = 0;
        fft(rocfft_plan_get_work_buffer_size(plan, &work_bytes));
        void *input = nullptr, *output = nullptr, *work = nullptr;
        const size_t boundary_bytes = (n + 2) * sizeof(double) * 2;
        hip(hipMalloc(&input, boundary_bytes));
        hip(hipMalloc(&output, boundary_bytes));
        hip(hipMemset(input, 0, boundary_bytes));
        if(work_bytes)
            hip(hipMalloc(&work, work_bytes));
        rocfft_execution_info info = nullptr;
        fft(rocfft_execution_info_create(&info));
        if(work_bytes)
            fft(rocfft_execution_info_set_work_buffer(info, work, work_bytes));
        fft(rocfft_execute(plan, &input, &output, info));
        hip(hipDeviceSynchronize());
        fft(rocfft_execution_info_destroy(info));
        fft(rocfft_plan_destroy(plan));
        hip(hipFree(work));
        hip(hipFree(output));
        hip(hipFree(input));
        fft(rocfft_cleanup());
        std::cout << "UNTIMED_PLAN_PROBE_PASS " << n << ' ' << kind << '\n';
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
