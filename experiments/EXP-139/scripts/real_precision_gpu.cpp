// Native, bounded-input accuracy probe and event timing for real transforms.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocfft/rocfft.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#define HIP(call) do { auto status = (call); if(status != hipSuccess) throw std::runtime_error(std::string(#call) + ": " + hipGetErrorString(status)); } while(0)
#define FFT(call) do { auto status = (call); if(status != rocfft_status_success) throw std::runtime_error(std::string(#call) + ": " + std::to_string(status)); } while(0)

template<class T> T pack(double x) { return static_cast<T>(x); }
template<> __half pack(double x) { return __float2half(static_cast<float>(x)); }
template<class T> double unpack(T x) { return static_cast<double>(x); }
template<> double unpack(__half x) { return __half2float(x); }

template<class T>
int probe(size_t n, bool inverse, rocfft_precision precision, double epsilon, bool timing)
{
    const size_t complex_scalars = n + 2;
    std::vector<T> input(inverse ? complex_scalars : n, pack<T>(0));
    std::vector<T> output(inverse ? n : complex_scalars);
    // Include interior, DC, near-Nyquist and terminal locations. All inputs
    // are exactly representable and have a bounded unnormalized transform.
    if(inverse) {
        input[0] = pack<T>(0.5);
        input[n] = pack<T>(-0.25);
        input[2] = pack<T>(0.125);
        input[3] = pack<T>(-0.0625);
        input[n-2] = pack<T>(-0.03125);
        input[n-1] = pack<T>(0.125);
    } else {
        input[0] = pack<T>(0.5);
        input[1] = pack<T>(-0.25);
        input[n/2-1] = pack<T>(0.125);
        input[n-1] = pack<T>(0.0625);
    }
    FFT(rocfft_setup());
    rocfft_plan plan{};
    FFT(rocfft_plan_create(&plan, rocfft_placement_notinplace,
        inverse ? rocfft_transform_type_real_inverse : rocfft_transform_type_real_forward,
        precision, 1, &n, 1, nullptr));
    rocfft_execution_info info{};
    FFT(rocfft_execution_info_create(&info));
    void *in = nullptr, *out = nullptr, *work = nullptr;
    size_t bytes = 0;
    FFT(rocfft_plan_get_work_buffer_size(plan, &bytes));
    if(bytes) {
        HIP(hipMalloc(&work, bytes));
        FFT(rocfft_execution_info_set_work_buffer(info, work, bytes));
    }
    HIP(hipMalloc(&in, input.size()*sizeof(T)));
    HIP(hipMalloc(&out, output.size()*sizeof(T)));
    auto restore = [&] { HIP(hipMemcpy(in, input.data(), input.size()*sizeof(T), hipMemcpyHostToDevice)); };
    auto execute = [&] { FFT(rocfft_execute(plan, &in, &out, info)); };
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start)); HIP(hipEventCreate(&stop));
    restore();
    HIP(hipMemset(out, 0xff, output.size()*sizeof(T)));
    HIP(hipEventRecord(start, nullptr));
    execute();
    HIP(hipEventRecord(stop, nullptr));
    HIP(hipEventSynchronize(stop));
    HIP(hipMemcpy(output.data(), out, output.size()*sizeof(T), hipMemcpyDeviceToHost));
    double error2 = 0, reference2 = 0, max_error = 0, max_ref = 0;
    auto check = [&](size_t i, double expected) {
        const double actual = unpack(output[i]);
        if(!std::isfinite(actual)) throw std::runtime_error("nonfinite output at " + std::to_string(i));
        double diff = std::abs(actual - expected);
        max_error = std::max(max_error, diff);
        max_ref = std::max(max_ref, std::abs(expected));
        error2 += diff*diff;
        reference2 += expected*expected;
    };
    const double tau = 2*std::acos(-1.);
    for(size_t k = 0; k < (inverse ? n : n/2+1); ++k) {
        const double theta = tau*static_cast<double>(k)/n;
        const double c = std::cos(theta), s = std::sin(theta), sign = (k%2 ? -1. : 1.);
        if(inverse) {
            check(k, 0.5 - 0.25*sign + 2*(0.125*c + 0.0625*s)
                      + 2*sign*(-0.03125*c + 0.125*s));
        } else {
            check(2*k, 0.5 + (-0.25 + 0.125*sign + 0.0625)*c);
            check(2*k+1, (0.25 + 0.125*sign + 0.0625)*s);
        }
    }
    double l2 = std::sqrt(error2/reference2), linf = max_error/max_ref;
    double l2_limit = 2*epsilon*std::sqrt(std::log2(n)), linf_limit = 2*epsilon*std::log2(n);
    const char* path = std::getenv("PRECISION_RESULT");
    if(!path) throw std::runtime_error("missing result path");
    std::ofstream result(path);
    result.exceptions(std::ios::badbit | std::ios::failbit);
    result << std::setprecision(17) << "{\"relative_l2\":" << l2 << ",\"relative_linf\":" << linf
              << ",\"l2_limit\":" << l2_limit << ",\"linf_limit\":" << linf_limit;
    bool pass = l2 <= l2_limit && linf <= linf_limit;
    result << ",\"pass\":" << (pass ? "true" : "false") << ",\"samples_us\":[";
    if(timing && pass) for(int i = 0; i < 40; ++i) {
        restore(); // Restore either arm's potentially overwritten input outside the event window.
        HIP(hipEventRecord(start, nullptr)); execute(); HIP(hipEventRecord(stop, nullptr));
        HIP(hipEventSynchronize(stop));
        if(i >= 10) {
            float ms;
            HIP(hipEventElapsedTime(&ms, start, stop));
            if(!(ms > 0) || !std::isfinite(ms)) throw std::runtime_error("invalid elapsed time");
            if(i > 10) result << ',';
            result << static_cast<double>(ms)*1000;
        }
    }
    result << "]}\n";
    HIP(hipEventDestroy(start)); HIP(hipEventDestroy(stop));
    HIP(hipFree(in)); HIP(hipFree(out));
    if(work) HIP(hipFree(work));
    FFT(rocfft_execution_info_destroy(info)); FFT(rocfft_plan_destroy(plan)); FFT(rocfft_cleanup());
    return pass ? 0 : 1;
}

int main(int argc, char** argv) try {
    if(argc != 5) throw std::runtime_error("expected N fp16|fp32|fp64 forward|inverse check|time");
    size_t n=std::stoull(argv[1]);
    std::string type=argv[2], dir=argv[3], mode=argv[4];
    if(n < 8 || n%2 || (dir != "inverse" && dir != "forward") || (mode != "time" && mode != "check"))
        throw std::runtime_error("invalid case");
    bool inv = dir == "inverse", time = mode == "time";
    if(type == "fp16") return probe<__half>(n, inv, rocfft_precision_half, std::ldexp(1.,-10), time);
    if(type == "fp32") return probe<float>(n, inv, rocfft_precision_single, std::numeric_limits<float>::epsilon(), time);
    if(type == "fp64") return probe<double>(n, inv, rocfft_precision_double, std::numeric_limits<double>::epsilon(), time);
    throw std::runtime_error("invalid precision");
} catch(const std::exception& error) { std::cerr << error.what() << '\n'; return 2; }
