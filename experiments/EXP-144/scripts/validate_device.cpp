#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_complex.h>
#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>

static void CHECK_HIP(hipError_t status)
{
    if(status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

static void CHECK_FFT(rocfft_status status)
{
    if(status != rocfft_status_success)
        throw std::runtime_error("rocFFT status " + std::to_string(status));
}

#include "rocfft_measurement_support_v3.h"

static Check validate(int n, TransformKind kind)
{
    const bool complex = kind == TransformKind::z2z_forward;
    const bool forward_real = kind == TransformKind::d2z;
    const size_t packed_size = static_cast<size_t>(n) / 2 + 1;

    RocFFTSession session;
    std::unique_ptr<RocPlan> plan(create_plan(n, 1, kind));
    DeviceBuffer input(forward_real ? n * sizeof(double)
                       : (complex ? n : packed_size) * sizeof(hipDoubleComplex));
    DeviceBuffer output(kind == TransformKind::z2d ? n * sizeof(double)
                        : (complex ? n : packed_size) * sizeof(hipDoubleComplex));

    Check result;
    if(complex)
    {
        std::vector<hipDoubleComplex> host(n), expected(n);
        auto* in = static_cast<hipDoubleComplex*>(input.data);
        auto* out = static_cast<hipDoubleComplex*>(output.data);
        result.err_a = check_tone_z2z(n, 1, *plan, in, out, host, expected);
        std::unique_ptr<RocPlan> inverse(create_plan(n, 1, TransformKind::z2z_inverse));
        result.err_b = check_roundtrip_z2z(n, 1, *plan, *inverse, in, out, host, expected);
    }
    else
    {
        std::vector<double> real(n);
        std::vector<hipDoubleComplex> packed(packed_size);
        if(forward_real)
            result.err_a = check_tone_d2z(n, 1, *plan, static_cast<double*>(input.data),
                                         static_cast<hipDoubleComplex*>(output.data), real, packed);
        else
            result.err_a = check_z2d(n, 1, *plan, static_cast<hipDoubleComplex*>(input.data),
                                    static_cast<double*>(output.data), packed, real);
    }
    return result;
}

int main(int argc, char** argv)
{
    try
    {
        if(argc != 3)
            throw std::runtime_error("usage: validate_exp142 N z2z_1d|d2z_1d|z2d_1d");
        const int n = std::stoi(argv[1]);
        const std::string func = argv[2];
        if(n < 1 || (func != "z2z_1d" && func != "d2z_1d" && func != "z2d_1d"))
            throw std::runtime_error("invalid validation case");

        const auto kind = func == "z2z_1d" ? TransformKind::z2z_forward
                          : func == "d2z_1d" ? TransformKind::d2z : TransformKind::z2d;
        const auto result = validate(n, kind);
        std::cout << std::setprecision(17) << "EXP142_CHECK {\"err_a\":" << result.err_a
                  << ",\"err_b\":" << result.err_b << "}\n";
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
