// Compiles the exact helper text emitted by the RTC generator on the host.
#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#define __device__
#define __forceinline__ inline
#include "odd_device_helpers.h"
#undef __forceinline__
#undef __device__

struct Pair
{
    double x, y;
};

static double check(unsigned int q, unsigned int mode)
{
    using Complex = std::complex<long double>;
    const auto n = 2 * q;
    std::vector<Complex> phase(n);
    for(unsigned int k = 0; k < n; ++k)
    {
        const auto angle = 2 * std::acos(-1.0L) * k / n;
        phase[k] = {std::cos(angle), std::sin(angle)};
    }

    std::mt19937_64 random(137 + q);
    std::uniform_real_distribution<double> uniform(-1, 1);
    std::vector<Pair> half(q + 1);
    if(mode == 0)
        half[0] = {7.0, 0.0};
    else if(mode == 1)
        half[q] = {-5.0, 0.0};
    else if(mode == 2)
        half[1] = {3.0, -2.0};
    else if(mode == 3)
        half[q - 1] = {-4.0, 1.5};
    else
    {
        for(unsigned int t = 0; t <= q; ++t)
        {
            const auto scale = mode == 4 ? 1.0 : std::pow(10.0, 100.0 * (2.0 * t / q - 1.0));
            half[t] = {scale * uniform(random), scale * uniform(random)};
        }
        half[0].y = half[q].y = 0.0;
    }

    std::vector<Pair> packed(q);
    packed[0] = real_inverse_endpoints(Pair{half[0].x, half[q].x});
    for(unsigned int t = 1; t <= q / 2; ++t)
        real_pre_pair_odd(half[t], half[q - t], t, packed[t], packed[q - t]);

    long double error = 0, norm = 0;
    for(unsigned int m = 0; m < q; ++m)
    {
        Complex value{};
        for(unsigned int t = 0; t < q; ++t)
            value += Complex(packed[t].x, packed[t].y) * phase[2 * ((m * t) % q)];
        const unsigned int indices[] = {2 * m, (2 * m + q) % n};
        const long double  actual[]  = {value.real(), value.imag()};
        for(unsigned int lane = 0; lane < 2; ++lane)
        {
            const auto k = indices[lane];
            long double reference = half[0].x + (k % 2 ? -1 : 1) * half[q].x;
            for(unsigned int t = 1; t < q; ++t)
                reference += 2 * (Complex(half[t].x, half[t].y) * phase[(k * t) % n]).real();
            const auto delta = actual[lane] - reference;
            error += delta * delta;
            norm += reference * reference;
        }
    }
    return std::sqrt(error / norm);
}

int main()
{
    double worst = 0;
    for(const auto q : {5u, 625u, 1331u})
        for(unsigned int mode = 0; mode < 6; ++mode)
        {
            const auto error = check(q, mode);
            if(!(error < 1e-12))
                throw std::runtime_error("inverse packing differs from direct DFT");
            worst = std::max(worst, error);
        }
    std::cout << worst << '\n';
}
