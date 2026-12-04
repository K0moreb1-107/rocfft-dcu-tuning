// Compare the emitted real-boundary arithmetic with independent complex identities.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <stdexcept>

template <class T> struct Pair { T x, y; };
template <class P> using real_type_t = decltype(P::x);
#define __device__
#define __forceinline__ inline
#include "cc_value_helpers.h"

using Ref = std::complex<long double>;

template <class T> Ref wide(Pair<T> v)
{
    // Compare the stored lane values even when the host permits excess precision.
    volatile T x = v.x, y = v.y;
    return {static_cast<long double>(x), static_cast<long double>(y)};
}

template <class T> void check(const char* name, long double epsilon)
{
    long double worst = 0;
    unsigned tests = 0;
    const auto third = wide(Pair<T>{T(1.L / 3), T(1)}).real();
    if(!(third > 0.33L && third < 0.34L && std::abs(third - 1.L / 3) > epsilon / 32))
        throw std::runtime_error("precision of reference lanes");
    auto compare = [&](Pair<T> actual, Ref expected) {
        const auto error = std::abs(wide(actual) - expected) / std::max(1.L, std::abs(expected));
        if(!(error <= 4 * epsilon))
            throw std::runtime_error(name);
        worst = std::max(worst, error);
        ++tests;
    };
    for(int k = 0; k < 256; ++k)
    {
        const double angle = 0.025 * k;
        Pair<T> w{T(std::cos(angle)), T(std::sin(angle))};
        Pair<T> p{T(std::cos(3 * angle)), T(std::sin(2 * angle))};
        Pair<T> q{T(std::sin(5 * angle)), T(std::cos(7 * angle))};
        if(k == 7 && !(wide(p).real() > 0.86L && wide(p).real() < 0.87L))
            throw std::runtime_error("unexpected host input magnitude");
        Pair<T> a, b;
        auto sum = wide(p) + std::conj(wide(q)), diff = wide(p) - std::conj(wide(q));
        const Ref I{0, 1};
        auto post = -I * wide(w) * diff;
        real_post_pair(p, q, w, a, b);
        compare(a, (sum + post) / 2.L);
        compare(b, std::conj((sum - post) / 2.L));
        auto pre = I * std::conj(wide(w)) * diff;
        real_pre_pair(p, q, w, a, b);
        compare(a, sum + pre);
        compare(b, std::conj(sum - pre));
        auto odd = I * ((k & 1) ? -1.L : 1.L) * diff;
        real_pre_pair_odd(p, q, k, a, b);
        compare(a, sum + odd);
        compare(b, std::conj(sum - odd));
        compare(real_inverse_endpoints(p), {wide(p).real() + wide(p).imag(), wide(p).real() - wide(p).imag()});
        compare(real_inverse_middle(p), 2.L * std::conj(wide(p)));
    }
    for(T y : {T(-0.0), T(0.0)})
    {
        auto m = real_inverse_middle(Pair<T>{T(-0.0), y});
        if(!std::signbit(double(m.x)) || std::signbit(double(m.y)) == std::signbit(double(y)))
            throw std::runtime_error("incorrect signed zero at the middle bin");
        ++tests;
    }
    std::printf("%s %u %.9Lg\n", name, tests, worst);
}

int main()
{
    check<_Float16>("fp16", 0x1p-10L);
    check<float>("fp32", 0x1p-23L);
    check<double>("fp64", 0x1p-52L);
}
