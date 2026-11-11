// Typed boundary access and value-only real-pair operations.
#pragma once
#include "generator.h"
#include "../../include/real_block_io.h"

struct RealTransformTypedIOVisitor : BaseVisitor
{
    RealTransformTypedIOVisitor(const RealBlockIO& io, int direction)
        : io(io)
        , direction(direction)
    {
    }
    RealBlockIO io;
    int direction;
    StatementList visit_CallbackLoadDeclaration(const CallbackLoadDeclaration& x) override
    {
        auto y = x;
        y.typed_real_io = true;
        y.user_boundary = io.IsInputBoundary();
        y.real_boundary = io.role == RealBlockRole::LocalPostColumns
                          || (io.role == RealBlockRole::TransposeInput && direction == -1);
        return { y };
    }
    StatementList visit_CallbackStoreDeclaration(const CallbackStoreDeclaration& x) override
    {
        auto y = x;
        y.typed_real_io = true;
        y.user_boundary = io.IsOutputBoundary();
        y.real_boundary = io.IsPackedInverseRows()
                          || (io.role == RealBlockRole::TransposeOutput && direction == 1);
        return { y };
    }
};

inline Expression real_pointer(const Expression& pointer)
{
    return CallExpr { "real_pointer", { pointer } };
}

inline std::string real_transform_device_helpers()
{
    return R"src(

template <typename T> __device__ __forceinline__ real_type_t<T>* real_pointer(T* p)
{
    return reinterpret_cast<real_type_t<T>*>(p);
}

template <typename T, CallbackType CB, bool User, bool Real> struct real_boundary_load
{
    void* fn;
    __device__ __forceinline__ T operator()(T* p, size_t i, void* data, void* shared) const
    {
#ifdef ROCFFT_CALLBACKS_ENABLED
        if constexpr(User && CB != CallbackType::NONE)
        {
            if(fn)
            {
                if constexpr(Real)
                {
                    auto f = reinterpret_cast<typename callback_type<real_type_t<T>>::load>(fn);
                    auto r = real_pointer(p);
                    return T { f(r, 2 * i, data, shared), f(r, 2 * i + 1, data, shared) };
                }
                else
                    return reinterpret_cast<typename callback_type<T>::load>(fn)(
                        p, i, data, shared);
            }
        }
#endif
        return p[i];
    }
    __device__ __forceinline__ real_type_t<T> operator()(
        real_type_t<T>* p, size_t i, void* data, void* shared) const
    {
#ifdef ROCFFT_CALLBACKS_ENABLED
        if constexpr(User && Real && CB != CallbackType::NONE)
            if(fn)
                return reinterpret_cast<typename callback_type<real_type_t<T>>::load>(fn)(
                    p, i, data, shared);
#endif
        return p[i];
    }
};
template <typename T, CallbackType CB, bool User, bool Real> struct real_boundary_store
{
    void* fn;
    __device__ __forceinline__ void operator()(T* p, size_t i, T v, void* data, void* shared) const
    {
#ifdef ROCFFT_CALLBACKS_ENABLED
        if constexpr(User && CB != CallbackType::NONE)
        {
            if(fn)
            {
                if constexpr(Real)
                {
                    auto f = reinterpret_cast<typename callback_type<real_type_t<T>>::store>(fn);
                    auto r = real_pointer(p);
                    f(r, 2 * i, v.x, data, shared);
                    f(r, 2 * i + 1, v.y, data, shared);
                }
                else
                    reinterpret_cast<typename callback_type<T>::store>(fn)(p, i, v, data, shared);
                return;
            }
        }
#endif
        p[i] = v;
    }
    __device__ __forceinline__ void operator()(
        real_type_t<T>* p, size_t i, real_type_t<T> v, void* data, void* shared) const
    {
#ifdef ROCFFT_CALLBACKS_ENABLED
        if constexpr(User && Real && CB != CallbackType::NONE)
        {
            if(fn)
            {
                reinterpret_cast<typename callback_type<real_type_t<T>>::store>(fn)(
                    p, i, v, data, shared);
                return;
            }
        }
#endif
        p[i] = v;
    }
};
template <typename T> __device__ __forceinline__ T real_folded_value(T v, size_t k, size_t n)
{
    if(k == 0 || k == n / 2)
        v.y = 0;
    if(k > n / 2)
        v.y = -v.y;
    return v;
}
template <typename T> __device__ __forceinline__ void real_post_pair(T p, T q, T w, T& own, T& other)
{
    const auto ux = (p.x + q.x) * 0.5, uy = (p.y + q.y) * 0.5;
    const auto vx = (p.x - q.x) * 0.5, vy = (p.y - q.y) * 0.5;
    const auto a = vx * w.y + uy * w.x, b = uy * w.y - vx * w.x;
    own = T { ux + a, vy + b };
    other = T { ux - a, b - vy };
}
template <typename T> __device__ __forceinline__ void real_pre_pair(T p, T q, T w, T& own, T& other)
{
    const auto ux = p.x + q.x, uy = p.y + q.y, vx = p.x - q.x, vy = p.y - q.y;
    const auto a = vx * w.y - uy * w.x, b = uy * w.y + vx * w.x;
    own = T { ux + a, vy + b };
    other = T { ux - a, b - vy };
}
template <typename T> __device__ __forceinline__ T real_conjugate(T p) { return T { p.x, -p.y }; }
template <typename T> __device__ __forceinline__ T real_inverse_endpoints(T p)
{
    return T { p.x + p.y, p.x - p.y };
}
template <typename T> __device__ __forceinline__ T real_inverse_middle(T p)
{
    return T { 2 * p.x, -2 * p.y };
}
)src";
}

inline std::string real_odd_inverse_device_helpers()
{
    return R"src(
__device__ __forceinline__ double real_xor_sign(double value, unsigned long long mask)
{
    unsigned long long bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    bits ^= mask;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

template <typename T>
__device__ __forceinline__ void real_pre_pair_odd(T p, T q, unsigned int index, T& own, T& other)
{
    // The sum of the even and odd spectra does not depend on their order.
    // For the difference, odd indices exchange the two spectra.
    const auto sign = static_cast<unsigned long long>(index & 1u) << 63;
    const auto sx = p.x + q.x, sy = p.y - q.y;
    const auto dx = real_xor_sign(p.x - q.x, sign), dy = real_xor_sign(p.y + q.y, sign);
    own = T { sx - dy, sy + dx };
    other = T { sx + dy, dx - sy };
}
)src";
}

inline std::string real_transpose_name(const RealBlockIO& io, int direction)
{
    return "_trtrt_real_v1_role" + std::to_string(static_cast<int>(io.role))
           + (direction == -1 ? "_fwd" : "_back")
           + "_N" + std::to_string(io.n) + "_L" + std::to_string(io.columns)
           + "_R" + std::to_string(io.rows);
}
