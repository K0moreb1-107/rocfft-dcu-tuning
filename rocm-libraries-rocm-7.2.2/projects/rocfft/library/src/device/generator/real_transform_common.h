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
                          || ((io.role == RealBlockRole::TransposeInput
                               || io.role == RealBlockRole::OddTransposeInput
                               || io.role == RealBlockRole::OddTransposePre)
                              && direction == -1);
        return { y };
    }
    StatementList visit_CallbackStoreDeclaration(const CallbackStoreDeclaration& x) override
    {
        auto y = x;
        y.typed_real_io = true;
        y.user_boundary = io.IsOutputBoundary();
        y.real_boundary = io.IsPackedInverseRows()
                          || ((io.role == RealBlockRole::TransposeOutput
                               || io.role == RealBlockRole::OddTransposeOutput)
                              && direction == 1);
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
template <typename T> __device__ __forceinline__ T real_shuffle_pair(T value, int lane, int width)
{
    if constexpr(sizeof(T) == sizeof(unsigned int))
    {
        // A complex half fits in one shuffle word.
        unsigned int word;
        __builtin_memcpy(&word, &value, sizeof(word));
        word = __shfl(word, lane, width);
        __builtin_memcpy(&value, &word, sizeof(word));
        return value;
    }
    else
        return T { __shfl(value.x, lane, width), __shfl(value.y, lane, width) };
}
template <typename T> __device__ __forceinline__ void real_post_pair(T p, T q, T w, T& own, T& other)
{
    const auto half = real_type_t<T>{0.5};
    const auto ux = (p.x + q.x) * half, uy = (p.y + q.y) * half;
    const auto vx = (p.x - q.x) * half, vy = (p.y - q.y) * half;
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
    return T { p.x + p.x, -(p.y + p.y) };
}
)src";
}

inline std::string real_odd_inverse_device_helpers()
{
    return R"src(
template <typename T>
__device__ __forceinline__ void real_pre_pair_odd(T p, T q, unsigned int index, T& own, T& other)
{
    // The sum of the even and odd spectra does not depend on their order.
    // For the difference, odd indices exchange the two spectra.
    const auto sx = p.x + q.x, sy = p.y - q.y;
    const auto rx = p.x - q.x, ry = p.y + q.y;
    const auto dx = (index & 1u) ? -rx : rx, dy = (index & 1u) ? -ry : ry;
    own = T { sx - dy, sy + dx };
    other = T { sx + dy, dx - sy };
}
)src";
}

inline std::string real_transpose_name(const RealBlockIO& io, int direction)
{
    return std::string(io.IsTRTRTOdd() ? "_trtrt_real_odd_v1_role" : "_trtrt_real_v1_role")
           + std::to_string(static_cast<int>(io.role))
           + (direction == -1 ? "_fwd" : "_back")
           + "_N" + std::to_string(io.n) + "_L" + std::to_string(io.columns)
           + "_R" + std::to_string(io.rows);
}
