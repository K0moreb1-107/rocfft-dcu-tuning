/*******************************************************************************
 * Copyright (C) 2016-2022 Advanced Micro Devices, Inc. All rights reserved.
 ******************************************************************************/

template <typename T>
__device__ void FwdRad10B1(T* R0, T* R1, T* R2, T* R3, T* R4, T* R5, T* R6, T* R7, T* R8, T* R9)
{
    // n = 2*u + 5*v (mod 10); the two length-5 transforms need no twiddles.
    T a0 = (*R0) + (*R5);
    T b0 = (*R0) - (*R5);
    T a1 = (*R2) + (*R7);
    T b1 = (*R2) - (*R7);
    T a2 = (*R4) + (*R9);
    T b2 = (*R4) - (*R9);
    T a3 = (*R6) + (*R1);
    T b3 = (*R6) - (*R1);
    T a4 = (*R8) + (*R3);
    T b4 = (*R8) - (*R3);
    {
        T v0 = a1 + a4;
        T v1 = a2 + a3;
        T p0 = a1 - a4;
        T p1 = a2 - a3;
        T s  = v0 + v1;
        T t  = (C5QA + static_cast<real_type_t<T>>(0.25)) * (v0 - v1);
        T e  = a0 - static_cast<real_type_t<T>>(0.25) * s;
        T e0 = e + t;
        T e1 = e - t;
        T o0 = C5QB * p0 + C5QD * p1;
        T o1 = C5QD * p0 - C5QB * p1;
        *R0  = a0 + s;
        *R6  = T{e0.x + o0.y, e0.y - o0.x};
        *R4  = T{e0.x - o0.y, e0.y + o0.x};
        *R2  = T{e1.x + o1.y, e1.y - o1.x};
        *R8  = T{e1.x - o1.y, e1.y + o1.x};
    }
    {
        T v0 = b1 + b4;
        T v1 = b2 + b3;
        T p0 = b1 - b4;
        T p1 = b2 - b3;
        T s  = v0 + v1;
        T t  = (C5QA + static_cast<real_type_t<T>>(0.25)) * (v0 - v1);
        T e  = b0 - static_cast<real_type_t<T>>(0.25) * s;
        T e0 = e + t;
        T e1 = e - t;
        T o0 = C5QB * p0 + C5QD * p1;
        T o1 = C5QD * p0 - C5QB * p1;
        *R5  = b0 + s;
        *R1  = T{e0.x + o0.y, e0.y - o0.x};
        *R9  = T{e0.x - o0.y, e0.y + o0.x};
        *R7  = T{e1.x + o1.y, e1.y - o1.x};
        *R3  = T{e1.x - o1.y, e1.y + o1.x};
    }
}

template <typename T>
__device__ void InvRad10B1(T* R0, T* R1, T* R2, T* R3, T* R4, T* R5, T* R6, T* R7, T* R8, T* R9)
{
    // n = 2*u + 5*v (mod 10); the two length-5 transforms need no twiddles.
    T a0 = (*R0) + (*R5);
    T b0 = (*R0) - (*R5);
    T a1 = (*R2) + (*R7);
    T b1 = (*R2) - (*R7);
    T a2 = (*R4) + (*R9);
    T b2 = (*R4) - (*R9);
    T a3 = (*R6) + (*R1);
    T b3 = (*R6) - (*R1);
    T a4 = (*R8) + (*R3);
    T b4 = (*R8) - (*R3);
    {
        T v0 = a1 + a4;
        T v1 = a2 + a3;
        T p0 = a1 - a4;
        T p1 = a2 - a3;
        T s  = v0 + v1;
        T t  = (C5QA + static_cast<real_type_t<T>>(0.25)) * (v0 - v1);
        T e  = a0 - static_cast<real_type_t<T>>(0.25) * s;
        T e0 = e + t;
        T e1 = e - t;
        T o0 = C5QB * p0 + C5QD * p1;
        T o1 = C5QD * p0 - C5QB * p1;
        *R0  = a0 + s;
        *R6  = T{e0.x - o0.y, e0.y + o0.x};
        *R4  = T{e0.x + o0.y, e0.y - o0.x};
        *R2  = T{e1.x - o1.y, e1.y + o1.x};
        *R8  = T{e1.x + o1.y, e1.y - o1.x};
    }
    {
        T v0 = b1 + b4;
        T v1 = b2 + b3;
        T p0 = b1 - b4;
        T p1 = b2 - b3;
        T s  = v0 + v1;
        T t  = (C5QA + static_cast<real_type_t<T>>(0.25)) * (v0 - v1);
        T e  = b0 - static_cast<real_type_t<T>>(0.25) * s;
        T e0 = e + t;
        T e1 = e - t;
        T o0 = C5QB * p0 + C5QD * p1;
        T o1 = C5QD * p0 - C5QB * p1;
        *R5  = b0 + s;
        *R1  = T{e0.x - o0.y, e0.y + o0.x};
        *R9  = T{e0.x + o0.y, e0.y - o0.x};
        *R7  = T{e1.x - o1.y, e1.y + o1.x};
        *R3  = T{e1.x + o1.y, e1.y - o1.x};
    }
}
