/*******************************************************************************
 * Copyright (C) 2016-2022 Advanced Micro Devices, Inc. All rights reserved.
 ******************************************************************************/

template <typename T>
__device__ void FwdRad5B1(T* R0, T* R1, T* R2, T* R3, T* R4)
{
    T v0 = (*R1) + (*R4);
    T v1 = (*R2) + (*R3);
    T p0 = (*R1) - (*R4);
    T p1 = (*R2) - (*R3);
    // Both output pairs share the same cosine base.
    T s  = v0 + v1;
    T t  = (C5QA + static_cast<real_type_t<T>>(0.25)) * (v0 - v1);
    T e  = (*R0) - static_cast<real_type_t<T>>(0.25) * s;
    T e0 = e + t;
    T e1 = e - t;
    T o0 = C5QB * p0 + C5QD * p1;
    T o1 = C5QD * p0 - C5QB * p1;
    *R0  = (*R0) + s;
    *R1  = T{e0.x + o0.y, e0.y - o0.x};
    *R4  = T{e0.x - o0.y, e0.y + o0.x};
    *R2  = T{e1.x + o1.y, e1.y - o1.x};
    *R3  = T{e1.x - o1.y, e1.y + o1.x};
}

template <typename T>
__device__ void InvRad5B1(T* R0, T* R1, T* R2, T* R3, T* R4)
{
    T v0 = (*R1) + (*R4);
    T v1 = (*R2) + (*R3);
    T p0 = (*R1) - (*R4);
    T p1 = (*R2) - (*R3);
    // Both output pairs share the same cosine base.
    T s  = v0 + v1;
    T t  = (C5QA + static_cast<real_type_t<T>>(0.25)) * (v0 - v1);
    T e  = (*R0) - static_cast<real_type_t<T>>(0.25) * s;
    T e0 = e + t;
    T e1 = e - t;
    T o0 = C5QB * p0 + C5QD * p1;
    T o1 = C5QD * p0 - C5QB * p1;
    *R0  = (*R0) + s;
    *R1  = T{e0.x - o0.y, e0.y + o0.x};
    *R4  = T{e0.x + o0.y, e0.y - o0.x};
    *R2  = T{e1.x - o1.y, e1.y + o1.x};
    *R3  = T{e1.x + o1.y, e1.y - o1.x};
}
