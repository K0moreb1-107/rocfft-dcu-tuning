#!/usr/bin/env python3
"""Measure gfx936 device properties, HBM/L2 STREAM bandwidth, and FP64 FMA peak TFLOP/s."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HIP_SRC = r"""
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call)                                                                 \
    do {                                                                                \
        hipError_t err__ = (call);                                                      \
        if (err__ != hipSuccess) {                                                      \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n",                        \
                         static_cast<int>(err__), hipGetErrorString(err__), __FILE__,   \
                         __LINE__);                                                     \
            std::exit(2);                                                               \
        }                                                                               \
    } while (0)

__global__ void stream_copy_vec2(const double2* __restrict__ a, double2* __restrict__ c, size_t n2) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n2; i += stride) {
        c[i] = a[i];
    }
}

__global__ void stream_triad_vec2(const double2* __restrict__ b,
                                  const double2* __restrict__ c,
                                  double2* __restrict__ a,
                                  double scalar,
                                  size_t n2) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n2; i += stride) {
        double2 vb = b[i];
        double2 vc = c[i];
        double2 out;
        out.x = vb.x + scalar * vc.x;
        out.y = vb.y + scalar * vc.y;
        a[i] = out;
    }
}

__global__ void stream_copy_scalar(const double* __restrict__ a, double* __restrict__ c, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        c[i] = a[i];
    }
}

__global__ void stream_triad_scalar(const double* __restrict__ b,
                                    const double* __restrict__ c,
                                    double* __restrict__ a,
                                    double scalar,
                                    size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        a[i] = b[i] + scalar * c[i];
    }
}

template <int ITERS>
__global__ void fp64_fma_peak(double* __restrict__ out, double a0, double b, double c) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double r0 = a0 + static_cast<double>(tid & 7) * 1e-9;
    double r1 = r0 + 1e-8;
    double r2 = r0 + 2e-8;
    double r3 = r0 + 3e-8;
    double r4 = r0 + 4e-8;
    double r5 = r0 + 5e-8;
    double r6 = r0 + 6e-8;
    double r7 = r0 + 7e-8;
    #pragma unroll 8
    for (int k = 0; k < ITERS; ++k) {
        r0 = fma(r0, b, c);
        r1 = fma(r1, b, c);
        r2 = fma(r2, b, c);
        r3 = fma(r3, b, c);
        r4 = fma(r4, b, c);
        r5 = fma(r5, b, c);
        r6 = fma(r6, b, c);
        r7 = fma(r7, b, c);
    }
    out[tid] = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;
}

static double quantile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    double idx = (static_cast<double>(s.size()) - 1.0) * q;
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    return s[lo] + (s[hi] - s[lo]) * (idx - static_cast<double>(lo));
}

struct Stats {
    double med_ms, p25_ms, p75_ms, min_ms, max_ms;
};

template <typename Fn>
static Stats bench_events(Fn&& fn, int warmups, int iters) {
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    for (int i = 0; i < warmups; ++i) {
        fn();
    }
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(start, 0));
        fn();
        HIP_CHECK(hipEventRecord(stop, 0));
        HIP_CHECK(hipEventSynchronize(stop));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        samples.push_back(static_cast<double>(ms));
    }
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    std::sort(samples.begin(), samples.end());
    return {
        quantile_sorted(samples, 0.5),
        quantile_sorted(samples, 0.25),
        quantile_sorted(samples, 0.75),
        samples.front(),
        samples.back(),
    };
}

int main() {
    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));

    double theo_bw_gbs = 2.0 * static_cast<double>(prop.memoryClockRate) * 1000.0
                         * (static_cast<double>(prop.memoryBusWidth) / 8.0) / 1e9;

    const size_t N_HBM = 33554432ULL; // 32M doubles = 256 MiB per array
    const size_t N_L2  = 131072ULL;   // 128K doubles = 1 MiB per array (3 arrays = 3 MiB < 8 MiB L2)
    double *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    HIP_CHECK(hipMalloc(&d_a, N_HBM * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_b, N_HBM * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_c, N_HBM * sizeof(double)));
    HIP_CHECK(hipMemset(d_a, 0, N_HBM * sizeof(double)));
    HIP_CHECK(hipMemset(d_b, 0, N_HBM * sizeof(double)));
    HIP_CHECK(hipMemset(d_c, 0, N_HBM * sizeof(double)));

    std::vector<double> h_init(1024, 1.0);
    for (size_t off = 0; off < N_HBM; off += 1024) {
        size_t chunk = std::min<size_t>(1024, N_HBM - off);
        if (off == 0) {
            HIP_CHECK(hipMemcpy(d_b, h_init.data(), chunk * sizeof(double), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_c, h_init.data(), chunk * sizeof(double), hipMemcpyHostToDevice));
        }
    }

    const int blk = 256;
    const int cu = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 80;
    const int grid_hbm = cu * 64;
    const int grid_l2  = cu * 8;
    const double scalar = 3.0;
    const int warmups = 10, iters = 30;

    auto s_hbm_copy_v2 = bench_events([&]() {
        hipLaunchKernelGGL(stream_copy_vec2, dim3(grid_hbm), dim3(blk), 0, 0,
                           reinterpret_cast<const double2*>(d_b), reinterpret_cast<double2*>(d_a), N_HBM / 2);
    }, warmups, iters);
    auto s_hbm_triad_v2 = bench_events([&]() {
        hipLaunchKernelGGL(stream_triad_vec2, dim3(grid_hbm), dim3(blk), 0, 0,
                           reinterpret_cast<const double2*>(d_b), reinterpret_cast<const double2*>(d_c),
                           reinterpret_cast<double2*>(d_a), scalar, N_HBM / 2);
    }, warmups, iters);
    auto s_hbm_copy_sc = bench_events([&]() {
        hipLaunchKernelGGL(stream_copy_scalar, dim3(grid_hbm), dim3(blk), 0, 0, d_b, d_a, N_HBM);
    }, warmups, iters);
    auto s_hbm_triad_sc = bench_events([&]() {
        hipLaunchKernelGGL(stream_triad_scalar, dim3(grid_hbm), dim3(blk), 0, 0, d_b, d_c, d_a, scalar, N_HBM);
    }, warmups, iters);

    const int l2_inner = 50;
    auto s_l2_copy_v2 = bench_events([&]() {
        for (int k = 0; k < l2_inner; ++k) {
            hipLaunchKernelGGL(stream_copy_vec2, dim3(grid_l2), dim3(blk), 0, 0,
                               reinterpret_cast<const double2*>(d_b), reinterpret_cast<double2*>(d_a), N_L2 / 2);
        }
    }, warmups, iters);
    auto s_l2_triad_v2 = bench_events([&]() {
        for (int k = 0; k < l2_inner; ++k) {
            hipLaunchKernelGGL(stream_triad_vec2, dim3(grid_l2), dim3(blk), 0, 0,
                               reinterpret_cast<const double2*>(d_b), reinterpret_cast<const double2*>(d_c),
                               reinterpret_cast<double2*>(d_a), scalar, N_L2 / 2);
        }
    }, warmups, iters);

    const size_t fp64_threads = static_cast<size_t>(grid_hbm) * blk;
    double *d_fp64_out = nullptr;
    HIP_CHECK(hipMalloc(&d_fp64_out, fp64_threads * sizeof(double)));
    volatile double v_a0 = 1.0, v_b = 1.0 + 1e-12, v_c = 1e-12;
    double a0 = v_a0, b = v_b, c = v_c;

    auto s_fp64_2048 = bench_events([&]() {
        hipLaunchKernelGGL((fp64_fma_peak<2048>), dim3(grid_hbm), dim3(blk), 0, 0, d_fp64_out, a0, b, c);
    }, warmups, iters);
    auto s_fp64_6144 = bench_events([&]() {
        hipLaunchKernelGGL((fp64_fma_peak<6144>), dim3(grid_hbm), dim3(blk), 0, 0, d_fp64_out, a0, b, c);
    }, warmups, iters);

    auto bw_gb_s = [](double bytes, double ms) { return bytes / (ms * 1e6); };
    double hbm_bytes_copy  = 2.0 * static_cast<double>(N_HBM) * sizeof(double);
    double hbm_bytes_triad = 3.0 * static_cast<double>(N_HBM) * sizeof(double);
    double l2_bytes_copy   = static_cast<double>(l2_inner) * 2.0 * static_cast<double>(N_L2) * sizeof(double);
    double l2_bytes_triad  = static_cast<double>(l2_inner) * 3.0 * static_cast<double>(N_L2) * sizeof(double);

    // 8 accumulators * 2 FLOPs (FMA) per iter per thread
    double flops_2048 = static_cast<double>(fp64_threads) * 2048.0 * 16.0;
    double flops_6144 = static_cast<double>(fp64_threads) * 6144.0 * 16.0;
    double raw_tflops_6144 = flops_6144 / (s_fp64_6144.med_ms * 1e9);
    double delta_ms = s_fp64_6144.med_ms - s_fp64_2048.med_ms;
    double delta_tflops = (delta_ms > 0.0) ? ((flops_6144 - flops_2048) / (delta_ms * 1e9)) : 0.0;
    double ops_per_cycle_cu = (prop.clockRate > 0 && cu > 0)
        ? (delta_tflops * 1e12) / (static_cast<double>(cu) * static_cast<double>(prop.clockRate) * 1000.0)
        : 0.0;

    std::printf("{\n");
    std::printf("  \"device\": {\n");
    std::printf("    \"name\": \"%s\",\n", prop.name);
    std::printf("    \"gcnArchName\": \"%s\",\n", prop.gcnArchName);
    std::printf("    \"multiProcessorCount\": %d,\n", prop.multiProcessorCount);
    std::printf("    \"clockRate_khz\": %d,\n", prop.clockRate);
    std::printf("    \"memoryClockRate_khz\": %d,\n", prop.memoryClockRate);
    std::printf("    \"memoryBusWidth_bits\": %d,\n", prop.memoryBusWidth);
    std::printf("    \"l2CacheSize_bytes\": %d,\n", prop.l2CacheSize);
    std::printf("    \"totalGlobalMem_bytes\": %llu,\n", static_cast<unsigned long long>(prop.totalGlobalMem));
    std::printf("    \"sharedMemPerBlock_bytes\": %zu,\n", prop.sharedMemPerBlock);
    std::printf("    \"warpSize\": %d,\n", prop.warpSize);
    std::printf("    \"theoretical_hbm_bw_gb_s\": %.3f\n", theo_bw_gbs);
    std::printf("  },\n");
    std::printf("  \"hbm_stream\": {\n");
    std::printf("    \"array_elems\": %zu,\n", N_HBM);
    std::printf("    \"array_mib\": %.1f,\n", static_cast<double>(N_HBM) * sizeof(double) / (1024.0 * 1024.0));
    std::printf("    \"copy_vec2_gb_s\": %.3f,\n", bw_gb_s(hbm_bytes_copy, s_hbm_copy_v2.med_ms));
    std::printf("    \"copy_vec2_p25_gb_s\": %.3f,\n", bw_gb_s(hbm_bytes_copy, s_hbm_copy_v2.p75_ms));
    std::printf("    \"copy_vec2_p75_gb_s\": %.3f,\n", bw_gb_s(hbm_bytes_copy, s_hbm_copy_v2.p25_ms));
    std::printf("    \"triad_vec2_gb_s\": %.3f,\n", bw_gb_s(hbm_bytes_triad, s_hbm_triad_v2.med_ms));
    std::printf("    \"triad_vec2_p25_gb_s\": %.3f,\n", bw_gb_s(hbm_bytes_triad, s_hbm_triad_v2.p75_ms));
    std::printf("    \"triad_vec2_p75_gb_s\": %.3f,\n", bw_gb_s(hbm_bytes_triad, s_hbm_triad_v2.p25_ms));
    std::printf("    \"copy_scalar_gb_s\": %.3f,\n", bw_gb_s(hbm_bytes_copy, s_hbm_copy_sc.med_ms));
    std::printf("    \"triad_scalar_gb_s\": %.3f\n", bw_gb_s(hbm_bytes_triad, s_hbm_triad_sc.med_ms));
    std::printf("  },\n");
    std::printf("  \"l2_stream\": {\n");
    std::printf("    \"array_elems\": %zu,\n", N_L2);
    std::printf("    \"array_mib\": %.2f,\n", static_cast<double>(N_L2) * sizeof(double) / (1024.0 * 1024.0));
    std::printf("    \"inner_launches\": %d,\n", l2_inner);
    std::printf("    \"copy_vec2_gb_s\": %.3f,\n", bw_gb_s(l2_bytes_copy, s_l2_copy_v2.med_ms));
    std::printf("    \"triad_vec2_gb_s\": %.3f\n", bw_gb_s(l2_bytes_triad, s_l2_triad_v2.med_ms));
    std::printf("  },\n");
    std::printf("  \"fp64_fma\": {\n");
    std::printf("    \"threads\": %zu,\n", fp64_threads);
    std::printf("    \"med_ms_2048\": %.6f,\n", s_fp64_2048.med_ms);
    std::printf("    \"med_ms_6144\": %.6f,\n", s_fp64_6144.med_ms);
    std::printf("    \"raw_tflops_6144\": %.4f,\n", raw_tflops_6144);
    std::printf("    \"delta_tflops\": %.4f,\n", delta_tflops);
    std::printf("    \"fp64_ops_per_cycle_per_cu\": %.2f\n", ops_per_cycle_cu);
    std::printf("  }\n");
    std::printf("}\n");

    HIP_CHECK(hipFree(d_fp64_out));
    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_c));
    return 0;
}
"""


def find_hipcc():
    cand = "/public/software/compiler/dtk-26.04/bin/hipcc"
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    found = shutil.which("hipcc")
    if found:
        return found
    raise FileNotFoundError("hipcc not found")


def compile_probe(out_bin: Path, src_dir: Path):
    src_dir.mkdir(parents=True, exist_ok=True)
    src_file = src_dir / "probe_bw_roofline_ceilings.hip"
    src_file.write_text(HIP_SRC, encoding="utf-8")
    hipcc = find_hipcc()
    cmd = [hipcc, "-O3", "--offload-arch=gfx936", str(src_file), "-o", str(out_bin)]
    subprocess.run(cmd, check=True)


def run_snapshot(cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
        return {"rc": p.returncode, "output": p.stdout[:4000]}
    except Exception as exc:
        return {"rc": -1, "error": str(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--run")
    ap.add_argument("--build")
    ap.add_argument("--cache")
    ap.add_argument("--compile-only")
    args = ap.parse_args()

    if args.compile_only:
        out_bin = Path(args.compile_only).resolve()
        compile_probe(out_bin, out_bin.parent)
        print(f"COMPILE_OK: {out_bin}")
        return

    if not args.run or not args.build:
        ap.error("--run and --build are required unless --compile-only is specified")

    run_dir = Path(args.run).resolve()
    build_dir = Path(args.build).resolve()
    out_bin = build_dir / "probe_bw_roofline_ceilings"
    compile_probe(out_bin, build_dir)
    proc = subprocess.run([str(out_bin)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    data = json.loads(proc.stdout)
    data["snapshots"] = {
        "hy-smi": run_snapshot(["hy-smi"]),
        "rocm-smi": run_snapshot(["rocm-smi"]),
        "rocminfo": run_snapshot(["rocminfo"]),
    }
    out_json = run_dir / "bw_roofline_ceilings.json"
    out_json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("WROTE:", out_json)
    print(json.dumps({k: v for k, v in data.items() if k != "snapshots"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
