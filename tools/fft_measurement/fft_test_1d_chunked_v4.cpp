// v4: Chunked persistent-process event timing + GPU analytic <1e-9 check.
// Retains v3 plan layout, ramp input, and hipEvent loop (10 warmups / 20 measured).
// Usage: fft_test_1d_chunked_v4 --cases <in.csv> --out <out.csv> [--check-mode full|sampled|none|csv]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_complex.h>
#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>

#define CHECK_HIP(x)                                                                            \
    do                                                                                          \
    {                                                                                           \
        hipError_t err_ = (x);                                                                  \
        if(err_ != hipSuccess)                                                                  \
        {                                                                                       \
            std::cerr << "[FATAL] HIP error: " << hipGetErrorString(err_) << " at "             \
                      << __FILE__ << ":" << __LINE__ << "\n";                                   \
            std::exit(2);                                                                       \
        }                                                                                       \
    } while(0)

#define CHECK_FFT(x)                                                                            \
    do                                                                                          \
    {                                                                                           \
        rocfft_status err_ = (x);                                                               \
        if(err_ != rocfft_status_success)                                                       \
        {                                                                                       \
            std::cerr << "[FATAL] rocFFT error: " << static_cast<int>(err_) << " at "           \
                      << __FILE__ << ":" << __LINE__ << "\n";                                   \
            std::exit(3);                                                                       \
        }                                                                                       \
    } while(0)

namespace
{
constexpr int    WARMUP_TIMES = 10;
constexpr int    TEST_TIMES   = 20;
constexpr double CHECK_TOL    = 1e-9;
constexpr double TWO_PI       = 6.283185307179586476925286766559;
constexpr int    REDUCE_THREADS = 256;
constexpr int    MAX_REDUCE_BLOCKS = 4096;

enum class TransformKind
{
    z2z,
    d2z,
    z2d,
};

enum class CheckMode
{
    csv,
    full,
    sampled,
    none,
};

struct CaseItem
{
    std::string func;
    size_t      n = 0;
    size_t      batch = 1;
    std::string role = "case";
    bool        do_check = true;
};

struct RocFFTSession
{
    RocFFTSession() { CHECK_FFT(rocfft_setup()); }
    ~RocFFTSession() { (void)rocfft_cleanup(); }
};

struct BufferPool
{
    hipDoubleComplex* input  = nullptr;
    hipDoubleComplex* output = nullptr;
    void*             work   = nullptr;
    double*           reduce = nullptr;
    size_t            elem_cap = 0;
    size_t            work_cap = 0;

    void init(size_t max_n)
    {
        elem_cap = std::max<size_t>(max_n, 16);
        const size_t bytes = elem_cap * sizeof(hipDoubleComplex);
        CHECK_HIP(hipMalloc(&input, bytes));
        CHECK_HIP(hipMalloc(&output, bytes));
        CHECK_HIP(hipMalloc(&reduce, MAX_REDUCE_BLOCKS * sizeof(double)));
    }

    void ensure_work(size_t needed)
    {
        if(needed <= work_cap)
            return;
        if(work)
        {
            CHECK_HIP(hipFree(work));
            work = nullptr;
            work_cap = 0;
        }
        CHECK_HIP(hipMalloc(&work, needed));
        work_cap = needed;
    }

    ~BufferPool()
    {
        if(reduce) (void)hipFree(reduce);
        if(work) (void)hipFree(work);
        if(output) (void)hipFree(output);
        if(input) (void)hipFree(input);
    }
};

struct PlanHandle
{
    rocfft_plan             plan = nullptr;
    rocfft_plan_description desc = nullptr;
    rocfft_execution_info   info = nullptr;
    size_t                  work_bytes = 0;

    ~PlanHandle()
    {
        if(info) (void)rocfft_execution_info_destroy(info);
        if(plan) (void)rocfft_plan_destroy(plan);
        if(desc) (void)rocfft_plan_description_destroy(desc);
    }
};

__device__ inline double block_reduce_max(double val)
{
    __shared__ double smem[REDUCE_THREADS];
    const int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for(int s = REDUCE_THREADS / 2; s > 0; s >>= 1)
    {
        if(tid < s)
        {
            const double b = smem[tid + s];
            smem[tid] = (isnan(smem[tid]) || isnan(b)) ? INFINITY : fmax(smem[tid], b);
        }
        __syncthreads();
    }
    return smem[0];
}

__global__ void fill_ramp_cmplx_kernel(hipDoubleComplex* dst, size_t count)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t i = idx; i < count; i += stride)
    {
        dst[i].x = static_cast<double>(i);
        dst[i].y = 0.0;
    }
}

__global__ void fill_ramp_real_kernel(double* dst, size_t count)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t i = idx; i < count; i += stride)
        dst[i] = static_cast<double>(i);
}

__global__ void fill_tone_z2z_kernel(hipDoubleComplex* dst, size_t n, size_t k0)
{
    const uint64_t N = static_cast<uint64_t>(n);
    const uint64_t K = static_cast<uint64_t>(k0);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t i = idx; i < n; i += stride)
    {
        const uint64_t rem = (K * static_cast<uint64_t>(i)) % N;
        const double theta = TWO_PI * static_cast<double>(rem) / static_cast<double>(N);
        double s, c;
        sincos(theta, &s, &c);
        dst[i].x = 1.0 + c;
        dst[i].y = s;
    }
}

__global__ void check_tone_z2z_kernel(const hipDoubleComplex* out, size_t n, size_t k0, double* block_max)
{
    const double dn = static_cast<double>(n);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    double local = 0.0;
    for(size_t k = idx; k < n; k += stride)
    {
        const hipDoubleComplex v = out[k];
        if(!isfinite(v.x) || !isfinite(v.y))
        {
            local = INFINITY;
            continue;
        }
        double ex_re = 0.0;
        if(k == 0) ex_re += dn;
        if(k == k0) ex_re += dn;
        const double err = hypot(v.x - ex_re, v.y) / dn;
        local = isnan(local) ? INFINITY : fmax(local, err);
    }
    const double bm = block_reduce_max(local);
    if(threadIdx.x == 0) block_max[blockIdx.x] = bm;
}

__global__ void fill_tone_d2z_kernel(double* dst, size_t n, size_t k0)
{
    const uint64_t N = static_cast<uint64_t>(n);
    const uint64_t K = static_cast<uint64_t>(k0);
    const bool even = (n % 2 == 0);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t i = idx; i < n; i += stride)
    {
        const uint64_t rem = (K * static_cast<uint64_t>(i)) % N;
        const double theta = TWO_PI * static_cast<double>(rem) / static_cast<double>(N);
        double s, c;
        sincos(theta, &s, &c);
        const double nyq = even ? ((i & 1u) ? -0.5 : 0.5) : 0.0;
        dst[i] = 1.0 + 2.0 * c - 2.0 * s + nyq;
    }
}

__global__ void check_tone_d2z_kernel(const hipDoubleComplex* out, size_t n, size_t nc, size_t k0, double* block_max)
{
    const double dn = static_cast<double>(n);
    const bool even = (n % 2 == 0);
    const size_t half = n / 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    double local = 0.0;
    for(size_t k = idx; k < nc; k += stride)
    {
        const hipDoubleComplex v = out[k];
        if(!isfinite(v.x) || !isfinite(v.y))
        {
            local = INFINITY;
            continue;
        }
        double ex_re = 0.0;
        double ex_im = 0.0;
        if(k == 0) ex_re += dn;
        if(k == k0) { ex_re += dn; ex_im += dn; }
        if(even && k == half) ex_re += 0.5 * dn;
        const double err = hypot(v.x - ex_re, v.y - ex_im) / dn;
        local = isnan(local) ? INFINITY : fmax(local, err);
    }
    const double bm = block_reduce_max(local);
    if(threadIdx.x == 0) block_max[blockIdx.x] = bm;
}

__global__ void fill_tone_z2d_kernel(hipDoubleComplex* dst, size_t n, size_t nc, size_t k0)
{
    const bool even = (n % 2 == 0);
    const size_t half = n / 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t k = idx; k < nc; k += stride)
    {
        double re = 0.0;
        double im = 0.0;
        if(k == 0) re += 1.0;
        if(k == k0) { re += 1.0; im += 0.5; }
        if(even && k == half) re += 0.5;
        dst[k].x = re;
        dst[k].y = im;
    }
}

__global__ void check_tone_z2d_kernel(const double* out, size_t n, size_t k0, double* block_max)
{
    const uint64_t N = static_cast<uint64_t>(n);
    const uint64_t K = static_cast<uint64_t>(k0);
    const bool even = (n % 2 == 0);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    double local = 0.0;
    for(size_t i = idx; i < n; i += stride)
    {
        const double val = out[i];
        if(!isfinite(val))
        {
            local = INFINITY;
            continue;
        }
        const uint64_t rem = (K * static_cast<uint64_t>(i)) % N;
        const double theta = TWO_PI * static_cast<double>(rem) / static_cast<double>(N);
        double s, c;
        sincos(theta, &s, &c);
        const double nyq = even ? ((i & 1u) ? -0.5 : 0.5) : 0.0;
        const double expected = 1.0 + 2.0 * (c - 0.5 * s) + nyq;
        const double err = fabs(val - expected) / 4.0;
        local = isnan(local) ? INFINITY : fmax(local, err);
    }
    const double bm = block_reduce_max(local);
    if(threadIdx.x == 0) block_max[blockIdx.x] = bm;
}

TransformKind parse_func(const std::string& func)
{
    if(func == "z2z_1d") return TransformKind::z2z;
    if(func == "d2z_1d") return TransformKind::d2z;
    if(func == "z2d_1d") return TransformKind::z2d;
    throw std::runtime_error("Unsupported func: " + func);
}

int launch_blocks(size_t count)
{
    const size_t raw = (count + REDUCE_THREADS - 1) / REDUCE_THREADS;
    return static_cast<int>(std::max<size_t>(1, std::min<size_t>(raw, MAX_REDUCE_BLOCKS)));
}

size_t pick_tone_k0(size_t n)
{
    if(n <= 2) return 0;
    size_t k0 = std::max<size_t>(1, n / 7);
    if(n % 2 == 0 && k0 == n / 2)
        k0 = 1;
    return k0;
}

void create_plan_for_case(size_t n, size_t batch, TransformKind kind, BufferPool& pool, PlanHandle& p)
{
    const size_t nc = n / 2 + 1;
    const size_t stride = 1;
    size_t idist = n;
    size_t odist = n;
    auto itype = rocfft_array_type_complex_interleaved;
    auto otype = rocfft_array_type_complex_interleaved;
    auto ffttype = rocfft_transform_type_complex_forward;

    if(kind == TransformKind::d2z)
    {
        ffttype = rocfft_transform_type_real_forward;
        itype   = rocfft_array_type_real;
        otype   = rocfft_array_type_hermitian_interleaved;
        odist   = nc;
    }
    else if(kind == TransformKind::z2d)
    {
        ffttype = rocfft_transform_type_real_inverse;
        itype   = rocfft_array_type_hermitian_interleaved;
        otype   = rocfft_array_type_real;
        idist   = nc;
    }

    CHECK_FFT(rocfft_plan_description_create(&p.desc));
    CHECK_FFT(rocfft_plan_description_set_data_layout(p.desc,
                                                       itype,
                                                       otype,
                                                       nullptr,
                                                       nullptr,
                                                       1,
                                                       &stride,
                                                       idist,
                                                       1,
                                                       &stride,
                                                       odist));
    CHECK_FFT(rocfft_plan_create(&p.plan,
                                 rocfft_placement_notinplace,
                                 ffttype,
                                 rocfft_precision_double,
                                 1,
                                 &n,
                                 batch,
                                 p.desc));
    CHECK_FFT(rocfft_execution_info_create(&p.info));
    CHECK_FFT(rocfft_execution_info_set_stream(p.info, nullptr));
    CHECK_FFT(rocfft_plan_get_work_buffer_size(p.plan, &p.work_bytes));
    if(p.work_bytes > 0)
    {
        pool.ensure_work(p.work_bytes);
        CHECK_FFT(rocfft_execution_info_set_work_buffer(p.info, pool.work, p.work_bytes));
    }
}

double run_gpu_tone_check(size_t n, TransformKind kind, PlanHandle& p, BufferPool& pool)
{
    const size_t nc = n / 2 + 1;
    const size_t k0 = pick_tone_k0(n);
    const int nb_fill = launch_blocks(kind == TransformKind::z2d ? nc : n);

    if(kind == TransformKind::z2z)
        hipLaunchKernelGGL(fill_tone_z2z_kernel, dim3(nb_fill), dim3(REDUCE_THREADS), 0, 0, pool.input, n, k0);
    else if(kind == TransformKind::d2z)
        hipLaunchKernelGGL(fill_tone_d2z_kernel, dim3(nb_fill), dim3(REDUCE_THREADS), 0, 0, reinterpret_cast<double*>(pool.input), n, k0);
    else
        hipLaunchKernelGGL(fill_tone_z2d_kernel, dim3(nb_fill), dim3(REDUCE_THREADS), 0, 0, pool.input, n, nc, k0);
    CHECK_HIP(hipGetLastError());

    void* ins[1]  = {pool.input};
    void* outs[1] = {pool.output};
    CHECK_FFT(rocfft_execute(p.plan, ins, outs, p.info));

    const int nb_chk = launch_blocks(kind == TransformKind::d2z ? nc : n);
    if(kind == TransformKind::z2z)
        hipLaunchKernelGGL(check_tone_z2z_kernel, dim3(nb_chk), dim3(REDUCE_THREADS), 0, 0, pool.output, n, k0, pool.reduce);
    else if(kind == TransformKind::d2z)
        hipLaunchKernelGGL(check_tone_d2z_kernel, dim3(nb_chk), dim3(REDUCE_THREADS), 0, 0, pool.output, n, nc, k0, pool.reduce);
    else
        hipLaunchKernelGGL(check_tone_z2d_kernel, dim3(nb_chk), dim3(REDUCE_THREADS), 0, 0, reinterpret_cast<const double*>(pool.output), n, k0, pool.reduce);
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<double> host_max(static_cast<size_t>(nb_chk), 0.0);
    CHECK_HIP(hipMemcpy(host_max.data(), pool.reduce, static_cast<size_t>(nb_chk) * sizeof(double), hipMemcpyDeviceToHost));
    double worst = 0.0;
    for(double v : host_max)
    {
        if(!std::isfinite(v))
            return std::numeric_limits<double>::infinity();
        worst = std::max(worst, v);
    }
    return worst;
}

void fill_ramp_input(size_t n, TransformKind kind, BufferPool& pool)
{
    const size_t nc = n / 2 + 1;
    if(kind == TransformKind::d2z)
    {
        const int nb = launch_blocks(n);
        hipLaunchKernelGGL(fill_ramp_real_kernel, dim3(nb), dim3(REDUCE_THREADS), 0, 0, reinterpret_cast<double*>(pool.input), n);
    }
    else
    {
        const size_t cnt = (kind == TransformKind::z2d) ? nc : n;
        const int nb = launch_blocks(cnt);
        hipLaunchKernelGGL(fill_ramp_cmplx_kernel, dim3(nb), dim3(REDUCE_THREADS), 0, 0, pool.input, cnt);
    }
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
}

std::vector<CaseItem> read_cases_csv(const std::string& path, CheckMode mode)
{
    std::ifstream fin(path);
    if(!fin) throw std::runtime_error("Cannot open cases CSV: " + path);
    std::string header;
    if(!std::getline(fin, header)) throw std::runtime_error("Empty cases CSV: " + path);
    std::vector<CaseItem> items;
    std::string line;
    size_t idx = 0;
    while(std::getline(fin, line))
    {
        if(line.empty()) continue;
        std::stringstream ss(line);
        std::string f1, f2, f3, f4, f5;
        std::getline(ss, f1, ',');
        std::getline(ss, f2, ',');
        std::getline(ss, f3, ',');
        std::getline(ss, f4, ',');
        std::getline(ss, f5, ',');
        CaseItem it;
        it.func = f1;
        it.n = std::stoull(f2);
        it.batch = f3.empty() ? 1 : std::stoull(f3);
        it.role = f4.empty() ? "case" : f4;
        bool csv_chk = f5.empty() ? true : (std::stoi(f5) != 0);
        if(mode == CheckMode::full) it.do_check = true;
        else if(mode == CheckMode::none) it.do_check = false;
        else if(mode == CheckMode::sampled) it.do_check = (it.role != "case" || idx % 50 == 0);
        else it.do_check = csv_chk;
        items.push_back(it);
        ++idx;
    }
    return items;
}

struct Stats
{
    double min_ms = 0, mean_ms = 0, median_ms = 0, max_ms = 0, p25_ms = 0, p75_ms = 0, stddev_ms = 0, spread = 0;
};

double percentile_linear(const std::vector<double>& sorted, double p)
{
    if(sorted.size() == 1) return sorted[0];
    const double pos = (sorted.size() - 1) * p;
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

Stats compute_stats(const std::vector<double>& samples)
{
    Stats s;
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    s.min_ms = sorted.front();
    s.max_ms = sorted.back();
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.mean_ms = sum / static_cast<double>(samples.size());
    s.median_ms = percentile_linear(sorted, 0.5);
    s.p25_ms = percentile_linear(sorted, 0.25);
    s.p75_ms = percentile_linear(sorted, 0.75);
    double sq = 0.0;
    for(double x : samples) sq += (x - s.mean_ms) * (x - s.mean_ms);
    s.stddev_ms = std::sqrt(sq / static_cast<double>(samples.size()));
    s.spread = s.min_ms > 0.0 ? (s.max_ms - s.min_ms) / s.min_ms : 0.0;
    return s;
}
} // namespace

int main(int argc, char** argv)
{
    std::string cases_path;
    std::string out_path;
    CheckMode mode = CheckMode::csv;
    for(int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if(a == "--cases" && i + 1 < argc) cases_path = argv[++i];
        else if(a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if(a == "--check-mode" && i + 1 < argc)
        {
            std::string m = argv[++i];
            if(m == "full") mode = CheckMode::full;
            else if(m == "sampled") mode = CheckMode::sampled;
            else if(m == "none") mode = CheckMode::none;
            else if(m == "csv") mode = CheckMode::csv;
            else { std::cerr << "Invalid --check-mode: " << m << "\n"; return 1; }
        }
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }
    if(cases_path.empty() || out_path.empty())
    {
        std::cerr << "Usage: fft_test_1d_chunked_v4 --cases <csv> --out <csv> [--check-mode full|sampled|none|csv]\n";
        return 1;
    }

    const auto cases = read_cases_csv(cases_path, mode);
    if(cases.empty())
    {
        std::cerr << "No cases in " << cases_path << "\n";
        return 1;
    }

    size_t max_n = 16;
    for(const auto& c : cases) max_n = std::max(max_n, c.n);

    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());
    std::ofstream fout(out_path);
    if(!fout) { std::cerr << "Cannot open output CSV: " << out_path << "\n"; return 1; }
    fout << "func,N,batch,role,is_warmup,warmup,iters,plan_ms,first_ms,min_ms,mean_ms,median_ms,max_ms,p25_ms,p75_ms,stddev_ms,spread,check,err_a,samples_ms\n";
    fout << std::setprecision(10);

    RocFFTSession session;
    BufferPool pool;
    pool.init(max_n);

    hipEvent_t ev_start = nullptr, ev_stop = nullptr;
    CHECK_HIP(hipEventCreate(&ev_start));
    CHECK_HIP(hipEventCreate(&ev_stop));

    for(const auto& c : cases)
    {
        const TransformKind kind = parse_func(c.func);
        PlanHandle p;
        const auto tp0 = std::chrono::steady_clock::now();
        create_plan_for_case(c.n, c.batch, kind, pool, p);
        const auto tp1 = std::chrono::steady_clock::now();
        const double plan_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        std::string check_str = "SKIP";
        double err_a = -1.0;
        if(c.do_check)
        {
            err_a = run_gpu_tone_check(c.n, kind, p, pool);
            const bool ok = std::isfinite(err_a) && err_a >= 0.0 && err_a < CHECK_TOL;
            check_str = ok ? "PASS" : "FAIL";
        }

        fill_ramp_input(c.n, kind, pool);

        void* ins[1]  = {pool.input};
        void* outs[1] = {pool.output};
        double first_ms = 0.0;
        std::vector<double> samples;
        samples.reserve(TEST_TIMES);

        for(int it = 0; it < WARMUP_TIMES + TEST_TIMES; ++it)
        {
            CHECK_HIP(hipEventRecord(ev_start, 0));
            CHECK_FFT(rocfft_execute(p.plan, ins, outs, p.info));
            CHECK_HIP(hipEventRecord(ev_stop, 0));
            CHECK_HIP(hipEventSynchronize(ev_stop));
            float ms_f = 0.0f;
            CHECK_HIP(hipEventElapsedTime(&ms_f, ev_start, ev_stop));
            if(it == 0) first_ms = static_cast<double>(ms_f);
            if(it >= WARMUP_TIMES) samples.push_back(static_cast<double>(ms_f));
        }
        CHECK_HIP(hipDeviceSynchronize());

        const Stats st = compute_stats(samples);
        fout << c.func << ',' << c.n << ',' << c.batch << ',' << c.role << ",1,"
             << WARMUP_TIMES << ',' << TEST_TIMES << ','
             << plan_ms << ',' << first_ms << ',' << st.min_ms << ',' << st.mean_ms << ','
             << st.median_ms << ',' << st.max_ms << ',' << st.p25_ms << ',' << st.p75_ms << ','
             << st.stddev_ms << ',' << st.spread << ',' << check_str << ',' << err_a << ",\"[";
        for(size_t i = 0; i < samples.size(); ++i)
        {
            if(i) fout << ',';
            fout << std::setprecision(9) << samples[i];
        }
        fout << std::setprecision(10) << "]\"\n";
        fout.flush();
    }

    CHECK_HIP(hipEventDestroy(ev_start));
    CHECK_HIP(hipEventDestroy(ev_stop));
    return 0;
}
