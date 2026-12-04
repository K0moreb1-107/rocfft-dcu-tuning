// Pre-release public API guard checks for EXP-144 stable promotion.
// Supports 1D/2D/3D, DP/SP, notinplace/inplace, batch>1, stride>1, scale!=1,
// device load/store callbacks with unique access count verification,
// 2048-byte buffer guard canaries, two-round execution, and --single trace mode.

#include <hip/hip_complex.h>
#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

static void hip_check(hipError_t status)
{
    if(status != hipSuccess)
        throw std::runtime_error(std::string("hip error: ") + hipGetErrorString(status));
}

static void fft_check(rocfft_status status)
{
    if(status != rocfft_status_success)
        throw std::runtime_error("rocfft status " + std::to_string(status));
}

struct GuardedBuffer
{
    static constexpr size_t guard = 2048;
    static constexpr unsigned char canary = 0xa5;
    unsigned char* device = nullptr;
    size_t bytes = 1;

    explicit GuardedBuffer(size_t size)
        : bytes(std::max<size_t>(size, 1))
    {
        hip_check(hipMalloc(&device, bytes + 2 * guard));
        hip_check(hipMemset(device, canary, bytes + 2 * guard));
    }

    GuardedBuffer(const GuardedBuffer&) = delete;
    GuardedBuffer& operator=(const GuardedBuffer&) = delete;

    void* data() const { return device + guard; }

    bool check() const
    {
        std::vector<unsigned char> host(2 * guard);
        hip_check(hipMemcpy(host.data(), device, guard, hipMemcpyDeviceToHost));
        hip_check(hipMemcpy(host.data() + guard, device + guard + bytes, guard, hipMemcpyDeviceToHost));
        return std::all_of(host.begin(), host.end(), [](unsigned char b) { return b == canary; });
    }

    ~GuardedBuffer()
    {
        if(device)
            (void)hipFree(device);
    }
};

struct CallbackData
{
    unsigned int* counts;
    size_t length;
};

__device__ bool counted(CallbackData* cb, size_t offset)
{
    atomicAdd(cb->counts + (offset < cb->length ? offset : cb->length), 1u);
    return offset < cb->length;
}

__device__ double load_real(double* data, size_t offset, void* userdata, void*)
{
    if(!counted(static_cast<CallbackData*>(userdata), offset))
        return 0.0;
    return data[offset] * 0.75 + double(offset % 7) * 0.03125;
}

__device__ hipDoubleComplex load_complex(hipDoubleComplex* data, size_t offset, void* userdata, void*)
{
    if(!counted(static_cast<CallbackData*>(userdata), offset))
        return {0.0, 0.0};
    const auto value = data[offset];
    const auto* cb = static_cast<CallbackData*>(userdata);
    const double imag_adj
        = (offset > 0 && offset + 1 < cb->length) ? double(offset % 11) * 0.015625 : 0.0;
    return {value.x * 0.75 + double(offset % 7) * 0.03125, value.y * 0.75 + imag_adj};
}

__device__ void store_real(double* data, size_t offset, double value, void* userdata, void*)
{
    if(counted(static_cast<CallbackData*>(userdata), offset))
        data[offset] = value * 1.125 + double(offset % 5) * 0.015625;
}

__device__ void store_complex(
    hipDoubleComplex* data, size_t offset, hipDoubleComplex value, void* userdata, void*)
{
    if(counted(static_cast<CallbackData*>(userdata), offset))
    {
        const auto* cb = static_cast<CallbackData*>(userdata);
        const double imag_adj
            = (offset > 0 && offset + 1 < cb->length) ? double(offset % 3 + 1) * 0.03125 : 0.0;
        data[offset] = {value.x * 1.125 + double(offset % 5) * 0.015625,
                        value.y * 1.125 + imag_adj};
    }
}

__device__ auto load_real_pointer = load_real;
__device__ auto load_complex_pointer = load_complex;
__device__ auto store_real_pointer = store_real;
__device__ auto store_complex_pointer = store_complex;

static void write_bin(const std::string& path, const void* data, size_t bytes)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if(!out)
        throw std::runtime_error("cannot write bin: " + path);
    if(bytes > 0)
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if(!out)
        throw std::runtime_error("failed writing bin: " + path);
}

static std::vector<unsigned char> read_bin(const std::string& path, size_t bytes)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if(!in || static_cast<size_t>(in.tellg()) != bytes)
        throw std::runtime_error("binary length mismatch: " + path);
    std::vector<unsigned char> buf(bytes);
    in.seekg(0);
    if(bytes > 0)
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    if(!in)
        throw std::runtime_error("failed reading bin: " + path);
    return buf;
}

struct CaseSpec
{
    std::string case_id;
    std::string func;
    std::vector<size_t> dims;
    std::string placement;
    size_t batch = 1;
    size_t stride = 1;
    double scale = 1.0;
    std::string callbacks;
    std::string pattern;
};

static std::vector<size_t> parse_dims(const std::string& s)
{
    std::vector<size_t> out;
    std::stringstream ss(s);
    std::string tok;
    while(std::getline(ss, tok, 'x'))
    {
        if(!tok.empty())
            out.push_back(std::stoull(tok));
    }
    if(out.empty() || out.size() > 3)
        throw std::runtime_error("invalid dims: " + s);
    return out;
}

static bool is_single_precision(const std::string& func)
{
    return func == "r2c" || func == "c2r" || func == "c2c_fwd";
}

static bool is_real_forward(const std::string& func)
{
    return func == "d2z" || func == "r2c";
}

static bool is_real_inverse(const std::string& func)
{
    return func == "z2d" || func == "c2r";
}

static bool is_complex(const std::string& func)
{
    return func == "z2z_fwd" || func == "z2z_inv" || func == "c2c_fwd";
}

static rocfft_transform_type to_transform_type(const std::string& func)
{
    if(func == "d2z" || func == "r2c")
        return rocfft_transform_type_real_forward;
    if(func == "z2d" || func == "c2r")
        return rocfft_transform_type_real_inverse;
    if(func == "z2z_fwd" || func == "c2c_fwd")
        return rocfft_transform_type_complex_forward;
    if(func == "z2z_inv")
        return rocfft_transform_type_complex_inverse;
    throw std::runtime_error("unknown func: " + func);
}

static double pattern_val(const std::string& pattern, size_t idx, size_t total, size_t salt)
{
    if(pattern == "dense")
    {
        return std::sin(0.013 * double(idx + 1) + 0.37 * double(salt))
             + 0.5 * std::cos(0.007 * double(idx % 997) + 0.19 * double(salt));
    }
    if(pattern == "endpoint")
    {
        if(idx == 0)
            return 1.25;
        if(idx + 1 == total)
            return -0.75;
        return 0.0;
    }
    if(pattern == "midpoint")
    {
        if(idx == total / 2)
            return 1.5;
        if(total > 2 && idx == total / 2 - 1)
            return -0.5;
        return 0.0;
    }
    if(pattern == "tail")
    {
        const size_t tail_start = total > 8 ? total - 8 : 0;
        if(idx >= tail_start)
            return 0.25 * double(static_cast<int>(idx - tail_start) - 3);
        return 0.0;
    }
    throw std::runtime_error("unknown pattern: " + pattern);
}

template <typename RealT, typename CplxT>
static void fill_host_buffers(const CaseSpec& cs,
    std::vector<unsigned char>& in_bytes_buf,
    std::vector<unsigned char>& init_out_buf,
    size_t& logical_in_elems,
    size_t& logical_out_elems)
{
    const size_t n0 = cs.dims[0];
    size_t higher = 1;
    for(size_t d = 1; d < cs.dims.size(); ++d)
        higher *= cs.dims[d];
    const size_t n_half = n0 / 2 + 1;
    const size_t n_pad = 2 * n_half;
    const bool inplace = (cs.placement == "inplace");

    if(is_complex(cs.func))
    {
        const size_t row_elems = n0 * cs.stride;
        const size_t total_elems = cs.batch * higher * row_elems;
        logical_in_elems = total_elems;
        logical_out_elems = total_elems;
        std::vector<CplxT> in_vec(total_elems, CplxT{0, 0});
        const size_t active_total = cs.batch * higher * n0;
        for(size_t b = 0; b < cs.batch * higher; ++b)
        {
            for(size_t i = 0; i < n0; ++i)
            {
                const size_t logical_idx = b * n0 + i;
                const size_t phys_idx = b * row_elems + i * cs.stride;
                in_vec[phys_idx].x = static_cast<RealT>(pattern_val(cs.pattern, logical_idx, active_total, 1));
                in_vec[phys_idx].y = static_cast<RealT>(pattern_val(cs.pattern, logical_idx, active_total, 2));
            }
        }
        in_bytes_buf.resize(total_elems * sizeof(CplxT));
        std::memcpy(in_bytes_buf.data(), in_vec.data(), in_bytes_buf.size());
        init_out_buf.assign(total_elems * sizeof(CplxT), 0);
    }
    else if(is_real_forward(cs.func))
    {
        const size_t in_row = inplace ? n_pad : (n0 * cs.stride);
        const size_t out_row = n_half * cs.stride;
        const size_t total_in = cs.batch * higher * in_row;
        const size_t total_out = cs.batch * higher * out_row;
        logical_in_elems = total_in;
        logical_out_elems = total_out;
        std::vector<RealT> in_vec(total_in, RealT(0));
        const size_t active_total = cs.batch * higher * n0;
        for(size_t b = 0; b < cs.batch * higher; ++b)
        {
            for(size_t i = 0; i < n0; ++i)
            {
                const size_t logical_idx = b * n0 + i;
                const size_t phys_idx = b * in_row + i * (inplace ? 1 : cs.stride);
                in_vec[phys_idx] = static_cast<RealT>(pattern_val(cs.pattern, logical_idx, active_total, 3));
            }
        }
        in_bytes_buf.resize(total_in * sizeof(RealT));
        std::memcpy(in_bytes_buf.data(), in_vec.data(), in_bytes_buf.size());
        init_out_buf.assign(total_out * sizeof(CplxT), 0);
    }
    else
    {
        const size_t in_row = n_half * cs.stride;
        const size_t out_row = inplace ? n_pad : (n0 * cs.stride);
        const size_t total_in = cs.batch * higher * in_row;
        const size_t total_out = cs.batch * higher * out_row;
        logical_in_elems = total_in;
        logical_out_elems = total_out;
        std::vector<CplxT> in_vec(total_in, CplxT{0, 0});
        const size_t active_total = cs.batch * higher * n_half;
        for(size_t b = 0; b < cs.batch * higher; ++b)
        {
            for(size_t k = 0; k < n_half; ++k)
            {
                const size_t logical_idx = b * n_half + k;
                const size_t phys_idx = b * in_row + k * (inplace ? 1 : cs.stride);
                in_vec[phys_idx].x = static_cast<RealT>(pattern_val(cs.pattern, logical_idx, active_total, 4));
                const bool zero_imag = (k == 0) || ((n0 % 2 == 0) && (k == n0 / 2));
                in_vec[phys_idx].y = zero_imag
                    ? RealT(0)
                    : static_cast<RealT>(pattern_val(cs.pattern, logical_idx, active_total, 5));
            }
        }
        in_bytes_buf.resize(total_in * sizeof(CplxT));
        std::memcpy(in_bytes_buf.data(), in_vec.data(), in_bytes_buf.size());
        init_out_buf.assign(total_out * sizeof(RealT), 0);
    }
}

template <typename RealT>
static double compute_rel_error(const std::vector<unsigned char>& actual_raw,
    const std::vector<unsigned char>& expected_raw,
    const CaseSpec& cs)
{
    const size_t count = actual_raw.size() / sizeof(RealT);
    if(expected_raw.size() != actual_raw.size())
        throw std::runtime_error("output size mismatch");

    const bool check_real_pad = is_real_inverse(cs.func) && (cs.placement == "inplace");
    const bool check_stride = (cs.stride > 1) && !check_real_pad;
    const size_t n0 = cs.dims[0];
    const size_t n_pad = 2 * (n0 / 2 + 1);
    const size_t out_comps = is_real_inverse(cs.func) ? 1 : 2;
    const size_t out_row_elems = is_real_forward(cs.func) ? (n0 / 2 + 1) : n0;

    double peak = 0.0;
    double err = 0.0;
    for(size_t idx = 0; idx < count; ++idx)
    {
        if(check_real_pad)
        {
            if((idx % n_pad) >= n0)
                continue;
        }
        else if(check_stride)
        {
            const size_t elem_idx = idx / out_comps;
            const size_t row_pos = elem_idx % (out_row_elems * cs.stride);
            if((row_pos % cs.stride) != 0)
                continue;
        }
        RealT a{}, e{};
        std::memcpy(&a, actual_raw.data() + idx * sizeof(RealT), sizeof(RealT));
        std::memcpy(&e, expected_raw.data() + idx * sizeof(RealT), sizeof(RealT));
        if(!std::isfinite(static_cast<double>(a)) || !std::isfinite(static_cast<double>(e)))
            throw std::runtime_error("nonfinite output element at index " + std::to_string(idx));
        peak = std::max(peak, std::abs(static_cast<double>(e)));
        err = std::max(err, std::abs(static_cast<double>(a) - static_cast<double>(e)));
    }
    return err / std::max(1.0, peak);
}

struct CaseResult
{
    double max_err = 0.0;
    size_t work_bytes = 0;
    bool load_all_ones = true;
    bool store_all_ones = true;
    bool counts_match_official = true;
    bool input_preserved = true;
};

static CaseResult run_batch_case(
    const CaseSpec& cs, const std::string& mode, const std::string& ref_dir)
{
    const bool sp = is_single_precision(cs.func);
    const bool inplace = (cs.placement == "inplace");
    const bool load_cb = (cs.callbacks == "load" || cs.callbacks == "both");
    const bool store_cb = (cs.callbacks == "store" || cs.callbacks == "both");
    if((load_cb || store_cb) && (sp || cs.dims.size() != 1 || inplace || cs.stride != 1 || cs.batch != 1))
        throw std::runtime_error("callbacks helper supports 1D DP notinplace stride=1 batch=1 only");

    std::vector<unsigned char> original, init_out;
    size_t in_elems = 0, out_elems = 0;
    if(sp)
        fill_host_buffers<float, hipFloatComplex>(cs, original, init_out, in_elems, out_elems);
    else
        fill_host_buffers<double, hipDoubleComplex>(cs, original, init_out, in_elems, out_elems);

    const size_t in_bytes = original.size();
    const size_t out_bytes = init_out.size();

    rocfft_plan_description desc = nullptr;
    const bool need_desc = (cs.scale != 1.0) || (cs.stride != 1) || (inplace && !is_complex(cs.func));
    if(need_desc)
    {
        fft_check(rocfft_plan_description_create(&desc));
        if(cs.scale != 1.0)
            fft_check(rocfft_plan_description_set_scale_factor(desc, cs.scale));
        if(cs.stride != 1 || (inplace && !is_complex(cs.func)))
        {
            if(cs.dims.size() != 1)
                throw std::runtime_error("custom stride/inplace layout tested for 1D");
            const size_t n0 = cs.dims[0];
            const size_t n_half = n0 / 2 + 1;
            const size_t n_pad = 2 * n_half;
            if(is_complex(cs.func))
            {
                const std::vector<size_t> st = {cs.stride};
                const size_t dist = n0 * cs.stride;
                fft_check(rocfft_plan_description_set_data_layout(desc,
                    rocfft_array_type_complex_interleaved,
                    rocfft_array_type_complex_interleaved,
                    nullptr, nullptr, 1, st.data(), dist, 1, st.data(), dist));
            }
            else if(is_real_forward(cs.func))
            {
                const std::vector<size_t> ist = {inplace ? 1 : cs.stride};
                const std::vector<size_t> ost = {inplace ? 1 : cs.stride};
                const size_t idist = inplace ? n_pad : (n0 * cs.stride);
                const size_t odist = inplace ? n_half : (n_half * cs.stride);
                fft_check(rocfft_plan_description_set_data_layout(desc,
                    rocfft_array_type_real,
                    rocfft_array_type_hermitian_interleaved,
                    nullptr, nullptr, 1, ist.data(), idist, 1, ost.data(), odist));
            }
            else
            {
                const std::vector<size_t> ist = {inplace ? 1 : cs.stride};
                const std::vector<size_t> ost = {inplace ? 1 : cs.stride};
                const size_t idist = inplace ? n_half : (n_half * cs.stride);
                const size_t odist = inplace ? n_pad : (n0 * cs.stride);
                fft_check(rocfft_plan_description_set_data_layout(desc,
                    rocfft_array_type_hermitian_interleaved,
                    rocfft_array_type_real,
                    nullptr, nullptr, 1, ist.data(), idist, 1, ost.data(), odist));
            }
        }
    }

    const rocfft_result_placement place_enum
        = inplace ? rocfft_placement_inplace : rocfft_placement_notinplace;
    const rocfft_transform_type xtype = to_transform_type(cs.func);
    const rocfft_precision prec
        = sp ? rocfft_precision_single : rocfft_precision_double;

    rocfft_plan first_plan = nullptr, second_plan = nullptr;
    auto cleanup_plans = [&]() {
        if(first_plan)
            (void)rocfft_plan_destroy(first_plan);
        if(second_plan)
            (void)rocfft_plan_destroy(second_plan);
        if(desc)
            (void)rocfft_plan_description_destroy(desc);
    };

    try
    {
        fft_check(rocfft_plan_create(
            &first_plan, place_enum, xtype, prec, cs.dims.size(), cs.dims.data(), cs.batch, desc));
        fft_check(rocfft_plan_create(
            &second_plan, place_enum, xtype, prec, cs.dims.size(), cs.dims.data(), cs.batch, desc));
        fft_check(rocfft_plan_destroy(first_plan));
        first_plan = nullptr;

        size_t work_bytes = 0;
        fft_check(rocfft_plan_get_work_buffer_size(second_plan, &work_bytes));

        const size_t io_bytes = inplace ? std::max(in_bytes, out_bytes) : in_bytes;
        GuardedBuffer input(io_bytes);
        GuardedBuffer output(inplace ? 1 : out_bytes);
        GuardedBuffer work(work_bytes);
        GuardedBuffer load_counts((in_elems + 1) * sizeof(unsigned int));
        GuardedBuffer store_counts((out_elems + 1) * sizeof(unsigned int));
        GuardedBuffer load_data(sizeof(CallbackData)), store_data(sizeof(CallbackData));

        const CallbackData lcb{static_cast<unsigned int*>(load_counts.data()), in_elems};
        const CallbackData scb{static_cast<unsigned int*>(store_counts.data()), out_elems};
        hip_check(hipMemcpy(load_data.data(), &lcb, sizeof(lcb), hipMemcpyHostToDevice));
        hip_check(hipMemcpy(store_data.data(), &scb, sizeof(scb), hipMemcpyHostToDevice));

        void* load_fns[1] = {nullptr};
        void* store_fns[1] = {nullptr};
        void* load_ud[1] = {load_data.data()};
        void* store_ud[1] = {store_data.data()};

        rocfft_execution_info info = nullptr;
        fft_check(rocfft_execution_info_create(&info));
        auto destroy_info = [](rocfft_execution_info p) {
            if(p)
                (void)rocfft_execution_info_destroy(p);
        };
        std::unique_ptr<std::remove_pointer_t<rocfft_execution_info>, decltype(destroy_info)>
            owned_info(info, destroy_info);

        if(work_bytes > 0)
            fft_check(rocfft_execution_info_set_work_buffer(info, work.data(), work_bytes));

        if(load_cb || store_cb)
        {
            if(is_complex(cs.func))
            {
                hip_check(hipMemcpyFromSymbol(
                    &load_fns[0], HIP_SYMBOL(load_complex_pointer), sizeof(load_fns[0])));
                hip_check(hipMemcpyFromSymbol(
                    &store_fns[0], HIP_SYMBOL(store_complex_pointer), sizeof(store_fns[0])));
            }
            else if(is_real_forward(cs.func))
            {
                hip_check(hipMemcpyFromSymbol(
                    &load_fns[0], HIP_SYMBOL(load_real_pointer), sizeof(load_fns[0])));
                hip_check(hipMemcpyFromSymbol(
                    &store_fns[0], HIP_SYMBOL(store_complex_pointer), sizeof(store_fns[0])));
            }
            else
            {
                hip_check(hipMemcpyFromSymbol(
                    &load_fns[0], HIP_SYMBOL(load_complex_pointer), sizeof(load_fns[0])));
                hip_check(hipMemcpyFromSymbol(
                    &store_fns[0], HIP_SYMBOL(store_real_pointer), sizeof(store_fns[0])));
            }
            if(load_cb)
                fft_check(rocfft_execution_info_set_load_callback(info, load_fns, load_ud, 0));
            if(store_cb)
                fft_check(rocfft_execution_info_set_store_callback(info, store_fns, store_ud, 0));
        }

        const std::string out_file = ref_dir + "/" + (cs.case_id + ".out");
        const std::string lcnt_file = ref_dir + "/" + (cs.case_id + ".lcnt");
        const std::string scnt_file = ref_dir + "/" + (cs.case_id + ".scnt");

        CaseResult res;
        res.work_bytes = work_bytes;

        for(int round = 0; round < 2; ++round)
        {
            if(inplace)
                hip_check(hipMemset(input.data(), 0, io_bytes));
            hip_check(hipMemcpy(input.data(), original.data(), in_bytes, hipMemcpyHostToDevice));
            if(!inplace)
                hip_check(hipMemcpy(output.data(), init_out.data(), out_bytes, hipMemcpyHostToDevice));
            hip_check(hipMemset(load_counts.data(), 0, load_counts.bytes));
            hip_check(hipMemset(store_counts.data(), 0, store_counts.bytes));

            void* in_ptr = input.data();
            void* out_ptr = inplace ? input.data() : output.data();
            fft_check(rocfft_execute(second_plan, &in_ptr, inplace ? nullptr : &out_ptr, info));
            hip_check(hipDeviceSynchronize());

            std::vector<unsigned char> actual(out_bytes);
            hip_check(hipMemcpy(
                actual.data(), inplace ? input.data() : output.data(), out_bytes, hipMemcpyDeviceToHost));

            if(!inplace)
            {
                std::vector<unsigned char> unchanged(in_bytes);
                hip_check(hipMemcpy(unchanged.data(), input.data(), in_bytes, hipMemcpyDeviceToHost));
                if(unchanged != original)
                {
                    res.input_preserved = false;
                    if(!is_real_inverse(cs.func))
                        throw std::runtime_error("input buffer modified in notinplace execution");
                }
            }

            std::vector<unsigned int> lc(in_elems + 1), sc(out_elems + 1);
            hip_check(hipMemcpy(lc.data(), load_counts.data(), load_counts.bytes, hipMemcpyDeviceToHost));
            hip_check(hipMemcpy(sc.data(), store_counts.data(), store_counts.bytes, hipMemcpyDeviceToHost));
            if(lc.back() != 0)
                throw std::runtime_error("load callback out-of-range count=" + std::to_string(lc.back()));
            if(sc.back() != 0)
                throw std::runtime_error("store callback out-of-range count=" + std::to_string(sc.back()));

            const unsigned int expected_l = load_cb ? 1u : 0u;
            const unsigned int expected_s = store_cb ? 1u : 0u;
            const bool l_all_ones
                = std::all_of(lc.begin(), lc.end() - 1, [&](unsigned int v) { return v == expected_l; });
            const bool s_all_ones
                = std::all_of(sc.begin(), sc.end() - 1, [&](unsigned int v) { return v == expected_s; });
            res.load_all_ones = res.load_all_ones && l_all_ones;
            res.store_all_ones = res.store_all_ones && s_all_ones;

            for(const auto* buf : {&input, &output, &work, &load_counts, &store_counts, &load_data, &store_data})
            {
                if(!buf->check())
                    throw std::runtime_error("guard canary corrupted");
            }

            if(mode == "dump")
            {
                if(round == 1)
                {
                    write_bin(out_file, actual.data(), actual.size());
                    if(load_cb)
                        write_bin(lcnt_file, lc.data(), in_elems * sizeof(unsigned int));
                    if(store_cb)
                        write_bin(scnt_file, sc.data(), out_elems * sizeof(unsigned int));
                }
            }
            else
            {
                const auto expected = read_bin(out_file, out_bytes);
                const double rel_err
                    = sp ? compute_rel_error<float>(actual, expected, cs)
                         : compute_rel_error<double>(actual, expected, cs);
                res.max_err = std::max(res.max_err, rel_err);
                const double tol = sp ? 1e-5 : 1e-9;
                if(!(rel_err < tol))
                {
                    std::ostringstream msg;
                    msg << std::setprecision(17) << "tolerance exceeded: rel_err=" << rel_err
                        << " tol=" << tol;
                    throw std::runtime_error(msg.str());
                }

                if(load_cb)
                {
                    const auto off_raw = read_bin(lcnt_file, in_elems * sizeof(unsigned int));
                    std::vector<unsigned int> off_lc(in_elems);
                    std::memcpy(off_lc.data(), off_raw.data(), off_raw.size());
                    const bool off_ones = std::all_of(
                        off_lc.begin(), off_lc.end(), [](unsigned int v) { return v == 1u; });
                    const bool eq_off = std::equal(lc.begin(), lc.end() - 1, off_lc.begin());
                    res.counts_match_official = res.counts_match_official && eq_off;
                    if(off_ones && !l_all_ones)
                    {
                        unsigned int cmin = lc[0], cmax = lc[0];
                        size_t n0 = 0, n1 = 0, ngt1 = 0;
                        for(size_t qi = 0; qi < in_elems; ++qi)
                        {
                            cmin = std::min(cmin, lc[qi]);
                            cmax = std::max(cmax, lc[qi]);
                            if(lc[qi] == 0) ++n0;
                            else if(lc[qi] == 1) ++n1;
                            else ++ngt1;
                        }
                        std::ostringstream cm;
                        cm << std::setprecision(17)
                           << "load callback unique count mismatch (official=all_1s, rel_err="
                           << rel_err << ", len=" << in_elems << ", min=" << cmin
                           << ", max=" << cmax << ", zero=" << n0 << ", one=" << n1
                           << ", gt1=" << ngt1 << ")";
                        throw std::runtime_error(cm.str());
                    }
                    if(!off_ones && !l_all_ones && !eq_off)
                        throw std::runtime_error("load callback count differs from official");
                }
                if(store_cb)
                {
                    const auto off_raw = read_bin(scnt_file, out_elems * sizeof(unsigned int));
                    std::vector<unsigned int> off_sc(out_elems);
                    std::memcpy(off_sc.data(), off_raw.data(), off_raw.size());
                    const bool off_ones = std::all_of(
                        off_sc.begin(), off_sc.end(), [](unsigned int v) { return v == 1u; });
                    const bool eq_off = std::equal(sc.begin(), sc.end() - 1, off_sc.begin());
                    res.counts_match_official = res.counts_match_official && eq_off;
                    if(off_ones && !s_all_ones)
                        throw std::runtime_error("store callback unique count mismatch (official=all_1s)");
                    if(!off_ones && !s_all_ones && !eq_off)
                        throw std::runtime_error("store callback count differs from official");
                }
            }
        }
        cleanup_plans();
        return res;
    }
    catch(...)
    {
        cleanup_plans();
        throw;
    }
}

static int run_single_trace(size_t n, const std::string& func)
{
    fft_check(rocfft_setup());
    const rocfft_transform_type xtype
        = (func == "d2z_1d" || func == "d2z") ? rocfft_transform_type_real_forward
        : (func == "z2d_1d" || func == "z2d") ? rocfft_transform_type_real_inverse
                                              : rocfft_transform_type_complex_forward;
    rocfft_plan plan = nullptr;
    fft_check(rocfft_plan_create(
        &plan, rocfft_placement_notinplace, xtype, rocfft_precision_double, 1, &n, 1, nullptr));
    fft_check(rocfft_plan_get_print(plan));
    size_t work_bytes = 0;
    fft_check(rocfft_plan_get_work_buffer_size(plan, &work_bytes));

    const size_t n_half = n / 2 + 1;
    const size_t in_bytes = (xtype == rocfft_transform_type_real_forward)
        ? n * sizeof(double)
        : (xtype == rocfft_transform_type_real_inverse ? n_half : n) * sizeof(hipDoubleComplex);
    const size_t out_bytes = (xtype == rocfft_transform_type_real_inverse)
        ? n * sizeof(double)
        : (xtype == rocfft_transform_type_real_forward ? n_half : n) * sizeof(hipDoubleComplex);

    GuardedBuffer input(in_bytes), output(out_bytes), work(work_bytes);
    hip_check(hipMemset(input.data(), 0, in_bytes));
    hip_check(hipMemset(output.data(), 0, out_bytes));

    rocfft_execution_info info = nullptr;
    fft_check(rocfft_execution_info_create(&info));
    if(work_bytes > 0)
        fft_check(rocfft_execution_info_set_work_buffer(info, work.data(), work_bytes));
    void* in_p = input.data();
    void* out_p = output.data();
    fft_check(rocfft_execute(plan, &in_p, &out_p, info));
    hip_check(hipDeviceSynchronize());

    (void)rocfft_execution_info_destroy(info);
    (void)rocfft_plan_destroy(plan);
    fft_check(rocfft_cleanup());
    return 0;
}

static std::string json_escape(const std::string& s)
{
    std::ostringstream o;
    for(char c : s)
    {
        if(c == '"')
            o << "\\\"";
        else if(c == '\\')
            o << "\\\\";
        else if(c == '\n')
            o << "\\n";
        else
            o << c;
    }
    return o.str();
}

int main(int argc, char** argv)
{
    try
    {
        if(argc == 4 && std::string(argv[1]) == "--single")
        {
            return run_single_trace(std::stoull(argv[2]), argv[3]);
        }
        std::string manifest_path, mode, ref_dir_str;
        for(int i = 1; i + 1 < argc; i += 2)
        {
            const std::string k(argv[i]), v(argv[i + 1]);
            if(k == "--batch")
                manifest_path = v;
            else if(k == "--mode")
                mode = v;
            else if(k == "--ref-dir")
                ref_dir_str = v;
        }
        if(manifest_path.empty() || (mode != "dump" && mode != "verify") || ref_dir_str.empty())
        {
            std::cerr << "Usage: --batch <manifest.tsv> --mode <dump|verify> --ref-dir <dir> | --single <N> <func>\n";
            return 2;
        }
        const std::string& ref_dir = ref_dir_str;

        std::ifstream fin(manifest_path);
        if(!fin)
            throw std::runtime_error("cannot open manifest: " + manifest_path);

        fft_check(rocfft_setup());
        std::string line;
        size_t cases = 0, failures = 0;
        while(std::getline(fin, line))
        {
            if(line.empty() || line[0] == '#')
                continue;
            std::istringstream iss(line);
            CaseSpec cs;
            std::string dims_s;
            if(!(iss >> cs.case_id >> cs.func >> dims_s >> cs.placement >> cs.batch >> cs.stride
                   >> cs.scale >> cs.callbacks >> cs.pattern))
                throw std::runtime_error("malformed manifest line: " + line);
            cs.dims = parse_dims(dims_s);
            ++cases;
            try
            {
                const auto r = run_batch_case(cs, mode, ref_dir);
                std::cout << std::setprecision(17)
                          << "FULL_RELEASE_CASE {\"case_id\":\"" << json_escape(cs.case_id)
                          << "\",\"ok\":true,\"max_err\":" << r.max_err
                          << ",\"work_bytes\":" << r.work_bytes
                          << ",\"load_all_ones\":" << (r.load_all_ones ? "true" : "false")
                          << ",\"store_all_ones\":" << (r.store_all_ones ? "true" : "false")
                          << ",\"counts_match_official\":" << (r.counts_match_official ? "true" : "false")
                          << ",\"input_preserved\":" << (r.input_preserved ? "true" : "false")
                          << "}\n";
            }
            catch(const std::exception& e)
            {
                ++failures;
                std::cout << "FULL_RELEASE_CASE {\"case_id\":\"" << json_escape(cs.case_id)
                          << "\",\"ok\":false,\"error\":\"" << json_escape(e.what()) << "\"}\n";
            }
        }
        fft_check(rocfft_cleanup());
        std::cout << "FULL_RELEASE_SUMMARY {\"cases\":" << cases << ",\"failures\":" << failures << "}\n";
        return failures == 0 ? 0 : 1;
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
