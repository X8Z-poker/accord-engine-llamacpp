// tools/accord-worker/acrd_expert_worker.cpp
//
// MIT License.
// Standard `ggml` Expert Fabric worker (`--accord-expert-worker`) implementing Accord
// ACRD C-ABI v4 (`acrd_serve_expert_tcp`, `op = 24..=27`) with zero modifications to `ggml/`.
//
// Architecture:
// - Backend-neutral `ggml` execution: CPU (`ggml_backend_cpu_init` + persistent `ggml_threadpool_t`)
//   or GPU/NPU (`ggml_backend_dev_init` for CUDA / Vulkan / Metal / OpenCL / Hexagon / HIP / auto).
// - Per-layer contiguous 3D weight slabs (`gate_3d`, `up_3d`, `down_3d` over a single
//   `ggml_backend_buffer_t` per non-empty layer) with rollback-safe RAM budget enforcement,
//   `KEEP_EXISTING` + `HAS_MODEL_HASH` in-place zero-copy reuse and grow-with-copy migration,
//   and atomic `on_load` slice commits.
// - Unified weighted-reduce `on_eval`: executes 4-node (3-node for SiLU_NoGate) `ggml_mul_mat_id`
//   graphs with `[1, n_chunk]` valid slot IDs (zero `-1` entries) and expert-aligned sub-batching
//   (`kMaxPairsPerGraph = 1536`) over a persistent `ggml_gallocr_t`, activating upstream tiled
//   AVX2 / CUDA MMQ micro-GEMM kernels across all experts in one compute pass.

#include "acrd_expert_worker.hpp"
#include "acrd_expert_cache.hpp"
#include "acrd_expert_mmap.hpp"
#include "acrd_wrapper.hpp"

#include "accord_wire.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define ACCORD_EP_HAS_SSE2 1
#include <emmintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#define ACCORD_EP_HAS_NEON 1
#include <arm_neon.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif
#endif

namespace accord_expert_worker {

namespace {

constexpr uint64_t kMiB = 1048576ull;
constexpr uint64_t kGiB = 1073741824ull;
constexpr uint64_t kCpuAutoRamMarginBytes = 4ull * kGiB;
[[maybe_unused]] constexpr uint64_t kGpuAutoVramMarginBytes = 1728ull * kMiB;
constexpr uint64_t kMinAutoBudgetBytes = 256ull * kMiB;

constexpr uint32_t kMaxLayers = 4096u;
constexpr uint32_t kMaxExperts = 65536u;
constexpr uint64_t kMaxTotalExpertSlots = 16777216ull;
constexpr uint32_t kMaxNEmbd = 65536u;
constexpr uint32_t kMaxFfDim = 262144u;
constexpr uint32_t kMaxBatchTokens = 1024u;
constexpr uint16_t kMaxEvalPairs = 8192u;
constexpr uint32_t kMaxPairsPerGraph = 1536u;
constexpr size_t kMaxEvalGraphNodes = 128u;
constexpr uint32_t kMaxFusedReduceK = 16u;
constexpr size_t kMaxCachedGraphs = 256u;
constexpr size_t kMaxOpenClCachedGraphs = 32u;
constexpr size_t kMaxAssignmentsPerFrame = 65536u;

constexpr int32_t kAcrdOk = 0;
constexpr int32_t kAcrdErrInvalidArg = -1;
constexpr int32_t kAcrdErrOom = -2;
constexpr int32_t kAcrdErrRuntime = -3;

#if !defined(LLAMA_ACCORD_STATIC_LIB)
volatile uint8_t g_signal_stop = 0;

void expert_signal_handler(int) {
    g_signal_stop = 1;
}
#endif

std::atomic<uint64_t> g_mmap_dir_seq{ 0ull };
std::atomic<bool> g_ggml_backends_initialized{ false };

// RAII environment variable override that unconditionally restores the prior value (set or unset).
class ScopedEnvVar {
public:
    ScopedEnvVar() noexcept = default;
    ~ScopedEnvVar() noexcept { restore(); }
    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

    void set(const char* name, const char* value) noexcept {
        restore();
        if (!name || !*name) return;
        try {
            name_ = name;
            had_prev_ = read_env(name_.c_str(), prev_value_);
            active_ = true;
            apply_value(name_.c_str(), value ? value : "");
        } catch (...) {
            active_ = false;
            had_prev_ = false;
            name_.clear();
            prev_value_.clear();
        }
    }

    void restore() noexcept {
        if (!active_) return;
        if (had_prev_) {
            apply_value(name_.c_str(), prev_value_.c_str());
        } else {
            unset_value(name_.c_str());
        }
        active_ = false;
        had_prev_ = false;
        name_.clear();
        prev_value_.clear();
    }

    static bool read_env(const char* name, std::string& out) {
        out.clear();
#if defined(_WIN32)
        char* buf = nullptr;
        size_t len = 0u;
        if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
            try {
                out.assign(buf);
            } catch (...) {
                std::free(buf);
                throw;
            }
            std::free(buf);
            return true;
        }
        return false;
#else
        const char* cur = std::getenv(name);
        if (cur != nullptr) {
            out.assign(cur);
            return true;
        }
        return false;
#endif
    }

private:

    static void apply_value(const char* name, const char* value) noexcept {
#if defined(_WIN32)
        (void) _putenv_s(name, value);
#else
        (void) setenv(name, value, 1);
#endif
    }

    static void unset_value(const char* name) noexcept {
#if defined(_WIN32)
        (void) _putenv_s(name, "");
#else
        (void) unsetenv(name);
#endif
    }

    std::string name_;
    std::string prev_value_;
    bool had_prev_ = false;
    bool active_ = false;
};

// ---------------------------------------------------------------------------
// Small string / secret / OS memory helpers
// ---------------------------------------------------------------------------

void write_err(char* err_buf, size_t err_cap, const std::string& msg) noexcept {
    if (!err_buf || err_cap == 0) return;
    const size_t n = std::min(msg.size(), err_cap - 1);
    if (n > 0) {
        std::memcpy(err_buf, msg.data(), n);
    }
    err_buf[n] = '\0';
}

std::string to_lower_copy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

void secure_zero(void* ptr, size_t n) noexcept {
    if (!ptr || n == 0) return;
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0; i < n; ++i) {
        p[i] = 0;
    }
}

struct ScopedZeroizeBytes32 {
    uint8_t bytes[32] = {};
    bool has_value = false;
    ~ScopedZeroizeBytes32() { secure_zero(bytes, sizeof(bytes)); }
    ScopedZeroizeBytes32() = default;
    ScopedZeroizeBytes32(const ScopedZeroizeBytes32&) = delete;
    ScopedZeroizeBytes32& operator=(const ScopedZeroizeBytes32&) = delete;
};

bool parse_hex32_strict(const std::string& raw, uint8_t out[32]) noexcept {
    const std::string s = trim_copy(raw);
    if (s.rfind("raw:", 0) == 0 || s.size() != 64u) {
        return false;
    }
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32u; ++i) {
        const int hi = nib(s[2 * i]);
        const int lo = nib(s[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

bool is_all_zero_hash(const uint8_t* h) noexcept {
    if (!h) return true;
    uint8_t acc = 0;
    for (size_t i = 0; i < 32u; ++i) {
        acc |= h[i];
    }
    return acc == 0;
}

bool parse_nonneg_int(const std::string& s, int& out) noexcept {
    if (s.empty()) return false;
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || v < 0 || v > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_u32_strict(const std::string& s, uint32_t& out) noexcept {
    if (s.empty() || s[0] == '-') return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_positive_double(const std::string& s, double& out) noexcept {
    if (s.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(v) || v <= 0.0) {
        return false;
    }
    out = v;
    return true;
}

// Decode a non-zero positive finite IEEE-754 binary16 value (0x0001..=0x7BFF) to float32.
// Rejects +0.0 (0x0000), -0.0 / negative values (bit 15 set), +Inf (0x7C00), and NaNs.
bool decode_positive_finite_f16(uint16_t bits, float& out_f32) noexcept {
    out_f32 = 0.0f;
    if (bits == 0u || (bits & 0x8000u) != 0u) {
        return false;
    }
    const uint32_t exp = (static_cast<uint32_t>(bits) >> 10u) & 0x1Fu;
    if (exp == 0x1Fu) {
        return false;
    }
    const uint32_t frac = static_cast<uint32_t>(bits) & 0x03FFu;
    float v = 0.0f;
    if (exp == 0u) {
        v = std::ldexp(static_cast<float>(frac), -24);
    } else {
        const uint32_t f32_bits = ((exp + 112u) << 23u) | (frac << 13u);
        std::memcpy(&v, &f32_bits, sizeof(float));
    }
    if (!(v > 0.0f) || !std::isfinite(v)) {
        return false;
    }
    out_f32 = v;
    return true;
}

// Parse & validate ExpertLayerSpec::flags:
// - [3:0]   act_type (0=SwiGLU, 1=GeGLU, 2=ReGLU, 3=SiLU_NoGate)
// - [15:4]  reserved (MUST be 0)
// - [31:16] clamp_f16 (0 = unclamped; 0x0001..=0x7BFF = positive finite binary16 limit, SwiGLU only)
bool parse_layer_spec_flags(
    uint32_t flags,
    uint32_t& out_act_type,
    uint16_t& out_clamp_f16,
    float& out_clamp_limit) noexcept {
    out_act_type = 0u;
    out_clamp_f16 = 0u;
    out_clamp_limit = 0.0f;

    if ((flags & ACRD_EXPERT_RESERVED_FLAGS_MASK) != 0u) {
        return false;
    }
    const uint32_t act_type = flags & ACRD_EXPERT_ACT_MASK;
    if (act_type > ACRD_EXPERT_ACT_SILU_NO_GATE) {
        return false;
    }
    const uint16_t clamp_f16 =
        static_cast<uint16_t>((flags & ACRD_EXPERT_CLAMP_F16_MASK) >> ACRD_EXPERT_CLAMP_F16_SHIFT);
    float clamp_limit = 0.0f;
    if (clamp_f16 != 0u) {
        if (act_type != ACRD_EXPERT_ACT_SWIGLU) {
            return false;
        }
        if (!decode_positive_finite_f16(clamp_f16, clamp_limit)) {
            return false;
        }
    }
    out_act_type = act_type;
    out_clamp_f16 = clamp_f16;
    out_clamp_limit = clamp_limit;
    return true;
}

std::string normalize_backend_name(const std::string& raw) {
    const std::string l = to_lower_copy(raw);
    if (l.empty() || l == "cpu") return "cpu";
    if (l == "auto") return "auto";
    if (l == "cuda") return "cuda";
    if (l == "vulkan" || l == "vk") return "vulkan";
    if (l == "metal") return "metal";
    if (l == "opencl" || l == "cl") return "opencl";
    if (l == "hexagon" || l == "htp") return "hexagon";
    if (l == "hip" || l == "rocm") return "hip";
    throw std::runtime_error(
        "unsupported --backend '" + raw +
        "' (supported: cpu, cuda, vulkan, metal, opencl, hexagon, hip, auto)");
}

std::string reg_name_to_backend(const char* reg_name) {
    if (!reg_name) return "";
    const std::string l = to_lower_copy(reg_name);
    if (l.find("cuda") != std::string::npos) return "cuda";
    if (l.find("vulkan") != std::string::npos) return "vulkan";
    if (l.find("metal") != std::string::npos || l == "mtl" || l.rfind("mtl", 0) == 0) return "metal";
    if (l.find("hip") != std::string::npos || l.find("rocm") != std::string::npos) return "hip";
    if (l.find("opencl") != std::string::npos) return "opencl";
    if (l == "htp" || l.find("hexagon") != std::string::npos) return "hexagon";
    if (l.find("sycl") != std::string::npos) return "sycl";
    if (l.find("cpu") != std::string::npos) return "cpu";
    return l;
}

#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
uint64_t query_ios_safe_available_memory_bytes() noexcept {
    uint64_t phys = 0;
    size_t len = sizeof(phys);
    if (sysctlbyname("hw.memsize", &phys, &len, nullptr, 0) != 0 || len != sizeof(phys)) {
        phys = 0;
    }
    const uint64_t proc_avail = static_cast<uint64_t>(os_proc_available_memory());
    if (phys > 0) {
        return accord_llama_wrapper::clamp_ios_available_memory_bytes(phys, proc_avail);
    }
    return proc_avail;
}
#endif

uint64_t query_available_system_ram_bytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPhys > 0) {
        return static_cast<uint64_t>(ms.ullAvailPhys);
    }
    return 0;
#elif defined(__APPLE__)
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    return query_ios_safe_available_memory_bytes();
#else
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 && memsize > 0) {
        return memsize;
    }
    return 0;
#endif
#else
    std::ifstream f("/proc/meminfo");
    std::string line;
    uint64_t mem_avail_kb = 0;
    uint64_t mem_total_kb = 0;
    while (std::getline(f, line)) {
        unsigned long long v = 0;
        if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &v) == 1) {
            mem_avail_kb = static_cast<uint64_t>(v);
        } else if (std::sscanf(line.c_str(), "MemTotal: %llu kB", &v) == 1) {
            mem_total_kb = static_cast<uint64_t>(v);
        }
    }
    if (mem_avail_kb > 0) return mem_avail_kb * 1024ull;
    if (mem_total_kb > 0) return mem_total_kb * 1024ull;
    return 0;
#endif
}

uint64_t compute_hexagon_auto_budget_bytes(uint64_t dev_base, uint64_t mem_avail) noexcept {
    // ggml-hexagon reports opt_mbuf_total (0 by default = unconstrained UMA).
    // When explicitly capped via GGML_HEXAGON_MBUF (dev_base > 0), reserve 512 MiB
    // for HTP compute scratch buffers. Otherwise size from UMA MemAvailable with
    // lmkd-safe headroom (min(avail - 2 GiB, 60% of avail)), falling back to 2 GiB.
    if (dev_base > 0ull) {
        if (dev_base > 512ull * kMiB + kMinAutoBudgetBytes) {
            return dev_base - 512ull * kMiB;
        }
        return std::max<uint64_t>(kMinAutoBudgetBytes, (dev_base / 4ull) * 3ull + ((dev_base % 4ull) * 3ull) / 4ull);
    }
    if (mem_avail > 0ull) {
        const uint64_t by_margin = (mem_avail > 2ull * kGiB + kMinAutoBudgetBytes)
            ? (mem_avail - 2ull * kGiB)
            : kMinAutoBudgetBytes;
        const uint64_t pct60 = (mem_avail / 100ull) * 60ull + ((mem_avail % 100ull) * 60ull) / 100ull;
        const uint64_t by_ratio = std::max<uint64_t>(kMinAutoBudgetBytes, pct60);
        return std::min(by_margin, by_ratio);
    }
    return 2ull * kGiB;
}

bool should_use_async_tensor_xfer(bool backend_supports_async, const std::string& backend_name) noexcept {
    // Metal's async tensor set/get allocates a new MTLBuffer + blit CommandBuffer per tensor
    // instead of taking the UMA shared-memory memcpy fast path in sync ggml_backend_tensor_set/get.
    // Every handle_eval() synchronizes before returning, so sync transfers are race-free on Metal.
    return backend_supports_async && (backend_name != "metal");
}

uint32_t bucket_k_slot(uint32_t k_used, uint32_t max_cap) noexcept {
    if (k_used == 0u) return 1u;
    uint32_t b = k_used;
    if (k_used <= 1u) {
        b = 1u;
    } else if (k_used <= 2u) {
        b = 2u;
    } else if (k_used <= 4u) {
        b = 4u;
    } else if (k_used <= 8u) {
        b = 8u;
    } else if (k_used <= 16u) {
        b = 16u;
    }
    return std::min<uint32_t>(b, std::max<uint32_t>(k_used, max_cap));
}

bool should_use_grouped_layout(
    uint32_t n_used_tok,
    uint32_t max_k,
    uint32_t n_pairs,
    bool can_fused_reduce) noexcept {
    if (n_used_tok == 0u || max_k == 0u || n_pairs == 0u) return false;
    if (n_used_tok == 1u) return true;
    const uint64_t grid = static_cast<uint64_t>(max_k) * static_cast<uint64_t>(n_used_tok);
    const uint64_t pairs = static_cast<uint64_t>(n_pairs);
    // General threshold: <= 1.25x padding (skipped `-1` slots do zero matmul work).
    if (grid * 4ull <= pairs * 5ull) {
        return true;
    }
    // Small-batch GPU decode/verification with fused GPU reduce (max_k <= 8 matches Metal's
    // MOE_REDUCE fusion limit): allow up to 1.50x padding to preserve fused reduce and avoid
    // k-fold H2D/D2H duplication and CPU reduction.
    if (can_fused_reduce && n_used_tok <= 8u && max_k <= 8u && grid * 2ull <= pairs * 3ull) {
        return true;
    }
    return false;
}

#if defined(__ANDROID__) && defined(LLAMA_ACCORD_HAS_OPENCL)
void ensure_android_opencl_cache_dir_env() noexcept {
    try {
        const char* cur = std::getenv("GGML_OPENCL_KERNEL_CACHE_DIR");
        std::string cache_dir;
        if (cur && *cur) {
            cache_dir = cur;
        } else {
            std::string base;
            if (const char* ah = std::getenv("ACCORD_HOME"); ah && *ah) {
                base = ah;
            } else if (const char* home = std::getenv("HOME"); home && *home && std::strcmp(home, "/") != 0) {
                base = std::string(home) + "/.local/share/accord";
            } else {
                base = "/data/local/tmp/accord";
            }
            cache_dir = base + "/cl-cache";
            setenv("GGML_OPENCL_KERNEL_CACHE_DIR", cache_dir.c_str(), 0);
        }
        std::error_code ec;
        std::filesystem::create_directories(cache_dir, ec);
    } catch (...) {
    }
}
#endif

uint64_t query_process_rss_bytes() noexcept {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<uint64_t>(pmc.WorkingSetSize);
    }
#elif defined(__APPLE__)
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<uint64_t>(info.phys_footprint);
    }
#else
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str(), "VmRSS: %llu kB", &kb) == 1) {
            return static_cast<uint64_t>(kb) * 1024ull;
        }
    }
#endif
    return 0;
}

std::filesystem::path query_temp_root_dir() {
#if defined(_WIN32)
    wchar_t tmp_dir[MAX_PATH] = {};
    const DWORD n = GetTempPathW(MAX_PATH, tmp_dir);
    if (n > 0 && n < MAX_PATH) {
        return std::filesystem::path(tmp_dir);
    }
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::temp_directory_path(ec);
    if (!ec && !p.empty()) return p;
    return std::filesystem::path(".");
#else
    const char* tmp_env = std::getenv("TMPDIR");
#if defined(__ANDROID__)
    std::string d = (tmp_env && *tmp_env) ? std::string(tmp_env) : std::string("/data/local/tmp");
#else
    std::string d = (tmp_env && *tmp_env) ? std::string(tmp_env) : std::string("/tmp");
#endif
    while (d.size() > 1u && d.back() == '/') {
        d.pop_back();
    }
    return std::filesystem::path(d);
#endif
}

// Single-pass SIMD weighted reduction helpers (WORK-05):
// - `reduce_weighted_overwrite_f32`: reduces k expert rows into `dst` without requiring a prior
//   zero-fill, processing up to 4 experts per pass in SIMD registers to cut `dst` traffic by k/4.
// - `reduce_weighted_accum_row_f32`: vectorized `dst[d] += w * src[d]` for flat fallback paths.
void reduce_weighted_accum_row_f32(
    float* __restrict dst,
    const float* __restrict src,
    float w,
    uint32_t n_embd) noexcept {
    uint32_t d = 0u;
#if defined(ACCORD_EP_HAS_SSE2)
    const __m128 vw = _mm_set1_ps(w);
    for (; d + 16u <= n_embd; d += 16u) {
        __m128 a0 = _mm_loadu_ps(dst + d);
        __m128 a1 = _mm_loadu_ps(dst + d + 4u);
        __m128 a2 = _mm_loadu_ps(dst + d + 8u);
        __m128 a3 = _mm_loadu_ps(dst + d + 12u);
        a0 = _mm_add_ps(a0, _mm_mul_ps(vw, _mm_loadu_ps(src + d)));
        a1 = _mm_add_ps(a1, _mm_mul_ps(vw, _mm_loadu_ps(src + d + 4u)));
        a2 = _mm_add_ps(a2, _mm_mul_ps(vw, _mm_loadu_ps(src + d + 8u)));
        a3 = _mm_add_ps(a3, _mm_mul_ps(vw, _mm_loadu_ps(src + d + 12u)));
        _mm_storeu_ps(dst + d, a0);
        _mm_storeu_ps(dst + d + 4u, a1);
        _mm_storeu_ps(dst + d + 8u, a2);
        _mm_storeu_ps(dst + d + 12u, a3);
    }
    for (; d + 4u <= n_embd; d += 4u) {
        __m128 a0 = _mm_loadu_ps(dst + d);
        a0 = _mm_add_ps(a0, _mm_mul_ps(vw, _mm_loadu_ps(src + d)));
        _mm_storeu_ps(dst + d, a0);
    }
#elif defined(ACCORD_EP_HAS_NEON)
    const float32x4_t vw = vdupq_n_f32(w);
    for (; d + 16u <= n_embd; d += 16u) {
        vst1q_f32(dst + d, vmlaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
        vst1q_f32(dst + d + 4u, vmlaq_f32(vld1q_f32(dst + d + 4u), vld1q_f32(src + d + 4u), vw));
        vst1q_f32(dst + d + 8u, vmlaq_f32(vld1q_f32(dst + d + 8u), vld1q_f32(src + d + 8u), vw));
        vst1q_f32(dst + d + 12u, vmlaq_f32(vld1q_f32(dst + d + 12u), vld1q_f32(src + d + 12u), vw));
    }
    for (; d + 4u <= n_embd; d += 4u) {
        vst1q_f32(dst + d, vmlaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
    }
#endif
    for (; d < n_embd; ++d) {
        dst[d] += w * src[d];
    }
}

void reduce_weighted_overwrite_f32(
    float* __restrict dst,
    const float* y_tok_base,
    const float* __restrict ws,
    uint32_t k,
    uint32_t n_embd) noexcept {
    if (k == 0u) {
        std::memset(dst, 0, static_cast<size_t>(n_embd) * sizeof(float));
        return;
    }
    const size_t stride = static_cast<size_t>(n_embd);
    const uint32_t first_m = std::min<uint32_t>(k, 4u);

    if (first_m == 1u) {
        const float* __restrict s0 = y_tok_base;
        const float w0 = ws[0];
        uint32_t d = 0u;
#if defined(ACCORD_EP_HAS_SSE2)
        const __m128 vw0 = _mm_set1_ps(w0);
        for (; d + 16u <= n_embd; d += 16u) {
            _mm_storeu_ps(dst + d, _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d)));
            _mm_storeu_ps(dst + d + 4u, _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d + 4u)));
            _mm_storeu_ps(dst + d + 8u, _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d + 8u)));
            _mm_storeu_ps(dst + d + 12u, _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d + 12u)));
        }
        for (; d + 4u <= n_embd; d += 4u) {
            _mm_storeu_ps(dst + d, _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d)));
        }
#elif defined(ACCORD_EP_HAS_NEON)
        const float32x4_t vw0 = vdupq_n_f32(w0);
        for (; d + 16u <= n_embd; d += 16u) {
            vst1q_f32(dst + d, vmulq_f32(vld1q_f32(s0 + d), vw0));
            vst1q_f32(dst + d + 4u, vmulq_f32(vld1q_f32(s0 + d + 4u), vw0));
            vst1q_f32(dst + d + 8u, vmulq_f32(vld1q_f32(s0 + d + 8u), vw0));
            vst1q_f32(dst + d + 12u, vmulq_f32(vld1q_f32(s0 + d + 12u), vw0));
        }
        for (; d + 4u <= n_embd; d += 4u) {
            vst1q_f32(dst + d, vmulq_f32(vld1q_f32(s0 + d), vw0));
        }
#endif
        for (; d < n_embd; ++d) {
            dst[d] = w0 * s0[d];
        }
    } else if (first_m == 2u) {
        const float* __restrict s0 = y_tok_base;
        const float* __restrict s1 = y_tok_base + stride;
        const float w0 = ws[0];
        const float w1 = ws[1];
        uint32_t d = 0u;
#if defined(ACCORD_EP_HAS_SSE2)
        const __m128 vw0 = _mm_set1_ps(w0);
        const __m128 vw1 = _mm_set1_ps(w1);
        for (; d + 8u <= n_embd; d += 8u) {
            __m128 a0 = _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d));
            __m128 a1 = _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d + 4u));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d)));
            a1 = _mm_add_ps(a1, _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d + 4u)));
            _mm_storeu_ps(dst + d, a0);
            _mm_storeu_ps(dst + d + 4u, a1);
        }
        for (; d + 4u <= n_embd; d += 4u) {
            __m128 a0 = _mm_add_ps(
                _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d)),
                _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d)));
            _mm_storeu_ps(dst + d, a0);
        }
#elif defined(ACCORD_EP_HAS_NEON)
        const float32x4_t vw0 = vdupq_n_f32(w0);
        const float32x4_t vw1 = vdupq_n_f32(w1);
        for (; d + 4u <= n_embd; d += 4u) {
            float32x4_t a0 = vmulq_f32(vld1q_f32(s0 + d), vw0);
            a0 = vmlaq_f32(a0, vld1q_f32(s1 + d), vw1);
            vst1q_f32(dst + d, a0);
        }
#endif
        for (; d < n_embd; ++d) {
            dst[d] = w0 * s0[d] + w1 * s1[d];
        }
    } else if (first_m == 3u) {
        const float* __restrict s0 = y_tok_base;
        const float* __restrict s1 = y_tok_base + stride;
        const float* __restrict s2 = y_tok_base + 2u * stride;
        const float w0 = ws[0];
        const float w1 = ws[1];
        const float w2 = ws[2];
        uint32_t d = 0u;
#if defined(ACCORD_EP_HAS_SSE2)
        const __m128 vw0 = _mm_set1_ps(w0);
        const __m128 vw1 = _mm_set1_ps(w1);
        const __m128 vw2 = _mm_set1_ps(w2);
        for (; d + 4u <= n_embd; d += 4u) {
            __m128 a0 = _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw2, _mm_loadu_ps(s2 + d)));
            _mm_storeu_ps(dst + d, a0);
        }
#elif defined(ACCORD_EP_HAS_NEON)
        const float32x4_t vw0 = vdupq_n_f32(w0);
        const float32x4_t vw1 = vdupq_n_f32(w1);
        const float32x4_t vw2 = vdupq_n_f32(w2);
        for (; d + 4u <= n_embd; d += 4u) {
            float32x4_t a0 = vmulq_f32(vld1q_f32(s0 + d), vw0);
            a0 = vmlaq_f32(a0, vld1q_f32(s1 + d), vw1);
            a0 = vmlaq_f32(a0, vld1q_f32(s2 + d), vw2);
            vst1q_f32(dst + d, a0);
        }
#endif
        for (; d < n_embd; ++d) {
            dst[d] = w0 * s0[d] + w1 * s1[d] + w2 * s2[d];
        }
    } else {
        const float* __restrict s0 = y_tok_base;
        const float* __restrict s1 = y_tok_base + stride;
        const float* __restrict s2 = y_tok_base + 2u * stride;
        const float* __restrict s3 = y_tok_base + 3u * stride;
        const float w0 = ws[0];
        const float w1 = ws[1];
        const float w2 = ws[2];
        const float w3 = ws[3];
        uint32_t d = 0u;
#if defined(ACCORD_EP_HAS_SSE2)
        const __m128 vw0 = _mm_set1_ps(w0);
        const __m128 vw1 = _mm_set1_ps(w1);
        const __m128 vw2 = _mm_set1_ps(w2);
        const __m128 vw3 = _mm_set1_ps(w3);
        for (; d + 8u <= n_embd; d += 8u) {
            __m128 a0 = _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d));
            __m128 a1 = _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d + 4u));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d)));
            a1 = _mm_add_ps(a1, _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d + 4u)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw2, _mm_loadu_ps(s2 + d)));
            a1 = _mm_add_ps(a1, _mm_mul_ps(vw2, _mm_loadu_ps(s2 + d + 4u)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw3, _mm_loadu_ps(s3 + d)));
            a1 = _mm_add_ps(a1, _mm_mul_ps(vw3, _mm_loadu_ps(s3 + d + 4u)));
            _mm_storeu_ps(dst + d, a0);
            _mm_storeu_ps(dst + d + 4u, a1);
        }
        for (; d + 4u <= n_embd; d += 4u) {
            __m128 a0 = _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw2, _mm_loadu_ps(s2 + d)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw3, _mm_loadu_ps(s3 + d)));
            _mm_storeu_ps(dst + d, a0);
        }
#elif defined(ACCORD_EP_HAS_NEON)
        const float32x4_t vw0 = vdupq_n_f32(w0);
        const float32x4_t vw1 = vdupq_n_f32(w1);
        const float32x4_t vw2 = vdupq_n_f32(w2);
        const float32x4_t vw3 = vdupq_n_f32(w3);
        for (; d + 4u <= n_embd; d += 4u) {
            float32x4_t a0 = vmulq_f32(vld1q_f32(s0 + d), vw0);
            a0 = vmlaq_f32(a0, vld1q_f32(s1 + d), vw1);
            a0 = vmlaq_f32(a0, vld1q_f32(s2 + d), vw2);
            a0 = vmlaq_f32(a0, vld1q_f32(s3 + d), vw3);
            vst1q_f32(dst + d, a0);
        }
#endif
        for (; d < n_embd; ++d) {
            dst[d] = w0 * s0[d] + w1 * s1[d] + w2 * s2[d] + w3 * s3[d];
        }
    }

    uint32_t s = first_m;
    for (; s + 4u <= k; s += 4u) {
        const float* __restrict s0 = y_tok_base + static_cast<size_t>(s) * stride;
        const float* __restrict s1 = y_tok_base + static_cast<size_t>(s + 1u) * stride;
        const float* __restrict s2 = y_tok_base + static_cast<size_t>(s + 2u) * stride;
        const float* __restrict s3 = y_tok_base + static_cast<size_t>(s + 3u) * stride;
        const float w0 = ws[s];
        const float w1 = ws[s + 1u];
        const float w2 = ws[s + 2u];
        const float w3 = ws[s + 3u];
        uint32_t d = 0u;
#if defined(ACCORD_EP_HAS_SSE2)
        const __m128 vw0 = _mm_set1_ps(w0);
        const __m128 vw1 = _mm_set1_ps(w1);
        const __m128 vw2 = _mm_set1_ps(w2);
        const __m128 vw3 = _mm_set1_ps(w3);
        for (; d + 8u <= n_embd; d += 8u) {
            __m128 a0 = _mm_loadu_ps(dst + d);
            __m128 a1 = _mm_loadu_ps(dst + d + 4u);
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d)));
            a1 = _mm_add_ps(a1, _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d + 4u)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d)));
            a1 = _mm_add_ps(a1, _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d + 4u)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw2, _mm_loadu_ps(s2 + d)));
            a1 = _mm_add_ps(a1, _mm_mul_ps(vw2, _mm_loadu_ps(s2 + d + 4u)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw3, _mm_loadu_ps(s3 + d)));
            a1 = _mm_add_ps(a1, _mm_mul_ps(vw3, _mm_loadu_ps(s3 + d + 4u)));
            _mm_storeu_ps(dst + d, a0);
            _mm_storeu_ps(dst + d + 4u, a1);
        }
        for (; d + 4u <= n_embd; d += 4u) {
            __m128 a0 = _mm_loadu_ps(dst + d);
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw0, _mm_loadu_ps(s0 + d)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw1, _mm_loadu_ps(s1 + d)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw2, _mm_loadu_ps(s2 + d)));
            a0 = _mm_add_ps(a0, _mm_mul_ps(vw3, _mm_loadu_ps(s3 + d)));
            _mm_storeu_ps(dst + d, a0);
        }
#elif defined(ACCORD_EP_HAS_NEON)
        const float32x4_t vw0 = vdupq_n_f32(w0);
        const float32x4_t vw1 = vdupq_n_f32(w1);
        const float32x4_t vw2 = vdupq_n_f32(w2);
        const float32x4_t vw3 = vdupq_n_f32(w3);
        for (; d + 4u <= n_embd; d += 4u) {
            float32x4_t a0 = vld1q_f32(dst + d);
            a0 = vmlaq_f32(a0, vld1q_f32(s0 + d), vw0);
            a0 = vmlaq_f32(a0, vld1q_f32(s1 + d), vw1);
            a0 = vmlaq_f32(a0, vld1q_f32(s2 + d), vw2);
            a0 = vmlaq_f32(a0, vld1q_f32(s3 + d), vw3);
            vst1q_f32(dst + d, a0);
        }
#endif
        for (; d < n_embd; ++d) {
            dst[d] += w0 * s0[d] + w1 * s1[d] + w2 * s2[d] + w3 * s3[d];
        }
    }
    for (; s < k; ++s) {
        if (ws[s] != 0.0f) {
            reduce_weighted_accum_row_f32(dst, y_tok_base + static_cast<size_t>(s) * stride, ws[s], n_embd);
        }
    }
}

int query_physical_cpu_cores() noexcept {
#if defined(_WIN32)
    DWORD len = 0u;
    (void) GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0u) {
        try {
            std::vector<uint8_t> buf(len);
            if (GetLogicalProcessorInformationEx(
                    RelationProcessorCore,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                    &len)) {
                int cores = 0;
                DWORD off = 0u;
                while (off + sizeof(DWORD) * 2u <= len) {
                    const auto* info =
                        reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                    if (info->Size == 0u || info->Size > len - off) break;
                    if (info->Relationship == RelationProcessorCore) {
                        ++cores;
                    }
                    off += info->Size;
                }
                if (cores > 0) {
                    return cores;
                }
            }
        } catch (...) {
        }
    }
    return 0;
#elif defined(__APPLE__)
    int phys = 0;
    size_t sz = sizeof(phys);
    if (sysctlbyname("hw.physicalcpu", &phys, &sz, nullptr, 0) == 0 && phys > 0) {
        return phys;
    }
    return 0;
#else
    try {
        const unsigned hc = std::thread::hardware_concurrency();
        const unsigned max_scan = (hc > 0u && hc <= 1024u) ? hc : 128u;
        std::vector<std::pair<int, int>> uniq;
        uniq.reserve(max_scan);
        for (unsigned i = 0u; i < max_scan; ++i) {
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/";
            std::ifstream f_core(base + "core_id");
            int core_id = -1;
            if (!(f_core >> core_id)) continue;
            int pkg_id = 0;
            std::ifstream f_pkg(base + "physical_package_id");
            if (!(f_pkg >> pkg_id)) pkg_id = 0;
            uniq.emplace_back(pkg_id, core_id);
        }
        if (!uniq.empty()) {
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            return static_cast<int>(uniq.size());
        }
    } catch (...) {
    }
    return 0;
#endif
}

int default_cpu_threads() noexcept {
    const int phys = query_physical_cpu_cores();
    if (phys > 0) {
        return std::min<int>(phys, GGML_MAX_N_THREADS);
    }
    const unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0u) return 4;
    if (hc <= 2u) return static_cast<int>(hc);
#if defined(__aarch64__) || defined(__arm__)
    // Non-SMT ARM CPUs should not be halved when topology sysfs is unavailable.
    return static_cast<int>(std::min<unsigned>(hc, static_cast<unsigned>(GGML_MAX_N_THREADS)));
#else
    return static_cast<int>(std::min<unsigned>(hc / 2u, static_cast<unsigned>(GGML_MAX_N_THREADS)));
#endif
}

void print_expert_usage() {
    std::fputs(
        "Usage:\n"
        "  accord-engine-llamacpp --accord-expert-worker [options]\n\n"
        "Options:\n"
        "  --listen <host:port>            TCP listen address (default: 0.0.0.0:30552)\n"
        "  --backend <name>                cpu|cuda|vulkan|metal|opencl|hexagon|hip|auto (default: cpu)\n"
        "  --gpu <index>                   GPU device index for non-CPU backend (default: 0)\n"
        "  --device <name|index>           GPU device name or index for non-CPU backend\n"
        "  --threads <N>                   CPU threadpool worker count (default: auto physical cores)\n"
        "  --poll <0..100>                 CPU threadpool spin-poll level (default: 50)\n"
        "  --max-ram-gib <F>               Soft memory budget in GiB for expert arena\n"
        "  --hexagon-sessions <auto|N>     Hexagon virtual sessions 1..4 or auto (default: auto; env: ACCORD_HEXAGON_SESSIONS)\n"
        "  --cache-dir <dir>               Optional local SSD cache directory (default: disabled)\n"
        "  --cache-max-gib <F>             Max disk cache size in GiB when --cache-dir is set (default: unlimited)\n"
        "  --mmap-slabs                    Use read-only file-backed mmap slabs (buffer_from_host_ptr; default: off)\n"
        "  --no-mmap-slabs                 Disable read-only file-backed mmap slabs (use anonymous slabs)\n"
        "  --mmap-slab-dir <dir>           Directory for --mmap-slabs backing files (implies --mmap-slabs)\n"
        "  --no-residency                  Set GGML_METAL_NO_RESIDENCY=1 before Metal backend initialization\n"
        "  --worker-id <id>                Responder peer ID (default: accord-expert-worker)\n"
        "  --peer-id <id>                  Alias for --worker-id\n"
        "  --allowed-initiator-id <id>     Restrict accepted initiator peer ID\n"
        "  --secret-file <path>            Path to 64-char hex shared secret file\n"
        "  --io-timeout-secs <N>           Per-connection socket I/O timeout (default: 300, max: 86400)\n"
        "  --selftest                      Run unit, grouped-GEMM, and TCP v4 loopback tests\n"
        "  --selftest-mmap-ladder          Run staged read-only mmap slab memory-ladder diagnostic probe\n"
        "  --selftest-perf                 Run up to 4-case microbenchmark (Decode-1T & Prefill-Batch)\n"
        "  --quant <type>                  Quant type for --selftest-perf (default: q4_k)\n"
        "  --embd <N>                      Embedding dim for --selftest-perf (default: 2048)\n"
        "  --ff <N>                        FFN dim for --selftest-perf (default: 1536)\n"
        "  --experts <N>                   Experts per layer for --selftest-perf (default: 32)\n"
        "  --layers <N>                    Layer slab count for --selftest-perf (default: 8)\n"
        "  --active-k <N>                  Active experts per token for --selftest-perf (default: 4)\n"
        "  --iters <N>                     Measured iterations for --selftest-perf (default: 32)\n"
        "  --help, -h                      Print this help message and exit 0\n",
        stderr);
    std::fflush(stderr);
}

// ---------------------------------------------------------------------------
// CLI options
// ---------------------------------------------------------------------------

struct ExpertWorkerCli {
    std::string listen_addr = "0.0.0.0:30552";
    std::string backend = "cpu";
    int gpu_index = 0;
    std::string device_name;
    int threads = 0;
    int cpu_poll = 50;
    bool has_max_ram_gib = false;
    double max_ram_gib = 0.0;
    int hexagon_sessions = 0; // 0 = auto, 1..4 = explicit virtual session count
    bool has_hexagon_sessions_cli = false;
    std::string cache_dir;
    bool has_cache_max_gib = false;
    double cache_max_gib = 0.0;
    bool mmap_slabs = false;
    std::string mmap_slab_dir;
    bool no_residency = false;
    std::string worker_id = "accord-expert-worker";
    std::string allowed_initiator_id;
    std::string secret_file;
    uint32_t io_timeout_secs = 300u;
    bool selftest = false;
    bool selftest_mmap_ladder = false;
    bool selftest_perf = false;
    std::string perf_quant = "q4_k";
    uint32_t perf_embd = 2048u;
    uint32_t perf_ff = 1536u;
    uint32_t perf_experts = 32u;
    uint32_t perf_layers = 8u;
    uint32_t perf_active_k = 4u;
    uint32_t perf_iters = 32u;
    bool show_help = false;
};

ExpertWorkerCli parse_cli(int argc, const char* const* argv) {
    ExpertWorkerCli cli;
    auto need_value = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc || argv[i + 1] == nullptr) {
            throw std::runtime_error(std::string("missing value for ") + flag);
        }
        return std::string(argv[++i]);
    };

    for (int i = 1; i < argc; ++i) {
        if (!argv[i]) continue;
        const std::string arg = argv[i];
        if (arg == "--accord-expert-worker" || arg == "accord-expert-worker") {
            continue;
        }
        if (arg == "--help" || arg == "-h") {
            cli.show_help = true;
            return cli;
        }
        if (arg == "--selftest") {
            cli.selftest = true;
            continue;
        }
        if (arg == "--selftest-mmap-ladder") {
            cli.selftest_mmap_ladder = true;
            continue;
        }
        if (arg == "--selftest-perf") {
            cli.selftest_perf = true;
            continue;
        }
        if (arg == "--quant") {
            cli.perf_quant = trim_copy(need_value(i, "--quant"));
            if (cli.perf_quant.empty()) {
                throw std::runtime_error("--quant must not be empty");
            }
            continue;
        }
        if (arg == "--embd") {
            const std::string v = need_value(i, "--embd");
            uint32_t n = 0;
            if (!parse_u32_strict(v, n) || n == 0 || n > kMaxNEmbd) {
                throw std::runtime_error("invalid --embd: " + v);
            }
            cli.perf_embd = n;
            continue;
        }
        if (arg == "--ff") {
            const std::string v = need_value(i, "--ff");
            uint32_t n = 0;
            if (!parse_u32_strict(v, n) || n == 0 || n > kMaxFfDim) {
                throw std::runtime_error("invalid --ff: " + v);
            }
            cli.perf_ff = n;
            continue;
        }
        if (arg == "--experts") {
            const std::string v = need_value(i, "--experts");
            uint32_t n = 0;
            if (!parse_u32_strict(v, n) || n == 0 || n > kMaxExperts) {
                throw std::runtime_error("invalid --experts: " + v);
            }
            cli.perf_experts = n;
            continue;
        }
        if (arg == "--layers") {
            const std::string v = need_value(i, "--layers");
            uint32_t n = 0;
            if (!parse_u32_strict(v, n) || n == 0 || n > kMaxLayers) {
                throw std::runtime_error("invalid --layers: " + v);
            }
            cli.perf_layers = n;
            continue;
        }
        if (arg == "--active-k") {
            const std::string v = need_value(i, "--active-k");
            uint32_t n = 0;
            if (!parse_u32_strict(v, n) || n == 0 || n > 64u) {
                throw std::runtime_error("invalid --active-k: " + v);
            }
            cli.perf_active_k = n;
            continue;
        }
        if (arg == "--iters") {
            const std::string v = need_value(i, "--iters");
            uint32_t n = 0;
            if (!parse_u32_strict(v, n) || n == 0 || n > 10000u) {
                throw std::runtime_error("invalid --iters: " + v);
            }
            cli.perf_iters = n;
            continue;
        }
        if (arg == "--mmap-slabs") {
            cli.mmap_slabs = true;
            continue;
        }
        if (arg == "--no-mmap-slabs") {
            cli.mmap_slabs = false;
            cli.mmap_slab_dir.clear();
            continue;
        }
        if (arg.rfind("--mmap-slabs=", 0) == 0) {
            bool b = false;
            const std::string val = arg.substr(13);
            if (!accord_llama_wrapper::parse_bool_strict(val, b)) {
                throw std::runtime_error("invalid --mmap-slabs value: " + val);
            }
            cli.mmap_slabs = b;
            if (!b) {
                cli.mmap_slab_dir.clear();
            }
            continue;
        }
        if (arg == "--mmap-slab-dir") {
            cli.mmap_slab_dir = trim_copy(need_value(i, "--mmap-slab-dir"));
            if (cli.mmap_slab_dir.empty()) {
                throw std::runtime_error("--mmap-slab-dir must not be empty");
            }
            cli.mmap_slabs = true;
            continue;
        }
        if (arg == "--no-residency") {
            cli.no_residency = true;
            continue;
        }
        if (arg == "--listen") {
            std::string addr = trim_copy(need_value(i, "--listen"));
            if (addr.rfind("tcp://", 0) == 0) {
                addr = addr.substr(6);
            }
            if (addr.empty()) {
                throw std::runtime_error("--listen must not be empty");
            }
            cli.listen_addr = std::move(addr);
            continue;
        }
        if (arg == "--backend") {
            cli.backend = normalize_backend_name(need_value(i, "--backend"));
            continue;
        }
        if (arg == "--gpu") {
            const std::string v = need_value(i, "--gpu");
            if (!parse_nonneg_int(v, cli.gpu_index)) {
                throw std::runtime_error("invalid --gpu index: " + v);
            }
            cli.device_name.clear();
            continue;
        }
        if (arg == "--device") {
            const std::string v = trim_copy(need_value(i, "--device"));
            if (v.empty()) {
                throw std::runtime_error("--device must not be empty");
            }
            int idx = 0;
            if (parse_nonneg_int(v, idx)) {
                cli.gpu_index = idx;
                cli.device_name.clear();
            } else {
                cli.device_name = v;
            }
            continue;
        }
        if (arg == "--threads") {
            const std::string v = need_value(i, "--threads");
            int t = 0;
            if (!parse_nonneg_int(v, t) || t < 1 || t > GGML_MAX_N_THREADS) {
                throw std::runtime_error("invalid --threads (expected 1.." +
                                         std::to_string(GGML_MAX_N_THREADS) + "): " + v);
            }
            cli.threads = t;
            continue;
        }
        if (arg == "--poll") {
            const std::string v = need_value(i, "--poll");
            int p = 50;
            if (!parse_nonneg_int(v, p) || p < 0 || p > 100) {
                throw std::runtime_error("invalid --poll (expected 0..100): " + v);
            }
            cli.cpu_poll = p;
            continue;
        }
        if (arg == "--max-ram-gib") {
            const std::string v = need_value(i, "--max-ram-gib");
            double g = 0.0;
            if (!parse_positive_double(v, g)) {
                throw std::runtime_error("invalid --max-ram-gib (expected > 0): " + v);
            }
            cli.has_max_ram_gib = true;
            cli.max_ram_gib = g;
            continue;
        }
        if (arg == "--hexagon-sessions" || arg.rfind("--hexagon-sessions=", 0) == 0) {
            const std::string v = (arg == "--hexagon-sessions")
                ? need_value(i, "--hexagon-sessions")
                : arg.substr(19);
            int parsed = 0;
            if (!accord_llama_wrapper::parse_hexagon_sessions_spec(v, parsed)) {
                throw std::runtime_error("invalid --hexagon-sessions (expected auto or 1..4): " + v);
            }
            cli.hexagon_sessions = parsed;
            cli.has_hexagon_sessions_cli = true;
            continue;
        }
        if (arg == "--cache-dir") {
            cli.cache_dir = trim_copy(need_value(i, "--cache-dir"));
            if (cli.cache_dir.empty()) {
                throw std::runtime_error("--cache-dir must not be empty");
            }
            continue;
        }
        if (arg == "--cache-max-gib") {
            const std::string v = need_value(i, "--cache-max-gib");
            double g = 0.0;
            if (!parse_positive_double(v, g)) {
                throw std::runtime_error("invalid --cache-max-gib (expected > 0): " + v);
            }
            cli.has_cache_max_gib = true;
            cli.cache_max_gib = g;
            continue;
        }
        if (arg == "--worker-id" || arg == "--peer-id") {
            const std::string v = trim_copy(need_value(i, arg.c_str()));
            if (v.empty()) {
                throw std::runtime_error(arg + " must not be empty");
            }
            cli.worker_id = v;
            continue;
        }
        if (arg == "--allowed-initiator-id") {
            cli.allowed_initiator_id = trim_copy(need_value(i, "--allowed-initiator-id"));
            continue;
        }
        if (arg == "--secret-file") {
            cli.secret_file = trim_copy(need_value(i, "--secret-file"));
            if (cli.secret_file.empty()) {
                throw std::runtime_error("--secret-file must not be empty");
            }
            continue;
        }
        if (arg == "--io-timeout-secs") {
            const std::string v = need_value(i, "--io-timeout-secs");
            uint32_t s = 0;
            if (!parse_u32_strict(v, s) || s > 86400u) {
                throw std::runtime_error("invalid --io-timeout-secs: " + v);
            }
            cli.io_timeout_secs = s;
            continue;
        }
        throw std::runtime_error("unknown --accord-expert-worker argument: " + arg);
    }
    if (!cli.has_hexagon_sessions_cli) {
        std::string env_hex_sess;
        if (ScopedEnvVar::read_env("ACCORD_HEXAGON_SESSIONS", env_hex_sess)) {
            const std::string trimmed = trim_copy(env_hex_sess);
            if (!trimmed.empty()) {
                int parsed = 0;
                if (!accord_llama_wrapper::parse_hexagon_sessions_spec(trimmed, parsed)) {
                    throw std::runtime_error("invalid ACCORD_HEXAGON_SESSIONS (expected auto or 1..4): " + trimmed);
                }
                cli.hexagon_sessions = parsed;
            }
        }
    }
    return cli;
}

// ---------------------------------------------------------------------------
// Backend & Expert Arena State
// ---------------------------------------------------------------------------

struct EvalTimingUs {
    double t_graph_build_us = 0.0;
    double t_pack_set_us = 0.0;
    double t_graph_compute_us = 0.0;
    double t_compute_async_us = 0.0;
    double t_compute_sync_us = 0.0;
    double t_get_tensor_us = 0.0;
    double t_reduce_us = 0.0;
    double t_total_us = 0.0;
};

struct LayerConfig {
    ggml_type gate_type = GGML_TYPE_F32;
    ggml_type up_type = GGML_TYPE_F32;
    ggml_type down_type = GGML_TYPE_F32;
    uint32_t act_type = ACRD_EXPERT_ACT_SWIGLU;
    uint32_t gate_bytes = 0;
    uint32_t up_bytes = 0;
    uint32_t down_bytes = 0;
    bool format_supported = true;
    uint16_t swiglu_clamp_f16 = 0u;
    float swiglu_clamp_limit = 0.0f;

    uint64_t payload_bytes_per_expert() const noexcept {
        return static_cast<uint64_t>(gate_bytes) +
               static_cast<uint64_t>(up_bytes) +
               static_cast<uint64_t>(down_bytes);
    }

    bool matches_spec(const LayerConfig& o) const noexcept {
        return format_supported == o.format_supported &&
               gate_type == o.gate_type &&
               up_type == o.up_type &&
               down_type == o.down_type &&
               act_type == o.act_type &&
               swiglu_clamp_f16 == o.swiglu_clamp_f16 &&
               gate_bytes == o.gate_bytes &&
               up_bytes == o.up_bytes &&
               down_bytes == o.down_bytes;
    }
};

struct LayerArena {
    uint32_t capacity = 0;
    uint64_t alloc_bytes = 0;
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor* gate_3d = nullptr;
    ggml_tensor* up_3d = nullptr;
    ggml_tensor* down_3d = nullptr;

    std::vector<int32_t> expert_to_slot;
    std::vector<int32_t> slot_to_expert;
    std::vector<uint8_t> slot_loaded;
    std::vector<int32_t> free_slots;
    uint32_t assigned_count = 0;
    uint32_t loaded_count = 0;
    uint64_t loaded_payload_bytes = 0;

    // Whole-slab staging buffers (used only while loading dirty OpenCL GGML_OPENCL_SOA_Q slabs,
    // and freed immediately once committed to device memory).
    bool slab_uploaded = false;
    bool slab_dirty = false;
    // Set once graph_compute has executed on Hexagon (in-place runtime DSP tiling prevents
    // raw slice-by-slice overwrites into the tiled buffer; rebuild/grow unpacks via get_tensor).
    bool slab_evaluated = false;
    std::vector<uint8_t> gate_stage;
    std::vector<uint8_t> up_stage;
    std::vector<uint8_t> down_stage;

    // Optional read-only file-backed mmap slab state (active only when --mmap-slabs is set).
    bool is_mmap_slab = false;
    bool mmap_finalized = false;
    MmapSlabLayout mmap_layout{};
    MmapLayerSlabFile mmap_file;
    ggml_backend_t owner_backend = nullptr;
    uint32_t session_idx = 0u;

    void free_staging() noexcept {
        std::vector<uint8_t>().swap(gate_stage);
        std::vector<uint8_t>().swap(up_stage);
        std::vector<uint8_t>().swap(down_stage);
    }

    LayerArena() = default;
    ~LayerArena() { release(); }
    LayerArena(const LayerArena&) = delete;
    LayerArena& operator=(const LayerArena&) = delete;

    LayerArena(LayerArena&& other) noexcept
        : capacity(other.capacity),
          alloc_bytes(other.alloc_bytes),
          ctx(other.ctx),
          buf(other.buf),
          gate_3d(other.gate_3d),
          up_3d(other.up_3d),
          down_3d(other.down_3d),
          expert_to_slot(std::move(other.expert_to_slot)),
          slot_to_expert(std::move(other.slot_to_expert)),
          slot_loaded(std::move(other.slot_loaded)),
          free_slots(std::move(other.free_slots)),
          assigned_count(other.assigned_count),
          loaded_count(other.loaded_count),
          loaded_payload_bytes(other.loaded_payload_bytes),
          slab_uploaded(other.slab_uploaded),
          slab_dirty(other.slab_dirty),
          slab_evaluated(other.slab_evaluated),
          gate_stage(std::move(other.gate_stage)),
          up_stage(std::move(other.up_stage)),
          down_stage(std::move(other.down_stage)),
          is_mmap_slab(other.is_mmap_slab),
          mmap_finalized(other.mmap_finalized),
          mmap_layout(other.mmap_layout),
          mmap_file(std::move(other.mmap_file)),
          owner_backend(other.owner_backend),
          session_idx(other.session_idx) {
        other.capacity = 0;
        other.alloc_bytes = 0;
        other.ctx = nullptr;
        other.buf = nullptr;
        other.gate_3d = nullptr;
        other.up_3d = nullptr;
        other.down_3d = nullptr;
        other.assigned_count = 0;
        other.loaded_count = 0;
        other.loaded_payload_bytes = 0;
        other.slab_uploaded = false;
        other.slab_dirty = false;
        other.slab_evaluated = false;
        other.is_mmap_slab = false;
        other.mmap_finalized = false;
        other.mmap_layout = MmapSlabLayout{};
        other.owner_backend = nullptr;
        other.session_idx = 0u;
    }

    LayerArena& operator=(LayerArena&& other) noexcept {
        if (this != &other) {
            release();
            capacity = other.capacity;
            alloc_bytes = other.alloc_bytes;
            ctx = other.ctx;
            buf = other.buf;
            gate_3d = other.gate_3d;
            up_3d = other.up_3d;
            down_3d = other.down_3d;
            expert_to_slot = std::move(other.expert_to_slot);
            slot_to_expert = std::move(other.slot_to_expert);
            slot_loaded = std::move(other.slot_loaded);
            free_slots = std::move(other.free_slots);
            assigned_count = other.assigned_count;
            loaded_count = other.loaded_count;
            loaded_payload_bytes = other.loaded_payload_bytes;
            slab_uploaded = other.slab_uploaded;
            slab_dirty = other.slab_dirty;
            slab_evaluated = other.slab_evaluated;
            gate_stage = std::move(other.gate_stage);
            up_stage = std::move(other.up_stage);
            down_stage = std::move(other.down_stage);
            is_mmap_slab = other.is_mmap_slab;
            mmap_finalized = other.mmap_finalized;
            mmap_layout = other.mmap_layout;
            mmap_file = std::move(other.mmap_file);
            owner_backend = other.owner_backend;
            session_idx = other.session_idx;
            other.capacity = 0;
            other.alloc_bytes = 0;
            other.ctx = nullptr;
            other.buf = nullptr;
            other.gate_3d = nullptr;
            other.up_3d = nullptr;
            other.down_3d = nullptr;
            other.assigned_count = 0;
            other.loaded_count = 0;
            other.loaded_payload_bytes = 0;
            other.slab_uploaded = false;
            other.slab_dirty = false;
            other.slab_evaluated = false;
            other.is_mmap_slab = false;
            other.mmap_finalized = false;
            other.mmap_layout = MmapSlabLayout{};
            other.owner_backend = nullptr;
            other.session_idx = 0u;
        }
        return *this;
    }

    void release() noexcept {
        free_staging();
        slab_uploaded = false;
        slab_dirty = false;
        slab_evaluated = false;
        if (buf != nullptr) {
            if (is_mmap_slab && owner_backend != nullptr) {
                ggml_backend_synchronize(owner_backend);
            }
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        mmap_file.close_and_unlink();
        mmap_layout = MmapSlabLayout{};
        is_mmap_slab = false;
        mmap_finalized = false;
        owner_backend = nullptr;
        session_idx = 0u;
        gate_3d = nullptr;
        up_3d = nullptr;
        down_3d = nullptr;
        capacity = 0;
        alloc_bytes = 0;
        expert_to_slot.clear();
        slot_to_expert.clear();
        slot_loaded.clear();
        free_slots.clear();
        assigned_count = 0;
        loaded_count = 0;
        loaded_payload_bytes = 0;
    }
};

struct EvalGraphKey {
    uint32_t n_embd = 0u;
    uint32_t ff_dim = 0u;
    uint32_t n_experts = 0u;
    uint32_t n_tok = 0u;
    uint32_t k_slot = 0u;
    uint32_t ids_stride = 0u;
    uint16_t gate_type = 0u;
    uint16_t up_type = 0u;
    uint16_t down_type = 0u;
    uint16_t clamp_f16 = 0u;
    uint8_t fused_reduce = 0u;
    uint8_t act_type = 0u;
    uint8_t has_up = 0u;
    uint8_t is_mmap_slab = 0u;

    bool operator==(const EvalGraphKey& o) const noexcept {
        return n_embd == o.n_embd &&
               ff_dim == o.ff_dim &&
               n_experts == o.n_experts &&
               n_tok == o.n_tok &&
               k_slot == o.k_slot &&
               ids_stride == o.ids_stride &&
               gate_type == o.gate_type &&
               up_type == o.up_type &&
               down_type == o.down_type &&
               clamp_f16 == o.clamp_f16 &&
               fused_reduce == o.fused_reduce &&
               act_type == o.act_type &&
               has_up == o.has_up &&
               is_mmap_slab == o.is_mmap_slab;
    }
};

struct EvalGraphKeyHash {
    size_t operator()(const EvalGraphKey& k) const noexcept {
        auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        };
        uint64_t h = 0x517cc1b727220a95ull;
        h = mix(h, (static_cast<uint64_t>(k.n_embd) << 32) | k.ff_dim);
        h = mix(h, (static_cast<uint64_t>(k.n_experts) << 32) | k.n_tok);
        h = mix(h, (static_cast<uint64_t>(k.k_slot) << 32) | k.ids_stride);
        const uint64_t packed0 =
            (static_cast<uint64_t>(k.gate_type) << 48) |
            (static_cast<uint64_t>(k.up_type) << 32) |
            (static_cast<uint64_t>(k.down_type) << 16) |
            static_cast<uint64_t>(k.clamp_f16);
        const uint64_t packed1 =
            (static_cast<uint64_t>(k.fused_reduce) << 24) |
            (static_cast<uint64_t>(k.act_type) << 16) |
            (static_cast<uint64_t>(k.has_up) << 8) |
            static_cast<uint64_t>(k.is_mmap_slab);
        h = mix(h, packed0);
        h = mix(h, packed1);
        return static_cast<size_t>(h);
    }
};

struct CachedEvalGraph {
    EvalGraphKey key{};
    ggml_tensor* gate_node = nullptr;
    ggml_tensor* up_node = nullptr;
    ggml_tensor* down_node = nullptr;
    const ggml_tensor* bound_gate_3d = nullptr;
    const ggml_tensor* bound_up_3d = nullptr;
    const ggml_tensor* bound_down_3d = nullptr;
    const void* bound_gate_data = nullptr;
    const void* bound_up_data = nullptr;
    const void* bound_down_data = nullptr;
    const void* bound_gate_buf = nullptr;
    const void* bound_up_buf = nullptr;
    const void* bound_down_buf = nullptr;
    const void* bound_gate_extra = nullptr;
    const void* bound_up_extra = nullptr;
    const void* bound_down_extra = nullptr;
    std::vector<uint8_t> mem;
    ggml_context* gctx = nullptr;
    ggml_cgraph* gf_alloc = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_tensor* x_in = nullptr;
    ggml_tensor* ids_backing = nullptr;
    ggml_tensor* ids_t = nullptr;
    ggml_tensor* weights_t = nullptr;
    ggml_tensor* y_out = nullptr;
    ggml_backend_sched_t own_sched = nullptr;

    bool matches_bound_weights(const LayerArena& la) const noexcept {
        return bound_gate_3d == la.gate_3d &&
               bound_up_3d == la.up_3d &&
               bound_down_3d == la.down_3d &&
               bound_gate_data == (la.gate_3d ? la.gate_3d->data : nullptr) &&
               bound_up_data == (la.up_3d ? la.up_3d->data : nullptr) &&
               bound_down_data == (la.down_3d ? la.down_3d->data : nullptr) &&
               bound_gate_buf == (la.gate_3d ? la.gate_3d->buffer : nullptr) &&
               bound_up_buf == (la.up_3d ? la.up_3d->buffer : nullptr) &&
               bound_down_buf == (la.down_3d ? la.down_3d->buffer : nullptr) &&
               bound_gate_extra == (la.gate_3d ? la.gate_3d->extra : nullptr) &&
               bound_up_extra == (la.up_3d ? la.up_3d->extra : nullptr) &&
               bound_down_extra == (la.down_3d ? la.down_3d->extra : nullptr);
    }

    void record_bound_weights(const LayerArena& la) noexcept {
        bound_gate_3d = la.gate_3d;
        bound_up_3d = la.up_3d;
        bound_down_3d = la.down_3d;
        bound_gate_data = la.gate_3d ? la.gate_3d->data : nullptr;
        bound_up_data = la.up_3d ? la.up_3d->data : nullptr;
        bound_down_data = la.down_3d ? la.down_3d->data : nullptr;
        bound_gate_buf = la.gate_3d ? la.gate_3d->buffer : nullptr;
        bound_up_buf = la.up_3d ? la.up_3d->buffer : nullptr;
        bound_down_buf = la.down_3d ? la.down_3d->buffer : nullptr;
        bound_gate_extra = la.gate_3d ? la.gate_3d->extra : nullptr;
        bound_up_extra = la.up_3d ? la.up_3d->extra : nullptr;
        bound_down_extra = la.down_3d ? la.down_3d->extra : nullptr;
    }

    CachedEvalGraph() = default;
    ~CachedEvalGraph() { release(); }
    CachedEvalGraph(const CachedEvalGraph&) = delete;
    CachedEvalGraph& operator=(const CachedEvalGraph&) = delete;

    CachedEvalGraph(CachedEvalGraph&& o) noexcept
        : key(o.key),
          gate_node(o.gate_node),
          up_node(o.up_node),
          down_node(o.down_node),
          bound_gate_3d(o.bound_gate_3d),
          bound_up_3d(o.bound_up_3d),
          bound_down_3d(o.bound_down_3d),
          bound_gate_data(o.bound_gate_data),
          bound_up_data(o.bound_up_data),
          bound_down_data(o.bound_down_data),
          bound_gate_buf(o.bound_gate_buf),
          bound_up_buf(o.bound_up_buf),
          bound_down_buf(o.bound_down_buf),
          bound_gate_extra(o.bound_gate_extra),
          bound_up_extra(o.bound_up_extra),
          bound_down_extra(o.bound_down_extra),
          mem(std::move(o.mem)),
          gctx(o.gctx),
          gf_alloc(o.gf_alloc),
          gf(o.gf),
          x_in(o.x_in),
          ids_backing(o.ids_backing),
          ids_t(o.ids_t),
          weights_t(o.weights_t),
          y_out(o.y_out),
          own_sched(o.own_sched) {
        o.clear_handles();
    }

    CachedEvalGraph& operator=(CachedEvalGraph&& o) noexcept {
        if (this != &o) {
            release();
            key = o.key;
            gate_node = o.gate_node;
            up_node = o.up_node;
            down_node = o.down_node;
            bound_gate_3d = o.bound_gate_3d;
            bound_up_3d = o.bound_up_3d;
            bound_down_3d = o.bound_down_3d;
            bound_gate_data = o.bound_gate_data;
            bound_up_data = o.bound_up_data;
            bound_down_data = o.bound_down_data;
            bound_gate_buf = o.bound_gate_buf;
            bound_up_buf = o.bound_up_buf;
            bound_down_buf = o.bound_down_buf;
            bound_gate_extra = o.bound_gate_extra;
            bound_up_extra = o.bound_up_extra;
            bound_down_extra = o.bound_down_extra;
            mem = std::move(o.mem);
            gctx = o.gctx;
            gf_alloc = o.gf_alloc;
            gf = o.gf;
            x_in = o.x_in;
            ids_backing = o.ids_backing;
            ids_t = o.ids_t;
            weights_t = o.weights_t;
            y_out = o.y_out;
            own_sched = o.own_sched;
            o.clear_handles();
        }
        return *this;
    }

    void clear_handles() noexcept {
        gate_node = nullptr;
        up_node = nullptr;
        down_node = nullptr;
        bound_gate_3d = nullptr;
        bound_up_3d = nullptr;
        bound_down_3d = nullptr;
        bound_gate_data = nullptr;
        bound_up_data = nullptr;
        bound_down_data = nullptr;
        bound_gate_buf = nullptr;
        bound_up_buf = nullptr;
        bound_down_buf = nullptr;
        bound_gate_extra = nullptr;
        bound_up_extra = nullptr;
        bound_down_extra = nullptr;
        gctx = nullptr;
        gf_alloc = nullptr;
        gf = nullptr;
        x_in = nullptr;
        ids_backing = nullptr;
        ids_t = nullptr;
        weights_t = nullptr;
        y_out = nullptr;
        own_sched = nullptr;
    }

    void release() noexcept {
        if (gctx != nullptr) {
            ggml_free(gctx);
            gctx = nullptr;
        }
        if (own_sched != nullptr) {
            ggml_backend_sched_free(own_sched);
            own_sched = nullptr;
        }
        clear_handles();
    }
};

struct SessionSlot {
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_backend_sched_t sched = nullptr;
    size_t sched_buf_size = 0u;
    ggml_backend_buffer_t sched_buf_ptr = nullptr;
    std::string dev_name;
    uint64_t assigned_bytes = 0ull;
    // Front is MRU, back is LRU; indexed by structural EvalGraphKey for O(1) lookup.
    std::list<CachedEvalGraph> graph_cache;
    std::unordered_map<EvalGraphKey, std::list<CachedEvalGraph>::iterator, EvalGraphKeyHash> graph_cache_index;

    SessionSlot() = default;
    ~SessionSlot() = default;
    SessionSlot(const SessionSlot&) = delete;
    SessionSlot& operator=(const SessionSlot&) = delete;
    SessionSlot(SessionSlot&&) = default;
    SessionSlot& operator=(SessionSlot&&) = default;

    void clear_graph_cache() noexcept {
        graph_cache_index.clear();
        graph_cache.clear();
    }
};

struct ExpertWorkerEngine {
    std::string backend_name = "cpu";
    std::string device_desc = "CPU";
    bool is_cpu = true;
    bool backend_supports_async = false;
    bool backend_supports_async_xfer = false;
    bool backend_supports_fused_reduce = false;
    bool backend_supports_swiglu_clamp_native = false;
    bool backend_supports_swiglu_clamp_fallback = false;
    int cpu_threads = 1;

    bool supports_swiglu_clamp() const noexcept {
        return backend_supports_swiglu_clamp_native || backend_supports_swiglu_clamp_fallback;
    }
    uint64_t max_ram_bytes = kMinAutoBudgetBytes;

    // Non-owning primary session aliases (owned by `sessions[0]`; cleared in `shutdown()`).
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_t sched_cpu_fallback = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_threadpool_t threadpool = nullptr;
    ggml_gallocr_t galloc = nullptr;
    std::vector<SessionSlot> sessions;

    using CpuSetThreadpoolFn = void (*)(ggml_backend_t, ggml_threadpool_t);
    using CpuThreadpoolFreeFn = void (*)(ggml_threadpool_t);
    CpuSetThreadpoolFn cpu_set_threadpool_fn = nullptr;
    CpuThreadpoolFreeFn cpu_threadpool_free_fn = nullptr;

    std::vector<uint32_t> supported_formats;
    std::array<bool, GGML_TYPE_COUNT> supported_format_mask{};

    // Plan & per-layer 3D slab state
    bool has_plan = false;
    uint64_t plan_epoch = 0;
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
    uint32_t n_embd = 0;
    uint32_t ff_dim = 0;
    bool has_model_hash = false;
    uint8_t model_hash[32] = {};
    std::vector<LayerConfig> layer_cfgs;
    std::vector<LayerArena> layers;
    uint32_t total_assigned = 0;
    uint64_t planned_bytes = 0;
    uint32_t total_loaded = 0;
    uint64_t loaded_bytes = 0;

    // Reusable hot-path eval & copy scratch buffers
    std::vector<int32_t> pair_slots;
    std::vector<uint32_t> tok_pair_counts;
    std::vector<uint32_t> tok_pair_offsets;
    std::vector<uint32_t> tok_pair_cursor;
    std::vector<uint16_t> tok_active_list;
    std::vector<int32_t> grouped_slots;
    std::vector<float> grouped_weights;
    std::vector<uint32_t> slot_counts;
    std::vector<uint32_t> slot_offsets;
    std::vector<uint32_t> sorted_pair_indices;
    std::vector<std::pair<uint32_t, uint32_t>> eval_chunks;
    std::vector<float> x_pack_buf;
    std::vector<int32_t> ids_pack_buf;
    std::vector<float> weights_pack_buf;
    std::vector<uint8_t> batch_upload_buf;
    std::vector<float> y_readback_buf;
    std::vector<uint8_t> graph_mem;
    std::vector<uint8_t> copy_scratch_buf;
    std::vector<uint8_t> restore_gate_buf;
    std::vector<uint8_t> restore_up_buf;
    std::vector<uint8_t> restore_down_buf;

    ExpertDiskCache disk_cache;

    bool use_mmap_slabs = false;
    bool owns_mmap_slab_dir = false;
    std::filesystem::path mmap_slab_dir;
    std::string no_residency_status = "0";
    mutable std::atomic<uint64_t> mmap_slab_seq{ 0ull };

    ExpertCacheKey make_cache_key(uint32_t layer_id, uint16_t expert_id) const noexcept {
        const LayerConfig& lc = layer_cfgs[layer_id];
        const bool no_gate = (lc.act_type == ACRD_EXPERT_ACT_SILU_NO_GATE);
        ExpertCacheKey key{};
        key.model_hash = model_hash;
        key.n_embd = n_embd;
        key.ff_dim = ff_dim;
        key.layer_id = static_cast<uint16_t>(layer_id);
        key.expert_id = expert_id;
        key.gate_format_id = static_cast<uint32_t>(lc.gate_type);
        key.up_format_id = no_gate ? 0u : static_cast<uint32_t>(lc.up_type);
        key.down_format_id = static_cast<uint32_t>(lc.down_type);
        key.act_type = lc.act_type;
        key.gate_len = lc.gate_bytes;
        key.up_len = lc.up_bytes;
        key.down_len = lc.down_bytes;
        return key;
    }

    ExpertWorkerEngine() = default;
    ~ExpertWorkerEngine() { shutdown(); }
    ExpertWorkerEngine(const ExpertWorkerEngine&) = delete;
    ExpertWorkerEngine& operator=(const ExpertWorkerEngine&) = delete;

    void invalidate_graph_cache() noexcept {
        for (SessionSlot& s : sessions) {
            s.clear_graph_cache();
        }
    }

    std::string format_session_devices_csv() const {
        std::string out;
        for (size_t i = 0u; i < sessions.size(); ++i) {
            if (i > 0u) out += ',';
            out += sessions[i].dev_name.empty() ? backend_name : sessions[i].dev_name;
        }
        return out;
    }

    void log_session_assignment_summary() const {
        if (sessions.size() <= 1u) {
            return;
        }
        std::vector<uint32_t> layer_counts(sessions.size(), 0u);
        for (const LayerArena& la : layers) {
            if (la.capacity > 0u && la.alloc_bytes > 0ull && la.session_idx < sessions.size()) {
                ++layer_counts[la.session_idx];
            }
        }
        std::string line = "accord-expert-worker: assign sessions=" + std::to_string(sessions.size());
        char buf[128] = {};
        for (size_t i = 0u; i < sessions.size(); ++i) {
            const std::string& dname = sessions[i].dev_name.empty() ? backend_name : sessions[i].dev_name;
            const double gib = static_cast<double>(sessions[i].assigned_bytes) / static_cast<double>(kGiB);
            std::snprintf(buf, sizeof(buf), " %s=%.2fGiB(%uL)", dname.c_str(), gib, layer_counts[i]);
            line += buf;
        }
        std::fprintf(stderr, "%s\n", line.c_str());
        std::fflush(stderr);
    }

    bool requires_buffer_reset_isolation() const noexcept {
        return backend_name == "opencl" || backend_name == "sycl";
    }

    void clear_plan() noexcept {
        invalidate_graph_cache();
        if (!sessions.empty()) {
            std::vector<uint8_t> synced(sessions.size(), 0u);
            for (const LayerArena& la : layers) {
                if (la.is_mmap_slab && la.buf != nullptr) {
                    if (la.session_idx < sessions.size() && synced[la.session_idx] == 0u &&
                        sessions[la.session_idx].backend != nullptr) {
                        ggml_backend_synchronize(sessions[la.session_idx].backend);
                        synced[la.session_idx] = 1u;
                    } else if (la.owner_backend != nullptr && la.session_idx >= sessions.size()) {
                        ggml_backend_synchronize(la.owner_backend);
                    }
                }
            }
        }
        layers.clear();
        layer_cfgs.clear();
        for (SessionSlot& s : sessions) {
            s.assigned_bytes = 0ull;
        }
        has_plan = false;
        plan_epoch = 0;
        n_layers = 0;
        n_experts = 0;
        n_embd = 0;
        ff_dim = 0;
        has_model_hash = false;
        std::memset(model_hash, 0, sizeof(model_hash));
        total_assigned = 0;
        planned_bytes = 0;
        total_loaded = 0;
        loaded_bytes = 0;
    }

    void recompute_plan_totals() noexcept {
        uint32_t assigned = 0;
        uint64_t alloc_b = 0;
        uint32_t loaded = 0;
        uint64_t payload_b = 0;
        for (SessionSlot& s : sessions) {
            s.assigned_bytes = 0ull;
        }
        for (const LayerArena& la : layers) {
            assigned += la.assigned_count;
            alloc_b += la.alloc_bytes;
            loaded += la.loaded_count;
            payload_b += la.loaded_payload_bytes;
            if (la.alloc_bytes > 0ull && la.session_idx < sessions.size()) {
                sessions[la.session_idx].assigned_bytes += la.alloc_bytes;
            }
        }
        total_assigned = assigned;
        planned_bytes = alloc_b;
        total_loaded = loaded;
        loaded_bytes = payload_b;
    }

    void shutdown() noexcept {
        clear_plan();
        if (owns_mmap_slab_dir && !mmap_slab_dir.empty()) {
            try {
                std::error_code ec;
                std::filesystem::remove_all(mmap_slab_dir, ec);
            } catch (...) {
            }
        }
        use_mmap_slabs = false;
        owns_mmap_slab_dir = false;
        mmap_slab_dir.clear();
        no_residency_status = "0";
        disk_cache.reset();
        invalidate_graph_cache();
        for (SessionSlot& s : sessions) {
            if (s.sched != nullptr) {
                ggml_backend_sched_free(s.sched);
                s.sched = nullptr;
            }
            s.sched_buf_size = 0u;
            s.sched_buf_ptr = nullptr;
            s.assigned_bytes = 0ull;
        }
        if (sched_cpu_fallback != nullptr) {
            ggml_backend_free(sched_cpu_fallback);
            sched_cpu_fallback = nullptr;
        }
        backend_supports_async = false;
        backend_supports_async_xfer = false;
        backend_supports_fused_reduce = false;
        backend_supports_swiglu_clamp_native = false;
        backend_supports_swiglu_clamp_fallback = false;
        if (galloc != nullptr) {
            ggml_gallocr_free(galloc);
            galloc = nullptr;
        }
        for (SessionSlot& s : sessions) {
            if (s.backend != nullptr) {
                if (is_cpu && threadpool != nullptr && s.backend == backend) {
                    if (cpu_set_threadpool_fn != nullptr) {
                        cpu_set_threadpool_fn(s.backend, nullptr);
                    }
#if !defined(GGML_BACKEND_DL)
                    else {
                        ggml_backend_cpu_set_threadpool(s.backend, nullptr);
                    }
#endif
                }
                ggml_backend_free(s.backend);
                s.backend = nullptr;
            }
            s.dev = nullptr;
            s.buft = nullptr;
        }
        sessions.clear();
        backend = nullptr;
        if (threadpool != nullptr) {
            if (cpu_threadpool_free_fn != nullptr) {
                cpu_threadpool_free_fn(threadpool);
            }
#if !defined(GGML_BACKEND_DL)
            else {
                ggml_threadpool_free(threadpool);
            }
#endif
            threadpool = nullptr;
        }
        cpu_set_threadpool_fn = nullptr;
        cpu_threadpool_free_fn = nullptr;
        dev = nullptr;
        buft = nullptr;
    }

    static bool is_excluded_non_weight_type(ggml_type t) noexcept {
        switch (t) {
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
        case GGML_TYPE_Q8_1:
            return true;
        default:
            return false;
        }
    }

    bool requires_whole_slab_upload() const noexcept {
        return backend_name == "opencl";
    }

    bool flush_layer_slab(uint32_t layer_id) {
        if (!requires_whole_slab_upload() || layer_id >= layers.size()) {
            return true;
        }
        LayerArena& la = layers[layer_id];
        if (!la.slab_dirty) {
            return true;
        }
        if (la.capacity == 0u || !la.buf || !la.gate_3d || !la.down_3d) {
            la.free_staging();
            la.slab_dirty = false;
            return true;
        }
        if (la.slab_uploaded) {
            std::fprintf(stderr, "accord-expert-worker: refusing duplicate whole-slab upload on layer %u\n", layer_id);
            return false;
        }
        const size_t gate_nbytes = ggml_nbytes(la.gate_3d);
        const size_t up_nbytes = (la.up_3d != nullptr) ? ggml_nbytes(la.up_3d) : 0u;
        const size_t down_nbytes = ggml_nbytes(la.down_3d);
        if (la.gate_stage.size() != gate_nbytes ||
            (la.up_3d != nullptr && la.up_stage.size() != up_nbytes) ||
            la.down_stage.size() != down_nbytes) {
            std::fprintf(stderr,
                         "accord-expert-worker: whole-slab staging buffer size mismatch on layer %u\n",
                         layer_id);
            return false;
        }
        if (gate_nbytes > 0u) {
            ggml_backend_tensor_set(la.gate_3d, la.gate_stage.data(), 0, gate_nbytes);
        }
        std::vector<uint8_t>().swap(la.gate_stage);
        if (la.up_3d != nullptr && up_nbytes > 0u) {
            ggml_backend_tensor_set(la.up_3d, la.up_stage.data(), 0, up_nbytes);
        }
        std::vector<uint8_t>().swap(la.up_stage);
        if (down_nbytes > 0u) {
            ggml_backend_tensor_set(la.down_3d, la.down_stage.data(), 0, down_nbytes);
        }
        std::vector<uint8_t>().swap(la.down_stage);
        la.free_staging();
        la.slab_uploaded = true;
        la.slab_dirty = false;
        invalidate_graph_cache();
        return true;
    }

    void probe_supported_formats() {
        supported_formats.clear();
        supported_format_mask.fill(false);

        std::vector<uint8_t> probe_mem(ggml_tensor_overhead() * 12 + 4096);
        for (int ti = 0; ti < static_cast<int>(GGML_TYPE_COUNT); ++ti) {
            const auto t = static_cast<ggml_type>(ti);
            if (is_excluded_non_weight_type(t)) continue;
            if (ggml_needs_scale(t)) continue;
            const ggml_type_traits* tr = ggml_get_type_traits(t);
            if (!tr || !tr->type_name || tr->blck_size <= 0 || tr->type_size == 0) {
                continue;
            }
            if (t != GGML_TYPE_F32 && tr->to_float == nullptr) {
                continue;
            }
#if !defined(GGML_BACKEND_DL)
            if (is_cpu) {
                const ggml_type_traits_cpu* ctr = ggml_get_type_traits_cpu(t);
                if (!ctr || ctr->vec_dot == nullptr) {
                    continue;
                }
            }
#endif

            // Verify backend MUL_MAT_ID(w[ne0, 32, 2], x_f32[ne0, 1, 2], ids[1, 2]) support dynamically.
            // Use ne0 >= 256 (QK_K), ne1 = 32 (Adreno MoE multiple-of-32 requirement), and name
            // "ffn_gate_exps" so Adreno OpenCL K-quant MoE kernels are properly discovered.
            const int64_t ne0 = std::max<int64_t>(256, tr->blck_size);
            constexpr int64_t ne1 = 32;
            ggml_init_params gp = { probe_mem.size(), probe_mem.data(), /*no_alloc=*/true };
            ggml_context* pctx = ggml_init(gp);
            if (!pctx) continue;
            ggml_tensor* w = ggml_new_tensor_3d(pctx, t, ne0, ne1, 2);
            ggml_set_name(w, "ffn_gate_exps");
            ggml_tensor* x = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, ne0, 1, 2);
            ggml_tensor* ids = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, 1, 2);
            ggml_tensor* op = ggml_mul_mat_id(pctx, w, x, ids);
            const bool op_ok = (dev != nullptr)
                ? ggml_backend_dev_supports_op(dev, op)
                : ggml_backend_supports_op(backend, op);
            const size_t alloc_sz = ggml_backend_buft_get_alloc_size(buft, w);
            ggml_free(pctx);

            if (op_ok && alloc_sz > 0) {
                if (supported_formats.size() < ACRD_EXPERT_MAX_FORMATS) {
                    supported_formats.push_back(static_cast<uint32_t>(ti));
                    supported_format_mask[static_cast<size_t>(ti)] = true;
                }
            }
        }
        if (supported_formats.empty()) {
            throw std::runtime_error("backend '" + backend_name + "' reported 0 supported MUL_MAT_ID weight formats");
        }

        // Probe whether non-CPU backends support upstream MoE fused weighted reduction
        // (`ggml_mul([n_embd, k, nt], [1, k, nt])` + `k * ggml_view_2d` + `(k - 1) * ggml_add`).
        backend_supports_fused_reduce = false;
        if (!is_cpu) {
            std::vector<uint8_t> rmem(ggml_tensor_overhead() * 16u + 4096u);
            ggml_init_params gp = { rmem.size(), rmem.data(), /*no_alloc=*/true };
            ggml_context* rctx = ggml_init(gp);
            if (rctx != nullptr) {
                ggml_tensor* exps = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, 256, 4, 2);
                ggml_tensor* wts = ggml_new_tensor_3d(rctx, GGML_TYPE_F32, 1, 4, 2);
                ggml_tensor* mul = ggml_mul(rctx, exps, wts);
                ggml_tensor* v0 = ggml_view_2d(rctx, mul, 256, 2, mul->nb[2], 0);
                ggml_tensor* v1 = ggml_view_2d(rctx, mul, 256, 2, mul->nb[2], mul->nb[1]);
                ggml_tensor* add = ggml_add(rctx, v0, v1);
                auto sup = [&](const ggml_tensor* op) -> bool {
                    return (dev != nullptr)
                        ? ggml_backend_dev_supports_op(dev, op)
                        : ggml_backend_supports_op(backend, op);
                };
                backend_supports_fused_reduce = sup(mul) && sup(add);
                ggml_free(rctx);
            }
        }

        // Probe SwiGLU clamp support: prefer native fused `ggml_swiglu_clamp`
        // (`GGML_OP_GLU` / `GGML_GLU_OP_SWIGLU_CLAMP`), with `ggml_clamp + ggml_swiglu_split` fallback.
        backend_supports_swiglu_clamp_native = false;
        backend_supports_swiglu_clamp_fallback = false;
        {
            std::vector<uint8_t> cmem(ggml_tensor_overhead() * 16u + 4096u);
            ggml_init_params gp = { cmem.size(), cmem.data(), /*no_alloc=*/true };
            ggml_context* cctx = ggml_init(gp);
            if (cctx != nullptr) {
                auto sup = [&](const ggml_tensor* op) -> bool {
                    return (dev != nullptr)
                        ? ggml_backend_dev_supports_op(dev, op)
                        : ggml_backend_supports_op(backend, op);
                };
                ggml_tensor* g = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, 256, 4, 2);
                ggml_tensor* u = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, 256, 4, 2);
                ggml_tensor* sc = ggml_swiglu_clamp(cctx, g, u, 10.0f);
                backend_supports_swiglu_clamp_native = (sc != nullptr) && sup(sc);

                const float neg_inf = -std::numeric_limits<float>::infinity();
                ggml_tensor* gc = ggml_clamp(cctx, g, neg_inf, 10.0f);
                ggml_tensor* uc = ggml_clamp(cctx, u, -10.0f, 10.0f);
                ggml_tensor* fb = (gc != nullptr && uc != nullptr) ? ggml_swiglu_split(cctx, gc, uc) : nullptr;
                backend_supports_swiglu_clamp_fallback =
                    (gc != nullptr) && (uc != nullptr) && (fb != nullptr) &&
                    sup(gc) && sup(uc) && sup(fb);
                ggml_free(cctx);
            }
        }
    }

    uint64_t estimate_layer_slab_alloc_bytes(
        uint32_t embd,
        uint32_t ff,
        const LayerConfig& lc,
        uint32_t capacity) const {
        if (capacity == 0u) return 0ull;
        std::vector<uint8_t> mem(ggml_tensor_overhead() * 6 + 2048);
        ggml_init_params gp = { mem.size(), mem.data(), /*no_alloc=*/true };
        ggml_context* tctx = ggml_init(gp);
        if (!tctx) return 0ull;
        const int64_t cap = static_cast<int64_t>(capacity);
        const bool no_gate = (lc.act_type == ACRD_EXPERT_ACT_SILU_NO_GATE);
        ggml_tensor* g = ggml_new_tensor_3d(tctx, lc.gate_type, static_cast<int64_t>(embd), static_cast<int64_t>(ff), cap);
        ggml_tensor* u = no_gate
            ? nullptr
            : ggml_new_tensor_3d(tctx, lc.up_type, static_cast<int64_t>(embd), static_cast<int64_t>(ff), cap);
        ggml_tensor* d = ggml_new_tensor_3d(tctx, lc.down_type, static_cast<int64_t>(ff), static_cast<int64_t>(embd), cap);
        const bool strides_ok =
            g != nullptr && d != nullptr && (no_gate || u != nullptr) &&
            g->nb[2] == static_cast<size_t>(lc.gate_bytes) &&
            (no_gate || u->nb[2] == static_cast<size_t>(lc.up_bytes)) &&
            d->nb[2] == static_cast<size_t>(lc.down_bytes);
        if (use_mmap_slabs) {
            ggml_free(tctx);
            if (!strides_ok) return 0ull;
            const MmapSlabLayout lay = MmapLayerSlabFile::compute_layout(
                capacity, lc.gate_bytes, no_gate ? 0u : lc.up_bytes, lc.down_bytes);
            return lay.valid ? static_cast<uint64_t>(lay.total_bytes) : 0ull;
        }
        const size_t sz = strides_ok ? ggml_backend_alloc_ctx_tensors_from_buft_size(tctx, buft) : 0u;
        ggml_free(tctx);
        return static_cast<uint64_t>(sz);
    }

    bool allocate_layer_slab(
        uint32_t embd,
        uint32_t ff,
        uint32_t num_experts,
        const LayerConfig& lc,
        uint32_t capacity,
        LayerArena& out,
        uint32_t layer_id = 0u,
        uint32_t session_idx = 0u) const {
        out.release();
        out.expert_to_slot.assign(num_experts, -1);
        if (capacity == 0u) {
            return true;
        }
        if (session_idx >= sessions.size() || !sessions[session_idx].backend || !sessions[session_idx].buft) {
            return false;
        }
        const SessionSlot& slot = sessions[session_idx];
        const bool no_gate = (lc.act_type == ACRD_EXPERT_ACT_SILU_NO_GATE);
        const size_t ctx_bytes = ggml_tensor_overhead() * 4 + 512;
        ggml_init_params gp = { ctx_bytes, nullptr, /*no_alloc=*/true };
        out.ctx = ggml_init(gp);
        if (!out.ctx) {
            return false;
        }
        const int64_t cap = static_cast<int64_t>(capacity);
        out.gate_3d = ggml_new_tensor_3d(out.ctx, lc.gate_type, static_cast<int64_t>(embd), static_cast<int64_t>(ff), cap);
        if (!no_gate) {
            out.up_3d = ggml_new_tensor_3d(out.ctx, lc.up_type, static_cast<int64_t>(embd), static_cast<int64_t>(ff), cap);
        }
        out.down_3d = ggml_new_tensor_3d(out.ctx, lc.down_type, static_cast<int64_t>(ff), static_cast<int64_t>(embd), cap);
        if (!out.gate_3d || (!no_gate && !out.up_3d) || !out.down_3d ||
            out.gate_3d->nb[2] != static_cast<size_t>(lc.gate_bytes) ||
            (!no_gate && out.up_3d->nb[2] != static_cast<size_t>(lc.up_bytes)) ||
            out.down_3d->nb[2] != static_cast<size_t>(lc.down_bytes)) {
            out.release();
            return false;
        }
        // Name 3D weight slabs for Adreno OpenCL MoE kernels (`use_adreno_moe_kernels` checks
        // "ffn" + "exps"). Tagging the first quantized projection with "_as" triggers router
        // reordering once per eval chunk without requiring an upstream ARGSORT node in the graph.
        if (requires_whole_slab_upload()) {
            const bool gate_is_quant = ggml_is_quantized(lc.gate_type);
            const bool up_is_quant = (out.up_3d != nullptr) && ggml_is_quantized(lc.up_type);
            ggml_set_name(out.gate_3d, gate_is_quant ? "ffn_gate_exps_as" : "ffn_gate_exps");
            if (out.up_3d) {
                const bool up_needs_as = !gate_is_quant && up_is_quant;
                ggml_set_name(out.up_3d, up_needs_as ? "ffn_up_exps_as" : "ffn_up_exps");
            }
            const bool down_needs_as = !gate_is_quant && !up_is_quant && ggml_is_quantized(lc.down_type);
            ggml_set_name(out.down_3d, down_needs_as ? "ffn_down_exps_as" : "ffn_down_exps");
        } else {
            ggml_set_name(out.gate_3d, "ffn_gate_exps");
            if (out.up_3d) {
                ggml_set_name(out.up_3d, "ffn_up_exps");
            }
            ggml_set_name(out.down_3d, "ffn_down_exps");
        }
        if (use_mmap_slabs) {
            const MmapSlabLayout lay = MmapLayerSlabFile::compute_layout(
                capacity, lc.gate_bytes, no_gate ? 0u : lc.up_bytes, lc.down_bytes);
            if (!lay.valid) {
                out.release();
                return false;
            }
            const uint64_t seq = mmap_slab_seq.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
            const std::string fname =
                "slab_p" + std::to_string(MmapLayerSlabFile::current_pid()) +
                "_s" + std::to_string(seq) +
                "_L" + std::to_string(layer_id) + ".slab";
            std::string mmap_err;
            if (!out.mmap_file.create_for_write(mmap_slab_dir, fname, lay.total_bytes, mmap_err)) {
                std::fprintf(stderr, "accord-expert-worker: mmap slab create failed (L%u): %s\n",
                             layer_id, mmap_err.c_str());
                out.release();
                return false;
            }
            out.is_mmap_slab = true;
            out.mmap_finalized = false;
            out.mmap_layout = lay;
            out.owner_backend = slot.backend;
            out.session_idx = session_idx;
            out.capacity = capacity;
            out.alloc_bytes = static_cast<uint64_t>(lay.total_bytes);
            out.slot_to_expert.assign(capacity, -1);
            out.slot_loaded.assign(capacity, 0u);
            out.free_slots.clear();
            return true;
        }
        out.buf = ggml_backend_alloc_ctx_tensors_from_buft(out.ctx, slot.buft);
        if (!out.buf) {
            out.release();
            return false;
        }
        ggml_backend_buffer_set_usage(out.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        out.owner_backend = slot.backend;
        out.session_idx = session_idx;
        out.capacity = capacity;
        out.alloc_bytes = static_cast<uint64_t>(ggml_backend_buffer_get_size(out.buf));
        out.slot_to_expert.assign(capacity, -1);
        out.slot_loaded.assign(capacity, 0u);
        out.free_slots.clear();
        return true;
    }

    static bool write_expert_to_mmap_slab(
        LayerArena& la,
        uint32_t slot,
        const LayerConfig& lc,
        const uint8_t* gate_ptr,
        const uint8_t* up_ptr,
        const uint8_t* down_ptr,
        std::string& err) noexcept {
        if (!la.is_mmap_slab || la.mmap_finalized || !la.mmap_file.is_open_for_write() || !la.mmap_layout.valid) {
            err = "mmap layer slab is not open for write";
            return false;
        }
        if (slot >= la.capacity) {
            err = "mmap layer slab slot out of range";
            return false;
        }
        const bool no_gate = (lc.act_type == ACRD_EXPERT_ACT_SILU_NO_GATE);
        const size_t s_idx = static_cast<size_t>(slot);
        const size_t g_off = la.mmap_layout.gate_off + s_idx * static_cast<size_t>(lc.gate_bytes);
        if (lc.gate_bytes > 0u && !la.mmap_file.write_at(g_off, gate_ptr, lc.gate_bytes, err)) {
            return false;
        }
        if (!no_gate && lc.up_bytes > 0u) {
            const size_t u_off = la.mmap_layout.up_off + s_idx * static_cast<size_t>(lc.up_bytes);
            if (!la.mmap_file.write_at(u_off, up_ptr, lc.up_bytes, err)) {
                return false;
            }
        }
        const size_t d_off = la.mmap_layout.down_off + s_idx * static_cast<size_t>(lc.down_bytes);
        if (lc.down_bytes > 0u && !la.mmap_file.write_at(d_off, down_ptr, lc.down_bytes, err)) {
            return false;
        }
        return true;
    }

    static bool can_copy_from_mmap_slab(const LayerArena& src_la) noexcept {
        return src_la.is_mmap_slab &&
               src_la.mmap_finalized &&
               src_la.mmap_file.is_mapped() &&
               src_la.mmap_layout.valid;
    }

    static bool copy_loaded_expert_from_mmap_to_mmap(
        LayerArena& dst_la,
        uint32_t dst_slot,
        const LayerArena& src_la,
        uint32_t src_slot,
        const LayerConfig& lc,
        std::string& err) noexcept {
        if (!can_copy_from_mmap_slab(src_la) || src_slot >= src_la.capacity) {
            err = "source mmap slab is not finalized/mapped or slot out of range";
            return false;
        }
        const auto* base = static_cast<const uint8_t*>(src_la.mmap_file.mapped_ptr());
        const size_t total = src_la.mmap_file.total_bytes();
        const bool no_gate = (lc.act_type == ACRD_EXPERT_ACT_SILU_NO_GATE);
        const size_t s_idx = static_cast<size_t>(src_slot);

        const size_t g_off = src_la.mmap_layout.gate_off + s_idx * static_cast<size_t>(lc.gate_bytes);
        if (lc.gate_bytes > 0u && (g_off > total || static_cast<size_t>(lc.gate_bytes) > total - g_off)) {
            err = "source mmap slab gate slice out of bounds";
            return false;
        }
        const uint8_t* gate_ptr = (lc.gate_bytes > 0u) ? (base + g_off) : nullptr;

        const uint8_t* up_ptr = nullptr;
        if (!no_gate && lc.up_bytes > 0u) {
            const size_t u_off = src_la.mmap_layout.up_off + s_idx * static_cast<size_t>(lc.up_bytes);
            if (u_off > total || static_cast<size_t>(lc.up_bytes) > total - u_off) {
                err = "source mmap slab up slice out of bounds";
                return false;
            }
            up_ptr = base + u_off;
        }

        const size_t d_off = src_la.mmap_layout.down_off + s_idx * static_cast<size_t>(lc.down_bytes);
        if (lc.down_bytes > 0u && (d_off > total || static_cast<size_t>(lc.down_bytes) > total - d_off)) {
            err = "source mmap slab down slice out of bounds";
            return false;
        }
        const uint8_t* down_ptr = (lc.down_bytes > 0u) ? (base + d_off) : nullptr;

        return write_expert_to_mmap_slab(dst_la, dst_slot, lc, gate_ptr, up_ptr, down_ptr, err);
    }

    static bool has_loaded_overlap(
        const LayerArena& old_la,
        const std::vector<uint16_t>& requested) noexcept {
        if (old_la.loaded_count == 0u || old_la.capacity == 0u) {
            return false;
        }
        for (const uint16_t eid : requested) {
            if (static_cast<size_t>(eid) >= old_la.expert_to_slot.size()) {
                continue;
            }
            const int32_t old_s = old_la.expert_to_slot[eid];
            if (old_s >= 0 && static_cast<size_t>(old_s) < old_la.slot_loaded.size() &&
                old_la.slot_loaded[static_cast<size_t>(old_s)] != 0u) {
                return true;
            }
        }
        return false;
    }

    uint64_t total_finalized_mmap_bytes() const noexcept {
        uint64_t sum = 0ull;
        for (const LayerArena& la : layers) {
            if (la.is_mmap_slab && la.mmap_finalized && la.buf != nullptr) {
                sum += static_cast<uint64_t>(la.mmap_layout.total_bytes);
            }
        }
        return sum;
    }

    static bool validate_mmap_buffer_fit(
        ggml_backend_dev_t dev_handle,
        ggml_backend_buffer_type_t dev_buft,
        const std::string& bname,
        size_t padded_size,
        size_t max_tensor_bytes,
        size_t page_size,
        uint64_t current_mapped_bytes,
        std::string& err,
        const char** out_reason = nullptr) noexcept {
        err.clear();
        if (out_reason) *out_reason = nullptr;

        if (!dev_handle || padded_size == 0u || page_size < MmapLayerSlabFile::kMinPageSize ||
            (padded_size % page_size) != 0u || max_tensor_bytes == 0u || max_tensor_bytes > padded_size) {
            err = "invalid mmap slab geometry or alignment";
            if (out_reason) *out_reason = "invalid_geometry";
            return false;
        }

        const size_t dev_max_buf = dev_buft ? ggml_backend_buft_get_max_size(dev_buft) : 0u;
        if (dev_max_buf > 0u) {
            if (max_tensor_bytes > dev_max_buf) {
                err = "max tensor exceeds device max_buffer_size";
                if (out_reason) *out_reason = "max_buffer_limit";
                return false;
            }
            if (padded_size > dev_max_buf) {
                constexpr size_t kMetalMaxBuffers = 64u;
                if (max_tensor_bytes > (std::numeric_limits<size_t>::max)() - (page_size - 1u)) {
                    err = "mmap multi-view overlap overflow";
                    if (out_reason) *out_reason = "max_buffer_limit";
                    return false;
                }
                const size_t ovlp_pages = (max_tensor_bytes + page_size - 1u) / page_size;
                if (ovlp_pages >= ((std::numeric_limits<size_t>::max)() / page_size)) {
                    err = "mmap multi-view overlap exceeds addressable range";
                    if (out_reason) *out_reason = "max_buffer_limit";
                    return false;
                }
                const size_t size_ovlp = (ovlp_pages + 1u) * page_size;
                if (dev_max_buf <= size_ovlp) {
                    err = "mmap multi-view overlap exceeds device max_buffer_size";
                    if (out_reason) *out_reason = "max_buffer_limit";
                    return false;
                }
                const size_t size_step = dev_max_buf - size_ovlp;
                const size_t n_views = (padded_size - 1u) / size_step + 1u;
                if (n_views > kMetalMaxBuffers) {
                    err = "mmap multi-view count exceeds Metal 64-buffer limit";
                    if (out_reason) *out_reason = "max_buffer_limit";
                    return false;
                }
            }
        }

        if (bname == "metal") {
            size_t dev_free = 0u;
            size_t dev_total = 0u;
            ggml_backend_dev_memory(dev_handle, &dev_free, &dev_total);
            if (dev_total > 0u) {
                const uint64_t cur_alloc = (dev_total > dev_free)
                    ? static_cast<uint64_t>(dev_total - dev_free)
                    : 0ull;
                const uint64_t used_base = std::max<uint64_t>(current_mapped_bytes, cur_alloc);
                // Keep at least 256 MiB of Metal working-set headroom for compute scratch,
                // aligned with the 640 MiB iOS Metal mmap auto-budget without rejecting the
                // final layer slab at the auto-budget ceiling.
                const uint64_t reserve = (dev_total > 256ull * kMiB)
                    ? (256ull * kMiB)
                    : ((dev_total > 128ull * kMiB) ? (128ull * kMiB) : 0ull);
                const uint64_t limit = static_cast<uint64_t>(dev_total) - reserve;
                if (static_cast<uint64_t>(padded_size) > limit ||
                    used_base > limit - static_cast<uint64_t>(padded_size)) {
                    err = "mmap slab exceeds Metal working-set / free-memory headroom";
                    if (out_reason) *out_reason = "metal_headroom";
                    return false;
                }
            }
        }

        return true;
    }

    bool finalize_mmap_layer_slab(uint32_t layer_id) noexcept {
        if (!use_mmap_slabs || layer_id >= layers.size()) {
            return false;
        }
        LayerArena& la = layers[layer_id];
        if (!la.is_mmap_slab || la.capacity == 0u) {
            return true;
        }
        if (la.mmap_finalized) {
            return la.buf != nullptr;
        }

        const bool valid_slot = (la.session_idx < sessions.size());
        ggml_backend_dev_t slot_dev = valid_slot ? sessions[la.session_idx].dev : dev;
        ggml_backend_buffer_type_t slot_buft = valid_slot ? sessions[la.session_idx].buft : buft;
        ggml_backend_t slot_backend = valid_slot ? sessions[la.session_idx].backend : backend;

        auto fail_cleanup = [&](ggml_backend_buffer_t partial_buf) noexcept {
            if (partial_buf != nullptr) {
                if (slot_backend != nullptr) {
                    ggml_backend_synchronize(slot_backend);
                }
                ggml_backend_buffer_free(partial_buf);
            }
            if (la.gate_3d != nullptr) {
                la.gate_3d->buffer = nullptr;
                la.gate_3d->data = nullptr;
            }
            if (la.up_3d != nullptr) {
                la.up_3d->buffer = nullptr;
                la.up_3d->data = nullptr;
            }
            if (la.down_3d != nullptr) {
                la.down_3d->buffer = nullptr;
                la.down_3d->data = nullptr;
            }
            la.buf = nullptr;
            la.mmap_finalized = false;
            la.mmap_file.close_and_unlink();
            std::fill(la.slot_loaded.begin(), la.slot_loaded.end(), static_cast<uint8_t>(0u));
            la.loaded_count = 0u;
            la.loaded_payload_bytes = 0ull;
            recompute_plan_totals();
        };

        if (!slot_dev || !la.gate_3d || !la.down_3d || !la.mmap_layout.valid) {
            fail_cleanup(nullptr);
            return false;
        }

        const size_t padded_size = la.mmap_layout.total_bytes;
        const size_t max_tensor_bytes = la.mmap_layout.max_tensor_bytes;
        const size_t page_size = la.mmap_layout.page_size;

        // Verify all preconditions upfront before calling ggml_backend_dev_buffer_from_host_ptr
        // (Metal's mapped-buffer wrapper does not check NULL from ggml_metal_buffer_map).
        std::string fit_err;
        if (!validate_mmap_buffer_fit(
                slot_dev, slot_buft, backend_name, padded_size, max_tensor_bytes, page_size,
                total_finalized_mmap_bytes(), fit_err)) {
            std::fprintf(stderr, "accord-expert-worker: mmap slab L%u fit check failed: %s\n",
                         layer_id, fit_err.c_str());
            fail_cleanup(nullptr);
            return false;
        }

        std::string mmap_err;
        if (!la.mmap_file.finish_and_map_readonly(mmap_err)) {
            std::fprintf(stderr, "accord-expert-worker: mmap finalize failed on L%u: %s\n",
                         layer_id, mmap_err.c_str());
            fail_cleanup(nullptr);
            return false;
        }

        void* ptr = la.mmap_file.mapped_ptr();
        if (ptr == nullptr || (reinterpret_cast<uintptr_t>(ptr) % page_size) != 0u) {
            std::fprintf(stderr, "accord-expert-worker: mmap base pointer alignment check failed on L%u\n", layer_id);
            fail_cleanup(nullptr);
            return false;
        }

        ggml_backend_buffer_t b = ggml_backend_dev_buffer_from_host_ptr(slot_dev, ptr, padded_size, max_tensor_bytes);
        if (b == nullptr) {
            std::fprintf(stderr, "accord-expert-worker: ggml_backend_dev_buffer_from_host_ptr returned null on L%u\n",
                         layer_id);
            fail_cleanup(nullptr);
            return false;
        }

        ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        uint8_t* base = static_cast<uint8_t*>(ptr);
        bool attach_ok = (ggml_backend_tensor_alloc(b, la.gate_3d, base + la.mmap_layout.gate_off) == GGML_STATUS_SUCCESS);
        if (attach_ok && la.up_3d != nullptr) {
            attach_ok = (ggml_backend_tensor_alloc(b, la.up_3d, base + la.mmap_layout.up_off) == GGML_STATUS_SUCCESS);
        }
        if (attach_ok) {
            attach_ok = (ggml_backend_tensor_alloc(b, la.down_3d, base + la.mmap_layout.down_off) == GGML_STATUS_SUCCESS);
        }
        if (!attach_ok) {
            std::fprintf(stderr, "accord-expert-worker: ggml_backend_tensor_alloc failed on mmap slab L%u\n", layer_id);
            fail_cleanup(b);
            return false;
        }

        la.buf = b;
        la.owner_backend = slot_backend;
        la.mmap_finalized = true;
        la.alloc_bytes = static_cast<uint64_t>(padded_size);
        invalidate_graph_cache();
        return true;
    }

    void copy_expert_slice(
        ggml_tensor* dst_tensor,
        int32_t dst_slot,
        const ggml_tensor* src_tensor,
        int32_t src_slot,
        uint32_t expert_bytes) {
        if (expert_bytes == 0u || !dst_tensor || !src_tensor) return;
        const size_t nbytes = static_cast<size_t>(expert_bytes);
        const size_t dst_off = static_cast<size_t>(dst_slot) * nbytes;
        const size_t src_off = static_cast<size_t>(src_slot) * nbytes;
        if (dst_tensor->buffer && src_tensor->buffer &&
            ggml_backend_buffer_is_host(dst_tensor->buffer) &&
            ggml_backend_buffer_is_host(src_tensor->buffer)) {
            std::memcpy(
                static_cast<uint8_t*>(dst_tensor->data) + dst_off,
                static_cast<const uint8_t*>(src_tensor->data) + src_off,
                nbytes);
        } else {
            if (copy_scratch_buf.size() < nbytes) {
                copy_scratch_buf.resize(nbytes);
            }
            ggml_backend_tensor_get(src_tensor, copy_scratch_buf.data(), src_off, nbytes);
            ggml_backend_tensor_set(dst_tensor, copy_scratch_buf.data(), dst_off, nbytes);
        }
    }

    void copy_loaded_expert_between_slabs(
        LayerArena& dst_la,
        int32_t dst_slot,
        const LayerArena& src_la,
        int32_t src_slot,
        const LayerConfig& lc) {
        copy_expert_slice(dst_la.gate_3d, dst_slot, src_la.gate_3d, src_slot, lc.gate_bytes);
        if (lc.act_type != ACRD_EXPERT_ACT_SILU_NO_GATE && lc.up_bytes > 0u) {
            copy_expert_slice(dst_la.up_3d, dst_slot, src_la.up_3d, src_slot, lc.up_bytes);
        }
        copy_expert_slice(dst_la.down_3d, dst_slot, src_la.down_3d, src_slot, lc.down_bytes);
    }

    void init(const ExpertWorkerCli& cli) {
        shutdown();

        const std::string want = normalize_backend_name(cli.backend);
        const bool backends_already_registered = are_ggml_backends_initialized();
        ScopedEnvVar no_residency_guard;
        if (cli.no_residency) {
            if (backends_already_registered) {
                std::fprintf(
                    stderr,
                    "accord-expert-worker: warning: --no-residency requested after ggml backends were already "
                    "registered; Metal residency set mode cannot be changed retroactively "
                    "(no_residency=ignored_already_init)\n");
                std::fflush(stderr);
                no_residency_status = "ignored_already_init";
            } else {
                no_residency_guard.set("GGML_METAL_NO_RESIDENCY", "1");
                no_residency_status = "1";
            }
        } else {
            no_residency_status = "0";
        }

        ScopedEnvVar hexagon_devices_guard;
        const bool allow_hexagon_multisess =
            (want == "hexagon") && cli.device_name.empty() && (cli.gpu_index == 0);
        if (allow_hexagon_multisess) {
            std::string existing_hex_devs;
            const bool user_set_hex_devs =
                ScopedEnvVar::read_env("GGML_HEXAGON_DEVICES", existing_hex_devs) &&
                !trim_copy(existing_hex_devs).empty();
            if (!user_set_hex_devs) {
                uint64_t pre_budget_bytes = 0ull;
                if (cli.has_max_ram_gib) {
                    const double bytes_d = cli.max_ram_gib * static_cast<double>(kGiB);
                    pre_budget_bytes = (bytes_d >= static_cast<double>((std::numeric_limits<uint64_t>::max)()))
                        ? (std::numeric_limits<uint64_t>::max)()
                        : static_cast<uint64_t>(bytes_d);
                    if (pre_budget_bytes < kMiB) {
                        pre_budget_bytes = kMiB;
                    }
                } else {
                    const uint64_t mem_avail_hx = query_available_system_ram_bytes();
                    pre_budget_bytes = compute_hexagon_auto_budget_bytes(0ull, mem_avail_hx);
                }
                const uint32_t target_sessions =
                    accord_llama_wrapper::compute_hexagon_session_count(pre_budget_bytes, cli.hexagon_sessions);
                if (target_sessions > 1u) {
                    if (backends_already_registered) {
                        std::fprintf(
                            stderr,
                            "accord-expert-worker: warning: Hexagon multi-session (%u) requested after ggml "
                            "backends were already registered; GGML_HEXAGON_DEVICES cannot be changed retroactively\n",
                            target_sessions);
                        std::fflush(stderr);
                    } else {
                        const std::string dev_env =
                            accord_llama_wrapper::format_hexagon_devices_env(target_sessions);
                        if (!dev_env.empty()) {
                            hexagon_devices_guard.set("GGML_HEXAGON_DEVICES", dev_env.c_str());
                        }
                    }
                }
            }
        }

#if defined(__ANDROID__) && defined(LLAMA_ACCORD_HAS_OPENCL)
        ensure_android_opencl_cache_dir_env();
#endif

#if defined(GGML_BACKEND_DL)
        if (ggml_backend_reg_count() == 0) {
            ggml_backend_load_all();
        }
        note_ggml_backends_initialized();
#else
        ggml_cpu_init();
#endif
        cpu_threads = (cli.threads > 0) ? cli.threads : default_cpu_threads();

        if (want != "cpu") {
            const size_t reg_cnt = ggml_backend_reg_count();
            if (reg_cnt == 0) {
                ggml_backend_load_all();
            }
            note_ggml_backends_initialized();
        }
        std::vector<ggml_backend_dev_t> chosen_devs;
        std::string resolved_backend = want;

        if (want != "cpu") {
            const size_t n_dev = ggml_backend_dev_count();
            int match_idx = 0;
            ggml_backend_dev_t chosen_gpu = nullptr;
            ggml_backend_dev_t first_igpu = nullptr;

            for (size_t i = 0; i < n_dev; ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (!d) continue;
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(d, &props);
                if (props.type != GGML_BACKEND_DEVICE_TYPE_GPU &&
                    props.type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
                const std::string bname = reg_name_to_backend(reg ? ggml_backend_reg_name(reg) : nullptr);
                if (want != "auto" && bname != want) {
                    continue;
                }

                if (allow_hexagon_multisess) {
                    chosen_devs.push_back(d);
                    resolved_backend = bname;
                    continue;
                }

                if (!cli.device_name.empty()) {
                    const std::string needle = to_lower_copy(cli.device_name);
                    const std::string dname = to_lower_copy(props.name ? props.name : "");
                    const std::string ddesc = to_lower_copy(props.description ? props.description : "");
                    if (dname == needle || ddesc == needle ||
                        dname.find(needle) != std::string::npos ||
                        ddesc.find(needle) != std::string::npos) {
                        chosen_gpu = d;
                        resolved_backend = bname;
                        break;
                    }
                } else {
                    if (want == "auto") {
                        if (props.type == GGML_BACKEND_DEVICE_TYPE_GPU) {
                            if (match_idx == cli.gpu_index) {
                                chosen_gpu = d;
                                resolved_backend = bname;
                                break;
                            }
                            ++match_idx;
                        } else if (!first_igpu) {
                            first_igpu = d;
                        }
                    } else {
                        if (match_idx == cli.gpu_index) {
                            chosen_gpu = d;
                            resolved_backend = bname;
                            break;
                        }
                        ++match_idx;
                    }
                }
            }

            if (allow_hexagon_multisess) {
                if (cli.hexagon_sessions > 0 &&
                    chosen_devs.size() > static_cast<size_t>(cli.hexagon_sessions)) {
                    chosen_devs.resize(static_cast<size_t>(cli.hexagon_sessions));
                }
            } else {
                if (!chosen_gpu && want == "auto" && first_igpu && cli.device_name.empty() && cli.gpu_index == 0) {
                    chosen_gpu = first_igpu;
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(chosen_gpu);
                    resolved_backend = reg_name_to_backend(reg ? ggml_backend_reg_name(reg) : nullptr);
                }
                if (chosen_gpu != nullptr) {
                    chosen_devs.push_back(chosen_gpu);
                }
            }

            if (chosen_devs.empty()) {
                if (want == "auto") {
                    resolved_backend = "cpu";
                } else {
                    throw std::runtime_error(
                        "requested --backend " + want +
                        (cli.device_name.empty()
                            ? (" --gpu " + std::to_string(cli.gpu_index))
                            : (" --device '" + cli.device_name + "'")) +
                        " not found among registered ggml devices");
                }
            }
        }

        if (resolved_backend == "cpu") {
            is_cpu = true;
            backend_name = "cpu";
            SessionSlot slot;
#if defined(GGML_BACKEND_DL)
            slot.dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!slot.dev) {
                throw std::runtime_error("CPU backend device not found (GGML_BACKEND_DL)");
            }
            slot.backend = ggml_backend_dev_init(slot.dev, nullptr);
            if (!slot.backend) {
                throw std::runtime_error("ggml_backend_dev_init(CPU) failed");
            }
            slot.buft = ggml_backend_get_default_buffer_type(slot.backend);
            slot.dev_name = "CPU";
            sessions.push_back(std::move(slot));
            dev = sessions[0].dev;
            backend = sessions[0].backend;
            buft = sessions[0].buft;
            ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(dev);
            auto* set_n_threads_fn = reinterpret_cast<ggml_backend_set_n_threads_t>(
                cpu_reg ? ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads") : nullptr);
            using ThreadpoolNewFn = ggml_threadpool_t (*)(struct ggml_threadpool_params*);
            auto* tp_new_fn = reinterpret_cast<ThreadpoolNewFn>(
                cpu_reg ? ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new") : nullptr);
            cpu_threadpool_free_fn = reinterpret_cast<CpuThreadpoolFreeFn>(
                cpu_reg ? ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free") : nullptr);
            cpu_set_threadpool_fn = reinterpret_cast<CpuSetThreadpoolFn>(
                cpu_reg ? ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_threadpool") : nullptr);
            if (set_n_threads_fn != nullptr) {
                set_n_threads_fn(backend, cpu_threads);
            }
            if (tp_new_fn != nullptr && cpu_threadpool_free_fn != nullptr && cpu_set_threadpool_fn != nullptr) {
                ggml_threadpool_params tpp = ggml_threadpool_params_default(cpu_threads);
                tpp.poll = cli.cpu_poll;
                threadpool = tp_new_fn(&tpp);
                if (!threadpool) {
                    throw std::runtime_error("ggml_threadpool_new() failed");
                }
                cpu_set_threadpool_fn(backend, threadpool);
            }
#else
            slot.backend = ggml_backend_cpu_init();
            if (!slot.backend) {
                throw std::runtime_error("ggml_backend_cpu_init() failed");
            }
            slot.dev = ggml_backend_get_device(slot.backend);
            if (!slot.dev) {
                slot.dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                note_ggml_backends_initialized();
            }
            slot.buft = ggml_backend_get_default_buffer_type(slot.backend);
            slot.dev_name = "CPU";
            sessions.push_back(std::move(slot));
            dev = sessions[0].dev;
            backend = sessions[0].backend;
            buft = sessions[0].buft;
            ggml_threadpool_params tpp = ggml_threadpool_params_default(cpu_threads);
            tpp.poll = cli.cpu_poll;
            threadpool = ggml_threadpool_new(&tpp);
            if (!threadpool) {
                throw std::runtime_error("ggml_threadpool_new() failed");
            }
            ggml_backend_cpu_set_n_threads(backend, cpu_threads);
            ggml_backend_cpu_set_threadpool(backend, threadpool);
#endif
            device_desc = dev && ggml_backend_dev_description(dev)
                ? ggml_backend_dev_description(dev)
                : "CPU";
        } else {
            is_cpu = false;
            backend_name = resolved_backend;
            sessions.reserve(chosen_devs.size());
            for (ggml_backend_dev_t d : chosen_devs) {
                SessionSlot slot;
                slot.dev = d;
                const char* dname = ggml_backend_dev_name(d);
                slot.dev_name = (dname && *dname) ? dname : backend_name;
                slot.backend = ggml_backend_dev_init(d, nullptr);
                if (!slot.backend) {
                    throw std::runtime_error(
                        "ggml_backend_dev_init() failed for backend " + backend_name +
                        " (" + slot.dev_name + ")");
                }
                slot.buft = ggml_backend_get_default_buffer_type(slot.backend);
                sessions.push_back(std::move(slot));
                if (!sessions.back().buft) {
                    throw std::runtime_error(
                        "ggml_backend_get_default_buffer_type() returned null for " + sessions.back().dev_name);
                }
            }
            dev = sessions[0].dev;
            backend = sessions[0].backend;
            buft = sessions[0].buft;
            const char* desc = ggml_backend_dev_description(dev);
            const char* name = ggml_backend_dev_name(dev);
            device_desc = desc ? desc : (name ? name : backend_name);
        }

        if (!buft) {
            throw std::runtime_error("ggml_backend_get_default_buffer_type() returned null");
        }

        galloc = ggml_gallocr_new(buft);
        if (!galloc) {
            throw std::runtime_error("ggml_gallocr_new() failed");
        }
        if (!is_cpu) {
#if defined(GGML_BACKEND_DL)
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                throw std::runtime_error("CPU fallback device not found for ggml_backend_sched");
            }
            sched_cpu_fallback = ggml_backend_dev_init(cpu_dev, nullptr);
#else
            sched_cpu_fallback = ggml_backend_cpu_init();
#endif
            if (!sched_cpu_fallback) {
                throw std::runtime_error("failed to initialize CPU fallback backend for ggml_backend_sched");
            }
        }
        for (SessionSlot& s : sessions) {
            s.sched = create_eval_sched(s.backend, s.buft);
            if (!s.sched) {
                throw std::runtime_error("ggml_backend_sched_new() failed for " + s.dev_name);
            }
            s.sched_buf_size = 0u;
            s.sched_buf_ptr = nullptr;
        }
        {
            ggml_backend_dev_props props{};
            if (dev != nullptr) {
                ggml_backend_dev_get_props(dev, &props);
            }
            backend_supports_async = (!is_cpu) && props.caps.async;
            backend_supports_async_xfer = should_use_async_tensor_xfer(backend_supports_async, backend_name);
        }

        probe_supported_formats();

        if (cli.mmap_slabs) {
            if (requires_whole_slab_upload()) {
                throw std::runtime_error(
                    "--mmap-slabs is incompatible with whole-slab backend '" + backend_name + "' (" + device_desc +
                    "): OpenCL SoA slabs require whole-slab device uploads");
            }
            ggml_backend_dev_props dev_props{};
            if (dev != nullptr) {
                ggml_backend_dev_get_props(dev, &dev_props);
            }
            if (!dev || !dev_props.caps.buffer_from_host_ptr) {
                throw std::runtime_error(
                    "--mmap-slabs is not supported by backend '" + backend_name + "' (" + device_desc +
                    "): ggml_backend_dev_props.caps.buffer_from_host_ptr is false "
                    "(supported on Metal and CPU backends)");
            }
            if (!cli.mmap_slab_dir.empty()) {
                mmap_slab_dir = std::filesystem::path(cli.mmap_slab_dir);
                owns_mmap_slab_dir = false;
            } else if (!cli.cache_dir.empty()) {
                mmap_slab_dir = std::filesystem::path(cli.cache_dir) / "mmap_slabs";
                owns_mmap_slab_dir = false;
            } else {
                const uint64_t dir_seq = g_mmap_dir_seq.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
                mmap_slab_dir = query_temp_root_dir() /
                    ("accord_mmap_slabs_" + std::to_string(MmapLayerSlabFile::current_pid()) + "_" +
                     std::to_string(dir_seq));
                owns_mmap_slab_dir = true;
            }
            std::error_code ec;
            std::filesystem::create_directories(mmap_slab_dir, ec);
            if (ec) {
                owns_mmap_slab_dir = false;
                mmap_slab_dir.clear();
                throw std::runtime_error("failed to create --mmap-slabs directory: " + ec.message());
            }
            use_mmap_slabs = true;
        }

        // Compute soft memory budget for the expert arena (after use_mmap_slabs is resolved).
        if (cli.has_max_ram_gib) {
            const double bytes_d = cli.max_ram_gib * static_cast<double>(kGiB);
            max_ram_bytes = (bytes_d >= static_cast<double>((std::numeric_limits<uint64_t>::max)()))
                ? (std::numeric_limits<uint64_t>::max)()
                : static_cast<uint64_t>(bytes_d);
            if (max_ram_bytes < kMiB) {
                max_ram_bytes = kMiB;
            }
        } else if (is_cpu) {
            const uint64_t avail = query_available_system_ram_bytes();
            if (avail > kCpuAutoRamMarginBytes + kMinAutoBudgetBytes) {
                const uint64_t by_margin = avail - kCpuAutoRamMarginBytes;
                const uint64_t by_ratio = (avail / 4ull) * 3ull;
                max_ram_bytes = std::max<uint64_t>(kMinAutoBudgetBytes, std::min(by_margin, by_ratio));
            } else if (avail > 0) {
                max_ram_bytes = std::max<uint64_t>(kMinAutoBudgetBytes, (avail * 3ull) / 4ull);
            } else {
                max_ram_bytes = 4ull * kGiB;
            }
        } else {
            size_t free_b = 0;
            size_t total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            const uint64_t base = free_b > 0 ? static_cast<uint64_t>(free_b) : static_cast<uint64_t>(total_b);
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
            // On iOS/iPadOS UMA:
            // - With --mmap-slabs on Metal, read-only file-backed weights (MTL0_Mapped) stay off
            //   Jetsam phys_footprint, so base the auto budget on Metal's working-set headroom.
            // - Otherwise (anonymous slabs or non-Metal), clamp against Jetsam-safe available memory.
            const uint64_t safe_ios = query_ios_safe_available_memory_bytes();
            max_ram_bytes = accord_llama_wrapper::compute_ios_metal_ep_auto_budget_bytes(
                base, safe_ios, backend_name == "metal" && use_mmap_slabs);
#else
            if (backend_name == "hexagon") {
                const uint64_t mem_avail_hx = query_available_system_ram_bytes();
                max_ram_bytes = compute_hexagon_auto_budget_bytes(base, mem_avail_hx);
            } else if (base > kGpuAutoVramMarginBytes + kMinAutoBudgetBytes) {
                max_ram_bytes = base - kGpuAutoVramMarginBytes;
            } else if (base > 0) {
                max_ram_bytes = std::max<uint64_t>(kMinAutoBudgetBytes, (base * 3ull) / 4ull);
            } else {
                max_ram_bytes = 2ull * kGiB;
            }
#if defined(__ANDROID__)
            // On Android UMA SoCs, clamp GPU memory budget against /proc/meminfo MemAvailable
            // to prevent Android lmkd kills when --max-ram-gib is omitted.
            const uint64_t mem_avail = query_available_system_ram_bytes();
            if (mem_avail > 0) {
                const uint64_t by_margin = (mem_avail > 2ull * kGiB + kMinAutoBudgetBytes)
                    ? (mem_avail - 2ull * kGiB)
                    : kMinAutoBudgetBytes;
                const uint64_t by_ratio = std::max<uint64_t>(kMinAutoBudgetBytes, (mem_avail * 60ull) / 100ull);
                const uint64_t safe_uma = std::min(by_margin, by_ratio);
                max_ram_bytes = std::min(max_ram_bytes, safe_uma);
            }
#endif
#endif
        }

        if (!cli.cache_dir.empty()) {
            uint64_t cache_max_bytes = 0ull;
            if (cli.has_cache_max_gib) {
                const double bytes_d = cli.cache_max_gib * static_cast<double>(kGiB);
                cache_max_bytes = (bytes_d >= static_cast<double>((std::numeric_limits<uint64_t>::max)()))
                    ? (std::numeric_limits<uint64_t>::max)()
                    : static_cast<uint64_t>(bytes_d);
                if (cache_max_bytes < kMiB) {
                    cache_max_bytes = kMiB;
                }
            }
            (void) disk_cache.init(cli.cache_dir, cache_max_bytes);
        }
    }

    // -----------------------------------------------------------------------
    // ACRD Expert Fabric Callbacks
    // -----------------------------------------------------------------------

    int32_t handle_hello(acrd_expert_hello_t* out_hello) const noexcept {
        if (!out_hello) return kAcrdErrInvalidArg;
        out_hello->server_version = 1u;
        out_hello->cpu_threads = static_cast<uint32_t>(std::max(1, cpu_threads));
        out_hello->max_ram_bytes = max_ram_bytes;
        out_hello->capabilities = ACRD_CAP_EXPERT_FABRIC;
        if (supports_swiglu_clamp()) {
            out_hello->capabilities |= ACRD_CAP_EXPERT_SWIGLU_CLAMP;
        }
        out_hello->max_batch_tokens = kMaxBatchTokens;
        out_hello->reserved0 = 0u;
        const size_t n_fmt = std::min<size_t>(supported_formats.size(), ACRD_EXPERT_MAX_FORMATS);
        out_hello->n_formats = static_cast<uint16_t>(n_fmt);
        for (size_t i = 0; i < n_fmt; ++i) {
            out_hello->format_ids[i] = supported_formats[i];
        }
        return kAcrdOk;
    }

    int32_t handle_assign(
        uint64_t in_plan_epoch,
        uint32_t in_n_layers,
        uint32_t in_n_experts,
        uint32_t in_n_embd,
        uint32_t in_ff_dim,
        uint32_t flags,
        const uint8_t* model_hash_32,
        const acrd_expert_layer_spec_t* layer_specs,
        size_t n_layer_specs,
        const acrd_expert_id_pair_t* assignments,
        size_t n_assignments,
        uint32_t* out_total_assigned,
        uint64_t* out_allocated_bytes,
        uint32_t* out_reused_count,
        uint8_t* out_missing_bitmap,
        size_t missing_bitmap_len) noexcept {
        try {
            if (!out_total_assigned || !out_allocated_bytes || !out_reused_count) {
                return kAcrdErrInvalidArg;
            }
            constexpr uint32_t kKnownAssignFlags =
                ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH;
            if ((flags & ~kKnownAssignFlags) != 0u) {
                std::fprintf(stderr, "accord-expert-worker: unknown assign flags 0x%x\n", flags);
                return kAcrdErrInvalidArg;
            }

            const bool is_reset = (flags & ACRD_ASSIGN_FLAG_RESET) != 0u;
            const bool keep_existing = (flags & ACRD_ASSIGN_FLAG_KEEP_EXISTING) != 0u;
            const bool has_hash_flag = (flags & ACRD_ASSIGN_FLAG_HAS_MODEL_HASH) != 0u;

            if (has_hash_flag && model_hash_32 == nullptr) {
                std::fprintf(stderr, "accord-expert-worker: HAS_MODEL_HASH set with null model_hash\n");
                return kAcrdErrInvalidArg;
            }
            if (n_assignments > kMaxAssignmentsPerFrame) {
                std::fprintf(stderr, "accord-expert-worker: n_assignments=%zu exceeds cap %zu\n",
                             n_assignments, kMaxAssignmentsPerFrame);
                return kAcrdErrInvalidArg;
            }
            if (n_assignments > 0 && assignments == nullptr) {
                return kAcrdErrInvalidArg;
            }
            if (keep_existing) {
                const size_t req_bitmap_len = (n_assignments + 7u) / 8u;
                if (req_bitmap_len > 0 && (out_missing_bitmap == nullptr || missing_bitmap_len < req_bitmap_len)) {
                    return kAcrdErrInvalidArg;
                }
                if (req_bitmap_len > 0) {
                    std::memset(out_missing_bitmap, 0, req_bitmap_len);
                }
            }

            // Phase 1: Validate geometry, assignments, layer specs, and RAM budget BEFORE mutating state.
            std::vector<LayerConfig> candidate_layers;
            const std::vector<LayerConfig>* active_layers = nullptr;

            if (is_reset) {
                if (in_n_layers == 0 || in_n_layers > kMaxLayers ||
                    in_n_experts == 0 || in_n_experts > kMaxExperts) {
                    std::fprintf(stderr, "accord-expert-worker: invalid n_layers=%u or n_experts=%u\n",
                                 in_n_layers, in_n_experts);
                    return kAcrdErrInvalidArg;
                }
                const uint64_t total_pairs = static_cast<uint64_t>(in_n_layers) * static_cast<uint64_t>(in_n_experts);
                if (total_pairs > kMaxTotalExpertSlots) {
                    std::fprintf(stderr, "accord-expert-worker: n_layers * n_experts exceeds safety cap\n");
                    return kAcrdErrInvalidArg;
                }
                if (in_n_embd == 0 || in_n_embd > kMaxNEmbd ||
                    in_ff_dim == 0 || in_ff_dim > kMaxFfDim) {
                    std::fprintf(stderr, "accord-expert-worker: invalid geometry n_embd=%u ff_dim=%u\n",
                                 in_n_embd, in_ff_dim);
                    return kAcrdErrInvalidArg;
                }
                if (n_layer_specs != in_n_layers || layer_specs == nullptr) {
                    std::fprintf(stderr, "accord-expert-worker: reset assign requires n_layer_specs == n_layers\n");
                    return kAcrdErrInvalidArg;
                }
            } else {
                if (!has_plan || in_plan_epoch != plan_epoch ||
                    in_n_layers != n_layers || in_n_experts != n_experts ||
                    in_n_embd != n_embd || in_ff_dim != ff_dim || n_layer_specs != 0) {
                    std::fprintf(stderr, "accord-expert-worker: incremental assign geometry/epoch mismatch\n");
                    return kAcrdErrInvalidArg;
                }
                if (has_hash_flag) {
                    if (!has_model_hash || is_all_zero_hash(model_hash_32) ||
                        std::memcmp(model_hash, model_hash_32, 32u) != 0) {
                        std::fprintf(stderr, "accord-expert-worker: incremental assign model_hash mismatch\n");
                        return kAcrdErrInvalidArg;
                    }
                }
                active_layers = &layer_cfgs;
            }

            const size_t total_slots = static_cast<size_t>(in_n_layers) * static_cast<size_t>(in_n_experts);
            std::vector<uint8_t> seen_in_batch(total_slots, 0u);
            std::vector<std::vector<uint16_t>> layer_experts(in_n_layers);
            std::vector<uint8_t> layer_has_assigned(in_n_layers, 0u);

            for (size_t i = 0; i < n_assignments; ++i) {
                const auto& a = assignments[i];
                if (a.layer_id >= in_n_layers || a.expert_id >= in_n_experts) {
                    std::fprintf(stderr, "accord-expert-worker: assign OOB (layer=%u/%u, expert=%u/%u)\n",
                                 static_cast<unsigned>(a.layer_id), in_n_layers,
                                 static_cast<unsigned>(a.expert_id), in_n_experts);
                    return kAcrdErrInvalidArg;
                }
                if (!is_reset && !layer_cfgs[a.layer_id].format_supported) {
                    std::fprintf(stderr,
                                 "accord-expert-worker: incremental assign targets layer %u with unsupported format\n",
                                 static_cast<unsigned>(a.layer_id));
                    return kAcrdErrInvalidArg;
                }
                layer_has_assigned[a.layer_id] = 1u;
                const size_t key = static_cast<size_t>(a.layer_id) * static_cast<size_t>(in_n_experts) +
                                   static_cast<size_t>(a.expert_id);
                if (!is_reset && layers[a.layer_id].expert_to_slot[a.expert_id] >= 0) {
                    continue;
                }
                if (seen_in_batch[key]) {
                    continue;
                }
                seen_in_batch[key] = 1u;
                layer_experts[a.layer_id].push_back(a.expert_id);
            }

            if (is_reset) {
                candidate_layers.resize(in_n_layers);
                for (uint32_t l = 0; l < in_n_layers; ++l) {
                    const auto& sp = layer_specs[l];
                    uint32_t act_type = 0u;
                    uint16_t clamp_f16 = 0u;
                    float clamp_limit = 0.0f;
                    if (!parse_layer_spec_flags(sp.flags, act_type, clamp_f16, clamp_limit)) {
                        std::fprintf(stderr, "accord-expert-worker: layer %u invalid spec flags 0x%08x\n",
                                     l, sp.flags);
                        return kAcrdErrInvalidArg;
                    }
                    const bool no_gate = (act_type == ACRD_EXPERT_ACT_SILU_NO_GATE);
                    const bool assigned = (layer_has_assigned[l] != 0u);
                    auto mark_unassigned_unsupported = [&]() noexcept {
                        LayerConfig lc;
                        lc.gate_type = GGML_TYPE_F32;
                        lc.up_type = GGML_TYPE_F32;
                        lc.down_type = GGML_TYPE_F32;
                        lc.act_type = act_type;
                        lc.swiglu_clamp_f16 = clamp_f16;
                        lc.swiglu_clamp_limit = clamp_limit;
                        lc.gate_bytes = 0u;
                        lc.up_bytes = 0u;
                        lc.down_bytes = 0u;
                        lc.format_supported = false;
                        candidate_layers[l] = lc;
                    };

                    if (clamp_f16 != 0u && !supports_swiglu_clamp()) {
                        if (assigned) {
                            std::fprintf(stderr,
                                         "accord-expert-worker: layer %u swiglu_clamp unsupported on backend %s\n",
                                         l, backend_name.c_str());
                            return kAcrdErrInvalidArg;
                        }
                        mark_unassigned_unsupported();
                        continue;
                    }

                    if (sp.gate_format_id >= GGML_TYPE_COUNT ||
                        !supported_format_mask[sp.gate_format_id] ||
                        sp.down_format_id >= GGML_TYPE_COUNT ||
                        !supported_format_mask[sp.down_format_id]) {
                        if (assigned) {
                            std::fprintf(stderr, "accord-expert-worker: layer %u unsupported gate=%u/down=%u format\n",
                                         l, sp.gate_format_id, sp.down_format_id);
                            return kAcrdErrInvalidArg;
                        }
                        mark_unassigned_unsupported();
                        continue;
                    }
                    if (!no_gate && (sp.up_format_id >= GGML_TYPE_COUNT || !supported_format_mask[sp.up_format_id])) {
                        if (assigned) {
                            std::fprintf(stderr, "accord-expert-worker: layer %u unsupported up=%u format\n",
                                         l, sp.up_format_id);
                            return kAcrdErrInvalidArg;
                        }
                        mark_unassigned_unsupported();
                        continue;
                    }

                    const auto gt = static_cast<ggml_type>(sp.gate_format_id);
                    const auto ut = no_gate ? GGML_TYPE_F32 : static_cast<ggml_type>(sp.up_format_id);
                    const auto dt = static_cast<ggml_type>(sp.down_format_id);

                    const int64_t gb = ggml_blck_size(gt);
                    const int64_t ub = no_gate ? 1 : ggml_blck_size(ut);
                    const int64_t db = ggml_blck_size(dt);
                    if (gb <= 0 || ub <= 0 || db <= 0 ||
                        (static_cast<int64_t>(in_n_embd) % gb) != 0 ||
                        (!no_gate && (static_cast<int64_t>(in_n_embd) % ub) != 0) ||
                        (static_cast<int64_t>(in_ff_dim) % db) != 0) {
                        if (assigned) {
                            std::fprintf(stderr, "accord-expert-worker: layer %u block-size alignment mismatch\n", l);
                            return kAcrdErrInvalidArg;
                        }
                        mark_unassigned_unsupported();
                        continue;
                    }
                    if (backend_name == "opencl") {
                        const bool gate_bad = ggml_is_quantized(gt) && (in_ff_dim % 32u != 0u);
                        const bool up_bad = !no_gate && ggml_is_quantized(ut) && (in_ff_dim % 32u != 0u);
                        const bool down_bad = ggml_is_quantized(dt) && (in_n_embd % 32u != 0u);
                        if (gate_bad || up_bad || down_bad) {
                            if (assigned) {
                                std::fprintf(
                                    stderr,
                                    "accord-expert-worker: layer %u OpenCL quantized tensor requires ne[1] %% 32 == 0 "
                                    "(n_embd=%u, ff_dim=%u)\n",
                                    l, in_n_embd, in_ff_dim);
                                return kAcrdErrInvalidArg;
                            }
                            mark_unassigned_unsupported();
                            continue;
                        }
                    } else if (backend_name == "hexagon") {
                        if (in_n_embd < 32u || (in_n_embd % 32u) != 0u ||
                            in_ff_dim < 32u || (in_ff_dim % 32u) != 0u) {
                            if (assigned) {
                                std::fprintf(
                                    stderr,
                                    "accord-expert-worker: layer %u Hexagon MUL_MAT_ID requires n_embd and ff_dim >= 32 and %% 32 == 0 "
                                    "(n_embd=%u, ff_dim=%u)\n",
                                    l, in_n_embd, in_ff_dim);
                                return kAcrdErrInvalidArg;
                            }
                            mark_unassigned_unsupported();
                            continue;
                        }
                    }

                    const uint64_t g_row = static_cast<uint64_t>(ggml_row_size(gt, static_cast<int64_t>(in_n_embd)));
                    const uint64_t u_row = no_gate
                        ? 0ull
                        : static_cast<uint64_t>(ggml_row_size(ut, static_cast<int64_t>(in_n_embd)));
                    const uint64_t d_row = static_cast<uint64_t>(ggml_row_size(dt, static_cast<int64_t>(in_ff_dim)));

                    if (g_row == 0 || (!no_gate && u_row == 0) || d_row == 0) {
                        if (assigned) {
                            return kAcrdErrInvalidArg;
                        }
                        mark_unassigned_unsupported();
                        continue;
                    }
                    const uint64_t g_bytes = g_row * static_cast<uint64_t>(in_ff_dim);
                    const uint64_t u_bytes = u_row * static_cast<uint64_t>(in_ff_dim);
                    const uint64_t d_bytes = d_row * static_cast<uint64_t>(in_n_embd);
                    if (g_bytes > (std::numeric_limits<uint32_t>::max)() ||
                        u_bytes > (std::numeric_limits<uint32_t>::max)() ||
                        d_bytes > (std::numeric_limits<uint32_t>::max)()) {
                        if (assigned) {
                            return kAcrdErrInvalidArg;
                        }
                        mark_unassigned_unsupported();
                        continue;
                    }

                    LayerConfig lc;
                    lc.gate_type = gt;
                    lc.up_type = ut;
                    lc.down_type = dt;
                    lc.act_type = act_type;
                    lc.swiglu_clamp_f16 = clamp_f16;
                    lc.swiglu_clamp_limit = clamp_limit;
                    lc.gate_bytes = static_cast<uint32_t>(g_bytes);
                    lc.up_bytes = static_cast<uint32_t>(u_bytes);
                    lc.down_bytes = static_cast<uint32_t>(d_bytes);
                    lc.format_supported = true;
                    candidate_layers[l] = lc;
                }
                active_layers = &candidate_layers;
            }

            // Phase 2: Budget check on exact per-layer 3D slab byte sizes BEFORE mutating state.
            if (is_reset) {
                bool can_reuse_plan = false;
                if (keep_existing && has_plan &&
                    n_layers == in_n_layers && n_experts == in_n_experts &&
                    n_embd == in_n_embd && ff_dim == in_ff_dim &&
                    layer_cfgs.size() == candidate_layers.size() &&
                    layers.size() == in_n_layers) {
                    if (has_hash_flag) {
                        can_reuse_plan = has_model_hash &&
                                         !is_all_zero_hash(model_hash_32) &&
                                         std::memcmp(model_hash, model_hash_32, 32u) == 0;
                    } else {
                        can_reuse_plan = !has_model_hash;
                    }
                }

                enum class LayerAction : uint8_t { Empty, InPlace, Grow, Fresh };
                std::vector<LayerAction> actions(in_n_layers, LayerAction::Empty);
                std::vector<uint64_t> layer_ests(in_n_layers, 0ull);
                uint64_t total_target_bytes = 0;

                const bool whole_slab = requires_whole_slab_upload();
                auto can_grow_from_old = [&](uint32_t l) noexcept -> bool {
                    if (whole_slab) {
                        return false;
                    }
                    if (use_mmap_slabs) {
                        return can_copy_from_mmap_slab(layers[l]) &&
                               has_loaded_overlap(layers[l], layer_experts[l]);
                    }
                    return layers[l].buf != nullptr &&
                           has_loaded_overlap(layers[l], layer_experts[l]);
                };

                for (uint32_t l = 0; l < in_n_layers; ++l) {
                    const uint32_t new_cnt = static_cast<uint32_t>(layer_experts[l].size());
                    if (new_cnt == 0u) {
                        actions[l] = LayerAction::Empty;
                        layer_ests[l] = 0ull;
                        continue;
                    }
                    const bool reuse_l = can_reuse_plan && layer_cfgs[l].matches_spec(candidate_layers[l]);
                    uint64_t layer_est = 0;
                    if (reuse_l && layers[l].buf != nullptr && new_cnt <= layers[l].capacity) {
                        bool can_keep_inplace = true;
                        if (whole_slab) {
                            // Whole-slab backends (OpenCL GGML_OPENCL_SOA_Q) cannot partially overwrite
                            // an uploaded slab; reuse in-place only if all requested experts are already
                            // loaded in the finalized device slab (0-second reconnect).
                            can_keep_inplace = layers[l].slab_uploaded && !layers[l].slab_dirty;
                            if (can_keep_inplace) {
                                for (const uint16_t eid : layer_experts[l]) {
                                    const int32_t old_s = layers[l].expert_to_slot[eid];
                                    if (old_s < 0 || layers[l].slot_loaded[static_cast<size_t>(old_s)] == 0u) {
                                        can_keep_inplace = false;
                                        break;
                                    }
                                }
                            }
                        } else if (use_mmap_slabs) {
                            // Read-only mmap slabs cannot be mutated in-place; reuse unchanged/subset layers
                            // at zero cost when all requested experts are already loaded in the finalized slab.
                            can_keep_inplace = can_copy_from_mmap_slab(layers[l]);
                            if (can_keep_inplace) {
                                for (const uint16_t eid : layer_experts[l]) {
                                    const int32_t old_s = layers[l].expert_to_slot[eid];
                                    if (old_s < 0 || layers[l].slot_loaded[static_cast<size_t>(old_s)] == 0u) {
                                        can_keep_inplace = false;
                                        break;
                                    }
                                }
                            }
                        } else if (backend_name == "hexagon" && layers[l].slab_evaluated) {
                            // Hexagon repacks weight slabs in-place on first graph_compute (HTP_TENSOR_TILED).
                            // Reuse in-place for 0-byte reconnects when all requested experts are already loaded;
                            // otherwise migrate via Grow (which unpacks kept experts via get_tensor into a fresh slab).
                            for (const uint16_t eid : layer_experts[l]) {
                                const int32_t old_s = layers[l].expert_to_slot[eid];
                                if (old_s < 0 || layers[l].slot_loaded[static_cast<size_t>(old_s)] == 0u) {
                                    can_keep_inplace = false;
                                    break;
                                }
                            }
                        }
                        if (can_keep_inplace) {
                            actions[l] = LayerAction::InPlace;
                            layer_est = layers[l].alloc_bytes;
                        } else {
                            // On --mmap-slabs and direct-slice/Hexagon backends, Grow copies kept loaded
                            // experts from the old slab into a fresh tightly-sized slab so only newly
                            // added experts need wire transfer.
                            actions[l] = can_grow_from_old(l) ? LayerAction::Grow : LayerAction::Fresh;
                            layer_est = estimate_layer_slab_alloc_bytes(
                                in_n_embd, in_ff_dim, candidate_layers[l], new_cnt);
                            if (layer_est == 0ull) {
                                return kAcrdErrInvalidArg;
                            }
                        }
                    } else {
                        actions[l] = (reuse_l && can_grow_from_old(l)) ? LayerAction::Grow : LayerAction::Fresh;
                        layer_est = estimate_layer_slab_alloc_bytes(
                            in_n_embd, in_ff_dim, candidate_layers[l], new_cnt);
                        if (layer_est == 0ull) {
                            return kAcrdErrInvalidArg;
                        }
                    }
                    if (total_target_bytes > (std::numeric_limits<uint64_t>::max)() - layer_est) {
                        return kAcrdErrOom;
                    }
                    layer_ests[l] = layer_est;
                    total_target_bytes += layer_est;
                }

                // Budget-pressure compaction: if keeping shrunk layers InPlace retains evicted dead slots
                // that push total_target_bytes past max_ram_bytes (e.g. a 1-expert shift on a full-budget
                // worker), compact shrunk InPlace layers to their exact new_cnt size BEFORE enforcing the
                // budget cap. Unchanged layers stay InPlace untouched; compacted layers migrate kept
                // experts locally (zero network re-transfer on direct-slice, Hexagon, and --mmap-slabs).
                if (total_target_bytes > max_ram_bytes && can_reuse_plan) {
                    struct CompactCandidate {
                        uint32_t layer_id = 0u;
                        uint32_t new_cnt = 0u;
                        uint64_t compact_est = 0ull;
                        uint64_t savings = 0ull;
                    };
                    std::vector<CompactCandidate> candidates;
                    for (uint32_t l = 0; l < in_n_layers; ++l) {
                        if (actions[l] != LayerAction::InPlace) {
                            continue;
                        }
                        const uint32_t new_cnt = static_cast<uint32_t>(layer_experts[l].size());
                        if (new_cnt == 0u || new_cnt >= layers[l].capacity) {
                            continue;
                        }
                        const uint64_t compact_est = estimate_layer_slab_alloc_bytes(
                            in_n_embd, in_ff_dim, candidate_layers[l], new_cnt);
                        if (compact_est == 0ull || compact_est >= layer_ests[l]) {
                            continue;
                        }
                        candidates.push_back(CompactCandidate{
                            l,
                            new_cnt,
                            compact_est,
                            layer_ests[l] - compact_est,
                        });
                    }
                    std::sort(candidates.begin(), candidates.end(), [](const CompactCandidate& a, const CompactCandidate& b) {
                        if (a.savings != b.savings) return a.savings > b.savings;
                        if (a.new_cnt != b.new_cnt) return a.new_cnt < b.new_cnt;
                        return a.layer_id < b.layer_id;
                    });
                    for (const CompactCandidate& c : candidates) {
                        if (total_target_bytes <= max_ram_bytes) {
                            break;
                        }
                        actions[c.layer_id] = can_grow_from_old(c.layer_id)
                            ? LayerAction::Grow
                            : LayerAction::Fresh;
                        total_target_bytes -= c.savings;
                        layer_ests[c.layer_id] = c.compact_est;
                    }
                }

                if (total_target_bytes > max_ram_bytes) {
                    std::fprintf(
                        stderr,
                        "accord-expert-worker: assign requires %.2f MiB (3D slabs), exceeds budget %.2f MiB "
                        "(existing state preserved)\n",
                        static_cast<double>(total_target_bytes) / static_cast<double>(kMiB),
                        static_cast<double>(max_ram_bytes) / static_cast<double>(kMiB));
                    return kAcrdErrOom;
                }

                std::vector<int32_t> pinned_sessions(in_n_layers, -1);
                if (can_reuse_plan) {
                    for (uint32_t l = 0; l < in_n_layers; ++l) {
                        if ((actions[l] == LayerAction::InPlace || actions[l] == LayerAction::Grow) &&
                            layers[l].capacity > 0u && layers[l].session_idx < sessions.size()) {
                            pinned_sessions[l] = static_cast<int32_t>(layers[l].session_idx);
                        }
                    }
                }
                const std::vector<uint32_t> target_session_idx =
                    accord_llama_wrapper::assign_layers_to_sessions(
                        static_cast<uint32_t>(sessions.size()),
                        layer_ests,
                        pinned_sessions);

                auto populate_new_slab = [&](uint32_t l, LayerArena& dst_la, bool copy_from_old) -> bool {
                    const uint32_t new_cnt = static_cast<uint32_t>(layer_experts[l].size());
                    if (!allocate_layer_slab(
                            in_n_embd, in_ff_dim, in_n_experts, candidate_layers[l], new_cnt, dst_la, l,
                            target_session_idx[l])) {
                        return false;
                    }
                    const uint64_t payload_per_exp = candidate_layers[l].payload_bytes_per_expert();
                    for (uint32_t s = 0; s < new_cnt; ++s) {
                        const uint16_t eid = layer_experts[l][s];
                        const int32_t slot = static_cast<int32_t>(s);
                        dst_la.expert_to_slot[eid] = slot;
                        dst_la.slot_to_expert[s] = static_cast<int32_t>(eid);
                        ++dst_la.assigned_count;
                        if (copy_from_old && static_cast<size_t>(eid) < layers[l].expert_to_slot.size()) {
                            const int32_t old_slot = layers[l].expert_to_slot[eid];
                            if (old_slot >= 0 && static_cast<size_t>(old_slot) < layers[l].slot_loaded.size() &&
                                layers[l].slot_loaded[static_cast<size_t>(old_slot)] != 0u) {
                                if (use_mmap_slabs) {
                                    std::string copy_err;
                                    if (!copy_loaded_expert_from_mmap_to_mmap(
                                            dst_la,
                                            s,
                                            layers[l],
                                            static_cast<uint32_t>(old_slot),
                                            candidate_layers[l],
                                            copy_err)) {
                                        std::fprintf(
                                            stderr,
                                            "accord-expert-worker: mmap slab migrate copy failed (L%u, E%u): %s\n",
                                            l, static_cast<unsigned>(eid), copy_err.c_str());
                                        dst_la.release();
                                        return false;
                                    }
                                } else {
                                    copy_loaded_expert_between_slabs(
                                        dst_la, slot, layers[l], old_slot, candidate_layers[l]);
                                }
                                dst_la.slot_loaded[s] = 1u;
                                ++dst_la.loaded_count;
                                dst_la.loaded_payload_bytes += payload_per_exp;
                            }
                        }
                    }
                    return true;
                };

                if (can_reuse_plan) {
                    // Phase 3a: Evict all Empty layers and old Fresh slabs FIRST so unreferenced
                    // memory, Metal mapped buffers, and backing files are reclaimed before allocating
                    // replacement slabs.
                    for (uint32_t l = 0; l < in_n_layers; ++l) {
                        if (actions[l] == LayerAction::Empty) {
                            layers[l].release();
                            layers[l].expert_to_slot.assign(in_n_experts, -1);
                        } else if (actions[l] == LayerAction::Fresh) {
                            layers[l].release();
                        }
                    }

                    // Phase 3b: Migrate Grow layers one layer at a time, releasing each old slab
                    // immediately upon swap so transient peak stays bounded to 1 layer slab.
                    for (uint32_t l = 0; l < in_n_layers; ++l) {
                        if (actions[l] != LayerAction::Grow) {
                            continue;
                        }
                        LayerArena dst_la;
                        if (!populate_new_slab(l, dst_la, /*copy_from_old=*/true)) {
                            clear_plan();
                            return kAcrdErrOom;
                        }
                        layers[l] = std::move(dst_la);
                    }

                    // Phase 3c: Allocate Fresh layers now that all replaced/empty slabs are freed.
                    for (uint32_t l = 0; l < in_n_layers; ++l) {
                        if (actions[l] != LayerAction::Fresh) {
                            continue;
                        }
                        LayerArena dst_la;
                        if (!populate_new_slab(l, dst_la, /*copy_from_old=*/false)) {
                            clear_plan();
                            return kAcrdErrOom;
                        }
                        layers[l] = std::move(dst_la);
                    }

                    // Phase 3d: In-place KEEP_EXISTING updates (0 bytes allocated, 0 bytes copied).
                    std::vector<uint8_t> keep_mark(in_n_experts, 0u);
                    for (uint32_t l = 0; l < in_n_layers; ++l) {
                        if (actions[l] != LayerAction::InPlace) {
                            continue;
                        }
                        LayerArena& la = layers[l];
                        const uint64_t payload_per_exp = candidate_layers[l].payload_bytes_per_expert();
                        for (const uint16_t eid : layer_experts[l]) {
                            keep_mark[eid] = 1u;
                        }
                        for (uint32_t s = 0; s < la.capacity; ++s) {
                            const int32_t old_e = la.slot_to_expert[s];
                            if (old_e >= 0 && keep_mark[static_cast<size_t>(old_e)] == 0u) {
                                la.expert_to_slot[static_cast<size_t>(old_e)] = -1;
                                if (la.slot_loaded[s] != 0u) {
                                    la.slot_loaded[s] = 0u;
                                    --la.loaded_count;
                                    la.loaded_payload_bytes -= payload_per_exp;
                                }
                                la.slot_to_expert[s] = -1;
                                la.free_slots.push_back(static_cast<int32_t>(s));
                                --la.assigned_count;
                            }
                        }
                        for (const uint16_t eid : layer_experts[l]) {
                            if (la.expert_to_slot[eid] < 0) {
                                const int32_t s = la.free_slots.back();
                                la.free_slots.pop_back();
                                la.expert_to_slot[eid] = s;
                                la.slot_to_expert[static_cast<size_t>(s)] = static_cast<int32_t>(eid);
                                la.slot_loaded[static_cast<size_t>(s)] = 0u;
                                ++la.assigned_count;
                            }
                        }
                        for (const uint16_t eid : layer_experts[l]) {
                            keep_mark[eid] = 0u;
                        }
                    }
                } else {
                    if (has_plan && planned_bytes > 0ull) {
                        // Non-reusable RESET (model switch, geometry change, or KEEP_EXISTING unset):
                        // free existing slabs upfront BEFORE allocating new slabs so peak RAM/VRAM never
                        // doubles to (old + new) and triggers iOS Jetsam or Linux OOM-killer.
                        clear_plan();
                    }
                    std::vector<LayerArena> staged_slabs(in_n_layers);
                    for (uint32_t l = 0; l < in_n_layers; ++l) {
                        if (actions[l] == LayerAction::Empty) {
                            staged_slabs[l].expert_to_slot.assign(in_n_experts, -1);
                            continue;
                        }
                        if (!populate_new_slab(l, staged_slabs[l], /*copy_from_old=*/false)) {
                            staged_slabs.clear();
                            return kAcrdErrOom;
                        }
                    }
                    layers = std::move(staged_slabs);
                }

                layer_cfgs = std::move(candidate_layers);
                plan_epoch = in_plan_epoch;
                n_layers = in_n_layers;
                n_experts = in_n_experts;
                n_embd = in_n_embd;
                ff_dim = in_ff_dim;
                if (has_hash_flag && model_hash_32 != nullptr && !is_all_zero_hash(model_hash_32)) {
                    std::memcpy(model_hash, model_hash_32, 32u);
                    has_model_hash = true;
                } else {
                    std::memset(model_hash, 0, sizeof(model_hash));
                    has_model_hash = false;
                }
                has_plan = true;

                // Finalize any compacted/migrated --mmap-slabs layers whose slots are already
                // 100% populated from the previous plan (all old/evicted slabs are already freed,
                // so total_finalized_mmap_bytes() reflects the post-eviction footprint).
                if (use_mmap_slabs) {
                    for (uint32_t l = 0; l < n_layers; ++l) {
                        const LayerArena& la = layers[l];
                        if (la.is_mmap_slab && !la.mmap_finalized &&
                            la.assigned_count > 0u && la.loaded_count == la.assigned_count) {
                            if (!finalize_mmap_layer_slab(l)) {
                                clear_plan();
                                return kAcrdErrRuntime;
                            }
                        }
                    }
                }

                // Optional local SSD restore for slots still missing after RAM-level reuse.
                if (keep_existing && has_model_hash && disk_cache.enabled()) {
                    struct RestoreCleanupGuard {
                        ExpertWorkerEngine* eng;
                        ~RestoreCleanupGuard() noexcept {
                            std::vector<uint8_t>().swap(eng->restore_gate_buf);
                            std::vector<uint8_t>().swap(eng->restore_up_buf);
                            std::vector<uint8_t>().swap(eng->restore_down_buf);
                            eng->recompute_plan_totals();
                        }
                    } restore_guard{ this };

                    const auto restore_t0 = std::chrono::steady_clock::now();
                    uint32_t disk_restored = 0u;
                    uint64_t disk_restored_bytes = 0ull;

                    // On whole-slab backends (OpenCL), cap simultaneously retained partially-restored
                    // host staging buffers to avoid doubling RSS on partial cache hits.
                    constexpr uint32_t kMaxRetainedPartialStagedLayers = 1u;
                    constexpr uint64_t kMaxRetainedPartialStagedBytes = 256ull * kMiB;
                    uint32_t retained_partial_layers = 0u;
                    uint64_t retained_partial_bytes = 0ull;
                    std::vector<uint32_t> layer_restored_slots;

                    for (uint32_t l = 0; l < n_layers; ++l) {
                        LayerArena& la = layers[l];
                        if (la.assigned_count == 0u || la.loaded_count == la.assigned_count) {
                            continue;
                        }
                        if (whole_slab && la.slab_uploaded) {
                            continue;
                        }
                        if (use_mmap_slabs && la.mmap_finalized) {
                            continue;
                        }
                        const LayerConfig& lc = layer_cfgs[l];
                        const bool no_gate = (lc.act_type == ACRD_EXPERT_ACT_SILU_NO_GATE);
                        const uint64_t payload_per_exp = lc.payload_bytes_per_expert();
                        const uint64_t layer_stage_bytes = whole_slab
                            ? (static_cast<uint64_t>(ggml_nbytes(la.gate_3d)) +
                               (no_gate ? 0ull : static_cast<uint64_t>(ggml_nbytes(la.up_3d))) +
                               static_cast<uint64_t>(ggml_nbytes(la.down_3d)))
                            : 0ull;

                        if (whole_slab) {
                            uint32_t unloaded_cnt = 0u;
                            uint32_t fast_hits = 0u;
                            for (uint32_t s = 0; s < la.capacity; ++s) {
                                const int32_t eid = la.slot_to_expert[s];
                                if (eid < 0 || la.slot_loaded[s] != 0u) {
                                    continue;
                                }
                                ++unloaded_cnt;
                                if (disk_cache.has_entry_fast(make_cache_key(l, static_cast<uint16_t>(eid)))) {
                                    ++fast_hits;
                                }
                            }
                            if (fast_hits == 0u) {
                                continue;
                            }
                            const bool predicted_full = (fast_hits == unloaded_cnt);
                            const bool can_retain_partial =
                                (retained_partial_layers < kMaxRetainedPartialStagedLayers) &&
                                (layer_stage_bytes <= kMaxRetainedPartialStagedBytes) &&
                                (retained_partial_bytes <= kMaxRetainedPartialStagedBytes - layer_stage_bytes);
                            if (!predicted_full && !can_retain_partial) {
                                continue;
                            }
                        }

                        layer_restored_slots.clear();
                        bool layer_stage_oom = false;

                        for (uint32_t s = 0; s < la.capacity; ++s) {
                            const int32_t eid = la.slot_to_expert[s];
                            if (eid < 0 || la.slot_loaded[s] != 0u) {
                                continue;
                            }
                            const ExpertCacheKey key = make_cache_key(l, static_cast<uint16_t>(eid));
                            if (!disk_cache.get(key, restore_gate_buf, restore_up_buf, restore_down_buf)) {
                                continue;
                            }

                            const size_t s_idx = static_cast<size_t>(s);
                            const size_t gate_off = s_idx * static_cast<size_t>(lc.gate_bytes);
                            const size_t up_off = s_idx * static_cast<size_t>(lc.up_bytes);
                            const size_t down_off = s_idx * static_cast<size_t>(lc.down_bytes);

                            if (whole_slab) {
                                const bool need_g = la.gate_stage.empty();
                                const bool need_u = (!no_gate && la.up_stage.empty());
                                const bool need_d = la.down_stage.empty();
                                if (need_g || need_u || need_d) {
                                    try {
                                        std::vector<uint8_t> tmp_g;
                                        std::vector<uint8_t> tmp_u;
                                        std::vector<uint8_t> tmp_d;
                                        if (need_g) tmp_g.assign(ggml_nbytes(la.gate_3d), 0u);
                                        if (need_u) tmp_u.assign(ggml_nbytes(la.up_3d), 0u);
                                        if (need_d) tmp_d.assign(ggml_nbytes(la.down_3d), 0u);
                                        if (need_g) la.gate_stage.swap(tmp_g);
                                        if (need_u) la.up_stage.swap(tmp_u);
                                        if (need_d) la.down_stage.swap(tmp_d);
                                    } catch (const std::bad_alloc&) {
                                        layer_stage_oom = true;
                                        break;
                                    }
                                }
                                if (lc.gate_bytes > 0u) {
                                    std::memcpy(la.gate_stage.data() + gate_off, restore_gate_buf.data(), lc.gate_bytes);
                                }
                                if (!no_gate && lc.up_bytes > 0u) {
                                    std::memcpy(la.up_stage.data() + up_off, restore_up_buf.data(), lc.up_bytes);
                                }
                                if (lc.down_bytes > 0u) {
                                    std::memcpy(la.down_stage.data() + down_off, restore_down_buf.data(), lc.down_bytes);
                                }
                                la.slab_dirty = true;
                            } else if (use_mmap_slabs && la.is_mmap_slab) {
                                std::string mmap_err;
                                if (!write_expert_to_mmap_slab(
                                        la,
                                        s,
                                        lc,
                                        restore_gate_buf.data(),
                                        no_gate ? nullptr : restore_up_buf.data(),
                                        restore_down_buf.data(),
                                        mmap_err)) {
                                    std::fprintf(stderr,
                                                 "accord-expert-worker: disk-cache mmap write failed (L%u, E%d): %s\n",
                                                 l, eid, mmap_err.c_str());
                                    clear_plan();
                                    return kAcrdErrRuntime;
                                }
                            } else {
                                if (lc.gate_bytes > 0u) {
                                    ggml_backend_tensor_set(la.gate_3d, restore_gate_buf.data(), gate_off, lc.gate_bytes);
                                }
                                if (!no_gate && lc.up_bytes > 0u) {
                                    ggml_backend_tensor_set(la.up_3d, restore_up_buf.data(), up_off, lc.up_bytes);
                                }
                                if (lc.down_bytes > 0u) {
                                    ggml_backend_tensor_set(la.down_3d, restore_down_buf.data(), down_off, lc.down_bytes);
                                }
                            }

                            la.slot_loaded[s] = 1u;
                            ++la.loaded_count;
                            la.loaded_payload_bytes += payload_per_exp;
                            ++disk_restored;
                            disk_restored_bytes += payload_per_exp;
                            if (whole_slab) {
                                layer_restored_slots.push_back(s);
                            }
                        }

                        if (whole_slab) {
                            auto rollback_whole_slab_layer = [&]() noexcept {
                                for (const uint32_t rs : layer_restored_slots) {
                                    if (la.slot_loaded[rs] != 0u) {
                                        la.slot_loaded[rs] = 0u;
                                        --la.loaded_count;
                                        la.loaded_payload_bytes -= payload_per_exp;
                                        --disk_restored;
                                        disk_restored_bytes -= payload_per_exp;
                                    }
                                }
                                la.free_staging();
                                la.slab_dirty = false;
                            };

                            if (layer_stage_oom) {
                                rollback_whole_slab_layer();
                            } else if (la.slab_dirty && la.loaded_count == la.assigned_count) {
                                if (!flush_layer_slab(l)) {
                                    return kAcrdErrRuntime;
                                }
                            } else if (la.slab_dirty) {
                                const bool can_retain_now =
                                    (retained_partial_layers < kMaxRetainedPartialStagedLayers) &&
                                    (layer_stage_bytes <= kMaxRetainedPartialStagedBytes) &&
                                    (retained_partial_bytes <= kMaxRetainedPartialStagedBytes - layer_stage_bytes);
                                if (can_retain_now) {
                                    ++retained_partial_layers;
                                    retained_partial_bytes += layer_stage_bytes;
                                } else {
                                    rollback_whole_slab_layer();
                                }
                            }
                        } else if (use_mmap_slabs && la.is_mmap_slab && !la.mmap_finalized &&
                                   la.loaded_count == la.assigned_count) {
                            if (!finalize_mmap_layer_slab(l)) {
                                clear_plan();
                                return kAcrdErrRuntime;
                            }
                        }
                    }

                    recompute_plan_totals();

                    if (disk_restored > 0u) {
                        const double secs =
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - restore_t0).count();
                        std::fprintf(
                            stderr,
                            "accord-expert-worker: restored %u/%u experts (%.2f GiB) from disk cache in %.2fs\n",
                            disk_restored,
                            total_assigned,
                            static_cast<double>(disk_restored_bytes) / static_cast<double>(kGiB),
                            secs);
                        std::fflush(stderr);
                    }
                } else {
                    recompute_plan_totals();
                }
            } else {
                // Incremental assign (!RESET): check budget for any growing layer slabs before mutating.
                const bool whole_slab = requires_whole_slab_upload();
                std::vector<uint8_t> needs_grow(n_layers, 0u);
                std::vector<uint64_t> inc_layer_ests(n_layers, 0ull);
                std::vector<int32_t> inc_pinned_sessions(n_layers, -1);
                uint64_t total_target_bytes = 0;

                for (uint32_t l = 0; l < n_layers; ++l) {
                    const uint32_t add_cnt = static_cast<uint32_t>(layer_experts[l].size());
                    const LayerArena& la = layers[l];
                    uint64_t layer_est = la.alloc_bytes;
                    if (la.capacity > 0u && la.session_idx < sessions.size()) {
                        inc_pinned_sessions[l] = static_cast<int32_t>(la.session_idx);
                    }
                    if (add_cnt > 0u) {
                        if (whole_slab && (la.slab_uploaded || la.loaded_count > 0u || la.slab_dirty)) {
                            std::fprintf(
                                stderr,
                                "accord-expert-worker: incremental (!RESET) assign cannot modify already-loaded "
                                "whole-slab layer %u; use RESET | KEEP_EXISTING so missing_bitmap reflects all slots\n",
                                l);
                            return kAcrdErrInvalidArg;
                        }
                        if (use_mmap_slabs && (la.mmap_finalized || la.loaded_count > 0u)) {
                            std::fprintf(
                                stderr,
                                "accord-expert-worker: incremental (!RESET) assign cannot modify already-loaded/finalized "
                                "mmap slab layer %u; use RESET | KEEP_EXISTING\n",
                                l);
                            return kAcrdErrInvalidArg;
                        }
                        const uint32_t new_total = la.assigned_count + add_cnt;
                        const bool has_slab = la.is_mmap_slab
                            ? (la.mmap_finalized ? (la.buf != nullptr) : la.mmap_file.is_open_for_write())
                            : (la.buf != nullptr);
                        if (!has_slab || new_total > la.capacity ||
                            (backend_name == "hexagon" && la.slab_evaluated)) {
                            needs_grow[l] = 1u;
                            layer_est = estimate_layer_slab_alloc_bytes(n_embd, ff_dim, (*active_layers)[l], new_total);
                            if (layer_est == 0ull) {
                                return kAcrdErrInvalidArg;
                            }
                        }
                    }
                    if (total_target_bytes > (std::numeric_limits<uint64_t>::max)() - layer_est) {
                        return kAcrdErrOom;
                    }
                    inc_layer_ests[l] = layer_est;
                    total_target_bytes += layer_est;
                }

                if (total_target_bytes > max_ram_bytes) {
                    std::fprintf(
                        stderr,
                        "accord-expert-worker: incremental assign requires %.2f MiB, exceeds budget %.2f MiB "
                        "(existing state preserved)\n",
                        static_cast<double>(total_target_bytes) / static_cast<double>(kMiB),
                        static_cast<double>(max_ram_bytes) / static_cast<double>(kMiB));
                    return kAcrdErrOom;
                }

                const std::vector<uint32_t> inc_target_session_idx =
                    accord_llama_wrapper::assign_layers_to_sessions(
                        static_cast<uint32_t>(sessions.size()),
                        inc_layer_ests,
                        inc_pinned_sessions);

                std::vector<LayerArena> staged_slabs(n_layers);
                for (uint32_t l = 0; l < n_layers; ++l) {
                    if (needs_grow[l] == 0u) continue;
                    const LayerArena& old_la = layers[l];
                    const uint32_t add_cnt = static_cast<uint32_t>(layer_experts[l].size());
                    const uint32_t new_total = old_la.assigned_count + add_cnt;
                    if (!allocate_layer_slab(
                            n_embd, ff_dim, n_experts, layer_cfgs[l], new_total, staged_slabs[l], l,
                            inc_target_session_idx[l])) {
                        return kAcrdErrOom;
                    }
                    LayerArena& dst_la = staged_slabs[l];
                    const uint64_t payload_per_exp = layer_cfgs[l].payload_bytes_per_expert();
                    uint32_t dst_idx = 0;
                    for (uint32_t s = 0; s < old_la.capacity; ++s) {
                        const int32_t old_e = old_la.slot_to_expert[s];
                        if (old_e < 0) continue;
                        const int32_t dst_slot = static_cast<int32_t>(dst_idx);
                        dst_la.expert_to_slot[static_cast<size_t>(old_e)] = dst_slot;
                        dst_la.slot_to_expert[dst_idx] = old_e;
                        ++dst_la.assigned_count;
                        if (!whole_slab && !use_mmap_slabs && old_la.slot_loaded[s] != 0u) {
                            copy_loaded_expert_between_slabs(
                                dst_la, dst_slot, old_la, static_cast<int32_t>(s), layer_cfgs[l]);
                            dst_la.slot_loaded[dst_idx] = 1u;
                            ++dst_la.loaded_count;
                            dst_la.loaded_payload_bytes += payload_per_exp;
                        }
                        ++dst_idx;
                    }
                    for (const uint16_t eid : layer_experts[l]) {
                        const int32_t dst_slot = static_cast<int32_t>(dst_idx);
                        dst_la.expert_to_slot[eid] = dst_slot;
                        dst_la.slot_to_expert[dst_idx] = static_cast<int32_t>(eid);
                        dst_la.slot_loaded[dst_idx] = 0u;
                        ++dst_la.assigned_count;
                        ++dst_idx;
                    }
                }

                // Atomic commit for incremental assign.
                for (uint32_t l = 0; l < n_layers; ++l) {
                    if (needs_grow[l] != 0u) {
                        layers[l] = std::move(staged_slabs[l]);
                    } else if (!layer_experts[l].empty()) {
                        LayerArena& la = layers[l];
                        for (const uint16_t eid : layer_experts[l]) {
                            const int32_t s = la.free_slots.back();
                            la.free_slots.pop_back();
                            la.expert_to_slot[eid] = s;
                            la.slot_to_expert[static_cast<size_t>(s)] = static_cast<int32_t>(eid);
                            la.slot_loaded[static_cast<size_t>(s)] = 0u;
                            ++la.assigned_count;
                        }
                    }
                }
                recompute_plan_totals();
            }

            uint32_t reused = 0;
            if (keep_existing) {
                for (size_t i = 0; i < n_assignments; ++i) {
                    const auto& a = assignments[i];
                    const LayerArena& la = layers[a.layer_id];
                    const int32_t slot = la.expert_to_slot[a.expert_id];
                    if (slot >= 0 && la.slot_loaded[static_cast<size_t>(slot)] != 0u) {
                        ++reused;
                    } else {
                        out_missing_bitmap[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
                    }
                }
            }

            invalidate_graph_cache();
            if (sessions.size() > 1u) {
                log_session_assignment_summary();
            }
            *out_total_assigned = total_assigned;
            *out_allocated_bytes = planned_bytes;
            *out_reused_count = reused;
            return kAcrdOk;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "accord-expert-worker: on_assign exception: %s\n", e.what());
            return kAcrdErrRuntime;
        } catch (...) {
            return kAcrdErrRuntime;
        }
    }

    int32_t handle_load(
        uint64_t in_plan_epoch,
        uint32_t flags,
        const acrd_expert_load_item_t* items,
        size_t n_items,
        uint32_t* out_total_loaded,
        uint64_t* out_loaded_bytes) noexcept {
        try {
            if (!out_total_loaded || !out_loaded_bytes) {
                return kAcrdErrInvalidArg;
            }
            if (!has_plan || in_plan_epoch != plan_epoch) {
                std::fprintf(stderr, "accord-expert-worker: on_load plan_epoch mismatch\n");
                return kAcrdErrInvalidArg;
            }
            if (n_items > 0 && items == nullptr) {
                return kAcrdErrInvalidArg;
            }

            const bool whole_slab = requires_whole_slab_upload();
            const bool is_final = (flags & ACRD_EXPERT_LOAD_FLAG_FINAL) != 0u;

            // Validate every item first so malformed batches reject cleanly without mutating any slot.
            std::vector<uint64_t> batch_keys;
            if (whole_slab && n_items > 1u) {
                batch_keys.reserve(n_items);
            }
            for (size_t i = 0; i < n_items; ++i) {
                const auto& it = items[i];
                if (it.extra_len != 0u) {
                    std::fprintf(stderr, "accord-expert-worker: rejecting extra_len=%u != 0\n", it.extra_len);
                    return kAcrdErrInvalidArg;
                }
                if (it.layer_id >= n_layers || it.expert_id >= n_experts) {
                    return kAcrdErrInvalidArg;
                }
                const LayerConfig& lc = layer_cfgs[it.layer_id];
                if (!lc.format_supported) {
                    std::fprintf(stderr, "accord-expert-worker: on_load targets unsupported-format layer %u\n",
                                 static_cast<unsigned>(it.layer_id));
                    return kAcrdErrInvalidArg;
                }
                const LayerArena& la = layers[it.layer_id];
                const int32_t slot = la.expert_to_slot[it.expert_id];
                const bool backing_ready = la.is_mmap_slab
                    ? (!la.mmap_finalized && la.mmap_file.is_open_for_write())
                    : (la.buf != nullptr);
                if (la.is_mmap_slab && la.mmap_finalized) {
                    std::fprintf(stderr,
                                 "accord-expert-worker: cannot write into finalized read-only mmap slab (L%u)\n",
                                 static_cast<unsigned>(it.layer_id));
                    return kAcrdErrInvalidArg;
                }
                if (slot < 0 || static_cast<uint32_t>(slot) >= la.capacity ||
                    !backing_ready || !la.gate_3d || !la.down_3d) {
                    std::fprintf(stderr, "accord-expert-worker: on_load unassigned (L%u, E%u)\n",
                                 static_cast<unsigned>(it.layer_id), static_cast<unsigned>(it.expert_id));
                    return kAcrdErrInvalidArg;
                }
                const bool no_gate = (lc.act_type == ACRD_EXPERT_ACT_SILU_NO_GATE);
                if (!no_gate && !la.up_3d) {
                    return kAcrdErrRuntime;
                }
                if (it.gate_len != lc.gate_bytes || it.up_len != lc.up_bytes || it.down_len != lc.down_bytes) {
                    std::fprintf(
                        stderr,
                        "accord-expert-worker: on_load byte-size mismatch on (L%u, E%u): "
                        "got (%u, %u, %u), expected (%u, %u, %u)\n",
                        static_cast<unsigned>(it.layer_id), static_cast<unsigned>(it.expert_id),
                        it.gate_len, it.up_len, it.down_len,
                        lc.gate_bytes, lc.up_bytes, lc.down_bytes);
                    return kAcrdErrInvalidArg;
                }
                if (whole_slab && la.slab_uploaded) {
                    std::fprintf(stderr,
                                 "accord-expert-worker: cannot partially reload already-uploaded OpenCL slab (L%u)\n",
                                 static_cast<unsigned>(it.layer_id));
                    return kAcrdErrInvalidArg;
                }
                if (backend_name == "hexagon" && la.slab_evaluated) {
                    std::fprintf(stderr,
                                 "accord-expert-worker: cannot partially overwrite already-evaluated tiled Hexagon slab (L%u)\n",
                                 static_cast<unsigned>(it.layer_id));
                    return kAcrdErrInvalidArg;
                }
                if (la.gate_3d->nb[2] != static_cast<size_t>(lc.gate_bytes) ||
                    (!no_gate && la.up_3d->nb[2] != static_cast<size_t>(lc.up_bytes)) ||
                    la.down_3d->nb[2] != static_cast<size_t>(lc.down_bytes)) {
                    return kAcrdErrRuntime;
                }
                if ((it.gate_len > 0 && it.gate_ptr == nullptr) ||
                    (it.up_len > 0 && it.up_ptr == nullptr) ||
                    (it.down_len > 0 && it.down_ptr == nullptr)) {
                    return kAcrdErrInvalidArg;
                }
                if (whole_slab && n_items > 1u) {
                    batch_keys.push_back(
                        (static_cast<uint64_t>(it.layer_id) << 32) | static_cast<uint64_t>(it.expert_id));
                }
            }
            if (whole_slab && batch_keys.size() > 1u) {
                std::sort(batch_keys.begin(), batch_keys.end());
                const auto dup = std::adjacent_find(batch_keys.begin(), batch_keys.end());
                if (dup != batch_keys.end()) {
                    const uint32_t dup_l = static_cast<uint32_t>(*dup >> 32);
                    const uint32_t dup_e = static_cast<uint32_t>(*dup & 0xffffffffu);
                    std::fprintf(stderr,
                                 "accord-expert-worker: rejecting duplicate (L%u, E%u) in whole-slab on_load batch\n",
                                 dup_l, dup_e);
                    return kAcrdErrInvalidArg;
                }
            }

            // Upload slices directly into the pre-allocated per-layer 3D slabs (or into per-layer
            // host staging buffers on whole-slab OpenCL backends, or directly into backing files
            // when --mmap-slabs is enabled) and commit slot_loaded atomically.
            std::vector<uint8_t> touched_layers((whole_slab || use_mmap_slabs) ? n_layers : 0u, 0u);
            for (size_t i = 0; i < n_items; ++i) {
                const auto& it = items[i];
                LayerArena& la = layers[it.layer_id];
                const LayerConfig& lc = layer_cfgs[it.layer_id];
                const bool no_gate = (lc.act_type == ACRD_EXPERT_ACT_SILU_NO_GATE);
                const int32_t slot = la.expert_to_slot[it.expert_id];
                const size_t s_idx = static_cast<size_t>(slot);

                const size_t gate_off = s_idx * static_cast<size_t>(lc.gate_bytes);
                const size_t up_off = s_idx * static_cast<size_t>(lc.up_bytes);
                const size_t down_off = s_idx * static_cast<size_t>(lc.down_bytes);

                if (whole_slab) {
                    const bool need_g = la.gate_stage.empty();
                    const bool need_u = (!no_gate && la.up_stage.empty());
                    const bool need_d = la.down_stage.empty();
                    if (need_g || need_u || need_d) {
                        std::vector<uint8_t> tmp_g;
                        std::vector<uint8_t> tmp_u;
                        std::vector<uint8_t> tmp_d;
                        if (need_g) tmp_g.assign(ggml_nbytes(la.gate_3d), 0u);
                        if (need_u) tmp_u.assign(ggml_nbytes(la.up_3d), 0u);
                        if (need_d) tmp_d.assign(ggml_nbytes(la.down_3d), 0u);
                        if (need_g) la.gate_stage.swap(tmp_g);
                        if (need_u) la.up_stage.swap(tmp_u);
                        if (need_d) la.down_stage.swap(tmp_d);
                    }
                    if (it.gate_len > 0u) {
                        std::memcpy(la.gate_stage.data() + gate_off, it.gate_ptr, it.gate_len);
                    }
                    if (!no_gate && it.up_len > 0u) {
                        std::memcpy(la.up_stage.data() + up_off, it.up_ptr, it.up_len);
                    }
                    if (it.down_len > 0u) {
                        std::memcpy(la.down_stage.data() + down_off, it.down_ptr, it.down_len);
                    }
                    la.slab_dirty = true;
                    touched_layers[it.layer_id] = 1u;
                } else if (la.is_mmap_slab) {
                    std::string mmap_err;
                    if (!write_expert_to_mmap_slab(
                            la,
                            static_cast<uint32_t>(slot),
                            lc,
                            it.gate_ptr,
                            no_gate ? nullptr : it.up_ptr,
                            it.down_ptr,
                            mmap_err)) {
                        std::fprintf(stderr,
                                     "accord-expert-worker: on_load mmap write failed (L%u, E%u): %s\n",
                                     static_cast<unsigned>(it.layer_id),
                                     static_cast<unsigned>(it.expert_id),
                                     mmap_err.c_str());
                        return kAcrdErrRuntime;
                    }
                    touched_layers[it.layer_id] = 1u;
                } else {
                    if (it.gate_len > 0u) {
                        ggml_backend_tensor_set(la.gate_3d, it.gate_ptr, gate_off, it.gate_len);
                    }
                    if (!no_gate && it.up_len > 0u) {
                        ggml_backend_tensor_set(la.up_3d, it.up_ptr, up_off, it.up_len);
                    }
                    if (it.down_len > 0u) {
                        ggml_backend_tensor_set(la.down_3d, it.down_ptr, down_off, it.down_len);
                    }
                }

                if (la.slot_loaded[s_idx] == 0u) {
                    const uint64_t payload_b = lc.payload_bytes_per_expert();
                    la.slot_loaded[s_idx] = 1u;
                    ++la.loaded_count;
                    la.loaded_payload_bytes += payload_b;
                    ++total_loaded;
                    loaded_bytes += payload_b;
                }

                if (disk_cache.enabled() && has_model_hash && !is_all_zero_hash(model_hash)) {
                    const ExpertCacheKey key = make_cache_key(it.layer_id, it.expert_id);
                    (void) disk_cache.put(key, it.gate_ptr, no_gate ? nullptr : it.up_ptr, it.down_ptr);
                }
            }

            // Post-copy flush/finalize pass for whole-slab and read-only mmap layers:
            // commit any touched layer once all assigned slots have arrived (and any remaining
            // loaded layers on FINAL).
            if (whole_slab) {
                for (uint32_t l = 0; l < n_layers; ++l) {
                    const LayerArena& la = layers[l];
                    if (!la.slab_dirty) continue;
                    if (is_final || (touched_layers[l] != 0u && la.loaded_count == la.assigned_count)) {
                        if (!flush_layer_slab(l)) {
                            return kAcrdErrRuntime;
                        }
                    }
                }
            } else if (use_mmap_slabs) {
                for (uint32_t l = 0; l < n_layers; ++l) {
                    const LayerArena& la = layers[l];
                    if (!la.is_mmap_slab || la.mmap_finalized || la.capacity == 0u) continue;
                    if ((touched_layers[l] != 0u && la.loaded_count == la.assigned_count) ||
                        (is_final && la.loaded_count > 0u)) {
                        if (!finalize_mmap_layer_slab(l)) {
                            return kAcrdErrRuntime;
                        }
                    }
                }
            }

            *out_total_loaded = total_loaded;
            *out_loaded_bytes = loaded_bytes;
            return kAcrdOk;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "accord-expert-worker: on_load exception: %s\n", e.what());
            return kAcrdErrRuntime;
        } catch (...) {
            return kAcrdErrRuntime;
        }
    }

    EvalGraphKey make_eval_graph_key(
        const LayerArena& la,
        const LayerConfig& lc,
        uint32_t n_tok,
        uint32_t k_slot,
        uint32_t ids_stride,
        bool use_fused) const noexcept {
        const bool has_up = (la.up_3d != nullptr);
        return EvalGraphKey{
            n_embd,
            ff_dim,
            n_experts,
            n_tok,
            k_slot,
            ids_stride,
            static_cast<uint16_t>(lc.gate_type),
            static_cast<uint16_t>(has_up ? lc.up_type : GGML_TYPE_COUNT),
            static_cast<uint16_t>(lc.down_type),
            lc.swiglu_clamp_f16,
            static_cast<uint8_t>(use_fused ? 1u : 0u),
            static_cast<uint8_t>(lc.act_type),
            static_cast<uint8_t>(has_up ? 1u : 0u),
            static_cast<uint8_t>(la.is_mmap_slab ? 1u : 0u),
        };
    }

    void rebind_eval_graph_weights(CachedEvalGraph& cg, const LayerArena& la) const noexcept {
        if (cg.matches_bound_weights(la)) {
            return;
        }
        cg.gate_node->src[0] = la.gate_3d;
        if (cg.up_node != nullptr) {
            cg.up_node->src[0] = la.up_3d;
        }
        cg.down_node->src[0] = la.down_3d;
        // Rebuild the uid=0 execution graph from the allocated node order so leaf lists and
        // visited hash sets reference the current layer's tensors (never cached by backend uid).
        ggml_graph_clear(cg.gf);
        const int n_nodes = ggml_graph_n_nodes(cg.gf_alloc);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_build_forward_expand(cg.gf, ggml_graph_node(cg.gf_alloc, i));
        }
        cg.record_bound_weights(la);
    }

    bool build_eval_graph_into(
        const EvalGraphKey& key,
        const LayerArena& la,
        const LayerConfig& lc,
        CachedEvalGraph& out) const noexcept {
        out.release();
        out.key = key;
        out.record_bound_weights(la);

        // Reserve space for both `gf_alloc` (allocated by the scheduler) and its `ggml_graph_dup`
        // execution copy `gf` (whose `uid` remains 0 so weight rebinds cannot hit backend uid caches).
        const size_t needed_mem =
            ggml_tensor_overhead() * (kMaxEvalGraphNodes + 16u) +
            ggml_graph_overhead_custom(kMaxEvalGraphNodes, /*grads=*/false) * 2u +
            4096u;
        try {
            if (out.mem.size() < needed_mem) {
                out.mem.resize(needed_mem);
            }
        } catch (...) {
            return false;
        }

        ggml_init_params gp = { out.mem.size(), out.mem.data(), /*no_alloc=*/true };
        out.gctx = ggml_init(gp);
        if (!out.gctx) {
            out.release();
            return false;
        }

        out.gf_alloc = ggml_new_graph_custom(out.gctx, kMaxEvalGraphNodes, /*grads=*/false);
        if (!out.gf_alloc) {
            out.release();
            return false;
        }

        const int64_t embd_i64 = static_cast<int64_t>(n_embd);
        const int64_t ntok_i64 = static_cast<int64_t>(key.n_tok);
        const int64_t k_i64 = static_cast<int64_t>(key.k_slot);

        out.x_in = ggml_new_tensor_3d(out.gctx, GGML_TYPE_F32, embd_i64, 1, ntok_i64);
        ggml_set_input(out.x_in);

        // Adreno OpenCL MoE router reorder (`moe_router_reoerder`) derives n_experts from
        // `ids->nb[1] / ids->nb[0]`. Expose a 2D view with row stride `ids_stride * sizeof(int32_t)`
        // when `ids_stride > k_slot` so router histogram/scatter buffers match the slab's expert count.
        if (key.ids_stride > key.k_slot) {
            out.ids_backing = ggml_new_tensor_2d(
                out.gctx, GGML_TYPE_I32, static_cast<int64_t>(key.ids_stride), ntok_i64);
            ggml_set_input(out.ids_backing);
            out.ids_t = ggml_view_2d(
                out.gctx, out.ids_backing, k_i64, ntok_i64,
                static_cast<size_t>(key.ids_stride) * sizeof(int32_t), 0);
        } else {
            out.ids_t = ggml_new_tensor_2d(out.gctx, GGML_TYPE_I32, k_i64, ntok_i64);
            ggml_set_input(out.ids_t);
        }

        ggml_tensor* gate_out = ggml_mul_mat_id(out.gctx, la.gate_3d, out.x_in, out.ids_t);
        ggml_tensor* up_out = nullptr;
        ggml_tensor* act = nullptr;
        switch (lc.act_type) {
        case ACRD_EXPERT_ACT_SWIGLU: {
            up_out = ggml_mul_mat_id(out.gctx, la.up_3d, out.x_in, out.ids_t);
            if (lc.swiglu_clamp_limit > 0.0f && std::isfinite(lc.swiglu_clamp_limit)) {
                if (backend_supports_swiglu_clamp_native) {
                    act = ggml_swiglu_clamp(out.gctx, gate_out, up_out, lc.swiglu_clamp_limit);
                } else if (backend_supports_swiglu_clamp_fallback) {
                    const float neg_inf = -std::numeric_limits<float>::infinity();
                    ggml_tensor* gate_clamped = ggml_clamp(out.gctx, gate_out, neg_inf, lc.swiglu_clamp_limit);
                    ggml_tensor* up_clamped = ggml_clamp(out.gctx, up_out, -lc.swiglu_clamp_limit, lc.swiglu_clamp_limit);
                    act = (gate_clamped != nullptr && up_clamped != nullptr)
                        ? ggml_swiglu_split(out.gctx, gate_clamped, up_clamped)
                        : nullptr;
                } else {
                    out.release();
                    return false;
                }
            } else {
                act = ggml_swiglu_split(out.gctx, gate_out, up_out);
            }
            if (!act) {
                out.release();
                return false;
            }
        } break;
        case ACRD_EXPERT_ACT_GEGLU: {
            up_out = ggml_mul_mat_id(out.gctx, la.up_3d, out.x_in, out.ids_t);
            act = ggml_geglu_split(out.gctx, gate_out, up_out);
        } break;
        case ACRD_EXPERT_ACT_RELU2: {
            up_out = ggml_mul_mat_id(out.gctx, la.up_3d, out.x_in, out.ids_t);
            act = ggml_reglu_split(out.gctx, gate_out, up_out);
        } break;
        case ACRD_EXPERT_ACT_SILU_NO_GATE: {
            act = ggml_silu(out.gctx, gate_out);
        } break;
        default:
            out.release();
            return false;
        }

        ggml_tensor* y_raw = ggml_mul_mat_id(out.gctx, la.down_3d, act, out.ids_t);
        out.gate_node = gate_out;
        out.up_node = up_out;
        out.down_node = y_raw;
        if (key.fused_reduce != 0u) {
            out.weights_t = ggml_new_tensor_3d(out.gctx, GGML_TYPE_F32, 1, k_i64, ntok_i64);
            ggml_set_input(out.weights_t);

            ggml_tensor* weighted = ggml_mul(out.gctx, y_raw, out.weights_t);
            ggml_build_forward_expand(out.gf_alloc, weighted);

            if (key.k_slot == 1u) {
                out.y_out = weighted;
                ggml_set_output(out.y_out);
            } else {
                // Emit all k VIEW_2D nodes before the (k - 1) ADD chain to match upstream
                // llama.cpp (`build_moe_ffn`) and trigger Metal MOE_REDUCE, CUDA
                // moe_weighted_reduction, and OpenCL moe_combine_fused kernels.
                ggml_tensor* views[kMaxFusedReduceK] = {};
                for (uint32_t i = 0u; i < key.k_slot; ++i) {
                    views[i] = ggml_view_2d(
                        out.gctx, weighted, embd_i64, ntok_i64, weighted->nb[2],
                        static_cast<size_t>(i) * weighted->nb[1]);
                    ggml_build_forward_expand(out.gf_alloc, views[i]);
                }
                ggml_tensor* acc = views[0];
                for (uint32_t i = 1u; i < key.k_slot; ++i) {
                    acc = ggml_add(out.gctx, acc, views[i]);
                    ggml_build_forward_expand(out.gf_alloc, acc);
                }
                out.y_out = acc;
                ggml_set_output(out.y_out);
            }
        } else {
            out.y_out = y_raw;
            ggml_set_output(out.y_out);
            ggml_build_forward_expand(out.gf_alloc, out.y_out);
        }
        return true;
    }

    ggml_backend_sched_t create_eval_sched(
        ggml_backend_t target_backend,
        ggml_backend_buffer_type_t target_buft) const noexcept {
        if (!target_backend || !target_buft) return nullptr;
        if (is_cpu) {
            ggml_backend_t b[1] = { target_backend };
            ggml_backend_buffer_type_t bt[1] = { target_buft };
            return ggml_backend_sched_new(b, bt, 1, kMaxEvalGraphNodes, /*parallel=*/false, /*op_offload=*/true);
        }
        if (!sched_cpu_fallback) return nullptr;
        ggml_backend_t b[2] = { target_backend, sched_cpu_fallback };
        ggml_backend_buffer_type_t bt[2] = { target_buft, ggml_backend_get_default_buffer_type(sched_cpu_fallback) };
        return ggml_backend_sched_new(b, bt, 2, kMaxEvalGraphNodes, /*parallel=*/false, /*op_offload=*/true);
    }

    void pin_eval_graph_to_backend(
        ggml_backend_sched_t sched,
        ggml_backend_t target_backend,
        const CachedEvalGraph& cg) const noexcept {
        if (!sched || !target_backend || !cg.gf_alloc) return;
        const int n_nodes = ggml_graph_n_nodes(cg.gf_alloc);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor* node = ggml_graph_node(cg.gf_alloc, i);
            if (node != nullptr) {
                ggml_backend_sched_set_tensor_backend(sched, node, target_backend);
            }
        }
        if (cg.x_in) ggml_backend_sched_set_tensor_backend(sched, cg.x_in, target_backend);
        if (cg.ids_backing) ggml_backend_sched_set_tensor_backend(sched, cg.ids_backing, target_backend);
        if (cg.ids_t) ggml_backend_sched_set_tensor_backend(sched, cg.ids_t, target_backend);
        if (cg.weights_t) ggml_backend_sched_set_tensor_backend(sched, cg.weights_t, target_backend);
    }

    CachedEvalGraph* insert_cached_eval_graph(
        SessionSlot& slot,
        CachedEvalGraph&& built,
        size_t max_entries) noexcept {
        try {
            while (slot.graph_cache.size() >= max_entries && !slot.graph_cache.empty()) {
                slot.graph_cache_index.erase(slot.graph_cache.back().key);
                slot.graph_cache.pop_back();
            }
            slot.graph_cache.emplace_front(std::move(built));
            auto it = slot.graph_cache.begin();
            try {
                slot.graph_cache_index[it->key] = it;
            } catch (...) {
                slot.graph_cache.pop_front();
                return nullptr;
            }
            return &(*it);
        } catch (...) {
            return nullptr;
        }
    }

    CachedEvalGraph* acquire_eval_graph(
        SessionSlot& slot,
        const EvalGraphKey& key,
        const LayerArena& la,
        const LayerConfig& lc,
        CachedEvalGraph& transient_out) noexcept {
        if (!slot.backend || !slot.sched || !slot.buft) {
            return nullptr;
        }
        const bool isolate_reset = requires_buffer_reset_isolation();
        const bool allow_cache = (!isolate_reset) || (key.n_tok <= 16u);

        if (allow_cache) {
            auto idx_it = slot.graph_cache_index.find(key);
            if (idx_it != slot.graph_cache_index.end()) {
                auto list_it = idx_it->second;
                if (list_it != slot.graph_cache.begin()) {
                    slot.graph_cache.splice(slot.graph_cache.begin(), slot.graph_cache, list_it);
                }
                rebind_eval_graph_weights(*list_it, la);
                return &(*list_it);
            }
        }

        CachedEvalGraph built;
        if (!build_eval_graph_into(key, la, lc, built)) {
            return nullptr;
        }

        auto finalize_exec_graph = [&]() noexcept -> bool {
            // Duplicate after scheduler allocation so `built.gf->uid` stays 0 (prevents backend
            // uid-based graph caches from replaying stale layer weight pointers on later rebinds).
            built.gf = ggml_graph_dup(built.gctx, built.gf_alloc, /*force_grads=*/false);
            if (!built.gf) {
                built.release();
                return false;
            }
            return true;
        };

        if (isolate_reset) {
            if (allow_cache) {
                built.own_sched = create_eval_sched(slot.backend, slot.buft);
                if (!built.own_sched) {
                    built.release();
                    return nullptr;
                }
                pin_eval_graph_to_backend(built.own_sched, slot.backend, built);
                if (!ggml_backend_sched_alloc_graph(built.own_sched, built.gf_alloc) ||
                    !finalize_exec_graph()) {
                    built.release();
                    return nullptr;
                }
                return insert_cached_eval_graph(slot, std::move(built), kMaxOpenClCachedGraphs);
            }
            ggml_backend_sched_reset(slot.sched);
            pin_eval_graph_to_backend(slot.sched, slot.backend, built);
            if (!ggml_backend_sched_alloc_graph(slot.sched, built.gf_alloc) ||
                !finalize_exec_graph()) {
                built.release();
                return nullptr;
            }
            transient_out = std::move(built);
            return &transient_out;
        }

        const size_t prev_sz = ggml_backend_sched_get_buffer_size(slot.sched, slot.backend);
        ggml_backend_sched_reset(slot.sched);
        pin_eval_graph_to_backend(slot.sched, slot.backend, built);
        if (!ggml_backend_sched_alloc_graph(slot.sched, built.gf_alloc) ||
            !finalize_exec_graph()) {
            built.release();
            return nullptr;
        }
        const size_t new_sz = ggml_backend_sched_get_buffer_size(slot.sched, slot.backend);
        const ggml_backend_buffer_t new_buf = built.x_in ? built.x_in->buffer : nullptr;
        if (new_sz > prev_sz || new_sz != slot.sched_buf_size ||
            (slot.sched_buf_ptr != nullptr && new_buf != slot.sched_buf_ptr)) {
            // Compute buffer grew/reallocated; discard older cached graphs whose tensor pointers
            // referenced the prior buffer before inserting the newly allocated graph.
            slot.clear_graph_cache();
            slot.sched_buf_size = new_sz;
            slot.sched_buf_ptr = new_buf;
        } else if (slot.sched_buf_ptr == nullptr && new_buf != nullptr) {
            slot.sched_buf_ptr = new_buf;
        }
        return insert_cached_eval_graph(slot, std::move(built), kMaxCachedGraphs);
    }

    void upload_eval_inputs(
        ggml_backend_t target_backend,
        ggml_tensor* x_in,
        const void* x_src,
        size_t x_bytes,
        bool x_is_host,
        ggml_tensor* ids_upload_t,
        const void* ids_src,
        size_t ids_bytes,
        bool ids_is_host,
        ggml_tensor* weights_t,
        const void* weights_src,
        size_t weights_bytes,
        bool weights_is_host) {
        if (backend_name == "hexagon") {
            ggml_tensor* tensors[3] = {};
            const void* srcs[3] = {};
            size_t sizes[3] = {};
            size_t offsets[3] = { 0u, 0u, 0u };
            size_t data_offsets[3] = {};
            size_t n_t = 0u;
            ggml_backend_buffer_t common_buf = nullptr;
            bool can_batch = true;
            auto consider = [&](ggml_tensor* t, const void* s, size_t b, bool is_h) {
                if (!t || is_h || b == 0u) return;
                if (common_buf == nullptr) {
                    common_buf = t->buffer;
                } else if (t->buffer != common_buf) {
                    can_batch = false;
                }
                tensors[n_t] = t;
                srcs[n_t] = s;
                sizes[n_t] = b;
                ++n_t;
            };
            consider(x_in, x_src, x_bytes, x_is_host);
            consider(ids_upload_t, ids_src, ids_bytes, ids_is_host);
            consider(weights_t, weights_src, weights_bytes, weights_is_host);

            if (can_batch && n_t >= 2u && common_buf != nullptr) {
                size_t total = 0u;
                for (size_t i = 0u; i < n_t; ++i) {
                    data_offsets[i] = total;
                    total += sizes[i];
                }
                if (batch_upload_buf.size() < total) {
                    batch_upload_buf.resize(total);
                }
                for (size_t i = 0u; i < n_t; ++i) {
                    std::memcpy(batch_upload_buf.data() + data_offsets[i], srcs[i], sizes[i]);
                }
                ggml_backend_tensor_set_n(tensors, batch_upload_buf.data(), offsets, sizes, data_offsets, n_t);
                return;
            }
        }

        auto push_one = [&](ggml_tensor* t, const void* s, size_t b, bool is_h) {
            if (!t || is_h || b == 0u) return;
            if (backend_supports_async_xfer) {
                ggml_backend_tensor_set_async(target_backend, t, s, 0u, b);
            } else {
                ggml_backend_tensor_set(t, s, 0u, b);
            }
        };
        push_one(x_in, x_src, x_bytes, x_is_host);
        push_one(ids_upload_t, ids_src, ids_bytes, ids_is_host);
        push_one(weights_t, weights_src, weights_bytes, weights_is_host);
    }

    int32_t execute_graph_and_readback(
        SessionSlot& slot,
        LayerArena& la,
        const CachedEvalGraph& cg,
        float* direct_out_ptr,
        size_t y_bytes,
        const float*& out_y_ptr,
        EvalTimingUs* timing) {
        if (!slot.backend) {
            return kAcrdErrRuntime;
        }
        if (backend_name == "hexagon") {
            la.slab_evaluated = true;
        }
        const bool y_is_host = (cg.y_out->buffer != nullptr && ggml_backend_buffer_is_host(cg.y_out->buffer));
        const auto tc0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        enum ggml_status st = GGML_STATUS_SUCCESS;
        if (timing) {
            st = ggml_backend_graph_compute_async(slot.backend, cg.gf);
            const auto tc1 = std::chrono::steady_clock::now();
            ggml_backend_synchronize(slot.backend);
            const auto tc2 = std::chrono::steady_clock::now();
            const double async_us = std::chrono::duration<double, std::micro>(tc1 - tc0).count();
            const double sync_us = std::chrono::duration<double, std::micro>(tc2 - tc1).count();
            timing->t_compute_async_us += async_us;
            timing->t_compute_sync_us += sync_us;
            timing->t_graph_compute_us += async_us + sync_us;
            if (st != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "accord-expert-worker: ggml_backend_graph_compute_async failed (%d)\n",
                             static_cast<int>(st));
                return kAcrdErrRuntime;
            }
            const auto td0 = std::chrono::steady_clock::now();
            if (y_is_host) {
                if (direct_out_ptr != nullptr) {
                    std::memcpy(direct_out_ptr, cg.y_out->data, y_bytes);
                    out_y_ptr = direct_out_ptr;
                } else {
                    out_y_ptr = static_cast<const float*>(cg.y_out->data);
                }
            } else if (direct_out_ptr != nullptr) {
                ggml_backend_tensor_get(cg.y_out, direct_out_ptr, 0u, y_bytes);
                out_y_ptr = direct_out_ptr;
            } else {
                const size_t y_elems = y_bytes / sizeof(float);
                if (y_readback_buf.size() < y_elems) {
                    y_readback_buf.resize(y_elems);
                }
                ggml_backend_tensor_get(cg.y_out, y_readback_buf.data(), 0u, y_bytes);
                out_y_ptr = y_readback_buf.data();
            }
            timing->t_get_tensor_us += std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - td0).count();
            return kAcrdOk;
        }

        // Production zero-overhead path: pipeline H2D + compute + D2H with a single sync.
        st = ggml_backend_graph_compute_async(slot.backend, cg.gf);
        if (st != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "accord-expert-worker: ggml_backend_graph_compute_async failed (%d)\n",
                         static_cast<int>(st));
            return kAcrdErrRuntime;
        }
        if (y_is_host) {
            ggml_backend_synchronize(slot.backend);
            if (direct_out_ptr != nullptr) {
                std::memcpy(direct_out_ptr, cg.y_out->data, y_bytes);
                out_y_ptr = direct_out_ptr;
            } else {
                out_y_ptr = static_cast<const float*>(cg.y_out->data);
            }
        } else {
            float* dst = direct_out_ptr;
            if (dst == nullptr) {
                const size_t y_elems = y_bytes / sizeof(float);
                if (y_readback_buf.size() < y_elems) {
                    y_readback_buf.resize(y_elems);
                }
                dst = y_readback_buf.data();
            }
            if (backend_supports_async_xfer) {
                ggml_backend_tensor_get_async(slot.backend, cg.y_out, dst, 0u, y_bytes);
                ggml_backend_synchronize(slot.backend);
            } else {
                ggml_backend_synchronize(slot.backend);
                ggml_backend_tensor_get(cg.y_out, dst, 0u, y_bytes);
            }
            out_y_ptr = dst;
        }
        return kAcrdOk;
    }

    int32_t handle_eval(
        uint64_t in_plan_epoch,
        uint32_t layer_id,
        uint32_t in_n_embd,
        uint16_t n_active_tokens,
        uint16_t n_pairs,
        const acrd_expert_eval_pair_t* pairs,
        const float* weights_f32,
        const float* x_f32,
        float* out_f32,
        uint32_t* out_compute_us,
        EvalTimingUs* timing = nullptr) noexcept {
        try {
            if (timing) {
                *timing = EvalTimingUs{};
            }
            if (!has_plan || in_plan_epoch != plan_epoch) {
                return kAcrdErrInvalidArg;
            }
            if (layer_id >= n_layers || in_n_embd != n_embd) {
                return kAcrdErrInvalidArg;
            }
            const LayerConfig& lc = layer_cfgs[layer_id];
            if (!lc.format_supported) {
                return kAcrdErrInvalidArg;
            }
            if (n_active_tokens == 0 || n_active_tokens > kMaxBatchTokens || n_pairs > kMaxEvalPairs) {
                return kAcrdErrInvalidArg;
            }
            if (!x_f32 || !out_f32) {
                return kAcrdErrInvalidArg;
            }

            const auto t0 = std::chrono::steady_clock::now();
            const size_t row_bytes = static_cast<size_t>(n_embd) * sizeof(float);

            if (n_pairs == 0) {
                const auto tr0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                std::memset(out_f32, 0, static_cast<size_t>(n_active_tokens) * row_bytes);
                if (out_compute_us) *out_compute_us = 0u;
                if (timing) {
                    const auto now = std::chrono::steady_clock::now();
                    timing->t_reduce_us += std::chrono::duration<double, std::micro>(now - tr0).count();
                    timing->t_total_us = std::chrono::duration<double, std::micro>(now - t0).count();
                }
                return kAcrdOk;
            }
            if (!pairs || !weights_f32) {
                return kAcrdErrInvalidArg;
            }

            LayerArena& la = layers[layer_id];
            if (la.capacity == 0u || !la.gate_3d || !la.down_3d ||
                (lc.act_type != ACRD_EXPERT_ACT_SILU_NO_GATE && !la.up_3d)) {
                return kAcrdErrInvalidArg;
            }
            if (la.is_mmap_slab && !la.mmap_finalized) {
                if (!finalize_mmap_layer_slab(layer_id)) {
                    return kAcrdErrRuntime;
                }
            }
            if (!la.buf) {
                return kAcrdErrInvalidArg;
            }
            if (la.session_idx >= sessions.size() ||
                !sessions[la.session_idx].backend ||
                !sessions[la.session_idx].sched) {
                return kAcrdErrRuntime;
            }
            SessionSlot& sess = sessions[la.session_idx];
            if (requires_whole_slab_upload() && la.slab_dirty) {
                if (!flush_layer_slab(layer_id)) {
                    return kAcrdErrRuntime;
                }
            }

            const bool use_strided_ids = requires_whole_slab_upload() && la.capacity > 1u;

            // Fast Path A: 1-token Decode (`n_active_tokens == 1`) with bucketed `(k_slot, 1)` shape
            // (stack slot-sort for slab locality, `-1` padded tail, cached graph, fused GPU reduce).
            if (n_active_tokens == 1u &&
                static_cast<uint32_t>(n_pairs) <= kMaxPairsPerGraph &&
                (!use_strided_ids || static_cast<uint32_t>(n_pairs) <= la.capacity)) {
                const auto tp0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const uint32_t k_used = static_cast<uint32_t>(n_pairs);
                const uint32_t k_slot = bucket_k_slot(k_used, use_strided_ids ? la.capacity : kMaxPairsPerGraph);
                if (grouped_slots.size() < k_slot) grouped_slots.resize(k_slot);
                if (grouped_weights.size() < k_slot) grouped_weights.resize(k_slot);

                for (uint32_t p = 0u; p < k_used; ++p) {
                    const uint16_t tok = pairs[p].active_tok_idx;
                    const uint16_t eid = pairs[p].expert_id;
                    if (tok != 0u || eid >= n_experts || !std::isfinite(weights_f32[p])) {
                        return kAcrdErrInvalidArg;
                    }
                    const int32_t slot = la.expert_to_slot[eid];
                    if (slot < 0 || static_cast<uint32_t>(slot) >= la.capacity ||
                        la.slot_loaded[static_cast<size_t>(slot)] == 0u) {
                        std::fprintf(stderr, "accord-expert-worker: on_eval unloaded expert (L%u, E%u)\n",
                                     layer_id, static_cast<unsigned>(eid));
                        return kAcrdErrInvalidArg;
                    }
                    grouped_slots[p] = slot;
                    grouped_weights[p] = weights_f32[p];
                }

                // Sort active decode pairs by ascending local_slot for sequential slab TLB/prefetch locality.
                if (k_used > 1u && k_used <= 64u) {
                    for (uint32_t i = 1u; i < k_used; ++i) {
                        const int32_t sv = grouped_slots[i];
                        const float wv = grouped_weights[i];
                        uint32_t j = i;
                        while (j > 0u && grouped_slots[j - 1u] > sv) {
                            grouped_slots[j] = grouped_slots[j - 1u];
                            grouped_weights[j] = grouped_weights[j - 1u];
                            --j;
                        }
                        grouped_slots[j] = sv;
                        grouped_weights[j] = wv;
                    }
                }
                for (uint32_t p = k_used; p < k_slot; ++p) {
                    grouped_slots[p] = -1;
                    grouped_weights[p] = 0.0f;
                }
                if (timing) {
                    timing->t_pack_set_us += std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - tp0).count();
                }

                const bool use_fused = (!is_cpu) && backend_supports_fused_reduce && (k_slot <= kMaxFusedReduceK);
                const uint32_t ids_stride = use_strided_ids ? la.capacity : k_slot;
                const EvalGraphKey gkey = make_eval_graph_key(la, lc, 1u, k_slot, ids_stride, use_fused);

                const auto tg0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                CachedEvalGraph transient_graph;
                CachedEvalGraph* cg = acquire_eval_graph(sess, gkey, la, lc, transient_graph);
                if (!cg) {
                    std::fprintf(stderr, "accord-expert-worker: acquire_eval_graph failed\n");
                    return kAcrdErrOom;
                }
                const auto ts0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (timing) {
                    timing->t_graph_build_us += std::chrono::duration<double, std::micro>(ts0 - tg0).count();
                }

                ggml_tensor* ids_upload_t = cg->ids_backing ? cg->ids_backing : cg->ids_t;
                const bool x_is_host = (cg->x_in->buffer != nullptr && ggml_backend_buffer_is_host(cg->x_in->buffer));
                const bool ids_is_host = (ids_upload_t->buffer != nullptr && ggml_backend_buffer_is_host(ids_upload_t->buffer));
                const bool w_is_host = (cg->weights_t != nullptr && cg->weights_t->buffer != nullptr &&
                                        ggml_backend_buffer_is_host(cg->weights_t->buffer));

                if (x_is_host) {
                    std::memcpy(cg->x_in->data, x_f32, row_bytes);
                }

                const size_t ids_elems = static_cast<size_t>(ids_stride);
                const size_t ids_bytes = ids_elems * sizeof(int32_t);
                const void* ids_src_ptr = nullptr;
                if (ids_is_host) {
                    std::memcpy(ids_upload_t->data, grouped_slots.data(), static_cast<size_t>(k_slot) * sizeof(int32_t));
                } else if (ids_stride == k_slot) {
                    ids_src_ptr = grouped_slots.data();
                } else {
                    if (ids_pack_buf.size() < ids_elems) ids_pack_buf.resize(ids_elems, 0);
                    std::memcpy(ids_pack_buf.data(), grouped_slots.data(), static_cast<size_t>(k_slot) * sizeof(int32_t));
                    ids_src_ptr = ids_pack_buf.data();
                }

                const size_t w_bytes = use_fused ? (static_cast<size_t>(k_slot) * sizeof(float)) : 0u;
                const void* w_src_ptr = nullptr;
                if (use_fused) {
                    if (w_is_host) {
                        std::memcpy(cg->weights_t->data, grouped_weights.data(), w_bytes);
                    } else {
                        w_src_ptr = grouped_weights.data();
                    }
                }

                upload_eval_inputs(
                    sess.backend,
                    cg->x_in, x_f32, row_bytes, x_is_host,
                    ids_upload_t, ids_src_ptr, ids_bytes, ids_is_host,
                    cg->weights_t, w_src_ptr, w_bytes, w_is_host);
                if (timing) {
                    timing->t_pack_set_us += std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - ts0).count();
                }

                const size_t y_bytes = use_fused ? row_bytes : (static_cast<size_t>(k_slot) * row_bytes);
                const float* y_ptr = nullptr;
                const int32_t ex_rc = execute_graph_and_readback(
                    sess, la, *cg, use_fused ? out_f32 : nullptr, y_bytes, y_ptr, timing);
                if (ex_rc != kAcrdOk) {
                    return ex_rc;
                }

                if (!use_fused) {
                    const auto tr0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    reduce_weighted_overwrite_f32(out_f32, y_ptr, grouped_weights.data(), k_used, n_embd);
                    if (timing) {
                        timing->t_reduce_us += std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - tr0).count();
                    }
                }

                if (timing) {
                    timing->t_total_us = std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - t0).count();
                }
                if (out_compute_us) {
                    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                    *out_compute_us = static_cast<uint32_t>(
                        std::min<int64_t>(std::max<int64_t>(us, 1), (std::numeric_limits<uint32_t>::max)()));
                }
                return kAcrdOk;
            }

            // General Multi-Token Path: Phase 1 validate all pairs & compute per-token counts.
            const auto t_p1 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            pair_slots.resize(n_pairs);
            tok_pair_counts.assign(n_active_tokens, 0u);
            for (uint16_t p = 0; p < n_pairs; ++p) {
                const uint16_t tok = pairs[p].active_tok_idx;
                const uint16_t eid = pairs[p].expert_id;
                if (tok >= n_active_tokens || eid >= n_experts || !std::isfinite(weights_f32[p])) {
                    return kAcrdErrInvalidArg;
                }
                const int32_t slot = la.expert_to_slot[eid];
                if (slot < 0 || static_cast<uint32_t>(slot) >= la.capacity ||
                    la.slot_loaded[static_cast<size_t>(slot)] == 0u) {
                    std::fprintf(stderr, "accord-expert-worker: on_eval unloaded expert (L%u, E%u)\n",
                                 layer_id, static_cast<unsigned>(eid));
                    return kAcrdErrInvalidArg;
                }
                pair_slots[p] = slot;
                ++tok_pair_counts[tok];
            }

            tok_active_list.clear();
            uint32_t max_k = 0u;
            for (uint16_t t = 0; t < n_active_tokens; ++t) {
                const uint32_t cnt = tok_pair_counts[t];
                if (cnt > 0u) {
                    tok_active_list.push_back(t);
                    if (cnt > max_k) max_k = cnt;
                }
            }
            const uint32_t n_used_tok = static_cast<uint32_t>(tok_active_list.size());
            const bool all_tokens_active = (n_used_tok == static_cast<uint32_t>(n_active_tokens));

            const bool can_fused_reduce = (!is_cpu) && backend_supports_fused_reduce && (max_k <= kMaxFusedReduceK);
            const bool use_grouped =
                (max_k <= kMaxPairsPerGraph) &&
                (!use_strided_ids || max_k <= la.capacity) &&
                should_use_grouped_layout(n_used_tok, max_k, static_cast<uint32_t>(n_pairs), can_fused_reduce);

            if (use_grouped) {
                const uint32_t k_slot = bucket_k_slot(max_k, use_strided_ids ? la.capacity : kMaxPairsPerGraph);
                // Zero only 0-pair active token rows (0 bytes memset when all_tokens_active).
                if (!all_tokens_active) {
                    const auto trz0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    for (uint16_t t = 0; t < n_active_tokens; ++t) {
                        if (tok_pair_counts[t] == 0u) {
                            std::memset(out_f32 + static_cast<size_t>(t) * static_cast<size_t>(n_embd), 0, row_bytes);
                        }
                    }
                    if (timing) {
                        timing->t_reduce_us += std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - trz0).count();
                    }
                }

                // Map original token index -> compact active index [0..n_used_tok-1] if sparse,
                // then fill grouped_slots[n_used_tok * k_slot] and grouped_weights[n_used_tok * k_slot].
                const size_t total_grid = static_cast<size_t>(n_used_tok) * static_cast<size_t>(k_slot);
                const bool has_padding = (total_grid != static_cast<size_t>(n_pairs));
                if (grouped_slots.size() < total_grid) grouped_slots.resize(total_grid);
                if (grouped_weights.size() < total_grid) grouped_weights.resize(total_grid);

                if (tok_pair_offsets.size() < n_active_tokens) tok_pair_offsets.resize(n_active_tokens);
                if (tok_pair_cursor.size() < n_used_tok) tok_pair_cursor.resize(n_used_tok);
                for (uint32_t ai = 0u; ai < n_used_tok; ++ai) {
                    tok_pair_offsets[tok_active_list[ai]] = ai;
                    tok_pair_cursor[ai] = 0u;
                }
                for (uint16_t p = 0; p < n_pairs; ++p) {
                    const uint32_t ai = all_tokens_active
                        ? static_cast<uint32_t>(pairs[p].active_tok_idx)
                        : tok_pair_offsets[pairs[p].active_tok_idx];
                    const uint32_t pos = tok_pair_cursor[ai]++;
                    const size_t idx = static_cast<size_t>(ai) * static_cast<size_t>(k_slot) + pos;
                    grouped_slots[idx] = pair_slots[p];
                    grouped_weights[idx] = weights_f32[p];
                }
                if (has_padding) {
                    for (uint32_t ai = 0u; ai < n_used_tok; ++ai) {
                        const uint32_t filled = tok_pair_cursor[ai];
                        const size_t base = static_cast<size_t>(ai) * static_cast<size_t>(k_slot);
                        for (uint32_t s = filled; s < k_slot; ++s) {
                            grouped_slots[base + s] = -1;
                            grouped_weights[base + s] = 0.0f;
                        }
                    }
                }
                // Sort each token's active slots ascending when small (<= 16).
                if (max_k > 1u && max_k <= 16u) {
                    for (uint32_t ai = 0u; ai < n_used_tok; ++ai) {
                        const uint32_t filled = tok_pair_cursor[ai];
                        if (filled <= 1u) continue;
                        const size_t base = static_cast<size_t>(ai) * static_cast<size_t>(k_slot);
                        for (uint32_t i = 1u; i < filled; ++i) {
                            const int32_t sv = grouped_slots[base + i];
                            const float wv = grouped_weights[base + i];
                            uint32_t j = i;
                            while (j > 0u && grouped_slots[base + j - 1u] > sv) {
                                grouped_slots[base + j] = grouped_slots[base + j - 1u];
                                grouped_weights[base + j] = grouped_weights[base + j - 1u];
                                --j;
                            }
                            grouped_slots[base + j] = sv;
                            grouped_weights[base + j] = wv;
                        }
                    }
                }
                if (timing) {
                    timing->t_pack_set_us += std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - t_p1).count();
                }

                const bool use_fused = can_fused_reduce && (k_slot <= kMaxFusedReduceK);
                const uint32_t ids_stride = use_strided_ids ? la.capacity : k_slot;
                const uint32_t max_toks_per_chunk = std::max<uint32_t>(1u, kMaxPairsPerGraph / k_slot);

                for (uint32_t t_begin = 0u; t_begin < n_used_tok; t_begin += max_toks_per_chunk) {
                    const uint32_t n_tok_chunk = std::min<uint32_t>(max_toks_per_chunk, n_used_tok - t_begin);
                    const EvalGraphKey gkey = make_eval_graph_key(la, lc, n_tok_chunk, k_slot, ids_stride, use_fused);

                    const auto tg0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    CachedEvalGraph transient_graph;
                    CachedEvalGraph* cg = acquire_eval_graph(sess, gkey, la, lc, transient_graph);
                    if (!cg) {
                        std::fprintf(stderr, "accord-expert-worker: acquire_eval_graph failed\n");
                        return kAcrdErrOom;
                    }
                    const auto ts0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (timing) {
                        timing->t_graph_build_us += std::chrono::duration<double, std::micro>(ts0 - tg0).count();
                    }

                    ggml_tensor* ids_upload_t = cg->ids_backing ? cg->ids_backing : cg->ids_t;
                    const bool x_is_host = (cg->x_in->buffer != nullptr && ggml_backend_buffer_is_host(cg->x_in->buffer));
                    const bool ids_is_host = (ids_upload_t->buffer != nullptr && ggml_backend_buffer_is_host(ids_upload_t->buffer));
                    const bool w_is_host = (cg->weights_t != nullptr && cg->weights_t->buffer != nullptr &&
                                            ggml_backend_buffer_is_host(cg->weights_t->buffer));

                    const size_t x_elems = static_cast<size_t>(n_tok_chunk) * static_cast<size_t>(n_embd);
                    const size_t x_bytes = x_elems * sizeof(float);
                    const void* x_src_ptr = nullptr;
                    if (all_tokens_active) {
                        const float* x_chunk_src = x_f32 + static_cast<size_t>(t_begin) * static_cast<size_t>(n_embd);
                        if (x_is_host) {
                            std::memcpy(cg->x_in->data, x_chunk_src, x_bytes);
                        } else {
                            x_src_ptr = x_chunk_src;
                        }
                    } else {
                        float* x_dst = nullptr;
                        if (x_is_host) {
                            x_dst = static_cast<float*>(cg->x_in->data);
                        } else {
                            if (x_pack_buf.size() < x_elems) x_pack_buf.resize(x_elems);
                            x_dst = x_pack_buf.data();
                            x_src_ptr = x_dst;
                        }
                        for (uint32_t i = 0u; i < n_tok_chunk; ++i) {
                            const uint16_t orig_tok = tok_active_list[t_begin + i];
                            std::memcpy(
                                x_dst + static_cast<size_t>(i) * static_cast<size_t>(n_embd),
                                x_f32 + static_cast<size_t>(orig_tok) * static_cast<size_t>(n_embd),
                                row_bytes);
                        }
                    }

                    const size_t grid_chunk = static_cast<size_t>(n_tok_chunk) * static_cast<size_t>(k_slot);
                    const size_t grid_off = static_cast<size_t>(t_begin) * static_cast<size_t>(k_slot);
                    const size_t ids_elems = static_cast<size_t>(n_tok_chunk) * static_cast<size_t>(ids_stride);
                    const size_t ids_bytes = ids_elems * sizeof(int32_t);
                    const void* ids_src_ptr = nullptr;
                    if (ids_stride == k_slot) {
                        if (ids_is_host) {
                            std::memcpy(ids_upload_t->data, grouped_slots.data() + grid_off, ids_bytes);
                        } else {
                            ids_src_ptr = grouped_slots.data() + grid_off;
                        }
                    } else {
                        int32_t* ids_dst = nullptr;
                        if (ids_is_host) {
                            ids_dst = static_cast<int32_t*>(ids_upload_t->data);
                        } else {
                            if (ids_pack_buf.size() < ids_elems) ids_pack_buf.resize(ids_elems, 0);
                            ids_dst = ids_pack_buf.data();
                            ids_src_ptr = ids_dst;
                        }
                        for (uint32_t i = 0u; i < n_tok_chunk; ++i) {
                            std::memcpy(
                                ids_dst + static_cast<size_t>(i) * static_cast<size_t>(ids_stride),
                                grouped_slots.data() + grid_off + static_cast<size_t>(i) * static_cast<size_t>(k_slot),
                                static_cast<size_t>(k_slot) * sizeof(int32_t));
                        }
                    }

                    const size_t w_bytes = use_fused ? (grid_chunk * sizeof(float)) : 0u;
                    const void* w_src_ptr = nullptr;
                    if (use_fused) {
                        if (w_is_host) {
                            std::memcpy(cg->weights_t->data, grouped_weights.data() + grid_off, w_bytes);
                        } else {
                            w_src_ptr = grouped_weights.data() + grid_off;
                        }
                    }

                    upload_eval_inputs(
                        sess.backend,
                        cg->x_in, x_src_ptr, x_bytes, x_is_host,
                        ids_upload_t, ids_src_ptr, ids_bytes, ids_is_host,
                        cg->weights_t, w_src_ptr, w_bytes, w_is_host);
                    if (timing) {
                        timing->t_pack_set_us += std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - ts0).count();
                    }

                    const bool direct_out = use_fused && all_tokens_active;
                    float* direct_ptr = direct_out
                        ? (out_f32 + static_cast<size_t>(t_begin) * static_cast<size_t>(n_embd))
                        : nullptr;
                    const size_t y_bytes = use_fused
                        ? x_bytes
                        : (grid_chunk * row_bytes);
                    const float* y_ptr = nullptr;
                    const int32_t ex_rc = execute_graph_and_readback(sess, la, *cg, direct_ptr, y_bytes, y_ptr, timing);
                    if (ex_rc != kAcrdOk) {
                        return ex_rc;
                    }

                    if (!direct_out) {
                        const auto tr0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (use_fused) {
                            for (uint32_t i = 0u; i < n_tok_chunk; ++i) {
                                const uint16_t orig_tok = tok_active_list[t_begin + i];
                                std::memcpy(
                                    out_f32 + static_cast<size_t>(orig_tok) * static_cast<size_t>(n_embd),
                                    y_ptr + static_cast<size_t>(i) * static_cast<size_t>(n_embd),
                                    row_bytes);
                            }
                        } else {
                            const size_t tok_y_stride = static_cast<size_t>(k_slot) * static_cast<size_t>(n_embd);
                            for (uint32_t i = 0u; i < n_tok_chunk; ++i) {
                                const uint32_t ai = t_begin + i;
                                const uint16_t orig_tok = all_tokens_active
                                    ? static_cast<uint16_t>(ai)
                                    : tok_active_list[ai];
                                const uint32_t filled = tok_pair_cursor[ai];
                                reduce_weighted_overwrite_f32(
                                    out_f32 + static_cast<size_t>(orig_tok) * static_cast<size_t>(n_embd),
                                    y_ptr + static_cast<size_t>(i) * tok_y_stride,
                                    grouped_weights.data() + grid_off + static_cast<size_t>(i) * static_cast<size_t>(k_slot),
                                    filled,
                                    n_embd);
                            }
                        }
                        if (timing) {
                            timing->t_reduce_us += std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - tr0).count();
                        }
                    }
                }

                if (timing) {
                    timing->t_total_us = std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - t0).count();
                }
                if (out_compute_us) {
                    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                    *out_compute_us = static_cast<uint32_t>(
                        std::min<int64_t>(std::max<int64_t>(us, 1), (std::numeric_limits<uint32_t>::max)()));
                }
                return kAcrdOk;
            }

            // Ragged Fallback Path (padding exceeds grouped threshold):
            // Flatten pairs with expert-aligned counting sort so every expert stays intact in a chunk.
            {
                const auto tr0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                std::memset(out_f32, 0, static_cast<size_t>(n_active_tokens) * row_bytes);
                if (timing) {
                    timing->t_reduce_us += std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - tr0).count();
                }
            }

            eval_chunks.clear();
            const bool use_sorted = (static_cast<uint32_t>(n_pairs) > kMaxPairsPerGraph);
            if (!use_sorted) {
                eval_chunks.push_back({ 0u, static_cast<uint32_t>(n_pairs) });
            } else {
                slot_counts.assign(la.capacity, 0u);
                for (uint16_t p = 0; p < n_pairs; ++p) {
                    ++slot_counts[static_cast<size_t>(pair_slots[p])];
                }
                slot_offsets.resize(la.capacity);
                uint32_t running = 0u;
                for (uint32_t s = 0; s < la.capacity; ++s) {
                    slot_offsets[s] = running;
                    running += slot_counts[s];
                }
                sorted_pair_indices.resize(n_pairs);
                for (uint16_t p = 0; p < n_pairs; ++p) {
                    const size_t s = static_cast<size_t>(pair_slots[p]);
                    sorted_pair_indices[slot_offsets[s]++] = static_cast<uint32_t>(p);
                }

                uint32_t chunk_start = 0u;
                uint32_t chunk_len = 0u;
                for (uint32_t s = 0; s < la.capacity; ++s) {
                    uint32_t rem = slot_counts[s];
                    if (rem == 0u) continue;
                    if (chunk_len > 0u && chunk_len + rem > kMaxPairsPerGraph) {
                        eval_chunks.push_back({ chunk_start, chunk_start + chunk_len });
                        chunk_start += chunk_len;
                        chunk_len = 0u;
                    }
                    while (rem > kMaxPairsPerGraph) {
                        eval_chunks.push_back({ chunk_start, chunk_start + kMaxPairsPerGraph });
                        chunk_start += kMaxPairsPerGraph;
                        rem -= kMaxPairsPerGraph;
                    }
                    chunk_len += rem;
                }
                if (chunk_len > 0u) {
                    eval_chunks.push_back({ chunk_start, chunk_start + chunk_len });
                }
            }
            if (timing) {
                timing->t_pack_set_us += std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t_p1).count();
            }

            const uint32_t ids_stride = use_strided_ids ? la.capacity : 1u;
            for (const auto& ch : eval_chunks) {
                const uint32_t c_begin = ch.first;
                const uint32_t n_chunk = ch.second - ch.first;
                if (n_chunk == 0u) continue;

                const EvalGraphKey gkey = make_eval_graph_key(la, lc, n_chunk, 1u, ids_stride, false);
                const auto tg0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                CachedEvalGraph transient_graph;
                CachedEvalGraph* cg = acquire_eval_graph(sess, gkey, la, lc, transient_graph);
                if (!cg) {
                    std::fprintf(stderr, "accord-expert-worker: acquire_eval_graph failed\n");
                    return kAcrdErrOom;
                }
                const auto ts0 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (timing) {
                    timing->t_graph_build_us += std::chrono::duration<double, std::micro>(ts0 - tg0).count();
                }

                const size_t x_elems = static_cast<size_t>(n_chunk) * static_cast<size_t>(n_embd);
                const size_t x_bytes = x_elems * sizeof(float);
                const size_t ids_elems = static_cast<size_t>(n_chunk) * static_cast<size_t>(ids_stride);
                const size_t ids_bytes = ids_elems * sizeof(int32_t);
                ggml_tensor* ids_upload_t = cg->ids_backing ? cg->ids_backing : cg->ids_t;

                const bool x_is_host = (cg->x_in->buffer != nullptr && ggml_backend_buffer_is_host(cg->x_in->buffer));
                const bool ids_is_host =
                    (ids_upload_t->buffer != nullptr && ggml_backend_buffer_is_host(ids_upload_t->buffer));

                float* x_dst = nullptr;
                if (x_is_host) {
                    x_dst = static_cast<float*>(cg->x_in->data);
                } else {
                    if (x_pack_buf.size() < x_elems) x_pack_buf.resize(x_elems);
                    x_dst = x_pack_buf.data();
                }

                int32_t* ids_dst = nullptr;
                if (ids_is_host) {
                    ids_dst = static_cast<int32_t*>(ids_upload_t->data);
                } else {
                    if (ids_pack_buf.size() < ids_elems) ids_pack_buf.resize(ids_elems, 0);
                    ids_dst = ids_pack_buf.data();
                }

                for (uint32_t i = 0; i < n_chunk; ++i) {
                    const uint32_t p = use_sorted ? sorted_pair_indices[c_begin + i] : (c_begin + i);
                    ids_dst[static_cast<size_t>(i) * static_cast<size_t>(ids_stride)] = pair_slots[p];
                    const float* src_row = x_f32 + static_cast<size_t>(pairs[p].active_tok_idx) * static_cast<size_t>(n_embd);
                    std::memcpy(x_dst + static_cast<size_t>(i) * static_cast<size_t>(n_embd), src_row, row_bytes);
                }

                upload_eval_inputs(
                    sess.backend,
                    cg->x_in, x_dst, x_bytes, x_is_host,
                    ids_upload_t, ids_dst, ids_bytes, ids_is_host,
                    nullptr, nullptr, 0u, true);
                if (timing) {
                    timing->t_pack_set_us += std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - ts0).count();
                }

                const float* y_ptr = nullptr;
                const int32_t ex_rc = execute_graph_and_readback(sess, la, *cg, nullptr, x_bytes, y_ptr, timing);
                if (ex_rc != kAcrdOk) {
                    return ex_rc;
                }

                const auto tr1 = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                for (uint32_t i = 0; i < n_chunk; ++i) {
                    const uint32_t p = use_sorted ? sorted_pair_indices[c_begin + i] : (c_begin + i);
                    const uint16_t tok = pairs[p].active_tok_idx;
                    const float w = weights_f32[p];
                    reduce_weighted_accum_row_f32(
                        out_f32 + static_cast<size_t>(tok) * static_cast<size_t>(n_embd),
                        y_ptr + static_cast<size_t>(i) * static_cast<size_t>(n_embd),
                        w,
                        n_embd);
                }
                if (timing) {
                    timing->t_reduce_us += std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - tr1).count();
                }
            }

            if (timing) {
                timing->t_total_us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0).count();
            }
            if (out_compute_us) {
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                *out_compute_us = static_cast<uint32_t>(
                    std::min<int64_t>(std::max<int64_t>(us, 1), (std::numeric_limits<uint32_t>::max)()));
            }
            return kAcrdOk;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "accord-expert-worker: on_eval exception: %s\n", e.what());
            return kAcrdErrRuntime;
        } catch (...) {
            return kAcrdErrRuntime;
        }
    }
};

// Static C callback trampolines
int32_t cb_on_hello(void* ud, acrd_expert_hello_t* out_hello) {
    return ud ? static_cast<ExpertWorkerEngine*>(ud)->handle_hello(out_hello) : kAcrdErrInvalidArg;
}

int32_t cb_on_assign(
    void* ud,
    uint64_t plan_epoch,
    uint32_t n_layers,
    uint32_t n_experts,
    uint32_t n_embd,
    uint32_t ff_dim,
    uint32_t flags,
    const uint8_t* model_hash_32,
    const acrd_expert_layer_spec_t* layer_specs,
    size_t n_layer_specs,
    const acrd_expert_id_pair_t* assignments,
    size_t n_assignments,
    uint32_t* out_total_assigned,
    uint64_t* out_allocated_bytes,
    uint32_t* out_reused_count,
    uint8_t* out_missing_bitmap,
    size_t missing_bitmap_len) {
    if (!ud) return kAcrdErrInvalidArg;
    return static_cast<ExpertWorkerEngine*>(ud)->handle_assign(
        plan_epoch, n_layers, n_experts, n_embd, ff_dim, flags, model_hash_32,
        layer_specs, n_layer_specs, assignments, n_assignments,
        out_total_assigned, out_allocated_bytes, out_reused_count,
        out_missing_bitmap, missing_bitmap_len);
}

int32_t cb_on_load(
    void* ud,
    uint64_t plan_epoch,
    uint32_t flags,
    const acrd_expert_load_item_t* items,
    size_t n_items,
    uint32_t* out_total_loaded,
    uint64_t* out_loaded_bytes) {
    if (!ud) return kAcrdErrInvalidArg;
    return static_cast<ExpertWorkerEngine*>(ud)->handle_load(
        plan_epoch, flags, items, n_items, out_total_loaded, out_loaded_bytes);
}

int32_t cb_on_eval(
    void* ud,
    uint64_t plan_epoch,
    uint32_t layer_id,
    uint32_t n_embd,
    uint16_t n_active_tokens,
    uint16_t n_pairs,
    const acrd_expert_eval_pair_t* pairs,
    const float* weights_f32,
    const float* x_f32,
    float* out_f32,
    uint32_t* out_compute_us) {
    if (!ud) return kAcrdErrInvalidArg;
    return static_cast<ExpertWorkerEngine*>(ud)->handle_eval(
        plan_epoch, layer_id, n_embd, n_active_tokens, n_pairs,
        pairs, weights_f32, x_f32, out_f32, out_compute_us);
}

struct ListeningNotify {
    std::atomic<uint16_t> port{ 0 };
};

void cb_on_listening_log(void* ctx, uint16_t bound_port) {
    if (ctx) {
        static_cast<ListeningNotify*>(ctx)->port.store(bound_port, std::memory_order_release);
    }
    std::fprintf(stderr, "accord-expert-worker: listening on port %u\n", static_cast<unsigned>(bound_port));
    std::fflush(stderr);
}

// ---------------------------------------------------------------------------
// Comprehensive `--selftest`
// ---------------------------------------------------------------------------

float ref_silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

float ref_gelu_tanh(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * x * (1.0f + kCoeff * x * x)));
}

void fill_deterministic_f32(std::vector<float>& dst, uint32_t seed, float scale) {
    uint32_t s = seed ? seed : 0x9e3779b9u;
    for (float& v : dst) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        const float u = static_cast<float>(s & 0xffffu) / 32768.0f - 1.0f;
        v = u * scale;
    }
}

void quantize_and_dequantize_rows(
    ggml_type type,
    const std::vector<float>& src,
    int64_t ne0,
    int64_t ne1,
    std::vector<uint8_t>& out_qbytes,
    std::vector<float>& out_dequant) {
    const size_t row_sz = ggml_row_size(type, ne0);
    out_qbytes.resize(row_sz * static_cast<size_t>(ne1));
    out_dequant.resize(static_cast<size_t>(ne0) * static_cast<size_t>(ne1));

    if (type == GGML_TYPE_F32) {
        std::memcpy(out_qbytes.data(), src.data(), out_qbytes.size());
        out_dequant = src;
        return;
    }

    ggml_quantize_chunk(type, src.data(), out_qbytes.data(), 0, ne1, ne0, nullptr);
    const ggml_type_traits* tr = ggml_get_type_traits(type);
    for (int64_t r = 0; r < ne1; ++r) {
        tr->to_float(
            out_qbytes.data() + static_cast<size_t>(r) * row_sz,
            out_dequant.data() + static_cast<size_t>(r) * static_cast<size_t>(ne0),
            ne0);
    }
}

void eval_expert_ref_row(
    uint32_t act_type,
    uint32_t n_embd,
    uint32_t ff_dim,
    const float* gate_w,
    const float* up_w,
    const float* down_w,
    const float* x,
    float weight,
    float* out_acc,
    float swiglu_clamp_limit = 0.0f) {
    std::vector<float> act(ff_dim, 0.0f);
    for (uint32_t j = 0; j < ff_dim; ++j) {
        double g = 0.0;
        const float* gr = gate_w + static_cast<size_t>(j) * n_embd;
        for (uint32_t d = 0; d < n_embd; ++d) {
            g += static_cast<double>(gr[d]) * static_cast<double>(x[d]);
        }
        const float gf = static_cast<float>(g);
        if (act_type == ACRD_EXPERT_ACT_SILU_NO_GATE) {
            act[j] = ref_silu(gf);
        } else {
            double u = 0.0;
            const float* ur = up_w + static_cast<size_t>(j) * n_embd;
            for (uint32_t d = 0; d < n_embd; ++d) {
                u += static_cast<double>(ur[d]) * static_cast<double>(x[d]);
            }
            const float uf = static_cast<float>(u);
            if (act_type == ACRD_EXPERT_ACT_SWIGLU) {
                if (swiglu_clamp_limit > 0.0f && std::isfinite(swiglu_clamp_limit)) {
                    const float g_clamped = std::min(gf, swiglu_clamp_limit);
                    const float u_clamped = std::max(-swiglu_clamp_limit, std::min(uf, swiglu_clamp_limit));
                    act[j] = ref_silu(g_clamped) * u_clamped;
                } else {
                    act[j] = ref_silu(gf) * uf;
                }
            } else if (act_type == ACRD_EXPERT_ACT_GEGLU) {
                act[j] = ref_gelu_tanh(gf) * uf;
            } else {
                act[j] = (gf > 0.0f ? gf : 0.0f) * uf;
            }
        }
    }
    for (uint32_t d = 0; d < n_embd; ++d) {
        double acc = 0.0;
        const float* dr = down_w + static_cast<size_t>(d) * ff_dim;
        for (uint32_t j = 0; j < ff_dim; ++j) {
            acc += static_cast<double>(dr[j]) * static_cast<double>(act[j]);
        }
        out_acc[d] += weight * static_cast<float>(acc);
    }
}

double compute_cosine_similarity(double dot, double na, double nb) noexcept {
    if (na > 0.0 && nb > 0.0) {
        return dot / (std::sqrt(na) * std::sqrt(nb));
    }
    return (na == 0.0 && nb == 0.0) ? 1.0 : 0.0;
}

struct TempSecretFile {
    std::string path;
    TempSecretFile() = default;
    ~TempSecretFile() {
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
    bool create(const std::string& hex64) {
#if defined(_WIN32)
        char tmp_dir[MAX_PATH] = {};
        const DWORD n = GetTempPathA(MAX_PATH, tmp_dir);
        if (n == 0 || n >= MAX_PATH) return false;
        const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
        const uint64_t ticks = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        path = std::string(tmp_dir) + "accord_expert_selftest_" +
               std::to_string(pid) + "_" + std::to_string(ticks) + ".hex";
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
        const uint64_t ticks = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const char* tmp_env = std::getenv("TMPDIR");
#if defined(__ANDROID__)
        std::string tmp_dir = (tmp_env && *tmp_env) ? std::string(tmp_env) : std::string("/data/local/tmp");
#else
        std::string tmp_dir = (tmp_env && *tmp_env) ? std::string(tmp_env) : std::string("/tmp");
#endif
        while (tmp_dir.size() > 1u && tmp_dir.back() == '/') {
            tmp_dir.pop_back();
        }
        const std::string sep = (tmp_dir == "/") ? "" : "/";
        path = tmp_dir + sep + "accord_expert_selftest_" +
               std::to_string(pid) + "_" + std::to_string(ticks) + ".hex";
#endif
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f << hex64 << "\n";
        f.close();
        if (!f) return false;
#if !defined(_WIN32)
        if (chmod(path.c_str(), 0600) != 0) return false;
#endif
        return true;
    }
};

struct ClientGuard {
    acrd_expert_client_t* p = nullptr;
    explicit ClientGuard(acrd_expert_client_t* c) noexcept : p(c) {}
    ~ClientGuard() { if (p) acrd_expert_client_destroy(p); }
    ClientGuard(const ClientGuard&) = delete;
    ClientGuard& operator=(const ClientGuard&) = delete;
};

int run_selftest(const ExpertWorkerCli& cli) {
    std::fprintf(stderr, "accord-expert-worker --selftest: backend=%s threads=%d\n",
                 cli.backend.c_str(), cli.threads > 0 ? cli.threads : default_cpu_threads());
    std::fflush(stderr);

    ExpertWorkerEngine eng;
    eng.init(cli);

    std::string fmt_list;
    for (size_t i = 0; i < eng.supported_formats.size(); ++i) {
        if (i > 0) fmt_list += ", ";
        const char* tn = ggml_type_name(static_cast<ggml_type>(eng.supported_formats[i]));
        fmt_list += tn ? tn : "?";
    }
    std::fprintf(stderr, "  initialized backend=%s device=\"%s\" formats=%zu [%s] budget=%.2f GiB\n",
                 eng.backend_name.c_str(), eng.device_desc.c_str(),
                 eng.supported_formats.size(), fmt_list.c_str(),
                 static_cast<double>(eng.max_ram_bytes) / static_cast<double>(kGiB));
    if (eng.backend_name == "hexagon" || eng.sessions.size() > 1u) {
        std::fprintf(stderr, "  hexagon_sessions=%zu devices=%s\n",
                     eng.sessions.size(), eng.format_session_devices_csv().c_str());
    }
    std::fflush(stderr);

    auto fail = [](const char* msg) -> int {
        std::fprintf(stderr, "SELFTEST FAIL: %s\n", msg);
        std::fflush(stderr);
        return 1;
    };

    // 0. Hexagon auto-budget helper unit test
    {
        if (compute_hexagon_auto_budget_bytes(0ull, 10ull * kGiB) != 6ull * kGiB) {
            return fail("hexagon auto-budget (0, 10 GiB) expected 6 GiB");
        }
        if (compute_hexagon_auto_budget_bytes(0ull, 4ull * kGiB) != 2ull * kGiB) {
            return fail("hexagon auto-budget (0, 4 GiB) expected 2 GiB");
        }
        if (compute_hexagon_auto_budget_bytes(3ull * kGiB, 10ull * kGiB) != 2560ull * kMiB) {
            return fail("hexagon auto-budget (3 GiB, 10 GiB) expected 2.5 GiB");
        }
        if (compute_hexagon_auto_budget_bytes(0ull, 0ull) != 2ull * kGiB) {
            return fail("hexagon auto-budget (0, 0) expected 2 GiB fallback");
        }
        if (compute_hexagon_auto_budget_bytes(512ull * kMiB, 10ull * kGiB) != 384ull * kMiB) {
            return fail("hexagon auto-budget (512 MiB, 10 GiB) expected 384 MiB");
        }
        std::fprintf(stderr, "  [PASS] hexagon auto-budget helper (0/10G->6G, 0/4G->2G, 3G/10G->2.5G, 0/0->2G)\n");
    }

    // 0a. Hexagon virtual multi-session helper & layer-split placement unit tests
    {
        using accord_llama_wrapper::assign_layers_to_sessions;
        using accord_llama_wrapper::compute_hexagon_session_count;
        using accord_llama_wrapper::format_hexagon_devices_env;
        using accord_llama_wrapper::parse_hexagon_sessions_spec;

        if (compute_hexagon_session_count(2ull * kGiB, 0) != 1u ||
            compute_hexagon_session_count(static_cast<uint64_t>(3.1 * static_cast<double>(kGiB)), 0) != 1u ||
            compute_hexagon_session_count(static_cast<uint64_t>(3.94 * static_cast<double>(kGiB)), 0) != 2u ||
            compute_hexagon_session_count(6ull * kGiB, 0) != 2u ||
            compute_hexagon_session_count(static_cast<uint64_t>(7.6 * static_cast<double>(kGiB)), 0) != 3u ||
            compute_hexagon_session_count(14ull * kGiB, 0) != 4u ||
            compute_hexagon_session_count(14ull * kGiB, 1) != 1u ||
            compute_hexagon_session_count(2ull * kGiB, 3) != 3u) {
            return fail("compute_hexagon_session_count edge-case mismatch");
        }
        if (!format_hexagon_devices_env(1u).empty() ||
            format_hexagon_devices_env(2u) != "HTP0:0,HTP0:1" ||
            format_hexagon_devices_env(3u) != "HTP0:0,HTP0:1,HTP0:2" ||
            format_hexagon_devices_env(4u) != "HTP0:0,HTP0:1,HTP0:2,HTP0:3") {
            return fail("format_hexagon_devices_env output mismatch");
        }
        int parsed_hs = -1;
        if (!parse_hexagon_sessions_spec("auto", parsed_hs) || parsed_hs != 0 ||
            !parse_hexagon_sessions_spec("2", parsed_hs) || parsed_hs != 2 ||
            parse_hexagon_sessions_spec("0", parsed_hs) ||
            parse_hexagon_sessions_spec("5", parsed_hs)) {
            return fail("parse_hexagon_sessions_spec validation mismatch");
        }

        // Contiguous equal split: 10 equal layers, S=2 -> L0..L4 -> S0, L5..L9 -> S1.
        {
            const std::vector<uint64_t> equal_10(10u, 500ull * kMiB);
            std::vector<uint64_t> eq_loads;
            const std::vector<uint32_t> eq_sid = assign_layers_to_sessions(2u, equal_10, {}, &eq_loads);
            if (eq_sid.size() != 10u || eq_loads.size() != 2u ||
                eq_loads[0] != 5ull * 500ull * kMiB || eq_loads[1] != 5ull * 500ull * kMiB) {
                return fail("assign_layers_to_sessions contiguous equal split loads mismatch");
            }
            for (size_t i = 0u; i < 10u; ++i) {
                if (eq_sid[i] != (i < 5u ? 0u : 1u)) {
                    return fail("assign_layers_to_sessions equal split was not contiguous L0..L4 / L5..L9");
                }
            }
        }
        // Unequal Painter's Partition DP checks:
        {
            const std::vector<uint64_t> unequal_10 = {
                500ull, 500ull, 500ull, 500ull, 500ull,
                250ull, 250ull, 250ull, 250ull, 250ull,
            };
            std::vector<uint64_t> u_loads;
            const std::vector<uint32_t> u_sid = assign_layers_to_sessions(2u, unequal_10, {}, &u_loads);
            if (u_sid.size() != 10u || u_loads[0] != 2000ull || u_loads[1] != 1750ull) {
                return fail("assign_layers_to_sessions unequal Painter's Partition load mismatch");
            }
            for (size_t i = 0u; i < 10u; ++i) {
                if (u_sid[i] != (i < 4u ? 0u : 1u)) {
                    return fail("assign_layers_to_sessions unequal split was not L0..L3 / L4..L9");
                }
            }

            const std::vector<uint64_t> sym_4 = { 100ull, 50ull, 50ull, 100ull };
            std::vector<uint64_t> s_loads;
            const std::vector<uint32_t> s_sid = assign_layers_to_sessions(2u, sym_4, {}, &s_loads);
            if (s_sid.size() != 4u || s_sid[0] != 0u || s_sid[1] != 0u || s_sid[2] != 1u || s_sid[3] != 1u ||
                s_loads[0] != 150ull || s_loads[1] != 150ull) {
                return fail("assign_layers_to_sessions symmetric [100,50,50,100] split mismatch");
            }
        }

        // Contiguous placement + KEEP_EXISTING pinning stability across reconnects (including 0-byte layers)
        const std::vector<uint64_t> init_sizes = {
            580ull * kMiB, 580ull * kMiB, 580ull * kMiB, 580ull * kMiB, 0ull,
            580ull * kMiB, 580ull * kMiB, 580ull * kMiB, 580ull * kMiB, 580ull * kMiB,
        };
        std::vector<uint64_t> loads1;
        const std::vector<uint32_t> sid1 = assign_layers_to_sessions(2u, init_sizes, {}, &loads1);
        if (sid1.size() != init_sizes.size() || loads1.size() != 2u ||
            sid1[0] != 0u || sid1[1] != 0u || sid1[2] != 0u || sid1[3] != 0u ||
            sid1[4] != 0u ||
            sid1[5] != 1u || sid1[6] != 1u || sid1[7] != 1u || sid1[8] != 1u || sid1[9] != 1u ||
            loads1[0] != 4ull * 580ull * kMiB || loads1[1] != 5ull * 580ull * kMiB) {
            return fail("assign_layers_to_sessions initial contiguous packing mismatch");
        }
        // Reconnect: keep existing layers pinned and activate layer 4 (580 MiB) -> must go to session 0 (4L -> 5L).
        std::vector<uint64_t> reconn_sizes = init_sizes;
        reconn_sizes[4] = 580ull * kMiB;
        std::vector<int32_t> pinned(init_sizes.size(), -1);
        for (size_t i = 0u; i < init_sizes.size(); ++i) {
            if (init_sizes[i] > 0ull) {
                pinned[i] = static_cast<int32_t>(sid1[i]);
            }
        }
        std::vector<uint64_t> loads2;
        const std::vector<uint32_t> sid2 = assign_layers_to_sessions(2u, reconn_sizes, pinned, &loads2);
        for (size_t i = 0u; i < init_sizes.size(); ++i) {
            if (init_sizes[i] > 0ull && sid2[i] != sid1[i]) {
                return fail("assign_layers_to_sessions broke KEEP_EXISTING pinned layer stability");
            }
        }
        if (sid2[4] != 0u || loads2[0] != 5ull * 580ull * kMiB || loads2[1] != 5ull * 580ull * kMiB) {
            return fail("assign_layers_to_sessions failed to balance new layer around pinned layers");
        }
        // Tie-break check in KEEP_EXISTING: equal session loads prefer immediately preceding layer's session.
        {
            const std::vector<uint64_t> tie_sizes = { 1000ull, 1000ull, 500ull };
            const std::vector<int32_t> tie_pinned = { 0, 1, -1 };
            std::vector<uint64_t> tie_loads;
            const std::vector<uint32_t> tie_sid = assign_layers_to_sessions(2u, tie_sizes, tie_pinned, &tie_loads);
            if (tie_sid[0] != 0u || tie_sid[1] != 1u || tie_sid[2] != 1u ||
                tie_loads[0] != 1000ull || tie_loads[1] != 1500ull) {
                return fail("assign_layers_to_sessions KEEP_EXISTING tie-break contiguity mismatch");
            }
        }

        // CLI & env ACCORD_HEXAGON_SESSIONS parsing checks
        {
            ScopedEnvVar env_guard;
            env_guard.set("ACCORD_HEXAGON_SESSIONS", "3");
            const char* argv_env[] = { "accord-engine-llamacpp", "--accord-expert-worker" };
            const ExpertWorkerCli c_env = parse_cli(2, argv_env);
            if (c_env.hexagon_sessions != 3) {
                return fail("ACCORD_HEXAGON_SESSIONS env fallback expected 3");
            }
            const char* argv_cli[] = {
                "accord-engine-llamacpp", "--accord-expert-worker", "--hexagon-sessions", "2"
            };
            const ExpertWorkerCli c_cli = parse_cli(4, argv_cli);
            if (c_cli.hexagon_sessions != 2) {
                return fail("CLI --hexagon-sessions failed to override ACCORD_HEXAGON_SESSIONS");
            }
            const char* argv_eq[] = {
                "accord-engine-llamacpp", "--accord-expert-worker", "--hexagon-sessions=auto"
            };
            const ExpertWorkerCli c_eq = parse_cli(3, argv_eq);
            if (c_eq.hexagon_sessions != 0) {
                return fail("CLI --hexagon-sessions=auto expected 0");
            }
            bool bad_rejected = false;
            try {
                const char* argv_bad[] = {
                    "accord-engine-llamacpp", "--accord-expert-worker", "--hexagon-sessions", "5"
                };
                (void) parse_cli(4, argv_bad);
            } catch (const std::exception&) {
                bad_rejected = true;
            }
            if (!bad_rejected) {
                return fail("--hexagon-sessions 5 should have been rejected");
            }
            if (c_env.io_timeout_secs != 300u) {
                return fail("default --io-timeout-secs expected 300");
            }
            const char* argv_to_ok[] = {
                "accord-engine-llamacpp", "--accord-expert-worker", "--io-timeout-secs", "86400"
            };
            const ExpertWorkerCli c_to_ok = parse_cli(4, argv_to_ok);
            if (c_to_ok.io_timeout_secs != 86400u) {
                return fail("--io-timeout-secs 86400 expected 86400");
            }
            bool bad_to_rejected = false;
            try {
                const char* argv_to_bad[] = {
                    "accord-engine-llamacpp", "--accord-expert-worker", "--io-timeout-secs", "86401"
                };
                (void) parse_cli(4, argv_to_bad);
            } catch (const std::exception&) {
                bad_to_rejected = true;
            }
            if (!bad_to_rejected) {
                return fail("--io-timeout-secs 86401 should have been rejected");
            }
        }
        std::fprintf(stderr, "  [PASS] hexagon multi-session helpers (count/env/CLI/balanced+KEEP_EXISTING placement)\n");
    }

    // 0b. Transfer & grouped-vs-ragged layout policy unit checks
    {
        if (should_use_async_tensor_xfer(true, "metal") ||
            !should_use_async_tensor_xfer(true, "cuda") ||
            !should_use_async_tensor_xfer(true, "vulkan") ||
            !should_use_async_tensor_xfer(true, "opencl") ||
            should_use_async_tensor_xfer(false, "cuda") ||
            should_use_async_tensor_xfer(false, "cpu")) {
            return fail("should_use_async_tensor_xfer policy check failed");
        }
        if (eng.backend_supports_async_xfer !=
            should_use_async_tensor_xfer(eng.backend_supports_async, eng.backend_name)) {
            return fail("engine backend_supports_async_xfer state mismatch");
        }
        // Small-batch GPU fused reduce allows up to 1.50x padding (e.g. T=2, k=[3,1], P=4),
        // while > 1.50x (T=2, k=[4,1], P=5) and non-fused/large batches keep the 1.25x limit.
        if (!should_use_grouped_layout(2u, 3u, 4u, true) ||
            should_use_grouped_layout(2u, 3u, 4u, false) ||
            should_use_grouped_layout(2u, 4u, 5u, true) ||
            !should_use_grouped_layout(4u, 4u, 11u, true) ||
            should_use_grouped_layout(16u, 3u, 32u, true) ||
            should_use_grouped_layout(2u, 10u, 14u, true) ||
            !should_use_grouped_layout(16u, 4u, 52u, false)) {
            return fail("should_use_grouped_layout policy check failed");
        }
        if (compute_cosine_similarity(0.0, 0.0, 1.0) != 0.0 ||
            compute_cosine_similarity(0.0, 1.0, 0.0) != 0.0 ||
            compute_cosine_similarity(0.0, 0.0, 0.0) != 1.0) {
            return fail("compute_cosine_similarity helper check failed");
        }
        if (bucket_k_slot(0u, 16u) != 1u ||
            bucket_k_slot(1u, 16u) != 1u ||
            bucket_k_slot(2u, 16u) != 2u ||
            bucket_k_slot(3u, 16u) != 4u ||
            bucket_k_slot(4u, 16u) != 4u ||
            bucket_k_slot(5u, 16u) != 8u ||
            bucket_k_slot(8u, 16u) != 8u ||
            bucket_k_slot(9u, 16u) != 16u ||
            bucket_k_slot(16u, 16u) != 16u ||
            bucket_k_slot(17u, 1536u) != 17u ||
            bucket_k_slot(3u, 3u) != 3u) {
            return fail("bucket_k_slot helper check failed");
        }
        std::fprintf(stderr,
                     "  [PASS] transfer/layout policy (async_xfer=%d for %s, grouped 1.50x small-batch GPU fused)\n",
                     eng.backend_supports_async_xfer ? 1 : 0, eng.backend_name.c_str());
    }

    // 1. All 4 act_type values (SwiGLU, GeGLU, ReGLU, SiLU_NoGate) vs scalar F32 reference
    {
        const uint32_t embd = 64;
        const uint32_t ff = 96;
        const uint32_t n_exp = 2;
        const uint32_t act_types[4] = {
            ACRD_EXPERT_ACT_SWIGLU,
            ACRD_EXPERT_ACT_GEGLU,
            ACRD_EXPERT_ACT_RELU2,
            ACRD_EXPERT_ACT_SILU_NO_GATE,
        };
        const char* act_names[4] = { "SwiGLU", "GeGLU", "ReGLU", "SiLU_NoGate" };

        for (int ai = 0; ai < 4; ++ai) {
            const uint32_t act_t = act_types[ai];
            const bool no_gate = (act_t == ACRD_EXPERT_ACT_SILU_NO_GATE);

            acrd_expert_layer_spec_t spec{};
            spec.gate_format_id = GGML_TYPE_F32;
            spec.up_format_id = GGML_TYPE_F32;
            spec.down_format_id = GGML_TYPE_F32;
            spec.flags = act_t;

            acrd_expert_id_pair_t assigns[2] = { { 0, 0 }, { 0, 1 } };
            uint32_t tot_a = 0, reused = 0;
            uint64_t alloc_b = 0;
            if (eng.handle_assign(10u + static_cast<uint64_t>(ai), 1, n_exp, embd, ff,
                                  ACRD_ASSIGN_FLAG_RESET, nullptr, &spec, 1, assigns, 2,
                                  &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk) {
                return fail("act_type assign failed");
            }

            std::vector<std::vector<float>> gates(n_exp), ups(n_exp), downs(n_exp);
            std::vector<acrd_expert_load_item_t> items(n_exp);
            for (uint32_t e = 0; e < n_exp; ++e) {
                gates[e].resize(static_cast<size_t>(embd) * ff);
                ups[e].resize(no_gate ? 0u : static_cast<size_t>(embd) * ff);
                downs[e].resize(static_cast<size_t>(ff) * embd);
                fill_deterministic_f32(gates[e], 100u + static_cast<uint32_t>(ai) * 17u + e * 3u, 0.25f);
                if (!no_gate) {
                    fill_deterministic_f32(ups[e], 200u + static_cast<uint32_t>(ai) * 19u + e * 5u, 0.25f);
                }
                fill_deterministic_f32(downs[e], 300u + static_cast<uint32_t>(ai) * 23u + e * 7u, 0.25f);

                items[e].layer_id = 0;
                items[e].expert_id = static_cast<uint16_t>(e);
                items[e].gate_ptr = reinterpret_cast<const uint8_t*>(gates[e].data());
                items[e].gate_len = static_cast<uint32_t>(gates[e].size() * sizeof(float));
                items[e].up_ptr = no_gate ? nullptr : reinterpret_cast<const uint8_t*>(ups[e].data());
                items[e].up_len = static_cast<uint32_t>(ups[e].size() * sizeof(float));
                items[e].down_ptr = reinterpret_cast<const uint8_t*>(downs[e].data());
                items[e].down_len = static_cast<uint32_t>(downs[e].size() * sizeof(float));
                items[e].extra_ptr = nullptr;
                items[e].extra_len = 0;
            }
            uint32_t tot_l = 0;
            uint64_t load_b = 0;
            if (eng.handle_load(10u + static_cast<uint64_t>(ai), ACRD_EXPERT_LOAD_FLAG_FINAL,
                                items.data(), items.size(), &tot_l, &load_b) != kAcrdOk) {
                return fail("act_type load failed");
            }

            // 3 active tokens: tok 0 hits e0+e1, tok 1 has 0 pairs (must stay +0.0f), tok 2 hits e1
            std::vector<float> x(3u * embd);
            fill_deterministic_f32(x, 777u + static_cast<uint32_t>(ai), 0.75f);
            const acrd_expert_eval_pair_t pairs[3] = { { 0, 0 }, { 0, 1 }, { 2, 1 } };
            const float weights[3] = { 0.65f, 0.35f, 1.0f };
            std::vector<float> out(3u * embd, -999.0f);
            uint32_t cu = 0;
            if (eng.handle_eval(10u + static_cast<uint64_t>(ai), 0, embd, 3, 3,
                                pairs, weights, x.data(), out.data(), &cu) != kAcrdOk) {
                return fail("act_type eval failed");
            }

            std::vector<float> ref(3u * embd, 0.0f);
            for (int p = 0; p < 3; ++p) {
                const uint16_t tok = pairs[p].active_tok_idx;
                const uint16_t eid = pairs[p].expert_id;
                eval_expert_ref_row(
                    act_t, embd, ff,
                    gates[eid].data(),
                    no_gate ? nullptr : ups[eid].data(),
                    downs[eid].data(),
                    x.data() + static_cast<size_t>(tok) * embd,
                    weights[p],
                    ref.data() + static_cast<size_t>(tok) * embd);
            }

            float max_err = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(out[i] - ref[i]));
                dot += static_cast<double>(out[i]) * static_cast<double>(ref[i]);
                na += static_cast<double>(out[i]) * static_cast<double>(out[i]);
                nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double cos_sim = compute_cosine_similarity(dot, na, nb);
            // Verify token 1 (0 pairs) is exact +0.0f
            for (uint32_t d = 0; d < embd; ++d) {
                const float v = out[embd + d];
                if (v != 0.0f || std::signbit(v)) {
                    return fail("0-pair active token was not exact +0.0f");
                }
            }
            // CPU GeGLU uses FP16 LUT (~1.5e-4 err); CUDA F32 MUL_MAT_ID uses TF32 MMA (~8e-4 err);
            // Hexagon tiles F32 weights to FP16 + lowers internal activations to FP16 by default.
            const float tol = eng.is_cpu
                ? ((act_t == ACRD_EXPERT_ACT_GEGLU) ? 5e-4f : 1e-4f)
                : (eng.backend_name == "hexagon" ? 1e-2f : 2e-3f);
            const double min_cos = (eng.backend_name == "hexagon") ? 0.9995 : 0.9999;
            if (max_err > tol || cos_sim < min_cos) {
                std::fprintf(stderr, "SELFTEST FAIL: act_type=%s max_err=%g > %g cos=%.6f\n",
                             act_names[ai], max_err, tol, cos_sim);
                return 1;
            }
            std::fprintf(stderr, "  [PASS] act_type=%s F32 parity max_err=%.3e cos=%.6f (0-pair=+0.0f)\n",
                         act_names[ai], max_err, cos_sim);
        }

        // Verify n_pairs == 0 immediate zero return
        std::vector<float> x0(2u * embd, 1.0f);
        std::vector<float> out0(2u * embd, 42.0f);
        uint32_t cu0 = 99;
        if (eng.handle_eval(13u, 0, embd, 2, 0, nullptr, nullptr, x0.data(), out0.data(), &cu0) != kAcrdOk) {
            return fail("n_pairs == 0 eval failed");
        }
        for (float v : out0) {
            if (v != 0.0f || std::signbit(v)) return fail("n_pairs == 0 did not zero out_rows");
        }

        // Verify SiLU_NoGate rejects non-zero up_len
        {
            std::vector<float> gtmp(static_cast<size_t>(embd) * ff, 0.0f);
            std::vector<float> dtmp(static_cast<size_t>(ff) * embd, 0.0f);
            acrd_expert_load_item_t bad_up = {
                0, 0,
                reinterpret_cast<const uint8_t*>(gtmp.data()), static_cast<uint32_t>(gtmp.size() * 4),
                reinterpret_cast<const uint8_t*>(gtmp.data()), static_cast<uint32_t>(gtmp.size() * 4),
                reinterpret_cast<const uint8_t*>(dtmp.data()), static_cast<uint32_t>(dtmp.size() * 4),
                nullptr, 0
            };
            uint32_t tl = 0;
            uint64_t lb = 0;
            if (eng.handle_load(13u, 0, &bad_up, 1, &tl, &lb) == kAcrdOk) {
                return fail("SiLU_NoGate unexpectedly accepted up_len != 0");
            }
        }
        std::fprintf(stderr, "  [PASS] n_pairs=0 immediate zeroing & SiLU_NoGate up_len==0 enforcement\n");

        // 1b. Clamped SwiGLU (ACRD_CAP_EXPERT_SWIGLU_CLAMP, limit = 10.0f / f16 = 0x4900)
        {
            // Unit checks for binary16 clamp decoding & ExpertLayerSpec::flags validation
            float f16_val = 0.0f;
            if (!decode_positive_finite_f16(0x4900u, f16_val) || f16_val != 10.0f ||
                !decode_positive_finite_f16(0x3C00u, f16_val) || f16_val != 1.0f ||
                !decode_positive_finite_f16(0x7BFFu, f16_val) || f16_val != 65504.0f ||
                !decode_positive_finite_f16(0x0001u, f16_val) || f16_val != std::ldexp(1.0f, -24)) {
                return fail("decode_positive_finite_f16 valid cases mismatch");
            }
            const uint16_t bad_f16s[] = { 0x0000u, 0x8000u, 0xC900u, 0x7C00u, 0xFC00u, 0x7E00u, 0x7C01u };
            for (const uint16_t bf : bad_f16s) {
                if (decode_positive_finite_f16(bf, f16_val)) {
                    return fail("decode_positive_finite_f16 accepted invalid binary16");
                }
            }

            uint32_t p_act = 0u;
            uint16_t p_cf16 = 0u;
            float p_clim = 0.0f;
            const uint32_t clamp10_flags =
                (static_cast<uint32_t>(0x4900u) << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_SWIGLU;
            if (!parse_layer_spec_flags(clamp10_flags, p_act, p_cf16, p_clim) ||
                p_act != ACRD_EXPERT_ACT_SWIGLU || p_cf16 != 0x4900u || p_clim != 10.0f) {
                return fail("parse_layer_spec_flags failed for SwiGLU clamp 0x4900");
            }
            const uint32_t bad_flags_list[] = {
                0x00000010u,                                                      // reserved bit 4
                0x49000010u,                                                      // reserved bit + clamp
                (0x4900u << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_GEGLU, // non-SwiGLU clamp
                (0x4900u << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_RELU2,
                (0x4900u << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_SILU_NO_GATE,
                (0x8000u << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_SWIGLU, // -0.0
                (0xC900u << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_SWIGLU, // -10.0
                (0x7C00u << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_SWIGLU, // +Inf
                (0x7E00u << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_SWIGLU, // NaN
            };
            for (const uint32_t bf : bad_flags_list) {
                if (parse_layer_spec_flags(bf, p_act, p_cf16, p_clim)) {
                    return fail("parse_layer_spec_flags accepted invalid flags");
                }
                acrd_expert_layer_spec_t bad_sp{ GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, bf };
                acrd_expert_id_pair_t ba{ 0, 0 };
                uint32_t ta = 0, ru = 0;
                uint64_t ab = 0;
                if (eng.handle_assign(199u, 1, 1, embd, ff, ACRD_ASSIGN_FLAG_RESET, nullptr,
                                      &bad_sp, 1, &ba, 1, &ta, &ab, &ru, nullptr, 0) != kAcrdErrInvalidArg) {
                    return fail("handle_assign accepted invalid swiglu_clamp spec flags");
                }
            }

            acrd_expert_hello_t h_cap{};
            acrd_expert_hello_stamp_abi(&h_cap);
            if (eng.handle_hello(&h_cap) != kAcrdOk) {
                return fail("handle_hello failed in swiglu_clamp check");
            }
            const bool cap_set = (h_cap.capabilities & ACRD_CAP_EXPERT_SWIGLU_CLAMP) != 0ull;
            if (cap_set != eng.supports_swiglu_clamp() || !cap_set) {
                return fail("ACRD_CAP_EXPERT_SWIGLU_CLAMP capability bit mismatch");
            }

            // 1b-i. Direct op-level `ggml_swiglu_clamp(L=10.0f)` + fallback parity on active backend
            // (no matmul TF32 noise): exercises gate > +10, gate < -10, up > +10, up < -10, and interior values.
            double op_rel_l2 = 0.0;
            double op_fb_rel_l2 = 0.0;
            double op_vs_unclamped = 0.0;
            {
                constexpr int64_t n_op = 256;
                std::vector<float> g_in(static_cast<size_t>(n_op));
                std::vector<float> u_in(static_cast<size_t>(n_op));
                for (int64_t i = 0; i < n_op; ++i) {
                    g_in[static_cast<size_t>(i)] = -20.0f + 40.0f * static_cast<float>(i) / static_cast<float>(n_op - 1);
                    u_in[static_cast<size_t>(i)] = 20.0f - 40.0f * static_cast<float>((i * 37) % n_op) / static_cast<float>(n_op - 1);
                }
                std::vector<float> op_ref(static_cast<size_t>(n_op));
                std::vector<float> op_unclamped(static_cast<size_t>(n_op));
                for (size_t i = 0; i < static_cast<size_t>(n_op); ++i) {
                    const float gv = g_in[i];
                    const float uv = u_in[i];
                    const float gc = std::min(gv, 10.0f);
                    const float uc = std::max(-10.0f, std::min(uv, 10.0f));
                    op_ref[i] = ref_silu(gc) * uc;
                    op_unclamped[i] = ref_silu(gv) * uv;
                }
                auto run_op_clamp = [&](bool use_native, std::vector<float>& op_out) -> bool {
                    std::vector<uint8_t> omem(ggml_tensor_overhead() * 16u + ggml_graph_overhead() + 4096u);
                    ggml_init_params ogp = { omem.size(), omem.data(), /*no_alloc=*/true };
                    ggml_context* octx = ggml_init(ogp);
                    if (!octx) return false;
                    ggml_tensor* gt = ggml_new_tensor_2d(octx, GGML_TYPE_F32, 64, 4);
                    ggml_tensor* ut = ggml_new_tensor_2d(octx, GGML_TYPE_F32, 64, 4);
                    ggml_set_input(gt);
                    ggml_set_input(ut);
                    ggml_tensor* ot = nullptr;
                    if (use_native) {
                        ot = ggml_swiglu_clamp(octx, gt, ut, 10.0f);
                    } else {
                        const float neg_inf = -std::numeric_limits<float>::infinity();
                        ot = ggml_swiglu_split(octx, ggml_clamp(octx, gt, neg_inf, 10.0f), ggml_clamp(octx, ut, -10.0f, 10.0f));
                    }
                    ggml_set_output(ot);
                    ggml_cgraph* ogf = ggml_new_graph(octx);
                    ggml_build_forward_expand(ogf, ot);
                    ggml_gallocr_t oalloc = ggml_gallocr_new(eng.buft);
                    if (!oalloc || !ggml_gallocr_alloc_graph(oalloc, ogf)) {
                        if (oalloc) ggml_gallocr_free(oalloc);
                        ggml_free(octx);
                        return false;
                    }
                    ggml_backend_tensor_set(gt, g_in.data(), 0u, g_in.size() * sizeof(float));
                    ggml_backend_tensor_set(ut, u_in.data(), 0u, u_in.size() * sizeof(float));
                    const enum ggml_status ost = ggml_backend_graph_compute(eng.backend, ogf);
                    op_out.assign(static_cast<size_t>(n_op), 0.0f);
                    if (ost == GGML_STATUS_SUCCESS) {
                        ggml_backend_tensor_get(ot, op_out.data(), 0u, op_out.size() * sizeof(float));
                    }
                    ggml_gallocr_free(oalloc);
                    ggml_free(octx);
                    return ost == GGML_STATUS_SUCCESS;
                };
                auto rel_l2_vec = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
                    double d_sq = 0.0, r_sq = 0.0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                        d_sq += d * d;
                        r_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
                    }
                    return (r_sq > 0.0) ? std::sqrt(d_sq / r_sq) : std::sqrt(d_sq);
                };
                std::vector<float> op_out;
                if (!run_op_clamp(eng.backend_supports_swiglu_clamp_native, op_out)) {
                    return fail("swiglu_clamp op-level compute failed");
                }
                op_rel_l2 = rel_l2_vec(op_out, op_ref);
                op_vs_unclamped = rel_l2_vec(op_out, op_unclamped);
                const double op_tol = (eng.backend_name == "hexagon") ? 5e-3 : 1e-5;
                if (op_rel_l2 >= op_tol || op_vs_unclamped < 0.2) {
                    std::fprintf(stderr, "SELFTEST FAIL: swiglu_clamp op rel_l2=%.3e vs_unclamped=%.3e\n",
                                 op_rel_l2, op_vs_unclamped);
                    return 1;
                }
                if (eng.backend_supports_swiglu_clamp_native && eng.backend_supports_swiglu_clamp_fallback) {
                    std::vector<float> op_fb_out;
                    if (!run_op_clamp(false, op_fb_out)) {
                        return fail("swiglu_clamp op-level fallback compute failed");
                    }
                    op_fb_rel_l2 = rel_l2_vec(op_fb_out, op_ref);
                    if (op_fb_rel_l2 >= op_tol) {
                        std::fprintf(stderr, "SELFTEST FAIL: swiglu_clamp op fallback rel_l2=%.3e >= %.1e\n",
                                     op_fb_rel_l2, op_tol);
                        return 1;
                    }
                }
            }

            // 1b-ii. Full MoE expert parity check with large gate/up activations so both gate > 10, gate < -10,
            // up > 10, and up < -10 occur and saturate identically to silu(min(g, 10)) * clamp(u, -10, 10).
            std::vector<std::vector<float>> cg(n_exp), cu_w(n_exp), cd(n_exp);
            std::vector<acrd_expert_load_item_t> citems(n_exp);
            for (uint32_t e = 0; e < n_exp; ++e) {
                cg[e].resize(static_cast<size_t>(embd) * ff);
                cu_w[e].resize(static_cast<size_t>(embd) * ff);
                cd[e].resize(static_cast<size_t>(ff) * embd);
                fill_deterministic_f32(cg[e], 9101u + e * 17u, 1.5f);
                fill_deterministic_f32(cu_w[e], 9203u + e * 19u, 1.5f);
                fill_deterministic_f32(cd[e], 9307u + e * 23u, 0.125f);
                citems[e] = {
                    0, static_cast<uint16_t>(e),
                    reinterpret_cast<const uint8_t*>(cg[e].data()), static_cast<uint32_t>(cg[e].size() * sizeof(float)),
                    reinterpret_cast<const uint8_t*>(cu_w[e].data()), static_cast<uint32_t>(cu_w[e].size() * sizeof(float)),
                    reinterpret_cast<const uint8_t*>(cd[e].data()), static_cast<uint32_t>(cd[e].size() * sizeof(float)),
                    nullptr, 0
                };
            }

            std::vector<float> cx(embd);
            fill_deterministic_f32(cx, 9409u, 3.0f);

            // Confirm test inputs actually saturate gate > 10, gate < -10, up > 10, up < -10.
            bool saw_g_hi = false, saw_g_lo = false, saw_u_hi = false, saw_u_lo = false;
            for (uint32_t e = 0; e < n_exp; ++e) {
                for (uint32_t j = 0; j < ff; ++j) {
                    double gv = 0.0, uv = 0.0;
                    for (uint32_t d = 0; d < embd; ++d) {
                        gv += static_cast<double>(cg[e][static_cast<size_t>(j) * embd + d]) * static_cast<double>(cx[d]);
                        uv += static_cast<double>(cu_w[e][static_cast<size_t>(j) * embd + d]) * static_cast<double>(cx[d]);
                    }
                    if (gv > 12.0) saw_g_hi = true;
                    if (gv < -12.0) saw_g_lo = true;
                    if (uv > 12.0) saw_u_hi = true;
                    if (uv < -12.0) saw_u_lo = true;
                }
            }
            if (!saw_g_hi || !saw_g_lo || !saw_u_hi || !saw_u_lo) {
                return fail("swiglu_clamp selftest inputs did not exercise both gate and up saturation");
            }

            const acrd_expert_id_pair_t cassigns[2] = { { 0, 0 }, { 0, 1 } };
            const acrd_expert_eval_pair_t cpairs[2] = { { 0, 0 }, { 0, 1 } };
            const float cweights[2] = { 0.6f, 0.4f };

            auto compute_rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
                double diff_sq = 0.0, ref_sq = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                    diff_sq += d * d;
                    ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
                }
                return (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
            };

            std::vector<float> ref_clamped(embd, 0.0f);
            std::vector<float> ref_unclamped(embd, 0.0f);
            for (int p = 0; p < 2; ++p) {
                eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                                    cg[p].data(), cu_w[p].data(), cd[p].data(),
                                    cx.data(), cweights[p], ref_clamped.data(), 10.0f);
                eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                                    cg[p].data(), cu_w[p].data(), cd[p].data(),
                                    cx.data(), cweights[p], ref_unclamped.data(), 0.0f);
            }

            // Run clamped SwiGLU (limit = 10.0f, f16 = 0x4900)
            acrd_expert_layer_spec_t cspec{ GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, clamp10_flags };
            uint32_t cta = 0, cru = 0, ctl = 0, ccu = 0;
            uint64_t cab = 0, clb = 0;
            if (eng.handle_assign(16u, 1, n_exp, embd, ff, ACRD_ASSIGN_FLAG_RESET, nullptr,
                                  &cspec, 1, cassigns, 2, &cta, &cab, &cru, nullptr, 0) != kAcrdOk ||
                eng.handle_load(16u, ACRD_EXPERT_LOAD_FLAG_FINAL, citems.data(), citems.size(), &ctl, &clb) != kAcrdOk) {
                return fail("swiglu_clamp assign/load failed");
            }
            std::vector<float> out_clamped(embd, 0.0f);
            if (eng.handle_eval(16u, 0, embd, 1, 2, cpairs, cweights, cx.data(), out_clamped.data(), &ccu) != kAcrdOk) {
                return fail("swiglu_clamp eval failed");
            }
            const double rel_l2_clamped = compute_rel_l2(out_clamped, ref_clamped);
            const double rel_l2_vs_unclamped = compute_rel_l2(out_clamped, ref_unclamped);
            // CPU F32 MUL_MAT_ID is exact FP32 (< 1e-5); CUDA F32 MUL_MAT_ID uses TF32 MMA (~8e-4);
            // Hexagon lowers F32 activations to FP16 (~3e-3).
            const double moe_clamp_tol = eng.is_cpu
                ? 1e-5
                : (eng.backend_name == "hexagon" ? 5e-3 : 2e-3);
            if (rel_l2_clamped >= moe_clamp_tol || rel_l2_vs_unclamped < 0.05) {
                std::fprintf(stderr,
                             "SELFTEST FAIL: swiglu_clamp(10.0) moe rel_l2=%.3e (tol=%.1e) vs_unclamped=%.3e\n",
                             rel_l2_clamped, moe_clamp_tol, rel_l2_vs_unclamped);
                return 1;
            }

            // Also verify clamp + swiglu_split fallback path when native flag is off
            double rel_l2_fallback = 0.0;
            double rel_l2_native_vs_fallback = 0.0;
            if (eng.backend_supports_swiglu_clamp_native && eng.backend_supports_swiglu_clamp_fallback) {
                eng.backend_supports_swiglu_clamp_native = false;
                eng.invalidate_graph_cache();
                std::vector<float> out_fb(embd, 0.0f);
                const int32_t fb_rc =
                    eng.handle_eval(16u, 0, embd, 1, 2, cpairs, cweights, cx.data(), out_fb.data(), &ccu);
                eng.backend_supports_swiglu_clamp_native = true;
                eng.invalidate_graph_cache();
                if (fb_rc != kAcrdOk) {
                    return fail("swiglu_clamp fallback path eval failed");
                }
                rel_l2_fallback = compute_rel_l2(out_fb, ref_clamped);
                rel_l2_native_vs_fallback = compute_rel_l2(out_clamped, out_fb);
                if (rel_l2_fallback >= moe_clamp_tol || rel_l2_native_vs_fallback >= moe_clamp_tol) {
                    std::fprintf(stderr,
                                 "SELFTEST FAIL: swiglu_clamp fallback rel_l2=%.3e native_vs_fb=%.3e\n",
                                 rel_l2_fallback, rel_l2_native_vs_fallback);
                    return 1;
                }
            }

            // Switch same layer to unclamped SwiGLU (flags = 0) and confirm graph cache differentiates clamp_f16
            acrd_expert_layer_spec_t uspec{ GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, ACRD_EXPERT_ACT_SWIGLU };
            if (eng.handle_assign(17u, 1, n_exp, embd, ff, ACRD_ASSIGN_FLAG_RESET, nullptr,
                                  &uspec, 1, cassigns, 2, &cta, &cab, &cru, nullptr, 0) != kAcrdOk ||
                eng.handle_load(17u, ACRD_EXPERT_LOAD_FLAG_FINAL, citems.data(), citems.size(), &ctl, &clb) != kAcrdOk) {
                return fail("swiglu_clamp unclamped comparison assign/load failed");
            }
            std::vector<float> out_unclamped(embd, 0.0f);
            if (eng.handle_eval(17u, 0, embd, 1, 2, cpairs, cweights, cx.data(), out_unclamped.data(), &ccu) != kAcrdOk) {
                return fail("swiglu_clamp unclamped comparison eval failed");
            }
            const double rel_l2_unclamped = compute_rel_l2(out_unclamped, ref_unclamped);
            const double rel_l2_clamped_vs_live_unclamped = compute_rel_l2(out_clamped, out_unclamped);
            if (rel_l2_unclamped >= moe_clamp_tol || rel_l2_clamped_vs_live_unclamped < 0.05) {
                std::fprintf(stderr,
                             "SELFTEST FAIL: unclamped SwiGLU rel_l2=%.3e clamped_vs_unclamped=%.3e\n",
                             rel_l2_unclamped, rel_l2_clamped_vs_live_unclamped);
                return 1;
            }
            std::fprintf(
                stderr,
                "  [PASS] swiglu_clamp(L=10.0/0x4900, native=%d) op_rel_l2=%.3e op_fb_rel_l2=%.3e moe_rel_l2=%.3e vs_unclamped=%.3e\n",
                eng.backend_supports_swiglu_clamp_native ? 1 : 0,
                op_rel_l2, op_fb_rel_l2, rel_l2_clamped, rel_l2_clamped_vs_live_unclamped);
        }

        // Verify both small-batch grouped-padded (1.50x: T=2, k=[3,1], P=4) and
        // ragged-fallback (1.60x: T=2, k=[4,1], P=5) weighted-reduce parity on 4 experts
        // using Q8_0 (supported across CPU/CUDA/Metal/OpenCL/Hexagon), plus F32 grouped-T5
        // parity on backends unaffected by upstream ggml-hexagon's tiled-F32 HMX bug.
        {
            const uint32_t p_embd = 64u;
            const uint32_t p_ff = 96u;
            const uint32_t p_nexp = 4u;
            acrd_expert_id_pair_t passigns[4] = { { 0, 0 }, { 0, 1 }, { 0, 2 }, { 0, 3 } };

            std::vector<std::vector<float>> pg(p_nexp), pu(p_nexp), pd(p_nexp);
            std::vector<std::vector<uint8_t>> pg_q(p_nexp), pu_q(p_nexp), pd_q(p_nexp);
            std::vector<std::vector<float>> pg_d(p_nexp), pu_d(p_nexp), pd_d(p_nexp);
            std::vector<acrd_expert_load_item_t> pitems_q(p_nexp);
            for (uint32_t e = 0; e < p_nexp; ++e) {
                pg[e].resize(static_cast<size_t>(p_embd) * p_ff);
                pu[e].resize(static_cast<size_t>(p_embd) * p_ff);
                pd[e].resize(static_cast<size_t>(p_ff) * p_embd);
                fill_deterministic_f32(pg[e], 410u + e * 11u, 0.2f);
                fill_deterministic_f32(pu[e], 510u + e * 13u, 0.2f);
                fill_deterministic_f32(pd[e], 610u + e * 17u, 0.2f);
                quantize_and_dequantize_rows(GGML_TYPE_Q8_0, pg[e], p_embd, p_ff, pg_q[e], pg_d[e]);
                quantize_and_dequantize_rows(GGML_TYPE_Q8_0, pu[e], p_embd, p_ff, pu_q[e], pu_d[e]);
                quantize_and_dequantize_rows(GGML_TYPE_Q8_0, pd[e], p_ff, p_embd, pd_q[e], pd_d[e]);
                pitems_q[e].layer_id = 0;
                pitems_q[e].expert_id = static_cast<uint16_t>(e);
                pitems_q[e].gate_ptr = pg_q[e].data();
                pitems_q[e].gate_len = static_cast<uint32_t>(pg_q[e].size());
                pitems_q[e].up_ptr = pu_q[e].data();
                pitems_q[e].up_len = static_cast<uint32_t>(pu_q[e].size());
                pitems_q[e].down_ptr = pd_q[e].data();
                pitems_q[e].down_len = static_cast<uint32_t>(pd_q[e].size());
                pitems_q[e].extra_ptr = nullptr;
                pitems_q[e].extra_len = 0;
            }

            acrd_expert_layer_spec_t pspec_q{};
            pspec_q.gate_format_id = GGML_TYPE_Q8_0;
            pspec_q.up_format_id = GGML_TYPE_Q8_0;
            pspec_q.down_format_id = GGML_TYPE_Q8_0;
            pspec_q.flags = ACRD_EXPERT_ACT_SWIGLU;
            uint32_t ptot_a = 0, preused = 0, ptot_l = 0, pcu = 0;
            uint64_t palloc_b = 0, pload_b = 0;
            if (eng.handle_assign(14u, 1, p_nexp, p_embd, p_ff, ACRD_ASSIGN_FLAG_RESET, nullptr,
                                  &pspec_q, 1, passigns, 4, &ptot_a, &palloc_b, &preused, nullptr, 0) != kAcrdOk) {
                return fail("grouped/ragged Q8_0 parity assign failed");
            }
            if (eng.handle_load(14u, ACRD_EXPERT_LOAD_FLAG_FINAL, pitems_q.data(), pitems_q.size(),
                                &ptot_l, &pload_b) != kAcrdOk) {
                return fail("grouped/ragged Q8_0 parity load failed");
            }

            auto check_layout_case = [&](const char* cname, uint64_t cepoch,
                                         const std::vector<std::vector<float>>& ref_g,
                                         const std::vector<std::vector<float>>& ref_u,
                                         const std::vector<std::vector<float>>& ref_d,
                                         float tol, double min_cos,
                                         uint16_t cn_tok, const float* cx,
                                         const acrd_expert_eval_pair_t* cpairs,
                                         const float* cweights, uint16_t cn_pairs) -> bool {
                std::vector<float> cout(static_cast<size_t>(cn_tok) * p_embd, -777.0f);
                if (eng.handle_eval(cepoch, 0, p_embd, cn_tok, cn_pairs, cpairs, cweights, cx,
                                    cout.data(), &pcu) != kAcrdOk) {
                    std::fprintf(stderr, "SELFTEST FAIL: %s handle_eval failed\n", cname);
                    return false;
                }
                std::vector<float> cref(static_cast<size_t>(cn_tok) * p_embd, 0.0f);
                for (uint16_t p = 0; p < cn_pairs; ++p) {
                    const uint16_t tok = cpairs[p].active_tok_idx;
                    const uint16_t eid = cpairs[p].expert_id;
                    eval_expert_ref_row(
                        ACRD_EXPERT_ACT_SWIGLU, p_embd, p_ff,
                        ref_g[eid].data(), ref_u[eid].data(), ref_d[eid].data(),
                        cx + static_cast<size_t>(tok) * p_embd,
                        cweights[p],
                        cref.data() + static_cast<size_t>(tok) * p_embd);
                }
                float max_err = 0.0f;
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < cref.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(cout[i] - cref[i]));
                    dot += static_cast<double>(cout[i]) * static_cast<double>(cref[i]);
                    na += static_cast<double>(cout[i]) * static_cast<double>(cout[i]);
                    nb += static_cast<double>(cref[i]) * static_cast<double>(cref[i]);
                }
                const double cos_sim = compute_cosine_similarity(dot, na, nb);
                if (max_err > tol || cos_sim < min_cos) {
                    std::fprintf(stderr, "SELFTEST FAIL: %s max_err=%g > %g cos=%.6f\n",
                                 cname, max_err, tol, cos_sim);
                    return false;
                }
                return true;
            };

            std::vector<float> px(2u * p_embd);
            fill_deterministic_f32(px, 888u, 0.65f);
            const double q_min_cos = (eng.backend_name == "hexagon") ? 0.995 : 0.9995;
            const float q_max_err = (eng.backend_name == "hexagon") ? 1.5e-1f : 5e-2f;

            // Case A: T=2, k=[3,1], P=4 (1.50x padding -> grouped fused reduce on GPU)
            const acrd_expert_eval_pair_t p_grp[4] = { { 0, 2 }, { 0, 0 }, { 0, 3 }, { 1, 1 } };
            const float w_grp[4] = { 0.45f, 0.35f, 0.20f, 1.0f };
            if (!check_layout_case("grouped-padded-1.5x", 14u, pg_d, pu_d, pd_d,
                                   q_max_err, q_min_cos, 2u, px.data(), p_grp, w_grp, 4u)) {
                return 1;
            }
            // Case B: T=2, k=[4,1], P=5 (1.60x padding -> ragged fallback on all backends)
            const acrd_expert_eval_pair_t p_rag[5] = { { 0, 0 }, { 0, 1 }, { 0, 2 }, { 0, 3 }, { 1, 2 } };
            const float w_rag[5] = { 0.30f, 0.25f, 0.25f, 0.20f, 1.0f };
            if (!check_layout_case("ragged-fallback-1.6x", 14u, pg_d, pu_d, pd_d,
                                   q_max_err, q_min_cos, 2u, px.data(), p_rag, w_rag, 5u)) {
                return 1;
            }
            std::fprintf(stderr, "  [PASS] grouped-padded (1.50x) & ragged-fallback (1.60x) Q8_0 weighted-reduce parity\n");

            // Case C: T=5, k=2, P=10 (grouped F32 with ne12=5 > 4)
            if (eng.backend_name == "hexagon") {
                std::fprintf(stderr, "  [SKIP] grouped-T5-f32 (F32 ne12>4): known upstream ggml-hexagon tiled-F32 HMX bug\n");
            } else {
                acrd_expert_layer_spec_t pspec_f{};
                pspec_f.gate_format_id = GGML_TYPE_F32;
                pspec_f.up_format_id = GGML_TYPE_F32;
                pspec_f.down_format_id = GGML_TYPE_F32;
                pspec_f.flags = ACRD_EXPERT_ACT_SWIGLU;
                if (eng.handle_assign(15u, 1, p_nexp, p_embd, p_ff, ACRD_ASSIGN_FLAG_RESET, nullptr,
                                      &pspec_f, 1, passigns, 4, &ptot_a, &palloc_b, &preused, nullptr, 0) != kAcrdOk) {
                    return fail("grouped-T5-f32 parity assign failed");
                }
                std::vector<acrd_expert_load_item_t> pitems_f(p_nexp);
                for (uint32_t e = 0; e < p_nexp; ++e) {
                    pitems_f[e].layer_id = 0;
                    pitems_f[e].expert_id = static_cast<uint16_t>(e);
                    pitems_f[e].gate_ptr = reinterpret_cast<const uint8_t*>(pg[e].data());
                    pitems_f[e].gate_len = static_cast<uint32_t>(pg[e].size() * sizeof(float));
                    pitems_f[e].up_ptr = reinterpret_cast<const uint8_t*>(pu[e].data());
                    pitems_f[e].up_len = static_cast<uint32_t>(pu[e].size() * sizeof(float));
                    pitems_f[e].down_ptr = reinterpret_cast<const uint8_t*>(pd[e].data());
                    pitems_f[e].down_len = static_cast<uint32_t>(pd[e].size() * sizeof(float));
                    pitems_f[e].extra_ptr = nullptr;
                    pitems_f[e].extra_len = 0;
                }
                if (eng.handle_load(15u, ACRD_EXPERT_LOAD_FLAG_FINAL, pitems_f.data(), pitems_f.size(),
                                    &ptot_l, &pload_b) != kAcrdOk) {
                    return fail("grouped-T5-f32 parity load failed");
                }
                std::vector<float> px5(5u * p_embd);
                fill_deterministic_f32(px5, 899u, 0.65f);
                const acrd_expert_eval_pair_t p_grp5[10] = {
                    { 0, 0 }, { 0, 1 }, { 1, 1 }, { 1, 2 }, { 2, 2 },
                    { 2, 3 }, { 3, 3 }, { 3, 0 }, { 4, 0 }, { 4, 2 }
                };
                const float w_grp5[10] = { 0.55f, 0.45f, 0.60f, 0.40f, 0.35f, 0.65f, 0.50f, 0.50f, 0.70f, 0.30f };
                const float f32_tol = eng.is_cpu ? 1e-4f : 2e-3f;
                if (!check_layout_case("grouped-T5-f32", 15u, pg, pu, pd,
                                       f32_tol, 0.9999, 5u, px5.data(), p_grp5, w_grp5, 10u)) {
                    return 1;
                }
                std::fprintf(stderr, "  [PASS] grouped-T5-f32 (T=5, k=2) F32 weighted-reduce parity\n");
            }
        }
    }

    // 2. Quantized formats parity: F32, Q8_0, Q4_0, MXFP4, Q4_K, IQ4_XS (skipping unsupported backend formats)
    {
        const uint32_t embd = 256;
        const uint32_t ff = 256;
        const ggml_type qtypes[] = {
            GGML_TYPE_F32,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q4_0,
            GGML_TYPE_MXFP4,
            GGML_TYPE_Q4_K,
            GGML_TYPE_IQ4_XS,
        };
        for (size_t qi = 0; qi < sizeof(qtypes) / sizeof(qtypes[0]); ++qi) {
            const ggml_type qt = qtypes[qi];
            if (!eng.supported_format_mask[static_cast<size_t>(qt)]) {
                if (qt == GGML_TYPE_F32 || qt == GGML_TYPE_Q8_0) {
                    std::fprintf(stderr, "SELFTEST FAIL: backend %s missing required format %s\n",
                                 eng.backend_name.c_str(), ggml_type_name(qt));
                    return 1;
                }
                std::fprintf(stderr, "  [SKIP] format=%-6s not supported by backend %s\n",
                             ggml_type_name(qt), eng.backend_name.c_str());
                continue;
            }
            acrd_expert_layer_spec_t spec{ static_cast<uint32_t>(qt), static_cast<uint32_t>(qt),
                                           static_cast<uint32_t>(qt), ACRD_EXPERT_ACT_SWIGLU };
            acrd_expert_id_pair_t assign{ 0, 0 };
            uint32_t tot_a = 0, reused = 0;
            uint64_t alloc_b = 0;
            if (eng.handle_assign(20u + static_cast<uint64_t>(qi), 1, 1, embd, ff,
                                  ACRD_ASSIGN_FLAG_RESET, nullptr, &spec, 1, &assign, 1,
                                  &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk) {
                return fail("quant assign failed");
            }

            std::vector<float> gf(static_cast<size_t>(embd) * ff);
            std::vector<float> uf(static_cast<size_t>(embd) * ff);
            std::vector<float> df(static_cast<size_t>(ff) * embd);
            fill_deterministic_f32(gf, 1000u + static_cast<uint32_t>(qi) * 11u, 0.15f);
            fill_deterministic_f32(uf, 2000u + static_cast<uint32_t>(qi) * 13u, 0.15f);
            fill_deterministic_f32(df, 3000u + static_cast<uint32_t>(qi) * 17u, 0.15f);

            std::vector<uint8_t> gq, uq, dq;
            std::vector<float> gd, ud, dd;
            quantize_and_dequantize_rows(qt, gf, embd, ff, gq, gd);
            quantize_and_dequantize_rows(qt, uf, embd, ff, uq, ud);
            quantize_and_dequantize_rows(qt, df, ff, embd, dq, dd);

            acrd_expert_load_item_t item{};
            item.layer_id = 0;
            item.expert_id = 0;
            item.gate_ptr = gq.data();
            item.gate_len = static_cast<uint32_t>(gq.size());
            item.up_ptr = uq.data();
            item.up_len = static_cast<uint32_t>(uq.size());
            item.down_ptr = dq.data();
            item.down_len = static_cast<uint32_t>(dq.size());
            uint32_t tot_l = 0;
            uint64_t load_b = 0;
            if (eng.handle_load(20u + static_cast<uint64_t>(qi), ACRD_EXPERT_LOAD_FLAG_FINAL,
                                &item, 1, &tot_l, &load_b) != kAcrdOk) {
                return fail("quant load failed");
            }

            std::vector<float> x(4u * embd);
            fill_deterministic_f32(x, 4000u + static_cast<uint32_t>(qi), 0.5f);
            const acrd_expert_eval_pair_t pairs[4] = { { 0, 0 }, { 1, 0 }, { 2, 0 }, { 3, 0 } };
            const float w[4] = { 0.4f, 0.7f, 0.9f, 0.25f };
            std::vector<float> out(4u * embd, 0.0f);
            uint32_t cu = 0;
            if (eng.handle_eval(20u + static_cast<uint64_t>(qi), 0, embd, 4, 4,
                                pairs, w, x.data(), out.data(), &cu) != kAcrdOk) {
                return fail("quant eval failed");
            }

            std::vector<float> ref(4u * embd, 0.0f);
            for (int p = 0; p < 4; ++p) {
                eval_expert_ref_row(
                    ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                    gd.data(), ud.data(), dd.data(),
                    x.data() + static_cast<size_t>(p) * embd,
                    w[p],
                    ref.data() + static_cast<size_t>(p) * embd);
            }

            float max_err = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(out[i] - ref[i]));
                dot += static_cast<double>(out[i]) * static_cast<double>(ref[i]);
                na += static_cast<double>(out[i]) * static_cast<double>(out[i]);
                nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double cos_sim = compute_cosine_similarity(dot, na, nb);
            // Q8_0 activation quantization in ggml vec_dot gives ~1e-3..1e-2 L_inf and >0.9999 cosine;
            // Hexagon W8A8 HMX + FP16 lowering may widen L_inf slightly on larger M.
            const double q_min_cos = (eng.backend_name == "hexagon") ? 0.995 : 0.9995;
            const float q_max_err = (eng.backend_name == "hexagon") ? 1.5e-1f : 5e-2f;
            if (cos_sim < q_min_cos || max_err > q_max_err) {
                std::fprintf(stderr, "SELFTEST FAIL: format=%s max_err=%g cos=%.6f\n",
                             ggml_type_name(qt), max_err, cos_sim);
                return 1;
            }
            std::fprintf(stderr, "  [PASS] format=%-6s parity max_err=%.3e cos=%.6f\n",
                         ggml_type_name(qt), max_err, cos_sim);
        }
    }

    // 3. Grouped m > 1 Prefill parity (with 0-pair active token) & ms/layer timing
    {
        const uint32_t embd = 256;
        const uint32_t ff = 256;
        const uint32_t n_exp = 8;
        const uint16_t n_tok = 16;
        ggml_type grp_qt = GGML_TYPE_F32;
        if (eng.supported_format_mask[static_cast<size_t>(GGML_TYPE_Q4_K)]) {
            grp_qt = GGML_TYPE_Q4_K;
        } else if (eng.supported_format_mask[static_cast<size_t>(GGML_TYPE_Q4_0)]) {
            grp_qt = GGML_TYPE_Q4_0;
        } else if (eng.supported_format_mask[static_cast<size_t>(GGML_TYPE_Q8_0)]) {
            grp_qt = GGML_TYPE_Q8_0;
        }
        acrd_expert_layer_spec_t spec{ static_cast<uint32_t>(grp_qt), static_cast<uint32_t>(grp_qt),
                                       static_cast<uint32_t>(grp_qt), ACRD_EXPERT_ACT_SWIGLU };
        std::vector<acrd_expert_id_pair_t> assigns(n_exp);
        for (uint32_t e = 0; e < n_exp; ++e) assigns[e] = { 0, static_cast<uint16_t>(e) };
        uint32_t tot_a = 0, reused = 0;
        uint64_t alloc_b = 0;
        if (eng.handle_assign(30u, 1, n_exp, embd, ff, ACRD_ASSIGN_FLAG_RESET,
                              nullptr, &spec, 1, assigns.data(), assigns.size(),
                              &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk) {
            return fail("grouped assign failed");
        }

        std::vector<std::vector<uint8_t>> gq(n_exp), uq(n_exp), dq(n_exp);
        std::vector<std::vector<float>> gd(n_exp), ud(n_exp), dd(n_exp);
        std::vector<acrd_expert_load_item_t> items(n_exp);
        for (uint32_t e = 0; e < n_exp; ++e) {
            std::vector<float> gf(static_cast<size_t>(embd) * ff);
            std::vector<float> uf(static_cast<size_t>(embd) * ff);
            std::vector<float> df(static_cast<size_t>(ff) * embd);
            fill_deterministic_f32(gf, 5100u + e * 7u, 0.12f);
            fill_deterministic_f32(uf, 5200u + e * 11u, 0.12f);
            fill_deterministic_f32(df, 5300u + e * 13u, 0.12f);
            quantize_and_dequantize_rows(grp_qt, gf, embd, ff, gq[e], gd[e]);
            quantize_and_dequantize_rows(grp_qt, uf, embd, ff, uq[e], ud[e]);
            quantize_and_dequantize_rows(grp_qt, df, ff, embd, dq[e], dd[e]);
            items[e] = { 0, static_cast<uint16_t>(e),
                         gq[e].data(), static_cast<uint32_t>(gq[e].size()),
                         uq[e].data(), static_cast<uint32_t>(uq[e].size()),
                         dq[e].data(), static_cast<uint32_t>(dq[e].size()),
                         nullptr, 0 };
        }
        uint32_t tot_l = 0;
        uint64_t load_b = 0;
        if (eng.handle_load(30u, ACRD_EXPERT_LOAD_FLAG_FINAL, items.data(), items.size(), &tot_l, &load_b) != kAcrdOk) {
            return fail("grouped load failed");
        }

        std::vector<float> x(static_cast<size_t>(n_tok) * embd);
        fill_deterministic_f32(x, 6001u, 0.5f);
        std::vector<acrd_expert_eval_pair_t> pairs;
        std::vector<float> weights;
        // Skip tok 7 (0-pair token); every other token hits 3 experts so m_k > 1 across all experts.
        for (uint16_t t = 0; t < n_tok; ++t) {
            if (t == 7) continue;
            for (uint16_t k = 0; k < 3; ++k) {
                const uint16_t eid = static_cast<uint16_t>((t * 3 + k) % n_exp);
                pairs.push_back({ t, eid });
                weights.push_back(0.2f + 0.15f * static_cast<float>(k));
            }
        }

        std::vector<float> out(static_cast<size_t>(n_tok) * embd, 0.0f);
        uint32_t cu = 0;
        if (eng.handle_eval(30u, 0, embd, n_tok, static_cast<uint16_t>(pairs.size()),
                            pairs.data(), weights.data(), x.data(), out.data(), &cu) != kAcrdOk) {
            return fail("grouped eval failed");
        }

        std::vector<float> ref(static_cast<size_t>(n_tok) * embd, 0.0f);
        for (size_t p = 0; p < pairs.size(); ++p) {
            eval_expert_ref_row(
                ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                gd[pairs[p].expert_id].data(), ud[pairs[p].expert_id].data(), dd[pairs[p].expert_id].data(),
                x.data() + static_cast<size_t>(pairs[p].active_tok_idx) * embd,
                weights[p],
                ref.data() + static_cast<size_t>(pairs[p].active_tok_idx) * embd);
        }

        for (uint32_t d = 0; d < embd; ++d) {
            const float v = out[7u * embd + d];
            if (v != 0.0f || std::signbit(v)) return fail("grouped 0-pair tok 7 not +0.0f");
        }
        float max_err = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(out[i] - ref[i]));
            dot += static_cast<double>(out[i]) * static_cast<double>(ref[i]);
            na += static_cast<double>(out[i]) * static_cast<double>(out[i]);
            nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        const double cos_sim = compute_cosine_similarity(dot, na, nb);
        const double grp_min_cos = (eng.backend_name == "hexagon") ? 0.995 : 0.9995;
        const float grp_max_err = (eng.backend_name == "hexagon") ? 1.5e-1f : 5e-2f;
        if (cos_sim < grp_min_cos || max_err > grp_max_err) {
            return fail("grouped m>1 parity failed");
        }

        // Sub-batching parity check (n_pairs = 2000 > kMaxPairsPerGraph = 1536) over the same 8 Q4_K experts.
        {
            const uint16_t sb_tok = 500;
            std::vector<float> sb_x(static_cast<size_t>(sb_tok) * embd);
            fill_deterministic_f32(sb_x, 6109u, 0.4f);
            std::vector<acrd_expert_eval_pair_t> sb_pairs;
            std::vector<float> sb_w;
            sb_pairs.reserve(2000u);
            sb_w.reserve(2000u);
            for (uint16_t t = 0; t < sb_tok; ++t) {
                for (uint16_t k = 0; k < 4; ++k) {
                    const uint16_t eid = static_cast<uint16_t>((t * 5u + k) % n_exp);
                    sb_pairs.push_back({ t, eid });
                    sb_w.push_back(0.15f + 0.1f * static_cast<float>(k));
                }
            }
            std::vector<float> sb_out(static_cast<size_t>(sb_tok) * embd, 0.0f);
            uint32_t sb_cu = 0;
            if (eng.handle_eval(30u, 0, embd, sb_tok, static_cast<uint16_t>(sb_pairs.size()),
                                sb_pairs.data(), sb_w.data(), sb_x.data(), sb_out.data(), &sb_cu) != kAcrdOk) {
                return fail("sub-batched (>kMaxPairsPerGraph) eval failed");
            }
            // Spot-check 16 tokens spread across all chunks against scalar reference.
            double sb_dot = 0.0, sb_na = 0.0, sb_nb = 0.0;
            float sb_max_err = 0.0f;
            for (uint16_t t = 0; t < sb_tok; t = static_cast<uint16_t>(t + 31u)) {
                std::vector<float> tref(embd, 0.0f);
                for (uint16_t k = 0; k < 4; ++k) {
                    const size_t p = static_cast<size_t>(t) * 4u + k;
                    eval_expert_ref_row(
                        ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                        gd[sb_pairs[p].expert_id].data(), ud[sb_pairs[p].expert_id].data(), dd[sb_pairs[p].expert_id].data(),
                        sb_x.data() + static_cast<size_t>(t) * embd,
                        sb_w[p],
                        tref.data());
                }
                const float* tout = sb_out.data() + static_cast<size_t>(t) * embd;
                for (uint32_t d = 0; d < embd; ++d) {
                    sb_max_err = std::max(sb_max_err, std::fabs(tout[d] - tref[d]));
                    sb_dot += static_cast<double>(tout[d]) * static_cast<double>(tref[d]);
                    sb_na += static_cast<double>(tout[d]) * static_cast<double>(tout[d]);
                    sb_nb += static_cast<double>(tref[d]) * static_cast<double>(tref[d]);
                }
            }
            const double sb_cos = (sb_na > 0.0 && sb_nb > 0.0) ? (sb_dot / (std::sqrt(sb_na) * std::sqrt(sb_nb))) : 1.0;
            if (sb_cos < grp_min_cos || sb_max_err > grp_max_err) {
                std::fprintf(stderr, "SELFTEST FAIL: sub-batched parity cos=%.6f max_err=%g\n", sb_cos, sb_max_err);
                return 1;
            }
            std::fprintf(stderr, "  [PASS] sub-batched 2000-pair (>%u) parity (cos=%.6f, max_err=%.3e)\n",
                         kMaxPairsPerGraph, sb_cos, sb_max_err);
        }

        // Ragged-k grouped parity check with `-1` skip slots, sparse 0-pair token, unsorted slots,
        // and cached-graph second-call reuse (4 active tokens of 5, max_k=4, 14 pairs -> 4*4 <= 1.25*14).
        {
            const uint16_t rg_tok = 5;
            std::vector<float> rg_x(static_cast<size_t>(rg_tok) * embd);
            fill_deterministic_f32(rg_x, 7123u, 0.45f);
            const acrd_expert_eval_pair_t rg_pairs[] = {
                { 0, 3 }, { 0, 0 }, { 0, 5 }, { 0, 1 },
                { 2, 7 }, { 2, 2 }, { 2, 4 },
                { 3, 6 }, { 3, 1 }, { 3, 0 }, { 3, 2 },
                { 4, 5 }, { 4, 3 }, { 4, 7 },
            };
            const float rg_w[] = {
                0.35f, 0.25f, 0.20f, 0.20f,
                0.50f, 0.30f, 0.20f,
                0.40f, 0.30f, 0.15f, 0.15f,
                0.45f, 0.35f, 0.20f,
            };
            const uint16_t rg_npairs = static_cast<uint16_t>(sizeof(rg_pairs) / sizeof(rg_pairs[0]));
            std::vector<float> rg_out(static_cast<size_t>(rg_tok) * embd, 123.0f);
            for (int rep = 0; rep < 2; ++rep) {
                std::fill(rg_out.begin(), rg_out.end(), 123.0f);
                uint32_t rg_cu = 0u;
                if (eng.handle_eval(30u, 0, embd, rg_tok, rg_npairs,
                                    rg_pairs, rg_w, rg_x.data(), rg_out.data(), &rg_cu) != kAcrdOk) {
                    return fail("ragged-k -1 skip-slot grouped eval failed");
                }
            }
            for (uint32_t d = 0; d < embd; ++d) {
                const float z = rg_out[static_cast<size_t>(1u) * embd + d];
                if (z != 0.0f || std::signbit(z)) {
                    return fail("ragged-k sparse 0-pair token was not +0.0f");
                }
            }
            std::vector<float> rg_ref(static_cast<size_t>(rg_tok) * embd, 0.0f);
            for (uint16_t p = 0; p < rg_npairs; ++p) {
                eval_expert_ref_row(
                    ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                    gd[rg_pairs[p].expert_id].data(), ud[rg_pairs[p].expert_id].data(), dd[rg_pairs[p].expert_id].data(),
                    rg_x.data() + static_cast<size_t>(rg_pairs[p].active_tok_idx) * embd,
                    rg_w[p],
                    rg_ref.data() + static_cast<size_t>(rg_pairs[p].active_tok_idx) * embd);
            }
            double rg_dot = 0.0, rg_na = 0.0, rg_nb = 0.0;
            float rg_max_err = 0.0f;
            for (size_t i = 0; i < rg_out.size(); ++i) {
                rg_max_err = std::max(rg_max_err, std::fabs(rg_out[i] - rg_ref[i]));
                rg_dot += static_cast<double>(rg_out[i]) * static_cast<double>(rg_ref[i]);
                rg_na += static_cast<double>(rg_out[i]) * static_cast<double>(rg_out[i]);
                rg_nb += static_cast<double>(rg_ref[i]) * static_cast<double>(rg_ref[i]);
            }
            const double rg_cos = (rg_na > 0.0 && rg_nb > 0.0) ? (rg_dot / (std::sqrt(rg_na) * std::sqrt(rg_nb))) : 1.0;
            if (rg_cos < grp_min_cos || rg_max_err > grp_max_err) {
                std::fprintf(stderr, "SELFTEST FAIL: ragged-k -1 skip-slot parity cos=%.6f max_err=%g\n",
                             rg_cos, rg_max_err);
                return 1;
            }
            std::fprintf(stderr, "  [PASS] ragged-k -1 skip-slot + sparse 0-pair + cache-hit parity (cos=%.6f, max_err=%.3e)\n",
                         rg_cos, rg_max_err);
        }

        std::fprintf(stderr, "  [PASS] grouped m>1 parity (%s, cos=%.6f, max_err=%.3e)\n",
                     ggml_type_name(grp_qt), cos_sim, max_err);

        // Benchmark realistic 125B MoE geometry: 179 experts, 2048x512 across all supported key formats
        // (Decode 2-pair, pp512 1217-pair, prefill 179x16=2864-pair).
        const uint32_t b_embd = 2048;
        const uint32_t b_ff = 512;
        const uint32_t b_exp = 179;
        const ggml_type bench_types[] = {
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q4_0,
            GGML_TYPE_MXFP4,
            GGML_TYPE_IQ4_XS,
        };
        std::vector<float> bgf(static_cast<size_t>(b_embd) * b_ff);
        std::vector<float> buf(static_cast<size_t>(b_embd) * b_ff);
        std::vector<float> bdf(static_cast<size_t>(b_ff) * b_embd);
        fill_deterministic_f32(bgf, 9101u, 0.08f);
        fill_deterministic_f32(buf, 9102u, 0.08f);
        fill_deterministic_f32(bdf, 9103u, 0.08f);

        std::vector<float> dx(static_cast<size_t>(b_embd), 0.1f);
        std::vector<float> dout(static_cast<size_t>(b_embd), 0.0f);
        const acrd_expert_eval_pair_t dpairs[2] = { { 0, 17 }, { 0, 142 } };
        const float dw[2] = { 0.6f, 0.4f };

        const uint16_t p_tok = 512;
        std::vector<float> px(static_cast<size_t>(p_tok) * b_embd, 0.1f);
        std::vector<float> pout(static_cast<size_t>(p_tok) * b_embd, 0.0f);
        std::vector<acrd_expert_eval_pair_t> p512_pairs;
        std::vector<float> p512_w;
        p512_pairs.reserve(1217u);
        p512_w.reserve(1217u);
        for (uint32_t i = 0; i < 1217u; ++i) {
            p512_pairs.push_back({ static_cast<uint16_t>(i % p_tok), static_cast<uint16_t>((i * 7u) % b_exp) });
            p512_w.push_back(0.5f);
        }
        std::vector<acrd_expert_eval_pair_t> p16_pairs;
        std::vector<float> p16_w;
        p16_pairs.reserve(static_cast<size_t>(b_exp) * 16u);
        p16_w.reserve(static_cast<size_t>(b_exp) * 16u);
        for (uint16_t h = 0; h < 16u; ++h) {
            for (uint16_t e = 0; e < static_cast<uint16_t>(b_exp); ++e) {
                const uint16_t tok = static_cast<uint16_t>((static_cast<uint32_t>(h) * b_exp + e) % p_tok);
                p16_pairs.push_back({ tok, e });
                p16_w.push_back(0.25f);
            }
        }

        for (size_t bi = 0; bi < sizeof(bench_types) / sizeof(bench_types[0]); ++bi) {
            const ggml_type bt = bench_types[bi];
            if (!eng.supported_format_mask[static_cast<size_t>(bt)]) {
                std::fprintf(stderr, "  [SKIP] 179-exp 2048x512 %-6s bench: format not supported by backend %s\n",
                             ggml_type_name(bt), eng.backend_name.c_str());
                continue;
            }
            eng.clear_plan();
            acrd_expert_layer_spec_t b_spec{ static_cast<uint32_t>(bt), static_cast<uint32_t>(bt),
                                             static_cast<uint32_t>(bt), ACRD_EXPERT_ACT_SWIGLU };
            const uint64_t b_est = eng.estimate_layer_slab_alloc_bytes(
                b_embd, b_ff,
                LayerConfig{ bt, bt, bt, ACRD_EXPERT_ACT_SWIGLU,
                             static_cast<uint32_t>(ggml_row_size(bt, b_embd) * b_ff),
                             static_cast<uint32_t>(ggml_row_size(bt, b_embd) * b_ff),
                             static_cast<uint32_t>(ggml_row_size(bt, b_ff) * b_embd) },
                b_exp);
            if (b_est == 0 || b_est > eng.max_ram_bytes) {
                std::fprintf(stderr, "  [SKIP] 179-exp 2048x512 %-6s bench: slab %.1f MiB exceeds budget %.1f MiB\n",
                             ggml_type_name(bt),
                             static_cast<double>(b_est) / static_cast<double>(kMiB),
                             static_cast<double>(eng.max_ram_bytes) / static_cast<double>(kMiB));
                continue;
            }

            const uint64_t bench_epoch = 31u + static_cast<uint64_t>(bi);
            std::vector<acrd_expert_id_pair_t> b_assigns(b_exp);
            for (uint32_t e = 0; e < b_exp; ++e) b_assigns[e] = { 0, static_cast<uint16_t>(e) };
            if (eng.handle_assign(bench_epoch, 1, b_exp, b_embd, b_ff, ACRD_ASSIGN_FLAG_RESET,
                                  nullptr, &b_spec, 1, b_assigns.data(), b_assigns.size(),
                                  &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk) {
                return fail("179-expert bench assign failed");
            }
            std::vector<uint8_t> bg, bu, bd;
            std::vector<float> bgd, bud, bdd;
            quantize_and_dequantize_rows(bt, bgf, b_embd, b_ff, bg, bgd);
            quantize_and_dequantize_rows(bt, buf, b_embd, b_ff, bu, bud);
            quantize_and_dequantize_rows(bt, bdf, b_ff, b_embd, bd, bdd);

            std::vector<acrd_expert_load_item_t> bitems(b_exp);
            for (uint32_t e = 0; e < b_exp; ++e) {
                bitems[e] = { 0, static_cast<uint16_t>(e),
                              bg.data(), static_cast<uint32_t>(bg.size()),
                              bu.data(), static_cast<uint32_t>(bu.size()),
                              bd.data(), static_cast<uint32_t>(bd.size()),
                              nullptr, 0 };
            }
            const auto lt0 = std::chrono::steady_clock::now();
            if (eng.handle_load(bench_epoch, ACRD_EXPERT_LOAD_FLAG_FINAL, bitems.data(), bitems.size(), &tot_l, &load_b) != kAcrdOk) {
                return fail("179-expert bench load failed");
            }
            const double load_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lt0).count();

            // Decode microbench: 1 active token, 2 experts
            (void) eng.handle_eval(bench_epoch, 0, b_embd, 1, 2, dpairs, dw, dx.data(), dout.data(), &cu);
            const auto dt0 = std::chrono::steady_clock::now();
            constexpr int kDecIters = 20;
            for (int it = 0; it < kDecIters; ++it) {
                if (eng.handle_eval(bench_epoch, 0, b_embd, 1, 2, dpairs, dw, dx.data(), dout.data(), &cu) != kAcrdOk) {
                    return fail("decode bench eval failed");
                }
            }
            const double dec_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count() /
                static_cast<double>(kDecIters);

            // Prefill microbench A: 512 tokens, 1217 pairs across 179 experts (single 4-node graph)
            (void) eng.handle_eval(bench_epoch, 0, b_embd, p_tok, static_cast<uint16_t>(p512_pairs.size()),
                                   p512_pairs.data(), p512_w.data(), px.data(), pout.data(), &cu);
            const auto p512_t0 = std::chrono::steady_clock::now();
            constexpr int kPrefIters = 5;
            for (int it = 0; it < kPrefIters; ++it) {
                if (eng.handle_eval(bench_epoch, 0, b_embd, p_tok, static_cast<uint16_t>(p512_pairs.size()),
                                    p512_pairs.data(), p512_w.data(), px.data(), pout.data(), &cu) != kAcrdOk) {
                    return fail("pp512 bench eval failed");
                }
            }
            const double pp512_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p512_t0).count() /
                static_cast<double>(kPrefIters);

            // Prefill microbench B: 179 experts x 16 hits/expert = 2864 pairs (tiled micro-GEMM + sub-batching)
            (void) eng.handle_eval(bench_epoch, 0, b_embd, p_tok, static_cast<uint16_t>(p16_pairs.size()),
                                   p16_pairs.data(), p16_w.data(), px.data(), pout.data(), &cu);
            const auto p16_t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kPrefIters; ++it) {
                if (eng.handle_eval(bench_epoch, 0, b_embd, p_tok, static_cast<uint16_t>(p16_pairs.size()),
                                    p16_pairs.data(), p16_w.data(), px.data(), pout.data(), &cu) != kAcrdOk) {
                    return fail("179x16 bench eval failed");
                }
            }
            const double p16_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p16_t0).count() /
                static_cast<double>(kPrefIters);

            const uint64_t rss_b = query_process_rss_bytes();
            const uint64_t avail_b = query_available_system_ram_bytes();
            std::fprintf(
                stderr,
                "  [BENCH] 179-exp 2048x512 %-6s: load=%.1f ms, decode(2p)=%.3f ms/l, "
                "pp512(1217p)=%.2f ms/l, prefill(179x16=2864p)=%.2f ms/l | slab=%.1f MiB rss=%.1f MiB avail=%.1f MiB\n",
                ggml_type_name(bt), load_ms, dec_ms, pp512_ms, p16_ms,
                static_cast<double>(alloc_b) / static_cast<double>(kMiB),
                static_cast<double>(rss_b) / static_cast<double>(kMiB),
                static_cast<double>(avail_b) / static_cast<double>(kMiB));
            std::fflush(stderr);
        }
    }

    // 4. Full TCP v4 loopback (`acrd_serve_expert_tcp` + `acrd_expert_client_*`)
    //    64-hex secret file, KEEP_EXISTING 0-byte / delta / model_hash mismatch, negative rejections, rollback safety
    {
        eng.clear_plan();
        const uint64_t saved_budget = eng.max_ram_bytes;
        TempSecretFile sec;
        const std::string hex64 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        if (!sec.create(hex64)) {
            return fail("failed to create temporary 64-hex secret file");
        }

        ListeningNotify notify;
        volatile uint8_t stop_flag = 0;
        std::atomic<int32_t> srv_rc{ 0 };

        acrd_server_config_t scfg{};
        acrd_server_config_stamp_abi(&scfg);
        scfg.listen_addr = "127.0.0.1:0";
        scfg.peer_id = "accord-expert-worker";
        scfg.secret_file_path = sec.path.c_str();
        scfg.io_timeout_secs = 15u;
        scfg.on_listening = cb_on_listening_log;
        scfg.on_listening_ctx = &notify;

        acrd_expert_server_callbacks_t cbs{};
        acrd_expert_server_callbacks_stamp_abi(&cbs);
        cbs.user_data = &eng;
        cbs.on_hello = cb_on_hello;
        cbs.on_assign = cb_on_assign;
        cbs.on_load = cb_on_load;
        cbs.on_eval = cb_on_eval;

        std::thread srv_thread([&]() {
            srv_rc.store(acrd_serve_expert_tcp(&scfg, &cbs, &stop_flag), std::memory_order_release);
        });
        struct ServerStopGuard {
            volatile uint8_t* sf;
            std::thread* t;
            ~ServerStopGuard() {
                *sf = 1;
                if (t && t->joinable()) t->join();
            }
        } stop_guard{ &stop_flag, &srv_thread };

        // Wait up to 5 seconds for TCP bind.
        uint16_t port = 0;
        for (int wait_i = 0; wait_i < 500; ++wait_i) {
            port = notify.port.load(std::memory_order_acquire);
            if (port != 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (port == 0) {
            return fail("TCP loopback server did not bind within 5s");
        }

        const std::string addr = "127.0.0.1:" + std::to_string(port);
        char err_buf[512] = {};

        auto connect_client = [&](uint8_t wire_dtype) -> acrd_expert_client_t* {
            acrd_expert_client_config_t ccfg{};
            acrd_expert_client_config_stamp_abi(&ccfg);
            ccfg.addr = addr.c_str();
            ccfg.peer_id = "selftest-host";
            ccfg.expected_responder_id = "accord-expert-worker";
            ccfg.secret_file_path = sec.path.c_str();
            ccfg.wire_dtype = wire_dtype;
            ccfg.initiator_role = ACRD_ROLE_HOST;
            ccfg.io_timeout_secs = 15u;
            acrd_expert_hello_t hello{};
            acrd_expert_hello_stamp_abi(&hello);
            acrd_expert_client_t* c = acrd_expert_client_connect(&ccfg, &hello, err_buf, sizeof(err_buf));
            if (!c) {
                std::fprintf(stderr, "SELFTEST FAIL: connect failed: %s\n", err_buf);
                return nullptr;
            }
            if ((hello.capabilities & ACRD_CAP_EXPERT_FABRIC) == 0 || hello.n_formats == 0) {
                acrd_expert_client_destroy(c);
                return nullptr;
            }
            if (eng.supports_swiglu_clamp() && (hello.capabilities & ACRD_CAP_EXPERT_SWIGLU_CLAMP) == 0) {
                std::fprintf(stderr, "SELFTEST FAIL: TCP hello missing ACRD_CAP_EXPERT_SWIGLU_CLAMP\n");
                acrd_expert_client_destroy(c);
                return nullptr;
            }
            return c;
        };

        const uint32_t embd = 64;
        const uint32_t ff = 64;
        const uint32_t n_exp = 4;
        std::vector<std::vector<float>> gf(n_exp), uf(n_exp), df(n_exp);
        for (uint32_t e = 0; e < n_exp; ++e) {
            gf[e].resize(static_cast<size_t>(embd) * ff);
            uf[e].resize(static_cast<size_t>(embd) * ff);
            df[e].resize(static_cast<size_t>(ff) * embd);
            fill_deterministic_f32(gf[e], 7000u + e * 3u, 0.2f);
            fill_deterministic_f32(uf[e], 7100u + e * 5u, 0.2f);
            fill_deterministic_f32(df[e], 7200u + e * 7u, 0.2f);
        }

        uint8_t hash1[32] = {};
        uint8_t hash2[32] = {};
        for (int i = 0; i < 32; ++i) {
            hash1[i] = static_cast<uint8_t>(0x11 + i);
            hash2[i] = static_cast<uint8_t>(0xA0 + i);
        }

        acrd_expert_layer_spec_t spec{ GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, ACRD_EXPERT_ACT_SWIGLU };
        std::vector<float> x(2u * embd);
        fill_deterministic_f32(x, 8888u, 0.5f);

        // 4a. Cold assign + load + eval (F32 wire) on connection 1
        {
            ClientGuard c1(connect_client(ACRD_DTYPE_F32));
            if (!c1.p) return 1;

            const acrd_expert_id_pair_t assigns[2] = { { 0, 0 }, { 0, 1 } };
            uint8_t bitmap[1] = { 0 };
            acrd_expert_assign_req_t areq{};
            acrd_expert_assign_req_stamp_abi(&areq);
            areq.plan_epoch = 100u;
            areq.n_layers = 1;
            areq.n_experts = n_exp;
            areq.n_embd = embd;
            areq.ff_dim = ff;
            areq.flags = ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH;
            areq.has_model_hash = 1u;
            std::memcpy(areq.model_hash, hash1, 32u);
            areq.layer_specs = &spec;
            areq.n_layer_specs = 1;
            areq.assignments = assigns;
            areq.n_assignments = 2;

            acrd_expert_assign_rsp_t arsp{};
            acrd_expert_assign_rsp_stamp_abi(&arsp);
            arsp.out_missing_bitmap = bitmap;
            arsp.missing_bitmap_cap = sizeof(bitmap);
            if (acrd_expert_client_assign(c1.p, &areq, &arsp, err_buf, sizeof(err_buf)) != 0) {
                return fail("TCP cold assign failed");
            }
            if (arsp.reused_count != 0 || bitmap[0] != 0x03u) {
                return fail("TCP cold assign expected reused=0 bitmap=0x03");
            }

            // Negative test: extra_len != 0 MUST be rejected
            const uint8_t dummy_extra[4] = { 1, 2, 3, 4 };
            acrd_expert_load_item_t bad_extra = {
                0, 0,
                reinterpret_cast<const uint8_t*>(gf[0].data()), static_cast<uint32_t>(gf[0].size() * 4),
                reinterpret_cast<const uint8_t*>(uf[0].data()), static_cast<uint32_t>(uf[0].size() * 4),
                reinterpret_cast<const uint8_t*>(df[0].data()), static_cast<uint32_t>(df[0].size() * 4),
                dummy_extra, 4u
            };
            acrd_expert_load_req_t bad_lreq{};
            acrd_expert_load_req_stamp_abi(&bad_lreq);
            bad_lreq.plan_epoch = 100u;
            bad_lreq.items = &bad_extra;
            bad_lreq.n_items = 1;
            acrd_expert_load_rsp_t bad_lrsp{};
            acrd_expert_load_rsp_stamp_abi(&bad_lrsp);
            if (acrd_expert_client_load(c1.p, &bad_lreq, &bad_lrsp, err_buf, sizeof(err_buf)) == 0) {
                return fail("extra_len != 0 was unexpectedly accepted");
            }

            // Valid load of E0 and E1
            acrd_expert_load_item_t items[2] = {
                { 0, 0,
                  reinterpret_cast<const uint8_t*>(gf[0].data()), static_cast<uint32_t>(gf[0].size() * 4),
                  reinterpret_cast<const uint8_t*>(uf[0].data()), static_cast<uint32_t>(uf[0].size() * 4),
                  reinterpret_cast<const uint8_t*>(df[0].data()), static_cast<uint32_t>(df[0].size() * 4),
                  nullptr, 0 },
                { 0, 1,
                  reinterpret_cast<const uint8_t*>(gf[1].data()), static_cast<uint32_t>(gf[1].size() * 4),
                  reinterpret_cast<const uint8_t*>(uf[1].data()), static_cast<uint32_t>(uf[1].size() * 4),
                  reinterpret_cast<const uint8_t*>(df[1].data()), static_cast<uint32_t>(df[1].size() * 4),
                  nullptr, 0 },
            };
            acrd_expert_load_req_t lreq{};
            acrd_expert_load_req_stamp_abi(&lreq);
            lreq.plan_epoch = 100u;
            lreq.items = items;
            lreq.n_items = 2;
            lreq.flags = ACRD_EXPERT_LOAD_FLAG_FINAL;
            acrd_expert_load_rsp_t lrsp{};
            acrd_expert_load_rsp_stamp_abi(&lrsp);
            if (acrd_expert_client_load(c1.p, &lreq, &lrsp, err_buf, sizeof(err_buf)) != 0 || lrsp.total_loaded != 2) {
                return fail("TCP cold load failed");
            }

            // Negative test: act_type > 3 and upper flags MUST be rejected AND preserve loaded E0/E1 (rollback-safe)
            acrd_expert_layer_spec_t bad_spec = spec;
            bad_spec.flags = 4u;
            acrd_expert_assign_req_t bad_areq = areq;
            bad_areq.plan_epoch = 101u;
            bad_areq.layer_specs = &bad_spec;
            acrd_expert_assign_rsp_t bad_arsp{};
            acrd_expert_assign_rsp_stamp_abi(&bad_arsp);
            bad_arsp.out_missing_bitmap = bitmap;
            bad_arsp.missing_bitmap_cap = sizeof(bitmap);
            if (acrd_expert_client_assign(c1.p, &bad_areq, &bad_arsp, err_buf, sizeof(err_buf)) == 0) {
                return fail("act_type=4 was unexpectedly accepted");
            }
            bad_spec.flags = 0x10u;
            if (acrd_expert_client_assign(c1.p, &bad_areq, &bad_arsp, err_buf, sizeof(err_buf)) == 0) {
                return fail("upper layer_spec flags=0x10 was unexpectedly accepted");
            }

            // Negative test: RAM budget overflow MUST be rejected AND preserve loaded E0/E1 (rollback-safe)
            eng.max_ram_bytes = 1024ull;
            bad_spec.flags = ACRD_EXPERT_ACT_SWIGLU;
            if (acrd_expert_client_assign(c1.p, &bad_areq, &bad_arsp, err_buf, sizeof(err_buf)) == 0) {
                eng.max_ram_bytes = saved_budget;
                return fail("budget-overflow assign was unexpectedly accepted");
            }
            eng.max_ram_bytes = saved_budget;

            // Verify E0/E1 still evaluate accurately after rejected assign!
            const acrd_expert_eval_pair_t epairs[2] = { { 0, 0 }, { 1, 1 } };
            const float ew[2] = { 0.8f, 0.2f };
            acrd_expert_eval_req_t ereq{};
            acrd_expert_eval_req_stamp_abi(&ereq);
            ereq.plan_epoch = 100u;
            ereq.layer_id = 0;
            ereq.n_embd = embd;
            ereq.n_active_tokens = 2;
            ereq.n_pairs = 2;
            ereq.pairs = epairs;
            ereq.weights_f32 = ew;
            ereq.x_f32 = x.data();
            if (acrd_expert_client_eval_begin(c1.p, &ereq, err_buf, sizeof(err_buf)) != 0) {
                return fail("TCP eval_begin after rollback failed");
            }
            std::vector<float> out(2u * embd, 0.0f);
            uint32_t cu = 0, wu = 0;
            if (acrd_expert_client_eval_finish(c1.p, out.data(), 2, &cu, &wu, err_buf, sizeof(err_buf)) != 0) {
                return fail("TCP eval_finish after rollback failed");
            }
            std::vector<float> ref(2u * embd, 0.0f);
            eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff, gf[0].data(), uf[0].data(), df[0].data(),
                                x.data(), 0.8f, ref.data());
            eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff, gf[1].data(), uf[1].data(), df[1].data(),
                                x.data() + embd, 0.2f, ref.data() + embd);
            float max_err = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(out[i] - ref[i]));
                dot += static_cast<double>(out[i]) * static_cast<double>(ref[i]);
                na += static_cast<double>(out[i]) * static_cast<double>(out[i]);
                nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double cos_sim = compute_cosine_similarity(dot, na, nb);
            const float f32_tol = eng.is_cpu
                ? 1e-4f
                : (eng.backend_name == "hexagon" ? 1e-2f : 2e-3f);
            const double f32_min_cos = (eng.backend_name == "hexagon") ? 0.9995 : 0.9999;
            if (max_err > f32_tol || cos_sim < f32_min_cos) return fail("TCP F32 loopback parity failed");
        }

        // 4b. Reconnect on connection 2: KEEP_EXISTING 0-byte reload, delta reload, hash mismatch
        {
            ClientGuard c2(connect_client(ACRD_DTYPE_Q8_0));
            if (!c2.p) return 1;

            // 0-byte reconnect (exact same hash1 and E0, E1)
            const acrd_expert_id_pair_t assigns_same[2] = { { 0, 0 }, { 0, 1 } };
            uint8_t bitmap[1] = { 0xFFu };
            acrd_expert_assign_req_t areq{};
            acrd_expert_assign_req_stamp_abi(&areq);
            areq.plan_epoch = 200u;
            areq.n_layers = 1;
            areq.n_experts = n_exp;
            areq.n_embd = embd;
            areq.ff_dim = ff;
            areq.flags = ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH;
            areq.has_model_hash = 1u;
            std::memcpy(areq.model_hash, hash1, 32u);
            areq.layer_specs = &spec;
            areq.n_layer_specs = 1;
            areq.assignments = assigns_same;
            areq.n_assignments = 2;

            acrd_expert_assign_rsp_t arsp{};
            acrd_expert_assign_rsp_stamp_abi(&arsp);
            arsp.out_missing_bitmap = bitmap;
            arsp.missing_bitmap_cap = sizeof(bitmap);
            if (acrd_expert_client_assign(c2.p, &areq, &arsp, err_buf, sizeof(err_buf)) != 0 ||
                arsp.reused_count != 2 || bitmap[0] != 0x00u) {
                return fail("TCP KEEP_EXISTING 0-byte reconnect failed");
            }

            // Delta assign: keep E1, drop E0, add E2.
            // On direct-slice and --mmap-slabs backends: reused=1, missing_bitmap=0b10 (E2 only).
            // On whole-slab backends (OpenCL SoA): modified layer requests clean slab rebuild (reused=0, bitmap=0b11).
            const bool whole_slab = eng.requires_whole_slab_upload();
            const bool immutable_slab = whole_slab || eng.use_mmap_slabs;
            const acrd_expert_id_pair_t assigns_delta[2] = { { 0, 1 }, { 0, 2 } };
            areq.plan_epoch = 201u;
            areq.assignments = assigns_delta;
            areq.n_assignments = 2;
            bitmap[0] = 0;
            const uint32_t exp_delta_reused = whole_slab ? 0u : 1u;
            const uint8_t exp_delta_bitmap = whole_slab ? 0x03u : 0x02u;
            if (acrd_expert_client_assign(c2.p, &areq, &arsp, err_buf, sizeof(err_buf)) != 0 ||
                arsp.reused_count != exp_delta_reused || bitmap[0] != exp_delta_bitmap) {
                return fail("TCP KEEP_EXISTING delta reload failed");
            }
            std::vector<acrd_expert_load_item_t> delta_items;
            for (size_t di = 0; di < 2; ++di) {
                if ((bitmap[0] & static_cast<uint8_t>(1u << di)) == 0u) continue;
                const uint16_t eid = assigns_delta[di].expert_id;
                delta_items.push_back({
                    0, eid,
                    reinterpret_cast<const uint8_t*>(gf[eid].data()), static_cast<uint32_t>(gf[eid].size() * 4),
                    reinterpret_cast<const uint8_t*>(uf[eid].data()), static_cast<uint32_t>(uf[eid].size() * 4),
                    reinterpret_cast<const uint8_t*>(df[eid].data()), static_cast<uint32_t>(df[eid].size() * 4),
                    nullptr, 0
                });
            }
            acrd_expert_load_req_t lreq{};
            acrd_expert_load_req_stamp_abi(&lreq);
            lreq.plan_epoch = 201u;
            acrd_expert_load_rsp_t lrsp{};
            acrd_expert_load_rsp_stamp_abi(&lrsp);
            if (whole_slab && delta_items.size() == 2) {
                // Negative test: duplicate (layer_id, expert_id) in one whole-slab on_load batch MUST be rejected.
                const acrd_expert_load_item_t dup_items[2] = { delta_items[0], delta_items[0] };
                lreq.items = dup_items;
                lreq.n_items = 2;
                lreq.flags = 0;
                if (acrd_expert_client_load(c2.p, &lreq, &lrsp, err_buf, sizeof(err_buf)) == 0) {
                    return fail("TCP whole-slab duplicate on_load batch was unexpectedly accepted");
                }
                // Verify multi-chunk staging/streaming (chunk 1 flags=0, chunk 2 flags=FINAL).
                lreq.items = &delta_items[0];
                lreq.n_items = 1;
                lreq.flags = 0;
                if (acrd_expert_client_load(c2.p, &lreq, &lrsp, err_buf, sizeof(err_buf)) != 0 || lrsp.total_loaded != 1) {
                    return fail("TCP immutable-slab chunk 1 load failed");
                }
                lreq.items = &delta_items[1];
                lreq.n_items = 1;
                lreq.flags = ACRD_EXPERT_LOAD_FLAG_FINAL;
                if (acrd_expert_client_load(c2.p, &lreq, &lrsp, err_buf, sizeof(err_buf)) != 0 || lrsp.total_loaded != 2) {
                    return fail("TCP immutable-slab chunk 2 load failed");
                }
            } else {
                lreq.items = delta_items.data();
                lreq.n_items = delta_items.size();
                lreq.flags = ACRD_EXPERT_LOAD_FLAG_FINAL;
                if (acrd_expert_client_load(c2.p, &lreq, &lrsp, err_buf, sizeof(err_buf)) != 0 || lrsp.total_loaded != 2) {
                    return fail("TCP delta load of E2 failed");
                }
            }
            if (immutable_slab) {
                // Negative test: !RESET incremental assign on a finalized immutable-slab layer MUST be rejected
                // and preserve existing E1/E2 weights for the eval below.
                const acrd_expert_id_pair_t inc_add[1] = { { 0, 3 } };
                acrd_expert_assign_req_t inc_req{};
                acrd_expert_assign_req_stamp_abi(&inc_req);
                inc_req.plan_epoch = 201u;
                inc_req.n_layers = 1;
                inc_req.n_experts = n_exp;
                inc_req.n_embd = embd;
                inc_req.ff_dim = ff;
                inc_req.flags = ACRD_ASSIGN_FLAG_HAS_MODEL_HASH;
                inc_req.has_model_hash = 1u;
                std::memcpy(inc_req.model_hash, hash1, 32u);
                inc_req.layer_specs = nullptr;
                inc_req.n_layer_specs = 0;
                inc_req.assignments = inc_add;
                inc_req.n_assignments = 1;
                acrd_expert_assign_rsp_t inc_rsp{};
                acrd_expert_assign_rsp_stamp_abi(&inc_rsp);
                if (acrd_expert_client_assign(c2.p, &inc_req, &inc_rsp, err_buf, sizeof(err_buf)) == 0) {
                    return fail("TCP immutable-slab !RESET incremental assign on loaded layer was unexpectedly accepted");
                }
            }

            // Eval over Q8_0 wire using retained E1 + newly loaded E2
            const acrd_expert_eval_pair_t epairs[2] = { { 0, 1 }, { 1, 2 } };
            const float ew[2] = { 0.6f, 0.4f };
            acrd_expert_eval_req_t ereq{};
            acrd_expert_eval_req_stamp_abi(&ereq);
            ereq.plan_epoch = 201u;
            ereq.layer_id = 0;
            ereq.n_embd = embd;
            ereq.n_active_tokens = 2;
            ereq.n_pairs = 2;
            ereq.pairs = epairs;
            ereq.weights_f32 = ew;
            ereq.x_f32 = x.data();
            if (acrd_expert_client_eval_begin(c2.p, &ereq, err_buf, sizeof(err_buf)) != 0) {
                return fail("TCP Q8_0 delta eval_begin failed");
            }
            std::vector<float> out(2u * embd, 0.0f);
            uint32_t cu = 0, wu = 0;
            if (acrd_expert_client_eval_finish(c2.p, out.data(), 2, &cu, &wu, err_buf, sizeof(err_buf)) != 0) {
                return fail("TCP Q8_0 delta eval_finish failed");
            }
            std::vector<float> ref(2u * embd, 0.0f);
            eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff, gf[1].data(), uf[1].data(), df[1].data(),
                                x.data(), 0.6f, ref.data());
            eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff, gf[2].data(), uf[2].data(), df[2].data(),
                                x.data() + embd, 0.4f, ref.data() + embd);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                dot += static_cast<double>(out[i]) * static_cast<double>(ref[i]);
                na += static_cast<double>(out[i]) * static_cast<double>(out[i]);
                nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double cos_sim = compute_cosine_similarity(dot, na, nb);
            if (cos_sim < 0.999) return fail("TCP Q8_0 delta eval cosine < 0.999");

            // Grow path: KEEP_EXISTING expanding capacity 2 -> 3 ({E1, E2, E3}).
            // Direct-slice and --mmap-slabs backends copy E1 & E2 into new slab (reused=2, bitmap=0x04).
            // Whole-slab backends (OpenCL SoA) mark all 3 slots missing (reused=0, bitmap=0x07).
            const acrd_expert_id_pair_t assigns_grow[3] = { { 0, 1 }, { 0, 2 }, { 0, 3 } };
            areq.plan_epoch = 202u;
            areq.assignments = assigns_grow;
            areq.n_assignments = 3;
            bitmap[0] = 0;
            const uint32_t exp_grow_reused = whole_slab ? 0u : 2u;
            const uint8_t exp_grow_bitmap = whole_slab ? 0x07u : 0x04u;
            if (acrd_expert_client_assign(c2.p, &areq, &arsp, err_buf, sizeof(err_buf)) != 0 ||
                arsp.reused_count != exp_grow_reused || bitmap[0] != exp_grow_bitmap) {
                return fail("TCP KEEP_EXISTING grow path failed");
            }
            std::vector<acrd_expert_load_item_t> grow_items;
            for (size_t gi = 0; gi < 3; ++gi) {
                if ((bitmap[0] & static_cast<uint8_t>(1u << gi)) == 0u) continue;
                const uint16_t eid = assigns_grow[gi].expert_id;
                grow_items.push_back({
                    0, eid,
                    reinterpret_cast<const uint8_t*>(gf[eid].data()), static_cast<uint32_t>(gf[eid].size() * 4),
                    reinterpret_cast<const uint8_t*>(uf[eid].data()), static_cast<uint32_t>(uf[eid].size() * 4),
                    reinterpret_cast<const uint8_t*>(df[eid].data()), static_cast<uint32_t>(df[eid].size() * 4),
                    nullptr, 0
                });
            }
            lreq.plan_epoch = 202u;
            lreq.items = grow_items.data();
            lreq.n_items = grow_items.size();
            lreq.flags = ACRD_EXPERT_LOAD_FLAG_FINAL;
            if (acrd_expert_client_load(c2.p, &lreq, &lrsp, err_buf, sizeof(err_buf)) != 0 || lrsp.total_loaded != 3) {
                return fail("TCP grow load failed");
            }
            const acrd_expert_eval_pair_t gpairs[3] = { { 0, 1 }, { 0, 3 }, { 1, 2 } };
            const float gw[3] = { 0.5f, 0.5f, 1.0f };
            ereq.plan_epoch = 202u;
            ereq.n_pairs = 3;
            ereq.pairs = gpairs;
            ereq.weights_f32 = gw;
            if (acrd_expert_client_eval_begin(c2.p, &ereq, err_buf, sizeof(err_buf)) != 0 ||
                acrd_expert_client_eval_finish(c2.p, out.data(), 2, &cu, &wu, err_buf, sizeof(err_buf)) != 0) {
                return fail("TCP Q8_0 grow eval failed");
            }
            std::vector<float> gref(2u * embd, 0.0f);
            eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff, gf[1].data(), uf[1].data(), df[1].data(),
                                x.data(), 0.5f, gref.data());
            eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff, gf[3].data(), uf[3].data(), df[3].data(),
                                x.data(), 0.5f, gref.data());
            eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff, gf[2].data(), uf[2].data(), df[2].data(),
                                x.data() + embd, 1.0f, gref.data() + embd);
            double gdot = 0.0, gna = 0.0, gnb = 0.0;
            for (size_t i = 0; i < gref.size(); ++i) {
                gdot += static_cast<double>(out[i]) * static_cast<double>(gref[i]);
                gna += static_cast<double>(out[i]) * static_cast<double>(out[i]);
                gnb += static_cast<double>(gref[i]) * static_cast<double>(gref[i]);
            }
            const double gcos = (gna > 0.0 && gnb > 0.0) ? (gdot / (std::sqrt(gna) * std::sqrt(gnb))) : 1.0;
            if (gcos < 0.999) return fail("TCP Q8_0 grow eval cosine < 0.999");

            // Hash mismatch (hash2 != hash1) MUST force full reload (reused=0, bitmap=0b111)
            areq.plan_epoch = 203u;
            std::memcpy(areq.model_hash, hash2, 32u);
            bitmap[0] = 0;
            if (acrd_expert_client_assign(c2.p, &areq, &arsp, err_buf, sizeof(err_buf)) != 0 ||
                arsp.reused_count != 0 || bitmap[0] != 0x07u) {
                return fail("TCP KEEP_EXISTING hash mismatch did not force full reload");
            }

            // Clamped SwiGLU (f16=0x4900, L=10.0f) round-trip over TCP v4 wire
            {
                acrd_expert_layer_spec_t clamp_spec{
                    GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32,
                    (static_cast<uint32_t>(0x4900u) << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_SWIGLU
                };
                const acrd_expert_id_pair_t ca_pair[1] = { { 0, 0 } };
                acrd_expert_assign_req_t careq{};
                acrd_expert_assign_req_stamp_abi(&careq);
                careq.plan_epoch = 204u;
                careq.n_layers = 1;
                careq.n_experts = n_exp;
                careq.n_embd = embd;
                careq.ff_dim = ff;
                careq.flags = ACRD_ASSIGN_FLAG_RESET;
                careq.layer_specs = &clamp_spec;
                careq.n_layer_specs = 1;
                careq.assignments = ca_pair;
                careq.n_assignments = 1;
                acrd_expert_assign_rsp_t carsp{};
                acrd_expert_assign_rsp_stamp_abi(&carsp);
                if (acrd_expert_client_assign(c2.p, &careq, &carsp, err_buf, sizeof(err_buf)) != 0) {
                    return fail("TCP swiglu_clamp assign failed");
                }
                std::vector<float> tcg(static_cast<size_t>(embd) * ff);
                std::vector<float> tcu(static_cast<size_t>(embd) * ff);
                std::vector<float> tcd(static_cast<size_t>(ff) * embd);
                fill_deterministic_f32(tcg, 7301u, 1.5f);
                fill_deterministic_f32(tcu, 7403u, 1.5f);
                fill_deterministic_f32(tcd, 7507u, 0.125f);
                acrd_expert_load_item_t citem{
                    0, 0,
                    reinterpret_cast<const uint8_t*>(tcg.data()), static_cast<uint32_t>(tcg.size() * 4),
                    reinterpret_cast<const uint8_t*>(tcu.data()), static_cast<uint32_t>(tcu.size() * 4),
                    reinterpret_cast<const uint8_t*>(tcd.data()), static_cast<uint32_t>(tcd.size() * 4),
                    nullptr, 0
                };
                acrd_expert_load_req_t clreq{};
                acrd_expert_load_req_stamp_abi(&clreq);
                clreq.plan_epoch = 204u;
                clreq.items = &citem;
                clreq.n_items = 1;
                clreq.flags = ACRD_EXPERT_LOAD_FLAG_FINAL;
                acrd_expert_load_rsp_t clrsp{};
                acrd_expert_load_rsp_stamp_abi(&clrsp);
                if (acrd_expert_client_load(c2.p, &clreq, &clrsp, err_buf, sizeof(err_buf)) != 0) {
                    return fail("TCP swiglu_clamp load failed");
                }
                std::vector<float> tcx(embd);
                fill_deterministic_f32(tcx, 7609u, 3.0f);
                const acrd_expert_eval_pair_t cep[1] = { { 0, 0 } };
                const float cew[1] = { 1.0f };
                acrd_expert_eval_req_t cereq{};
                acrd_expert_eval_req_stamp_abi(&cereq);
                cereq.plan_epoch = 204u;
                cereq.layer_id = 0;
                cereq.n_embd = embd;
                cereq.n_active_tokens = 1;
                cereq.n_pairs = 1;
                cereq.wire_dtype = ACRD_DTYPE_F32;
                cereq.pairs = cep;
                cereq.weights_f32 = cew;
                cereq.x_f32 = tcx.data();
                std::vector<float> tcout(embd, 0.0f);
                uint32_t tcu_us = 0, tcw_us = 0;
                if (acrd_expert_client_eval_begin(c2.p, &cereq, err_buf, sizeof(err_buf)) != 0 ||
                    acrd_expert_client_eval_finish(c2.p, tcout.data(), 1u, &tcu_us, &tcw_us, err_buf, sizeof(err_buf)) != 0) {
                    return fail("TCP swiglu_clamp eval failed");
                }
                std::vector<float> tcref(embd, 0.0f);
                std::vector<float> tcref_unclamped(embd, 0.0f);
                eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                                    tcg.data(), tcu.data(), tcd.data(), tcx.data(), 1.0f, tcref.data(), 10.0f);
                eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                                    tcg.data(), tcu.data(), tcd.data(), tcx.data(), 1.0f, tcref_unclamped.data(), 0.0f);
                double diff_sq = 0.0, ref_sq = 0.0, udiff_sq = 0.0, uref_sq = 0.0;
                for (size_t i = 0; i < embd; ++i) {
                    const double d = static_cast<double>(tcout[i]) - static_cast<double>(tcref[i]);
                    const double du = static_cast<double>(tcout[i]) - static_cast<double>(tcref_unclamped[i]);
                    diff_sq += d * d;
                    ref_sq += static_cast<double>(tcref[i]) * static_cast<double>(tcref[i]);
                    udiff_sq += du * du;
                    uref_sq += static_cast<double>(tcref_unclamped[i]) * static_cast<double>(tcref_unclamped[i]);
                }
                const double tcp_rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
                const double tcp_vs_unclamped = (uref_sq > 0.0) ? std::sqrt(udiff_sq / uref_sq) : std::sqrt(udiff_sq);
                const double tcp_tol = eng.is_cpu ? 1e-5 : (eng.backend_name == "hexagon" ? 5e-3 : 2e-3);
                if (tcp_rel_l2 >= tcp_tol || tcp_vs_unclamped < 0.05) {
                    return fail("TCP swiglu_clamp eval parity failed");
                }
            }
        }

        stop_flag = 1;
        srv_thread.join();
        if (srv_rc.load(std::memory_order_acquire) != 0) {
            return fail("TCP loopback server exited non-zero on cooperative stop");
        }
        eng.max_ram_bytes = saved_budget;
        std::fprintf(stderr, "  [PASS] TCP v4 loopback (64-hex secret file, KEEP_EXISTING 0B/delta/hash, negative rejections, rollback)\n");
    }

    // 4c. Optional local SSD disk cache: write-through, full worker restart 0-byte restore,
    //     tamper rejection + self-heal, cap eviction (with other-model priority), zero-disk default
    {
        if (cli.cache_dir.empty() && eng.disk_cache.enabled()) {
            return fail("default omitted --cache-dir unexpectedly enabled disk_cache");
        }
        {
            ExpertDiskCache dc_off;
            if (!dc_off.init("", 0ull) || dc_off.enabled()) {
                return fail("ExpertDiskCache::init(\"\") did not remain disabled");
            }
        }

        struct TempCacheDir {
            std::string path;
            TempCacheDir() = default;
            ~TempCacheDir() {
                if (!path.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(std::filesystem::path(path), ec);
                }
            }
            bool create() {
#if defined(_WIN32)
                char tmp_dir[MAX_PATH] = {};
                const DWORD n = GetTempPathA(MAX_PATH, tmp_dir);
                if (n == 0 || n >= MAX_PATH) return false;
                const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
                const uint64_t ticks = static_cast<uint64_t>(
                    std::chrono::steady_clock::now().time_since_epoch().count());
                path = std::string(tmp_dir) + "accord_ef_cache_selftest_" +
                       std::to_string(pid) + "_" + std::to_string(ticks);
#else
                const unsigned long pid = static_cast<unsigned long>(getpid());
                const uint64_t ticks = static_cast<uint64_t>(
                    std::chrono::steady_clock::now().time_since_epoch().count());
                const char* tmp_env = std::getenv("TMPDIR");
#if defined(__ANDROID__)
                std::string tmp_dir = (tmp_env && *tmp_env) ? std::string(tmp_env) : std::string("/data/local/tmp");
#else
                std::string tmp_dir = (tmp_env && *tmp_env) ? std::string(tmp_env) : std::string("/tmp");
#endif
                while (tmp_dir.size() > 1u && tmp_dir.back() == '/') {
                    tmp_dir.pop_back();
                }
                const std::string sep = (tmp_dir == "/") ? "" : "/";
                path = tmp_dir + sep + "accord_ef_cache_selftest_" +
                       std::to_string(pid) + "_" + std::to_string(ticks);
#endif
                std::error_code ec;
                std::filesystem::create_directories(std::filesystem::path(path), ec);
                return !ec;
            }
        } tmp_cache;

        if (!tmp_cache.create()) {
            return fail("failed to create temporary disk cache directory");
        }

        eng.clear_plan();
        const uint32_t dc_embd = 256;
        const uint32_t dc_ff = 256;
        const uint32_t dc_n_exp = 2;
        const ggml_type dc_qt = eng.supported_format_mask[static_cast<size_t>(GGML_TYPE_Q4_K)]
            ? GGML_TYPE_Q4_K
            : GGML_TYPE_F32;

        std::vector<std::vector<uint8_t>> gq(dc_n_exp), uq(dc_n_exp), dq(dc_n_exp);
        for (uint32_t e = 0; e < dc_n_exp; ++e) {
            std::vector<float> gf(static_cast<size_t>(dc_embd) * dc_ff);
            std::vector<float> uf(static_cast<size_t>(dc_embd) * dc_ff);
            std::vector<float> df(static_cast<size_t>(dc_ff) * dc_embd);
            fill_deterministic_f32(gf, 8100u + e * 11u, 0.15f);
            fill_deterministic_f32(uf, 8200u + e * 13u, 0.15f);
            fill_deterministic_f32(df, 8300u + e * 17u, 0.15f);
            std::vector<float> gd, ud, dd;
            quantize_and_dequantize_rows(dc_qt, gf, dc_embd, dc_ff, gq[e], gd);
            quantize_and_dequantize_rows(dc_qt, uf, dc_embd, dc_ff, uq[e], ud);
            quantize_and_dequantize_rows(dc_qt, df, dc_ff, dc_embd, dq[e], dd);
        }

        uint8_t dc_hash1[32] = {};
        uint8_t dc_hash2[32] = {};
        for (int i = 0; i < 32; ++i) {
            dc_hash1[i] = static_cast<uint8_t>(0x31 + i);
            dc_hash2[i] = static_cast<uint8_t>(0xB1 + i);
        }

        acrd_expert_layer_spec_t dc_spec{
            static_cast<uint32_t>(dc_qt),
            static_cast<uint32_t>(dc_qt),
            static_cast<uint32_t>(dc_qt),
            ACRD_EXPERT_ACT_SWIGLU
        };
        const acrd_expert_id_pair_t dc_assigns[2] = { { 0, 0 }, { 0, 1 } };
        const acrd_expert_load_item_t dc_items[2] = {
            { 0, 0,
              gq[0].data(), static_cast<uint32_t>(gq[0].size()),
              uq[0].data(), static_cast<uint32_t>(uq[0].size()),
              dq[0].data(), static_cast<uint32_t>(dq[0].size()),
              nullptr, 0 },
            { 0, 1,
              gq[1].data(), static_cast<uint32_t>(gq[1].size()),
              uq[1].data(), static_cast<uint32_t>(uq[1].size()),
              dq[1].data(), static_cast<uint32_t>(dq[1].size()),
              nullptr, 0 },
        };
        std::vector<float> dc_x(2u * dc_embd);
        fill_deterministic_f32(dc_x, 8400u, 0.5f);
        const acrd_expert_eval_pair_t dc_pairs[2] = { { 0, 0 }, { 1, 1 } };
        const float dc_w[2] = { 0.7f, 0.3f };

        ExpertWorkerCli wcli = cli;
        wcli.cache_dir = tmp_cache.path;
        wcli.has_cache_max_gib = false;
        wcli.cache_max_gib = 0.0;
        wcli.no_residency = false;

        std::vector<float> ref_out(2u * dc_embd, 0.0f);
        std::filesystem::path exp1_path;

        // 1) Worker #1: cold assign + load (writes through to disk cache) + eval -> destroy (wipe RAM)
        {
            ExpertWorkerEngine w1;
            w1.init(wcli);
            if (!w1.disk_cache.enabled()) {
                return fail("disk cache test: worker #1 disk_cache not enabled");
            }
            uint32_t tot_a = 0, reused = 0, tot_l = 0, cu = 0;
            uint64_t alloc_b = 0, load_b = 0;
            if (w1.handle_assign(500u, 1, dc_n_exp, dc_embd, dc_ff,
                                 ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                 dc_hash1, &dc_spec, 1, dc_assigns, 2,
                                 &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk) {
                return fail("disk cache test: worker #1 assign failed");
            }
            if (w1.handle_load(500u, ACRD_EXPERT_LOAD_FLAG_FINAL, dc_items, 2, &tot_l, &load_b) != kAcrdOk ||
                tot_l != 2u) {
                return fail("disk cache test: worker #1 load failed");
            }
            if (w1.handle_eval(500u, 0, dc_embd, 2, 2, dc_pairs, dc_w, dc_x.data(), ref_out.data(), &cu) != kAcrdOk) {
                return fail("disk cache test: worker #1 eval failed");
            }
            exp1_path = w1.disk_cache.expert_path(dc_hash1, 0, 1);
            std::error_code ec;
            if (exp1_path.empty() || !std::filesystem::exists(exp1_path, ec)) {
                return fail("disk cache test: worker #1 did not persist expert 1 to disk");
            }
        }

        // 2) Worker #2: fresh empty RAM -> KEEP_EXISTING restores both experts from SSD with 0 streamed
        {
            ExpertWorkerEngine w2;
            w2.init(wcli);
            uint32_t tot_a = 0, reused = 0, cu = 0;
            uint64_t alloc_b = 0;
            uint8_t bm2[1] = { 0xFFu };
            if (w2.handle_assign(501u, 1, dc_n_exp, dc_embd, dc_ff,
                                 ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                 dc_hash1, &dc_spec, 1, dc_assigns, 2,
                                 &tot_a, &alloc_b, &reused, bm2, sizeof(bm2)) != kAcrdOk) {
                return fail("disk cache test: worker #2 assign failed");
            }
            if (reused != 2u || bm2[0] != 0x00u || w2.total_loaded != 2u) {
                return fail("disk cache test: worker #2 expected reused=2 bitmap=0x00 streamed=0");
            }
            std::vector<float> out2(2u * dc_embd, -1.0f);
            if (w2.handle_eval(501u, 0, dc_embd, 2, 2, dc_pairs, dc_w, dc_x.data(), out2.data(), &cu) != kAcrdOk) {
                return fail("disk cache test: worker #2 eval failed");
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < ref_out.size(); ++i) {
                max_err = std::max(max_err, std::fabs(out2[i] - ref_out[i]));
            }
            if (max_err != 0.0f) {
                return fail("disk cache test: worker #2 restored eval did not match worker #1 bit-for-bit");
            }
        }

        // 3) Tamper 1 byte inside expert 1's .efx payload -> Worker #3 rejects & deletes it, then heals on load
        {
            std::fstream tf(exp1_path, std::ios::binary | std::ios::in | std::ios::out);
            if (!tf) {
                return fail("disk cache test: failed to open expert 1 cache file for tamper");
            }
            const std::streamoff tamper_off = static_cast<std::streamoff>(ExpertDiskCache::kHeaderSize + 17u);
            tf.seekg(tamper_off);
            char b = 0;
            tf.read(&b, 1);
            if (!tf) {
                return fail("disk cache test: failed to read byte for tamper");
            }
            b = static_cast<char>(static_cast<unsigned char>(b) ^ 0x5Au);
            tf.seekp(tamper_off);
            tf.write(&b, 1);
            tf.flush();
            tf.close();
            if (!tf) {
                return fail("disk cache test: failed to write tampered byte");
            }

            ExpertWorkerEngine w3;
            w3.init(wcli);
            uint32_t tot_a = 0, reused = 0, tot_l = 0, cu = 0;
            uint64_t alloc_b = 0, load_b = 0;
            uint8_t bm3[1] = { 0x00u };
            if (w3.handle_assign(502u, 1, dc_n_exp, dc_embd, dc_ff,
                                 ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                 dc_hash1, &dc_spec, 1, dc_assigns, 2,
                                 &tot_a, &alloc_b, &reused, bm3, sizeof(bm3)) != kAcrdOk) {
                return fail("disk cache test: worker #3 assign failed");
            }
            if (reused != 1u || bm3[0] != 0x02u) {
                return fail("disk cache test: worker #3 expected reused=1 bitmap=0x02 after tamper");
            }
            std::error_code ec;
            if (std::filesystem::exists(exp1_path, ec)) {
                return fail("disk cache test: worker #3 did not delete tampered .efx file");
            }
            // Stream only missing expert 1 -> verify bit-exact eval and re-population on disk
            if (w3.handle_load(502u, ACRD_EXPERT_LOAD_FLAG_FINAL, &dc_items[1], 1, &tot_l, &load_b) != kAcrdOk ||
                tot_l != 2u) {
                return fail("disk cache test: worker #3 reload of missing expert 1 failed");
            }
            std::vector<float> out3(2u * dc_embd, -1.0f);
            if (w3.handle_eval(502u, 0, dc_embd, 2, 2, dc_pairs, dc_w, dc_x.data(), out3.data(), &cu) != kAcrdOk) {
                return fail("disk cache test: worker #3 eval after heal failed");
            }
            float max_err = 0.0f;
            for (size_t i = 0; i < ref_out.size(); ++i) {
                max_err = std::max(max_err, std::fabs(out3[i] - ref_out[i]));
            }
            if (max_err != 0.0f || !std::filesystem::exists(exp1_path, ec)) {
                return fail("disk cache test: worker #3 post-heal eval mismatch or file not re-cached");
            }
        }

        // 4) Eviction test: tiny-cap cache (~1 expert) evicts older file & honors other-model priority
        {
            const uint64_t one_sz =
                static_cast<uint64_t>(ExpertDiskCache::kHeaderSize) +
                static_cast<uint64_t>(gq[0].size()) +
                static_cast<uint64_t>(uq[0].size()) +
                static_cast<uint64_t>(dq[0].size());
            const uint64_t cap1 = one_sz + one_sz / 2ull;
            const std::string ev_dir1 = (std::filesystem::path(tmp_cache.path) / "evict1").string();

            ExpertDiskCache ev_cache;
            if (!ev_cache.init(ev_dir1, cap1) || !ev_cache.enabled()) {
                return fail("disk cache eviction test: init failed");
            }

            ExpertCacheKey k0{};
            k0.model_hash = dc_hash1;
            k0.n_embd = dc_embd;
            k0.ff_dim = dc_ff;
            k0.layer_id = 0;
            k0.expert_id = 0;
            k0.gate_format_id = static_cast<uint32_t>(dc_qt);
            k0.up_format_id = static_cast<uint32_t>(dc_qt);
            k0.down_format_id = static_cast<uint32_t>(dc_qt);
            k0.act_type = ACRD_EXPERT_ACT_SWIGLU;
            k0.gate_len = static_cast<uint32_t>(gq[0].size());
            k0.up_len = static_cast<uint32_t>(uq[0].size());
            k0.down_len = static_cast<uint32_t>(dq[0].size());

            ExpertCacheKey k1 = k0;
            k1.expert_id = 1;

            if (!ev_cache.put(k0, gq[0].data(), uq[0].data(), dq[0].data())) {
                return fail("disk cache eviction test: put E0 failed");
            }
            if (!ev_cache.put(k1, gq[1].data(), uq[1].data(), dq[1].data())) {
                return fail("disk cache eviction test: put E1 failed");
            }
            std::error_code ec;
            const std::filesystem::path p0 = ev_cache.expert_path(dc_hash1, 0, 0);
            const std::filesystem::path p1 = ev_cache.expert_path(dc_hash1, 0, 1);
            if (ev_cache.tracked_bytes() > cap1 ||
                std::filesystem::exists(p0, ec) ||
                !std::filesystem::exists(p1, ec)) {
                return fail("disk cache eviction test: older E0 was not evicted under tiny cap");
            }

            // Cross-model priority: other model (dc_hash2) evicted before active model (dc_hash1)
            const uint64_t cap2 = one_sz * 2ull + one_sz / 2ull;
            const std::string ev_dir2 = (std::filesystem::path(tmp_cache.path) / "evict2").string();
            ExpertDiskCache ev_model;
            if (!ev_model.init(ev_dir2, cap2)) {
                return fail("disk cache eviction test: cross-model init failed");
            }
            ExpertCacheKey k_other = k0;
            k_other.model_hash = dc_hash2;
            if (!ev_model.put(k0, gq[0].data(), uq[0].data(), dq[0].data()) ||
                !ev_model.put(k_other, gq[0].data(), uq[0].data(), dq[0].data()) ||
                !ev_model.put(k1, gq[1].data(), uq[1].data(), dq[1].data())) {
                return fail("disk cache eviction test: cross-model puts failed");
            }
            const std::filesystem::path pm0 = ev_model.expert_path(dc_hash1, 0, 0);
            const std::filesystem::path pm1 = ev_model.expert_path(dc_hash1, 0, 1);
            const std::filesystem::path p_other = ev_model.expert_path(dc_hash2, 0, 0);
            if (ev_model.tracked_bytes() > cap2 ||
                std::filesystem::exists(p_other, ec) ||
                !std::filesystem::exists(pm0, ec) ||
                !std::filesystem::exists(pm1, ec)) {
                return fail("disk cache eviction test: other model was not evicted first");
            }
        }

        // 5) SiLU_NoGate (up_len == 0, up_ptr == nullptr) round-trip via get_into()
        {
            const std::string ng_dir = (std::filesystem::path(tmp_cache.path) / "nogate").string();
            ExpertDiskCache ng_cache;
            if (!ng_cache.init(ng_dir, 0ull) || !ng_cache.enabled()) {
                return fail("disk cache SiLU_NoGate test: init failed");
            }
            ExpertCacheKey k_ng{};
            k_ng.model_hash = dc_hash1;
            k_ng.n_embd = dc_embd;
            k_ng.ff_dim = dc_ff;
            k_ng.layer_id = 0;
            k_ng.expert_id = 0;
            k_ng.gate_format_id = static_cast<uint32_t>(dc_qt);
            k_ng.up_format_id = 0u;
            k_ng.down_format_id = static_cast<uint32_t>(dc_qt);
            k_ng.act_type = ACRD_EXPERT_ACT_SILU_NO_GATE;
            k_ng.gate_len = static_cast<uint32_t>(gq[0].size());
            k_ng.up_len = 0u;
            k_ng.down_len = static_cast<uint32_t>(dq[0].size());

            if (!ng_cache.put(k_ng, gq[0].data(), nullptr, dq[0].data()) || !ng_cache.has_entry_fast(k_ng)) {
                return fail("disk cache SiLU_NoGate test: put/has_entry_fast failed");
            }
            std::vector<uint8_t> ng_g(gq[0].size(), 0u);
            std::vector<uint8_t> ng_d(dq[0].size(), 0u);
            if (!ng_cache.get_into(k_ng, ng_g.data(), nullptr, ng_d.data()) ||
                ng_g != gq[0] || ng_d != dq[0]) {
                return fail("disk cache SiLU_NoGate test: get_into round-trip mismatch");
            }
        }

        std::fprintf(stderr, "  [PASS] disk cache (%s: restart 0B restore bit-exact, tamper reject+heal, cap eviction, SiLU_NoGate get_into, zero-disk default)\n",
                     ggml_type_name(dc_qt));
    }

    // 4d. Read-only file-backed mmap slabs (`--mmap-slabs`, `buffer_from_host_ptr`)
    {
        if (!cli.mmap_slabs && eng.use_mmap_slabs) {
            return fail("default omitted --mmap-slabs unexpectedly enabled use_mmap_slabs");
        }

        ggml_backend_dev_props mm_props{};
        if (eng.dev != nullptr) {
            ggml_backend_dev_get_props(eng.dev, &mm_props);
        }

        if (!mm_props.caps.buffer_from_host_ptr) {
            std::fprintf(stderr, "  [SKIP] mmap slabs (backend %s does not support buffer_from_host_ptr)\n",
                         eng.backend_name.c_str());
        } else {
            // Unit tests for MmapLayerSlabFile::compute_layout
            const size_t os_ps = MmapLayerSlabFile::query_os_page_size();
            if (os_ps < MmapLayerSlabFile::kMinPageSize || (os_ps & (os_ps - 1u)) != 0u) {
                return fail("mmap slabs: invalid OS page size");
            }
            const MmapSlabLayout ovf_lay = MmapLayerSlabFile::compute_layout(
                0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, os_ps);
            if (ovf_lay.valid) {
                return fail("mmap slabs: compute_layout failed to reject overflow");
            }
            const MmapSlabLayout ng_lay = MmapLayerSlabFile::compute_layout(2u, 1024u, 0u, 1024u, os_ps);
            if (!ng_lay.valid || ng_lay.gate_off != 0u || ng_lay.up_off != 0u ||
                (ng_lay.down_off % 64u) != 0u || (ng_lay.total_bytes % os_ps) != 0u || ng_lay.total_bytes == 0u) {
                return fail("mmap slabs: compute_layout SiLU_NoGate invariants failed");
            }
            // Verify iOS Metal EP auto-budget formula (mmap working-set vs anonymous Jetsam clamp)
            // and --mmap-slabs / --no-mmap-slabs CLI last-wins handling.
            if (accord_llama_wrapper::compute_ios_metal_ep_auto_budget_bytes(
                    5461ull * kMiB, 4980ull * kMiB, /*use_mmap_slabs=*/true) != 4821ull * kMiB ||
                accord_llama_wrapper::compute_ios_metal_ep_auto_budget_bytes(
                    5461ull * kMiB, 4980ull * kMiB, /*use_mmap_slabs=*/false) != 4468ull * kMiB ||
                accord_llama_wrapper::compute_ios_metal_ep_auto_budget_bytes(
                    10922ull * kMiB, 12000ull * kMiB, /*use_mmap_slabs=*/false) != (10922ull - 512ull) * kMiB) {
                return fail("mmap slabs: iOS Metal EP auto-budget invariant failed");
            }
            {
                const char* argv_off[] = {
                    "accord-engine-llamacpp", "--accord-expert-worker",
                    "--mmap-slab-dir", "dummy_dir", "--no-mmap-slabs"
                };
                const ExpertWorkerCli c_off = parse_cli(5, argv_off);
                if (c_off.mmap_slabs || !c_off.mmap_slab_dir.empty()) {
                    return fail("mmap slabs: --no-mmap-slabs failed to disable mmap_slabs and clear dir");
                }
                const char* argv_on[] = {
                    "accord-engine-llamacpp", "--accord-expert-worker",
                    "--no-mmap-slabs", "--mmap-slabs=true"
                };
                const ExpertWorkerCli c_on = parse_cli(4, argv_on);
                if (!c_on.mmap_slabs) {
                    return fail("mmap slabs: --mmap-slabs=true failed to re-enable mmap_slabs");
                }
                const char* argv_eq_off[] = {
                    "accord-engine-llamacpp", "--accord-expert-worker",
                    "--mmap-slab-dir", "dummy_dir", "--mmap-slabs=0"
                };
                const ExpertWorkerCli c_eq_off = parse_cli(5, argv_eq_off);
                if (c_eq_off.mmap_slabs || !c_eq_off.mmap_slab_dir.empty()) {
                    return fail("mmap slabs: --mmap-slabs=0 failed to disable mmap_slabs and clear dir");
                }
            }

            struct TempMmapDir {
                std::filesystem::path root;
                TempMmapDir() = default;
                ~TempMmapDir() {
                    if (!root.empty()) {
                        std::error_code ec;
                        std::filesystem::remove_all(root, ec);
                    }
                }
                bool create() {
                    const uint64_t ticks = static_cast<uint64_t>(
                        std::chrono::steady_clock::now().time_since_epoch().count());
                    root = query_temp_root_dir() /
                        ("accord_ef_mmap_selftest_" +
                         std::to_string(MmapLayerSlabFile::current_pid()) + "_" +
                         std::to_string(ticks));
                    std::error_code ec;
                    std::filesystem::create_directories(root, ec);
                    return !ec;
                }
            } tmp_mm;

            if (!tmp_mm.create()) {
                return fail("mmap slabs: failed to create temporary test directory");
            }
            const std::filesystem::path slab_dir = tmp_mm.root / "slabs";
            const std::filesystem::path cache_dir = tmp_mm.root / "cache";

            auto count_files_in = [](const std::filesystem::path& dir) -> size_t {
                std::error_code ec;
                if (!std::filesystem::exists(dir, ec) || ec) return 0u;
                size_t cnt = 0u;
                for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
                    (void) ent;
                    ++cnt;
                }
                return cnt;
            };

            const uint32_t mm_embd = 256u;
            const uint32_t mm_ff = 256u;
            const uint32_t mm_n_exp = 3u;
            const ggml_type mm_qt = eng.supported_format_mask[static_cast<size_t>(GGML_TYPE_Q4_K)]
                ? GGML_TYPE_Q4_K
                : GGML_TYPE_F32;

            // 2 layers: L0 = SwiGLU, L1 = SiLU_NoGate; 2 assigned experts (E0, E1) per layer (E2 spare for !RESET test)
            std::vector<std::vector<uint8_t>> l0_gq(2), l0_uq(2), l0_dq(2), l1_gq(2), l1_dq(2);
            std::vector<std::vector<float>> l0_gd(2), l0_ud(2), l0_dd(2), l1_gd(2), l1_dd(2);
            for (uint32_t e = 0; e < 2u; ++e) {
                std::vector<float> gf(static_cast<size_t>(mm_embd) * mm_ff);
                std::vector<float> uf(static_cast<size_t>(mm_embd) * mm_ff);
                std::vector<float> df(static_cast<size_t>(mm_ff) * mm_embd);
                fill_deterministic_f32(gf, 9200u + e * 11u, 0.15f);
                fill_deterministic_f32(uf, 9300u + e * 13u, 0.15f);
                fill_deterministic_f32(df, 9400u + e * 17u, 0.15f);
                quantize_and_dequantize_rows(mm_qt, gf, mm_embd, mm_ff, l0_gq[e], l0_gd[e]);
                quantize_and_dequantize_rows(mm_qt, uf, mm_embd, mm_ff, l0_uq[e], l0_ud[e]);
                quantize_and_dequantize_rows(mm_qt, df, mm_ff, mm_embd, l0_dq[e], l0_dd[e]);

                fill_deterministic_f32(gf, 9500u + e * 19u, 0.15f);
                fill_deterministic_f32(df, 9600u + e * 23u, 0.15f);
                quantize_and_dequantize_rows(mm_qt, gf, mm_embd, mm_ff, l1_gq[e], l1_gd[e]);
                quantize_and_dequantize_rows(mm_qt, df, mm_ff, mm_embd, l1_dq[e], l1_dd[e]);
            }

            uint8_t mm_hash[32] = {};
            for (int i = 0; i < 32; ++i) {
                mm_hash[i] = static_cast<uint8_t>(0x51 + i);
            }
            const acrd_expert_layer_spec_t mm_specs[2] = {
                { static_cast<uint32_t>(mm_qt), static_cast<uint32_t>(mm_qt),
                  static_cast<uint32_t>(mm_qt), ACRD_EXPERT_ACT_SWIGLU },
                { static_cast<uint32_t>(mm_qt), 0u,
                  static_cast<uint32_t>(mm_qt), ACRD_EXPERT_ACT_SILU_NO_GATE },
            };
            const acrd_expert_id_pair_t mm_assigns[4] = {
                { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 }
            };
            const acrd_expert_load_item_t mm_items[4] = {
                { 0, 0,
                  l0_gq[0].data(), static_cast<uint32_t>(l0_gq[0].size()),
                  l0_uq[0].data(), static_cast<uint32_t>(l0_uq[0].size()),
                  l0_dq[0].data(), static_cast<uint32_t>(l0_dq[0].size()),
                  nullptr, 0 },
                { 0, 1,
                  l0_gq[1].data(), static_cast<uint32_t>(l0_gq[1].size()),
                  l0_uq[1].data(), static_cast<uint32_t>(l0_uq[1].size()),
                  l0_dq[1].data(), static_cast<uint32_t>(l0_dq[1].size()),
                  nullptr, 0 },
                { 1, 0,
                  l1_gq[0].data(), static_cast<uint32_t>(l1_gq[0].size()),
                  nullptr, 0u,
                  l1_dq[0].data(), static_cast<uint32_t>(l1_dq[0].size()),
                  nullptr, 0 },
                { 1, 1,
                  l1_gq[1].data(), static_cast<uint32_t>(l1_gq[1].size()),
                  nullptr, 0u,
                  l1_dq[1].data(), static_cast<uint32_t>(l1_dq[1].size()),
                  nullptr, 0 },
            };

            std::vector<float> mm_x(2u * mm_embd);
            fill_deterministic_f32(mm_x, 9700u, 0.5f);
            const acrd_expert_eval_pair_t mm_pairs[2] = { { 0, 0 }, { 1, 1 } };
            const float mm_w[2] = { 0.65f, 0.35f };

            std::vector<float> ref_l0(2u * mm_embd, 0.0f);
            std::vector<float> ref_l1(2u * mm_embd, 0.0f);
            for (int p = 0; p < 2; ++p) {
                eval_expert_ref_row(
                    ACRD_EXPERT_ACT_SWIGLU, mm_embd, mm_ff,
                    l0_gd[p].data(), l0_ud[p].data(), l0_dd[p].data(),
                    mm_x.data() + static_cast<size_t>(p) * mm_embd, mm_w[p],
                    ref_l0.data() + static_cast<size_t>(p) * mm_embd);
                eval_expert_ref_row(
                    ACRD_EXPERT_ACT_SILU_NO_GATE, mm_embd, mm_ff,
                    l1_gd[p].data(), nullptr, l1_dd[p].data(),
                    mm_x.data() + static_cast<size_t>(p) * mm_embd, mm_w[p],
                    ref_l1.data() + static_cast<size_t>(p) * mm_embd);
            }

            auto compute_cos = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
                    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
                }
                return compute_cosine_similarity(dot, na, nb);
            };

            ExpertWorkerCli mcli = cli;
            mcli.mmap_slabs = true;
            mcli.mmap_slab_dir = slab_dir.string();
            mcli.cache_dir = cache_dir.string();
            mcli.has_cache_max_gib = false;
            mcli.cache_max_gib = 0.0;
            mcli.no_residency = false;

            std::vector<float> out_w1_l0(2u * mm_embd, 0.0f);
            std::vector<float> out_w1_l1(2u * mm_embd, 0.0f);
            double cos_l0 = 0.0;
            double cos_l1 = 0.0;

            // Worker #1: cold assign + load + eval (SwiGLU + SiLU_NoGate), KEEP_EXISTING 0B reuse, !RESET reject
            {
                ExpertWorkerEngine w1;
                w1.init(mcli);
                if (!w1.use_mmap_slabs || !w1.disk_cache.enabled()) {
                    return fail("mmap slabs: worker #1 did not enable mmap_slabs + disk_cache");
                }
                uint32_t tot_a = 0, reused = 0, tot_l = 0, cu = 0;
                uint64_t alloc_b = 0, load_b = 0;
                if (w1.handle_assign(600u, 2, mm_n_exp, mm_embd, mm_ff,
                                     ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                     mm_hash, mm_specs, 2, mm_assigns, 4,
                                     &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk) {
                    return fail("mmap slabs: worker #1 assign failed");
                }
                if (!w1.layers[0].is_mmap_slab || w1.layers[0].mmap_finalized || w1.layers[0].buf != nullptr ||
                    !w1.layers[1].is_mmap_slab || w1.layers[1].mmap_finalized || w1.layers[1].buf != nullptr) {
                    return fail("mmap slabs: newly assigned layers should be open-for-write and unfinalized");
                }
                if (w1.handle_load(600u, ACRD_EXPERT_LOAD_FLAG_FINAL, mm_items, 4, &tot_l, &load_b) != kAcrdOk ||
                    tot_l != 4u) {
                    return fail("mmap slabs: worker #1 load failed");
                }
                if (!w1.layers[0].mmap_finalized || w1.layers[0].buf == nullptr ||
                    !w1.layers[1].mmap_finalized || w1.layers[1].buf == nullptr) {
                    return fail("mmap slabs: layers were not finalized after load");
                }
                if ((reinterpret_cast<uintptr_t>(w1.layers[0].mmap_file.mapped_ptr()) % os_ps) != 0u ||
                    (reinterpret_cast<uintptr_t>(w1.layers[1].mmap_file.mapped_ptr()) % os_ps) != 0u) {
                    return fail("mmap slabs: mapped pointer is not OS page-aligned");
                }
                if (w1.handle_eval(600u, 0, mm_embd, 2, 2, mm_pairs, mm_w, mm_x.data(), out_w1_l0.data(), &cu) != kAcrdOk ||
                    w1.handle_eval(600u, 1, mm_embd, 2, 2, mm_pairs, mm_w, mm_x.data(), out_w1_l1.data(), &cu) != kAcrdOk) {
                    return fail("mmap slabs: worker #1 eval failed");
                }
                cos_l0 = compute_cos(out_w1_l0, ref_l0);
                cos_l1 = compute_cos(out_w1_l1, ref_l1);
                if (cos_l0 < 0.9998 || cos_l1 < 0.9998) {
                    std::fprintf(stderr, "SELFTEST FAIL: mmap slabs parity cos_l0=%.6f cos_l1=%.6f (< 0.9998)\n",
                                 cos_l0, cos_l1);
                    return 1;
                }

                // KEEP_EXISTING 0-byte reuse
                uint8_t bm[1] = { 0xFFu };
                if (w1.handle_assign(601u, 2, mm_n_exp, mm_embd, mm_ff,
                                     ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                     mm_hash, mm_specs, 2, mm_assigns, 4,
                                     &tot_a, &alloc_b, &reused, bm, sizeof(bm)) != kAcrdOk) {
                    return fail("mmap slabs: KEEP_EXISTING assign failed");
                }
                if (reused != 4u || bm[0] != 0x00u) {
                    return fail("mmap slabs: KEEP_EXISTING expected reused=4 bitmap=0x00");
                }

                // !RESET incremental assign MUST be rejected on finalized mmap slab
                const acrd_expert_id_pair_t inc_pair[1] = { { 0, 2 } };
                if (w1.handle_assign(601u, 2, mm_n_exp, mm_embd, mm_ff,
                                     ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                     mm_hash, nullptr, 0, inc_pair, 1,
                                     &tot_a, &alloc_b, &reused, nullptr, 0) == kAcrdOk) {
                    return fail("mmap slabs: !RESET assign on finalized mmap layer was unexpectedly accepted");
                }

                // Writing again via handle_load into finalized read-only mmap slab MUST be rejected
                if (w1.handle_load(601u, 0u, &mm_items[0], 1, &tot_l, &load_b) == kAcrdOk) {
                    return fail("mmap slabs: handle_load on finalized read-only slab was unexpectedly accepted");
                }
            }
            if (count_files_in(slab_dir) != 0u) {
                return fail("mmap slabs: leaked temp slab files after worker #1 destruction");
            }

            // Worker #2: fresh empty RAM -> disk-cache restores directly into mmap slabs (0 streamed)
            {
                ExpertWorkerEngine w2;
                w2.init(mcli);
                uint32_t tot_a = 0, reused = 0, cu = 0;
                uint64_t alloc_b = 0;
                uint8_t bm2[1] = { 0xFFu };
                if (w2.handle_assign(602u, 2, mm_n_exp, mm_embd, mm_ff,
                                     ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                     mm_hash, mm_specs, 2, mm_assigns, 4,
                                     &tot_a, &alloc_b, &reused, bm2, sizeof(bm2)) != kAcrdOk) {
                    return fail("mmap slabs: worker #2 disk-cache assign failed");
                }
                if (reused != 4u || bm2[0] != 0x00u || w2.total_loaded != 4u ||
                    !w2.layers[0].mmap_finalized || !w2.layers[1].mmap_finalized) {
                    return fail("mmap slabs: worker #2 did not directly restore & finalize from disk cache");
                }
                std::vector<float> out2_l0(2u * mm_embd, -1.0f);
                std::vector<float> out2_l1(2u * mm_embd, -1.0f);
                if (w2.handle_eval(602u, 0, mm_embd, 2, 2, mm_pairs, mm_w, mm_x.data(), out2_l0.data(), &cu) != kAcrdOk ||
                    w2.handle_eval(602u, 1, mm_embd, 2, 2, mm_pairs, mm_w, mm_x.data(), out2_l1.data(), &cu) != kAcrdOk) {
                    return fail("mmap slabs: worker #2 restored eval failed");
                }
                for (size_t i = 0; i < out_w1_l0.size(); ++i) {
                    if (out2_l0[i] != out_w1_l0[i] || out2_l1[i] != out_w1_l1[i]) {
                        return fail("mmap slabs: worker #2 restored eval did not match worker #1 bit-for-bit");
                    }
                }
            }
            if (count_files_in(slab_dir) != 0u) {
                return fail("mmap slabs: leaked temp slab files after worker #2 destruction");
            }

            // Worker #3: default auto temp-dir sweep when --mmap-slabs is used without --mmap-slab-dir/--cache-dir
            std::filesystem::path auto_slab_dir;
            {
                ExpertWorkerCli acli = cli;
                acli.mmap_slabs = true;
                acli.mmap_slab_dir.clear();
                acli.cache_dir.clear();
                acli.no_residency = false;
                ExpertWorkerEngine w3;
                w3.init(acli);
                auto_slab_dir = w3.mmap_slab_dir;
                uint32_t tot_a = 0, reused = 0, tot_l = 0;
                uint64_t alloc_b = 0, load_b = 0;
                if (w3.handle_assign(603u, 1, mm_n_exp, mm_embd, mm_ff,
                                     ACRD_ASSIGN_FLAG_RESET, nullptr, &mm_specs[0], 1, &mm_assigns[0], 1,
                                     &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk ||
                    w3.handle_load(603u, ACRD_EXPERT_LOAD_FLAG_FINAL, &mm_items[0], 1, &tot_l, &load_b) != kAcrdOk) {
                    return fail("mmap slabs: worker #3 auto-dir assign/load failed");
                }
            }
            std::error_code sweep_ec;
            if (!auto_slab_dir.empty() && std::filesystem::exists(auto_slab_dir, sweep_ec)) {
                return fail("mmap slabs: auto temp slab directory was not swept on shutdown");
            }

            // Worker #4 & #5: Full-budget KEEP_EXISTING regression tests (1-expert shift across
            // tight 100%-full budget, unchanged 0B reuse, rollback on genuine overflow, full-layer
            // Empty eviction) for both --mmap-slabs and direct (non-mmap) slabs.
            {
                const std::filesystem::path shift_slab_dir = tmp_mm.root / "slabs_shift";
                const uint32_t sh_n_exp = 4u;
                std::vector<std::vector<uint8_t>> l2_gq(sh_n_exp), l2_uq(sh_n_exp), l2_dq(sh_n_exp);
                std::vector<std::vector<float>> l2_gd(sh_n_exp), l2_ud(sh_n_exp), l2_dd(sh_n_exp);
                for (uint32_t e = 0u; e < sh_n_exp; ++e) {
                    std::vector<float> gf(static_cast<size_t>(mm_embd) * mm_ff);
                    std::vector<float> uf(static_cast<size_t>(mm_embd) * mm_ff);
                    std::vector<float> df(static_cast<size_t>(mm_ff) * mm_embd);
                    fill_deterministic_f32(gf, 9800u + e * 29u, 0.15f);
                    fill_deterministic_f32(uf, 9900u + e * 31u, 0.15f);
                    fill_deterministic_f32(df, 10000u + e * 37u, 0.15f);
                    quantize_and_dequantize_rows(mm_qt, gf, mm_embd, mm_ff, l2_gq[e], l2_gd[e]);
                    quantize_and_dequantize_rows(mm_qt, uf, mm_embd, mm_ff, l2_uq[e], l2_ud[e]);
                    quantize_and_dequantize_rows(mm_qt, df, mm_ff, mm_embd, l2_dq[e], l2_dd[e]);
                }
                const acrd_expert_layer_spec_t sh_specs[3] = {
                    mm_specs[0],
                    mm_specs[1],
                    mm_specs[0],
                };
                const acrd_expert_id_pair_t sh_arm1[6] = {
                    { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 }, { 2, 0 }, { 2, 1 }
                };
                const acrd_expert_load_item_t sh_arm1_items[6] = {
                    mm_items[0],
                    mm_items[1],
                    mm_items[2],
                    mm_items[3],
                    { 2, 0,
                      l2_gq[0].data(), static_cast<uint32_t>(l2_gq[0].size()),
                      l2_uq[0].data(), static_cast<uint32_t>(l2_uq[0].size()),
                      l2_dq[0].data(), static_cast<uint32_t>(l2_dq[0].size()),
                      nullptr, 0 },
                    { 2, 1,
                      l2_gq[1].data(), static_cast<uint32_t>(l2_gq[1].size()),
                      l2_uq[1].data(), static_cast<uint32_t>(l2_uq[1].size()),
                      l2_dq[1].data(), static_cast<uint32_t>(l2_dq[1].size()),
                      nullptr, 0 },
                };
                const acrd_expert_id_pair_t sh_arm2[6] = {
                    { 0, 1 }, { 1, 0 }, { 1, 1 }, { 2, 0 }, { 2, 1 }, { 2, 2 }
                };
                const acrd_expert_load_item_t sh_item_l2_e2 = {
                    2, 2,
                    l2_gq[2].data(), static_cast<uint32_t>(l2_gq[2].size()),
                    l2_uq[2].data(), static_cast<uint32_t>(l2_uq[2].size()),
                    l2_dq[2].data(), static_cast<uint32_t>(l2_dq[2].size()),
                    nullptr, 0
                };
                const acrd_expert_id_pair_t sh_arm3_ovf[7] = {
                    { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 }, { 2, 0 }, { 2, 1 }, { 2, 2 }
                };
                const acrd_expert_id_pair_t sh_arm4_empty[6] = {
                    { 1, 0 }, { 1, 1 }, { 2, 0 }, { 2, 1 }, { 2, 2 }, { 2, 3 }
                };
                const acrd_expert_load_item_t sh_item_l2_e3 = {
                    2, 3,
                    l2_gq[3].data(), static_cast<uint32_t>(l2_gq[3].size()),
                    l2_uq[3].data(), static_cast<uint32_t>(l2_uq[3].size()),
                    l2_dq[3].data(), static_cast<uint32_t>(l2_dq[3].size()),
                    nullptr, 0
                };

                std::vector<float> ref_sh_l0_e1(mm_embd, 0.0f);
                eval_expert_ref_row(
                    ACRD_EXPERT_ACT_SWIGLU, mm_embd, mm_ff,
                    l0_gd[1].data(), l0_ud[1].data(), l0_dd[1].data(),
                    mm_x.data(), 0.75f, ref_sh_l0_e1.data());

                std::vector<float> ref_sh_l2_a2(2u * mm_embd, 0.0f);
                eval_expert_ref_row(
                    ACRD_EXPERT_ACT_SWIGLU, mm_embd, mm_ff,
                    l2_gd[0].data(), l2_ud[0].data(), l2_dd[0].data(),
                    mm_x.data(), 0.6f, ref_sh_l2_a2.data());
                eval_expert_ref_row(
                    ACRD_EXPERT_ACT_SWIGLU, mm_embd, mm_ff,
                    l2_gd[2].data(), l2_ud[2].data(), l2_dd[2].data(),
                    mm_x.data() + mm_embd, 0.4f, ref_sh_l2_a2.data() + mm_embd);

                std::vector<float> ref_sh_l2_a4(2u * mm_embd, 0.0f);
                eval_expert_ref_row(
                    ACRD_EXPERT_ACT_SWIGLU, mm_embd, mm_ff,
                    l2_gd[2].data(), l2_ud[2].data(), l2_dd[2].data(),
                    mm_x.data(), 0.55f, ref_sh_l2_a4.data());
                eval_expert_ref_row(
                    ACRD_EXPERT_ACT_SWIGLU, mm_embd, mm_ff,
                    l2_gd[3].data(), l2_ud[3].data(), l2_dd[3].data(),
                    mm_x.data() + mm_embd, 0.45f, ref_sh_l2_a4.data() + mm_embd);

                // Worker #4: --mmap-slabs tight-budget KEEP_EXISTING shift + rollback + Empty eviction
                {
                    ExpertWorkerCli scli = cli;
                    scli.mmap_slabs = true;
                    scli.mmap_slab_dir = shift_slab_dir.string();
                    scli.cache_dir.clear();
                    scli.no_residency = false;

                    ExpertWorkerEngine w4;
                    w4.init(scli);
                    uint32_t tot_a = 0, reused = 0, tot_l = 0, cu = 0;
                    uint64_t alloc_b = 0, load_b = 0;
                    if (w4.handle_assign(610u, 3, sh_n_exp, mm_embd, mm_ff,
                                         ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                         mm_hash, sh_specs, 3, sh_arm1, 6,
                                         &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk ||
                        w4.handle_load(610u, ACRD_EXPERT_LOAD_FLAG_FINAL, sh_arm1_items, 6, &tot_l, &load_b) != kAcrdOk ||
                        tot_l != 6u) {
                        return fail("mmap slabs tight-budget test: initial Arm 1 assign/load failed");
                    }

                    // Lock budget to exact 100%-full footprint (strictly < old_L0(2) + L1(2) + new_L2(3)).
                    const uint64_t est_shift_min =
                        w4.estimate_layer_slab_alloc_bytes(mm_embd, mm_ff, w4.layer_cfgs[0], 1u) +
                        w4.estimate_layer_slab_alloc_bytes(mm_embd, mm_ff, w4.layer_cfgs[1], 2u) +
                        w4.estimate_layer_slab_alloc_bytes(mm_embd, mm_ff, w4.layer_cfgs[2], 3u);
                    const uint64_t est_uncompacted =
                        w4.layers[0].alloc_bytes + w4.layers[1].alloc_bytes +
                        w4.estimate_layer_slab_alloc_bytes(mm_embd, mm_ff, w4.layer_cfgs[2], 3u);
                    const uint64_t tight_budget = std::max(w4.planned_bytes, est_shift_min);
                    if (tight_budget >= est_uncompacted) {
                        return fail("mmap slabs tight-budget test: invalid tight budget invariant");
                    }
                    w4.max_ram_bytes = tight_budget;

                    const void* l0_ptr_0 = w4.layers[0].mmap_file.mapped_ptr();
                    const void* l1_ptr_0 = w4.layers[1].mmap_file.mapped_ptr();
                    const void* l2_ptr_0 = w4.layers[2].mmap_file.mapped_ptr();

                    // 4a. Unchanged assignment at 100% budget: 100% reused, 0 missing, same mappings.
                    uint8_t bm_same[1] = { 0xFFu };
                    if (w4.handle_assign(611u, 3, sh_n_exp, mm_embd, mm_ff,
                                         ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                         mm_hash, sh_specs, 3, sh_arm1, 6,
                                         &tot_a, &alloc_b, &reused, bm_same, sizeof(bm_same)) != kAcrdOk ||
                        reused != 6u || bm_same[0] != 0x00u ||
                        w4.layers[0].mmap_file.mapped_ptr() != l0_ptr_0 ||
                        w4.layers[1].mmap_file.mapped_ptr() != l1_ptr_0 ||
                        w4.layers[2].mmap_file.mapped_ptr() != l2_ptr_0) {
                        return fail("mmap slabs tight-budget test: unchanged KEEP_EXISTING failed");
                    }

                    // 4b. 1-expert shift (L0 2->1, L1 unchanged 2->2, L2 2->3) at 100% tight budget:
                    // MUST succeed (no -2 OOM), keep L1 InPlace, compact & finalize L0, reuse L2's E0/E1,
                    // and mark ONLY (L2, E2) missing (bit 5 = 0x20).
                    uint8_t bm_shift[1] = { 0x00u };
                    if (w4.handle_assign(612u, 3, sh_n_exp, mm_embd, mm_ff,
                                         ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                         mm_hash, sh_specs, 3, sh_arm2, 6,
                                         &tot_a, &alloc_b, &reused, bm_shift, sizeof(bm_shift)) != kAcrdOk) {
                        return fail("mmap slabs tight-budget test: 1-expert shift KEEP_EXISTING returned error");
                    }
                    if (tot_a != 6u || reused != 5u || bm_shift[0] != 0x20u || alloc_b > tight_budget) {
                        return fail("mmap slabs tight-budget test: unexpected reused/bitmap/alloc on 1-expert shift");
                    }
                    if (w4.layers[1].mmap_file.mapped_ptr() != l1_ptr_0 || !w4.layers[1].mmap_finalized ||
                        !w4.layers[0].mmap_finalized || w4.layers[0].capacity != 1u ||
                        w4.layers[2].mmap_finalized || w4.layers[2].capacity != 3u) {
                        return fail("mmap slabs tight-budget test: post-shift layer slab states incorrect");
                    }
                    if (count_files_in(shift_slab_dir) != 3u) {
                        return fail("mmap slabs tight-budget test: old slab files not unlinked after shift");
                    }
                    if (w4.handle_load(612u, ACRD_EXPERT_LOAD_FLAG_FINAL, &sh_item_l2_e2, 1, &tot_l, &load_b) != kAcrdOk ||
                        tot_l != 6u || !w4.layers[2].mmap_finalized) {
                        return fail("mmap slabs tight-budget test: delta load of shifted expert (L2, E2) failed");
                    }

                    std::vector<float> out_sh_l0(mm_embd, 0.0f);
                    const acrd_expert_eval_pair_t p_l0_e1[1] = { { 0, 1 } };
                    const float w_l0_e1[1] = { 0.75f };
                    if (w4.handle_eval(612u, 0, mm_embd, 1, 1, p_l0_e1, w_l0_e1, mm_x.data(), out_sh_l0.data(), &cu) != kAcrdOk ||
                        compute_cos(out_sh_l0, ref_sh_l0_e1) < 0.9998) {
                        return fail("mmap slabs tight-budget test: compacted L0 eval parity failed");
                    }
                    const acrd_expert_eval_pair_t p_l0_evicted[1] = { { 0, 0 } };
                    if (w4.handle_eval(612u, 0, mm_embd, 1, 1, p_l0_evicted, w_l0_e1, mm_x.data(), out_sh_l0.data(), &cu) == kAcrdOk) {
                        return fail("mmap slabs tight-budget test: evicted (L0, E0) was unexpectedly evaluated");
                    }
                    std::vector<float> out_sh_l1(2u * mm_embd, 0.0f);
                    if (w4.handle_eval(612u, 1, mm_embd, 2, 2, mm_pairs, mm_w, mm_x.data(), out_sh_l1.data(), &cu) != kAcrdOk ||
                        compute_cos(out_sh_l1, ref_l1) < 0.9998) {
                        return fail("mmap slabs tight-budget test: unchanged InPlace L1 eval parity failed");
                    }
                    std::vector<float> out_sh_l2(2u * mm_embd, 0.0f);
                    const acrd_expert_eval_pair_t p_l2_a2[2] = { { 0, 0 }, { 1, 2 } };
                    const float w_l2_a2[2] = { 0.6f, 0.4f };
                    if (w4.handle_eval(612u, 2, mm_embd, 2, 2, p_l2_a2, w_l2_a2, mm_x.data(), out_sh_l2.data(), &cu) != kAcrdOk ||
                        compute_cos(out_sh_l2, ref_sh_l2_a2) < 0.9998) {
                        return fail("mmap slabs tight-budget test: grown L2 eval parity failed");
                    }

                    // 4c. Genuine budget overflow (7 experts > 6-expert tight budget) MUST return -2 and preserve state.
                    uint8_t bm_ovf[1] = { 0x00u };
                    if (w4.handle_assign(613u, 3, sh_n_exp, mm_embd, mm_ff,
                                         ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                         mm_hash, sh_specs, 3, sh_arm3_ovf, 7,
                                         &tot_a, &alloc_b, &reused, bm_ovf, sizeof(bm_ovf)) != kAcrdErrOom) {
                        return fail("mmap slabs tight-budget test: genuine 7-expert overflow did not return -2");
                    }
                    if (w4.handle_eval(612u, 2, mm_embd, 2, 2, p_l2_a2, w_l2_a2, mm_x.data(), out_sh_l2.data(), &cu) != kAcrdOk ||
                        compute_cos(out_sh_l2, ref_sh_l2_a2) < 0.9998) {
                        return fail("mmap slabs tight-budget test: state corrupted after rejected overflow assign");
                    }

                    // 4d. Full-layer eviction (L0 -> Empty, L1 unchanged, L2 -> 4 experts) at tight budget.
                    const uint64_t est_arm4_min =
                        w4.estimate_layer_slab_alloc_bytes(mm_embd, mm_ff, w4.layer_cfgs[1], 2u) +
                        w4.estimate_layer_slab_alloc_bytes(mm_embd, mm_ff, w4.layer_cfgs[2], 4u);
                    w4.max_ram_bytes = std::max(tight_budget, est_arm4_min);
                    uint8_t bm_a4[1] = { 0x00u };
                    if (w4.handle_assign(614u, 3, sh_n_exp, mm_embd, mm_ff,
                                         ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                         mm_hash, sh_specs, 3, sh_arm4_empty, 6,
                                         &tot_a, &alloc_b, &reused, bm_a4, sizeof(bm_a4)) != kAcrdOk ||
                        reused != 5u || bm_a4[0] != 0x20u ||
                        w4.layers[0].capacity != 0u || w4.layers[0].buf != nullptr ||
                        w4.layers[1].mmap_file.mapped_ptr() != l1_ptr_0 ||
                        count_files_in(shift_slab_dir) != 2u) {
                        return fail("mmap slabs tight-budget test: full-layer Empty eviction + Grow failed");
                    }
                    if (w4.handle_load(614u, ACRD_EXPERT_LOAD_FLAG_FINAL, &sh_item_l2_e3, 1, &tot_l, &load_b) != kAcrdOk ||
                        tot_l != 6u || !w4.layers[2].mmap_finalized) {
                        return fail("mmap slabs tight-budget test: load after full-layer eviction failed");
                    }
                    const acrd_expert_eval_pair_t p_l2_a4[2] = { { 0, 2 }, { 1, 3 } };
                    const float w_l2_a4[2] = { 0.55f, 0.45f };
                    if (w4.handle_eval(614u, 2, mm_embd, 2, 2, p_l2_a4, w_l2_a4, mm_x.data(), out_sh_l2.data(), &cu) != kAcrdOk ||
                        compute_cos(out_sh_l2, ref_sh_l2_a4) < 0.9998) {
                        return fail("mmap slabs tight-budget test: post-eviction L2 eval parity failed");
                    }
                }
                if (count_files_in(shift_slab_dir) != 0u) {
                    return fail("mmap slabs tight-budget test: leaked slab files after worker #4 destruction");
                }

                // Worker #5: direct (non-mmap) tight-budget 1-expert shift parity check
                {
                    ExpertWorkerCli dcli = cli;
                    dcli.mmap_slabs = false;
                    dcli.mmap_slab_dir.clear();
                    dcli.cache_dir.clear();
                    dcli.no_residency = false;

                    ExpertWorkerEngine w5;
                    w5.init(dcli);
                    uint32_t tot_a = 0, reused = 0, tot_l = 0, cu = 0;
                    uint64_t alloc_b = 0, load_b = 0;
                    if (w5.handle_assign(620u, 3, sh_n_exp, mm_embd, mm_ff,
                                         ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                         mm_hash, sh_specs, 3, sh_arm1, 6,
                                         &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk ||
                        w5.handle_load(620u, ACRD_EXPERT_LOAD_FLAG_FINAL, sh_arm1_items, 6, &tot_l, &load_b) != kAcrdOk) {
                        return fail("direct slabs tight-budget test: initial assign/load failed");
                    }
                    const uint64_t est_shift_min =
                        w5.estimate_layer_slab_alloc_bytes(mm_embd, mm_ff, w5.layer_cfgs[0], 1u) +
                        w5.estimate_layer_slab_alloc_bytes(mm_embd, mm_ff, w5.layer_cfgs[1], 2u) +
                        w5.estimate_layer_slab_alloc_bytes(mm_embd, mm_ff, w5.layer_cfgs[2], 3u);
                    w5.max_ram_bytes = std::max(w5.planned_bytes, est_shift_min);
                    uint8_t bm_d[1] = { 0x00u };
                    if (w5.handle_assign(621u, 3, sh_n_exp, mm_embd, mm_ff,
                                         ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH,
                                         mm_hash, sh_specs, 3, sh_arm2, 6,
                                         &tot_a, &alloc_b, &reused, bm_d, sizeof(bm_d)) != kAcrdOk ||
                        reused != 5u || bm_d[0] != 0x20u) {
                        return fail("direct slabs tight-budget test: 1-expert shift KEEP_EXISTING failed");
                    }
                    if (w5.handle_load(621u, ACRD_EXPERT_LOAD_FLAG_FINAL, &sh_item_l2_e2, 1, &tot_l, &load_b) != kAcrdOk ||
                        tot_l != 6u) {
                        return fail("direct slabs tight-budget test: delta load failed");
                    }
                    std::vector<float> out_d(2u * mm_embd, 0.0f);
                    const acrd_expert_eval_pair_t p_l2_a2[2] = { { 0, 0 }, { 1, 2 } };
                    const float w_l2_a2[2] = { 0.6f, 0.4f };
                    if (w5.handle_eval(621u, 2, mm_embd, 2, 2, p_l2_a2, w_l2_a2, mm_x.data(), out_d.data(), &cu) != kAcrdOk ||
                        compute_cos(out_d, ref_sh_l2_a2) < 0.9998) {
                        return fail("direct slabs tight-budget test: post-shift L2 eval parity failed");
                    }
                }
            }

            std::fprintf(
                stderr,
                "  [PASS] mmap slabs (%s: SwiGLU cos=%.6f, SiLU_NoGate cos=%.6f, KEEP_EXISTING 0B reuse + "
                "tight-budget 1-expert shift/compaction/rollback/eviction, disk-cache direct restore, "
                "!RESET reject, 0 leaked files)\n",
                ggml_type_name(mm_qt), cos_l0, cos_l1);
        }
    }

    // 7. Unassigned-layer unsupported quant format tolerance + strict rejection when assigned/loaded/evaluated
    {
        uint32_t unsupported_fmt = static_cast<uint32_t>(GGML_TYPE_COUNT);
        const uint32_t candidates[] = {
            static_cast<uint32_t>(GGML_TYPE_IQ3_XXS),
            static_cast<uint32_t>(GGML_TYPE_I8),
            static_cast<uint32_t>(GGML_TYPE_COUNT),
        };
        for (const uint32_t fid : candidates) {
            if (fid >= static_cast<uint32_t>(GGML_TYPE_COUNT) || !eng.supported_format_mask[fid]) {
                unsupported_fmt = fid;
                break;
            }
        }
        const uint32_t supported_fmt = static_cast<uint32_t>(GGML_TYPE_Q8_0);
        const uint32_t u_embd = 64u;
        const uint32_t u_ff = 64u;
        const acrd_expert_layer_spec_t mixed_specs[2] = {
            { unsupported_fmt, unsupported_fmt, unsupported_fmt, ACRD_EXPERT_ACT_SWIGLU },
            { supported_fmt, supported_fmt, supported_fmt, ACRD_EXPERT_ACT_SWIGLU },
        };
        const acrd_expert_id_pair_t assign_l1_e0[1] = { { 1, 0 } };
        const acrd_expert_id_pair_t assign_l1_e1[1] = { { 1, 1 } };
        const acrd_expert_id_pair_t assign_l0_e0[1] = { { 0, 0 } };

        uint32_t tot_a = 0, reused = 0, tot_l = 0, cu = 0;
        uint64_t alloc_b = 0, load_b = 0;
        if (eng.handle_assign(700u, 2, 2, u_embd, u_ff, ACRD_ASSIGN_FLAG_RESET, nullptr,
                              mixed_specs, 2, assign_l1_e0, 1, &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk ||
            tot_a != 1u || eng.layer_cfgs[0].format_supported || !eng.layer_cfgs[1].format_supported) {
            return fail("unassigned unsupported-format layer on RESET assign failed");
        }
        if (eng.handle_assign(700u, 2, 2, u_embd, u_ff, 0u, nullptr,
                              nullptr, 0, assign_l0_e0, 1, &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdErrInvalidArg) {
            return fail("incremental (!RESET) assign targeting unsupported-format layer was unexpectedly accepted");
        }
        if (eng.handle_assign(701u, 2, 2, u_embd, u_ff, ACRD_ASSIGN_FLAG_RESET, nullptr,
                              mixed_specs, 2, assign_l0_e0, 1, &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdErrInvalidArg ||
            !eng.has_plan || eng.plan_epoch != 700u || eng.total_assigned != 1u) {
            return fail("RESET assign targeting unsupported-format layer was unexpectedly accepted or corrupted state");
        }
        const uint8_t dummy_byte = 0u;
        const acrd_expert_load_item_t bad_load = { 0, 0, &dummy_byte, 1, &dummy_byte, 1, &dummy_byte, 1, nullptr, 0 };
        if (eng.handle_load(700u, 0u, &bad_load, 1, &tot_l, &load_b) != kAcrdErrInvalidArg) {
            return fail("handle_load targeting unsupported-format layer was unexpectedly accepted");
        }
        std::vector<float> ux(u_embd, 1.0f);
        std::vector<float> uout(u_embd, 0.0f);
        const acrd_expert_eval_pair_t upair[1] = { { 0, 0 } };
        const float uw[1] = { 1.0f };
        if (eng.handle_eval(700u, 0, u_embd, 1, 0, nullptr, nullptr, ux.data(), uout.data(), &cu) != kAcrdErrInvalidArg ||
            eng.handle_eval(700u, 0, u_embd, 1, 1, upair, uw, ux.data(), uout.data(), &cu) != kAcrdErrInvalidArg) {
            return fail("handle_eval targeting unsupported-format layer was unexpectedly accepted");
        }
        if (eng.handle_assign(700u, 2, 2, u_embd, u_ff, 0u, nullptr,
                              nullptr, 0, assign_l1_e1, 1, &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk ||
            tot_a != 2u) {
            return fail("incremental (!RESET) assign on supported layer after unsupported-layer plan failed");
        }
        std::fprintf(stderr,
                     "  [PASS] unassigned unsupported-format layer (fmt=%u skipped on L0, rejected on RESET/!RESET/load/eval)\n",
                     unsupported_fmt);
    }

    // Cross-layer structural EvalGraphKey reuse, k_slot bucketing, and weight-rebind isolation.
    {
        const uint32_t c_layers = 4u;
        const uint32_t c_embd = 64u;
        const uint32_t c_ff = 64u;
        const uint32_t c_nexp = 4u;
        std::vector<acrd_expert_layer_spec_t> specs(c_layers);
        for (uint32_t l = 0u; l < c_layers; ++l) {
            specs[l].gate_format_id = GGML_TYPE_F32;
            specs[l].up_format_id = GGML_TYPE_F32;
            specs[l].down_format_id = GGML_TYPE_F32;
            specs[l].flags = ACRD_EXPERT_ACT_SWIGLU;
        }
        std::vector<acrd_expert_id_pair_t> assigns;
        for (uint32_t l = 0u; l < c_layers; ++l) {
            for (uint32_t e = 0u; e < c_nexp; ++e) {
                assigns.push_back({ static_cast<uint16_t>(l), static_cast<uint16_t>(e) });
            }
        }
        uint32_t tot_a = 0u, reused = 0u, tot_l = 0u, cu = 0u;
        uint64_t alloc_b = 0ull, load_b = 0ull;
        if (eng.handle_assign(800u, c_layers, c_nexp, c_embd, c_ff, ACRD_ASSIGN_FLAG_RESET, nullptr,
                              specs.data(), specs.size(), assigns.data(), assigns.size(),
                              &tot_a, &alloc_b, &reused, nullptr, 0) != kAcrdOk) {
            return fail("cross-layer graph cache assign failed");
        }
        std::vector<std::vector<float>> gates(c_layers * c_nexp), ups(c_layers * c_nexp), downs(c_layers * c_nexp);
        std::vector<acrd_expert_load_item_t> items(c_layers * c_nexp);
        for (uint32_t l = 0u; l < c_layers; ++l) {
            for (uint32_t e = 0u; e < c_nexp; ++e) {
                const size_t idx = static_cast<size_t>(l) * c_nexp + e;
                gates[idx].resize(static_cast<size_t>(c_embd) * c_ff);
                ups[idx].resize(static_cast<size_t>(c_embd) * c_ff);
                downs[idx].resize(static_cast<size_t>(c_ff) * c_embd);
                fill_deterministic_f32(gates[idx], 9001u + l * 101u + e * 7u, 0.2f);
                fill_deterministic_f32(ups[idx], 9501u + l * 103u + e * 11u, 0.2f);
                fill_deterministic_f32(downs[idx], 9901u + l * 107u + e * 13u, 0.2f);
                items[idx].layer_id = static_cast<uint16_t>(l);
                items[idx].expert_id = static_cast<uint16_t>(e);
                items[idx].gate_ptr = reinterpret_cast<const uint8_t*>(gates[idx].data());
                items[idx].gate_len = static_cast<uint32_t>(gates[idx].size() * sizeof(float));
                items[idx].up_ptr = reinterpret_cast<const uint8_t*>(ups[idx].data());
                items[idx].up_len = static_cast<uint32_t>(ups[idx].size() * sizeof(float));
                items[idx].down_ptr = reinterpret_cast<const uint8_t*>(downs[idx].data());
                items[idx].down_len = static_cast<uint32_t>(downs[idx].size() * sizeof(float));
                items[idx].extra_ptr = nullptr;
                items[idx].extra_len = 0u;
            }
        }
        if (eng.handle_load(800u, ACRD_EXPERT_LOAD_FLAG_FINAL, items.data(), items.size(), &tot_l, &load_b) != kAcrdOk) {
            return fail("cross-layer graph cache load failed");
        }
        eng.invalidate_graph_cache();
        std::vector<float> cx(c_embd);
        fill_deterministic_f32(cx, 12345u, 0.8f);
        // k=3 and k=4 both bucket to k_slot=4, so all 4 layers across both k=3 and k=4 share 1 graph.
        const acrd_expert_eval_pair_t p3[3] = { { 0, 2 }, { 0, 0 }, { 0, 3 } };
        const float w3[3] = { 0.5f, 0.3f, 0.2f };
        const acrd_expert_eval_pair_t p4[4] = { { 0, 0 }, { 0, 1 }, { 0, 2 }, { 0, 3 } };
        const float w4[4] = { 0.25f, 0.25f, 0.25f, 0.25f };
        std::vector<float> cout(c_embd), cref(c_embd);
        for (int round = 0; round < 2; ++round) {
            const acrd_expert_eval_pair_t* pp = (round == 0) ? p3 : p4;
            const float* wp = (round == 0) ? w3 : w4;
            const uint16_t np = (round == 0) ? 3u : 4u;
            for (uint32_t l = 0u; l < c_layers; ++l) {
                std::fill(cout.begin(), cout.end(), -123.0f);
                if (eng.handle_eval(800u, l, c_embd, 1u, np, pp, wp, cx.data(), cout.data(), &cu) != kAcrdOk) {
                    return fail("cross-layer graph cache eval failed");
                }
                std::fill(cref.begin(), cref.end(), 0.0f);
                for (uint16_t p = 0u; p < np; ++p) {
                    const size_t idx = static_cast<size_t>(l) * c_nexp + pp[p].expert_id;
                    eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, c_embd, c_ff,
                                        gates[idx].data(), ups[idx].data(), downs[idx].data(),
                                        cx.data(), wp[p], cref.data());
                }
                const float c_tol = eng.is_cpu
                    ? 1e-4f
                    : (eng.backend_name == "hexagon" ? 1e-2f : 2e-3f);
                const double c_min_cos = (eng.backend_name == "hexagon") ? 0.9995 : 0.9999;
                float c_max_err = 0.0f;
                double c_dot = 0.0, c_na = 0.0, c_nb = 0.0;
                for (uint32_t d = 0u; d < c_embd; ++d) {
                    c_max_err = std::max(c_max_err, std::fabs(cout[d] - cref[d]));
                    c_dot += static_cast<double>(cout[d]) * static_cast<double>(cref[d]);
                    c_na += static_cast<double>(cout[d]) * static_cast<double>(cout[d]);
                    c_nb += static_cast<double>(cref[d]) * static_cast<double>(cref[d]);
                }
                const double c_cos = compute_cosine_similarity(c_dot, c_na, c_nb);
                if (c_max_err > c_tol || c_cos < c_min_cos) {
                    std::fprintf(stderr,
                                 "SELFTEST FAIL: cross-layer graph cache weight-rebind mismatch "
                                 "(round=%d L%u max_err=%g > %g cos=%.6f)\n",
                                 round, l, c_max_err, c_tol, c_cos);
                    return 1;
                }
            }
        }
        size_t total_cached = 0u;
        for (const SessionSlot& s : eng.sessions) {
            if (s.graph_cache.size() != s.graph_cache_index.size()) {
                return fail("graph_cache list/index size mismatch");
            }
            total_cached += s.graph_cache.size();
        }
        if (total_cached != 1u) {
            return fail("expected 4 layers across k=3,4 to share exactly 1 cached graph");
        }
        std::fprintf(stderr, "  [PASS] cross-layer graph cache reuse, k_slot bucketing (k=3,4 -> 1 entry), and weight rebind isolation\n");
    }

    std::fprintf(stderr, "accord-expert-worker --selftest: ALL PASS (%s)\n", eng.backend_name.c_str());
    std::fflush(stderr);
    return 0;
}

int run_selftest_mmap_ladder(const ExpertWorkerCli& cli, const volatile uint8_t* stop_flag) {
    ExpertWorkerCli lcli = cli;
    lcli.mmap_slabs = true;

    ExpertWorkerEngine eng;
    eng.init(lcli);

    const ggml_type qt = eng.supported_format_mask[static_cast<size_t>(GGML_TYPE_Q4_K)]
        ? GGML_TYPE_Q4_K
        : (eng.supported_format_mask[static_cast<size_t>(GGML_TYPE_Q4_0)] ? GGML_TYPE_Q4_0 : GGML_TYPE_F32);
    const uint32_t embd = 2048u;
    const uint32_t ff = 512u;
    const uint32_t gate_bytes = static_cast<uint32_t>(ggml_row_size(qt, embd) * ff);
    const uint32_t up_bytes = static_cast<uint32_t>(ggml_row_size(qt, embd) * ff);
    const uint32_t down_bytes = static_cast<uint32_t>(ggml_row_size(qt, ff) * embd);
    const size_t page_size = MmapLayerSlabFile::query_os_page_size();

    uint64_t target_bytes = 5ull * kGiB;
    if (cli.has_max_ram_gib) {
        const double bytes_d = cli.max_ram_gib * static_cast<double>(kGiB);
        target_bytes = (bytes_d >= static_cast<double>((std::numeric_limits<uint64_t>::max)()))
            ? (std::numeric_limits<uint64_t>::max)()
            : static_cast<uint64_t>(bytes_d);
        if (target_bytes < kMiB) {
            target_bytes = kMiB;
        }
    }

    // For compact smoke runs (<= 512 MiB, e.g. --max-ram-gib 0.25 on Windows/Linux),
    // use 19 experts (~32.1 MiB/layer) capped at 2 layers (~64 MiB).
    // For full device sweeps (e.g. iPad Air M3 up to 5.0 GiB), use 179 experts (~302.1 MiB/layer).
    const bool compact_smoke = (target_bytes <= 512ull * kMiB);
    const uint32_t n_exp = compact_smoke ? 19u : 179u;
    const MmapSlabLayout lay = MmapLayerSlabFile::compute_layout(n_exp, gate_bytes, up_bytes, down_bytes, page_size);
    if (!lay.valid) {
        std::fprintf(stderr, "MMAP-LADDER FAIL: compute_layout failed\n");
        return 1;
    }
    const uint64_t raw_steps = target_bytes / static_cast<uint64_t>(lay.total_bytes);
    const uint32_t capped_steps = static_cast<uint32_t>(std::min<uint64_t>(raw_steps, 4096ull));
    const uint32_t max_steps = compact_smoke
        ? std::max<uint32_t>(1u, std::min<uint32_t>(2u, capped_steps))
        : std::max<uint32_t>(1u, capped_steps);

    struct LadderLayer {
        ggml_backend_t backend = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_context* ctx = nullptr;
        ggml_tensor* gate_3d = nullptr;
        ggml_tensor* up_3d = nullptr;
        ggml_tensor* down_3d = nullptr;
        MmapLayerSlabFile file;

        LadderLayer() = default;
        ~LadderLayer() { release(); }
        LadderLayer(const LadderLayer&) = delete;
        LadderLayer& operator=(const LadderLayer&) = delete;
        LadderLayer(LadderLayer&& o) noexcept
            : backend(o.backend), buf(o.buf), ctx(o.ctx),
              gate_3d(o.gate_3d), up_3d(o.up_3d), down_3d(o.down_3d),
              file(std::move(o.file)) {
            o.backend = nullptr;
            o.buf = nullptr;
            o.ctx = nullptr;
            o.gate_3d = nullptr;
            o.up_3d = nullptr;
            o.down_3d = nullptr;
        }
        void release() noexcept {
            if (buf != nullptr) {
                if (backend != nullptr) {
                    ggml_backend_synchronize(backend);
                }
                ggml_backend_buffer_free(buf);
                buf = nullptr;
            }
            if (ctx != nullptr) {
                ggml_free(ctx);
                ctx = nullptr;
            }
            file.close_and_unlink();
            gate_3d = nullptr;
            up_3d = nullptr;
            down_3d = nullptr;
            backend = nullptr;
        }
    };

    struct LadderCleanupGuard {
        std::vector<LadderLayer> layers;
        std::filesystem::path dir;
        ~LadderCleanupGuard() {
            layers.clear();
            if (!dir.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        }
    };

    const uint64_t ticks = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path ladder_dir =
        eng.mmap_slab_dir / ("ladder_" + std::to_string(MmapLayerSlabFile::current_pid()) + "_" + std::to_string(ticks));
    {
        std::error_code ec;
        std::filesystem::create_directories(ladder_dir, ec);
        if (ec) {
            std::fprintf(stderr, "MMAP-LADDER FAIL: cannot create temp dir: %s\n", ec.message().c_str());
            return 1;
        }
    }

    uint32_t steps_completed = 0u;
    uint64_t mapped_bytes = 0ull;
    std::string stop_reason = "reached_target";

    {
        LadderCleanupGuard guard;
        guard.dir = ladder_dir;

        std::fprintf(
            stderr,
            "[MMAP-LADDER] start backend=%s device=\"%s\" fmt=%s geom=%ux%ux%u slab=%.1f MiB page=%zu B target=%.2f GiB no_residency=%s\n",
            eng.backend_name.c_str(),
            eng.device_desc.c_str(),
            ggml_type_name(qt),
            embd, ff, n_exp,
            static_cast<double>(lay.total_bytes) / static_cast<double>(kMiB),
            page_size,
            static_cast<double>(target_bytes) / static_cast<double>(kGiB),
            eng.no_residency_status.c_str());
        std::fflush(stderr);

        // Pre-quantize 2 compact prototype experts (~3.4 MiB total) so building each slab uses near-zero RAM.
        std::vector<uint8_t> proto_g[2], proto_u[2], proto_d[2];
        std::vector<float> proto_gd[2], proto_ud[2], proto_dd[2];
        {
            std::vector<float> gf(static_cast<size_t>(embd) * ff);
            std::vector<float> uf(static_cast<size_t>(embd) * ff);
            std::vector<float> df(static_cast<size_t>(ff) * embd);
            for (uint32_t pi = 0; pi < 2u; ++pi) {
                fill_deterministic_f32(gf, 12000u + pi * 17u, 0.08f);
                fill_deterministic_f32(uf, 13000u + pi * 19u, 0.08f);
                fill_deterministic_f32(df, 14000u + pi * 23u, 0.08f);
                quantize_and_dequantize_rows(qt, gf, embd, ff, proto_g[pi], proto_gd[pi]);
                quantize_and_dequantize_rows(qt, uf, embd, ff, proto_u[pi], proto_ud[pi]);
                quantize_and_dequantize_rows(qt, df, ff, embd, proto_d[pi], proto_dd[pi]);
            }
        }

        std::vector<float> x_in_host(embd);
        fill_deterministic_f32(x_in_host, 15001u, 0.5f);
        std::vector<uint8_t> graph_mem(
            ggml_tensor_overhead() * 24u + ggml_graph_overhead_custom(32u, /*grads=*/false) + 4096u);

        for (uint32_t step = 1u; step <= max_steps; ++step) {
            if (stop_flag != nullptr && *stop_flag != 0u) {
                stop_reason = "cancelled";
                break;
            }
            size_t dev_free_pre = 0u, dev_total_pre = 0u;
            if (eng.dev != nullptr) {
                ggml_backend_dev_memory(eng.dev, &dev_free_pre, &dev_total_pre);
            }
            if (eng.backend_name == "metal" && dev_total_pre > 256ull * kMiB) {
                const uint64_t metal_safe_cap = static_cast<uint64_t>(dev_total_pre) - 256ull * kMiB;
                if (mapped_bytes + static_cast<uint64_t>(lay.total_bytes) > metal_safe_cap) {
                    stop_reason = "metal_working_set_headroom";
                    break;
                }
            }
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
            {
                const uint64_t pa_pre = static_cast<uint64_t>(os_proc_available_memory());
                const uint64_t min_ios_avail = static_cast<uint64_t>(lay.total_bytes) + 256ull * kMiB;
                if (pa_pre > 0ull && pa_pre < min_ios_avail) {
                    stop_reason = "ios_proc_avail_guard";
                    break;
                }
            }
#endif
            if (mapped_bytes + static_cast<uint64_t>(lay.total_bytes) > target_bytes) {
                stop_reason = "reached_target";
                break;
            }
            {
                std::string fit_err;
                const char* fit_reason = nullptr;
                if (!ExpertWorkerEngine::validate_mmap_buffer_fit(
                        eng.dev, eng.buft, eng.backend_name,
                        lay.total_bytes, lay.max_tensor_bytes, page_size, mapped_bytes,
                        fit_err, &fit_reason)) {
                    stop_reason = fit_reason ? fit_reason : "metal_headroom";
                    break;
                }
            }
            {
                std::error_code sp_ec;
                const std::filesystem::space_info sp = std::filesystem::space(ladder_dir, sp_ec);
                const uint64_t min_disk = static_cast<uint64_t>(lay.total_bytes) + 512ull * kMiB;
                if (!sp_ec && sp.available < min_disk) {
                    stop_reason = "disk_space_headroom";
                    break;
                }
            }

            LadderLayer layer;
            layer.backend = eng.backend;
            std::string err;
            const std::string fname = "ladder_L" + std::to_string(step) + ".slab";
            if (!layer.file.create_for_write(ladder_dir, fname, lay.total_bytes, err)) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u create_for_write: %s\n", step, err.c_str());
                return 1;
            }

            for (uint32_t e = 0u; e < n_exp; ++e) {
                const uint32_t pi = (e + step) & 1u;
                const size_t s_idx = static_cast<size_t>(e);
                if (!layer.file.write_at(lay.gate_off + s_idx * gate_bytes, proto_g[pi].data(), gate_bytes, err) ||
                    !layer.file.write_at(lay.up_off + s_idx * up_bytes, proto_u[pi].data(), up_bytes, err) ||
                    !layer.file.write_at(lay.down_off + s_idx * down_bytes, proto_d[pi].data(), down_bytes, err)) {
                    std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u write_at(E%u): %s\n", step, e, err.c_str());
                    return 1;
                }
            }

            if (!layer.file.finish_and_map_readonly(err)) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u finish_and_map_readonly: %s\n", step, err.c_str());
                return 1;
            }
            void* ptr = layer.file.mapped_ptr();
            if (!ptr || (reinterpret_cast<uintptr_t>(ptr) % page_size) != 0u) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u mapped pointer alignment check failed\n", step);
                return 1;
            }

            const size_t ctx_bytes = ggml_tensor_overhead() * 4u + 512u;
            ggml_init_params lp_ctx = { ctx_bytes, nullptr, /*no_alloc=*/true };
            layer.ctx = ggml_init(lp_ctx);
            if (!layer.ctx) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u ggml_init failed\n", step);
                return 1;
            }
            layer.gate_3d = ggml_new_tensor_3d(layer.ctx, qt, embd, ff, n_exp);
            layer.up_3d = ggml_new_tensor_3d(layer.ctx, qt, embd, ff, n_exp);
            layer.down_3d = ggml_new_tensor_3d(layer.ctx, qt, ff, embd, n_exp);
            ggml_set_name(layer.gate_3d, "ffn_gate_exps");
            ggml_set_name(layer.up_3d, "ffn_up_exps");
            ggml_set_name(layer.down_3d, "ffn_down_exps");

            {
                std::string fit_err;
                const char* fit_reason = nullptr;
                if (!ExpertWorkerEngine::validate_mmap_buffer_fit(
                        eng.dev, eng.buft, eng.backend_name,
                        lay.total_bytes, lay.max_tensor_bytes, page_size, mapped_bytes,
                        fit_err, &fit_reason)) {
                    stop_reason = fit_reason ? fit_reason : "metal_headroom";
                    break;
                }
            }

            layer.buf = ggml_backend_dev_buffer_from_host_ptr(eng.dev, ptr, lay.total_bytes, lay.max_tensor_bytes);
            if (!layer.buf) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u buffer_from_host_ptr returned null\n", step);
                return 1;
            }
            ggml_backend_buffer_set_usage(layer.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            uint8_t* base = static_cast<uint8_t*>(ptr);
            if (ggml_backend_tensor_alloc(layer.buf, layer.gate_3d, base + lay.gate_off) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(layer.buf, layer.up_3d, base + lay.up_off) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(layer.buf, layer.down_3d, base + lay.down_off) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u ggml_backend_tensor_alloc failed\n", step);
                return 1;
            }

            // Build & run a real ggml_mul_mat_id compute graph touching 2 experts in the new mapped layer.
            const uint32_t e0 = (step * 3u) % n_exp;
            const uint32_t e1 = (step * 7u + 1u) % n_exp;
            const int32_t ids_host[2] = { static_cast<int32_t>(e0), static_cast<int32_t>(e1) };
            const float pair_w[2] = { 0.6f, 0.4f };

            ggml_init_params gp = { graph_mem.size(), graph_mem.data(), /*no_alloc=*/true };
            ggml_context* gctx = ggml_init(gp);
            if (!gctx) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u graph ggml_init failed\n", step);
                return 1;
            }
            struct LocalGraphGuard {
                ggml_context* c;
                ~LocalGraphGuard() { if (c) ggml_free(c); }
            } gguard{ gctx };

            ggml_cgraph* gf = ggml_new_graph_custom(gctx, 32u, /*grads=*/false);
            ggml_tensor* x_t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, embd, 1, 2);
            ggml_set_input(x_t);
            ggml_tensor* ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 1, 2);
            ggml_set_input(ids_t);
            ggml_tensor* g_out = ggml_mul_mat_id(gctx, layer.gate_3d, x_t, ids_t);
            ggml_tensor* u_out = ggml_mul_mat_id(gctx, layer.up_3d, x_t, ids_t);
            ggml_tensor* act = ggml_swiglu_split(gctx, g_out, u_out);
            ggml_tensor* y_out = ggml_mul_mat_id(gctx, layer.down_3d, act, ids_t);
            ggml_set_output(y_out);
            ggml_build_forward_expand(gf, y_out);

            if (!ggml_gallocr_alloc_graph(eng.galloc, gf)) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u ggml_gallocr_alloc_graph failed\n", step);
                return 1;
            }

            std::vector<float> x_pair(2u * embd);
            std::memcpy(x_pair.data(), x_in_host.data(), static_cast<size_t>(embd) * sizeof(float));
            std::memcpy(x_pair.data() + embd, x_in_host.data(), static_cast<size_t>(embd) * sizeof(float));
            ggml_backend_tensor_set(x_t, x_pair.data(), 0u, x_pair.size() * sizeof(float));
            ggml_backend_tensor_set(ids_t, ids_host, 0u, sizeof(ids_host));

            const auto ct0 = std::chrono::steady_clock::now();
            const enum ggml_status cst = ggml_backend_graph_compute(eng.backend, gf);
            const double compute_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ct0).count();
            if (cst != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u graph compute failed (%d)\n",
                             step, static_cast<int>(cst));
                return 1;
            }

            std::vector<float> y_pair(2u * embd, 0.0f);
            ggml_backend_tensor_get(y_out, y_pair.data(), 0u, y_pair.size() * sizeof(float));

            std::vector<float> out_acc(embd, 0.0f);
            for (uint32_t d = 0u; d < embd; ++d) {
                out_acc[d] = pair_w[0] * y_pair[d] + pair_w[1] * y_pair[embd + d];
            }
            std::vector<float> ref_acc(embd, 0.0f);
            const uint32_t p0 = (e0 + step) & 1u;
            const uint32_t p1 = (e1 + step) & 1u;
            eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                                proto_gd[p0].data(), proto_ud[p0].data(), proto_dd[p0].data(),
                                x_in_host.data(), pair_w[0], ref_acc.data());
            eval_expert_ref_row(ACRD_EXPERT_ACT_SWIGLU, embd, ff,
                                proto_gd[p1].data(), proto_ud[p1].data(), proto_dd[p1].data(),
                                x_in_host.data(), pair_w[1], ref_acc.data());

            double dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t d = 0u; d < embd; ++d) {
                dot += static_cast<double>(out_acc[d]) * static_cast<double>(ref_acc[d]);
                na += static_cast<double>(out_acc[d]) * static_cast<double>(out_acc[d]);
                nb += static_cast<double>(ref_acc[d]) * static_cast<double>(ref_acc[d]);
            }
            const double cos_sim = compute_cosine_similarity(dot, na, nb);
            if (cos_sim < 0.999) {
                std::fprintf(stderr, "MMAP-LADDER FAIL: step=%u cos=%.6f < 0.999\n", step, cos_sim);
                return 1;
            }

            guard.layers.push_back(std::move(layer));
            mapped_bytes += static_cast<uint64_t>(lay.total_bytes);
            steps_completed = step;

            size_t dev_free = 0u, dev_total = 0u;
            if (eng.dev != nullptr) {
                ggml_backend_dev_memory(eng.dev, &dev_free, &dev_total);
            }
            const uint64_t rss_or_fp = query_process_rss_bytes();
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
            const uint64_t proc_avail = static_cast<uint64_t>(os_proc_available_memory());
            std::fprintf(
                stderr,
                "[MMAP-LADDER] step=%u layers=%u mapped=%.2f GiB phys_footprint=%.1f MiB "
                "proc_avail=%.1f MiB metal_free=%.1f MiB metal_total=%.1f MiB compute=%.3f ms cos=%.6f\n",
                step,
                step,
                static_cast<double>(mapped_bytes) / static_cast<double>(kGiB),
                static_cast<double>(rss_or_fp) / static_cast<double>(kMiB),
                static_cast<double>(proc_avail) / static_cast<double>(kMiB),
                static_cast<double>(dev_free) / static_cast<double>(kMiB),
                static_cast<double>(dev_total) / static_cast<double>(kMiB),
                compute_ms,
                cos_sim);
#else
            const uint64_t proc_avail = query_available_system_ram_bytes();
            std::fprintf(
                stderr,
                "[MMAP-LADDER] step=%u layers=%u mapped=%.2f GiB rss=%.1f MiB "
                "proc_avail=%.1f MiB metal_free=%.1f MiB metal_total=%.1f MiB compute=%.3f ms cos=%.6f\n",
                step,
                step,
                static_cast<double>(mapped_bytes) / static_cast<double>(kGiB),
                static_cast<double>(rss_or_fp) / static_cast<double>(kMiB),
                static_cast<double>(proc_avail) / static_cast<double>(kMiB),
                static_cast<double>(dev_free) / static_cast<double>(kMiB),
                static_cast<double>(dev_total) / static_cast<double>(kMiB),
                compute_ms,
                cos_sim);
#endif
            std::fflush(stderr);
        }
    }

    // Verify RAII guard cleanly unmapped and deleted all temporary ladder files.
    std::error_code chk_ec;
    if (std::filesystem::exists(ladder_dir, chk_ec)) {
        std::fprintf(stderr, "MMAP-LADDER FAIL: temporary ladder directory was not cleaned up\n");
        return 1;
    }

    std::fprintf(
        stderr,
        "[MMAP-LADDER] PASS steps=%u max_mapped=%.2f GiB stop_reason=%s (0 temp files remaining)\n",
        steps_completed,
        static_cast<double>(mapped_bytes) / static_cast<double>(kGiB),
        stop_reason.c_str());
    std::fflush(stderr);
    return (steps_completed > 0u || stop_reason == "cancelled") ? 0 : 1;
}

bool parse_ggml_quant_type_name(const std::string& raw, ggml_type& out_type) noexcept {
    const std::string needle = to_lower_copy(trim_copy(raw));
    for (int ti = 0; ti < static_cast<int>(GGML_TYPE_COUNT); ++ti) {
        const auto t = static_cast<ggml_type>(ti);
        const char* name = ggml_type_name(t);
        if (!name || !*name) continue;
        if (to_lower_copy(name) == needle) {
            out_type = t;
            return true;
        }
    }
    return false;
}

double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    const double idx_d = p * static_cast<double>(sorted.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx_d));
    const size_t hi = std::min(sorted.size() - 1u, lo + 1u);
    const double frac = idx_d - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

int run_selftest_perf(const ExpertWorkerCli& cli) {
    const auto wall_t0 = std::chrono::steady_clock::now();

    ExpertWorkerEngine eng;
    eng.init(cli);

    ggml_type qt = GGML_TYPE_Q4_K;
    if (!parse_ggml_quant_type_name(cli.perf_quant, qt)) {
        std::fprintf(stderr, "SELFTEST-PERF FAIL: unknown --quant '%s'\n", cli.perf_quant.c_str());
        return 1;
    }
    if (static_cast<size_t>(qt) >= eng.supported_format_mask.size() || !eng.supported_format_mask[static_cast<size_t>(qt)]) {
        std::fprintf(stderr, "SELFTEST-PERF FAIL: quant '%s' is not supported by backend '%s'\n",
                     ggml_type_name(qt), eng.backend_name.c_str());
        return 1;
    }

    const uint32_t embd = cli.perf_embd;
    const uint32_t ff = cli.perf_ff;
    const uint32_t n_exp = cli.perf_experts;
    const uint32_t n_lay = cli.perf_layers;
    const uint32_t active_k = std::min<uint32_t>(cli.perf_active_k, n_exp);
    const uint32_t iters = cli.perf_iters;

    const int64_t blck = ggml_blck_size(qt);
    if (blck <= 0 || (static_cast<int64_t>(embd) % blck) != 0 || (static_cast<int64_t>(ff) % blck) != 0) {
        std::fprintf(stderr, "SELFTEST-PERF FAIL: embd=%u / ff=%u not aligned to %s block size %lld\n",
                     embd, ff, ggml_type_name(qt), static_cast<long long>(blck));
        return 1;
    }

    std::vector<acrd_expert_layer_spec_t> specs(n_lay);
    for (uint32_t l = 0; l < n_lay; ++l) {
        specs[l].gate_format_id = static_cast<uint32_t>(qt);
        specs[l].up_format_id = static_cast<uint32_t>(qt);
        specs[l].down_format_id = static_cast<uint32_t>(qt);
        specs[l].flags = ACRD_EXPERT_ACT_SWIGLU;
    }

    std::vector<acrd_expert_id_pair_t> assigns;
    assigns.reserve(static_cast<size_t>(n_lay) * static_cast<size_t>(n_exp));
    for (uint32_t l = 0; l < n_lay; ++l) {
        for (uint32_t e = 0; e < n_exp; ++e) {
            assigns.push_back({ static_cast<uint16_t>(l), static_cast<uint16_t>(e) });
        }
    }

    uint32_t total_assigned = 0u;
    uint64_t alloc_bytes = 0ull;
    uint32_t reused_cnt = 0u;
    const uint64_t epoch = 1ull;
    const int32_t assign_rc = eng.handle_assign(
        epoch, n_lay, n_exp, embd, ff, ACRD_ASSIGN_FLAG_RESET, nullptr,
        specs.data(), specs.size(), assigns.data(), assigns.size(),
        &total_assigned, &alloc_bytes, &reused_cnt, nullptr, 0u);
    if (assign_rc != kAcrdOk) {
        std::fprintf(stderr, "SELFTEST-PERF FAIL: handle_assign returned %d\n", assign_rc);
        return 1;
    }

    // Build 2 compact quantized prototype experts and load all layers rapidly.
    std::vector<uint8_t> proto_g[2], proto_u[2], proto_d[2];
    std::vector<float> proto_gd[2], proto_ud[2], proto_dd[2];
    {
        std::vector<float> gf(static_cast<size_t>(embd) * ff);
        std::vector<float> uf(static_cast<size_t>(embd) * ff);
        std::vector<float> df(static_cast<size_t>(ff) * embd);
        for (uint32_t pi = 0; pi < 2u; ++pi) {
            fill_deterministic_f32(gf, 21000u + pi * 17u, 0.08f);
            fill_deterministic_f32(uf, 22000u + pi * 19u, 0.08f);
            fill_deterministic_f32(df, 23000u + pi * 23u, 0.08f);
            quantize_and_dequantize_rows(qt, gf, embd, ff, proto_g[pi], proto_gd[pi]);
            quantize_and_dequantize_rows(qt, uf, embd, ff, proto_u[pi], proto_ud[pi]);
            quantize_and_dequantize_rows(qt, df, ff, embd, proto_d[pi], proto_dd[pi]);
        }
    }

    std::vector<acrd_expert_load_item_t> load_items;
    load_items.reserve(n_exp);
    uint32_t total_loaded = 0u;
    uint64_t loaded_bytes = 0ull;
    for (uint32_t l = 0; l < n_lay; ++l) {
        load_items.clear();
        for (uint32_t e = 0; e < n_exp; ++e) {
            const uint32_t pi = (l + e) & 1u;
            acrd_expert_load_item_t it{};
            it.layer_id = static_cast<uint16_t>(l);
            it.expert_id = static_cast<uint16_t>(e);
            it.gate_ptr = proto_g[pi].data();
            it.gate_len = static_cast<uint32_t>(proto_g[pi].size());
            it.up_ptr = proto_u[pi].data();
            it.up_len = static_cast<uint32_t>(proto_u[pi].size());
            it.down_ptr = proto_d[pi].data();
            it.down_len = static_cast<uint32_t>(proto_d[pi].size());
            it.extra_ptr = nullptr;
            it.extra_len = 0u;
            load_items.push_back(it);
        }
        const uint32_t lflags = (l + 1u == n_lay) ? ACRD_EXPERT_LOAD_FLAG_FINAL : 0u;
        const int32_t load_rc = eng.handle_load(
            epoch, lflags, load_items.data(), load_items.size(), &total_loaded, &loaded_bytes);
        if (load_rc != kAcrdOk) {
            std::fprintf(stderr, "SELFTEST-PERF FAIL: handle_load(L%u) returned %d\n", l, load_rc);
            return 1;
        }
    }

    const uint64_t weight_bytes_per_expert = eng.layer_cfgs[0].payload_bytes_per_expert();
    std::fprintf(
        stderr,
        "[SELFTEST-PERF] backend=%s device=\"%s\" threads=%d quant=%s geom=%ux%ux%u layers=%u "
        "expert_bytes=%llu (%.2f MiB) slab_total=%.1f MiB mmap_slabs=%s no_residency=%s\n",
        eng.backend_name.c_str(),
        eng.device_desc.c_str(),
        eng.cpu_threads,
        ggml_type_name(qt),
        embd, ff, n_exp, n_lay,
        static_cast<unsigned long long>(weight_bytes_per_expert),
        static_cast<double>(weight_bytes_per_expert) / static_cast<double>(kMiB),
        static_cast<double>(alloc_bytes) / static_cast<double>(kMiB),
        eng.use_mmap_slabs ? "on" : "off",
        eng.no_residency_status.c_str());

    auto run_case = [&](const char* label, uint16_t n_tok, uint32_t k_per_tok, uint32_t n_iters) -> bool {
        const uint32_t k_eff = std::min<uint32_t>(k_per_tok, n_exp);
        const uint32_t n_pairs_u32 = static_cast<uint32_t>(n_tok) * k_eff;
        if (n_pairs_u32 == 0u || n_pairs_u32 > kMaxEvalPairs) {
            std::fprintf(stderr, "SELFTEST-PERF FAIL: invalid case %s (T=%u, P=%u)\n",
                         label, static_cast<unsigned>(n_tok), n_pairs_u32);
            return false;
        }
        const uint16_t n_pairs = static_cast<uint16_t>(n_pairs_u32);

        std::vector<acrd_expert_eval_pair_t> pairs;
        pairs.reserve(n_pairs);
        std::vector<float> weights;
        weights.reserve(n_pairs);
        std::vector<uint8_t> seen_exp(n_exp, 0u);
        uint32_t unique_exp = 0u;
        for (uint16_t t = 0; t < n_tok; ++t) {
            float wsum = 0.0f;
            for (uint32_t j = 0; j < k_eff; ++j) {
                const uint16_t eid = static_cast<uint16_t>((static_cast<uint32_t>(t) * 7u + j * 5u + 3u) % n_exp);
                pairs.push_back({ t, eid });
                const float w = 1.0f / static_cast<float>(j + 1u);
                weights.push_back(w);
                wsum += w;
                if (!seen_exp[eid]) {
                    seen_exp[eid] = 1u;
                    ++unique_exp;
                }
            }
            for (uint32_t j = 0; j < k_eff; ++j) {
                weights[static_cast<size_t>(t) * k_eff + j] /= wsum;
            }
        }

        std::vector<float> x_in(static_cast<size_t>(n_tok) * embd);
        fill_deterministic_f32(x_in, 31000u + n_pairs, 0.5f);
        std::vector<float> out(static_cast<size_t>(n_tok) * embd, 0.0f);

        // Warmup 1 full pass over all layer slabs.
        for (uint32_t l = 0; l < n_lay; ++l) {
            const int32_t rc = eng.handle_eval(
                epoch, l, embd, n_tok, n_pairs, pairs.data(), weights.data(),
                x_in.data(), out.data(), nullptr, nullptr);
            if (rc != kAcrdOk) {
                std::fprintf(stderr, "SELFTEST-PERF FAIL: warmup %s L%u returned %d\n", label, l, rc);
                return false;
            }
        }
        double abs_sum = 0.0;
        for (float v : out) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "SELFTEST-PERF FAIL: non-finite output in %s\n", label);
                return false;
            }
            abs_sum += std::fabs(static_cast<double>(v));
        }
        if (abs_sum <= 0.0) {
            std::fprintf(stderr, "SELFTEST-PERF FAIL: all-zero output in %s\n", label);
            return false;
        }

        std::vector<double> s_build, s_pack, s_comp, s_async, s_sync, s_get, s_red, s_tot;
        s_build.reserve(n_iters);
        s_pack.reserve(n_iters);
        s_comp.reserve(n_iters);
        s_async.reserve(n_iters);
        s_sync.reserve(n_iters);
        s_get.reserve(n_iters);
        s_red.reserve(n_iters);
        s_tot.reserve(n_iters);

        for (uint32_t it = 0; it < n_iters; ++it) {
            const uint32_t l = it % n_lay;
            EvalTimingUs tm{};
            const int32_t rc = eng.handle_eval(
                epoch, l, embd, n_tok, n_pairs, pairs.data(), weights.data(),
                x_in.data(), out.data(), nullptr, &tm);
            if (rc != kAcrdOk) {
                std::fprintf(stderr, "SELFTEST-PERF FAIL: iter %u %s L%u returned %d\n", it, label, l, rc);
                return false;
            }
            s_build.push_back(tm.t_graph_build_us);
            s_pack.push_back(tm.t_pack_set_us);
            s_comp.push_back(tm.t_graph_compute_us);
            s_async.push_back(tm.t_compute_async_us);
            s_sync.push_back(tm.t_compute_sync_us);
            s_get.push_back(tm.t_get_tensor_us);
            s_red.push_back(tm.t_reduce_us);
            s_tot.push_back(tm.t_total_us);
        }

        std::sort(s_build.begin(), s_build.end());
        std::sort(s_pack.begin(), s_pack.end());
        std::sort(s_comp.begin(), s_comp.end());
        std::sort(s_async.begin(), s_async.end());
        std::sort(s_sync.begin(), s_sync.end());
        std::sort(s_get.begin(), s_get.end());
        std::sort(s_red.begin(), s_red.end());
        std::sort(s_tot.begin(), s_tot.end());

        const double p50_build = percentile_sorted(s_build, 0.50);
        const double p95_build = percentile_sorted(s_build, 0.95);
        const double p50_pack = percentile_sorted(s_pack, 0.50);
        const double p95_pack = percentile_sorted(s_pack, 0.95);
        const double p50_comp = percentile_sorted(s_comp, 0.50);
        const double p95_comp = percentile_sorted(s_comp, 0.95);
        const double p50_async = percentile_sorted(s_async, 0.50);
        const double p50_sync = percentile_sorted(s_sync, 0.50);
        const double p50_get = percentile_sorted(s_get, 0.50);
        const double p95_get = percentile_sorted(s_get, 0.95);
        const double p50_red = percentile_sorted(s_red, 0.50);
        const double p95_red = percentile_sorted(s_red, 0.95);
        const double p50_tot = percentile_sorted(s_tot, 0.50);
        const double p95_tot = percentile_sorted(s_tot, 0.95);

        const double active_w_bytes = static_cast<double>(unique_exp) * static_cast<double>(weight_bytes_per_expert);
        const double bw_tot_gbs = (p50_tot > 0.0) ? (active_w_bytes / (p50_tot * 1000.0)) : 0.0;
        const double bw_comp_gbs = (p50_comp > 0.0) ? (active_w_bytes / (p50_comp * 1000.0)) : 0.0;

        std::fprintf(
            stderr,
            "[SELFTEST-PERF] %-18s T=%3u P=%4u uniqE=%2u it=%2u | "
            "total=%.1f/%.1f us | build=%.1f/%.1f pack=%.1f/%.1f comp=%.1f/%.1f (async=%.1f sync=%.1f) "
            "get=%.1f/%.1f red=%.1f/%.1f | eff_bw=%.2f GB/s (comp_bw=%.2f GB/s)\n",
            label,
            static_cast<unsigned>(n_tok),
            static_cast<unsigned>(n_pairs),
            unique_exp,
            n_iters,
            p50_tot, p95_tot,
            p50_build, p95_build,
            p50_pack, p95_pack,
            p50_comp, p95_comp, p50_async, p50_sync,
            p50_get, p95_get,
            p50_red, p95_red,
            bw_tot_gbs, bw_comp_gbs);
        std::fflush(stderr);
        return true;
    };

    const std::string dec_label = "decode-1T-k" + std::to_string(active_k);
    if (!run_case(dec_label.c_str(), 1u, active_k, iters)) return 1;
    if (active_k != 8u && n_exp >= 8u) {
        if (!run_case("decode-1T-k8", 1u, 8u, iters)) return 1;
    }
    const uint32_t pf512_iters = std::max<uint32_t>(4u, std::min<uint32_t>(iters, 8u));
    const uint32_t pf1536_iters = std::max<uint32_t>(4u, std::min<uint32_t>(iters, 6u));
    if (!run_case("prefill-T128-P512", 128u, 4u, pf512_iters)) return 1;
    if (n_exp >= 8u) {
        if (!run_case("prefill-T192-P1536", 192u, 8u, pf1536_iters)) return 1;
    } else {
        if (!run_case("prefill-T384-P1536", 384u, 4u, pf1536_iters)) return 1;
    }

    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
    std::fprintf(stderr, "[SELFTEST-PERF] PASS wall=%.2fs\n", wall_s);
    std::fflush(stderr);
    return 0;
}

}  // namespace

bool is_expert_worker_argv(int argc, const char* const* argv) noexcept {
    if (argc < 2 || argv == nullptr) return false;
    for (int i = 1; i < argc; ++i) {
        if (!argv[i]) continue;
        if (std::strcmp(argv[i], "--") == 0) break;
        if (std::strcmp(argv[i], "--accord-expert-worker") == 0 ||
            std::strcmp(argv[i], "accord-expert-worker") == 0) {
            return true;
        }
    }
    return false;
}

void note_ggml_backends_initialized() noexcept {
    g_ggml_backends_initialized.store(true, std::memory_order_release);
}

bool are_ggml_backends_initialized() noexcept {
    return g_ggml_backends_initialized.load(std::memory_order_acquire);
}

int run(
    int argc,
    const char* const* argv,
    const char* edge_secret_hex,
    const volatile uint8_t* stop_flag,
    char* err_buf,
    size_t err_cap) {
    try {
        if (err_buf && err_cap > 0) err_buf[0] = '\0';

        const ExpertWorkerCli cli = parse_cli(argc, argv);
        if (cli.show_help) {
            print_expert_usage();
            return 0;
        }
        if (cli.selftest_mmap_ladder) {
            const volatile uint8_t* ladder_stop = stop_flag;
#if !defined(LLAMA_ACCORD_STATIC_LIB)
            if (ladder_stop == nullptr) {
                g_signal_stop = 0;
                std::signal(SIGINT, expert_signal_handler);
                std::signal(SIGTERM, expert_signal_handler);
                ladder_stop = &g_signal_stop;
            }
#endif
            return run_selftest_mmap_ladder(cli, ladder_stop);
        }
        if (cli.selftest_perf) {
            return run_selftest_perf(cli);
        }
        if (cli.selftest) {
            return run_selftest(cli);
        }

        ScopedZeroizeBytes32 wired_secret;
        if (edge_secret_hex != nullptr && *edge_secret_hex != '\0') {
            if (!parse_hex32_strict(edge_secret_hex, wired_secret.bytes)) {
                throw std::runtime_error("invalid edge_secret_hex (expected strictly 64 hex chars, no 'raw:' prefix)");
            }
            wired_secret.has_value = true;
        }

        ExpertWorkerEngine engine;
        engine.init(cli);

        ListeningNotify notify;
        acrd_server_config_t srv_cfg{};
        acrd_server_config_stamp_abi(&srv_cfg);
        srv_cfg.listen_addr = cli.listen_addr.c_str();
        srv_cfg.peer_id = cli.worker_id.c_str();
        srv_cfg.allowed_initiator_id =
            cli.allowed_initiator_id.empty() ? nullptr : cli.allowed_initiator_id.c_str();
        srv_cfg.secret = wired_secret.has_value ? wired_secret.bytes : nullptr;
        srv_cfg.secret_len = wired_secret.has_value ? sizeof(wired_secret.bytes) : 0u;
        srv_cfg.secret_file_path =
            (!wired_secret.has_value && !cli.secret_file.empty()) ? cli.secret_file.c_str() : nullptr;
        srv_cfg.io_timeout_secs = cli.io_timeout_secs;
        srv_cfg.reserved0 = 0u;
        srv_cfg.on_listening = cb_on_listening_log;
        srv_cfg.on_listening_ctx = &notify;

        acrd_expert_server_callbacks_t cbs{};
        acrd_expert_server_callbacks_stamp_abi(&cbs);
        cbs.user_data = &engine;
        cbs.on_hello = cb_on_hello;
        cbs.on_assign = cb_on_assign;
        cbs.on_load = cb_on_load;
        cbs.on_eval = cb_on_eval;

        const volatile uint8_t* effective_stop = stop_flag;
#if !defined(LLAMA_ACCORD_STATIC_LIB)
        if (effective_stop == nullptr) {
            g_signal_stop = 0;
            std::signal(SIGINT, expert_signal_handler);
            std::signal(SIGTERM, expert_signal_handler);
            effective_stop = &g_signal_stop;
        }
#endif

        std::fprintf(
            stderr,
            "accord-expert-worker: backend=%s device=\"%s\" threads=%d budget=%.2f GiB "
            "formats=%zu listen=%s peer_id=%s io_timeout=%us mmap_slabs=%s no_residency=%s\n",
            engine.backend_name.c_str(),
            engine.device_desc.c_str(),
            engine.cpu_threads,
            static_cast<double>(engine.max_ram_bytes) / static_cast<double>(kGiB),
            engine.supported_formats.size(),
            cli.listen_addr.c_str(),
            cli.worker_id.c_str(),
            cli.io_timeout_secs,
            engine.use_mmap_slabs ? "on" : "off",
            engine.no_residency_status.c_str());
        if (engine.backend_name == "hexagon" || engine.sessions.size() > 1u) {
            std::fprintf(
                stderr,
                "accord-expert-worker: hexagon_sessions=%zu devices=%s\n",
                engine.sessions.size(),
                engine.format_session_devices_csv().c_str());
        }
        if (engine.use_mmap_slabs) {
            std::fprintf(
                stderr,
                "accord-expert-worker: mmap_slab_dir=\"%s\" page_size=%zu B\n",
                engine.mmap_slab_dir.string().c_str(),
                MmapLayerSlabFile::query_os_page_size());
        }
        if (engine.disk_cache.enabled()) {
            if (engine.disk_cache.max_bytes() > 0ull) {
                std::fprintf(
                    stderr,
                    "accord-expert-worker: cache_dir=\"%s\" cache_max=%.2f GiB cached=%.2f GiB\n",
                    cli.cache_dir.c_str(),
                    static_cast<double>(engine.disk_cache.max_bytes()) / static_cast<double>(kGiB),
                    static_cast<double>(engine.disk_cache.tracked_bytes()) / static_cast<double>(kGiB));
            } else {
                std::fprintf(
                    stderr,
                    "accord-expert-worker: cache_dir=\"%s\" cache_max=unlimited cached=%.2f GiB\n",
                    cli.cache_dir.c_str(),
                    static_cast<double>(engine.disk_cache.tracked_bytes()) / static_cast<double>(kGiB));
            }
        }
        std::fflush(stderr);

        const int32_t rc = acrd_serve_expert_tcp(&srv_cfg, &cbs, effective_stop);
        if (rc != 0) {
            const std::string msg = "acrd_serve_expert_tcp exited with code " + std::to_string(rc);
            write_err(err_buf, err_cap, msg);
            std::fprintf(stderr, "accord-expert-worker error: %s\n", msg.c_str());
            std::fflush(stderr);
        }
        return static_cast<int>(rc);
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        std::fprintf(stderr, "accord-expert-worker error: %s\n", e.what());
        std::fflush(stderr);
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in accord-expert-worker");
        std::fprintf(stderr, "accord-expert-worker error: unknown C++ exception\n");
        std::fflush(stderr);
        return 1;
    }
}

}  // namespace accord_expert_worker
