// tools/accord-worker/acrd_worker.cpp
//
// Accord ACRD 0.6.0 stage worker plugin wrapping upstream llama.cpp (MIT License).
//
// Exposes:
//   --accord-capabilities   JSON capability manifest (protocol: "acrd-0.6", zero GPU init)
//   --accord-probe          JSON hardware probe (schema_version: 1)
//   accord-worker ...       Authenticated ACRD 0.6.0 TCP stage worker via `accord-wire-c`

#include "accord_wire.h"
#include "acrd_drafter.hpp"
#include "acrd_expert_worker.hpp"
#if defined(LLAMA_ACCORD_STATIC_LIB)
#include "acrd_worker_ios.h"
#endif
#include "acrd_wrapper.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#if defined(LLAMA_ACCORD_HAS_CUDA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#if defined(__ANDROID__) && defined(LLAMA_ACCORD_HAS_OPENCL)
#include <filesystem>
#endif
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <intrin.h>
#include <windows.h>
#else
#include <unistd.h>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
#include <mach/mach.h>
#include <os/proc.h>
#include <sys/sysctl.h>
#endif
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#endif

namespace {

constexpr uint32_t kNoPendingToken = 0xFFFF'FFFFu;

// ---------------------------------------------------------------------------
// RAII deleters for llama.cpp C handles
// ---------------------------------------------------------------------------

struct LlamaModelDeleter {
    void operator()(llama_model* m) const noexcept {
        if (m) llama_model_free(m);
    }
};
using LlamaModelPtr = std::unique_ptr<llama_model, LlamaModelDeleter>;

struct LlamaContextDeleter {
    void operator()(llama_context* c) const noexcept {
        if (c) llama_free(c);
    }
};
using LlamaContextPtr = std::unique_ptr<llama_context, LlamaContextDeleter>;

struct LlamaBatchExtDeleter {
    void operator()(llama_batch_ext* b) const noexcept {
        if (b) llama_batch_ext_free(b);
    }
};
using LlamaBatchExtPtr = std::unique_ptr<llama_batch_ext, LlamaBatchExtDeleter>;

struct LlamaSamplerDeleter {
    void operator()(llama_sampler* s) const noexcept {
        if (s) llama_sampler_free(s);
    }
};
using LlamaSamplerPtr = std::unique_ptr<llama_sampler, LlamaSamplerDeleter>;

#if defined(LLAMA_ACCORD_STATIC_LIB)
void ensure_llama_backend_init_once() {
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        llama_backend_init();
        accord_expert_worker::note_ggml_backends_initialized();
    });
}

struct BackendGuard {
    BackendGuard() { ensure_llama_backend_init_once(); }
    ~BackendGuard() = default;
    BackendGuard(const BackendGuard&) = delete;
    BackendGuard& operator=(const BackendGuard&) = delete;
};
#else
struct BackendGuard {
    BackendGuard() {
        llama_backend_init();
        accord_expert_worker::note_ggml_backends_initialized();
    }
    ~BackendGuard() { llama_backend_free(); }
    BackendGuard(const BackendGuard&) = delete;
    BackendGuard& operator=(const BackendGuard&) = delete;
};
#endif

void silent_log_cb(enum ggml_log_level, const char*, void*) {}

void quiet_llama_log_cb(enum ggml_log_level level, const char* text, void*) {
    if ((level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) && text != nullptr) {
        std::fputs(text, stderr);
    }
}

// ---------------------------------------------------------------------------
// Minimal JSON / hex / string helpers
// ---------------------------------------------------------------------------

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b";  break;
        case '\f': out += "\\f";  break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

std::string to_lower(std::string s) {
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

void secure_zero_string(std::string& s) noexcept {
    if (s.empty()) return;
    volatile unsigned char* p = reinterpret_cast<volatile unsigned char*>(&s[0]);
    for (size_t i = 0; i < s.size(); ++i) {
        p[i] = 0;
    }
    s.clear();
}

struct ScopedZeroizeString {
    std::string value;
    ~ScopedZeroizeString() { secure_zero_string(value); }
    ScopedZeroizeString() = default;
    ScopedZeroizeString(const ScopedZeroizeString&) = delete;
    ScopedZeroizeString& operator=(const ScopedZeroizeString&) = delete;
};

void write_err(char* err_buf, size_t err_cap, const std::string& msg) {
    if (!err_buf || err_cap == 0) return;
    const size_t n = std::min(msg.size(), err_cap - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

bool parse_hex32(const std::string& hex, uint8_t out[32]) {
    if (hex.size() != 64) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nib(hex[2 * i]);
        const int lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

uint8_t parse_role(const std::string& s) {
    const std::string l = to_lower(s);
    if (l == "head") return ACRD_ROLE_HEAD;
    if (l == "stage") return ACRD_ROLE_STAGE;
    if (l == "tail") return ACRD_ROLE_TAIL;
    throw std::runtime_error("invalid --role: " + s);
}

uint8_t parse_wire_quant(const std::string& s) {
    const std::string l = to_lower(s);
    if (l == "f32" || l == "fp32") return ACRD_DTYPE_F32;
    if (l == "bf16") return ACRD_DTYPE_BF16;
    if (l == "f16" || l == "fp16") return ACRD_DTYPE_F16;
    if (l == "q8_0" || l == "q8") return ACRD_DTYPE_Q8_0;
    throw std::runtime_error("invalid --wire-quant: " + s);
}

ggml_type parse_kv_type(const std::string& raw) {
    const std::string l = to_lower(raw);
    if (l.empty() || l == "auto" || l == "f16" || l == "fp16") return GGML_TYPE_F16;
    if (l == "bf16") return GGML_TYPE_BF16;
    if (l == "q8_0" || l == "q8") return GGML_TYPE_Q8_0;
    if (l == "q4_0" || l == "q4") return GGML_TYPE_Q4_0;
    if (l == "f32" || l == "fp32") return GGML_TYPE_F32;
    throw std::runtime_error(
        "unsupported --kv format '" + raw +
        "' for accord-engine-llamacpp (supported: auto, f16, fp16, bf16, q8, q8_0, q4, q4_0, f32, fp32)");
}

std::string normalize_backend_name(const std::string& raw) {
    const std::string l = to_lower(raw);
    if (l.empty() || l == "auto") return "auto";
    if (l == "cpu") return "cpu";
    if (l == "cuda") return "cuda";
    if (l == "vulkan" || l == "vk") return "vulkan";
    if (l == "metal") return "metal";
    if (l == "hip" || l == "rocm") return "hip";
    if (l == "opencl" || l == "cl") return "opencl";
    if (l == "hexagon" || l == "htp") return "hexagon";
    if (l == "sycl") return "sycl";
    throw std::runtime_error(
        "unsupported --backend '" + raw +
        "' for accord-engine-llamacpp (supported: auto, cuda, vulkan, metal, hip, opencl, hexagon, cpu)");
}

std::string reg_name_to_accord_backend(const char* reg_name) {
    if (!reg_name) return "gpu";
    const std::string l = to_lower(reg_name);
    if (l.find("cuda") != std::string::npos) return "cuda";
    if (l.find("vulkan") != std::string::npos) return "vulkan";
    if (l.find("metal") != std::string::npos || l == "mtl" || l.rfind("mtl", 0) == 0) return "metal";
    if (l.find("rocm") != std::string::npos || l.find("hip") != std::string::npos) return "hip";
    if (l.find("opencl") != std::string::npos) return "opencl";
    if (l == "htp" || l.find("hexagon") != std::string::npos) return "hexagon";
    if (l.find("sycl") != std::string::npos) return "sycl";
    if (l.find("cpu") != std::string::npos) return "cpu";
    return l;
}

void ensure_opencl_cache_dir_env() {
#if defined(__ANDROID__) && defined(LLAMA_ACCORD_HAS_OPENCL)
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
#endif
}

void ensure_hexagon_hostbuf_default_env() noexcept {
    // Upstream llama.cpp #33277 (IOVA exhaustion on Hexagon v73 when token_embd /
    // per_layer_token_embd / output_reserve allocate into HTP0-HOST rpcmem) and #32994
    // (Qwen3.5/Qwen4 Q/K RMS_NORM corruption with HOSTBUF=1): default GGML_HEXAGON_HOSTBUF=0
    // before backend loading while respecting any explicit non-empty user setting.
    const char* cur = std::getenv("GGML_HEXAGON_HOSTBUF");
    if (cur == nullptr || cur[0] == '\0') {
#ifdef _WIN32
        (void) _putenv_s("GGML_HEXAGON_HOSTBUF", "0");
#else
        (void) setenv("GGML_HEXAGON_HOSTBUF", "0", 1);
#endif
    }
}

// ---------------------------------------------------------------------------
// --accord-capabilities (zero GPU init, < 2s)
// ---------------------------------------------------------------------------

std::string build_capabilities_json() {
    std::vector<const char*> backends;
    std::vector<const char*> multi_device_backends;
#if defined(LLAMA_ACCORD_HAS_CUDA)
    backends.push_back("cuda");
    multi_device_backends.push_back("cuda");
#endif
#if defined(LLAMA_ACCORD_HAS_VULKAN)
    backends.push_back("vulkan");
    multi_device_backends.push_back("vulkan");
#endif
#if defined(LLAMA_ACCORD_HAS_METAL)
    backends.push_back("metal");
#endif
#if defined(LLAMA_ACCORD_HAS_HIP)
    backends.push_back("hip");
    multi_device_backends.push_back("hip");
#endif
#if defined(LLAMA_ACCORD_HAS_OPENCL)
    backends.push_back("opencl");
#endif
#if defined(LLAMA_ACCORD_HAS_HEXAGON) || defined(GGML_USE_HEXAGON)
    backends.push_back("hexagon");
#endif
    backends.push_back("cpu");

    return accord_llama_wrapper::build_capabilities_json_with_backends(
        backends, multi_device_backends);
}

#if !defined(LLAMA_ACCORD_STATIC_LIB)
int print_capabilities() {
    const std::string json = build_capabilities_json();
    std::fwrite(json.data(), 1, json.size(), stdout);
    std::fflush(stdout);
    return 0;
}
#endif

// ---------------------------------------------------------------------------
// --accord-probe (schema_version: 1, backend-neutral via ggml_backend_dev_*)
// ---------------------------------------------------------------------------

struct CpuProbe {
    std::string vendor = "unknown";
    std::string gen_id = "cpu_generic";
    std::string brand;
    size_t logical_cores = 1;
    bool has_avx2 = false;
    bool has_avx512 = false;
    bool has_sha_ni = false;
    uint64_t page_bytes = 4096;
};

CpuProbe probe_cpu() {
    CpuProbe c;
    const unsigned hc = std::thread::hardware_concurrency();
    c.logical_cores = hc ? static_cast<size_t>(hc) : 1;

#ifdef _WIN32
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    c.page_bytes = si.dwPageSize ? static_cast<uint64_t>(si.dwPageSize) : 4096;
#if defined(_M_X64) || defined(_M_IX86)
    int regs[4] = {};
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    char vend[13] = {};
    std::memcpy(vend + 0, &regs[1], 4);
    std::memcpy(vend + 4, &regs[3], 4);
    std::memcpy(vend + 8, &regs[2], 4);
    const std::string vs(vend);
    if (vs == "GenuineIntel") {
        c.vendor = "intel";
        c.gen_id = "intel_default";
    } else if (vs == "AuthenticAMD") {
        c.vendor = "amd";
        c.gen_id = "amd_default";
    }
    if (max_leaf >= 7) {
        int r7[4] = {};
        __cpuidex(r7, 7, 0);
        c.has_avx2 = (r7[1] & (1 << 5)) != 0;
        c.has_avx512 = (r7[1] & (1 << 16)) != 0;
        c.has_sha_ni = (r7[1] & (1 << 29)) != 0;
    }
    int ext[4] = {};
    __cpuid(ext, static_cast<int>(0x80000000u));
    if (static_cast<unsigned>(ext[0]) >= 0x80000004u) {
        char brand[49] = {};
        for (int i = 0; i < 3; ++i) {
            int b[4] = {};
            __cpuid(b, static_cast<int>(0x80000002u + static_cast<unsigned>(i)));
            std::memcpy(brand + i * 16, b, 16);
        }
        c.brand = trim_copy(brand);
    }
#elif defined(_M_ARM64)
    c.vendor = "arm";
    c.gen_id = "arm_default";
#endif
#else
    const long ps = sysconf(_SC_PAGESIZE);
    c.page_bytes = ps > 0 ? static_cast<uint64_t>(ps) : 4096;
#if defined(__x86_64__) || defined(__i386__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        const unsigned int max_leaf = eax;
        char vend[13] = {};
        std::memcpy(vend + 0, &ebx, 4);
        std::memcpy(vend + 4, &edx, 4);
        std::memcpy(vend + 8, &ecx, 4);
        const std::string vs(vend);
        if (vs == "GenuineIntel") {
            c.vendor = "intel";
            c.gen_id = "intel_default";
        } else if (vs == "AuthenticAMD") {
            c.vendor = "amd";
            c.gen_id = "amd_default";
        }
        if (max_leaf >= 7 && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
            c.has_avx2 = (ebx & (1u << 5)) != 0;
            c.has_avx512 = (ebx & (1u << 16)) != 0;
            c.has_sha_ni = (ebx & (1u << 29)) != 0;
        }
    }
    if (__get_cpuid(0x80000000u, &eax, &ebx, &ecx, &edx) && eax >= 0x80000004u) {
        char brand[49] = {};
        for (unsigned int i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002u + i, &eax, &ebx, &ecx, &edx);
            std::memcpy(brand + i * 16 + 0, &eax, 4);
            std::memcpy(brand + i * 16 + 4, &ebx, 4);
            std::memcpy(brand + i * 16 + 8, &ecx, 4);
            std::memcpy(brand + i * 16 + 12, &edx, 4);
        }
        c.brand = trim_copy(brand);
    }
#elif defined(__APPLE__) && defined(__aarch64__)
    c.vendor = "apple";
    c.gen_id = "apple_default";
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    char machine[128] = {};
    size_t mlen = sizeof(machine) - 1;
    if (sysctlbyname("hw.machine", machine, &mlen, nullptr, 0) == 0 && mlen > 0) {
        machine[mlen] = '\0';
        c.brand = trim_copy(machine);
    }
#endif
#elif defined(__aarch64__)
    c.vendor = "arm";
    c.gen_id = "arm_default";
#endif
#endif
    return c;
}

std::pair<const char*, const char*> infer_gpu_vendor_gen(const std::string& backend,
                                                         const std::string& desc) {
    const std::string l = to_lower(desc);
    if (backend == "cuda" || l.find("nvidia") != std::string::npos ||
        l.find("geforce") != std::string::npos || l.find("rtx") != std::string::npos ||
        l.find("quadro") != std::string::npos || l.find("tesla") != std::string::npos) {
        if (l.find("rtx 50") != std::string::npos || l.find("b200") != std::string::npos ||
            l.find("b100") != std::string::npos) {
            return {"nvidia", "nvidia_blackwell"};
        }
        if (l.find("h100") != std::string::npos || l.find("h200") != std::string::npos) {
            return {"nvidia", "nvidia_hopper"};
        }
        if (l.find("rtx 40") != std::string::npos || l.find("l40") != std::string::npos ||
            l.find("ada") != std::string::npos) {
            return {"nvidia", "nvidia_ada"};
        }
        if (l.find("rtx 30") != std::string::npos || l.find("a100") != std::string::npos ||
            l.find("a6000") != std::string::npos) {
            return {"nvidia", "nvidia_ampere"};
        }
        return {"nvidia", "nvidia_default"};
    }
    if (backend == "hip" || l.find("amd") != std::string::npos ||
        l.find("radeon") != std::string::npos || l.find("instinct") != std::string::npos) {
        return {"amd", "amd_default"};
    }
    if (backend == "metal" || l.find("apple") != std::string::npos) {
        return {"apple", "apple_metal"};
    }
    if (l.find("intel") != std::string::npos || l.find("arc") != std::string::npos) {
        return {"intel", "intel_default"};
    }
    if (backend == "hexagon" || l.find("hexagon") != std::string::npos) {
        return {"qualcomm", "qualcomm_hexagon"};
    }
    if (l.find("adreno") != std::string::npos) {
        return {"qualcomm", "mobile_adreno"};
    }
    if (l.find("qualcomm") != std::string::npos) {
        return {"qualcomm", "qualcomm_default"};
    }
    return {"unknown", "vulkan_generic"};
}

#if defined(LLAMA_ACCORD_HAS_CUDA)
const char* cuda_gen_id(int major, int minor) {
    if (major >= 12) return "nvidia_blackwell";
    if (major == 9) return "nvidia_hopper";
    if (major == 8 && minor == 9) return "nvidia_ada";
    if (major == 8) return "nvidia_ampere";
    if (major == 7 && minor >= 5) return "nvidia_turing";
    if (major == 7) return "nvidia_volta";
    if (major == 6) return "nvidia_pascal";
    return "nvidia_default";
}

std::string format_uuid_rfc4122(const unsigned char bytes[16]) {
    char buf[40];
    std::snprintf(
        buf, sizeof(buf),
        "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]);
    return buf;
}
#endif

std::string build_probe_json() {
    ensure_opencl_cache_dir_env();
#if defined(__ANDROID__)
    ensure_hexagon_hostbuf_default_env();
#endif
    llama_log_set(silent_log_cb, nullptr);
#if defined(LLAMA_ACCORD_STATIC_LIB)
    ensure_llama_backend_init_once();
#else
    if (!ggml_backend_reg_count()) {
        ggml_backend_load_all();
    }
#endif

    const CpuProbe cpu = probe_cpu();
#ifdef _WIN32
    const char* os_str = "windows";
#elif defined(__APPLE__)
#if TARGET_OS_IPHONE
    const char* os_str = "ios";
#else
    const char* os_str = "macos";
#endif
#elif defined(__ANDROID__)
    const char* os_str = "android";
#elif defined(__linux__)
    const char* os_str = "linux";
#else
    const char* os_str = "unknown";
#endif

    std::string out;
    out.reserve(1024);
    out += "{\n";
    out += "  \"schema_version\": 1,\n";
    out += "  \"os\": \"";
    out += os_str;
    out += "\",\n";
    out += "  \"os_page_bytes\": " + std::to_string(static_cast<unsigned long long>(cpu.page_bytes)) + ",\n";
    out += "  \"cpu\": {\n";
    out += "    \"vendor\": \"" + cpu.vendor + "\",\n";
    out += "    \"gen_id\": \"" + cpu.gen_id + "\",\n";
    out += "    \"raw_brand\": \"" + json_escape(cpu.brand) + "\",\n";
    out += "    \"logical_cores\": " + std::to_string(cpu.logical_cores) + ",\n";
    out += "    \"has_avx2\": ";
    out += cpu.has_avx2 ? "true" : "false";
    out += ",\n";
    out += "    \"has_avx512\": ";
    out += cpu.has_avx512 ? "true" : "false";
    out += ",\n";
    out += "    \"has_sha_ni\": ";
    out += cpu.has_sha_ni ? "true" : "false";
    out += "\n";
    out += "  },\n";
    out += "  \"devices\": [";

#if defined(LLAMA_ACCORD_HAS_CUDA)
    int cuda_dev_count = 0;
    if (cudaGetDeviceCount(&cuda_dev_count) != cudaSuccess) {
        (void) cudaGetLastError();
        cuda_dev_count = 0;
    }
#endif

    accord_expert_worker::note_ggml_backends_initialized();
    const size_t n_dev = ggml_backend_dev_count();
    std::unordered_map<std::string, int> backend_counts;
    bool first = true;

    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;

        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        if (props.type != GGML_BACKEND_DEVICE_TYPE_GPU &&
            props.type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }

        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const std::string backend = reg_name_to_accord_backend(reg ? ggml_backend_reg_name(reg) : nullptr);
        const int dev_idx = backend_counts[backend]++;

        size_t free_b = props.memory_free;
        size_t total_b = props.memory_total;
        ggml_backend_dev_memory(dev, &free_b, &total_b);

        if (backend == "hexagon" && total_b == 0 && free_b == 0) {
            const uint64_t avail_ram = accord_llama_wrapper::query_available_ram_bytes().value_or(0ull);
            const uint64_t hex_budget = accord_llama_wrapper::compute_hexagon_auto_budget_bytes(0ull, avail_ram);
            const size_t clamped_budget = static_cast<size_t>(
                std::min<uint64_t>(hex_budget, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
            total_b = clamped_budget;
            free_b = clamped_budget;
        }

#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
        if (backend == "metal") {
            const uint64_t phys_total = accord_llama_wrapper::query_ios_physical_ram_bytes();
            const uint64_t proc_avail = accord_llama_wrapper::query_ios_proc_available_memory_bytes();
            uint64_t resolved_total = 0ull;
            uint64_t resolved_free = 0ull;
            accord_llama_wrapper::resolve_ios_metal_probe_memory_bytes(
                static_cast<uint64_t>(total_b),
                static_cast<uint64_t>(free_b),
                phys_total,
                proc_avail,
                resolved_total,
                resolved_free);
            total_b = static_cast<size_t>(resolved_total);
            free_b = static_cast<size_t>(resolved_free);
        }
#endif

        std::string desc = props.description ? props.description
                         : (props.name ? props.name : backend);
        auto [vendor, gen_id] = infer_gpu_vendor_gen(backend, desc);
        bool is_unified = (props.type == GGML_BACKEND_DEVICE_TYPE_IGPU) ||
                          (backend == "metal") ||
                          (std::strcmp(vendor, "qualcomm") == 0) ||
                          (backend == "opencl" && std::strcmp(vendor, "intel") == 0);
        unsigned subgroup = (backend == "cuda" || backend == "metal") ? 32u
                          : (backend == "hexagon") ? 0u
                          : (std::strcmp(vendor, "qualcomm") == 0) ? 64u
                          : 0u;
        bool has_dp4 = (backend == "cuda" || backend == "hip");
        std::string pci_id = props.device_id ? props.device_id : "";
        uint64_t est_bw_bps = 0;
        std::string uuid_str;

#if defined(LLAMA_ACCORD_HAS_CUDA)
        if (backend == "cuda" && dev_idx >= 0 && dev_idx < cuda_dev_count) {
            cudaDeviceProp cprop{};
            if (cudaGetDeviceProperties(&cprop, dev_idx) == cudaSuccess) {
                int mem_clk_khz = 0;
                if (cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, dev_idx) != cudaSuccess) {
                    (void) cudaGetLastError();
                    mem_clk_khz = 0;
                }
                if (mem_clk_khz > 0 && cprop.memoryBusWidth > 0) {
                    est_bw_bps = static_cast<uint64_t>(mem_clk_khz) * 1000ull *
                                 static_cast<uint64_t>(cprop.memoryBusWidth / 8) * 2ull;
                }
                unsigned char uuid_bytes[16] = {};
                std::memcpy(uuid_bytes, cprop.uuid.bytes, 16);
                uuid_str = format_uuid_rfc4122(uuid_bytes);
                has_dp4 = (cprop.major >= 6);
                subgroup = (cprop.warpSize > 0) ? static_cast<unsigned>(cprop.warpSize) : 32u;
                vendor = "nvidia";
                gen_id = cuda_gen_id(cprop.major, cprop.minor);
                is_unified = (cprop.integrated != 0);
                if (total_b == 0 && cprop.totalGlobalMem > 0) {
                    total_b = cprop.totalGlobalMem;
                }
                if (pci_id.empty()) {
                    char pci_buf[32];
                    std::snprintf(pci_buf, sizeof(pci_buf), "%04x:%02x:%02x.0",
                                  cprop.pciDomainID, cprop.pciBusID, cprop.pciDeviceID);
                    pci_id = pci_buf;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
#endif

        if (!first) out += ",";
        first = false;

        const std::string esc_backend = json_escape(backend);
        out += "\n    {\n";
        out += "      \"adapter_id\": \"" + esc_backend + ":" + std::to_string(dev_idx) + "\",\n";
        out += "      \"backend\": \"" + esc_backend + "\",\n";
        out += "      \"device_index\": " + std::to_string(dev_idx) + ",\n";
        out += "      \"vendor\": \"";
        out += vendor;
        out += "\",\n";
        out += "      \"gen_id\": \"";
        out += gen_id;
        out += "\",\n";
        out += "      \"name\": \"" + json_escape(desc) + "\",\n";
        out += "      \"is_unified_memory\": ";
        out += is_unified ? "true" : "false";
        out += ",\n";
        out += "      \"total_bytes\": " + std::to_string(static_cast<unsigned long long>(total_b)) + ",\n";
        out += "      \"free_bytes\": " + std::to_string(static_cast<unsigned long long>(free_b)) + ",\n";
        out += "      \"est_bw_bps\": " + std::to_string(static_cast<unsigned long long>(est_bw_bps)) + ",\n";
        out += "      \"has_dp4\": ";
        out += has_dp4 ? "true" : "false";
        out += ",\n";
        out += "      \"subgroup_size\": " + std::to_string(subgroup) + ",\n";
        if (!uuid_str.empty()) {
            out += "      \"uuid\": \"" + uuid_str + "\",\n";
        }
        out += "      \"pci_bus_id\": \"" + json_escape(pci_id) + "\"\n";
        out += "    }";
    }

    out += first ? "]\n}\n" : "\n  ]\n}\n";
    return out;
}

#if !defined(LLAMA_ACCORD_STATIC_LIB)
int print_probe() {
    const std::string json = build_probe_json();
    std::fwrite(json.data(), 1, json.size(), stdout);
    std::fflush(stdout);
    return 0;
}
#endif

// ---------------------------------------------------------------------------
// Minimal strict JSON parser for LeaderChatPrepareReq
// ---------------------------------------------------------------------------

struct ChatMsg {
    std::string role;
    std::string content;
};

std::string utf8_from_cp(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

struct JsonCur {
    const char* p = nullptr;
    const char* end = nullptr;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool eat(char c) {
        ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        return false;
    }

    static int hex4(const char* s) {
        int v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s[i];
            const int d = (c >= '0' && c <= '9') ? (c - '0')
                        : (c >= 'a' && c <= 'f') ? (c - 'a' + 10)
                        : (c >= 'A' && c <= 'F') ? (c - 'A' + 10)
                                                 : -1;
            if (d < 0) return -1;
            v = (v << 4) | d;
        }
        return v;
    }

    std::string str() {
        ws();
        if (p >= end || *p != '"') throw std::runtime_error("JSON: expected string");
        ++p;
        std::string out;
        while (p < end && *p != '"') {
            const char c = *p++;
            if (c == '\\') {
                if (p >= end) throw std::runtime_error("JSON: truncated escape");
                const char e = *p++;
                switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (end - p < 4) throw std::runtime_error("JSON: truncated \\u");
                    int cp = hex4(p);
                    if (cp < 0) throw std::runtime_error("JSON: bad \\u");
                    p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        const int lo = hex4(p + 2);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            p += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                    out += utf8_from_cp(static_cast<uint32_t>(cp));
                    break;
                }
                default:
                    throw std::runtime_error("JSON: bad escape");
                }
            } else {
                out.push_back(c);
            }
        }
        if (p >= end || *p != '"') throw std::runtime_error("JSON: unterminated string");
        ++p;
        return out;
    }

    void skip_val(int depth = 0) {
        if (depth > 16) throw std::runtime_error("JSON: too deep");
        ws();
        if (p >= end) throw std::runtime_error("JSON: EOF");
        if (*p == '"') {
            (void) str();
            return;
        }
        if (*p == '{') {
            ++p;
            if (eat('}')) return;
            for (;;) {
                (void) str();
                if (!eat(':')) throw std::runtime_error("JSON: expected :");
                skip_val(depth + 1);
                if (eat('}')) return;
                if (!eat(',')) throw std::runtime_error("JSON: expected ,");
            }
        }
        if (*p == '[') {
            ++p;
            if (eat(']')) return;
            for (;;) {
                skip_val(depth + 1);
                if (eat(']')) return;
                if (!eat(',')) throw std::runtime_error("JSON: expected ,");
            }
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
            ++p;
        }
    }
};

void parse_chat_prepare_req(const char* buf, size_t len, std::vector<ChatMsg>& msgs, int& enable_thinking) {
    msgs.clear();
    enable_thinking = -1;
    JsonCur j{buf, buf + len};
    if (!j.eat('{')) throw std::runtime_error("LeaderChatPrepareReq: expected object");
    if (j.eat('}')) return;
    for (;;) {
        const std::string key = j.str();
        if (!j.eat(':')) throw std::runtime_error("LeaderChatPrepareReq: expected :");
        if (key == "messages") {
            if (!j.eat('[')) throw std::runtime_error("LeaderChatPrepareReq: messages not array");
            if (!j.eat(']')) {
                for (;;) {
                    if (!j.eat('{')) throw std::runtime_error("LeaderChatPrepareReq: msg not object");
                    ChatMsg m;
                    if (!j.eat('}')) {
                        for (;;) {
                            const std::string mk = j.str();
                            if (!j.eat(':')) throw std::runtime_error("LeaderChatPrepareReq: expected :");
                            if (mk == "role") m.role = j.str();
                            else if (mk == "content") m.content = j.str();
                            else j.skip_val(2);
                            if (j.eat('}')) break;
                            if (!j.eat(',')) throw std::runtime_error("LeaderChatPrepareReq: expected ,");
                        }
                    }
                    msgs.push_back(std::move(m));
                    if (j.eat(']')) break;
                    if (!j.eat(',')) throw std::runtime_error("LeaderChatPrepareReq: expected ,");
                }
            }
        } else if (key == "enable_thinking") {
            j.ws();
            if (j.end - j.p >= 4 && std::memcmp(j.p, "true", 4) == 0) {
                enable_thinking = 1;
                j.p += 4;
            } else if (j.end - j.p >= 5 && std::memcmp(j.p, "false", 5) == 0) {
                enable_thinking = 0;
                j.p += 5;
            } else {
                j.skip_val(1);
            }
        } else {
            j.skip_val(1);
        }
        if (j.eat('}')) break;
        if (!j.eat(',')) throw std::runtime_error("LeaderChatPrepareReq: expected ,");
    }
}

// ---------------------------------------------------------------------------
// Tensor buffer-type overrides (--cpu-moe, --n-cpu-moe, -ot)
// ---------------------------------------------------------------------------

ggml_backend_buffer_type_t resolve_cpu_buffer_type() {
    accord_expert_worker::note_ggml_backends_initialized();
    if (ggml_backend_reg_count() == 0) {
        ggml_backend_load_all();
    }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev != nullptr) {
        return ggml_backend_dev_buffer_type(cpu_dev);
    }
#if !defined(GGML_BACKEND_DL)
    return ggml_backend_cpu_buffer_type();
#else
    throw std::runtime_error("CPU backend is not loaded (GGML_BACKEND_DL)");
#endif
}

ggml_backend_buffer_type_t resolve_buft_by_name(const std::string& raw_name) {
    const std::string name = trim_copy(raw_name);
    const std::string low = to_lower(name);
    if (low == "cpu") {
        return resolve_cpu_buffer_type();
    }

    accord_expert_worker::note_ggml_backends_initialized();
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        if (buft) {
            const char* bn = ggml_backend_buft_name(buft);
            if (bn && to_lower(bn) == low) return buft;
        }
        const char* dn = ggml_backend_dev_name(dev);
        if (dn && to_lower(dn) == low && buft) {
            return buft;
        }
        ggml_backend_buffer_type_t hbuft = ggml_backend_dev_host_buffer_type(dev);
        if (hbuft) {
            const char* hn = ggml_backend_buft_name(hbuft);
            if (hn && to_lower(hn) == low) return hbuft;
        }
    }

    throw std::runtime_error("unknown buffer type '" + name + "' in --override-tensor/-ot");
}

struct TensorOverrideStorage {
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> entries;

    void add(std::string pattern, ggml_backend_buffer_type_t buft) {
        patterns.push_back(std::move(pattern));
        entries.push_back(llama_model_tensor_buft_override{nullptr, buft});
    }

    const llama_model_tensor_buft_override* finalize() {
        if (entries.empty()) return nullptr;
        for (size_t i = 0; i < patterns.size(); ++i) {
            entries[i].pattern = patterns[i].c_str();
        }
        entries.push_back(llama_model_tensor_buft_override{nullptr, nullptr});
        return entries.data();
    }
};

std::string build_moe_layer_range_regex(int lo, int hi) {
    std::string pat = "blk\\.(";
    for (int il = lo; il < hi; ++il) {
        if (il > lo) pat.push_back('|');
        pat += std::to_string(il);
    }
    pat += ")\\.ffn_(gate|up|down|gate_up)_exps";
    return pat;
}

void append_raw_override_spec(TensorOverrideStorage& storage, const std::string& spec) {
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos);
        if (comma == std::string::npos) comma = spec.size();
        const std::string item = trim_copy(spec.substr(pos, comma - pos));
        pos = (comma < spec.size()) ? comma + 1 : spec.size();
        if (item.empty()) continue;

        const size_t eq = item.rfind('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= item.size()) {
            throw std::runtime_error("invalid --override-tensor/-ot entry '" + item +
                                     "' (expected PATTERN=BUFFER_TYPE)");
        }
        const std::string pat = trim_copy(item.substr(0, eq));
        const std::string bname = trim_copy(item.substr(eq + 1));
        storage.add(pat, resolve_buft_by_name(bname));
    }
}

// ---------------------------------------------------------------------------
// Stage worker context & ACRD 0.6.0 C-ABI callbacks
// ---------------------------------------------------------------------------

struct SavedSnap {
    uint32_t pos = 0;
    uint8_t prefix_hash[32] = {};
    std::unique_ptr<uint8_t[]> data;
    size_t data_size = 0;
    uint64_t last_access_seq = 0;
    accord_llama_drafter::DrafterSnap drafter_snap;
    uint64_t total_bytes() const noexcept {
        return static_cast<uint64_t>(data_size) + drafter_snap.aux_bytes();
    }
};

struct SamplerCacheKey {
    bool greedy = true;
    bool use_penalties = false;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint32_t top_k = 0;
    float repeat_penalty = 1.0f;
    int32_t penalty_cap = 0;

    bool same_structure(const SamplerCacheKey& o) const noexcept {
        return greedy == o.greedy &&
               use_penalties == o.use_penalties &&
               temperature == o.temperature &&
               top_p == o.top_p &&
               min_p == o.min_p &&
               top_k == o.top_k &&
               repeat_penalty == o.repeat_penalty &&
               penalty_cap == o.penalty_cap;
    }
};

struct WorkerCtx {
    LlamaModelPtr model;
    LlamaContextPtr ctx;
    LlamaBatchExtPtr batch;
    LlamaContextPtr head_output_ctx;
    LlamaBatchExtPtr head_output_batch;
    const llama_vocab* vocab = nullptr;
    accord_llama_drafter::SpeculativeDrafter drafter;

    // Cached sampler chain reused across decode steps (incrementally updated when penalty history
    // extends the exact accepted prefix, and reset cleanly on any divergence or seed change).
    LlamaSamplerPtr cached_sampler;
    SamplerCacheKey cached_sampler_key;
    uint32_t cached_sampler_seed32 = 0;
    bool cached_sampler_valid = false;
    std::vector<llama_token> cached_penalty_history;
    bool cached_penalty_history_valid = false;

    int32_t total_layers = 0;
    int32_t stage_lo = 0;
    int32_t stage_hi = 0;
    uint32_t hidden_dim = 0;
    uint32_t hc_n = 1;
    uint32_t row_width = 0;
    uint32_t n_batch = 512;
    uint32_t n_ubatch = 512;
    uint32_t head_output_n_batch = 0;
    uint32_t max_window = 16;
    int32_t n_vocab = 0;
    uint32_t cur_pos = 0;

    bool is_first_stage = true;
    bool is_final_stage = true;
    bool head_output = false;
    bool embeddings_enabled = false;
    bool trace_stage = false;

    bool has_output_head() const noexcept { return is_final_stage || head_output; }
    llama_context* output_ctx() const noexcept { return head_output ? head_output_ctx.get() : ctx.get(); }

    // Precomputed tokenizer & chat-template attributes.
    std::unordered_set<llama_token> eos_set;
    std::vector<llama_token> eos_sorted;
    bool has_im_start = false;
    bool has_im_end = false;
    bool has_think_pair = false;
    bool has_gemma4_turn = false;
    bool has_gemma4_channel = false;
    bool has_gemma4_think = false;
    bool has_gemma3_turn = false;
    bool has_bos_tok = false;

    // Persistent response buffers valid until the next callback invocation.
    std::vector<std::string> emitted_pieces;
    std::vector<acrd_emitted_token_t> emitted_items;
    std::vector<uint32_t> next_window;
    std::vector<llama_token> scratch_hist;

    // Non-final stage owned tap layers & persistent output storage for cb_on_collect_taps.
    std::vector<uint32_t> owned_tap_layers;
    std::vector<std::vector<float>> tap_storage;
    uint32_t tap_captured_rows = 0;
    std::vector<acrd_tap_out_t> tap_outs;

    // Scratch buffers for converting & chunk-slicing remote_taps on Tail stages,
    // plus FIFO local tap queue for HeadOutput overlapped prefill with DFlash2.
    std::vector<accord_llama_dflash2::TapSlice> remote_tap_slices;
    std::vector<accord_llama_dflash2::TapSlice> chunk_tap_slices;
    accord_llama_wrapper::HeadLocalTapQueue head_local_taps;
    std::vector<accord_llama_dflash2::LocalTapSlice> local_tap_slices;

    enum class DrafterChunkFeed {
        None = 0,
        AllChunks = 1,
        PrefixOnly = 2,
    };

    static void convert_remote_taps(const acrd_tap_view_t* raw,
                                    size_t n_raw,
                                    std::vector<accord_llama_dflash2::TapSlice>& out) {
        out.clear();
        if (!raw || n_raw == 0) return;
        out.reserve(n_raw);
        for (size_t i = 0; i < n_raw; ++i) {
            out.push_back(accord_llama_dflash2::TapSlice{
                raw[i].layer_id,
                raw[i].tap_width,
                raw[i].n_rows,
                raw[i].data_f32,
            });
        }
    }

    static void slice_remote_taps(const std::vector<accord_llama_dflash2::TapSlice>& src,
                                  uint32_t row_off,
                                  uint32_t row_len,
                                  std::vector<accord_llama_dflash2::TapSlice>& out) {
        out.clear();
        if (src.empty()) return;
        out.reserve(src.size());
        for (const auto& s : src) {
            if (s.n_rows < row_off || row_len > s.n_rows - row_off) {
                throw std::runtime_error(
                    "remote_taps layer " + std::to_string(s.layer_id) + " has " +
                    std::to_string(s.n_rows) + " rows, need [" + std::to_string(row_off) +
                    ".." + std::to_string(row_off + row_len) + ")");
            }
            if (row_len > 0 && (!s.data || s.tap_width == 0)) {
                throw std::runtime_error(
                    "remote_taps layer " + std::to_string(s.layer_id) +
                    " has null data or zero tap_width");
            }
            const float* ptr = (s.data != nullptr)
                ? (s.data + static_cast<size_t>(row_off) * static_cast<size_t>(s.tap_width))
                : nullptr;
            out.push_back(accord_llama_dflash2::TapSlice{
                s.layer_id,
                s.tap_width,
                row_len,
                ptr,
            });
        }
    }

    // Per-turn state snapshots bounded by ram_budget_bytes with true LRU eviction.
    std::unordered_map<uint64_t, SavedSnap> snaps;
    uint64_t snap_bytes_used = 0;
    uint64_t snap_access_clock = 0;

    bool is_eos(llama_token tok) const {
        if (vocab && llama_vocab_is_eog(vocab, tok)) return true;
        return eos_set.count(tok) > 0;
    }

    bool vocab_has_exact_token(const std::string& text) const {
        if (!vocab) return false;
        llama_token tmp[4] = {};
        const int32_t n = llama_tokenize(
            vocab, text.data(), static_cast<int32_t>(text.size()), tmp, 4,
            /*add_special=*/false, /*parse_special=*/true);
        if (n != 1) return false;
        const char* piece = llama_vocab_get_text(vocab, tmp[0]);
        return piece != nullptr && text == piece;
    }

    void init_vocab_metadata() {
        vocab = llama_model_get_vocab(model.get());
        if (!vocab || llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) {
            n_vocab = 0;
            return;
        }
        n_vocab = llama_vocab_n_tokens(vocab);
        if (n_vocab <= 0) {
            n_vocab = 0;
            return;
        }

        eos_set.clear();
        for (int32_t id = 0; id < n_vocab; ++id) {
            if (llama_vocab_is_eog(vocab, id)) {
                eos_set.insert(id);
            }
        }
        const llama_token eos = llama_vocab_eos(vocab);
        const llama_token eot = llama_vocab_eot(vocab);
        if (eos >= 0) eos_set.insert(eos);
        if (eot >= 0) eos_set.insert(eot);

        eos_sorted.assign(eos_set.begin(), eos_set.end());
        std::sort(eos_sorted.begin(), eos_sorted.end());

        has_im_start = vocab_has_exact_token("<|im_start|>");
        has_im_end = vocab_has_exact_token("<|im_end|>");
        has_think_pair = vocab_has_exact_token("<think>") && vocab_has_exact_token("</think>");
        has_gemma4_turn = vocab_has_exact_token("<|turn>") && vocab_has_exact_token("<turn|>");
        has_gemma4_channel = vocab_has_exact_token("<|channel>") && vocab_has_exact_token("<channel|>");
        has_gemma4_think = vocab_has_exact_token("<|think|>");
        has_gemma3_turn = vocab_has_exact_token("<start_of_turn>") && vocab_has_exact_token("<end_of_turn>");
        has_bos_tok = vocab_has_exact_token("<bos>");
    }

    std::string token_to_piece_with_special(llama_token tok, bool special) const {
        char stack_buf[256];
        const int32_t n = llama_token_to_piece(vocab, tok, stack_buf, sizeof(stack_buf), 0, special);
        if (n >= 0) {
            return std::string(stack_buf, static_cast<size_t>(n));
        }
        const int32_t need = -n;
        if (need <= 0) return {};
        std::string out(static_cast<size_t>(need), '\0');
        const int32_t n2 = llama_token_to_piece(vocab, tok, out.data(), need, 0, special);
        if (n2 <= 0) return {};
        out.resize(static_cast<size_t>(n2));
        return out;
    }

    static bool is_passthrough_structural_tag(const std::string& piece) noexcept {
        static constexpr std::array<const char*, 6> kTags = {
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<|channel>",
            "<channel|>",
        };
        for (const char* tag : kTags) {
            if (piece == tag) return true;
        }
        return false;
    }

    std::string decode_piece(llama_token tok) const {
        if (!vocab || tok < 0 || tok >= n_vocab) return {};
        std::string piece = token_to_piece_with_special(tok, /*special=*/false);
        if (!piece.empty() || llama_vocab_is_eog(vocab, tok)) {
            return piece;
        }
        std::string special_piece = token_to_piece_with_special(tok, /*special=*/true);
        if (is_passthrough_structural_tag(special_piece)) {
            return special_piece;
        }
        return {};
    }

    void prepare_pos(llama_seq_id seq_id, uint32_t req_pos, uint32_t rollback_tokens) {
        llama_memory_t mem = llama_get_memory(ctx.get());
        if (!mem) return;
        const llama_pos cur_max = llama_memory_seq_pos_max(mem, seq_id);
        if (rollback_tokens > 0 || cur_max >= static_cast<llama_pos>(req_pos)) {
            if (!llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(req_pos), -1)) {
                throw std::runtime_error("llama_memory_seq_rm rollback failed at pos " +
                                         std::to_string(req_pos));
            }
        }
    }

    void run_chunked_decode(llama_seq_id seq_id,
                            uint32_t base_pos,
                            uint32_t n_tokens,
                            const uint32_t* token_ids,
                            const float* hidden_in_f32,
                            bool output_all,
                            bool output_last_only,
                            float* out_hidden_f32,
                            bool capture_taps = false,
                            DrafterChunkFeed drafter_feed = DrafterChunkFeed::None,
                            const std::vector<accord_llama_dflash2::TapSlice>* remote_taps = nullptr,
                            uint32_t* out_last_chunk_off = nullptr,
                            uint32_t* out_last_chunk_len = nullptr,
                            bool capture_head_local_taps = false) {
        if (out_last_chunk_off) *out_last_chunk_off = 0;
        if (out_last_chunk_len) *out_last_chunk_len = 0;
        const bool do_capture_taps = capture_taps && !is_final_stage && !owned_tap_layers.empty();
        if (do_capture_taps) {
            tap_captured_rows = 0;
            tap_storage.resize(owned_tap_layers.size());
            const size_t need_floats = static_cast<size_t>(n_tokens) * static_cast<size_t>(hidden_dim);
            for (auto& buf : tap_storage) {
                buf.resize(need_floats);
            }
        }
        const bool do_capture_head_local_taps =
            capture_head_local_taps && head_output && drafter.needs_head_local_taps();
        accord_llama_wrapper::HeadLocalTapChunk pending_head_local_taps;
        if (do_capture_head_local_taps) {
            head_local_taps.discard_from(base_pos);
            if (n_tokens > 0) {
                const auto& local_lids = drafter.dflash2_local_target_lids();
                pending_head_local_taps.pos = base_pos;
                pending_head_local_taps.n_tokens = n_tokens;
                pending_head_local_taps.layers.resize(local_lids.size());
                const size_t need_floats = static_cast<size_t>(n_tokens) * static_cast<size_t>(hidden_dim);
                for (size_t t = 0; t < local_lids.size(); ++t) {
                    pending_head_local_taps.layers[t].lid = local_lids[t];
                    pending_head_local_taps.layers[t].tap_width = hidden_dim;
                    pending_head_local_taps.layers[t].data.resize(need_floats);
                }
            }
        }
        if (n_tokens == 0) return;
        if (is_first_stage && !token_ids) {
            throw std::runtime_error("first stage requires token_ids");
        }
        if (!is_first_stage && !hidden_in_f32) {
            throw std::runtime_error("non-first stage requires hidden_in_f32");
        }

        const bool want_hidden_out = !is_final_stage && (out_hidden_f32 != nullptr);

        uint32_t off = 0;
        uint32_t last_off = 0;
        uint32_t last_len = 0;
        while (off < n_tokens) {
            const uint32_t chunk = std::min<uint32_t>(n_tokens - off, n_batch);
            const bool is_last_chunk = (off + chunk == n_tokens);
            const bool chunk_want_hidden = want_hidden_out && (!output_last_only || is_last_chunk);
            if (!is_final_stage && chunk_want_hidden != embeddings_enabled) {
                llama_set_embeddings(ctx.get(), chunk_want_hidden);
                embeddings_enabled = chunk_want_hidden;
            }
            bool contiguous_indices = true;
            llama_batch_ext_clear(batch.get());

            for (uint32_t i = 0; i < chunk; ++i) {
                const bool is_last_overall = (off + i + 1 == n_tokens);
                const bool want_out = output_all || (output_last_only && is_last_overall);
                const llama_pos p = static_cast<llama_pos>(base_pos + off + i);
                int32_t idx = -1;

                if (is_first_stage) {
                    idx = llama_batch_ext_add_token(
                        batch.get(), seq_id, static_cast<llama_token>(token_ids[off + i]));
                    if (idx < 0) {
                        throw std::runtime_error("llama_batch_ext_add_token failed (" +
                                                 std::to_string(idx) + ")");
                    }
                    if (!llama_batch_ext_set_pos(batch.get(), idx, &p)) {
                        throw std::runtime_error("llama_batch_ext_set_pos failed");
                    }
                } else {
                    const llama_embd embd_row{
                        hidden_in_f32 + static_cast<size_t>(off + i) * row_width,
                        1,
                        static_cast<size_t>(row_width),
                    };
                    idx = llama_batch_ext_add_embd(batch.get(), seq_id, embd_row);
                    if (idx < 0) {
                        throw std::runtime_error("llama_batch_ext_add_embd failed (" +
                                                 std::to_string(idx) + ")");
                    }
                    // Supply 4-element M-RoPE text position [p, p, p, 0]; non-M-RoPE reads p4[0].
                    const llama_pos p4[4] = {p, p, p, 0};
                    if (!llama_batch_ext_set_pos(batch.get(), idx, p4)) {
                        throw std::runtime_error("llama_batch_ext_set_pos (embd) failed");
                    }
                }

                if (idx != static_cast<int32_t>(i)) {
                    contiguous_indices = false;
                }

                if (!is_final_stage) {
                    llama_batch_ext_set_output_embd(batch.get(), idx, chunk_want_hidden);
                } else {
                    llama_batch_ext_set_output_logits(batch.get(), idx, want_out);
                }
            }

            const int32_t rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                throw std::runtime_error("llama_process(DECODE) failed with code " + std::to_string(rc));
            }

            if (is_final_stage && drafter.is_active()) {
                const bool should_feed =
                    (drafter_feed == DrafterChunkFeed::AllChunks) ||
                    (drafter_feed == DrafterChunkFeed::PrefixOnly && !is_last_chunk);
                if (should_feed) {
                    if (drafter.is_mtp()) {
                        drafter.on_target_chunk_decoded(
                            seq_id,
                            base_pos + off,
                            chunk,
                            token_ids ? (token_ids + off) : nullptr,
                            output_all,
                            output_last_only && is_last_chunk);
                    } else {
                        const accord_llama_dflash2::TapSlice* rt_ptr = nullptr;
                        size_t rt_n = 0;
                        if (drafter.is_dflash2() && remote_taps && !remote_taps->empty()) {
                            slice_remote_taps(*remote_taps, off, chunk, chunk_tap_slices);
                            rt_ptr = chunk_tap_slices.data();
                            rt_n = chunk_tap_slices.size();
                        }
                        drafter.on_prefill_chunk(
                            seq_id,
                            base_pos + off,
                            chunk,
                            token_ids ? (token_ids + off) : nullptr,
                            rt_ptr,
                            rt_n);
                    }
                }
            }

            if (do_capture_taps) {
                const size_t chunk_floats = static_cast<size_t>(chunk) * static_cast<size_t>(hidden_dim);
                const size_t dst_off = static_cast<size_t>(off) * static_cast<size_t>(hidden_dim);
                for (size_t t = 0; t < owned_tap_layers.size(); ++t) {
                    const uint32_t tl = owned_tap_layers[t];
                    const float* tap_src = llama_get_embeddings_layer_inp(ctx.get(), tl + 1);
                    if (!tap_src) {
                        throw std::runtime_error(
                            "llama_get_embeddings_layer_inp returned null for tap layer " +
                            std::to_string(tl));
                    }
                    std::memcpy(tap_storage[t].data() + dst_off,
                                tap_src,
                                chunk_floats * sizeof(float));
                }
            }

            if (do_capture_head_local_taps) {
                const size_t chunk_floats = static_cast<size_t>(chunk) * static_cast<size_t>(hidden_dim);
                const size_t dst_off = static_cast<size_t>(off) * static_cast<size_t>(hidden_dim);
                for (auto& layer : pending_head_local_taps.layers) {
                    const float* tap_src = llama_get_embeddings_layer_inp(ctx.get(), layer.lid);
                    if (!tap_src) {
                        throw std::runtime_error(
                            "HeadOutput llama_get_embeddings_layer_inp returned null for local lid " +
                            std::to_string(layer.lid));
                    }
                    std::memcpy(layer.data.data() + dst_off,
                                tap_src,
                                chunk_floats * sizeof(float));
                }
            }

            if (chunk_want_hidden) {
                if (output_last_only) {
                    const float* emb = llama_get_embeddings_ith(ctx.get(), static_cast<int32_t>(chunk - 1));
                    if (!emb) {
                        throw std::runtime_error("llama_get_embeddings_ith returned null for last row");
                    }
                    std::memcpy(out_hidden_f32, emb, static_cast<size_t>(row_width) * sizeof(float));
                } else {
                    // Single synchronize + bulk memcpy when n_seq_max == 1 and output rows 0..chunk-1
                    // are contiguous in embd.data (output_reorder() inside llama_get_embeddings()
                    // restores original batch order). Keeps llama_get_embeddings_ith() fallback otherwise.
                    const bool bulk_ok =
                        contiguous_indices &&
                        llama_n_seq_max(ctx.get()) == 1 &&
                        static_cast<uint32_t>(llama_model_n_embd_out(model.get())) == row_width;
                    if (bulk_ok) {
                        const float* emb_base = llama_get_embeddings(ctx.get());
                        if (!emb_base) {
                            throw std::runtime_error("llama_get_embeddings returned null");
                        }
                        std::memcpy(out_hidden_f32 + static_cast<size_t>(off) * row_width,
                                    emb_base,
                                    static_cast<size_t>(chunk) * static_cast<size_t>(row_width) * sizeof(float));
                    } else {
                        for (uint32_t i = 0; i < chunk; ++i) {
                            const float* emb = llama_get_embeddings_ith(ctx.get(), static_cast<int32_t>(i));
                            if (!emb) {
                                throw std::runtime_error("llama_get_embeddings_ith returned null for row " +
                                                         std::to_string(i));
                            }
                            std::memcpy(out_hidden_f32 + static_cast<size_t>(off + i) * row_width,
                                        emb,
                                        static_cast<size_t>(row_width) * sizeof(float));
                        }
                    }
                }
            }

            last_off = off;
            last_len = chunk;
            off += chunk;
        }

        if (do_capture_taps) {
            tap_captured_rows = n_tokens;
        }
        if (do_capture_head_local_taps) {
            head_local_taps.push(std::move(pending_head_local_taps));
        }
        if (out_last_chunk_off) *out_last_chunk_off = last_off;
        if (out_last_chunk_len) *out_last_chunk_len = last_len;
        cur_pos = base_pos + n_tokens;
    }

    void run_head_output_eval(llama_seq_id seq_id,
                              uint32_t base_pos,
                              uint32_t n_rows,
                              const float* hidden_in_f32,
                              bool output_all,
                              bool output_last_only) {
        if (n_rows == 0) return;
        if (!head_output_ctx || !head_output_batch) {
            throw std::runtime_error("HeadOutput context is not initialized");
        }
        if (!hidden_in_f32) {
            throw std::runtime_error("HeadOutput evaluation requires hidden_in_f32");
        }
        if (n_rows > head_output_n_batch) {
            throw std::runtime_error(
                "HeadOutput n_rows (" + std::to_string(n_rows) +
                ") exceeds head_output_n_batch (" + std::to_string(head_output_n_batch) + ")");
        }
        if (output_all && n_rows > max_window) {
            throw std::runtime_error(
                "HeadOutput output_all n_rows (" + std::to_string(n_rows) +
                ") exceeds max_window (" + std::to_string(max_window) + ")");
        }

        llama_batch_ext_clear(head_output_batch.get());
        for (uint32_t i = 0; i < n_rows; ++i) {
            const llama_embd embd_row{
                hidden_in_f32 + static_cast<size_t>(i) * row_width,
                1,
                static_cast<size_t>(row_width),
            };
            const int32_t idx = llama_batch_ext_add_embd(head_output_batch.get(), seq_id, embd_row);
            if (idx < 0) {
                throw std::runtime_error(
                    "llama_batch_ext_add_embd (HeadOutput) failed (" + std::to_string(idx) + ")");
            }
            const llama_pos p = static_cast<llama_pos>(base_pos + i);
            const llama_pos p4[4] = {p, p, p, 0};
            if (!llama_batch_ext_set_pos(head_output_batch.get(), idx, p4)) {
                throw std::runtime_error("llama_batch_ext_set_pos (HeadOutput) failed");
            }
            const bool want_out = output_all || (output_last_only && (i + 1 == n_rows));
            llama_batch_ext_set_output_logits(head_output_batch.get(), idx, want_out);
        }

        const int32_t rc = llama_process(
            head_output_ctx.get(), LLAMA_PROCESS_TYPE_DECODE, head_output_batch.get());
        if (rc != 0) {
            throw std::runtime_error(
                "llama_process (HeadOutput) failed with code " + std::to_string(rc));
        }
    }

    llama_token sample_at(int32_t ith,
                          const acrd_sampling_params_t* s,
                          const std::vector<llama_token>& history,
                          uint64_t seed_offset) {
        const bool use_penalties = (s->repeat_penalty > 0.0f && s->repeat_penalty != 1.0f && !history.empty());
        const bool greedy = (s->temperature <= 0.0f);

        int32_t penalty_cap = 0;
        if (use_penalties) {
            const int32_t hist_len = static_cast<int32_t>(
                std::min<size_t>(history.size(), static_cast<size_t>(std::numeric_limits<int32_t>::max())));
            if (cached_sampler_valid && cached_sampler_key.use_penalties &&
                cached_sampler_key.penalty_cap >= hist_len) {
                penalty_cap = cached_sampler_key.penalty_cap;
            } else {
                penalty_cap = std::max<int32_t>(256, hist_len <= (std::numeric_limits<int32_t>::max() / 2)
                                                         ? (hist_len * 2)
                                                         : hist_len);
            }
        }

        uint32_t seed32 = 0;
        if (!greedy) {
            seed32 = static_cast<uint32_t>((s->seed + seed_offset) & 0xFFFF'FFFFull);
            if (s->seed != static_cast<uint64_t>(LLAMA_DEFAULT_SEED) && seed32 == LLAMA_DEFAULT_SEED) {
                seed32 ^= 1u;
            }
        }

        SamplerCacheKey want_key;
        want_key.greedy = greedy;
        want_key.use_penalties = use_penalties;
        want_key.temperature = greedy ? 0.0f : s->temperature;
        want_key.top_p = greedy ? 1.0f : s->top_p;
        want_key.min_p = greedy ? 0.0f : s->min_p;
        want_key.top_k = greedy ? 0u : s->top_k;
        want_key.repeat_penalty = use_penalties ? s->repeat_penalty : 1.0f;
        want_key.penalty_cap = penalty_cap;

        bool rebuilt_chain = false;
        bool replaced_dist = false;
        if (!cached_sampler_valid || !cached_sampler || !cached_sampler_key.same_structure(want_key)) {
            LlamaSamplerPtr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
            if (!chain) {
                throw std::runtime_error("llama_sampler_chain_init failed");
            }
            if (use_penalties) {
                llama_sampler_chain_add(
                    chain.get(),
                    llama_sampler_init_penalties(n_vocab, penalty_cap, s->repeat_penalty, 0.0f, 0.0f));
            }
            if (greedy) {
                llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
            } else {
                if (s->top_k > 0) {
                    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(static_cast<int32_t>(s->top_k)));
                }
                if (s->top_p > 0.0f && s->top_p < 1.0f) {
                    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(s->top_p, 1));
                }
                if (s->min_p > 0.0f) {
                    llama_sampler_chain_add(chain.get(), llama_sampler_init_min_p(s->min_p, 1));
                }
                llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(s->temperature));
                llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(seed32));
            }
            cached_sampler = std::move(chain);
            cached_sampler_key = want_key;
            cached_sampler_seed32 = seed32;
            cached_sampler_valid = true;
            cached_penalty_history.clear();
            cached_penalty_history_valid = false;
            rebuilt_chain = true;
        } else if (!greedy && cached_sampler_seed32 != seed32) {
            // Reuse the filter/penalty prefix and replace only the terminal dist sampler for the new seed.
            const int32_t n_smpl = llama_sampler_chain_n(cached_sampler.get());
            if (n_smpl > 0) {
                llama_sampler* old_dist = llama_sampler_chain_remove(cached_sampler.get(), n_smpl - 1);
                if (old_dist) llama_sampler_free(old_dist);
            }
            llama_sampler_chain_add(cached_sampler.get(), llama_sampler_init_dist(seed32));
            cached_sampler_seed32 = seed32;
            replaced_dist = true;
        }

        if (!use_penalties) {
            cached_penalty_history.clear();
            cached_penalty_history_valid = false;
            if (!greedy && !rebuilt_chain && !replaced_dist) {
                // Only reset the terminal dist RNG when reusing the exact same seed.
                const int32_t n_smpl = llama_sampler_chain_n(cached_sampler.get());
                llama_sampler* dist = (n_smpl > 0) ? llama_sampler_chain_get(cached_sampler.get(), n_smpl - 1) : nullptr;
                if (dist) {
                    llama_sampler_reset(dist);
                } else {
                    llama_sampler_reset(cached_sampler.get());
                }
            }
            return llama_sampler_sample(cached_sampler.get(), output_ctx(), ith);
        }

        const bool all_valid_history = std::all_of(
            history.begin(), history.end(),
            [this](llama_token t) { return t >= 0 && t < n_vocab; });
        const bool can_extend_prefix =
            cached_penalty_history_valid &&
            !rebuilt_chain &&
            all_valid_history &&
            history.size() <= static_cast<size_t>(penalty_cap) &&
            cached_penalty_history.size() <= history.size() &&
            std::equal(cached_penalty_history.begin(), cached_penalty_history.end(), history.begin());

        llama_sampler* penalties_smpl = llama_sampler_chain_get(cached_sampler.get(), 0);
        if (can_extend_prefix && penalties_smpl != nullptr) {
            if (!greedy && !replaced_dist) {
                const int32_t n_smpl = llama_sampler_chain_n(cached_sampler.get());
                llama_sampler* dist = (n_smpl > 0) ? llama_sampler_chain_get(cached_sampler.get(), n_smpl - 1) : nullptr;
                if (dist) {
                    llama_sampler_reset(dist);
                }
            }
            for (size_t j = cached_penalty_history.size(); j < history.size(); ++j) {
                const llama_token hist_tok = history[j];
                llama_sampler_accept(penalties_smpl, hist_tok);
                cached_penalty_history.push_back(hist_tok);
            }
        } else {
            llama_sampler_reset(cached_sampler.get());
            cached_penalty_history.clear();
            cached_penalty_history_valid = false;
            if (all_valid_history && history.size() <= static_cast<size_t>(penalty_cap)) {
                cached_penalty_history.reserve(history.size() + 1);
            }
            for (llama_token hist_tok : history) {
                if (hist_tok >= 0 && hist_tok < n_vocab) {
                    llama_sampler_accept(penalties_smpl ? penalties_smpl : cached_sampler.get(), hist_tok);
                    if (all_valid_history && history.size() <= static_cast<size_t>(penalty_cap)) {
                        cached_penalty_history.push_back(hist_tok);
                    }
                }
            }
            cached_penalty_history_valid =
                all_valid_history && history.size() <= static_cast<size_t>(penalty_cap);
        }

        const llama_token sampled = llama_sampler_sample(cached_sampler.get(), output_ctx(), ith);
        // llama_sampler_sample() automatically calls llama_sampler_accept(chain, sampled).
        if (cached_penalty_history_valid) {
            if (sampled >= 0 && sampled < n_vocab &&
                cached_penalty_history.size() < static_cast<size_t>(penalty_cap)) {
                cached_penalty_history.push_back(sampled);
            } else {
                cached_penalty_history.clear();
                cached_penalty_history_valid = false;
            }
        }
        return sampled;
    }

    enum class ChatTemplatePath {
        Auto,
        RequireTemplate,
        FallbackOnly,
    };

    bool try_format_chat_prompt(const std::vector<ChatMsg>& msgs,
                                int enable_thinking,
                                bool add_ass,
                                ChatTemplatePath path,
                                std::string& out_prompt,
                                bool* out_used_tmpl = nullptr) const {
        out_prompt.clear();
        if (out_used_tmpl) *out_used_tmpl = false;

        const char* tmpl = llama_model_chat_template(model.get(), nullptr);

        // Gemma 4 (<|turn> / <turn|>) uses a dedicated turn format that llama_chat_apply_template
        // may not cover natively; handle explicitly when those control tokens are present.
        if (has_gemma4_turn) {
            std::string s;
            if (has_bos_tok) s += "<bos>";
            const bool want_think = (enable_thinking == 1);
            size_t start_idx = 0;
            if (want_think && has_gemma4_think) {
                s += "<|turn>system\n<|think|>\n";
                if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
                    s += msgs[0].content;
                    start_idx = 1;
                }
                s += "<turn|>\n";
            }
            for (size_t i = start_idx; i < msgs.size(); ++i) {
                const auto& m = msgs[i];
                const std::string role = (m.role == "assistant") ? "model"
                                       : (m.role == "developer") ? "system"
                                                                 : m.role;
                s += "<|turn>" + role + "\n" + m.content + "<turn|>\n";
            }
            if (add_ass) {
                s += "<|turn>model\n";
                if (!want_think && has_gemma4_channel) {
                    s += "<|channel>thought\n<channel|>";
                }
            }
            out_prompt = std::move(s);
            return true;
        }

        std::string prompt;
        bool formatted = false;

        if (path != ChatTemplatePath::FallbackOnly && tmpl && tmpl[0] != '\0') {
            std::vector<llama_chat_message> c_msgs;
            c_msgs.reserve(msgs.size());
            for (const auto& m : msgs) {
                c_msgs.push_back(llama_chat_message{m.role.c_str(), m.content.c_str()});
            }
            size_t cap = 256;
            for (const auto& m : msgs) cap += m.role.size() + m.content.size() * 2 + 32;
            std::vector<char> buf(cap);
            int32_t n = llama_chat_apply_template(
                tmpl, c_msgs.data(), c_msgs.size(), add_ass,
                buf.data(), static_cast<int32_t>(buf.size()));
            if (n > static_cast<int32_t>(buf.size())) {
                buf.resize(static_cast<size_t>(n) + 1);
                n = llama_chat_apply_template(
                    tmpl, c_msgs.data(), c_msgs.size(), add_ass,
                    buf.data(), static_cast<int32_t>(buf.size()));
            }
            if (n >= 0) {
                prompt.assign(buf.data(), static_cast<size_t>(n));
                formatted = true;
                if (out_used_tmpl) *out_used_tmpl = true;
            }
        }

        if (!formatted) {
            if (path == ChatTemplatePath::RequireTemplate) {
                return false;
            }
            if (has_im_start && has_im_end) {
                for (const auto& m : msgs) {
                    prompt += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
                }
                if (add_ass) {
                    prompt += "<|im_start|>assistant\n";
                }
            } else if (has_gemma3_turn) {
                std::string sys_prefix;
                for (const auto& m : msgs) {
                    if (m.role == "system") {
                        if (!sys_prefix.empty()) sys_prefix += "\n\n";
                        sys_prefix += m.content;
                        continue;
                    }
                    const std::string role = (m.role == "assistant") ? "model" : m.role;
                    prompt += "<start_of_turn>" + role + "\n";
                    if (role == "user" && !sys_prefix.empty()) {
                        prompt += sys_prefix + "\n\n";
                        sys_prefix.clear();
                    }
                    prompt += m.content + "<end_of_turn>\n";
                }
                if (!sys_prefix.empty()) {
                    prompt += "<start_of_turn>user\n" + sys_prefix + "<end_of_turn>\n";
                }
                if (add_ass) {
                    prompt += "<start_of_turn>model\n";
                }
            } else {
                for (const auto& m : msgs) {
                    prompt += m.role + ": " + m.content + "\n";
                }
                if (add_ass) {
                    prompt += "assistant: ";
                }
            }
        }

        // Enforce unified <think> default for <|im_start|> models whose vocab has <think> and </think>:
        //   enable_thinking <= 0 (auto or off) -> append "<think>\n\n</think>\n\n"
        //   enable_thinking == 1 (explicit on) -> append "<think>\n"
        const bool is_im_start_prompt =
            has_im_start && (prompt.find("<|im_start|>") != std::string::npos);
        const bool tmpl_mentions_think =
            (tmpl && std::strstr(tmpl, "<think>") != nullptr) || has_think_pair;
        if (add_ass && is_im_start_prompt && has_think_pair && tmpl_mentions_think) {
            auto ends_with = [&](const std::string& suf) {
                return prompt.size() >= suf.size() &&
                       prompt.compare(prompt.size() - suf.size(), suf.size(), suf) == 0;
            };
            if (!ends_with("<think>\n") && !ends_with("</think>\n\n")) {
                if (enable_thinking == 1) {
                    prompt += "<think>\n";
                } else {
                    prompt += "<think>\n\n</think>\n\n";
                }
            }
        }

        out_prompt = std::move(prompt);
        return true;
    }

    std::string format_chat_prompt(const std::vector<ChatMsg>& msgs,
                                   int enable_thinking,
                                   bool add_ass = true) const {
        std::string prompt;
        (void) try_format_chat_prompt(
            msgs, enable_thinking, add_ass, ChatTemplatePath::Auto, prompt);
        return prompt;
    }
};

void cb_on_listening(void*, uint16_t bound_port) {
    std::fprintf(stderr, "accord-engine-llamacpp: listening on port %u\n", static_cast<unsigned>(bound_port));
    std::fflush(stderr);
}

int cb_on_forward(void* raw_ctx,
                  const acrd_forward_view_t* req,
                  float* out_hidden_f32,
                  size_t out_hidden_cap,
                  uint32_t* out_rows,
                  uint32_t* out_new_pos,
                  char* err_buf,
                  size_t err_cap) {
    auto* w = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!w || !req || !out_rows || !out_new_pos) {
            throw std::runtime_error("on_forward received null argument");
        }
        if (req->slot_id != 0) {
            throw std::runtime_error("unsupported slot_id " + std::to_string(req->slot_id) + " (max_slots=1)");
        }
        if (req->n_tokens == 0) {
            w->tap_captured_rows = 0;
            *out_rows = 0;
            *out_new_pos = w->cur_pos;
            return 0;
        }
        if (!w->is_first_stage && req->row_width != w->row_width) {
            throw std::runtime_error("row_width mismatch: got " + std::to_string(req->row_width) +
                                     ", expected " + std::to_string(w->row_width));
        }

        const llama_seq_id seq_id = static_cast<llama_seq_id>(req->slot_id);
        w->prepare_pos(seq_id, req->position, req->rollback_tokens);

        const bool no_hidden_out = (req->op_flags & ACRD_OP_FLAG_NO_HIDDEN_OUT) != 0;
        const bool tail_reduce = !no_hidden_out && ((req->op_flags & ACRD_OP_FLAG_TAIL_REDUCE) != 0);
        const uint32_t expected_out_rows = (!w->is_final_stage && !no_hidden_out)
            ? (tail_reduce ? 1u : req->n_tokens)
            : 0u;
        float* dst = (expected_out_rows > 0) ? out_hidden_f32 : nullptr;
        if (expected_out_rows > 0) {
            const size_t needed = static_cast<size_t>(expected_out_rows) * static_cast<size_t>(w->row_width);
            if (!dst || needed > out_hidden_cap) {
                throw std::runtime_error("out_hidden_f32 buffer missing or capacity exceeded in on_forward");
            }
        }

        WorkerCtx::convert_remote_taps(req->remote_taps, req->n_remote_taps, w->remote_tap_slices);

        w->run_chunked_decode(
            seq_id,
            req->position,
            req->n_tokens,
            req->token_ids,
            req->hidden_in_f32,
            /*output_all=*/(!w->is_final_stage && dst != nullptr && !tail_reduce),
            /*output_last_only=*/(!w->is_final_stage && dst != nullptr && tail_reduce),
            dst,
            /*capture_taps=*/(!w->is_final_stage && !w->owned_tap_layers.empty()),
            /*drafter_feed=*/(w->is_final_stage
                                  ? WorkerCtx::DrafterChunkFeed::AllChunks
                                  : WorkerCtx::DrafterChunkFeed::None),
            &w->remote_tap_slices,
            nullptr,
            nullptr,
            /*capture_head_local_taps=*/(w->head_output && w->drafter.needs_head_local_taps()));

        *out_rows = expected_out_rows;
        *out_new_pos = w->cur_pos;
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_forward");
        return 1;
    }
}

int cb_on_collect_taps(void* raw_ctx,
                       const acrd_forward_view_t* req,
                       const acrd_tap_out_t** out_taps,
                       size_t* out_n_taps,
                       char* err_buf,
                       size_t err_cap) {
    auto* w = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!w || !req || !out_taps || !out_n_taps) {
            throw std::runtime_error("on_collect_taps received null argument");
        }
        if (w->is_final_stage || w->owned_tap_layers.empty() || req->n_tokens == 0) {
            *out_taps = nullptr;
            *out_n_taps = 0;
            return 0;
        }
        if (w->tap_captured_rows != req->n_tokens) {
            throw std::runtime_error(
                "on_collect_taps row count mismatch: captured " +
                std::to_string(w->tap_captured_rows) + ", expected " +
                std::to_string(req->n_tokens));
        }
        const size_t expected_floats =
            static_cast<size_t>(req->n_tokens) * static_cast<size_t>(w->hidden_dim);
        w->tap_outs.resize(w->owned_tap_layers.size());
        for (size_t i = 0; i < w->owned_tap_layers.size(); ++i) {
            if (i >= w->tap_storage.size() || w->tap_storage[i].size() < expected_floats) {
                throw std::runtime_error(
                    "on_collect_taps storage underflow for tap layer " +
                    std::to_string(w->owned_tap_layers[i]));
            }
            acrd_tap_out_t desc{};
            desc.layer_id = w->owned_tap_layers[i];
            desc.tap_order = 0u; // TapOrder::PostLayer
            desc._pad0 = 0u;
            desc._pad1 = 0u;
            desc.tap_width = w->hidden_dim;
            desc.n_rows = req->n_tokens;
            desc.data_f32 = w->tap_storage[i].data();
            w->tap_outs[i] = desc;
        }
        *out_taps = w->tap_outs.data();
        *out_n_taps = w->tap_outs.size();
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_collect_taps");
        return 1;
    }
}

int cb_on_stage_output_step(void* raw_ctx,
                            const acrd_forward_view_t* req,
                            const acrd_sampling_params_t* sampling,
                            uint32_t max_draft_tokens,
                            acrd_output_step_result_t* out_res,
                            char* err_buf,
                            size_t err_cap) {
    auto* w = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!w || !req || !sampling || !out_res) {
            throw std::runtime_error("on_stage_output_step received null argument");
        }
        if (!w->has_output_head()) {
            throw std::runtime_error("StageOutputStep called on stage without output head");
        }
        if (req->slot_id != 0) {
            throw std::runtime_error("unsupported slot_id " + std::to_string(req->slot_id) + " (max_slots=1)");
        }
        if (req->n_tokens == 0) {
            throw std::runtime_error("StageOutputStep n_tokens == 0");
        }

        const llama_seq_id seq_id = static_cast<llama_seq_id>(req->slot_id);
        const bool need_penalty_hist = (sampling->repeat_penalty > 0.0f && sampling->repeat_penalty != 1.0f);
        w->scratch_hist.clear();
        if (need_penalty_hist && sampling->recent_tokens && sampling->n_recent > 0) {
            w->scratch_hist.reserve(sampling->n_recent + req->n_tokens);
            for (size_t i = 0; i < sampling->n_recent; ++i) {
                w->scratch_hist.push_back(static_cast<llama_token>(sampling->recent_tokens[i]));
            }
        }

        w->emitted_pieces.clear();
        w->emitted_items.clear();
        w->next_window.clear();
        WorkerCtx::convert_remote_taps(req->remote_taps, req->n_remote_taps, w->remote_tap_slices);

        const bool prefill_final = (req->op_flags & ACRD_OP_FLAG_PREFILL_FINAL) != 0;
        const bool no_hidden_out = (req->op_flags & ACRD_OP_FLAG_NO_HIDDEN_OUT) != 0;
        const bool tail_reduce = (req->op_flags & ACRD_OP_FLAG_TAIL_REDUCE) != 0;
        const uint32_t n = req->n_tokens;
        uint32_t accepted_count = 0;
        uint32_t upstream_rollback = 0;
        uint32_t reported_committed_pos = w->cur_pos;

        if (w->head_output) {
            // In HeadOutput mode, Stage 0 has ALREADY executed ForwardWindow / PrefillChunk for
            // [req->position .. req->position + n). Never call prepare_pos here (which would wipe
            // Stage 0's just-computed KV/recurrent state).
            // During overlapped prefill, Stage 0 may already be ahead on chunk k+1 when
            // StageOutputStep(chunk k, OP_FLAG_NO_HIDDEN_OUT) arrives; validate bounds accordingly
            // and consume chunk k's local DFlash2 taps from the strict FIFO queue.
            if (req->rollback_tokens != 0) {
                throw std::runtime_error(
                    "HeadOutput StageOutputStep requires rollback_tokens == 0 (got " +
                    std::to_string(req->rollback_tokens) + ")");
            }
            const bool is_overlapped_feed = no_hidden_out && !prefill_final;
            const uint32_t step_end_pos = accord_llama_wrapper::validate_head_output_step_position(
                w->cur_pos, req->position, n, is_overlapped_feed);
            const bool is_mtp_drafter =
                w->drafter.is_active() && (w->drafter.is_mtp() || w->drafter.is_ext_mtp());
            const accord_llama_dflash2::TapSlice* rt_ptr =
                w->remote_tap_slices.empty() ? nullptr : w->remote_tap_slices.data();
            const size_t rt_n = w->remote_tap_slices.size();

            accord_llama_wrapper::HeadLocalTapChunk popped_local_taps;
            w->local_tap_slices.clear();
            const accord_llama_dflash2::LocalTapSlice* lt_ptr = nullptr;
            size_t lt_n = 0;
            if (w->drafter.needs_head_local_taps()) {
                popped_local_taps = w->head_local_taps.pop_exact(req->position, n);
                w->local_tap_slices.reserve(popped_local_taps.layers.size());
                for (const auto& layer : popped_local_taps.layers) {
                    w->local_tap_slices.push_back(accord_llama_dflash2::LocalTapSlice{
                        layer.lid,
                        layer.tap_width,
                        popped_local_taps.n_tokens,
                        layer.data.data(),
                    });
                }
                lt_ptr = w->local_tap_slices.empty() ? nullptr : w->local_tap_slices.data();
                lt_n = w->local_tap_slices.size();
            }

            auto require_hidden_in = [&]() {
                if (!req->hidden_in_f32) {
                    throw std::runtime_error("HeadOutput StageOutputStep requires hidden_in_f32");
                }
                if (req->row_width != w->row_width) {
                    throw std::runtime_error(
                        "row_width mismatch: got " + std::to_string(req->row_width) +
                        ", expected " + std::to_string(w->row_width));
                }
            };

            if (is_overlapped_feed) {
                // Intermediate prefill drafter-feed or FinalizeTurn 1-token flush feed (no sampling).
                if (w->drafter.is_active()) {
                    if (is_mtp_drafter) {
                        require_hidden_in();
                        uint32_t off = 0;
                        while (off < n) {
                            const uint32_t chunk = std::min<uint32_t>(n - off, w->head_output_n_batch);
                            w->run_head_output_eval(
                                seq_id,
                                req->position + off,
                                chunk,
                                req->hidden_in_f32 + static_cast<size_t>(off) * w->row_width,
                                /*output_all=*/false,
                                /*output_last_only=*/false);
                            w->drafter.on_prefill_chunk(
                                seq_id,
                                req->position + off,
                                chunk,
                                req->token_ids ? (req->token_ids + off) : nullptr);
                            off += chunk;
                        }
                    } else {
                        w->drafter.on_prefill_chunk(
                            seq_id, req->position, n, req->token_ids, rt_ptr, rt_n, lt_ptr, lt_n);
                    }
                }
                reported_committed_pos = step_end_pos;
            } else if (prefill_final) {
                require_hidden_in();
                if (tail_reduce) {
                    if (is_mtp_drafter && n > 1) {
                        throw std::runtime_error(
                            "HeadOutput OP_FLAG_TAIL_REDUCE with n_tokens > 1 is incompatible with MTP drafter");
                    }
                    // hidden_in_f32 carries 1 row (final token n - 1); token_ids and remote_taps carry n rows.
                    w->run_head_output_eval(
                        seq_id,
                        req->position + n - 1,
                        1,
                        req->hidden_in_f32,
                        /*output_all=*/true,
                        /*output_last_only=*/false);

                    const llama_token t0 = w->sample_at(0, sampling, w->scratch_hist, 0);
                    const bool eos = w->is_eos(t0);
                    w->emitted_pieces.push_back(eos ? std::string() : w->decode_piece(t0));
                    w->emitted_items.push_back(acrd_emitted_token_t{
                        static_cast<uint32_t>(t0),
                        eos ? static_cast<uint8_t>(ACRD_TOKEN_FLAG_EOS) : static_cast<uint8_t>(0u),
                        nullptr,
                        0,
                    });
                    if (!eos) {
                        w->next_window.push_back(static_cast<uint32_t>(t0));
                        if (w->drafter.is_active()) {
                            w->drafter.propose_after_prefill(
                                seq_id, req->position, n, req->token_ids,
                                t0, max_draft_tokens, w->next_window, rt_ptr, rt_n, lt_ptr, lt_n);
                        }
                    } else if (w->drafter.is_active()) {
                        w->drafter.on_prefill_chunk(
                            seq_id, req->position, n, req->token_ids, rt_ptr, rt_n, lt_ptr, lt_n);
                    }
                } else if (is_mtp_drafter) {
                    uint32_t off = 0;
                    uint32_t last_off = 0;
                    uint32_t last_len = 0;
                    while (off < n) {
                        const uint32_t chunk = std::min<uint32_t>(n - off, w->head_output_n_batch);
                        const bool is_last_chunk = (off + chunk == n);
                        w->run_head_output_eval(
                            seq_id,
                            req->position + off,
                            chunk,
                            req->hidden_in_f32 + static_cast<size_t>(off) * w->row_width,
                            /*output_all=*/false,
                            /*output_last_only=*/is_last_chunk);
                        if (!is_last_chunk) {
                            w->drafter.on_prefill_chunk(
                                seq_id,
                                req->position + off,
                                chunk,
                                req->token_ids ? (req->token_ids + off) : nullptr);
                        }
                        last_off = off;
                        last_len = chunk;
                        off += chunk;
                    }
                    const llama_token t0 = w->sample_at(-1, sampling, w->scratch_hist, 0);
                    const bool eos = w->is_eos(t0);
                    w->emitted_pieces.push_back(eos ? std::string() : w->decode_piece(t0));
                    w->emitted_items.push_back(acrd_emitted_token_t{
                        static_cast<uint32_t>(t0),
                        eos ? static_cast<uint8_t>(ACRD_TOKEN_FLAG_EOS) : static_cast<uint8_t>(0u),
                        nullptr,
                        0,
                    });
                    const uint32_t* last_toks = req->token_ids ? (req->token_ids + last_off) : nullptr;
                    if (!eos) {
                        w->next_window.push_back(static_cast<uint32_t>(t0));
                        w->drafter.propose_after_prefill(
                            seq_id, req->position + last_off, last_len, last_toks,
                            t0, max_draft_tokens, w->next_window);
                    } else {
                        w->drafter.on_prefill_chunk(
                            seq_id, req->position + last_off, last_len, last_toks);
                    }
                } else {
                    // Non-MTP full-hidden PREFILL_FINAL: only the final hidden row (n - 1) needs logits.
                    w->run_head_output_eval(
                        seq_id,
                        req->position + n - 1,
                        1,
                        req->hidden_in_f32 + static_cast<size_t>(n - 1) * w->row_width,
                        /*output_all=*/true,
                        /*output_last_only=*/false);

                    const llama_token t0 = w->sample_at(0, sampling, w->scratch_hist, 0);
                    const bool eos = w->is_eos(t0);
                    w->emitted_pieces.push_back(eos ? std::string() : w->decode_piece(t0));
                    w->emitted_items.push_back(acrd_emitted_token_t{
                        static_cast<uint32_t>(t0),
                        eos ? static_cast<uint8_t>(ACRD_TOKEN_FLAG_EOS) : static_cast<uint8_t>(0u),
                        nullptr,
                        0,
                    });
                    if (!eos) {
                        w->next_window.push_back(static_cast<uint32_t>(t0));
                        if (w->drafter.is_active()) {
                            w->drafter.propose_after_prefill(
                                seq_id, req->position, n, req->token_ids,
                                t0, max_draft_tokens, w->next_window, rt_ptr, rt_n, lt_ptr, lt_n);
                        }
                    } else if (w->drafter.is_active()) {
                        w->drafter.on_prefill_chunk(
                            seq_id, req->position, n, req->token_ids, rt_ptr, rt_n, lt_ptr, lt_n);
                    }
                }
                reported_committed_pos = w->cur_pos;
            } else if (n == 1) {
                require_hidden_in();
                w->run_head_output_eval(
                    seq_id, req->position, 1, req->hidden_in_f32,
                    /*output_all=*/true, /*output_last_only=*/false);

                const llama_token tok = w->sample_at(0, sampling, w->scratch_hist, 0);
                const bool eos = w->is_eos(tok);
                w->emitted_pieces.push_back(eos ? std::string() : w->decode_piece(tok));
                w->emitted_items.push_back(acrd_emitted_token_t{
                    static_cast<uint32_t>(tok),
                    eos ? static_cast<uint8_t>(ACRD_TOKEN_FLAG_EOS) : static_cast<uint8_t>(0u),
                    nullptr,
                    0,
                });
                if (!eos) {
                    w->next_window.push_back(static_cast<uint32_t>(tok));
                }
                if (w->drafter.is_active()) {
                    w->drafter.on_verify_and_propose(
                        seq_id, req->position, 1, req->token_ids,
                        /*kept=*/1, /*accepted_count=*/0, /*stopped_eos=*/eos,
                        tok, max_draft_tokens, w->next_window, rt_ptr, rt_n, lt_ptr, lt_n);
                }
                reported_committed_pos = w->cur_pos;
            } else {
                require_hidden_in();
                if (n > w->max_window || n > w->head_output_n_batch) {
                    throw std::runtime_error(
                        "HeadOutput verify window n_tokens (" + std::to_string(n) +
                        ") exceeds limit (max_window=" + std::to_string(w->max_window) +
                        ", head_output_n_batch=" + std::to_string(w->head_output_n_batch) + ")");
                }
                w->run_head_output_eval(
                    seq_id, req->position, n, req->hidden_in_f32,
                    /*output_all=*/true, /*output_last_only=*/false);

                uint32_t kept = 1;
                llama_token bonus = 0;
                bool stopped_eos = false;
                w->emitted_pieces.reserve(n);
                w->emitted_items.reserve(n);

                for (uint32_t i = 0; i < n; ++i) {
                    const llama_token tok = w->sample_at(
                        static_cast<int32_t>(i), sampling, w->scratch_hist, static_cast<uint64_t>(i));
                    const bool eos = w->is_eos(tok);
                    w->emitted_pieces.push_back(eos ? std::string() : w->decode_piece(tok));
                    w->emitted_items.push_back(acrd_emitted_token_t{
                        static_cast<uint32_t>(tok),
                        eos ? static_cast<uint8_t>(ACRD_TOKEN_FLAG_EOS) : static_cast<uint8_t>(0u),
                        nullptr,
                        0,
                    });
                    if (need_penalty_hist) {
                        w->scratch_hist.push_back(tok);
                    }

                    if (eos) {
                        bonus = tok;
                        kept = i + 1;
                        stopped_eos = true;
                        break;
                    }
                    if (i + 1 < n && req->token_ids && static_cast<uint32_t>(tok) == req->token_ids[i + 1]) {
                        ++accepted_count;
                        kept = i + 2;
                        continue;
                    }
                    bonus = tok;
                    kept = i + 1;
                    break;
                }

                if (!stopped_eos && kept > n) {
                    kept = n;
                    bonus = static_cast<llama_token>(w->emitted_items.back().token_id);
                }

                // Immediately roll back Stage 0's own KV/recurrent cache for rejected tokens [kept .. n).
                if (kept < n) {
                    llama_memory_t mem = llama_get_memory(w->ctx.get());
                    if (mem && !llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(req->position + kept), -1)) {
                        throw std::runtime_error(
                            "HeadOutput Stage 0 verify rollback failed at pos " +
                            std::to_string(req->position + kept));
                    }
                }
                w->cur_pos = req->position + kept;
                upstream_rollback = n - kept;
                if (!stopped_eos) {
                    w->next_window.push_back(static_cast<uint32_t>(bonus));
                }
                if (w->drafter.is_active()) {
                    w->drafter.on_verify_and_propose(
                        seq_id, req->position, n, req->token_ids,
                        kept, accepted_count, stopped_eos,
                        bonus, max_draft_tokens, w->next_window, rt_ptr, rt_n, lt_ptr, lt_n);
                }
                reported_committed_pos = w->cur_pos;
            }
        } else {
            if (!w->is_first_stage && req->row_width != w->row_width) {
                throw std::runtime_error("row_width mismatch: got " + std::to_string(req->row_width) +
                                         ", expected " + std::to_string(w->row_width));
            }
            w->prepare_pos(seq_id, req->position, req->rollback_tokens);

            if (prefill_final) {
                uint32_t last_off = 0;
                uint32_t last_len = 0;
                w->run_chunked_decode(
                    seq_id,
                    req->position,
                    n,
                    req->token_ids,
                    req->hidden_in_f32,
                    /*output_all=*/false,
                    /*output_last_only=*/true,
                    nullptr,
                    /*capture_taps=*/false,
                    WorkerCtx::DrafterChunkFeed::PrefixOnly,
                    &w->remote_tap_slices,
                    &last_off,
                    &last_len);

                const llama_token t0 = w->sample_at(-1, sampling, w->scratch_hist, 0);
                const bool eos = w->is_eos(t0);
                w->emitted_pieces.push_back(eos ? std::string() : w->decode_piece(t0));
                w->emitted_items.push_back(acrd_emitted_token_t{
                    static_cast<uint32_t>(t0),
                    eos ? static_cast<uint8_t>(ACRD_TOKEN_FLAG_EOS) : static_cast<uint8_t>(0u),
                    nullptr,
                    0,
                });

                const accord_llama_dflash2::TapSlice* last_rt_ptr = nullptr;
                size_t last_rt_n = 0;
                if (w->drafter.is_dflash2() && !w->remote_tap_slices.empty()) {
                    WorkerCtx::slice_remote_taps(w->remote_tap_slices, last_off, last_len, w->chunk_tap_slices);
                    last_rt_ptr = w->chunk_tap_slices.data();
                    last_rt_n = w->chunk_tap_slices.size();
                }
                const uint32_t* last_toks = req->token_ids ? (req->token_ids + last_off) : nullptr;

                if (!eos) {
                    w->next_window.push_back(static_cast<uint32_t>(t0));
                    if (w->drafter.is_active()) {
                        w->drafter.propose_after_prefill(
                            seq_id, req->position + last_off, last_len, last_toks,
                            t0, max_draft_tokens, w->next_window, last_rt_ptr, last_rt_n);
                    }
                } else if (w->drafter.is_active()) {
                    w->drafter.on_prefill_chunk(
                        seq_id, req->position + last_off, last_len, last_toks, last_rt_ptr, last_rt_n);
                }
            } else if (n == 1) {
                w->run_chunked_decode(
                    seq_id,
                    req->position,
                    1,
                    req->token_ids,
                    req->hidden_in_f32,
                    /*output_all=*/true,
                    /*output_last_only=*/false,
                    nullptr);

                const llama_token tok = w->sample_at(0, sampling, w->scratch_hist, 0);
                const bool eos = w->is_eos(tok);
                w->emitted_pieces.push_back(eos ? std::string() : w->decode_piece(tok));
                w->emitted_items.push_back(acrd_emitted_token_t{
                    static_cast<uint32_t>(tok),
                    eos ? static_cast<uint8_t>(ACRD_TOKEN_FLAG_EOS) : static_cast<uint8_t>(0u),
                    nullptr,
                    0,
                });
                if (!eos) {
                    w->next_window.push_back(static_cast<uint32_t>(tok));
                }
                if (w->drafter.is_active()) {
                    w->drafter.on_verify_and_propose(
                        seq_id, req->position, 1, req->token_ids,
                        /*kept=*/1, /*accepted_count=*/0, /*stopped_eos=*/eos,
                        tok, max_draft_tokens, w->next_window,
                        w->remote_tap_slices.empty() ? nullptr : w->remote_tap_slices.data(),
                        w->remote_tap_slices.size());
                }
            } else {
                if (n > w->n_batch) {
                    throw std::runtime_error("verify window n_tokens (" + std::to_string(n) +
                                             ") exceeds n_batch (" + std::to_string(w->n_batch) + ")");
                }
                w->run_chunked_decode(
                    seq_id,
                    req->position,
                    n,
                    req->token_ids,
                    req->hidden_in_f32,
                    /*output_all=*/true,
                    /*output_last_only=*/false,
                    nullptr);

                uint32_t kept = 1;
                llama_token bonus = 0;
                bool stopped_eos = false;
                w->emitted_pieces.reserve(n);
                w->emitted_items.reserve(n);

                for (uint32_t i = 0; i < n; ++i) {
                    const llama_token tok = w->sample_at(
                        static_cast<int32_t>(i), sampling, w->scratch_hist, static_cast<uint64_t>(i));
                    const bool eos = w->is_eos(tok);
                    w->emitted_pieces.push_back(eos ? std::string() : w->decode_piece(tok));
                    w->emitted_items.push_back(acrd_emitted_token_t{
                        static_cast<uint32_t>(tok),
                        eos ? static_cast<uint8_t>(ACRD_TOKEN_FLAG_EOS) : static_cast<uint8_t>(0u),
                        nullptr,
                        0,
                    });
                    if (need_penalty_hist) {
                        w->scratch_hist.push_back(tok);
                    }

                    if (eos) {
                        bonus = tok;
                        kept = i + 1;
                        stopped_eos = true;
                        break;
                    }
                    if (i + 1 < n && req->token_ids && static_cast<uint32_t>(tok) == req->token_ids[i + 1]) {
                        ++accepted_count;
                        kept = i + 2;
                        continue;
                    }
                    bonus = tok;
                    kept = i + 1;
                    break;
                }

                if (!stopped_eos && kept > n) {
                    kept = n;
                    bonus = static_cast<llama_token>(w->emitted_items.back().token_id);
                }

                if (kept < n) {
                    llama_memory_t mem = llama_get_memory(w->ctx.get());
                    if (mem && !llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(req->position + kept), -1)) {
                        throw std::runtime_error("local verify rollback failed at pos " +
                                                 std::to_string(req->position + kept));
                    }
                }
                w->cur_pos = req->position + kept;
                upstream_rollback = n - kept;
                if (!stopped_eos) {
                    w->next_window.push_back(static_cast<uint32_t>(bonus));
                }
                if (w->drafter.is_active()) {
                    w->drafter.on_verify_and_propose(
                        seq_id, req->position, n, req->token_ids,
                        kept, accepted_count, stopped_eos,
                        bonus, max_draft_tokens, w->next_window,
                        w->remote_tap_slices.empty() ? nullptr : w->remote_tap_slices.data(),
                        w->remote_tap_slices.size());
                }
            }
            reported_committed_pos = w->cur_pos;
        }

        // Refresh piece_utf8 pointers AFTER all vector push_backs so reallocations cannot dangle.
        for (size_t i = 0; i < w->emitted_items.size(); ++i) {
            w->emitted_items[i].piece_utf8 = reinterpret_cast<const uint8_t*>(w->emitted_pieces[i].data());
            w->emitted_items[i].piece_len = w->emitted_pieces[i].size();
        }

        out_res->new_committed_pos = reported_committed_pos;
        out_res->accepted_count = accepted_count;
        out_res->upstream_rollback_tokens = upstream_rollback;
        out_res->emitted = w->emitted_items.empty() ? nullptr : w->emitted_items.data();
        out_res->emitted_count = w->emitted_items.size();
        out_res->next_window_tokens = w->next_window.empty() ? nullptr : w->next_window.data();
        out_res->next_window_len = w->next_window.size();
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_stage_output_step");
        return 1;
    }
}

int cb_on_finalize_turn(void* raw_ctx,
                        uint16_t slot_id,
                        uint32_t expected_pos,
                        uint32_t pending_token,
                        const float* pending_hidden_f32,
                        float* out_hidden_f32,
                        size_t out_hidden_cap,
                        uint8_t* out_flushed,
                        uint32_t* out_final_pos,
                        char* err_buf,
                        size_t err_cap) {
    auto* w = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!w || !out_flushed || !out_final_pos) {
            throw std::runtime_error("on_finalize_turn received null argument");
        }
        if (slot_id != 0) {
            throw std::runtime_error("unsupported slot_id " + std::to_string(slot_id) + " (max_slots=1)");
        }
        const llama_seq_id seq_id = static_cast<llama_seq_id>(slot_id);
        llama_memory_t mem = llama_get_memory(w->ctx.get());
        if (mem) {
            const llama_pos cur_max = llama_memory_seq_pos_max(mem, seq_id);
            if (cur_max >= static_cast<llama_pos>(expected_pos)) {
                if (!llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(expected_pos), -1)) {
                    throw std::runtime_error("FinalizeTurn rollback failed at pos " +
                                             std::to_string(expected_pos));
                }
            }
        }

        *out_flushed = 0;
        if (pending_token != kNoPendingToken) {
            if (!w->is_first_stage && !pending_hidden_f32) {
                throw std::runtime_error("FinalizeTurn flush on non-first stage requires pending_hidden_f32");
            }
            const uint32_t tok = pending_token;
            float* dst = w->is_final_stage ? nullptr : out_hidden_f32;
            if (!w->is_final_stage) {
                const size_t needed = static_cast<size_t>(w->row_width);
                if (!dst || needed > out_hidden_cap) {
                    throw std::runtime_error("out_hidden_f32 buffer missing or capacity exceeded in on_finalize_turn");
                }
            }
            w->run_chunked_decode(
                seq_id,
                expected_pos,
                1,
                &tok,
                pending_hidden_f32,
                /*output_all=*/!w->is_final_stage,
                /*output_last_only=*/(w->is_final_stage && w->drafter.is_mtp()),
                dst);
            *out_flushed = 1;
        } else {
            w->cur_pos = expected_pos;
        }

        if (mem) {
            const llama_pos pmax = llama_memory_seq_pos_max(mem, seq_id);
            w->cur_pos = (pmax >= 0) ? static_cast<uint32_t>(pmax + 1) : 0u;
        }
        if (w->drafter.is_active()) {
            const bool drafter_flushed = (*out_flushed != 0) && !w->head_output;
            w->drafter.on_finalize_turn(
                seq_id, expected_pos, pending_token,
                /*flushed_one=*/drafter_flushed,
                nullptr, 0);
        }
        w->head_local_taps.clear();
        *out_final_pos = w->cur_pos;
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_finalize_turn");
        return 1;
    }
}

int cb_on_reset(void* raw_ctx,
                uint16_t slot_id,
                uint8_t clear_snaps,
                char* err_buf,
                size_t err_cap) {
    auto* w = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!w) throw std::runtime_error("on_reset received null ctx");
        llama_memory_t mem = llama_get_memory(w->ctx.get());
        if (mem) {
            if (slot_id == ACRD_RESET_ALL_SLOTS) {
                llama_memory_clear(mem, true);
            } else {
                llama_memory_seq_rm(mem, static_cast<llama_seq_id>(slot_id), -1, -1);
            }
        }
        w->cur_pos = 0;
        w->head_local_taps.clear();
        w->cached_penalty_history.clear();
        w->cached_penalty_history_valid = false;
        if (w->drafter.is_active()) {
            w->drafter.on_reset(static_cast<llama_seq_id>(slot_id), slot_id == ACRD_RESET_ALL_SLOTS);
        }
        if (clear_snaps) {
            w->snaps.clear();
            w->snap_bytes_used = 0;
        }
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_reset");
        return 1;
    }
}

int cb_on_save_state(void* raw_ctx,
                     uint16_t slot_id,
                     uint64_t snap_id,
                     const uint8_t prefix_hash[32],
                     uint64_t ram_budget_bytes,
                     uint64_t* out_used_bytes,
                     uint8_t* out_saved,
                     char* err_buf,
                     size_t err_cap) {
    auto* w = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!w || !prefix_hash || !out_used_bytes || !out_saved) {
            throw std::runtime_error("on_save_state received null argument");
        }
        if (ram_budget_bytes == 0 || slot_id != 0) {
            *out_used_bytes = w->snap_bytes_used;
            *out_saved = 0;
            return 0;
        }
        const llama_seq_id seq_id = static_cast<llama_seq_id>(slot_id);
        // Ensure all queued GPU work has completed before snapshotting sequence memory (including rs_replay).
        llama_synchronize(w->ctx.get());
        const size_t need = llama_state_seq_get_size(w->ctx.get(), seq_id);
        if (need == 0 || static_cast<uint64_t>(need) > ram_budget_bytes) {
            *out_used_bytes = w->snap_bytes_used;
            *out_saved = 0;
            return 0;
        }

        auto evict_lru_until_fits = [&](uint64_t add_bytes) {
            while (!w->snaps.empty() && w->snap_bytes_used + add_bytes > ram_budget_bytes) {
                auto victim = accord_llama_wrapper::find_lru_map_victim(w->snaps);
                if (victim == w->snaps.end()) break;
                w->snap_bytes_used -= victim->second.total_bytes();
                w->snaps.erase(victim);
            }
        };

        if (auto it = w->snaps.find(snap_id); it != w->snaps.end()) {
            w->snap_bytes_used -= it->second.total_bytes();
            w->snaps.erase(it);
        }
        evict_lru_until_fits(static_cast<uint64_t>(need));

        SavedSnap snap;
        snap.pos = w->cur_pos;
        std::memcpy(snap.prefix_hash, prefix_hash, 32);
        // Default-initialized allocation avoids zero-filling hundreds of MiB before overwrite.
        snap.data.reset(new uint8_t[need]);
        const size_t written = llama_state_seq_get_data(w->ctx.get(), snap.data.get(), need, seq_id);
        if (written == 0) {
            *out_used_bytes = w->snap_bytes_used;
            *out_saved = 0;
            return 0;
        }
        snap.data_size = written;
        const uint64_t drafter_budget =
            (ram_budget_bytes > static_cast<uint64_t>(written))
                ? (ram_budget_bytes - static_cast<uint64_t>(written))
                : 0ull;
        if (w->drafter.is_active() && drafter_budget > 0ull) {
            (void) w->drafter.save_snap(seq_id, drafter_budget, snap.drafter_snap);
            if (snap.total_bytes() > ram_budget_bytes) {
                snap.drafter_snap = accord_llama_drafter::DrafterSnap{};
            }
        }
        evict_lru_until_fits(snap.total_bytes());
        snap.last_access_seq = ++w->snap_access_clock;
        w->snap_bytes_used += snap.total_bytes();
        w->snaps.emplace(snap_id, std::move(snap));

        *out_used_bytes = w->snap_bytes_used;
        *out_saved = 1;
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_save_state");
        return 1;
    }
}

int cb_on_restore_state(void* raw_ctx,
                        uint16_t slot_id,
                        uint64_t snap_id,
                        const uint8_t expected_prefix_hash[32],
                        uint32_t* out_pos,
                        uint8_t* out_restored,
                        char* err_buf,
                        size_t err_cap) {
    auto* w = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!w || !expected_prefix_hash || !out_pos || !out_restored) {
            throw std::runtime_error("on_restore_state received null argument");
        }
        if (slot_id != 0) {
            *out_pos = w->cur_pos;
            *out_restored = 0;
            return 0;
        }
        auto it = w->snaps.find(snap_id);
        if (it == w->snaps.end() ||
            std::memcmp(it->second.prefix_hash, expected_prefix_hash, 32) != 0) {
            *out_pos = w->cur_pos;
            *out_restored = 0;
            return 0;
        }

        const llama_seq_id seq_id = static_cast<llama_seq_id>(slot_id);
        llama_memory_t mem = llama_get_memory(w->ctx.get());
        if (mem) {
            llama_memory_seq_rm(mem, seq_id, -1, -1);
        }
        SavedSnap& snap = it->second;
        const size_t read = llama_state_seq_set_data(w->ctx.get(), snap.data.get(), snap.data_size, seq_id);
        if (read == 0) {
            w->cur_pos = 0;
            *out_pos = 0;
            *out_restored = 0;
            return 0;
        }
        snap.last_access_seq = ++w->snap_access_clock;

        if (mem) {
            const llama_pos pmax = llama_memory_seq_pos_max(mem, seq_id);
            w->cur_pos = (pmax >= 0) ? static_cast<uint32_t>(pmax + 1) : snap.pos;
        } else {
            w->cur_pos = snap.pos;
        }
        if (w->drafter.is_active()) {
            w->drafter.restore_snap(seq_id, snap.drafter_snap, w->cur_pos);
        }
        w->head_local_taps.clear();
        *out_pos = w->cur_pos;
        *out_restored = 1;
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_restore_state");
        return 1;
    }
}

bool prompt_ends_with_open_think(const std::string& p) noexcept {
    size_t end = p.size();
    while (end > 0 &&
           (p[end - 1] == ' ' || p[end - 1] == '\t' ||
            p[end - 1] == '\r' || p[end - 1] == '\n')) {
        --end;
    }
    constexpr char kTag[] = "<think>";
    constexpr size_t kTagLen = sizeof(kTag) - 1;
    return end >= kTagLen && p.compare(end - kTagLen, kTagLen, kTag) == 0;
}

int cb_on_chat_prepare_json(void* raw_ctx,
                            const char* req_json,
                            size_t req_len,
                            char* rsp_buf,
                            size_t rsp_cap,
                            size_t* out_rsp_len,
                            char* err_buf,
                            size_t err_cap) {
    auto* w = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!w || !req_json || !rsp_buf || !out_rsp_len) {
            throw std::runtime_error("on_chat_prepare_json received null argument");
        }
        if (!w->vocab) {
            throw std::runtime_error("GGUF vocabulary unavailable for LeaderChatPrepare");
        }

        std::vector<ChatMsg> msgs;
        int enable_thinking = -1;
        parse_chat_prepare_req(req_json, req_len, msgs, enable_thinking);

        bool used_tmpl = false;
        std::string prompt;
        (void) w->try_format_chat_prompt(
            msgs, enable_thinking, /*add_ass=*/true,
            WorkerCtx::ChatTemplatePath::Auto, prompt, &used_tmpl);

        auto tokenize_with_same_flags = [&](const std::string& text,
                                            std::vector<llama_token>& out_ids,
                                            std::string& out_err) -> bool {
            out_ids.clear();
            if (text.empty()) {
                out_err = "LeaderChatPrepare encoded empty prompt_ids";
                return false;
            }
            const int32_t n_tok = llama_tokenize(
                w->vocab, text.data(), static_cast<int32_t>(text.size()),
                nullptr, 0, /*add_special=*/true, /*parse_special=*/true);
            if (n_tok == std::numeric_limits<int32_t>::min()) {
                out_err = "llama_tokenize overflow";
                return false;
            }
            const int32_t need = (n_tok < 0) ? -n_tok : n_tok;
            if (need <= 0) {
                out_err = "LeaderChatPrepare encoded empty prompt_ids";
                return false;
            }
            out_ids.resize(static_cast<size_t>(need));
            const int32_t actual = llama_tokenize(
                w->vocab, text.data(), static_cast<int32_t>(text.size()),
                out_ids.data(), need, /*add_special=*/true, /*parse_special=*/true);
            if (actual <= 0) {
                out_ids.clear();
                out_err = "llama_tokenize failed (" + std::to_string(actual) + ")";
                return false;
            }
            out_ids.resize(static_cast<size_t>(actual));
            return true;
        };

        std::vector<llama_token> ids;
        std::string tok_err;
        if (!tokenize_with_same_flags(prompt, ids, tok_err)) {
            throw std::runtime_error(tok_err);
        }

        std::vector<llama_token> gen_suffix_ids;
        std::string no_gen_prompt;
        const auto no_gen_path = used_tmpl
            ? WorkerCtx::ChatTemplatePath::RequireTemplate
            : WorkerCtx::ChatTemplatePath::FallbackOnly;
        if (w->try_format_chat_prompt(
                msgs, enable_thinking, /*add_ass=*/false, no_gen_path, no_gen_prompt) &&
            !no_gen_prompt.empty()) {
            std::vector<llama_token> no_gen_ids;
            std::string no_gen_err;
            if (tokenize_with_same_flags(no_gen_prompt, no_gen_ids, no_gen_err)) {
                gen_suffix_ids = accord_llama_wrapper::extract_generation_suffix_ids(no_gen_ids, ids);
            }
        }

        const bool open_think = prompt_ends_with_open_think(prompt);
        std::string json;
        json.reserve(ids.size() * 8 + gen_suffix_ids.size() * 8 + w->eos_sorted.size() * 8 + 112);
        json += "{\"prompt_ids\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) json.push_back(',');
            json += std::to_string(static_cast<uint32_t>(ids[i]));
        }
        json += "],\"generation_suffix_ids\":[";
        for (size_t i = 0; i < gen_suffix_ids.size(); ++i) {
            if (i > 0) json.push_back(',');
            json += std::to_string(static_cast<uint32_t>(gen_suffix_ids[i]));
        }
        json += "],\"eos_ids\":[";
        for (size_t i = 0; i < w->eos_sorted.size(); ++i) {
            if (i > 0) json.push_back(',');
            json += std::to_string(static_cast<uint32_t>(w->eos_sorted[i]));
        }
        json.push_back(']');
        if (open_think) {
            json += ",\"open_reasoning_close_tag\":\"</think>\"";
        }
        json.push_back('}');

        if (json.size() > rsp_cap) {
            throw std::runtime_error("LeaderChatPrepareRsp exceeds buffer capacity");
        }
        std::memcpy(rsp_buf, json.data(), json.size());
        *out_rsp_len = json.size();
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_chat_prepare_json");
        return 1;
    }
}

// ---------------------------------------------------------------------------
// Device selection & ResourceBox VRAM / MoE fitting
// ---------------------------------------------------------------------------

std::vector<ggml_backend_dev_t> list_gpu_candidates(const std::string& backend) {
    std::vector<ggml_backend_dev_t> discrete;
    std::vector<ggml_backend_dev_t> integrated;
    accord_expert_worker::note_ggml_backends_initialized();
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const std::string dev_backend = reg_name_to_accord_backend(reg ? ggml_backend_reg_name(reg) : nullptr);
        if (backend != "auto" && dev_backend != backend) {
            continue;
        }
        if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU) {
            discrete.push_back(dev);
        } else {
            integrated.push_back(dev);
        }
    }
    std::vector<ggml_backend_dev_t> candidates = std::move(discrete);
    candidates.insert(candidates.end(), integrated.begin(), integrated.end());
    return candidates;
}

std::vector<ggml_backend_dev_t> select_active_gpu_devices(const std::string& backend,
                                                          int device_idx,
                                                          const std::vector<int>& multi_devices) {
    if (backend == "cpu") {
        if (!multi_devices.empty()) {
            throw std::runtime_error("--devices cannot be combined with --backend cpu");
        }
        return {};
    }

    const auto candidates = list_gpu_candidates(backend);
    if (!multi_devices.empty()) {
        if (multi_devices.size() > llama_max_devices()) {
            throw std::runtime_error(
                "requested " + std::to_string(multi_devices.size()) +
                " devices exceeds llama_max_devices() (" + std::to_string(llama_max_devices()) + ")");
        }
        if (candidates.empty()) {
            throw std::runtime_error("no GPU device found for --devices with --backend " + backend);
        }
        std::vector<ggml_backend_dev_t> selected;
        selected.reserve(multi_devices.size());
        std::unordered_set<int> seen;
        for (int idx : multi_devices) {
            if (idx < 0 || static_cast<size_t>(idx) >= candidates.size()) {
                throw std::runtime_error(
                    "requested --devices entry " + std::to_string(idx) +
                    " out of range for --backend " + backend +
                    " (available: " + std::to_string(candidates.size()) + ")");
            }
            if (!seen.insert(idx).second) {
                throw std::runtime_error("duplicate device index in --devices: " + std::to_string(idx));
            }
            selected.push_back(candidates[static_cast<size_t>(idx)]);
        }
        return selected;
    }

    if (device_idx < 0) {
        throw std::runtime_error("invalid --device index: " + std::to_string(device_idx));
    }
    if (candidates.empty()) {
        if (backend == "auto") {
            std::fprintf(stderr, "[accord-wrapper:llamacpp] note: no GPU backend found; falling back to CPU\n");
            std::fflush(stderr);
            return {};
        }
        throw std::runtime_error("no device found for --backend " + backend);
    }
    if (static_cast<size_t>(device_idx) >= candidates.size()) {
        throw std::runtime_error("requested --device " + std::to_string(device_idx) +
                                 " out of range for --backend " + backend +
                                 " (available: " + std::to_string(candidates.size()) + ")");
    }
    return {candidates[static_cast<size_t>(device_idx)]};
}

std::vector<float> compute_multi_gpu_tensor_split(const std::vector<ggml_backend_dev_t>& gpu_devs,
                                                  const std::vector<uint32_t>& device_splits,
                                                  const std::vector<uint64_t>& device_vram_budgets,
                                                  int32_t stage_lo,
                                                  int32_t stage_hi,
                                                  int32_t n_layer_all,
                                                  int effective_ngl) {
    const size_t max_devs = llama_max_devices();
    std::vector<float> splits(max_devs, 0.0f);
    const size_t n = gpu_devs.size();
    if (n < 2) return splits;

    // Validate explicit --device-splits against the stage range regardless of effective_ngl.
    if (!device_splits.empty()) {
        if (device_splits.size() != n - 1) {
            throw std::runtime_error(
                "--device-splits count (" + std::to_string(device_splits.size()) +
                ") must equal --devices count - 1 (" + std::to_string(n - 1) + ")");
        }
        if (stage_hi <= stage_lo) {
            throw std::runtime_error("invalid stage layer span for --device-splits");
        }
        int32_t prev = stage_lo;
        for (size_t i = 0; i < device_splits.size(); ++i) {
            const int32_t b = static_cast<int32_t>(device_splits[i]);
            if (b <= prev || b >= stage_hi) {
                throw std::runtime_error(
                    "--device-splits boundary " + std::to_string(device_splits[i]) +
                    " must be strictly inside (" + std::to_string(prev) + ", " +
                    std::to_string(stage_hi) + ")");
            }
            prev = b;
        }
    }

    auto fill_equal = [&]() {
        const float eq = 1.0f / static_cast<float>(n);
        for (size_t i = 0; i < n; ++i) {
            splits[i] = eq;
        }
        return splits;
    };

    if (effective_ngl <= 0 || n_layer_all < 0) {
        return fill_equal();
    }

    // Match llama-model.cpp LLAMA_SPLIT_MODE_LAYER coordinate space:
    //   i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)
    //   act_gpu_layers = min(n_gpu_layers, n_layer_all + 1)
    //   layer il -> GPU upper_bound(cum_splits, float(il - i_gpu_start) / act_gpu_layers)
    const int32_t i_gpu_start = std::max<int32_t>(n_layer_all + 1 - effective_ngl, 0);
    const int32_t act_gpu_layers = std::min<int32_t>(effective_ngl, n_layer_all + 1);
    if (act_gpu_layers <= 0) {
        return fill_equal();
    }

    const int32_t gpu_lo = std::clamp<int32_t>(std::max<int32_t>(stage_lo, i_gpu_start), 0, stage_hi);
    const int32_t gpu_hi = stage_hi;
    if (gpu_hi <= gpu_lo) {
        return fill_equal();
    }

    std::vector<int32_t> boundaries(n - 1, gpu_lo);
    if (!device_splits.empty()) {
        int32_t prev_b = gpu_lo;
        for (size_t k = 0; k + 1 < n; ++k) {
            const int32_t b = std::clamp<int32_t>(static_cast<int32_t>(device_splits[k]), prev_b, gpu_hi);
            boundaries[k] = b;
            prev_b = b;
        }
    } else {
        std::vector<double> weights(n, 0.0);
        double w_sum = 0.0;
        if (device_vram_budgets.size() == n) {
            for (size_t i = 0; i < n; ++i) {
                weights[i] = static_cast<double>(device_vram_budgets[i]);
                w_sum += weights[i];
            }
        }
        if (w_sum <= 0.0) {
            w_sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                size_t free_b = 0;
                size_t total_b = 0;
                ggml_backend_dev_memory(gpu_devs[i], &free_b, &total_b);
                weights[i] = static_cast<double>(free_b > 0 ? free_b : total_b);
                w_sum += weights[i];
            }
        }
        if (w_sum <= 0.0) {
            for (size_t i = 0; i < n; ++i) {
                weights[i] = 1.0;
            }
            w_sum = static_cast<double>(n);
        }

        const double span = static_cast<double>(gpu_hi - gpu_lo);
        double cum_w = 0.0;
        int32_t prev_b = gpu_lo;
        for (size_t k = 0; k + 1 < n; ++k) {
            cum_w += weights[k];
            const int32_t raw_b = gpu_lo + static_cast<int32_t>(std::llround((cum_w / w_sum) * span));
            const int32_t b = std::clamp<int32_t>(raw_b, prev_b, gpu_hi);
            boundaries[k] = b;
            prev_b = b;
        }
    }

    float prev_c = 0.0f;
    float split_sum = 0.0f;
    for (size_t k = 0; k + 1 < n; ++k) {
        const float c = std::clamp(
            (static_cast<float>(boundaries[k] - i_gpu_start) - 1e-3f) /
                static_cast<float>(act_gpu_layers),
            prev_c,
            1.0f);
        splits[k] = c - prev_c;
        split_sum += splits[k];
        prev_c = c;
    }
    splits[n - 1] = std::max(0.0f, 1.0f - prev_c);
    split_sum += splits[n - 1];

    if (!(split_sum > 0.0f)) {
        return fill_equal();
    }
    return splits;
}

std::string resolve_device_backend_name(ggml_backend_dev_t dev, const std::string& fallback_backend) {
    if (!dev) return "cpu";
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return fallback_backend;
    return reg_name_to_accord_backend(ggml_backend_reg_name(reg));
}

uint32_t query_model_meta_u32(const llama_model* model, const std::string& key) {
    char buf[64] = {};
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) <= 0) {
        return 0;
    }
    try {
        const long long v = std::stoll(buf);
        return v > 0 ? static_cast<uint32_t>(v) : 0u;
    } catch (...) {
        return 0;
    }
}

std::string query_model_meta_str(const llama_model* model, const std::string& key) {
    char buf[128] = {};
    const int32_t n = llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf));
    if (n <= 0) return {};
    return std::string(buf, static_cast<size_t>(n));
}

uint64_t estimate_kv_bytes(const llama_model* model,
                           const std::string& arch,
                           int32_t stage_lo,
                           int32_t stage_hi,
                           int32_t max_context,
                           ggml_type kv_type,
                           uint32_t n_rs_seq) {
#if defined(LLAMA_ACCORD_HAS_STAGE_KV_EST_API)
    (void) arch;
    const uint64_t exact = llama_model_stage_estimate_kv_bytes(
        model, stage_lo, stage_hi, max_context, kv_type, kv_type, n_rs_seq);
    if (exact > 0ull) {
        return exact;
    }
#endif
    accord_llama_wrapper::StageKvFallbackParams p;
    p.stage_lo = stage_lo;
    p.stage_hi = stage_hi;
    p.max_context = max_context;
    p.n_head_kv = std::max<int32_t>(1, llama_model_n_head_kv(model));
    const int32_t n_head = std::max<int32_t>(1, llama_model_n_head(model));
    const int32_t n_embd = std::max<int32_t>(1, llama_model_n_embd(model));
    const int32_t default_head_dim = std::max<int32_t>(64, n_embd / n_head);
    const uint32_t meta_k = arch.empty() ? 0u : query_model_meta_u32(model, arch + ".attention.key_length");
    const uint32_t meta_v = arch.empty() ? 0u : query_model_meta_u32(model, arch + ".attention.value_length");
    p.key_length = (meta_k > 0u) ? static_cast<int32_t>(meta_k) : default_head_dim;
    p.value_length = (meta_v > 0u) ? static_cast<int32_t>(meta_v) : p.key_length;
    if (!arch.empty()) {
        p.full_attention_interval = query_model_meta_u32(model, arch + ".full_attention_interval");
        p.sliding_window = query_model_meta_u32(model, arch + ".attention.sliding_window");
        p.sliding_window_pattern = query_model_meta_u32(model, arch + ".attention.sliding_window_pattern");
    }
    p.kv_elem_bytes =
        static_cast<double>(ggml_type_size(kv_type)) /
        static_cast<double>(std::max<int64_t>(1, ggml_blck_size(kv_type)));
    p.n_rs_seq = n_rs_seq;
    return accord_llama_wrapper::estimate_stage_kv_bytes_fallback(p);
}

// Header-only GGUF tensor byte sum for estimating draft-model VRAM reserve without weight allocation.
uint64_t probe_gguf_total_tensor_bytes(const std::string& path) {
    if (path.empty()) return 0;
    gguf_init_params gp{};
    gp.no_alloc = true;
    gp.ctx = nullptr;
    gguf_context* gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx) return 0;
    uint64_t total = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        total += static_cast<uint64_t>(gguf_get_tensor_size(gctx, i));
    }
    gguf_free(gctx);
    return total;
}

// Header-only GGUF scan across split shards for CPU-resident input tables (`per_layer_token_embd.weight`
// and `token_embd.weight`) so GPU VRAM auto-fit does not count 20-27 GB CPU/lazy PLE tables against VRAM.
uint64_t probe_stage_cpu_input_bytes(const std::string& model_path,
                                     const std::string& arch,
                                     int32_t stage_lo,
                                     int32_t stage_hi,
                                     bool tok_embd_in_probe,
                                     uint64_t& out_ple_bytes,
                                     uint64_t& out_tok_embd_bytes) {
    out_ple_bytes = 0;
    out_tok_embd_bytes = 0;
    if (model_path.empty()) return 0;

    gguf_init_params gp{};
    gp.no_alloc = true;
    gp.ctx = nullptr;
    gguf_context* g0 = gguf_init_from_file(model_path.c_str(), gp);
    if (!g0) return 0;

    bool stage_has_ple = (stage_lo == 0);
    if (!arch.empty()) {
        const std::string ple_key = arch + ".ple.layers";
        const int64_t kid = gguf_find_key(g0, ple_key.c_str());
        if (kid >= 0 && gguf_get_kv_type(g0, kid) == GGUF_TYPE_ARRAY) {
            stage_has_ple = false;
            const size_t n = gguf_get_arr_n(g0, kid);
            const enum gguf_type et = gguf_get_arr_type(g0, kid);
            const void* data = gguf_get_arr_data(g0, kid);
            if (data != nullptr) {
                for (size_t i = 0; i < n; ++i) {
                    int64_t il = -1;
                    if (et == GGUF_TYPE_UINT32) il = static_cast<int64_t>(static_cast<const uint32_t*>(data)[i]);
                    else if (et == GGUF_TYPE_INT32) il = static_cast<int64_t>(static_cast<const int32_t*>(data)[i]);
                    else if (et == GGUF_TYPE_UINT64) il = static_cast<int64_t>(static_cast<const uint64_t*>(data)[i]);
                    else if (et == GGUF_TYPE_INT64) il = static_cast<const int64_t*>(data)[i];
                    if (il >= static_cast<int64_t>(stage_lo) && il < static_cast<int64_t>(stage_hi)) {
                        stage_has_ple = true;
                        break;
                    }
                }
            }
        }
    }

    auto inspect_ctx = [&](const gguf_context* gctx) {
        if (!gctx) return;
        if (stage_has_ple && out_ple_bytes == 0) {
            const int64_t tid = gguf_find_tensor(gctx, "per_layer_token_embd.weight");
            if (tid >= 0) {
                out_ple_bytes = static_cast<uint64_t>(gguf_get_tensor_size(gctx, tid));
            }
        }
        if (tok_embd_in_probe && out_tok_embd_bytes == 0) {
            const int64_t tid = gguf_find_tensor(gctx, "token_embd.weight");
            if (tid >= 0) {
                out_tok_embd_bytes = static_cast<uint64_t>(gguf_get_tensor_size(gctx, tid));
            }
        }
    };

    inspect_ctx(g0);

    uint16_t split_count = 1;
    uint16_t split_no = 0;
    const int64_t k_cnt = gguf_find_key(g0, "split.count");
    if (k_cnt >= 0 && gguf_get_kv_type(g0, k_cnt) == GGUF_TYPE_UINT16) {
        split_count = gguf_get_val_u16(g0, k_cnt);
    }
    const int64_t k_no = gguf_find_key(g0, "split.no");
    if (k_no >= 0 && gguf_get_kv_type(g0, k_no) == GGUF_TYPE_UINT16) {
        split_no = gguf_get_val_u16(g0, k_no);
    }
    gguf_free(g0);

    const bool need_more =
        (stage_has_ple && out_ple_bytes == 0) || (tok_embd_in_probe && out_tok_embd_bytes == 0);
    if (need_more && split_count > 1 && split_no == 0) {
        std::vector<char> prefix(model_path.size() + 32, '\0');
        if (llama_split_prefix(prefix.data(), prefix.size(), model_path.c_str(), 0, split_count) > 0) {
            std::vector<char> shard_path(model_path.size() + 64, '\0');
            for (int32_t s = 1; s < static_cast<int32_t>(split_count); ++s) {
                if (!((stage_has_ple && out_ple_bytes == 0) ||
                      (tok_embd_in_probe && out_tok_embd_bytes == 0))) {
                    break;
                }
                if (llama_split_path(shard_path.data(), shard_path.size(), prefix.data(), s, split_count) <= 0) {
                    continue;
                }
                gguf_context* gs = gguf_init_from_file(shard_path.data(), gp);
                if (gs) {
                    inspect_ctx(gs);
                    gguf_free(gs);
                }
            }
        }
    }

    return out_ple_bytes + out_tok_embd_bytes;
}

#if !defined(LLAMA_ACCORD_STATIC_LIB)
void print_usage() {
    std::fputs(
        "Usage:\n"
        "  accord-engine-llamacpp --accord-capabilities\n"
        "  accord-engine-llamacpp --accord-probe\n"
        "  accord-engine-llamacpp --accord-expert-worker [options]\n"
        "  accord-engine-llamacpp accord-worker --listen tcp://HOST:PORT --model MODEL.gguf \\\n"
        "      --stage-id ID --role head|stage|tail --first-layer LO --end-layer HI [options] [-- engine_args...]\n",
        stderr);
}
#endif

#if defined(LLAMA_ACCORD_STATIC_LIB)
int copy_json_to_c_buf(const std::string& json, char* out_buf, size_t out_cap, size_t* out_len) {
    if (out_len != nullptr) {
        *out_len = json.size();
    }
    if (out_buf == nullptr || out_cap == 0) {
        return 1;
    }
    if (json.size() + 1 > out_cap) {
        const size_t n = out_cap - 1;
        if (n > 0) {
            std::memcpy(out_buf, json.data(), n);
        }
        out_buf[n] = '\0';
        return 2;
    }
    if (!json.empty()) {
        std::memcpy(out_buf, json.data(), json.size());
    }
    out_buf[json.size()] = '\0';
    return 0;
}
#endif

int run_accord_worker_impl(
    int argc,
    const char* const* argv,
    const char* edge_secret_hex,
    const volatile uint8_t* stop_flag,
    char* err_buf,
    size_t err_cap) {
    if (argc <= 0 || argv == nullptr) {
        write_err(err_buf, err_cap, "invalid worker argv (empty or null)");
        std::fprintf(stderr, "accord-engine-llamacpp error: invalid worker argv (empty or null)\n");
        std::fflush(stderr);
        return 1;
    }

    if (accord_expert_worker::is_expert_worker_argv(argc, argv)) {
        ensure_opencl_cache_dir_env();
        return accord_expert_worker::run(argc, argv, edge_secret_hex, stop_flag, err_buf, err_cap);
    }

    std::optional<accord_llama_wrapper::LlamaLaunchParams> parsed_lp;
    bool diag_emitted = false;

    try {
        const auto avail_ram = accord_llama_wrapper::query_available_ram_bytes();
        parsed_lp = accord_llama_wrapper::parse_launch_argv(argc, argv, avail_ram);
        const auto& lp = *parsed_lp;

        // Suppress verbose llama.cpp info/debug startup logs unless --verbose-llama-log was requested
        // so `[accord-wrapper:llamacpp]` lines stay within Accord's stderr tail(32) window.
        if (!lp.verbose_llama_log) {
            llama_log_set(quiet_llama_log_cb, nullptr);
        }

        // Validate strict CLI contracts before initializing backends or loading model weights.
        const ggml_type kv_type = parse_kv_type(lp.kv_str);
        const uint8_t role = parse_role(lp.role_str);
        const uint8_t wire_quant = parse_wire_quant(lp.wire_quant_str);
        const std::string backend = normalize_backend_name(lp.backend);

        if (lp.model_path.empty()) {
            throw std::runtime_error("--model is required");
        }
        if (lp.first_layer < 0) {
            throw std::runtime_error("invalid --first-layer: " + std::to_string(lp.first_layer));
        }

        uint8_t manifest_id[32] = {};
        if (!lp.manifest_hex.empty() && !parse_hex32(lp.manifest_hex, manifest_id)) {
            throw std::runtime_error("invalid --manifest-id (expected 64 hex chars)");
        }
        uint8_t slice_sha256[32] = {};
        if (!lp.slice_hex.empty() && !lp.virtual_slice && !parse_hex32(lp.slice_hex, slice_sha256)) {
            throw std::runtime_error("invalid --slice-sha256 (expected 64 hex chars or 'virtual')");
        }

        ensure_opencl_cache_dir_env();
        if (backend == "hexagon") {
            ensure_hexagon_hostbuf_default_env();
        }
#if defined(__ANDROID__)
        else if (backend == "auto") {
            ensure_hexagon_hostbuf_default_env();
        }
#endif
        BackendGuard backend_guard;

        const std::vector<ggml_backend_dev_t> gpu_devs =
            select_active_gpu_devices(backend, lp.device_idx, lp.multi_devices);
        const bool is_cpu_only = gpu_devs.empty();
        const bool is_multi_gpu = gpu_devs.size() >= 2;
        ggml_backend_dev_t primary_gpu_dev = is_cpu_only ? nullptr : gpu_devs[0];
        const std::string resolved_backend = resolve_device_backend_name(primary_gpu_dev, backend);

        // Step 1: Lightweight metadata-only probe (no_alloc) to discover layer count, MoE status,
        // embedded MTP layers, and exact stage tensor byte breakdown for ResourceBox VRAM fitting.
        int32_t total_layers = 0;
        int32_t n_layer_all = 0;
        int32_t probe_n_mtp_layers = 0;
        uint64_t total_model_bytes = 0;
        uint64_t stage_non_expert_bytes = 0;
        uint64_t stage_expert_bytes = 0;
        uint64_t stage_cpu_input_bytes = 0;
        uint64_t stage_ple_bytes = 0;
        uint64_t stage_tok_embd_bytes = 0;
        bool has_exact_breakdown = false;
        bool is_moe_model = false;
        uint64_t est_kv_stage_bytes = 0;
        const uint32_t eff_window = static_cast<uint32_t>(std::clamp(lp.max_window, 1, 16));
        uint32_t eff_n_rs_seq = 0;
        int32_t stage_lo = lp.first_layer;
        int32_t stage_hi = lp.end_layer;
        const bool suppress_output_head = (role == ACRD_ROLE_STAGE);
        {
            llama_model_params probe_mp = llama_model_default_params();
            static ggml_backend_dev_t empty_devs[1] = {nullptr};
            probe_mp.devices = empty_devs;
            probe_mp.n_gpu_layers = 0;
            probe_mp.load_mode = LLAMA_LOAD_MODE_NONE;
            probe_mp.no_alloc = true;
            probe_mp.vocab_only = false;
            probe_mp.load_mtp =
                !suppress_output_head &&
                (lp.drafter_mode != "none" && lp.drafter_mode != "draft" &&
                 lp.drafter_mode != "dflash2" && lp.draft_model_path.empty());
#if defined(LLAMA_ACCORD_HAS_STAGE_API)
            probe_mp.il_load_start = lp.first_layer;
            probe_mp.il_load_end = lp.end_layer_set ? lp.end_layer : -1;
            probe_mp.load_output_head = lp.head_output;
            probe_mp.skip_output_head = suppress_output_head;
#endif
            LlamaModelPtr probe_model(llama_model_load_from_file(lp.model_path.c_str(), probe_mp));
            if (!probe_model) {
                throw std::runtime_error("failed to open model metadata: " + lp.model_path);
            }
            total_layers = llama_model_n_layer(probe_model.get());
            if (total_layers <= 0) {
                throw std::runtime_error("model reports invalid layer count: " + std::to_string(total_layers));
            }
            stage_hi = lp.end_layer_set ? lp.end_layer : total_layers;
            if (stage_lo >= stage_hi || stage_hi > total_layers) {
                throw std::runtime_error(
                    "invalid stage layer range [" + std::to_string(stage_lo) + ".." +
                    std::to_string(stage_hi) + ") for model with " + std::to_string(total_layers) + " layers");
            }
            accord_llama_wrapper::validate_head_output_stage(lp.head_output, stage_lo, stage_hi, total_layers);
            for (uint32_t tl : lp.tap_layers) {
                if (static_cast<int32_t>(tl) < stage_lo || static_cast<int32_t>(tl) >= stage_hi) {
                    throw std::runtime_error(
                        "--tap-layers entry " + std::to_string(tl) + " outside stage [" +
                        std::to_string(stage_lo) + ".." + std::to_string(stage_hi) + ")");
                }
            }

            probe_n_mtp_layers = accord_llama_drafter::query_model_mtp_layers(probe_model.get());
            total_model_bytes = llama_model_size(probe_model.get());
            const std::string arch = query_model_meta_str(probe_model.get(), "general.architecture");
            const int32_t n_layer_nextn = std::max<int32_t>(0, llama_model_n_layer_nextn(probe_model.get()));
            int32_t meta_block_count = 0;
            if (!arch.empty()) {
                is_moe_model = query_model_meta_u32(probe_model.get(), arch + ".expert_count") > 0;
                meta_block_count = static_cast<int32_t>(
                    query_model_meta_u32(probe_model.get(), arch + ".block_count"));
            }
            n_layer_all = std::max<int32_t>(total_layers + n_layer_nextn, meta_block_count);
#if defined(LLAMA_ACCORD_HAS_SIZE_BREAKDOWN_API)
            if (llama_model_stage_size_breakdown(
                    probe_model.get(), &stage_non_expert_bytes, &stage_expert_bytes) &&
                (stage_non_expert_bytes + stage_expert_bytes) > 0) {
                has_exact_breakdown = true;
                if (stage_expert_bytes > 0) {
                    is_moe_model = true;
                }
                const bool probe_is_final = accord_llama_wrapper::resolve_is_final_stage(
                    stage_hi, total_layers, suppress_output_head);
                const bool tok_embd_in_probe =
                    (stage_lo == 0) || (probe_is_final && probe_mp.load_mtp);
                stage_cpu_input_bytes = probe_stage_cpu_input_bytes(
                    lp.model_path, arch, stage_lo, stage_hi, tok_embd_in_probe,
                    stage_ple_bytes, stage_tok_embd_bytes);
            }
#endif
            if (!has_exact_breakdown) {
                const int32_t stage_layers = stage_hi - stage_lo;
                const uint64_t est_stage = static_cast<uint64_t>(
                    static_cast<double>(total_model_bytes) *
                    static_cast<double>(stage_layers) / static_cast<double>(total_layers));
                if (is_moe_model) {
                    stage_non_expert_bytes = static_cast<uint64_t>(static_cast<double>(est_stage) * 0.20);
                    stage_expert_bytes = est_stage - stage_non_expert_bytes;
                } else {
                    stage_non_expert_bytes = est_stage;
                    stage_expert_bytes = 0;
                }
            }
            const bool probe_has_output_head =
                accord_llama_wrapper::resolve_is_final_stage(stage_hi, total_layers, suppress_output_head) ||
                lp.head_output;
            const bool drafter_could_rollback = accord_llama_wrapper::compute_drafter_could_rollback(
                probe_has_output_head,
                eff_window,
                lp.drafter_mode,
                probe_n_mtp_layers,
                !lp.draft_model_path.empty());
            eff_n_rs_seq = accord_llama_wrapper::compute_effective_n_rs_seq(eff_window, drafter_could_rollback);
            est_kv_stage_bytes = estimate_kv_bytes(
                probe_model.get(), arch, stage_lo, stage_hi, lp.max_context, kv_type, eff_n_rs_seq);
        }

        const bool is_partial_stage = (stage_lo > 0 || stage_hi < total_layers || suppress_output_head);
        const bool is_final_stage = accord_llama_wrapper::resolve_is_final_stage(
            stage_hi, total_layers, suppress_output_head);
        const bool has_output_head = is_final_stage || lp.head_output;
#if !defined(LLAMA_ACCORD_HAS_STAGE_API)
        if (is_partial_stage) {
            throw std::runtime_error(
                "multi-stage slicing [" + std::to_string(stage_lo) + ".." + std::to_string(stage_hi) +
                ") requires the Accord layer-window patch in libllama");
        }
#endif

        const bool want_target_mtp = accord_llama_drafter::SpeculativeDrafter::should_load_target_mtp(
            has_output_head, is_partial_stage, lp.drafter_mode, lp.draft_model_path, probe_n_mtp_layers);
        if (has_output_head && lp.drafter_mode == "draft" && lp.draft_model_path.empty()) {
            throw std::runtime_error("--drafter draft requires --draft-model <path>");
        }
        if (has_output_head && lp.drafter_mode == "dflash2" && lp.draft_model_path.empty()) {
            throw std::runtime_error("--drafter dflash2 requires --draft-model <path>");
        }

        // Step 2: Resolve GPU VRAM budget/reserve, n_gpu_layers, and CPU-MoE overrides using exact
        // stage tensor size breakdown (excluding CPU/lazy input tables like PLE and token_embd).
        int effective_ngl = lp.n_gpu_layers;
        bool effective_cpu_moe = lp.cpu_moe;
        int effective_n_cpu_moe = lp.n_cpu_moe;
        const uint64_t gpu_non_expert_bytes =
            (has_exact_breakdown && stage_non_expert_bytes > stage_cpu_input_bytes)
                ? (stage_non_expert_bytes - stage_cpu_input_bytes)
                : stage_non_expert_bytes;
        uint64_t draft_vram_reserve_bytes = 0;
        if (has_output_head && !is_cpu_only && !lp.draft_model_path.empty() &&
            lp.drafter_mode != "none" && lp.draft_ngl != 0) {
            const uint64_t draft_weights = probe_gguf_total_tensor_bytes(lp.draft_model_path);
            if (draft_weights > 0) {
                draft_vram_reserve_bytes = draft_weights + 512ull * 1048576ull;
            }
        }

#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
        const bool ios_metal_mmap =
            !is_cpu_only && resolved_backend == "metal" && !lp.use_mlock && lp.use_mmap.value_or(true);
#endif

        uint64_t diag_usable_vram_bytes = 0;

        if (is_cpu_only) {
            effective_ngl = 0;
        } else {
            uint64_t usable_vram = 0;
            bool have_vram_info = false;

            if (is_multi_gpu) {
                for (size_t di = 0; di < gpu_devs.size(); ++di) {
                    size_t free_b = 0;
                    size_t total_b = 0;
                    ggml_backend_dev_memory(gpu_devs[di], &free_b, &total_b);
                    if (total_b == 0 || free_b == 0) {
                        if (resolved_backend == "hexagon") {
                            have_vram_info = true;
                            uint64_t dev_usable = accord_llama_wrapper::kHexagonSingleSessionSafeVmemBytes;
                            if (lp.device_vram_budgets.size() == gpu_devs.size()) {
                                dev_usable = std::min(dev_usable, lp.device_vram_budgets[di]);
                            }
                            usable_vram += dev_usable;
                        }
                        continue;
                    }
                    have_vram_info = true;
                    const int effective_vram_reserve_mib =
                        accord_llama_wrapper::compute_effective_vram_reserve_mib(
                            lp, static_cast<uint64_t>(total_b));
                    const uint64_t reserve_bytes = (effective_vram_reserve_mib >= 0)
                        ? static_cast<uint64_t>(effective_vram_reserve_mib) * 1048576ull
                        : 1024ull * 1048576ull;
                    uint64_t dev_usable = (free_b > reserve_bytes) ? (free_b - reserve_bytes) : 0ull;
                    if (lp.device_vram_budgets.size() == gpu_devs.size()) {
                        dev_usable = std::min(dev_usable, lp.device_vram_budgets[di]);
                    }
                    usable_vram += dev_usable;
                }
                if (have_vram_info && resolved_backend == "hexagon") {
                    const uint64_t hex_uma_cap =
                        accord_llama_wrapper::compute_hexagon_stage_usable_vram_bytes(
                            0ull,
                            0ull,
                            avail_ram.value_or(0ull),
                            lp.resource_box.vram_budget_bytes,
                            lp.vram_reserve_mib,
                            /*is_single_session=*/false);
                    usable_vram = std::min(usable_vram, hex_uma_cap);
                } else if (have_vram_info && lp.resource_box.vram_budget_bytes.has_value()) {
                    usable_vram = std::min(usable_vram, *lp.resource_box.vram_budget_bytes);
                }
            } else {
                size_t free_b = 0;
                size_t total_b = 0;
                ggml_backend_dev_memory(primary_gpu_dev, &free_b, &total_b);
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
                if (resolved_backend == "metal" && avail_ram.has_value() && *avail_ram > 0) {
                    const size_t safe_b = static_cast<size_t>(*avail_ram);
                    if (!ios_metal_mmap) {
                        // Non-mmap / mlock weights count against Jetsam phys_footprint; clamp strictly.
                        total_b = (total_b > 0) ? std::min(total_b, safe_b) : safe_b;
                        free_b = (free_b > 0) ? std::min(free_b, safe_b) : safe_b;
                    } else if (total_b == 0 && free_b == 0) {
                        // Fallback only when Metal device memory query returns 0.
                        total_b = safe_b;
                        free_b = safe_b;
                    }
                    if (total_b > 0 && free_b > total_b) {
                        free_b = total_b;
                    }
                }
#endif
                if (resolved_backend == "hexagon") {
                    // ggml-hexagon reports (0, 0) unless GGML_HEXAGON_MBUF is set; always derive
                    // a bounded UMA + single-session vmem budget so auto-fit never falls back to
                    // unconstrained ngl=999.
                    have_vram_info = true;
                    usable_vram = accord_llama_wrapper::compute_hexagon_stage_usable_vram_bytes(
                        static_cast<uint64_t>(total_b),
                        static_cast<uint64_t>(free_b),
                        avail_ram.value_or(0ull),
                        lp.resource_box.vram_budget_bytes,
                        lp.vram_reserve_mib,
                        /*is_single_session=*/true);
                } else if (total_b > 0 && free_b > 0) {
                    have_vram_info = true;
                    if (resolved_backend == "opencl") {
                        // UMA Snapdragon OpenCL backend (synthetic free): bound against host
                        // available RAM and avoid double-subtracting desktop discrete-GPU margins.
                        const uint64_t uma_avail = avail_ram.has_value()
                            ? std::min<uint64_t>(static_cast<uint64_t>(total_b), *avail_ram)
                            : static_cast<uint64_t>(free_b);
                        const uint64_t reserve_bytes = (lp.vram_reserve_mib >= 0)
                            ? static_cast<uint64_t>(lp.vram_reserve_mib) * 1048576ull
                            : (avail_ram.has_value() ? (512ull * 1048576ull) : 0ull);
                        usable_vram = (uma_avail > reserve_bytes) ? (uma_avail - reserve_bytes) : 0ull;
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
                    } else if (resolved_backend == "metal") {
                        // On iOS/iPadOS UMA:
                        // - With mmap enabled (default), read-only file-backed weights (MTL0_Mapped)
                        //   stay off Jetsam phys_footprint; budget against Metal's working-set free
                        //   memory minus 640 MiB (including compute scratch + Metal headroom).
                        // - With --no-mmap / --mlock, keep the strict Jetsam proc_avail clamp.
                        usable_vram = accord_llama_wrapper::compute_ios_metal_usable_vram_bytes(
                            static_cast<uint64_t>(free_b),
                            avail_ram.value_or(0ull),
                            ios_metal_mmap,
                            lp.vram_reserve_mib);
#endif
                    } else {
                        const int effective_vram_reserve_mib =
                            accord_llama_wrapper::compute_effective_vram_reserve_mib(
                                lp, static_cast<uint64_t>(total_b));
                        const uint64_t reserve_bytes = (effective_vram_reserve_mib >= 0)
                            ? static_cast<uint64_t>(effective_vram_reserve_mib) * 1048576ull
                            : 1024ull * 1048576ull;
                        usable_vram = (free_b > reserve_bytes) ? (free_b - reserve_bytes) : 0ull;
                    }
                    if (lp.resource_box.vram_budget_bytes.has_value()) {
                        usable_vram = std::min(usable_vram, *lp.resource_box.vram_budget_bytes);
                    }
                }
            }

#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
            if (ios_metal_mmap && avail_ram.has_value() && *avail_ram > 0ull) {
                // KV cache and Metal compute scratch are anonymous buffers charged to Jetsam
                // phys_footprint even when weights are mmap-backed; guard against excessive --ctx.
                const uint64_t anon_jetsam_budget =
                    accord_llama_wrapper::compute_ios_metal_anon_jetsam_budget_bytes(*avail_ram);
                const uint64_t est_anon_bytes =
                    est_kv_stage_bytes + accord_llama_wrapper::kIosMetalComputeOverheadBytes;
                if (est_anon_bytes > anon_jetsam_budget) {
                    throw std::runtime_error(
                        "iOS Metal anonymous KV+compute footprint (" +
                        std::to_string(est_anon_bytes / accord_llama_wrapper::kMiB) +
                        " MiB) exceeds safe Jetsam headroom (" +
                        std::to_string(anon_jetsam_budget / accord_llama_wrapper::kMiB) +
                        " MiB); reduce --ctx or use quantized --kv");
                }
            }
#endif

            if (have_vram_info && draft_vram_reserve_bytes > 0) {
                usable_vram = (usable_vram > draft_vram_reserve_bytes)
                    ? (usable_vram - draft_vram_reserve_bytes)
                    : 0ull;
            }
            if (have_vram_info) {
                diag_usable_vram_bytes = usable_vram;
            }

            if (effective_ngl < 0) {
                const int32_t stage_layers = stage_hi - stage_lo;
                const uint64_t stage_gpu_total_bytes = gpu_non_expert_bytes + stage_expert_bytes;
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
                const uint64_t compute_overhead_bytes = (resolved_backend == "metal")
                    ? accord_llama_wrapper::compute_ios_metal_stage_compute_overhead_bytes(ios_metal_mmap)
                    : (768ull * 1048576ull);
#else
                const uint64_t compute_overhead_bytes = 768ull * 1048576ull;
#endif

                if (!have_vram_info) {
                    effective_ngl = 999;
                } else {
                    uint64_t est_gpu_weights = stage_gpu_total_bytes;
                    if (effective_cpu_moe) {
                        est_gpu_weights = gpu_non_expert_bytes;
                    } else if (effective_n_cpu_moe > 0 && stage_layers > 0) {
                        const double offloaded =
                            std::min<double>(1.0, static_cast<double>(effective_n_cpu_moe) / stage_layers);
                        est_gpu_weights = gpu_non_expert_bytes +
                            static_cast<uint64_t>(static_cast<double>(stage_expert_bytes) * (1.0 - offloaded));
                    }
                    const uint64_t need_vram = est_gpu_weights + est_kv_stage_bytes + compute_overhead_bytes;

                    if (need_vram <= usable_vram) {
                        effective_ngl = 999;
                    } else if (is_moe_model && !effective_cpu_moe && effective_n_cpu_moe == 0 &&
                               lp.override_tensors.empty() && lp.ram_cap_mib != 0) {
                        // Prefer keeping dense attention/GDN/KV on GPU and spilling excess MoE
                        // experts to host RAM instead of dropping entire layers off GPU.
                        const uint64_t non_expert_vram =
                            gpu_non_expert_bytes + est_kv_stage_bytes + compute_overhead_bytes;
                        const double expert_per_layer =
                            static_cast<double>(stage_expert_bytes) / std::max(1, stage_layers);
                        if (usable_vram <= non_expert_vram || expert_per_layer <= 1.0) {
                            effective_cpu_moe = true;
                            const double dense_per_layer =
                                static_cast<double>(gpu_non_expert_bytes) / std::max(1, stage_layers);
                            const uint64_t budget_for_layers =
                                (usable_vram > est_kv_stage_bytes + compute_overhead_bytes)
                                    ? (usable_vram - est_kv_stage_bytes - compute_overhead_bytes)
                                    : 0ull;
                            const int fit_layers = (dense_per_layer > 1.0)
                                ? std::clamp(static_cast<int>(budget_for_layers / dense_per_layer), 0, stage_layers)
                                : 0;
                            effective_ngl = (fit_layers == 0)
                                ? 0
                                : ((fit_layers >= stage_layers) ? 999 : (n_layer_all + 1 - (stage_hi - fit_layers)));
                        } else {
                            const uint64_t vram_for_experts = usable_vram - non_expert_vram;
                            const int gpu_moe_layers = std::clamp(
                                static_cast<int>(static_cast<double>(vram_for_experts) / expert_per_layer),
                                0, stage_layers);
                            effective_n_cpu_moe = std::max(1, stage_layers - gpu_moe_layers);
                            effective_ngl = 999;
                        }
                        std::fprintf(
                            stderr,
                            "[accord-wrapper:llamacpp] auto-fit(%s): usable_vram=%lluMiB "
                            "non_exp=%lluMiB cpu_in=%lluMiB exp=%lluMiB est_kv=%lluMiB draft_res=%lluMiB "
                            "-> ngl=%d cpu_moe=%s n_cpu_moe=%d\n",
                            has_exact_breakdown ? "exact" : "est",
                            static_cast<unsigned long long>(usable_vram / 1048576ull),
                            static_cast<unsigned long long>(gpu_non_expert_bytes / 1048576ull),
                            static_cast<unsigned long long>(stage_cpu_input_bytes / 1048576ull),
                            static_cast<unsigned long long>(stage_expert_bytes / 1048576ull),
                            static_cast<unsigned long long>(est_kv_stage_bytes / 1048576ull),
                            static_cast<unsigned long long>(draft_vram_reserve_bytes / 1048576ull),
                            effective_ngl,
                            effective_cpu_moe ? "on" : "off",
                            effective_n_cpu_moe);
                        std::fflush(stderr);
                    } else {
                        const double per_layer =
                            static_cast<double>(est_gpu_weights) / std::max(1, stage_layers);
                        const uint64_t budget_for_layers =
                            (usable_vram > est_kv_stage_bytes + compute_overhead_bytes)
                                ? (usable_vram - est_kv_stage_bytes - compute_overhead_bytes)
                                : 0ull;
                        const int fit_layers = (per_layer > 1.0)
                            ? std::clamp(static_cast<int>(budget_for_layers / per_layer), 0, stage_layers)
                            : 0;
                        effective_ngl = (fit_layers == 0)
                            ? 0
                            : ((fit_layers >= stage_layers) ? 999 : (n_layer_all + 1 - (stage_hi - fit_layers)));
                        std::fprintf(
                            stderr,
                            "[accord-wrapper:llamacpp] auto-fit(%s): usable_vram=%lluMiB "
                            "stage_gpu=%lluMiB cpu_in=%lluMiB est_kv=%lluMiB draft_res=%lluMiB "
                            "-> fit_stage_layers=%d/%d ngl=%d\n",
                            has_exact_breakdown ? "exact" : "est",
                            static_cast<unsigned long long>(usable_vram / 1048576ull),
                            static_cast<unsigned long long>(stage_gpu_total_bytes / 1048576ull),
                            static_cast<unsigned long long>(stage_cpu_input_bytes / 1048576ull),
                            static_cast<unsigned long long>(est_kv_stage_bytes / 1048576ull),
                            static_cast<unsigned long long>(draft_vram_reserve_bytes / 1048576ull),
                            fit_layers,
                            stage_layers,
                            effective_ngl);
                        std::fflush(stderr);
                    }
                }
            }
        }

        const std::vector<float> multi_tensor_split = is_multi_gpu
            ? compute_multi_gpu_tensor_split(
                  gpu_devs,
                  lp.device_splits,
                  lp.device_vram_budgets,
                  stage_lo,
                  stage_hi,
                  n_layer_all,
                  effective_ngl)
            : std::vector<float>();

        const bool any_cpu_moe = effective_cpu_moe || effective_n_cpu_moe > 0;
        const bool effective_op_offload = lp.op_offload.has_value() ? *lp.op_offload : (!any_cpu_moe);

        TensorOverrideStorage buft_overrides;
        if (!is_cpu_only) {
            if (effective_cpu_moe) {
                buft_overrides.add(
                    "blk\\.(\\d+)\\.ffn_(gate|up|down|gate_up)_exps",
                    resolve_cpu_buffer_type());
            } else if (effective_n_cpu_moe > 0) {
                const int moe_end = std::min<int>(stage_hi, stage_lo + effective_n_cpu_moe);
                if (moe_end > stage_lo) {
                    buft_overrides.add(
                        build_moe_layer_range_regex(stage_lo, moe_end),
                        resolve_cpu_buffer_type());
                }
            }
        }
        for (const auto& ot_spec : lp.override_tensors) {
            append_raw_override_spec(buft_overrides, ot_spec);
        }

        // Step 3: Load model for stage [stage_lo, stage_hi).
        llama_model_params mp = llama_model_default_params();
        std::vector<ggml_backend_dev_t> active_devs;
        active_devs.reserve(gpu_devs.size() + 1);
        for (ggml_backend_dev_t d : gpu_devs) {
            active_devs.push_back(d);
        }
        active_devs.push_back(nullptr);
        mp.devices = active_devs.data();
        mp.main_gpu = 0;
        mp.split_mode = is_multi_gpu ? LLAMA_SPLIT_MODE_LAYER : LLAMA_SPLIT_MODE_NONE;
        mp.tensor_split = is_multi_gpu ? multi_tensor_split.data() : nullptr;
        mp.n_gpu_layers = effective_ngl;
        mp.tensor_buft_overrides = buft_overrides.finalize();
        mp.load_mtp = want_target_mtp;
        const char* hostbuf_env = std::getenv("GGML_HEXAGON_HOSTBUF");
        const bool hexagon_hostbuf_enabled =
            accord_llama_wrapper::is_hexagon_hostbuf_enabled(hostbuf_env);
        mp.no_host = accord_llama_wrapper::resolve_stage_model_no_host(
            lp.no_host, resolved_backend, hostbuf_env);

        // `llama_model_stage_size_breakdown` sums all `tensors_by_name` in the probed stage
        // (including stage-0 `per_layer_token_embd.weight` and `token_embd.weight`). Taking
        // `max(stage_non_expert_bytes, stage_cpu_input_bytes)` also guards fallback paths.
        const uint64_t est_stage_bytes =
            std::max(stage_non_expert_bytes, stage_cpu_input_bytes) + stage_expert_bytes;
        const uint64_t eager_headroom_bytes = 4ull * 1024ull * 1024ull * 1024ull;
        bool fits_ram_for_eager_load = false;
        if (avail_ram.has_value() && *avail_ram > eager_headroom_bytes) {
            const uint64_t safe_by_headroom = *avail_ram - eager_headroom_bytes;
            const uint64_t safe_by_ratio = (*avail_ram / 4ull) * 3ull;
            const uint64_t safe_ram_limit = std::min(safe_by_headroom, safe_by_ratio);
            fits_ram_for_eager_load = (est_stage_bytes < safe_ram_limit);
        }
        if (fits_ram_for_eager_load && lp.ram_cap_mib >= 0) {
            const uint64_t cap_bytes = static_cast<uint64_t>(lp.ram_cap_mib) * 1048576ull;
            if (est_stage_bytes > cap_bytes) {
                fits_ram_for_eager_load = false;
            }
        }
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
        if (ios_metal_mmap) {
            // Keep read-only file-backed mmap active on iOS Metal even when auto-fit spills
            // MoE experts to CPU so weights never switch silently to anonymous RAM.
            fits_ram_for_eager_load = false;
        }
#endif

        const auto resolved_load_mode = accord_llama_wrapper::resolve_stage_load_mode(
            lp.use_mlock, lp.use_mmap, any_cpu_moe, fits_ram_for_eager_load);
        const auto resolved_lazy_mode = accord_llama_wrapper::resolve_stage_lazy_mode(
            resolved_backend, fits_ram_for_eager_load);

        switch (resolved_load_mode) {
        case accord_llama_wrapper::StageLoadMode::Auto:
            mp.load_mode = LLAMA_LOAD_MODE_AUTO;
            break;
        case accord_llama_wrapper::StageLoadMode::None:
            mp.load_mode = LLAMA_LOAD_MODE_NONE;
            break;
        case accord_llama_wrapper::StageLoadMode::Mmap:
            mp.load_mode = LLAMA_LOAD_MODE_MMAP;
            break;
        case accord_llama_wrapper::StageLoadMode::Mlock:
            mp.load_mode = LLAMA_LOAD_MODE_MLOCK;
            break;
        case accord_llama_wrapper::StageLoadMode::MmapMlock:
            mp.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK;
            break;
        }
        switch (resolved_lazy_mode) {
        case accord_llama_wrapper::StageLazyMode::Auto:
            mp.lazy_mode = LLAMA_LAZY_MODE_AUTO;
            break;
        case accord_llama_wrapper::StageLazyMode::On:
            mp.lazy_mode = LLAMA_LAZY_MODE_ON;
            break;
        case accord_llama_wrapper::StageLazyMode::Off:
            mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
            break;
        }

        if (!lp.use_mlock && !lp.use_mmap.has_value() && !fits_ram_for_eager_load) {
            if (any_cpu_moe) {
                std::fprintf(
                    stderr,
                    "[accord-wrapper:llamacpp] note: stage weights (%llu MiB) exceed safe eager RAM "
                    "headroom (avail=%llu MiB); falling back to mmap with op_offload=%s to prevent OOM\n",
                    static_cast<unsigned long long>(est_stage_bytes / 1048576ull),
                    static_cast<unsigned long long>(avail_ram.value_or(0ull) / 1048576ull),
                    effective_op_offload ? "on" : "off");
            } else {
                std::fprintf(
                    stderr,
                    "[accord-wrapper:llamacpp] note: stage weights (%llu MiB, cpu_in=%llu MiB) exceed "
                    "safe eager RAM headroom (avail=%llu MiB); forcing mmap + lazy=%s to keep CPU/PLE tables "
                    "file-backed\n",
                    static_cast<unsigned long long>(est_stage_bytes / 1048576ull),
                    static_cast<unsigned long long>(stage_cpu_input_bytes / 1048576ull),
                    static_cast<unsigned long long>(avail_ram.value_or(0ull) / 1048576ull),
                    accord_llama_wrapper::stage_lazy_mode_name(resolved_lazy_mode));
            }
            std::fflush(stderr);
        }
#if defined(LLAMA_ACCORD_HAS_STAGE_API)
        mp.il_load_start = stage_lo;
        mp.il_load_end = is_partial_stage ? stage_hi : -1;
        mp.load_output_head = lp.head_output;
        mp.skip_output_head = suppress_output_head;
#endif

        WorkerCtx w;
        w.model.reset(llama_model_load_from_file(lp.model_path.c_str(), mp));
        if (!w.model) {
            throw std::runtime_error("llama_model_load_from_file failed for " + lp.model_path);
        }

        w.total_layers = total_layers;
        w.stage_lo = stage_lo;
        w.stage_hi = stage_hi;
        w.is_first_stage = (stage_lo == 0);
        w.is_final_stage = is_final_stage;
        w.head_output = lp.head_output;
        w.trace_stage = lp.trace_stage;
        w.hidden_dim = static_cast<uint32_t>(llama_model_n_embd(w.model.get()));
#if defined(LLAMA_ACCORD_HAS_STAGE_API)
        w.hc_n = static_cast<uint32_t>(std::max<int32_t>(1, llama_model_stage_hc_mult(w.model.get())));
#else
        const int32_t n_embd_out = llama_model_n_embd_out(w.model.get());
        w.hc_n = (w.hidden_dim > 0 && n_embd_out > static_cast<int32_t>(w.hidden_dim) &&
                  (n_embd_out % static_cast<int32_t>(w.hidden_dim) == 0))
            ? static_cast<uint32_t>(n_embd_out / static_cast<int32_t>(w.hidden_dim))
            : 1u;
#endif
        w.row_width = w.hidden_dim * w.hc_n;

        // Step 4: Initialize llama_context with backend-aware batch/ubatch defaults, rs_replay,
        // and stage bounds.
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
        constexpr bool kIsIosPlatform = true;
#else
        constexpr bool kIsIosPlatform = false;
#endif
#if defined(__ANDROID__)
        constexpr bool kIsAndroidPlatform = true;
#else
        constexpr bool kIsAndroidPlatform = false;
#endif
        const auto default_batch_cfg = accord_llama_wrapper::compute_default_batch_ubatch(
            is_cpu_only, resolved_backend, kIsIosPlatform, kIsAndroidPlatform);
        const uint32_t default_batch = default_batch_cfg.batch;
        const uint32_t default_ubatch = default_batch_cfg.ubatch;
        const uint32_t min_ubatch = std::max<uint32_t>(eff_window, eff_n_rs_seq + 1u);
        const uint32_t eff_batch = std::max<uint32_t>(
            min_ubatch,
            (lp.n_batch > 0) ? static_cast<uint32_t>(lp.n_batch) : default_batch);
        const uint32_t eff_ubatch = std::clamp<uint32_t>(
            (lp.n_ubatch > 0) ? static_cast<uint32_t>(lp.n_ubatch) : default_ubatch,
            min_ubatch,
            eff_batch);

        const int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
        const int default_threads = std::max(1, hw_threads > 2 ? (hw_threads / 2) : hw_threads);
        const int eff_threads = (lp.n_threads > 0) ? lp.n_threads : default_threads;
        const int eff_threads_batch = (lp.n_threads_batch > 0) ? lp.n_threads_batch : eff_threads;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = static_cast<uint32_t>(std::max(128, lp.max_context));
        cp.n_batch = eff_batch;
        cp.n_ubatch = eff_ubatch;
        cp.n_seq_max = 1;
        cp.n_rs_seq = eff_n_rs_seq;
        cp.n_threads = eff_threads;
        cp.n_threads_batch = eff_threads_batch;
        cp.type_k = kv_type;
        cp.type_v = kv_type;
        cp.embeddings = !w.is_final_stage;
        w.embeddings_enabled = cp.embeddings;
        cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.offload_kqv = !is_cpu_only && effective_ngl > 0;
        cp.op_offload = effective_op_offload;
        cp.moe_cache_size = static_cast<size_t>(lp.moe_cache_size_bytes);
        if (lp.moe_cache_size_bytes == 0 && !is_cpu_only && is_moe_model &&
            resolved_backend != "hexagon" && diag_usable_vram_bytes > 0) {
            const char* remote_exp_env = std::getenv("ACCORD_REMOTE_EXPERTS");
            if (remote_exp_env != nullptr && *remote_exp_env != '\0') {
                constexpr uint64_t kMinAutoMoeCacheBytes = 256ull * accord_llama_wrapper::kMiB;
                constexpr uint64_t kAutoMoeCacheOverheadBytes = 768ull * accord_llama_wrapper::kMiB;
                const int32_t stage_layers = std::max<int32_t>(1, stage_hi - stage_lo);
                uint64_t est_gpu_weights = gpu_non_expert_bytes;
                if (!effective_cpu_moe) {
                    if (effective_n_cpu_moe > 0) {
                        const double offloaded = std::min<double>(
                            1.0, static_cast<double>(effective_n_cpu_moe) / stage_layers);
                        est_gpu_weights += static_cast<uint64_t>(
                            static_cast<double>(stage_expert_bytes) * (1.0 - offloaded));
                    } else if (lp.override_tensors.empty()) {
                        est_gpu_weights += stage_expert_bytes;
                    }
                }
                const uint64_t non_cache_vram =
                    est_gpu_weights + est_kv_stage_bytes + kAutoMoeCacheOverheadBytes;
                const uint64_t headroom = (diag_usable_vram_bytes > non_cache_vram)
                    ? (diag_usable_vram_bytes - non_cache_vram)
                    : 0ull;
                const uint64_t min_cache = std::min<uint64_t>(kMinAutoMoeCacheBytes, diag_usable_vram_bytes);
                const uint64_t auto_cache = std::max<uint64_t>((headroom / 4ull) * 3ull, min_cache);
                cp.moe_cache_size = static_cast<size_t>(auto_cache);
                std::fprintf(
                    stderr,
                    "[accord-wrapper:llamacpp] auto moe_cache_size=%lluMiB "
                    "(ACCORD_REMOTE_EXPERTS set; usable_vram=%lluMiB est_gpu=%lluMiB est_kv=%lluMiB)\n",
                    static_cast<unsigned long long>(auto_cache / accord_llama_wrapper::kMiB),
                    static_cast<unsigned long long>(diag_usable_vram_bytes / accord_llama_wrapper::kMiB),
                    static_cast<unsigned long long>(est_gpu_weights / accord_llama_wrapper::kMiB),
                    static_cast<unsigned long long>(est_kv_stage_bytes / accord_llama_wrapper::kMiB));
                std::fflush(stderr);
            }
        }
        if (lp.flash_attn == 0) {
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        } else if (lp.flash_attn == 1) {
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        } else {
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        }
#if defined(LLAMA_ACCORD_HAS_STAGE_API)
        cp.il_start = stage_lo;
        cp.il_end = stage_hi;
        cp.skip_output_head = suppress_output_head;
#endif

        w.ctx.reset(llama_init_from_model(w.model.get(), cp));
        if (!w.ctx) {
            throw std::runtime_error("llama_init_from_model failed");
        }
        llama_set_causal_attn(w.ctx.get(), true);

        w.owned_tap_layers.clear();
        if (!w.has_output_head()) {
            std::unordered_set<uint32_t> seen_taps;
            for (uint32_t tl : lp.tap_layers) {
                if (seen_taps.insert(tl).second) {
                    w.owned_tap_layers.push_back(tl);
                }
            }
        }
        w.tap_storage.resize(w.owned_tap_layers.size());
        if (!w.has_output_head()) {
            for (uint32_t tl : w.owned_tap_layers) {
                const uint32_t lid = tl + 1;
                if (lid >= static_cast<uint32_t>(stage_lo) && lid <= static_cast<uint32_t>(stage_hi)) {
                    llama_set_embeddings_layer_inp(w.ctx.get(), lid, true);
                }
            }
        }

        w.n_batch = llama_n_batch(w.ctx.get());
        w.n_ubatch = llama_n_ubatch(w.ctx.get());
        w.max_window = eff_window;
        w.batch.reset(llama_batch_ext_init(w.ctx.get()));
        if (!w.batch) {
            throw std::runtime_error("llama_batch_ext_init failed");
        }
        w.init_vocab_metadata();

        // Step 4a: Initialize stateless output-head context for same-process HeadOutput on Stage 0.
        if (w.head_output) {
            llama_context_params hcp = llama_context_default_params();
            hcp.n_ctx = cp.n_ctx;
            hcp.n_batch = eff_batch;
            hcp.n_ubatch = eff_batch;
            hcp.n_seq_max = 1;
            hcp.n_rs_seq = 0;
            hcp.n_outputs_max = eff_window;
            hcp.n_outputs_max_per_seq = eff_window;
            hcp.n_threads = eff_threads;
            hcp.n_threads_batch = eff_threads_batch;
            hcp.type_k = kv_type;
            hcp.type_v = kv_type;
            hcp.embeddings = false;
            hcp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
            hcp.pooling_type = LLAMA_POOLING_TYPE_NONE;
            hcp.offload_kqv = cp.offload_kqv;
            hcp.op_offload = cp.op_offload;
            hcp.flash_attn_type = cp.flash_attn_type;
#if defined(LLAMA_ACCORD_HAS_STAGE_API)
            hcp.il_start = total_layers;
            hcp.il_end = total_layers;
#endif
            w.head_output_ctx.reset(llama_init_from_model(w.model.get(), hcp));
            if (!w.head_output_ctx) {
                throw std::runtime_error("llama_init_from_model failed for HeadOutput context");
            }
            w.head_output_n_batch = llama_n_batch(w.head_output_ctx.get());
            w.head_output_batch.reset(llama_batch_ext_init(w.head_output_ctx.get()));
            if (!w.head_output_batch) {
                throw std::runtime_error("llama_batch_ext_init failed for HeadOutput context");
            }
        }

        // Step 4b: Initialize optional output-owner speculative drafter (DFlash2, external/embedded MTP, or draft).
        std::string drafter_diag = "none";
        if (w.has_output_head()) {
            accord_llama_drafter::DrafterConfig dcfg;
            dcfg.mode = lp.drafter_mode;
            dcfg.draft_model_path = lp.draft_model_path;
            dcfg.draft_max = lp.draft_max;
            dcfg.draft_p_min = lp.draft_p_min;
            dcfg.draft_ngl = lp.draft_ngl;
            dcfg.max_window = w.max_window;
            dcfg.kv_type = kv_type;
            dcfg.is_cpu_only = is_cpu_only;
            dcfg.offload_kqv = cp.offload_kqv;
            dcfg.op_offload = cp.op_offload;
            dcfg.flash_attn_type = cp.flash_attn_type;
            dcfg.n_threads = eff_threads;
            dcfg.n_threads_batch = eff_threads_batch;
            dcfg.primary_gpu_dev = primary_gpu_dev;
            dcfg.is_multi_device = is_multi_gpu;
            dcfg.target_on_gpu = (!is_cpu_only && effective_ngl > 0 && primary_gpu_dev != nullptr);
            dcfg.stage_lo = w.stage_lo;
            dcfg.stage_hi = w.stage_hi;
            dcfg.head_output = w.head_output;
            dcfg.mtp_state_ctx = w.head_output ? w.head_output_ctx.get() : w.ctx.get();

            std::string diag;
            if (w.drafter.init(
                    w.model.get(),
                    w.ctx.get(),
                    dcfg,
                    [&w](llama_token tok) { return w.is_eos(tok); },
                    diag)) {
                drafter_diag = std::move(diag);
            }
        }

        // Step 5: Configure ACRD 0.6.0 worker and serve blocking TCP loop.
        const bool allow_chat_prepare = (role != ACRD_ROLE_STAGE) && (w.vocab != nullptr) && (w.n_vocab > 0);
        const auto cap_flags = accord_llama_wrapper::resolve_stage_capabilities(
            w.is_first_stage,
            w.is_final_stage,
            w.head_output,
            allow_chat_prepare,
            w.drafter.is_active(),
            !w.owned_tap_layers.empty());
        uint64_t caps = 0;
        if (cap_flags.no_hidden_out) caps |= ACRD_CAP_NO_HIDDEN_OUT;
        if (cap_flags.virtual_slice) caps |= ACRD_CAP_VIRTUAL_SLICE;
        if (cap_flags.in_place_head_embed) caps |= ACRD_CAP_IN_PLACE_HEAD_EMBED;
        if (cap_flags.output_head) caps |= ACRD_CAP_OUTPUT_HEAD;
        if (cap_flags.stage_output_step) caps |= ACRD_CAP_STAGE_OUTPUT_STEP;
        if (cap_flags.tokenizer) caps |= ACRD_CAP_TOKENIZER;
        if (cap_flags.native_draft) caps |= ACRD_CAP_NATIVE_DRAFT;

        struct ScopedZeroizeBytes32 {
            uint8_t bytes[32] = {};
            bool has_value = false;
            ~ScopedZeroizeBytes32() {
                volatile uint8_t* p = bytes;
                for (size_t i = 0; i < sizeof(bytes); ++i) {
                    p[i] = 0;
                }
            }
        };
        ScopedZeroizeBytes32 wired_secret;
        if (edge_secret_hex != nullptr && *edge_secret_hex != '\0') {
            ScopedZeroizeString trimmed;
            trimmed.value = trim_copy(edge_secret_hex);
            if (!parse_hex32(trimmed.value, wired_secret.bytes)) {
                throw std::runtime_error("invalid edge_secret_hex (expected 64 hex chars)");
            }
            wired_secret.has_value = true;
        }

        acrd_server_config_t srv_cfg{};
        acrd_server_config_stamp_abi(&srv_cfg);
        srv_cfg.listen_addr = lp.listen_addr.c_str();
        srv_cfg.peer_id = lp.worker_id.c_str();
        srv_cfg.allowed_initiator_id = lp.allowed_initiator_id.empty() ? nullptr : lp.allowed_initiator_id.c_str();
        srv_cfg.secret = wired_secret.has_value ? wired_secret.bytes : nullptr;
        srv_cfg.secret_len = wired_secret.has_value ? sizeof(wired_secret.bytes) : 0u;
        srv_cfg.secret_file_path = nullptr;
        srv_cfg.io_timeout_secs = lp.io_timeout_secs;
        srv_cfg.reserved0 = 0;
        srv_cfg.on_listening = cb_on_listening;
        srv_cfg.on_listening_ctx = &w;

        acrd_stage_config_t stage_cfg{};
        acrd_stage_config_stamp_abi(&stage_cfg);
        stage_cfg.stage_id = lp.stage_id;
        stage_cfg.role = role;
        stage_cfg.wire_quant = wire_quant;
        stage_cfg.max_slots = 1;
        stage_cfg.reserved0 = 0;
        stage_cfg.first_layer = static_cast<uint32_t>(w.stage_lo);
        stage_cfg.end_layer = static_cast<uint32_t>(w.stage_hi);
        stage_cfg.hidden_dim = w.hidden_dim;
        stage_cfg.hc_n = w.hc_n;
        stage_cfg.max_chunk = w.n_batch;
        stage_cfg.max_window = w.max_window;
        stage_cfg.plan_epoch = lp.plan_epoch;
        stage_cfg.capabilities = caps;
        std::memcpy(stage_cfg.manifest_id, manifest_id, 32);
        std::memcpy(stage_cfg.slice_sha256, slice_sha256, 32);
        stage_cfg.owned_tap_layers = w.owned_tap_layers.empty() ? nullptr : w.owned_tap_layers.data();
        stage_cfg.n_owned_taps = w.owned_tap_layers.size();

        acrd_stage_callbacks_t cb{};
        acrd_stage_callbacks_stamp_abi(&cb);
        cb.user_ctx = &w;
        cb.on_listening = cb_on_listening;
        cb.on_forward = cb_on_forward;
        cb.on_stage_output_step = cap_flags.register_on_stage_output_step ? cb_on_stage_output_step : nullptr;
        cb.on_finalize_turn = cb_on_finalize_turn;
        cb.on_reset = cb_on_reset;
        cb.on_save_state = cb_on_save_state;
        cb.on_restore_state = cb_on_restore_state;
        cb.on_chat_prepare_json = (role != ACRD_ROLE_STAGE && cap_flags.register_on_chat_prepare_json)
                                      ? cb_on_chat_prepare_json
                                      : nullptr;
        cb.on_collect_taps = cap_flags.register_on_collect_taps ? cb_on_collect_taps : nullptr;

        // Emit `[accord-wrapper:llamacpp]` overrides + summary right before acrd_serve_stage_tcp so
        // Accord's `read_stderr_tail(32)` always captures and echoes them cleanly.
        accord_llama_wrapper::emit_launch_diagnostics(lp, stderr);
        diag_emitted = true;

        if (resolved_backend == "hexagon") {
            std::fprintf(
                stderr,
                "accord-engine-llamacpp: stage %u layers [%u..%u)/%d embd=%u hc=%u "
                "backend=%s gpus=%zu ngl=%d batch=%u ubatch=%u n_rs_seq=%u op_offload=%s "
                "load_mode=%s lazy=%s hostbuf=%d no_host=%s usable_vram=%lluMiB head_output=%s drafter=%s caps=0x%llx\n",
                static_cast<unsigned>(stage_cfg.stage_id),
                static_cast<unsigned>(stage_cfg.first_layer),
                static_cast<unsigned>(stage_cfg.end_layer),
                w.total_layers,
                static_cast<unsigned>(stage_cfg.hidden_dim),
                static_cast<unsigned>(stage_cfg.hc_n),
                resolved_backend.c_str(),
                gpu_devs.size(),
                effective_ngl,
                static_cast<unsigned>(w.n_batch),
                static_cast<unsigned>(w.n_ubatch),
                static_cast<unsigned>(llama_n_rs_seq(w.ctx.get())),
                effective_op_offload ? "on" : "off",
                accord_llama_wrapper::stage_load_mode_name(resolved_load_mode),
                accord_llama_wrapper::stage_lazy_mode_name(resolved_lazy_mode),
                hexagon_hostbuf_enabled ? 1 : 0,
                mp.no_host ? "on" : "off",
                static_cast<unsigned long long>(diag_usable_vram_bytes / accord_llama_wrapper::kMiB),
                w.head_output ? "on" : "off",
                drafter_diag.c_str(),
                static_cast<unsigned long long>(caps));
        } else {
            std::fprintf(
                stderr,
                "accord-engine-llamacpp: stage %u layers [%u..%u)/%d embd=%u hc=%u "
                "backend=%s gpus=%zu ngl=%d batch=%u ubatch=%u n_rs_seq=%u op_offload=%s "
                "load_mode=%s lazy=%s head_output=%s drafter=%s caps=0x%llx\n",
                static_cast<unsigned>(stage_cfg.stage_id),
                static_cast<unsigned>(stage_cfg.first_layer),
                static_cast<unsigned>(stage_cfg.end_layer),
                w.total_layers,
                static_cast<unsigned>(stage_cfg.hidden_dim),
                static_cast<unsigned>(stage_cfg.hc_n),
                resolved_backend.c_str(),
                gpu_devs.size(),
                effective_ngl,
                static_cast<unsigned>(w.n_batch),
                static_cast<unsigned>(w.n_ubatch),
                static_cast<unsigned>(llama_n_rs_seq(w.ctx.get())),
                effective_op_offload ? "on" : "off",
                accord_llama_wrapper::stage_load_mode_name(resolved_load_mode),
                accord_llama_wrapper::stage_lazy_mode_name(resolved_lazy_mode),
                w.head_output ? "on" : "off",
                drafter_diag.c_str(),
                static_cast<unsigned long long>(caps));
        }
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
        {
            uint64_t phys_fp = 0ull;
            task_vm_info_data_t vm_info{};
            mach_msg_type_number_t vm_count = TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(), TASK_VM_INFO,
                          reinterpret_cast<task_info_t>(&vm_info), &vm_count) == KERN_SUCCESS) {
                phys_fp = static_cast<uint64_t>(vm_info.phys_footprint);
            }
            const uint64_t proc_avail = static_cast<uint64_t>(os_proc_available_memory());
            size_t metal_free = 0u;
            size_t metal_total = 0u;
            if (primary_gpu_dev != nullptr) {
                ggml_backend_dev_memory(primary_gpu_dev, &metal_free, &metal_total);
            }
            constexpr double kMiBD = 1048576.0;
            std::fprintf(
                stderr,
                "accord-engine-llamacpp: ios_mem phys_footprint=%.1f MiB proc_avail=%.1f MiB "
                "metal_free=%.1f MiB metal_working_set=%.1f MiB\n",
                static_cast<double>(phys_fp) / kMiBD,
                static_cast<double>(proc_avail) / kMiBD,
                static_cast<double>(metal_free) / kMiBD,
                static_cast<double>(metal_total) / kMiBD);
        }
#endif
        std::fflush(stderr);

        const int rc = static_cast<int>(acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, stop_flag));
        if (rc != 0) {
            write_err(err_buf, err_cap, "acrd_serve_stage_tcp exited with code " + std::to_string(rc));
        }
        return rc;
    } catch (const std::exception& e) {
        if (parsed_lp.has_value() && !diag_emitted) {
            accord_llama_wrapper::emit_launch_diagnostics(*parsed_lp, stderr);
        }
        write_err(err_buf, err_cap, e.what());
        std::fprintf(stderr, "accord-engine-llamacpp error: %s\n", e.what());
        std::fflush(stderr);
        return 1;
    } catch (...) {
        if (parsed_lp.has_value() && !diag_emitted) {
            accord_llama_wrapper::emit_launch_diagnostics(*parsed_lp, stderr);
        }
        write_err(err_buf, err_cap, "unknown C++ exception");
        std::fprintf(stderr, "accord-engine-llamacpp error: unknown C++ exception\n");
        std::fflush(stderr);
        return 1;
    }
}

}  // namespace

#if defined(LLAMA_ACCORD_STATIC_LIB)

extern "C" int accord_llamacpp_get_capabilities_json(
    void* /*ctx*/,
    char* out_buf,
    size_t out_cap,
    size_t* out_len) {
    try {
        const std::string json = build_capabilities_json();
        return copy_json_to_c_buf(json, out_buf, out_cap, out_len);
    } catch (...) {
        if (out_len != nullptr) *out_len = 0;
        if (out_buf != nullptr && out_cap > 0) out_buf[0] = '\0';
        return 1;
    }
}

extern "C" int accord_llamacpp_get_probe_json(
    void* /*ctx*/,
    char* out_buf,
    size_t out_cap,
    size_t* out_len) {
    try {
        const std::string json = build_probe_json();
        return copy_json_to_c_buf(json, out_buf, out_cap, out_len);
    } catch (...) {
        if (out_len != nullptr) *out_len = 0;
        if (out_buf != nullptr && out_cap > 0) out_buf[0] = '\0';
        return 1;
    }
}

extern "C" int accord_llamacpp_run_worker(
    void* /*ctx*/,
    int argc,
    const char* const* argv,
    const char* edge_secret_hex,
    const volatile uint8_t* stop_flag,
    char* err_buf,
    size_t err_cap) {
    try {
        if (err_buf != nullptr && err_cap > 0) {
            err_buf[0] = '\0';
        }
        return run_accord_worker_impl(argc, argv, edge_secret_hex, stop_flag, err_buf, err_cap);
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in accord_llamacpp_run_worker");
        return 1;
    }
}

extern "C" const char* accord_ios_engine_plugin_name(void) {
    return "accord-engine-llamacpp";
}

extern "C" int accord_ios_engine_capabilities_json(
    void* ctx,
    char* out_buf,
    size_t out_cap,
    size_t* out_len) {
    return accord_llamacpp_get_capabilities_json(ctx, out_buf, out_cap, out_len);
}

extern "C" int accord_ios_engine_probe_json(
    void* ctx,
    char* out_buf,
    size_t out_cap,
    size_t* out_len) {
    return accord_llamacpp_get_probe_json(ctx, out_buf, out_cap, out_len);
}

extern "C" int accord_ios_engine_run_worker(
    void* ctx,
    int argc,
    const char* const* argv,
    const char* edge_secret_hex,
    const volatile uint8_t* stop_flag,
    char* err_buf,
    size_t err_cap) {
    return accord_llamacpp_run_worker(
        ctx, argc, argv, edge_secret_hex, stop_flag, err_buf, err_cap);
}

#else

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    if (accord_expert_worker::is_expert_worker_argv(argc, argv)) {
        return run_accord_worker_impl(argc, argv, nullptr, nullptr, nullptr, 0);
    }

    // Pitfall #5: stop short-circuit scan at "--" so "-- --help" and "-- --accord-capabilities"
    // are rejected as unknown engine arguments instead of exiting 0.
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--") == 0) break;
        if (std::strcmp(argv[i], "--accord-capabilities") == 0) return print_capabilities();
        if (std::strcmp(argv[i], "--accord-probe") == 0) return print_probe();
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage();
            return 0;
        }
    }

    return run_accord_worker_impl(argc, argv, nullptr, nullptr, nullptr, 0);
}

#endif
