// tools/accord-worker/acrd_wrapper.hpp - Unified Accord ResourceBox + raw engine_args wrapper
// for `accord-engine-llamacpp` (MIT License, header-only C++17, zero llama.cpp header dependency).
//
// Implements the 3-step Accord wrapper contract (ACRD 0.6.0):
//   1. Reject all 25 Accord-managed boundary/security flags inside trailing `-- <engine_args...>`.
//   2. Parse Group A (ACRD boundary & common) and Group B (ResourceBox) flags without clobbering
//      engine native `auto` defaults; distinguish explicit `--ram-budget-bytes 0` from unset.
//   3. Apply trailing `-- <engine_args...>` last-wins in llama.cpp's vocabulary, resolve effective
//      RAM cap once after the raw loop, reject unknown flags, and format override/summary lines.
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fstream>
#elif defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#include <sys/sysctl.h>
#else
#include <mach/mach.h>
#include <mach/vm_statistics.h>
#endif
#endif

namespace accord_llama_wrapper {

inline constexpr uint64_t kKiB = 1024ull;
inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

struct OverrideNotice {
    std::string field;
    std::string accord_value;
    std::string engine_arg_value;
    std::string note;

    std::string format_line() const {
        if (!note.empty()) {
            return "[accord-wrapper:llamacpp] override: " + field + " (accord=" +
                   accord_value + " -> engine_args=" + engine_arg_value + "; " + note + ")";
        }
        return "[accord-wrapper:llamacpp] override: " + field + " (accord=" +
               accord_value + " -> engine_args=" + engine_arg_value + ")";
    }
};

struct ResourceBox {
    std::optional<uint64_t> vram_budget_bytes;
    std::optional<uint64_t> vram_reserve_mib;
    std::optional<uint64_t> ram_budget_bytes;
    std::optional<uint64_t> ram_keep_mib;
    std::optional<uint64_t> spill_budget_bytes;
    std::optional<std::string> cpu_cores;
    std::optional<uint32_t> max_chunk;
    std::optional<uint32_t> max_window;
};

struct LlamaLaunchParams {
    // Group A: ACRD boundary & common
    std::string listen_addr = "127.0.0.1:30552";
    std::string worker_id = "llamacpp.stage_0";
    std::string allowed_initiator_id;
    std::string model_path;
    std::string manifest_hex;
    std::string slice_hex;
    bool virtual_slice = false;
    uint16_t stage_id = 0;
    std::string role_str = "tail";
    std::string wire_quant_str = "q8_0";
    int first_layer = 0;
    int end_layer = -1;
    bool end_layer_set = false;
    bool head_output = false;
    uint64_t plan_epoch = 1;
    uint32_t io_timeout_secs = 600;
    std::vector<uint32_t> tap_layers;
    std::string backend = "auto";      // auto | cuda | vulkan | metal | hip | opencl | hexagon | cpu
    int device_idx = 0;
    std::vector<int> multi_devices;            // from --devices <csv> (e.g. "0,1")
    std::vector<uint64_t> device_vram_budgets; // from --device-vram-budgets <csv> (1:1 with multi_devices)
    std::vector<uint32_t> device_splits;       // from --device-splits <csv> (len == multi_devices.size() - 1)
    int max_context = 8192;
    std::string kv_str;                // empty = auto/f16
    bool draft = false;                // true when drafter_mode is explicitly "mtp", "dflash2", or "draft"
    std::string drafter_mode = "auto"; // "none" | "auto" | "mtp" | "dflash2" | "draft"
    std::string draft_model_path;
    int draft_max = 0;                 // 0 = auto (min(max_window - 1, 5))
    float draft_p_min = 0.05f;         // minimum draft token probability threshold
    int draft_ngl = -1;                // -1 = auto (999 on GPU, 0 on CPU)
    bool verbose_llama_log = false;    // opt-in to keep llama.cpp info logs during load
    bool trace_stage = false;

    // Effective engine options (unset = engine auto default)
    int n_gpu_layers = -1;             // -1 = auto (0 if cpu, else all stage layers / fit)
    int n_threads = 0;                 // 0 = auto
    int n_threads_batch = 0;           // 0 = auto
    int n_batch = 0;                   // 0 = auto (see compute_default_batch_ubatch)
    int n_ubatch = 0;                  // 0 = auto (see compute_default_batch_ubatch)
    int max_window = 16;               // clamped 1..=16; drives cp.n_rs_seq
    int vram_reserve_mib = -1;         // -1 = auto
    int64_t ram_cap_mib = -1;          // -1 = auto, >= 0 = cap
    bool cpu_moe = false;
    int n_cpu_moe = 0;
    std::optional<bool> op_offload;    // unset -> false when cpu_moe/n_cpu_moe>0, else true
    uint64_t moe_cache_size_bytes = 0; // 0 = auto/off
    int flash_attn = -1;               // -1 = auto, 0 = off, 1 = on
    std::optional<bool> use_mmap;      // unset -> auto (false if cpu_moe)
    bool use_mlock = false;
    std::optional<bool> no_host;       // unset -> auto (true on hexagon unless GGML_HEXAGON_HOSTBUF=1, else false)
    std::vector<std::string> override_tensors; // raw -ot patterns if passed

    // Provenance & diagnostics
    ResourceBox resource_box;
    std::vector<OverrideNotice> overrides;
    std::string summary_line;          // "[accord-wrapper:llamacpp] box=(...) overrides=N -> effective=(...)"
};

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline bool parse_i64_strict(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    size_t pos = 0;
    if (s[0] == '-') {
        if (s.size() < 2) return false;
        pos = 1;
    }
    if (!std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
    char* end = nullptr;
    errno = 0;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    out = static_cast<int64_t>(v);
    return true;
}

inline bool parse_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    char* end = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool parse_f32_strict(const std::string& s, float& out) {
    if (s.empty()) return false;
    const unsigned char c0 = static_cast<unsigned char>(s[0]);
    if (!(std::isdigit(c0) || s[0] == '-' || s[0] == '.')) return false;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) return false;
    if (s.size() >= 3 && s[0] == '-' && s[1] == '0' && (s[2] == 'x' || s[2] == 'X')) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    if (!std::isfinite(v)) return false;
    if (v < -static_cast<double>(std::numeric_limits<float>::max()) ||
        v > static_cast<double>(std::numeric_limits<float>::max())) {
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

inline bool parse_bool_strict(const std::string& raw, bool& out) {
    const std::string s = to_lower_ascii(trim_ascii(raw));
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        out = false;
        return true;
    }
    return false;
}

inline std::string normalize_drafter_mode(const std::string& raw) {
    const std::string d = to_lower_ascii(trim_ascii(raw));
    if (d == "none" || d == "off") return "none";
    if (d == "auto") return "auto";
    if (d == "mtp" || d == "nextn") return "mtp";
    if (d == "dflash2" || d == "dflash") return "dflash2";
    if (d == "draft" || d == "external") return "draft";
    throw std::runtime_error(
        "unsupported --drafter '" + raw +
        "' for accord-engine-llamacpp (supported: auto, none, off, mtp, nextn, dflash2, dflash, draft, external)");
}

inline bool parse_byte_size_strict(const std::string& raw, uint64_t& out) {
    const std::string s = trim_ascii(raw);
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    size_t idx = 0;
    while (idx < s.size() && std::isdigit(static_cast<unsigned char>(s[idx]))) ++idx;
    uint64_t base = 0;
    if (!parse_u64_strict(s.substr(0, idx), base)) return false;
    const std::string suffix = to_lower_ascii(trim_ascii(s.substr(idx)));
    uint64_t mult = 1ull;
    if (suffix.empty() || suffix == "b") {
        mult = 1ull;
    } else if (suffix == "k" || suffix == "kb" || suffix == "kib") {
        mult = kKiB;
    } else if (suffix == "m" || suffix == "mb" || suffix == "mib") {
        mult = kMiB;
    } else if (suffix == "g" || suffix == "gb" || suffix == "gib") {
        mult = kGiB;
    } else {
        return false;
    }
    if (base > std::numeric_limits<uint64_t>::max() / mult) return false;
    out = base * mult;
    return true;
}

inline int parse_cpu_cores_spec(const std::string& raw) {
    const std::string s = trim_ascii(raw);
    if (s.empty()) throw std::runtime_error("empty --cpu-cores specification");
    uint64_t simple = 0;
    if (parse_u64_strict(s, simple)) {
        if (simple == 0 || simple > 4096u) {
            throw std::runtime_error("invalid --cpu-cores count: " + raw);
        }
        return static_cast<int>(simple);
    }
    uint64_t total = 0;
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string part = trim_ascii(
            comma == std::string::npos ? s.substr(start) : s.substr(start, comma - start));
        if (part.empty()) throw std::runtime_error("invalid --cpu-cores entry: " + raw);
        size_t dash = part.find('-');
        if (dash != std::string::npos) {
            uint64_t lo = 0;
            uint64_t hi = 0;
            if (!parse_u64_strict(trim_ascii(part.substr(0, dash)), lo) ||
                !parse_u64_strict(trim_ascii(part.substr(dash + 1)), hi) || hi < lo) {
                throw std::runtime_error("invalid --cpu-cores range: " + raw);
            }
            if (hi - lo >= 4096u) {
                throw std::runtime_error("invalid --cpu-cores range size: " + raw);
            }
            total += (hi - lo + 1u);
        } else {
            uint64_t idx = 0;
            if (!parse_u64_strict(part, idx)) {
                throw std::runtime_error("invalid --cpu-cores index: " + raw);
            }
            total += 1u;
        }
        if (total > 4096u) {
            throw std::runtime_error("invalid --cpu-cores total: " + raw);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (total == 0 || total > 4096u) {
        throw std::runtime_error("invalid --cpu-cores total: " + raw);
    }
    return static_cast<int>(total);
}

/// Clamp iOS/iPadOS process memory headroom (`os_proc_available_memory`) against physical RAM
/// (`hw.memsize`) to stay safely below Jetsam limits:
///   - <= 10 GiB physical RAM (e.g. 6 GB / 8 GB iPad Air / iPhone): cap at 74% of physical RAM
///   - >  10 GiB physical RAM (e.g. 12 GB iPhone / 16 GB iPad Pro): cap at 88% of physical RAM
///   - proc_avail_bytes == 0 fallback: 50% of physical RAM
inline uint64_t clamp_ios_available_memory_bytes(uint64_t total_bytes, uint64_t proc_avail_bytes) {
    auto mul_pct = [](uint64_t v, uint64_t num) -> uint64_t {
        return (v / 100ull) * num + ((v % 100ull) * num) / 100ull;
    };
    if (proc_avail_bytes == 0ull) {
        return mul_pct(total_bytes, 50ull);
    }
    const uint64_t cap = (total_bytes <= 10ull * kGiB)
        ? mul_pct(total_bytes, 74ull)
        : mul_pct(total_bytes, 88ull);
    return std::min(proc_avail_bytes, cap);
}

#if defined(__APPLE__) && TARGET_OS_IPHONE
inline uint64_t query_ios_physical_ram_bytes() {
    uint64_t total_bytes = 0;
    size_t sz = sizeof(total_bytes);
    if (sysctlbyname("hw.memsize", &total_bytes, &sz, nullptr, 0) == 0 && sz == sizeof(total_bytes)) {
        return total_bytes;
    }
    return 0;
}

inline uint64_t query_ios_proc_available_memory_bytes() {
    return static_cast<uint64_t>(os_proc_available_memory());
}
#endif

inline std::optional<uint64_t> query_available_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return static_cast<uint64_t>(st.ullAvailPhys);
    }
    return std::nullopt;
#elif defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            uint64_t kb = 0;
            if (iss >> kb) return kb * 1024ull;
        }
    }
    return std::nullopt;
#elif defined(__APPLE__)
#if TARGET_OS_IPHONE
    const uint64_t total_bytes = query_ios_physical_ram_bytes();
    const uint64_t proc_avail = query_ios_proc_available_memory_bytes();
    if (total_bytes > 0) {
        return clamp_ios_available_memory_bytes(total_bytes, proc_avail);
    }
    if (proc_avail > 0) {
        return proc_avail;
    }
    return std::nullopt;
#else
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    if (host_page_size(host, &page_size) != KERN_SUCCESS || page_size == 0) {
        return std::nullopt;
    }
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS) {
        return std::nullopt;
    }
    const uint64_t avail_pages =
        static_cast<uint64_t>(vm.free_count) + static_cast<uint64_t>(vm.inactive_count);
    return avail_pages * static_cast<uint64_t>(page_size);
#endif
#else
    return std::nullopt;
#endif
}

inline bool is_forbidden_raw_flag(const std::string& raw_flag) {
    const size_t eq = raw_flag.find('=');
    const std::string flag = (eq != std::string::npos) ? raw_flag.substr(0, eq) : raw_flag;
    static const char* const kForbidden[] = {
        "--listen", "--bind", "--worker-id", "--island", "--edge-kind",
        "--allowed-initiator-id", "--allowed-initiator-roles", "--secret-file",
        "--stage-id", "--role", "--first-layer", "--end-layer", "--head-output",
        "--model", "--slice", "--manifest-id", "--slice-sha256",
        "--virtual-slice", "--plan-epoch", "--wire-quant",
        "--tap-layers", "--draft-sha256",
        "--devices", "--device-vram-budgets", "--device-splits",
    };
    for (const char* f : kForbidden) {
        if (flag == f) return true;
    }
    return false;
}

inline void clear_override(std::vector<OverrideNotice>& list, const std::string& field) {
    list.erase(
        std::remove_if(list.begin(), list.end(),
                       [&](const OverrideNotice& n) { return n.field == field; }),
        list.end());
}

inline void record_override(
    std::vector<OverrideNotice>& list,
    const std::string& field,
    const std::string& accord_val,
    const std::string& engine_val,
    const std::string& note = {}) {
    for (auto& n : list) {
        if (n.field == field) {
            n.engine_arg_value = engine_val;
            n.note = note;
            return;
        }
    }
    list.push_back(OverrideNotice{field, accord_val, engine_val, note});
}

inline void sync_override(
    std::vector<OverrideNotice>& list,
    const std::string& field,
    bool changed,
    const std::string& accord_val,
    const std::string& engine_val,
    const std::string& note = {}) {
    if (changed) {
        record_override(list, field, accord_val, engine_val, note);
    } else {
        clear_override(list, field);
    }
}

inline int64_t compute_effective_ram_cap_mib(
    std::optional<uint64_t> ram_budget_bytes,
    std::optional<uint64_t> ram_keep_mib,
    std::optional<uint64_t> avail_ram_bytes) {
    std::optional<int64_t> budget_mib;
    if (ram_budget_bytes.has_value()) {
        const uint64_t m = *ram_budget_bytes / kMiB;
        budget_mib = (m > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            ? std::numeric_limits<int64_t>::max()
            : static_cast<int64_t>(m);
    }
    std::optional<int64_t> keep_mib;
    if (ram_keep_mib.has_value() && avail_ram_bytes.has_value()) {
        const uint64_t keep_b = (*ram_keep_mib > std::numeric_limits<uint64_t>::max() / kMiB)
            ? std::numeric_limits<uint64_t>::max()
            : (*ram_keep_mib * kMiB);
        const uint64_t usable_b = (*avail_ram_bytes > keep_b) ? (*avail_ram_bytes - keep_b) : 0ull;
        keep_mib = static_cast<int64_t>(usable_b / kMiB);
    }
    if (budget_mib.has_value() && keep_mib.has_value()) {
        return std::min(*budget_mib, *keep_mib);
    }
    if (budget_mib.has_value()) return *budget_mib;
    if (keep_mib.has_value()) return *keep_mib;
    return -1; // native auto
}

inline constexpr uint64_t kIosMetalMmapReserveBytes = 640ull * kMiB;
inline constexpr uint64_t kIosMetalNonMmapReserveBytes = 256ull * kMiB;
inline constexpr uint64_t kIosMetalComputeOverheadBytes = 320ull * kMiB;
inline constexpr uint64_t kIosMetalKvJetsamMarginBytes = 256ull * kMiB;
inline constexpr uint64_t kIosEpNonMmapReserveBytes = 512ull * kMiB;
inline constexpr uint64_t kIosEpMinAutoBudgetBytes = 256ull * kMiB;

/// Resolve iOS/iPadOS Metal probe total/free bytes.
/// Stage and EP workers on iOS Metal default to read-only file-backed `mmap` (`MTL0_Mapped`),
/// which is bounded by Metal's `recommendedMaxWorkingSetSize` rather than Jetsam `phys_footprint`.
/// Report Metal's actual working-set total/free, falling back to `clamp_ios_available_memory_bytes`
/// only when Metal reports 0, while clamping `total <= phys_total` and `free <= total`.
inline void resolve_ios_metal_probe_memory_bytes(
    uint64_t metal_total_bytes,
    uint64_t metal_free_bytes,
    uint64_t phys_total_bytes,
    uint64_t proc_avail_bytes,
    uint64_t& out_total_bytes,
    uint64_t& out_free_bytes) {
    const uint64_t fallback = (phys_total_bytes > 0ull)
        ? clamp_ios_available_memory_bytes(phys_total_bytes, proc_avail_bytes)
        : proc_avail_bytes;
    uint64_t total = (metal_total_bytes > 0ull) ? metal_total_bytes : fallback;
    if (phys_total_bytes > 0ull && total > phys_total_bytes) {
        total = phys_total_bytes;
    }
    uint64_t free = (metal_total_bytes > 0ull)
        ? metal_free_bytes
        : ((metal_free_bytes > 0ull) ? metal_free_bytes : fallback);
    if (total > 0ull && free > total) {
        free = total;
    }
    out_total_bytes = total;
    out_free_bytes = free;
}

/// Compute usable Metal VRAM budget for a Stage worker on iOS / iPadOS UMA.
/// - When `use_mmap == true` (default `LLAMA_LOAD_MODE_AUTO` -> `MTL0_Mapped`), read-only
///   file-backed weights stay off Jetsam `phys_footprint`. Base the budget on Metal's
///   `metal_free_bytes` (`recommendedMaxWorkingSetSize` headroom) without clamping to
///   `safe_ios_avail_bytes`, reserving `kIosMetalMmapReserveBytes` (640 MiB) by default (which
///   already encompasses `n_ubatch=256` compute scratch plus Metal working-set headroom).
/// - When `use_mmap == false` (`--no-mmap` or `--mlock`), weights are anonymous memory counted
///   against Jetsam `phys_footprint`. Clamp `metal_free_bytes` to `safe_ios_avail_bytes` and
///   reserve `kIosMetalNonMmapReserveBytes` (256 MiB) by default.
/// - When `explicit_vram_reserve_mib >= 0`, honor the caller's reserve verbatim.
inline uint64_t compute_ios_metal_usable_vram_bytes(
    uint64_t metal_free_bytes,
    uint64_t safe_ios_avail_bytes,
    bool use_mmap,
    int explicit_vram_reserve_mib) {
    uint64_t base = 0ull;
    if (use_mmap) {
        base = (metal_free_bytes > 0ull) ? metal_free_bytes : safe_ios_avail_bytes;
    } else {
        if (metal_free_bytes > 0ull && safe_ios_avail_bytes > 0ull) {
            base = (std::min)(metal_free_bytes, safe_ios_avail_bytes);
        } else {
            base = (metal_free_bytes > 0ull) ? metal_free_bytes : safe_ios_avail_bytes;
        }
    }
    const uint64_t default_reserve = use_mmap
        ? kIosMetalMmapReserveBytes
        : kIosMetalNonMmapReserveBytes;
    const uint64_t reserve_bytes = (explicit_vram_reserve_mib >= 0)
        ? static_cast<uint64_t>(explicit_vram_reserve_mib) * kMiB
        : default_reserve;
    return (base > reserve_bytes) ? (base - reserve_bytes) : 0ull;
}

/// Additional compute-overhead term subtracted by Stage auto-fit on iOS Metal.
/// When `use_mmap == true`, `kIosMetalMmapReserveBytes` (640 MiB) already includes compute
/// scratch and Metal headroom so auto-fit does not double-subtract `kIosMetalComputeOverheadBytes`.
inline uint64_t compute_ios_metal_stage_compute_overhead_bytes(bool use_mmap) {
    return use_mmap ? 0ull : kIosMetalComputeOverheadBytes;
}

/// Maximum anonymous Metal allocation (KV cache + compute scratch) safe against iOS Jetsam
/// when weights are read-only file-backed `mmap`. Reserves `kIosMetalKvJetsamMarginBytes`
/// (256 MiB) from `safe_ios_avail_bytes`.
inline uint64_t compute_ios_metal_anon_jetsam_budget_bytes(uint64_t safe_ios_avail_bytes) {
    return (safe_ios_avail_bytes > kIosMetalKvJetsamMarginBytes)
        ? (safe_ios_avail_bytes - kIosMetalKvJetsamMarginBytes)
        : 0ull;
}

/// Compute soft auto-budget for an Expert Fabric worker on iOS / iPadOS UMA.
/// - When `use_mmap_slabs == true` on Metal, weights are read-only file-backed `mmap`
///   (`MTL0_Mapped`) and do not count against Jetsam `phys_footprint`. Base the budget on
///   `metal_free_or_total` minus `kIosMetalMmapReserveBytes` (640 MiB), without clamping to
///   `safe_ios_avail`. Falls back to the Jetsam-safe formula if `metal_free_or_total == 0`.
/// - When `use_mmap_slabs == false` (anonymous slabs) or non-Metal, preserve the Jetsam-safe
///   `safe_ios_avail - 512 MiB` clamp.
inline uint64_t compute_ios_metal_ep_auto_budget_bytes(
    uint64_t metal_free_or_total,
    uint64_t safe_ios_avail,
    bool use_mmap_slabs) {
    if (use_mmap_slabs && metal_free_or_total > 0ull) {
        if (metal_free_or_total > kIosMetalMmapReserveBytes + kIosEpMinAutoBudgetBytes) {
            return metal_free_or_total - kIosMetalMmapReserveBytes;
        }
        return (std::max)(kIosEpMinAutoBudgetBytes, (metal_free_or_total * uint64_t{3}) / uint64_t{4});
    }
    uint64_t cap = 0ull;
    if (metal_free_or_total > 0ull && safe_ios_avail > 0ull) {
        cap = (std::min)(metal_free_or_total, safe_ios_avail);
    } else if (safe_ios_avail > 0ull) {
        cap = safe_ios_avail;
    } else {
        cap = metal_free_or_total;
    }
    if (cap > kIosEpNonMmapReserveBytes) {
        return cap - kIosEpNonMmapReserveBytes;
    }
    if (cap > 0ull) {
        return (std::max)(kIosEpMinAutoBudgetBytes, cap / uint64_t{2});
    }
    return kIosEpMinAutoBudgetBytes;
}

/// Convert `ResourceBox::vram_budget_bytes` + `vram_reserve_mib` against actual device VRAM total.
/// Returns -1 when neither reserve nor budget constrains VRAM.
inline int compute_effective_vram_reserve_mib(
    const LlamaLaunchParams& lp,
    uint64_t total_vram_bytes) {
    int reserve = lp.vram_reserve_mib;
    if (lp.resource_box.vram_budget_bytes.has_value() && total_vram_bytes > 0) {
        const uint64_t budget = *lp.resource_box.vram_budget_bytes;
        const uint64_t needed_b = (total_vram_bytes > budget) ? (total_vram_bytes - budget) : 0ull;
        const uint64_t ceil_mib = (needed_b == 0ull) ? 0ull : ((needed_b - 1ull) / kMiB + 1ull);
        const int budget_reserve = (ceil_mib > static_cast<uint64_t>(std::numeric_limits<int>::max()))
            ? std::numeric_limits<int>::max()
            : static_cast<int>(ceil_mib);
        reserve = (reserve < 0) ? budget_reserve : std::max(reserve, budget_reserve);
    }
    return reserve;
}

inline std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    if (s.empty()) return out;
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string part = trim_ascii(
            comma == std::string::npos ? s.substr(start) : s.substr(start, comma - start));
        uint64_t v = 0;
        if (!parse_u64_strict(part, v) || v > 4096u) {
            throw std::runtime_error("invalid --tap-layers entry: " + part);
        }
        out.push_back(static_cast<uint32_t>(v));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

inline std::vector<int> parse_csv_devices(const std::string& raw) {
    if (trim_ascii(raw).empty()) {
        throw std::runtime_error("invalid --devices: empty");
    }
    std::vector<int> out;
    size_t start = 0;
    while (start <= raw.size()) {
        const size_t comma = raw.find(',', start);
        const std::string part = trim_ascii(
            comma == std::string::npos ? raw.substr(start) : raw.substr(start, comma - start));
        int64_t v = 0;
        if (!parse_i64_strict(part, v) || v < 0 || v > 255) {
            throw std::runtime_error("invalid --devices entry: " + part);
        }
        const int dev = static_cast<int>(v);
        if (std::find(out.begin(), out.end(), dev) != out.end()) {
            throw std::runtime_error("duplicate --devices entry: " + part);
        }
        out.push_back(dev);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

inline std::vector<uint64_t> parse_csv_u64(const std::string& raw, const std::string& flag_name) {
    if (trim_ascii(raw).empty()) {
        throw std::runtime_error("invalid " + flag_name + ": empty");
    }
    std::vector<uint64_t> out;
    size_t start = 0;
    while (start <= raw.size()) {
        const size_t comma = raw.find(',', start);
        const std::string part = trim_ascii(
            comma == std::string::npos ? raw.substr(start) : raw.substr(start, comma - start));
        uint64_t v = 0;
        if (!parse_u64_strict(part, v)) {
            throw std::runtime_error("invalid " + flag_name + " entry: " + part);
        }
        out.push_back(v);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

inline std::vector<uint32_t> parse_csv_strictly_increasing_u32(
    const std::string& raw,
    const std::string& flag_name) {
    if (trim_ascii(raw).empty()) {
        throw std::runtime_error("invalid " + flag_name + ": empty");
    }
    std::vector<uint32_t> out;
    size_t start = 0;
    while (start <= raw.size()) {
        const size_t comma = raw.find(',', start);
        const std::string part = trim_ascii(
            comma == std::string::npos ? raw.substr(start) : raw.substr(start, comma - start));
        uint64_t v = 0;
        if (!parse_u64_strict(part, v) || v > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("invalid " + flag_name + " entry: " + part);
        }
        const uint32_t u = static_cast<uint32_t>(v);
        if (!out.empty() && u <= out.back()) {
            throw std::runtime_error(
                "invalid " + flag_name + ": entries must be strictly increasing");
        }
        out.push_back(u);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

/// Emit all override notices and the wrapper summary line to `stream` (default `stderr`) and flush.
inline void emit_launch_diagnostics(const LlamaLaunchParams& lp, std::FILE* stream = stderr) {
    if (!stream) return;
    for (const auto& ov : lp.overrides) {
        const std::string line = ov.format_line();
        std::fprintf(stream, "%s\n", line.c_str());
    }
    if (!lp.summary_line.empty()) {
        std::fprintf(stream, "%s\n", lp.summary_line.c_str());
    }
    std::fflush(stream);
}

/// Parse `accord-worker` argv (including `-- <engine_args...>`) using the 3-step Accord wrapper contract.
inline LlamaLaunchParams parse_launch_argv(
    int argc,
    const char* const* argv,
    std::optional<uint64_t> avail_ram_bytes = std::nullopt) {
    int argi = 0;
    if (argc > 0 && argv != nullptr && argv[0] != nullptr) {
        if (std::strcmp(argv[0], "accord-worker") == 0) {
            argi = 1;
        } else if (std::strncmp(argv[0], "--", 2) != 0) {
            argi = 1;
            if (argi < argc && argv[argi] && std::strcmp(argv[argi], "accord-worker") == 0) {
                ++argi;
            }
        }
    }

    LlamaLaunchParams out;
    std::vector<std::string> raw_engine_args;
    bool in_raw = false;

    std::optional<int> accord_vram_reserve;
    std::optional<int64_t> accord_ram_cap_mib;
    std::optional<int> accord_threads;
    std::optional<int> accord_n_batch;
    std::optional<int> accord_max_window;
    std::optional<std::string> accord_kv;
    std::optional<std::string> accord_drafter_mode;
    std::optional<std::string> accord_draft_model;
    bool accord_ctx_set = false;
    bool accord_device_set = false;
    bool worker_id_explicit = false;
    bool role_explicit = false;
    int accord_ctx = out.max_context;
    int accord_device = out.device_idx;

    for (int i = argi; i < argc; ++i) {
        const std::string tok = argv[i] ? argv[i] : "";
        if (in_raw) {
            raw_engine_args.push_back(tok);
            continue;
        }
        if (tok == "--") {
            in_raw = true;
            continue;
        }

        std::string flag = tok;
        std::optional<std::string> inline_val;
        if (tok.rfind("--", 0) == 0) {
            const size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                flag = tok.substr(0, eq);
                inline_val = tok.substr(eq + 1);
            }
        }
        auto need_val = [&](const std::string& name) -> std::string {
            if (inline_val.has_value()) return *inline_val;
            if (i + 1 >= argc || !argv[i + 1]) {
                throw std::runtime_error("missing value for " + name);
            }
            return argv[++i];
        };

        // Group A: ACRD boundary, auth, and common flags
        if (flag == "--listen" || flag == "--bind") {
            std::string v = need_val(flag);
            if (v.rfind("tcp://", 0) == 0) v = v.substr(6);
            if (v.empty()) {
                throw std::runtime_error(flag + " address must not be empty");
            }
            out.listen_addr = std::move(v);
        } else if (flag == "--worker-id") {
            std::string v = need_val(flag);
            if (v.empty()) {
                throw std::runtime_error("--worker-id must not be empty");
            }
            out.worker_id = std::move(v);
            worker_id_explicit = true;
        } else if (flag == "--island") {
            std::string v = need_val(flag);
            if (!worker_id_explicit && !v.empty()) out.worker_id = std::move(v);
        } else if (flag == "--allowed-initiator-id") {
            out.allowed_initiator_id = need_val(flag);
        } else if (flag == "--edge-kind" || flag == "--allowed-initiator-roles") {
            (void) need_val(flag);
        } else if (flag == "--model" || flag == "--slice") {
            out.model_path = need_val(flag);
        } else if (flag == "--stage-id") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v) || v > 65535u) {
                throw std::runtime_error("invalid --stage-id: " + s);
            }
            out.stage_id = static_cast<uint16_t>(v);
        } else if (flag == "--role") {
            out.role_str = need_val(flag);
            role_explicit = true;
        } else if (flag == "--first-layer") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v < 0 || v > std::numeric_limits<int>::max()) {
                throw std::runtime_error("invalid --first-layer: " + s);
            }
            out.first_layer = static_cast<int>(v);
        } else if (flag == "--end-layer") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v <= 0 || v > std::numeric_limits<int>::max()) {
                throw std::runtime_error("invalid --end-layer: " + s);
            }
            out.end_layer = static_cast<int>(v);
            out.end_layer_set = true;
        } else if (flag == "--head-output") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --head-output: " + *inline_val);
                }
                out.head_output = b;
            } else {
                out.head_output = true;
            }
        } else if (flag == "--manifest-id") {
            out.manifest_hex = need_val(flag);
        } else if (flag == "--slice-sha256") {
            std::string s = need_val(flag);
            if (to_lower_ascii(s) == "virtual") {
                out.virtual_slice = true;
                out.slice_hex.clear();
            } else {
                out.slice_hex = std::move(s);
            }
        } else if (flag == "--virtual-slice") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --virtual-slice: " + *inline_val);
                }
                out.virtual_slice = b;
            } else {
                out.virtual_slice = true;
            }
        } else if (flag == "--plan-epoch") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v)) {
                throw std::runtime_error("invalid --plan-epoch: " + s);
            }
            out.plan_epoch = v;
        } else if (flag == "--wire-quant") {
            out.wire_quant_str = need_val(flag);
        } else if (flag == "--tap-layers") {
            out.tap_layers = parse_csv_u32(need_val(flag));
        } else if (flag == "--backend") {
            std::string b = to_lower_ascii(trim_ascii(need_val(flag)));
            if (b.empty()) {
                throw std::runtime_error("invalid --backend: empty");
            }
            out.backend = std::move(b);
        } else if (flag == "--device") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v < 0 || v > 255) {
                throw std::runtime_error("invalid --device: " + s);
            }
            out.device_idx = static_cast<int>(v);
            accord_device = out.device_idx;
            accord_device_set = true;
        } else if (flag == "--devices") {
            out.multi_devices = parse_csv_devices(need_val(flag));
        } else if (flag == "--device-vram-budgets") {
            out.device_vram_budgets = parse_csv_u64(need_val(flag), flag);
        } else if (flag == "--device-splits") {
            out.device_splits = parse_csv_strictly_increasing_u32(need_val(flag), flag);
        } else if (flag == "--ctx" || flag == "--max-context") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v < 64 || v > (1 << 24)) {
                throw std::runtime_error("invalid " + flag + ": " + s);
            }
            out.max_context = static_cast<int>(v);
            accord_ctx = out.max_context;
            accord_ctx_set = true;
        } else if (flag == "--kv" || flag == "--kv-cache") {
            out.kv_str = need_val(flag);
            accord_kv = out.kv_str;
        } else if (flag == "--drafter") {
            const std::string mode = normalize_drafter_mode(need_val(flag));
            out.drafter_mode = mode;
            out.draft = (mode == "mtp" || mode == "dflash2" || mode == "draft");
            accord_drafter_mode = mode;
        } else if (flag == "--draft-model") {
            out.draft_model_path = need_val(flag);
            accord_draft_model = out.draft_model_path;
        } else if (flag == "--draft-sha256" || flag == "--trace-stage-log") {
            (void) need_val(flag);
        } else if (flag == "--io-timeout-secs") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v) || v > 86400u) {
                throw std::runtime_error("invalid --io-timeout-secs: " + s);
            }
            out.io_timeout_secs = static_cast<uint32_t>(v);
        } else if (flag == "--trace-stage") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --trace-stage: " + *inline_val);
                }
                out.trace_stage = b;
            } else {
                out.trace_stage = true;
            }
        }
        // Group B: ResourceBox flags
        else if (flag == "--vram-budget-bytes") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v)) {
                throw std::runtime_error("invalid --vram-budget-bytes: " + s);
            }
            out.resource_box.vram_budget_bytes = v;
        } else if (flag == "--vram-reserve-mib" || flag == "--vram-margin" || flag == "--vram-margin-mb") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v)) {
                throw std::runtime_error("invalid " + flag + ": " + s);
            }
            out.resource_box.vram_reserve_mib = v;
        } else if (flag == "--ram-budget-bytes" || flag == "--memory-cap-bytes") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v)) {
                throw std::runtime_error("invalid " + flag + ": " + s);
            }
            out.resource_box.ram_budget_bytes = v;
        } else if (flag == "--ram-keep-mib") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v)) {
                throw std::runtime_error("invalid --ram-keep-mib: " + s);
            }
            out.resource_box.ram_keep_mib = v;
        } else if (flag == "--spill-budget-bytes") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v)) {
                throw std::runtime_error("invalid --spill-budget-bytes: " + s);
            }
            out.resource_box.spill_budget_bytes = v;
        } else if (flag == "--cpu-cores") {
            out.resource_box.cpu_cores = need_val(flag);
        } else if (flag == "--max-chunk") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v) || v == 0 || v > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("invalid --max-chunk: " + s);
            }
            out.resource_box.max_chunk = static_cast<uint32_t>(v);
        } else if (flag == "--max-window") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v) || v == 0 || v > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("invalid --max-window: " + s);
            }
            out.resource_box.max_window = static_cast<uint32_t>(v);
        } else {
            throw std::runtime_error("unknown accord-worker flag '" + tok +
                                     "' (pass engine-specific flags after `--`)");
        }
    }

    // Step 1: Reject forbidden ACRD boundary flags inside raw `-- <engine_args...>`.
    for (const std::string& tok : raw_engine_args) {
        const size_t eq = tok.find('=');
        const std::string flag = (eq != std::string::npos) ? tok.substr(0, eq) : tok;
        if (is_forbidden_raw_flag(flag)) {
            throw std::runtime_error(
                "engine_args cannot override Accord-managed boundary flag '" + flag + "'");
        }
    }

    // Step 2: Translate ResourceBox into llama.cpp launch params while preserving native `auto` defaults.
    if (out.resource_box.vram_reserve_mib.has_value()) {
        if (*out.resource_box.vram_reserve_mib > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("--vram-reserve-mib overflows int");
        }
        out.vram_reserve_mib = static_cast<int>(*out.resource_box.vram_reserve_mib);
        accord_vram_reserve = out.vram_reserve_mib;
    }

    std::optional<uint64_t> effective_avail_ram = avail_ram_bytes;
    if (!effective_avail_ram.has_value() && out.resource_box.ram_keep_mib.has_value()) {
        effective_avail_ram = query_available_ram_bytes();
    }
    if (out.resource_box.ram_budget_bytes.has_value() || out.resource_box.ram_keep_mib.has_value()) {
        const int64_t cap = compute_effective_ram_cap_mib(
            out.resource_box.ram_budget_bytes,
            out.resource_box.ram_keep_mib,
            effective_avail_ram);
        if (cap >= 0) {
            accord_ram_cap_mib = cap;
        }
    }

    if (out.resource_box.cpu_cores.has_value()) {
        out.n_threads = parse_cpu_cores_spec(*out.resource_box.cpu_cores);
        accord_threads = out.n_threads;
    }
    if (out.resource_box.max_chunk.has_value()) {
        const uint32_t clamped = std::min<uint32_t>(
            *out.resource_box.max_chunk,
            static_cast<uint32_t>(std::numeric_limits<int>::max()));
        out.n_batch = std::max(1, static_cast<int>(clamped));
        accord_n_batch = out.n_batch;
    }
    if (out.resource_box.max_window.has_value()) {
        const uint32_t clamped = std::clamp<uint32_t>(*out.resource_box.max_window, 1u, 16u);
        out.max_window = static_cast<int>(clamped);
        accord_max_window = out.max_window;
    }

    // Step 3: Apply trailing `-- <engine_args...>` last-wins in llama.cpp's own vocabulary.
    // Keep RAM budget and RAM keep separate; synthesize effective `ram_cap_mib` once after the loop.
    std::optional<uint64_t> eff_ram_budget_bytes = out.resource_box.ram_budget_bytes;
    std::optional<uint64_t> eff_ram_keep_mib = out.resource_box.ram_keep_mib;
    bool raw_ram_keep_set = false;

    for (size_t i = 0; i < raw_engine_args.size(); ++i) {
        const std::string& tok = raw_engine_args[i];
        std::string flag = tok;
        std::optional<std::string> inline_val;
        if (tok.size() >= 2 && tok[0] == '-') {
            const size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                flag = tok.substr(0, eq);
                inline_val = tok.substr(eq + 1);
            }
        }
        auto need_val = [&](const std::string& name) -> std::string {
            if (inline_val.has_value()) return *inline_val;
            if (i + 1 >= raw_engine_args.size()) {
                throw std::runtime_error("missing value for engine arg " + name);
            }
            return raw_engine_args[++i];
        };
        auto reject_inline_val = [&](const std::string& name) {
            if (inline_val.has_value()) {
                throw std::runtime_error("engine arg " + name + " does not accept a value");
            }
        };

        if (flag == "-ngl" || flag == "--n-gpu-layers") {
            const std::string s = need_val(flag);
            const std::string lo = to_lower_ascii(trim_ascii(s));
            if (lo == "auto") {
                out.n_gpu_layers = -1;
            } else if (lo == "all") {
                out.n_gpu_layers = 999;
            } else {
                int64_t v = 0;
                if (!parse_i64_strict(s, v) || v < -1 || v > std::numeric_limits<int>::max()) {
                    throw std::runtime_error("invalid " + flag + ": " + s);
                }
                out.n_gpu_layers = static_cast<int>(v);
            }
        } else if (flag == "-t" || flag == "--threads" ||
                   flag == "--cpu-threads" || flag == "--cpu-cores") {
            const std::string s = need_val(flag);
            const int t = parse_cpu_cores_spec(s);
            if (accord_threads.has_value()) {
                sync_override(out.overrides, "threads", *accord_threads != t,
                              std::to_string(*accord_threads), std::to_string(t));
            }
            out.n_threads = t;
        } else if (flag == "-tb" || flag == "--threads-batch") {
            const std::string s = need_val(flag);
            const std::string lo = to_lower_ascii(trim_ascii(s));
            if (lo == "0" || lo == "auto") {
                out.n_threads_batch = 0;
            } else {
                out.n_threads_batch = parse_cpu_cores_spec(s);
            }
        } else if (flag == "-b" || flag == "--batch-size" || flag == "--max-chunk") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v < 1 || v > std::numeric_limits<int>::max()) {
                throw std::runtime_error("invalid " + flag + ": " + s);
            }
            if (accord_n_batch.has_value()) {
                sync_override(out.overrides, "n_batch", *accord_n_batch != static_cast<int>(v),
                              std::to_string(*accord_n_batch), std::to_string(v));
            }
            out.n_batch = static_cast<int>(v);
        } else if (flag == "-ub" || flag == "--ubatch-size") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v < 1 || v > std::numeric_limits<int>::max()) {
                throw std::runtime_error("invalid " + flag + ": " + s);
            }
            out.n_ubatch = static_cast<int>(v);
        } else if (flag == "--max-window") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v < 1) {
                throw std::runtime_error("invalid --max-window: " + s);
            }
            const int clamped = static_cast<int>(std::clamp<int64_t>(v, 1, 16));
            if (accord_max_window.has_value()) {
                sync_override(out.overrides, "max_window", *accord_max_window != clamped,
                              std::to_string(*accord_max_window), std::to_string(clamped));
            }
            out.max_window = clamped;
        } else if (flag == "-c" || flag == "--ctx" || flag == "--ctx-size" || flag == "--max-context") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v < 64 || v > (1 << 24)) {
                throw std::runtime_error("invalid " + flag + ": " + s);
            }
            if (accord_ctx_set) {
                sync_override(out.overrides, "ctx", accord_ctx != static_cast<int>(v),
                              std::to_string(accord_ctx), std::to_string(v),
                              "Gateway --ctx may differ");
            }
            out.max_context = static_cast<int>(v);
        } else if (flag == "--kv" || flag == "--kv-cache" || flag == "-ctk") {
            std::string s = need_val(flag);
            if (s.empty()) {
                throw std::runtime_error("invalid " + flag + ": empty");
            }
            if (accord_kv.has_value()) {
                sync_override(out.overrides, "kv",
                              to_lower_ascii(*accord_kv) != to_lower_ascii(s),
                              *accord_kv, s);
            }
            out.kv_str = std::move(s);
        } else if (flag == "--device" || flag == "--gpu" || flag == "-dev") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v < 0 || v > 255) {
                throw std::runtime_error("invalid " + flag + ": " + s);
            }
            if (out.multi_devices.size() > 1) {
                throw std::runtime_error(
                    "engine_args cannot override " + flag + " when multi-device --devices is active");
            }
            if (accord_device_set) {
                sync_override(out.overrides, "device", accord_device != static_cast<int>(v),
                              std::to_string(accord_device), std::to_string(v));
            }
            out.device_idx = static_cast<int>(v);
        } else if (flag == "--vram-reserve-mib" || flag == "--vram-margin" || flag == "--vram-margin-mb") {
            const std::string s = need_val(flag);
            const std::string lo = to_lower_ascii(trim_ascii(s));
            int64_t v = -1;
            if (lo != "auto") {
                if (!parse_i64_strict(s, v) || v < -1 || v > std::numeric_limits<int>::max()) {
                    throw std::runtime_error("invalid " + flag + ": " + s);
                }
            }
            if (accord_vram_reserve.has_value()) {
                sync_override(out.overrides, "vram_reserve_mib",
                              *accord_vram_reserve != static_cast<int>(v),
                              std::to_string(*accord_vram_reserve) + " MiB",
                              (v < 0) ? "auto" : (std::to_string(v) + " MiB"));
            }
            out.vram_reserve_mib = static_cast<int>(v);
        } else if (flag == "--ram-budget-bytes" || flag == "--memory-cap-bytes") {
            const std::string s = need_val(flag);
            const std::string lo = to_lower_ascii(trim_ascii(s));
            if (lo == "auto" || lo == "-1") {
                eff_ram_budget_bytes = std::nullopt;
                if (!raw_ram_keep_set) {
                    eff_ram_keep_mib = std::nullopt;
                }
                if (accord_ram_cap_mib.has_value()) {
                    record_override(out.overrides, "ram_cap_mib",
                                    std::to_string(*accord_ram_cap_mib) + " MiB", "auto");
                }
            } else {
                uint64_t v = 0;
                if (!parse_u64_strict(s, v)) {
                    throw std::runtime_error("invalid " + flag + ": " + s);
                }
                eff_ram_budget_bytes = v;
                if (!raw_ram_keep_set) {
                    eff_ram_keep_mib = std::nullopt;
                }
                const int64_t mib = static_cast<int64_t>(std::min<uint64_t>(
                    v / kMiB, static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
                if (accord_ram_cap_mib.has_value()) {
                    sync_override(out.overrides, "ram_cap_mib", *accord_ram_cap_mib != mib,
                                  std::to_string(*accord_ram_cap_mib) + " MiB",
                                  std::to_string(mib) + " MiB");
                }
            }
        } else if (flag == "--ram-keep-mib") {
            const std::string s = need_val(flag);
            const std::string lo = to_lower_ascii(trim_ascii(s));
            if (lo == "auto" || lo == "-1") {
                if (out.resource_box.ram_keep_mib.has_value()) {
                    record_override(out.overrides, "ram_keep_mib",
                                    std::to_string(*out.resource_box.ram_keep_mib) + " MiB", "auto");
                }
                eff_ram_keep_mib = std::nullopt;
                raw_ram_keep_set = true;
            } else {
                uint64_t v = 0;
                if (!parse_u64_strict(s, v)) {
                    throw std::runtime_error("invalid --ram-keep-mib: " + s);
                }
                if (out.resource_box.ram_keep_mib.has_value()) {
                    sync_override(out.overrides, "ram_keep_mib", *out.resource_box.ram_keep_mib != v,
                                  std::to_string(*out.resource_box.ram_keep_mib) + " MiB",
                                  std::to_string(v) + " MiB");
                }
                eff_ram_keep_mib = v;
                raw_ram_keep_set = true;
            }
        } else if (flag == "--cpu-moe") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --cpu-moe: " + *inline_val);
                }
                out.cpu_moe = b;
            } else {
                out.cpu_moe = true;
            }
        } else if (flag == "--n-cpu-moe" || flag == "-ncmoe") {
            int64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_i64_strict(s, v) || v < 0 || v > std::numeric_limits<int>::max()) {
                throw std::runtime_error("invalid " + flag + ": " + s);
            }
            out.n_cpu_moe = static_cast<int>(v);
        } else if (flag == "--op-offload") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --op-offload: " + *inline_val);
                }
                out.op_offload = b;
            } else {
                out.op_offload = true;
            }
        } else if (flag == "--no-op-offload") {
            reject_inline_val(flag);
            out.op_offload = false;
        } else if (flag == "--moe-cache-size") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_byte_size_strict(s, v)) {
                throw std::runtime_error("invalid --moe-cache-size: " + s);
            }
            out.moe_cache_size_bytes = v;
        } else if (flag == "--flash-attn" || flag == "-fa") {
            auto parse_fa = [&](const std::string& s) -> int {
                const std::string lo = to_lower_ascii(trim_ascii(s));
                if (lo == "auto") return -1;
                if (lo == "0" || lo == "off" || lo == "false") return 0;
                if (lo == "1" || lo == "on" || lo == "true") return 1;
                throw std::runtime_error("invalid " + flag + ": " + s);
            };
            if (inline_val.has_value()) {
                out.flash_attn = parse_fa(*inline_val);
            } else if (i + 1 < raw_engine_args.size() && !raw_engine_args[i + 1].empty() &&
                       raw_engine_args[i + 1][0] != '-') {
                out.flash_attn = parse_fa(raw_engine_args[++i]);
            } else {
                out.flash_attn = 1;
            }
        } else if (flag == "--mmap") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --mmap: " + *inline_val);
                }
                out.use_mmap = b;
            } else {
                out.use_mmap = true;
            }
        } else if (flag == "--no-mmap") {
            reject_inline_val(flag);
            out.use_mmap = false;
        } else if (flag == "--mlock") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --mlock: " + *inline_val);
                }
                out.use_mlock = b;
            } else {
                out.use_mlock = true;
            }
        } else if (flag == "--no-mlock") {
            reject_inline_val(flag);
            out.use_mlock = false;
        } else if (flag == "--no-host") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --no-host: " + *inline_val);
                }
                out.no_host = b;
            } else {
                out.no_host = true;
            }
        } else if (flag == "--host-buf") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --host-buf: " + *inline_val);
                }
                out.no_host = !b;
            } else {
                out.no_host = false;
            }
        } else if (flag == "-ot" || flag == "--override-tensor") {
            std::string pat = need_val(flag);
            if (pat.empty()) {
                throw std::runtime_error("invalid " + flag + ": empty pattern");
            }
            out.override_tensors.push_back(std::move(pat));
        } else if (flag == "--io-timeout-secs") {
            uint64_t v = 0;
            const std::string s = need_val(flag);
            if (!parse_u64_strict(s, v) || v > 86400u) {
                throw std::runtime_error("invalid --io-timeout-secs: " + s);
            }
            out.io_timeout_secs = static_cast<uint32_t>(v);
        } else if (flag == "--drafter") {
            const std::string mode = normalize_drafter_mode(need_val(flag));
            if (accord_drafter_mode.has_value()) {
                sync_override(out.overrides, "drafter", *accord_drafter_mode != mode,
                              *accord_drafter_mode, mode);
            }
            out.drafter_mode = mode;
            out.draft = (mode == "mtp" || mode == "dflash2" || mode == "draft");
        } else if (flag == "--no-draft") {
            reject_inline_val(flag);
            if (accord_drafter_mode.has_value()) {
                sync_override(out.overrides, "drafter", *accord_drafter_mode != "none",
                              *accord_drafter_mode, "none");
            }
            out.drafter_mode = "none";
            out.draft = false;
        } else if (flag == "--draft-model") {
            std::string p = need_val(flag);
            if (accord_draft_model.has_value()) {
                sync_override(out.overrides, "draft_model", *accord_draft_model != p,
                              accord_draft_model->empty() ? "none" : *accord_draft_model,
                              p.empty() ? "none" : p);
            }
            out.draft_model_path = std::move(p);
        } else if (flag == "--draft-max" || flag == "--draft-n-max") {
            const std::string s = need_val(flag);
            const std::string lo = to_lower_ascii(trim_ascii(s));
            if (lo == "auto") {
                out.draft_max = 0;
            } else {
                int64_t v = 0;
                if (!parse_i64_strict(s, v) || v < 0 || v > std::numeric_limits<int>::max()) {
                    throw std::runtime_error("invalid " + flag + ": " + s);
                }
                out.draft_max = static_cast<int>(v);
            }
        } else if (flag == "--draft-p-min") {
            const std::string s = need_val(flag);
            float v = 0.0f;
            if (!parse_f32_strict(s, v) || v < 0.0f || v > 1.0f) {
                throw std::runtime_error("invalid --draft-p-min: " + s + " (expected 0.0..=1.0)");
            }
            out.draft_p_min = v;
        } else if (flag == "--draft-ngl" || flag == "--n-gpu-layers-draft" || flag == "-ngld") {
            const std::string s = need_val(flag);
            const std::string lo = to_lower_ascii(trim_ascii(s));
            if (lo == "auto") {
                out.draft_ngl = -1;
            } else if (lo == "all") {
                out.draft_ngl = 999;
            } else {
                int64_t v = 0;
                if (!parse_i64_strict(s, v) || v < -1 || v > std::numeric_limits<int>::max()) {
                    throw std::runtime_error("invalid " + flag + ": " + s);
                }
                out.draft_ngl = static_cast<int>(v);
            }
        } else if (flag == "--verbose-llama-log") {
            if (inline_val.has_value()) {
                bool b = false;
                if (!parse_bool_strict(*inline_val, b)) {
                    throw std::runtime_error("invalid --verbose-llama-log: " + *inline_val);
                }
                out.verbose_llama_log = b;
            } else {
                out.verbose_llama_log = true;
            }
        } else {
            throw std::runtime_error("unknown accord-engine-llamacpp argument '" + tok +
                                     "' in engine_args");
        }
    }

    // Resolve effective RAM cap ONCE after the raw loop.
    if (!effective_avail_ram.has_value() && eff_ram_keep_mib.has_value()) {
        effective_avail_ram = query_available_ram_bytes();
    }
    out.ram_cap_mib = compute_effective_ram_cap_mib(
        eff_ram_budget_bytes, eff_ram_keep_mib, effective_avail_ram);

    if (out.end_layer_set && out.end_layer <= out.first_layer) {
        throw std::runtime_error("--end-layer must be > --first-layer");
    }
    {
        const size_t n_dev = out.multi_devices.empty() ? 1u : out.multi_devices.size();
        if (!out.device_vram_budgets.empty() && out.device_vram_budgets.size() != n_dev) {
            throw std::runtime_error(
                "--device-vram-budgets count (" + std::to_string(out.device_vram_budgets.size()) +
                ") must match device count (" + std::to_string(n_dev) + ")");
        }
        if (!out.device_splits.empty()) {
            if (n_dev < 2) {
                throw std::runtime_error(
                    "--device-splits requires at least 2 devices in --devices");
            }
            if (out.device_splits.size() != n_dev - 1) {
                throw std::runtime_error(
                    "--device-splits count (" + std::to_string(out.device_splits.size()) +
                    ") must equal --devices count - 1 (" +
                    std::to_string(n_dev - 1) + ")");
            }
            if (out.device_splits.front() <= static_cast<uint32_t>(out.first_layer)) {
                throw std::runtime_error(
                    "--device-splits first boundary (" + std::to_string(out.device_splits.front()) +
                    ") must be greater than --first-layer (" + std::to_string(out.first_layer) + ")");
            }
            if (out.end_layer_set && out.device_splits.back() >= static_cast<uint32_t>(out.end_layer)) {
                throw std::runtime_error(
                    "--device-splits last boundary (" + std::to_string(out.device_splits.back()) +
                    ") must be less than --end-layer (" + std::to_string(out.end_layer) + ")");
            }
        }
        if (out.end_layer_set && n_dev > static_cast<size_t>(out.end_layer - out.first_layer)) {
            throw std::runtime_error(
                "device count (" + std::to_string(n_dev) + ") exceeds stage layer count (" +
                std::to_string(out.end_layer - out.first_layer) + ")");
        }
    }
    if (out.head_output) {
        if (out.first_layer != 0) {
            throw std::runtime_error("--head-output requires --first-layer 0");
        }
        if (!role_explicit) {
            out.role_str = "head";
        } else if (to_lower_ascii(out.role_str) != "head") {
            throw std::runtime_error("--head-output requires --role head (got '" + out.role_str + "')");
        }
    }

    auto fmt_opt_u64 = [](const std::optional<uint64_t>& v, const char* unit) -> std::string {
        return v.has_value() ? (std::to_string(*v) + unit) : std::string("auto");
    };
    std::ostringstream oss;
    oss << "[accord-wrapper:llamacpp] box=(vram_budget="
        << fmt_opt_u64(out.resource_box.vram_budget_bytes, "B")
        << ", vram_reserve=" << fmt_opt_u64(out.resource_box.vram_reserve_mib, "MiB")
        << ", ram_budget=" << fmt_opt_u64(out.resource_box.ram_budget_bytes, "B")
        << ", ram_keep=" << fmt_opt_u64(out.resource_box.ram_keep_mib, "MiB")
        << ", spill=" << fmt_opt_u64(out.resource_box.spill_budget_bytes, "B")
        << ", cpu_cores="
        << (out.resource_box.cpu_cores.has_value() ? *out.resource_box.cpu_cores : "auto")
        << ") overrides=" << out.overrides.size()
        << " -> effective=(backend=" << out.backend;
    if (!out.multi_devices.empty()) {
        oss << ", devices=";
        for (size_t i = 0; i < out.multi_devices.size(); ++i) {
            if (i > 0) oss << ",";
            oss << out.multi_devices[i];
        }
    } else {
        oss << ", dev=" << out.device_idx;
    }
    oss << ", ngl=" << out.n_gpu_layers
        << ", vram_reserve=" << out.vram_reserve_mib << "MiB"
        << ", ram_cap=" << out.ram_cap_mib << "MiB"
        << ", threads=" << out.n_threads
        << ", threads_batch=" << out.n_threads_batch
        << ", kv=" << (out.kv_str.empty() ? "auto" : out.kv_str)
        << ", ctx=" << out.max_context
        << ", batch=" << out.n_batch
        << ", ubatch=" << out.n_ubatch
        << ", max_window=" << out.max_window
        << ", cpu_moe=" << (out.cpu_moe ? "on" : "off")
        << ", n_cpu_moe=" << out.n_cpu_moe
        << ", op_offload="
        << (out.op_offload.has_value() ? (*out.op_offload ? "on" : "off") : "auto")
        << ", flash_attn="
        << (out.flash_attn < 0 ? "auto" : (out.flash_attn == 0 ? "off" : "on"))
        << ", drafter=" << out.drafter_mode;
    if (out.no_host.has_value()) {
        oss << ", no_host=" << (*out.no_host ? "on" : "off");
    }
    if (out.draft_max > 0) {
        oss << ", draft_max=" << out.draft_max;
    }
    if (out.head_output) {
        oss << ", head_output=on";
    }
    if (out.verbose_llama_log) {
        oss << ", verbose_log=on";
    }
    oss << ")";
    out.summary_line = oss.str();

    return out;
}

inline std::string build_capabilities_json_with_backends(
    const std::vector<const char*>& backends,
    const std::vector<const char*>& multi_device_backends) {
    auto join_json_strs = [](const std::vector<const char*>& items) {
        std::string out;
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0) out += ", ";
            out += "\"";
            out += items[i];
            out += "\"";
        }
        return out;
    };

    const std::string backends_json = join_json_strs(backends);
    const std::string multi_dev_json = join_json_strs(multi_device_backends);

    std::string out;
    out.reserve(512);
    out += "{\n";
    out += "  \"plugin\": \"accord-engine-llamacpp\",\n";
    out += "  \"protocol\": \"acrd-0.6\",\n";
    out += "  \"backends\": [" + backends_json + "],\n";
    out += "  \"multi_device_backends\": [" + multi_dev_json + "],\n";
    out += "  \"roles\": [\"head\", \"stage\", \"tail\", \"expert\"],\n";
    out += "  \"architectures\": [\n";
    out += "    \"qwen35\",\n";
    out += "    \"qwen4exp\",\n";
    out += "    \"qwen35moe\",\n";
    out += "    \"qwen3moe\",\n";
    out += "    \"llama\",\n";
    out += "    \"qwen2\",\n";
    out += "    \"qwen3\",\n";
    out += "    \"gemma3\",\n";
    out += "    \"gemma4\",\n";
    out += "    \"phi3\",\n";
    out += "    \"glm4\",\n";
    out += "    \"mistral3\"\n";
    out += "  ],\n";
    out += "  \"drafters\": [\"none\", \"mtp\", \"dflash2\", \"draft\"],\n";
    out += "  \"modalities\": [\"text\"],\n";
    out += "  \"virtual_slice\": true,\n";
    out += "  \"head_output\": true,\n";
    out += "  \"max_verify_rows\": 16\n";
    out += "}\n";
    return out;
}

/// Compute the length of the longest common prefix of two token-ID sequences.
template <typename TokenId>
inline size_t token_lcp_len(
    const std::vector<TokenId>& a,
    const std::vector<TokenId>& b) {
    const size_t min_len = (std::min)(a.size(), b.size());
    size_t lcp = 0;
    while (lcp < min_len && a[lcp] == b[lcp]) {
        ++lcp;
    }
    return lcp;
}

/// Extract the trailing generation suffix (`with_gen_ids[lcp..]`) by comparing a chat prompt
/// rendered without (`no_gen_ids`, `add_ass=false`) and with (`with_gen_ids`, `add_ass=true`)
/// the trailing assistant generation prompt.
///
/// Safely returns an empty vector when `no_gen_ids` is empty (e.g. `add_ass=false` rendering
/// failed), `with_gen_ids` is empty, `lcp == 0` (completely diverging prefix), or
/// `lcp >= with_gen_ids.size()` (no trailing suffix tokens beyond the common prefix).
template <typename TokenId>
inline std::vector<TokenId> extract_generation_suffix_ids(
    const std::vector<TokenId>& no_gen_ids,
    const std::vector<TokenId>& with_gen_ids) {
    if (no_gen_ids.empty() || with_gen_ids.empty()) {
        return {};
    }
    const size_t lcp = token_lcp_len(no_gen_ids, with_gen_ids);
    if (lcp == 0 || lcp >= with_gen_ids.size()) {
        return {};
    }
    return std::vector<TokenId>(
        with_gen_ids.begin() + static_cast<std::ptrdiff_t>(lcp),
        with_gen_ids.end());
}

inline constexpr uint32_t kMaxHexagonVirtualSessions = 4u;
inline constexpr uint64_t kHexagonSingleSessionThresholdBytes = (31ull * kGiB) / 10ull; // 3.1 GiB
inline constexpr uint64_t kHexagonTargetBytesPerSession = 3ull * kGiB;                  // 3.0 GiB
inline constexpr uint64_t kHexagonMinAutoBudgetBytes = 256ull * kMiB;
inline constexpr uint64_t kHexagonMbufScratchReserveBytes = 512ull * kMiB;
inline constexpr uint64_t kHexagonUmaHeadroomBytes = 2ull * kGiB;
inline constexpr uint64_t kHexagonFallbackAutoBudgetBytes = 2ull * kGiB;
inline constexpr uint64_t kHexagonSingleSessionSafeVmemBytes = 2750ull * kMiB;

/// Compute Hexagon UMA auto-budget bytes matching `acrd_expert_worker.cpp`.
/// - When `GGML_HEXAGON_MBUF` explicitly caps device memory (`dev_base > 0`), reserve 512 MiB
///   for HTP compute scratch buffers (or clamp to `max(256 MiB, 75% of dev_base)`).
/// - Otherwise size from UMA `mem_avail` with lmkd-safe headroom
///   (`min(mem_avail - 2 GiB, 60% of mem_avail)`, floor `256 MiB`), falling back to `2 GiB`.
inline uint64_t compute_hexagon_auto_budget_bytes(uint64_t dev_base, uint64_t mem_avail) noexcept {
    if (dev_base > 0ull) {
        if (dev_base > kHexagonMbufScratchReserveBytes + kHexagonMinAutoBudgetBytes) {
            return dev_base - kHexagonMbufScratchReserveBytes;
        }
        return (std::max<uint64_t>)(
            kHexagonMinAutoBudgetBytes,
            (dev_base / 4ull) * 3ull + ((dev_base % 4ull) * 3ull) / 4ull);
    }
    if (mem_avail > 0ull) {
        const uint64_t by_margin = (mem_avail > kHexagonUmaHeadroomBytes + kHexagonMinAutoBudgetBytes)
            ? (mem_avail - kHexagonUmaHeadroomBytes)
            : kHexagonMinAutoBudgetBytes;
        const uint64_t pct60 = (mem_avail / 100ull) * 60ull + ((mem_avail % 100ull) * 60ull) / 100ull;
        const uint64_t by_ratio = (std::max<uint64_t>)(kHexagonMinAutoBudgetBytes, pct60);
        return (std::min)(by_margin, by_ratio);
    }
    return kHexagonFallbackAutoBudgetBytes;
}

/// Compute usable VRAM budget for a Hexagon Stage worker.
/// - When `dev_total == 0 && dev_free == 0` (default unconstrained UMA), derive the UMA cap via
///   `compute_hexagon_auto_budget_bytes(0, avail_ram)`.
///   - If `explicit_vram_budget` is set, honor `min(uma_cap, *explicit_vram_budget)` (or the exact
///     explicit value if `avail_ram == 0`), allowing explicit override above `2750 MiB` up to UMA cap.
///   - If `explicit_vram_budget` is unset and `is_single_session` is true, also clamp to
///     `kHexagonSingleSessionSafeVmemBytes` (`2750 MiB`, leaving headroom below v73's `3000 MiB`
///     static `max_vmem` for compute scratch, KV cache, and FastRPC guard pages).
/// - When `GGML_HEXAGON_MBUF` caps device memory (`dev_total > 0 || dev_free > 0`), honor the
///   device cap minus `vram_reserve_mib` (or default 512 MiB scratch reserve), bounded by UMA cap
///   and any `explicit_vram_budget`.
inline uint64_t compute_hexagon_stage_usable_vram_bytes(
    uint64_t dev_total,
    uint64_t dev_free,
    uint64_t avail_ram,
    std::optional<uint64_t> explicit_vram_budget,
    int vram_reserve_mib,
    bool is_single_session) noexcept {
    uint64_t usable = 0ull;

    if (dev_total == 0ull && dev_free == 0ull) {
        if (explicit_vram_budget.has_value()) {
            if (avail_ram > 0ull) {
                const uint64_t uma_cap = compute_hexagon_auto_budget_bytes(0ull, avail_ram);
                usable = (std::min)(uma_cap, *explicit_vram_budget);
            } else {
                usable = *explicit_vram_budget;
            }
            if (vram_reserve_mib > 0 && avail_ram > 0ull) {
                const uint64_t reserve_bytes = static_cast<uint64_t>(vram_reserve_mib) * kMiB;
                const uint64_t avail_minus_reserve =
                    (avail_ram > reserve_bytes) ? (avail_ram - reserve_bytes) : 0ull;
                usable = (std::min)(usable, avail_minus_reserve);
            }
            return usable;
        }

        usable = compute_hexagon_auto_budget_bytes(0ull, avail_ram);
        if (vram_reserve_mib > 0) {
            const uint64_t reserve_bytes = static_cast<uint64_t>(vram_reserve_mib) * kMiB;
            if (avail_ram > 0ull) {
                const uint64_t avail_minus_reserve =
                    (avail_ram > reserve_bytes) ? (avail_ram - reserve_bytes) : 0ull;
                usable = (std::min)(usable, avail_minus_reserve);
            } else {
                usable = (usable > reserve_bytes) ? (usable - reserve_bytes) : 0ull;
            }
        }
        if (is_single_session) {
            usable = (std::min)(usable, kHexagonSingleSessionSafeVmemBytes);
        }
        return usable;
    }

    const uint64_t dev_base = (dev_free > 0ull && dev_total > 0ull)
        ? (std::min)(dev_total, dev_free)
        : ((dev_free > 0ull) ? dev_free : dev_total);
    if (vram_reserve_mib >= 0) {
        const uint64_t reserve_bytes = static_cast<uint64_t>(vram_reserve_mib) * kMiB;
        const uint64_t base = (avail_ram > 0ull) ? (std::min)(dev_base, avail_ram) : dev_base;
        usable = (base > reserve_bytes) ? (base - reserve_bytes) : 0ull;
    } else {
        usable = compute_hexagon_auto_budget_bytes(dev_base, avail_ram);
        if (avail_ram > 0ull) {
            usable = (std::min)(usable, compute_hexagon_auto_budget_bytes(0ull, avail_ram));
        }
    }
    if (is_single_session && !explicit_vram_budget.has_value() && dev_total == 0ull) {
        usable = (std::min)(usable, kHexagonSingleSessionSafeVmemBytes);
    }
    if (explicit_vram_budget.has_value()) {
        usable = (std::min)(usable, *explicit_vram_budget);
    }
    return usable;
}

/// Return true when `GGML_HEXAGON_HOSTBUF` is explicitly enabled (non-zero integer value,
/// matching `ggml-hexagon`'s `atoi(str_hostbuf) != 0` parsing).
inline bool is_hexagon_hostbuf_enabled(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') {
        return false;
    }
    return std::atoi(env_val) != 0;
}

/// Resolve `llama_model_params::no_host` for a stage worker.
/// - Explicit `--no-host` / `--host-buf` in `engine_args` always wins.
/// - Otherwise on Hexagon, disable host buffer (`no_host = true`) unless
///   `GGML_HEXAGON_HOSTBUF` is explicitly enabled.
/// - On all other backends, preserve llama.cpp's default (`false`).
inline bool resolve_stage_model_no_host(
    std::optional<bool> explicit_no_host,
    const std::string& resolved_backend,
    const char* hostbuf_env) noexcept {
    if (explicit_no_host.has_value()) {
        return *explicit_no_host;
    }
    if (resolved_backend == "hexagon") {
        return !is_hexagon_hostbuf_enabled(hostbuf_env);
    }
    return false;
}

enum class StageLoadMode {
    Auto,
    None,
    Mmap,
    Mlock,
    MmapMlock,
};

inline const char* stage_load_mode_name(StageLoadMode mode) noexcept {
    switch (mode) {
    case StageLoadMode::Auto:      return "auto";
    case StageLoadMode::None:      return "none";
    case StageLoadMode::Mmap:      return "mmap";
    case StageLoadMode::Mlock:     return "mlock";
    case StageLoadMode::MmapMlock: return "mmap_mlock";
    }
    return "auto";
}

/// Resolve model weight load mode for a stage worker.
/// - Explicit `--mlock` / `--mmap` / `--no-mmap` always win.
/// - With CPU MoE spill (`any_cpu_moe == true`): eager RAM (`None`) when weights fit safe RAM
///   headroom, otherwise file-backed `Mmap` to prevent OOM.
/// - Without CPU MoE spill (`any_cpu_moe == false`): `Auto` when weights fit safe RAM headroom,
///   otherwise explicit `Mmap` so backends with `mmap_support == false` (e.g. Hexagon HTP0) do
///   not cause `LLAMA_LOAD_MODE_AUTO` to disable mmap/lazy-read for large CPU input/PLE tables
///   while GPU/HTP tensors still cleanly allocate in device DMA buffers.
inline StageLoadMode resolve_stage_load_mode(
    bool use_mlock,
    std::optional<bool> explicit_use_mmap,
    bool any_cpu_moe,
    bool fits_ram_for_eager_load) noexcept {
    if (use_mlock) {
        return (explicit_use_mmap.has_value() && !*explicit_use_mmap)
            ? StageLoadMode::Mlock
            : StageLoadMode::MmapMlock;
    }
    if (explicit_use_mmap.has_value()) {
        return *explicit_use_mmap ? StageLoadMode::Mmap : StageLoadMode::None;
    }
    if (any_cpu_moe) {
        return fits_ram_for_eager_load ? StageLoadMode::None : StageLoadMode::Mmap;
    }
    return fits_ram_for_eager_load ? StageLoadMode::Auto : StageLoadMode::Mmap;
}

enum class StageLazyMode {
    Auto,
    On,
    Off,
};

inline const char* stage_lazy_mode_name(StageLazyMode mode) noexcept {
    switch (mode) {
    case StageLazyMode::Auto: return "auto";
    case StageLazyMode::On:   return "on";
    case StageLazyMode::Off:  return "off";
    }
    return "auto";
}

/// Resolve model lazy-read mode (`llama_model_params::lazy_mode`) for a stage worker.
/// Always returns `On` on Hexagon or whenever stage weights do not fit safe eager RAM headroom,
/// so `TENSOR_READ_LAZY` PLE tables stay lazy `CPU_Mapped` (`prefetch_size = 0`) even for
/// smaller 2-3 GiB tables or when `--no-mmap` is set.
inline StageLazyMode resolve_stage_lazy_mode(
    const std::string& resolved_backend,
    bool fits_ram_for_eager_load) noexcept {
    if (resolved_backend == "hexagon" || !fits_ram_for_eager_load) {
        return StageLazyMode::On;
    }
    return StageLazyMode::Auto;
}

/// Parse `--hexagon-sessions` / `ACCORD_HEXAGON_SESSIONS` value: `"auto"` (-> 0) or `"1".."4"`.
inline bool parse_hexagon_sessions_spec(const std::string& raw, int& out_sessions) noexcept {
    const std::string s = to_lower_ascii(trim_ascii(raw));
    if (s == "auto") {
        out_sessions = 0;
        return true;
    }
    uint64_t v = 0ull;
    if (!parse_u64_strict(s, v) || v < 1ull || v > static_cast<uint64_t>(kMaxHexagonVirtualSessions)) {
        return false;
    }
    out_sessions = static_cast<int>(v);
    return true;
}

/// Compute target Hexagon virtual session count (`1..=4`) from memory budget and optional explicit count.
/// When `explicit_n > 0`, returns `clamp(explicit_n, 1, 4)`.
/// When `explicit_n <= 0` (`auto`), returns `1` for budgets `<= 3.1 GiB`, otherwise
/// `clamp(ceil(budget_bytes / 3.0 GiB), 1, 4)`.
inline uint32_t compute_hexagon_session_count(uint64_t budget_bytes, int explicit_n = 0) noexcept {
    if (explicit_n > 0) {
        const uint32_t n = static_cast<uint32_t>(explicit_n);
        return (std::min<uint32_t>)(n, kMaxHexagonVirtualSessions);
    }
    if (budget_bytes <= kHexagonSingleSessionThresholdBytes) {
        return 1u;
    }
    const uint64_t q = budget_bytes / kHexagonTargetBytesPerSession;
    const uint64_t r = budget_bytes % kHexagonTargetBytesPerSession;
    const uint64_t needed = q + (r != 0ull ? 1ull : 0ull);
    const uint64_t clamped = (std::min<uint64_t>)(
        (std::max<uint64_t>)(needed, 1ull),
        static_cast<uint64_t>(kMaxHexagonVirtualSessions));
    return static_cast<uint32_t>(clamped);
}

/// Format `GGML_HEXAGON_DEVICES` value for `session_count` virtual sessions on physical NPU `HTP0`.
/// Returns empty string when `session_count <= 1` (single-session default).
inline std::string format_hexagon_devices_env(uint32_t session_count) {
    if (session_count <= 1u) {
        return {};
    }
    const uint32_t n = (std::min<uint32_t>)(session_count, kMaxHexagonVirtualSessions);
    std::string out;
    out.reserve(static_cast<size_t>(n) * 7u);
    for (uint32_t i = 0u; i < n; ++i) {
        if (i > 0u) {
            out += ',';
        }
        out += "HTP0:";
        out += std::to_string(i);
    }
    return out;
}

/// Deterministically assign active layers (`layer_bytes[l] > 0`) to `n_sessions` virtual sessions.
/// - Fresh assignment (no valid pinned active layer): exact 1D Painter's Partition DP over active
///   layers in ascending `layer_id` order into `K = min(n_sessions, m)` contiguous non-empty ranges
///   minimizing the maximum session byte sum (`max_s sum(range_s)`).
/// - Incremental `KEEP_EXISTING` assignment (at least one valid pinned active layer): pinned layers
///   retain their existing session (`0 <= sid < n_sessions`), and remaining unpinned active layers
///   are assigned in ascending `layer_id` order to the least-loaded session (tie-break: session of
///   the immediately preceding assigned active layer in `layer_id` order, else lowest session index).
/// Empty layers (`layer_bytes[l] == 0`) map to session `0`.
inline std::vector<uint32_t> assign_layers_to_sessions(
    uint32_t n_sessions,
    const std::vector<uint64_t>& layer_bytes,
    const std::vector<int32_t>& pinned_sessions,
    std::vector<uint64_t>* out_session_bytes = nullptr) {
    const size_t n_layers = layer_bytes.size();
    const uint32_t eff_sessions = (n_sessions == 0u) ? 1u : n_sessions;
    std::vector<uint32_t> out(n_layers, 0u);
    std::vector<uint64_t> loads(eff_sessions, 0ull);

    auto sat_add = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a > (std::numeric_limits<uint64_t>::max)() - b)
            ? (std::numeric_limits<uint64_t>::max)()
            : (a + b);
    };

    if (eff_sessions == 1u) {
        for (size_t l = 0u; l < n_layers; ++l) {
            loads[0] = sat_add(loads[0], layer_bytes[l]);
        }
        if (out_session_bytes != nullptr) {
            *out_session_bytes = std::move(loads);
        }
        return out;
    }

    // Collect active layers in ascending layer_id order and detect any valid pinned session.
    std::vector<size_t> active;
    active.reserve(n_layers);
    std::vector<uint8_t> is_pinned(n_layers, 0u);
    bool has_pinned = false;

    for (size_t l = 0u; l < n_layers; ++l) {
        if (layer_bytes[l] == 0ull) {
            out[l] = 0u;
            continue;
        }
        active.push_back(l);
        if (l < pinned_sessions.size() &&
            pinned_sessions[l] >= 0 &&
            static_cast<uint32_t>(pinned_sessions[l]) < eff_sessions) {
            const uint32_t sid = static_cast<uint32_t>(pinned_sessions[l]);
            out[l] = sid;
            loads[sid] = sat_add(loads[sid], layer_bytes[l]);
            is_pinned[l] = 1u;
            has_pinned = true;
        }
    }

    const size_t m = active.size();
    if (m == 0u) {
        if (out_session_bytes != nullptr) {
            *out_session_bytes = std::move(loads);
        }
        return out;
    }

    if (!has_pinned) {
        // Fresh assignment: exact 1D Painter's Partition DP into K = min(eff_sessions, m)
        // contiguous non-empty ranges minimizing max_s sum(range_s).
        const uint32_t k_parts = static_cast<uint32_t>((std::min<size_t>)(eff_sessions, m));
        if (k_parts == 1u) {
            for (const size_t l : active) {
                out[l] = 0u;
                loads[0] = sat_add(loads[0], layer_bytes[l]);
            }
            if (out_session_bytes != nullptr) {
                *out_session_bytes = std::move(loads);
            }
            return out;
        }

        std::vector<uint64_t> pref(m + 1u, 0ull);
        for (size_t i = 0u; i < m; ++i) {
            pref[i + 1u] = sat_add(pref[i], layer_bytes[active[i]]);
        }

        const size_t stride = m + 1u;
        const uint64_t kInf = (std::numeric_limits<uint64_t>::max)();
        std::vector<uint64_t> dp(static_cast<size_t>(k_parts + 1u) * stride, kInf);
        std::vector<size_t> split(static_cast<size_t>(k_parts + 1u) * stride, 0u);

        for (size_t i = 1u; i <= m; ++i) {
            dp[1u * stride + i] = pref[i];
            split[1u * stride + i] = 0u;
        }

        for (uint32_t k = 2u; k <= k_parts; ++k) {
            for (size_t i = static_cast<size_t>(k); i <= m; ++i) {
                uint64_t best = kInf;
                size_t best_j = static_cast<size_t>(k - 1u);
                for (size_t j = static_cast<size_t>(k - 1u); j < i; ++j) {
                    const uint64_t right_sum = pref[i] - pref[j];
                    const uint64_t cand = (std::max)(
                        dp[static_cast<size_t>(k - 1u) * stride + j], right_sum);
                    if (cand < best) {
                        best = cand;
                        best_j = j;
                    }
                }
                dp[static_cast<size_t>(k) * stride + i] = best;
                split[static_cast<size_t>(k) * stride + i] = best_j;
            }
        }

        std::vector<size_t> bounds(static_cast<size_t>(k_parts) + 1u, 0u);
        bounds[k_parts] = m;
        size_t cur_i = m;
        for (uint32_t k = k_parts; k >= 1u; --k) {
            const size_t prev_j = split[static_cast<size_t>(k) * stride + cur_i];
            bounds[k - 1u] = prev_j;
            cur_i = prev_j;
        }

        for (uint32_t s = 0u; s < k_parts; ++s) {
            for (size_t idx = bounds[s]; idx < bounds[s + 1u]; ++idx) {
                const size_t l = active[idx];
                out[l] = s;
                loads[s] = sat_add(loads[s], layer_bytes[l]);
            }
        }
    } else {
        // Incremental KEEP_EXISTING assignment: keep pinned layers fixed and place remaining
        // unpinned active layers in ascending layer_id order on the least-loaded session
        // (tie-break: prefer immediately preceding assigned active layer's session, else lowest s).
        bool has_prev_sid = false;
        uint32_t prev_sid = 0u;
        for (const size_t l : active) {
            if (is_pinned[l] != 0u) {
                prev_sid = out[l];
                has_prev_sid = true;
                continue;
            }
            uint32_t best_sid = 0u;
            uint64_t best_bytes = loads[0];
            for (uint32_t s = 1u; s < eff_sessions; ++s) {
                if (loads[s] < best_bytes) {
                    best_bytes = loads[s];
                    best_sid = s;
                }
            }
            if (has_prev_sid && loads[prev_sid] == best_bytes) {
                best_sid = prev_sid;
            }
            out[l] = best_sid;
            loads[best_sid] = sat_add(loads[best_sid], layer_bytes[l]);
            prev_sid = best_sid;
            has_prev_sid = true;
        }
    }

    if (out_session_bytes != nullptr) {
        *out_session_bytes = std::move(loads);
    }
    return out;
}

/// Determine whether the stage may need recurrent-state rollback snapshots (`cp.n_rs_seq > 0`).
/// Non-output stages (`!has_output_head`) receive `--drafter none` from Accord even when the
/// output-head owner stage runs speculative decoding; gate their rollback strictly on `eff_window > 1`
/// (cluster drafting disabled passes `--max-window 1`). Output-head stages enable rollback only when
/// drafting is active (`drafter_mode != "none"` and, for `auto`, MTP/draft model is available).
inline bool compute_drafter_could_rollback(
    bool has_output_head,
    uint32_t eff_window,
    const std::string& drafter_mode,
    int32_t probe_n_mtp_layers,
    bool has_draft_model_path) noexcept {
    if (!has_output_head) {
        return eff_window > 1u;
    }
    return (drafter_mode != "none") &&
           (drafter_mode != "auto" || probe_n_mtp_layers > 0 || has_draft_model_path);
}

/// Compute effective recurrent-state rollback snapshot depth (`cp.n_rs_seq`).
/// A speculative verify window of `eff_window` tokens keeps at least 1 committed token,
/// so the maximum rollback distance is `eff_window - 1`. When no drafter can trigger
/// speculative rollback (or `eff_window <= 1`), returns `0` to disable `rs_replay` overhead.
inline uint32_t compute_effective_n_rs_seq(uint32_t eff_window, bool drafter_could_rollback) noexcept {
    if (!drafter_could_rollback || eff_window <= 1u) {
        return 0u;
    }
    return eff_window - 1u;
}

struct DefaultBatchConfig {
    uint32_t batch = 512u;
    uint32_t ubatch = 512u;
};

/// Resolve backend- and platform-aware default `(n_batch, n_ubatch)`.
/// Preserves mobile/Hexagon/iOS Metal guards strictly untouched while tuning desktop
/// CUDA/HIP/Vulkan/macOS-Metal/CPU defaults for prefill throughput and scratch VRAM balance.
inline DefaultBatchConfig compute_default_batch_ubatch(
    bool is_cpu_only,
    const std::string& resolved_backend,
    bool is_ios,
    bool is_android) noexcept {
    if (is_cpu_only) {
        if (is_ios || is_android) {
            return {512u, 512u};
        }
        return {1024u, 512u};
    }
    if (resolved_backend == "cuda" || resolved_backend == "hip") {
        return {2048u, 1024u};
    }
    if (resolved_backend == "hexagon") {
        // Keep ubatch=256 / batch=512 by default on Hexagon HTP to stay within
        // VTCM / vmem compute scratch ceilings on v73 (explicit -b/-ub overrides).
        return {512u, 256u};
    }
    if (resolved_backend == "opencl") {
        return {1024u, 512u};
    }
    if (resolved_backend == "metal") {
        return is_ios ? DefaultBatchConfig{1024u, 256u} : DefaultBatchConfig{1024u, 1024u};
    }
    if (resolved_backend == "vulkan") {
        return (is_ios || is_android) ? DefaultBatchConfig{1024u, 512u} : DefaultBatchConfig{1024u, 1024u};
    }
    return {512u, 512u};
}

/// Pure metadata fallback parameters for estimating stage KV + recurrent state bytes
/// when the libllama `llama_model_stage_estimate_kv_bytes` C API is unavailable.
struct StageKvFallbackParams {
    int32_t stage_lo = 0;
    int32_t stage_hi = 0;
    int32_t max_context = 0;
    int32_t n_head_kv = 1;
    int32_t key_length = 64;
    int32_t value_length = 64;
    uint32_t full_attention_interval = 0; // 0 = all attention; N > 1 = every Nth layer (1-based) is attention
    uint32_t sliding_window = 0;          // 0 = no SWA; > 0 = SWA window size for non-full layers (or all if interval == 0)
    uint32_t sliding_window_pattern = 0;  // 0 = all layers SWA when sliding_window > 0; N > 1 = every Nth layer full
    double kv_elem_bytes = 2.0;           // bytes per KV element (e.g. 2.0 for F16, ~1.0625 for Q8_0)
    uint64_t recurrent_layer_bytes = 0;   // per-recurrent-layer base state bytes (n_rs_seq == 0)
    uint32_t n_rs_seq = 0;
    bool rs_replay = false;
};

inline uint64_t estimate_stage_kv_bytes_fallback(const StageKvFallbackParams& p) noexcept {
    if (p.stage_hi <= p.stage_lo || p.max_context <= 0) {
        return 0ull;
    }
    const uint64_t kv_ctx = static_cast<uint64_t>(p.max_context);
    const uint64_t n_head_kv = static_cast<uint64_t>((std::max<int32_t>)(1, p.n_head_kv));
    const uint64_t k_dim = static_cast<uint64_t>((std::max<int32_t>)(1, p.key_length));
    const uint64_t v_dim = static_cast<uint64_t>((std::max<int32_t>)(0, p.value_length));
    const uint64_t swa_padded = (p.sliding_window > 0u)
        ? (((static_cast<uint64_t>(p.sliding_window) + 2048ull + 255ull) / 256ull) * 256ull)
        : kv_ctx;
    const uint64_t swa_ctx = (p.sliding_window > 0u) ? (std::min)(kv_ctx, swa_padded) : kv_ctx;

    double total = 0.0;
    for (int32_t il = p.stage_lo; il < p.stage_hi; ++il) {
        const uint32_t uil = static_cast<uint32_t>(il);
        const bool is_recr = (p.full_attention_interval > 1u) &&
                             (((uil + 1u) % p.full_attention_interval) != 0u);
        if (is_recr) {
            const uint64_t mult = p.rs_replay ? 1ull : (1ull + static_cast<uint64_t>(p.n_rs_seq));
            total += static_cast<double>(p.recurrent_layer_bytes * mult);
            continue;
        }
        bool is_swa = false;
        if (p.sliding_window > 0u) {
            is_swa = (p.sliding_window_pattern <= 1u)
                ? (p.sliding_window_pattern == 0u)
                : (((uil + 1u) % p.sliding_window_pattern) != 0u);
        }
        const uint64_t ctx_len = is_swa ? swa_ctx : kv_ctx;
        total += static_cast<double>(ctx_len) * static_cast<double>(n_head_kv) *
                 static_cast<double>(k_dim + v_dim) * p.kv_elem_bytes;
    }
    return static_cast<uint64_t>(total);
}

/// Pick the key of the least-recently-used entry in an associative map whose value exposes
/// `uint64_t last_access_seq`. Returns `map.end()` when the map is empty.
template <typename MapT>
inline typename MapT::iterator find_lru_map_victim(MapT& entries) noexcept {
    auto it = entries.begin();
    if (it == entries.end()) {
        return it;
    }
    auto victim = it;
    for (++it; it != entries.end(); ++it) {
        if (it->second.last_access_seq < victim->second.last_access_seq) {
            victim = it;
        }
    }
    return victim;
}

/// Returns true when embedded or external MTP may attempt upstream zero-copy device `h_nextn`
/// state handoff (`llama_set_embeddings_nextn_dev` + `llama_set_ctx_state_src`).
/// Restricted to single-GPU non-shared-memory, non-chained-head configurations where both target
/// and draft contexts run on the same GPU device; CPU-only and multi-device setups stay on host.
inline bool can_use_mtp_dev_rows(bool is_cpu_only,
                                 bool is_multi_device,
                                 bool is_mem_shared,
                                 bool chain_heads,
                                 bool target_on_gpu,
                                 bool draft_on_gpu,
                                 bool env_allow = true) noexcept {
    return env_allow &&
           !is_cpu_only &&
           !is_multi_device &&
           !is_mem_shared &&
           !chain_heads &&
           target_on_gpu &&
           draft_on_gpu;
}

/// Returns true if `target_lids` is non-empty and strictly ascending (`a < b`).
/// Required for `llama_set_embeddings_layer_inp_dev`, which packs layer inputs in ascending id order.
template <typename IntT>
inline bool are_target_layers_strictly_ascending(const std::vector<IntT>& target_lids) noexcept {
    if (target_lids.empty()) {
        return false;
    }
    for (size_t i = 1; i < target_lids.size(); ++i) {
        if (!(target_lids[i - 1] < target_lids[i])) {
            return false;
        }
    }
    return true;
}

/// Returns true when DFlash / DFlash2 may attempt upstream zero-copy device layer inputs
/// (`llama_set_embeddings_layer_inp_dev` + `llama_batch_ext_add_embd_row`).
/// Only eligible when all target tap layers are local (`!has_remote_layers`), not in
/// `HeadOutput` mode (which buffers host local taps in a FIFO queue for overlapped prefill),
/// strictly ascending, and both target and draft contexts share a single GPU device.
inline bool can_use_dflash2_dev_features(bool is_cpu_only,
                                         bool is_multi_device,
                                         bool has_remote_layers,
                                         bool target_on_gpu,
                                         bool draft_on_gpu,
                                         bool target_layers_strictly_ascending,
                                         bool env_allow = true,
                                         bool head_output = false) noexcept {
    return env_allow &&
           !head_output &&
           !is_cpu_only &&
           !is_multi_device &&
           !has_remote_layers &&
           target_on_gpu &&
           draft_on_gpu &&
           target_layers_strictly_ascending;
}

/// Execution plan for deferred MTP KV advancement over accepted tokens `[0..kept)`.
struct MtpDeferredPlan {
    bool valid = false;
    bool use_dev_rows = false;
    uint32_t n_decode = 0u;        // Number of tokens `[0..kept)` to decode into MTP context
    int32_t pending_dev_slot = -1; // `tgt_n_batch + seq_id` scratch slot in `h_nextn_dev`
    int32_t next_pending_row = -1; // `kept - 1` row index in target `h_nextn` buffer
};

/// Compute deferred `[0..kept)` decode bounds and device-row indices for MTP catch-up.
/// Rejects invalid counts or multi-chunk batches (`chunk_len > tgt_n_batch`) where target's
/// `h_nextn` buffer only retains the final target sub-chunk.
inline MtpDeferredPlan plan_mtp_deferred_decode(uint32_t chunk_pos,
                                                uint32_t chunk_len,
                                                uint32_t kept,
                                                uint32_t mtp_n_ctx,
                                                uint32_t tgt_n_batch,
                                                uint32_t tgt_n_seq_max,
                                                int32_t seq_id,
                                                bool dev_rows_enabled) noexcept {
    MtpDeferredPlan plan;
    if (chunk_len == 0u || kept == 0u || kept > chunk_len) {
        return plan;
    }
    if (tgt_n_batch == 0u || chunk_len > tgt_n_batch) {
        return plan;
    }
    if (static_cast<uint64_t>(chunk_pos) + static_cast<uint64_t>(kept) >
        static_cast<uint64_t>(mtp_n_ctx)) {
        return plan;
    }
    plan.valid = true;
    plan.n_decode = kept;
    plan.next_pending_row = static_cast<int32_t>(kept - 1u);
    if (dev_rows_enabled &&
        seq_id >= 0 &&
        static_cast<uint32_t>(seq_id) < tgt_n_seq_max &&
        static_cast<uint64_t>(tgt_n_batch) + static_cast<uint64_t>(seq_id) <=
            static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())) {
        plan.use_dev_rows = true;
        plan.pending_dev_slot = static_cast<int32_t>(tgt_n_batch) + seq_id;
    }
    return plan;
}

/// Map token index `k` in `[0..kept)` to its state row inside target's `h_nextn_dev` buffer:
/// `k == 0` reads the uploaded `pending_h` scratch slot (`tgt_n_batch + seq_id`), while
/// `k >= 1` reads row `k - 1` produced directly by the preceding token in the same target decode.
inline int32_t mtp_dev_state_row_for_token(uint32_t k, int32_t pending_dev_slot) noexcept {
    return (k == 0u) ? pending_dev_slot : static_cast<int32_t>(k - 1u);
}

/// Validate runtime stage bounds for `--head-output`: requires Stage 0 (`stage_lo == 0`)
/// with a strict prefix of layers (`stage_hi < total_layers`).
inline void validate_head_output_stage(bool head_output,
                                       int32_t stage_lo,
                                       int32_t stage_hi,
                                       int32_t total_layers) {
    if (!head_output) {
        return;
    }
    if (total_layers <= 0 || stage_lo != 0 || stage_hi <= 0 || stage_hi >= total_layers) {
        throw std::runtime_error(
            "--head-output requires stage_lo == 0 and stage_hi < n_layer (got [" +
            std::to_string(stage_lo) + ".." + std::to_string(stage_hi) + ")/" +
            std::to_string(total_layers) + ")");
    }
}

/// Determine whether a stage owns the final Tail output head (and whether it should
/// suppress the output head when `--role stage` reaches `stage_hi == total_layers` under HeadOutput).
inline bool resolve_is_final_stage(int32_t stage_hi,
                                   int32_t total_layers,
                                   bool role_is_stage) noexcept {
    return (stage_hi == total_layers) && !role_is_stage;
}

/// Pure capability and callback registration resolution for an ACRD 0.6.0 stage worker.
struct StageCapabilityFlags {
    bool in_place_head_embed = false;
    bool output_head = false;
    bool stage_output_step = false;
    bool tokenizer = false;
    bool native_draft = false;
    bool no_hidden_out = true;
    bool virtual_slice = true;
    bool register_on_stage_output_step = false;
    bool register_on_chat_prepare_json = false;
    bool register_on_collect_taps = false;
};

inline StageCapabilityFlags resolve_stage_capabilities(bool is_first_stage,
                                                       bool is_final_stage,
                                                       bool head_output,
                                                       bool has_vocab,
                                                       bool drafter_active,
                                                       bool has_owned_taps) noexcept {
    const bool owns_output = is_final_stage || head_output;
    const bool allow_tokenizer = has_vocab && (is_first_stage || owns_output);
    StageCapabilityFlags flags;
    flags.in_place_head_embed = is_first_stage;
    flags.output_head = owns_output;
    flags.stage_output_step = owns_output;
    flags.tokenizer = allow_tokenizer;
    flags.native_draft = owns_output && drafter_active;
    flags.no_hidden_out = true;
    flags.virtual_slice = true;
    flags.register_on_stage_output_step = owns_output;
    flags.register_on_chat_prepare_json = allow_tokenizer;
    flags.register_on_collect_taps = (!owns_output) && has_owned_taps;
    return flags;
}

/// Validate `StageOutputStep` position against Stage 0's `cur_pos` in `HeadOutput` mode and
/// return the step's end position (`req_pos + n_tokens`) to report in `new_committed_pos`.
/// - During overlapped intermediate prefill drafter-feed (`allow_overlapped_prefill_feed == true`,
///   i.e., `OP_FLAG_NO_HIDDEN_OUT && !OP_FLAG_PREFILL_FINAL`), Stage 0 may have already forwarded
///   chunk `k+1`, so `stage0_cur_pos >= req_pos + n_tokens` is valid and `req_pos + n_tokens` is
///   returned without rewinding Stage 0's cursor.
/// - For `PREFILL_FINAL` and decode/verify steps (`allow_overlapped_prefill_feed == false`),
///   strict lockstep (`stage0_cur_pos == req_pos + n_tokens`) is enforced.
inline uint32_t validate_head_output_step_position(uint32_t stage0_cur_pos,
                                                   uint32_t req_pos,
                                                   uint32_t n_tokens,
                                                   bool allow_overlapped_prefill_feed) {
    if (n_tokens == 0u) {
        throw std::runtime_error("HeadOutput StageOutputStep requires n_tokens > 0");
    }
    const uint64_t expected_pos_u64 =
        static_cast<uint64_t>(req_pos) + static_cast<uint64_t>(n_tokens);
    if (expected_pos_u64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        throw std::runtime_error("HeadOutput StageOutputStep position overflow");
    }
    if (allow_overlapped_prefill_feed) {
        if (static_cast<uint64_t>(stage0_cur_pos) < expected_pos_u64) {
            throw std::runtime_error(
                "HeadOutput overlapped StageOutputStep position ahead of Stage 0: cur_pos=" +
                std::to_string(stage0_cur_pos) + ", expected >= " +
                std::to_string(expected_pos_u64));
        }
    } else if (static_cast<uint64_t>(stage0_cur_pos) != expected_pos_u64) {
        throw std::runtime_error(
            "HeadOutput StageOutputStep position mismatch: Stage 0 cur_pos=" +
            std::to_string(stage0_cur_pos) + ", expected " + std::to_string(expected_pos_u64));
    }
    return static_cast<uint32_t>(expected_pos_u64);
}

/// One locally captured target-layer activation buffer for a single Stage 0 forward chunk.
struct HeadLocalTapLayer {
    uint32_t lid = 0;         // 1-based layer_inp index passed to llama_get_embeddings_layer_inp
    uint32_t tap_width = 0;   // floats per token row (== target n_embd)
    std::vector<float> data;  // [n_tokens * tap_width]
};

/// All local Stage 0 tap layers captured for a single forward chunk `[pos .. pos + n_tokens)`.
struct HeadLocalTapChunk {
    uint32_t pos = 0;
    uint32_t n_tokens = 0;
    std::vector<HeadLocalTapLayer> layers;
};

/// Strict FIFO queue of Stage 0 local tap chunks keyed by `(pos, n_tokens)` so overlapped
/// `HeadOutput` prefill (`PrefillChunk(k+1)` before `StageOutputStep(k)`) preserves chunk `k`'s
/// local DFlash2 features without clobbering. Fail-closed on any mismatch or depth overflow.
class HeadLocalTapQueue {
public:
    static constexpr size_t kMaxDepth = 64u;

    void clear() noexcept {
        queue_.clear();
    }

    bool empty() const noexcept {
        return queue_.empty();
    }

    size_t size() const noexcept {
        return queue_.size();
    }

    /// Drop any trailing buffered chunks that extend past `rollback_pos` (no-op during
    /// monotonic forward / overlapped prefill when all queued chunks end at `<= rollback_pos`).
    void discard_from(uint32_t rollback_pos) noexcept {
        while (!queue_.empty()) {
            const auto& back = queue_.back();
            const uint64_t back_end =
                static_cast<uint64_t>(back.pos) + static_cast<uint64_t>(back.n_tokens);
            if (back_end > static_cast<uint64_t>(rollback_pos)) {
                queue_.pop_back();
            } else {
                break;
            }
        }
    }

    void push(HeadLocalTapChunk chunk) {
        if (chunk.n_tokens == 0u) {
            throw std::runtime_error("HeadLocalTapQueue::push requires n_tokens > 0");
        }
        const uint64_t end_u64 =
            static_cast<uint64_t>(chunk.pos) + static_cast<uint64_t>(chunk.n_tokens);
        if (end_u64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
            throw std::runtime_error("HeadLocalTapQueue::push position overflow");
        }
        if (queue_.size() >= kMaxDepth) {
            throw std::runtime_error(
                "HeadLocalTapQueue overflow: depth reached max " + std::to_string(kMaxDepth));
        }
        if (!queue_.empty()) {
            const auto& back = queue_.back();
            const uint64_t back_end =
                static_cast<uint64_t>(back.pos) + static_cast<uint64_t>(back.n_tokens);
            if (static_cast<uint64_t>(chunk.pos) < back_end) {
                throw std::runtime_error(
                    "HeadLocalTapQueue non-monotonic push: chunk pos=" + std::to_string(chunk.pos) +
                    " overlaps previous end=" + std::to_string(back_end));
            }
        }
        for (const auto& layer : chunk.layers) {
            if (layer.tap_width == 0u) {
                throw std::runtime_error(
                    "HeadLocalTapQueue::push layer lid=" + std::to_string(layer.lid) +
                    " has zero tap_width");
            }
            const size_t expected_floats =
                static_cast<size_t>(chunk.n_tokens) * static_cast<size_t>(layer.tap_width);
            if (layer.data.size() != expected_floats) {
                throw std::runtime_error(
                    "HeadLocalTapQueue::push layer lid=" + std::to_string(layer.lid) +
                    " size mismatch: got " + std::to_string(layer.data.size()) +
                    ", expected " + std::to_string(expected_floats));
            }
        }
        queue_.push_back(std::move(chunk));
    }

    HeadLocalTapChunk pop_exact(uint32_t expected_pos, uint32_t expected_n_tokens) {
        if (queue_.empty()) {
            throw std::runtime_error(
                "HeadOutput local tap queue is empty (expected pos=" +
                std::to_string(expected_pos) + ", n_tokens=" +
                std::to_string(expected_n_tokens) + ")");
        }
        const auto& front = queue_.front();
        if (front.pos != expected_pos || front.n_tokens != expected_n_tokens) {
            throw std::runtime_error(
                "HeadOutput local tap queue mismatch: front=(pos=" +
                std::to_string(front.pos) + ", n_tokens=" + std::to_string(front.n_tokens) +
                "), expected=(pos=" + std::to_string(expected_pos) + ", n_tokens=" +
                std::to_string(expected_n_tokens) + ")");
        }
        HeadLocalTapChunk out = std::move(queue_.front());
        queue_.pop_front();
        return out;
    }

private:
    std::deque<HeadLocalTapChunk> queue_;
};

// Select the argmax token index and, when p_min > 0, its softmax probability from raw logits.
// Safely ignores -INFINITY (such as trimmed-vocab entries) and NaN values; rejects +INFINITY.
// When p_min <= 0, takes an argmax-only fast path with zero expf() calls (sets out_prob = 1.0f).
// When p_min > 0, uses FP32 std::expf with a -24.0f logit cutoff and exits early once sum_exp
// exceeds 1 / p_min (guaranteeing 1 / sum_exp < p_min), returning an upper bound strictly below
// p_min so callers rejecting out_prob < p_min make the exact same accept/reject decision.
inline bool select_top1_with_prob(const float* logits,
                                  int32_t n_vocab,
                                  int32_t& out_id,
                                  float& out_prob,
                                  float p_min = 0.0f) noexcept {
    if (!logits || n_vocab <= 0) {
        return false;
    }

    int32_t best_id = -1;
    float max_l = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isnan(v) && v > max_l) {
            max_l = v;
            best_id = i;
        }
    }
    if (best_id < 0 || !std::isfinite(max_l)) {
        return false;
    }

    if (!(p_min > 0.0f)) {
        out_id = best_id;
        out_prob = 1.0f;
        return true;
    }
    if (p_min > 1.0f) {
        out_id = best_id;
        out_prob = 0.0f;
        return true;
    }

    constexpr float kExpCutoff = 24.0f;
    const float cutoff = max_l - kExpCutoff;
    const double inv_p_min = 1.0 / static_cast<double>(p_min);
    // Account for i == best_id upfront (expf(0) == 1) so early exit can fire before best_id.
    double sum_exp = 1.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (i == best_id) {
            continue;
        }
        const float v = logits[i];
        if (v > cutoff) {
            sum_exp += static_cast<double>(std::exp(v - max_l));
            if (sum_exp > inv_p_min) {
                const float p_bound = static_cast<float>(1.0 / sum_exp);
                if (p_bound < p_min) {
                    out_id = best_id;
                    out_prob = p_bound;
                    return true;
                }
            }
        }
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        return false;
    }

    out_id = best_id;
    out_prob = static_cast<float>(1.0 / sum_exp);
    return true;
}

} // namespace accord_llama_wrapper
