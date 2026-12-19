// tools/accord-worker/acrd_expert_cache.hpp
//
// MIT License.
// Optional local SSD cache (`--cache-dir`) for Accord Expert Fabric workers.
// Stores raw per-expert quantized weight payloads keyed by 32-byte model hash,
// geometry, layer/expert indices, ggml formats, activation type, and payload sizes
// with atomic temp-file replacement, fast 64-bit payload checksums, and cap-based eviction.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace accord_expert_worker {

struct ExpertCacheKey {
    const uint8_t* model_hash = nullptr;  // 32 bytes (must be non-null and non-all-zero)
    uint32_t n_embd = 0;
    uint32_t ff_dim = 0;
    uint16_t layer_id = 0;
    uint16_t expert_id = 0;
    uint32_t gate_format_id = 0;
    uint32_t up_format_id = 0;
    uint32_t down_format_id = 0;
    uint32_t act_type = 0;
    uint32_t gate_len = 0;
    uint32_t up_len = 0;
    uint32_t down_len = 0;
};

class ExpertDiskCache {
public:
    static constexpr size_t kHeaderSize = 88u;
    static constexpr uint32_t kMaxWarnings = 16u;

    ExpertDiskCache() = default;
    ~ExpertDiskCache() = default;
    ExpertDiskCache(const ExpertDiskCache&) = delete;
    ExpertDiskCache& operator=(const ExpertDiskCache&) = delete;

    // Fast 4-lane word-at-a-time 64-bit streaming checksum (endian-independent).
    class FastChecksum64 {
    public:
        FastChecksum64() noexcept = default;

        void update(const uint8_t* data, size_t len) noexcept {
            if (!data || len == 0u) return;
            total_len_ += static_cast<uint64_t>(len);

            if (tail_len_ > 0u) {
                const size_t fill = (std::min)(len, size_t{ 32u } - tail_len_);
                std::memcpy(tail_ + tail_len_, data, fill);
                tail_len_ += fill;
                data += fill;
                len -= fill;
                if (tail_len_ == 32u) {
                    process_stripe(tail_);
                    tail_len_ = 0u;
                }
            }

            while (len >= 32u) {
                process_stripe(data);
                data += 32u;
                len -= 32u;
            }

            if (len > 0u) {
                std::memcpy(tail_, data, len);
                tail_len_ = len;
            }
        }

        uint64_t finish() const noexcept {
            uint64_t h = 0;
            if (total_len_ >= 32ull) {
                h = rotl64(v0_, 1) + rotl64(v1_, 7) + rotl64(v2_, 12) + rotl64(v3_, 18);
                h = merge_lane(h, v0_);
                h = merge_lane(h, v1_);
                h = merge_lane(h, v2_);
                h = merge_lane(h, v3_);
            } else {
                h = kC5;
            }
            h += total_len_;

            size_t off = 0u;
            while (off + 8u <= tail_len_) {
                h ^= mix_lane(0ull, read_le64(tail_ + off));
                h = rotl64(h, 27) * kC1 + kC4;
                off += 8u;
            }
            while (off < tail_len_) {
                h ^= static_cast<uint64_t>(tail_[off]) * kC5;
                h = rotl64(h, 11) * kC1;
                ++off;
            }

            h ^= h >> 30;
            h *= kC2;
            h ^= h >> 27;
            h *= kC3;
            h ^= h >> 31;
            return h;
        }

    private:
        static constexpr uint64_t kC1 = 0x9E3779B97F4A7C15ull;
        static constexpr uint64_t kC2 = 0xBF58476D1CE4E5B9ull;
        static constexpr uint64_t kC3 = 0x94D049BB133111EBull;
        static constexpr uint64_t kC4 = 0xD6E8FEB86659FD93ull;
        static constexpr uint64_t kC5 = 0xA0761D6478BD642Full;
        static constexpr uint64_t kNegC1 = 0x61C8864680B583EBull;  // (0 - kC1) mod 2^64

        static inline uint64_t rotl64(uint64_t x, int r) noexcept {
            return (x << r) | (x >> (64 - r));
        }

        static inline uint64_t mix_lane(uint64_t acc, uint64_t word) noexcept {
            acc += word * kC2;
            acc = rotl64(acc, 31);
            acc *= kC1;
            return acc;
        }

        static inline uint64_t merge_lane(uint64_t h, uint64_t v) noexcept {
            v = mix_lane(0ull, v);
            h ^= v;
            h = h * kC1 + kC4;
            return h;
        }

        inline void process_stripe(const uint8_t* p) noexcept {
            v0_ = mix_lane(v0_, read_le64(p + 0u));
            v1_ = mix_lane(v1_, read_le64(p + 8u));
            v2_ = mix_lane(v2_, read_le64(p + 16u));
            v3_ = mix_lane(v3_, read_le64(p + 24u));
        }

        uint64_t v0_ = kC1 + kC2;
        uint64_t v1_ = kC2;
        uint64_t v2_ = 0ull;
        uint64_t v3_ = kNegC1;
        uint64_t total_len_ = 0ull;
        uint8_t tail_[32] = {};
        size_t tail_len_ = 0u;
    };

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        enabled_.store(false, std::memory_order_release);
        root_dir_.clear();
        max_bytes_ = 0ull;
        tracked_bytes_ = 0ull;
        warn_count_ = 0u;
    }

    // Initialize the disk cache. When cache_dir is empty, stays disabled with zero filesystem calls.
    bool init(const std::string& cache_dir, uint64_t max_bytes = 0ull) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        enabled_.store(false, std::memory_order_release);
        root_dir_.clear();
        max_bytes_ = 0ull;
        tracked_bytes_ = 0ull;
        warn_count_ = 0u;

        if (cache_dir.empty()) {
            return true;
        }

        try {
            const std::filesystem::path root = std::filesystem::path(cache_dir) / "ef_v1";
            std::error_code ec;
            std::filesystem::create_directories(root, ec);
            if (ec) {
                log_warn_locked("failed to create cache directory", ec.message().c_str());
                return false;
            }

            uint64_t scanned_bytes = 0ull;
            const std::filesystem::path efx_ext(".efx");
            std::filesystem::recursive_directory_iterator it(
                root, std::filesystem::directory_options::skip_permission_denied, ec);
            const std::filesystem::recursive_directory_iterator end;
            while (!ec && it != end) {
                try {
                    std::error_code entry_ec;
                    const std::filesystem::path p = it->path();
                    const bool is_sym = it->is_symlink(entry_ec);
                    const bool is_reg = !entry_ec && !is_sym && it->is_regular_file(entry_ec);
                    if (is_reg) {
                        if (is_tmp_filename(p)) {
                            std::error_code rm_ec;
                            std::filesystem::remove(p, rm_ec);
                        } else if (p.extension() == efx_ext) {
                            const uintmax_t sz = it->file_size(entry_ec);
                            if (!entry_ec) {
                                const uint64_t sz64 = static_cast<uint64_t>(sz);
                                if (scanned_bytes <= (std::numeric_limits<uint64_t>::max)() - sz64) {
                                    scanned_bytes += sz64;
                                } else {
                                    scanned_bytes = (std::numeric_limits<uint64_t>::max)();
                                }
                            }
                        }
                    }
                } catch (...) {
                }
                it.increment(ec);
            }

            root_dir_ = root;
            max_bytes_ = max_bytes;
            tracked_bytes_ = scanned_bytes;
            enabled_.store(true, std::memory_order_release);

            if (max_bytes_ > 0ull && tracked_bytes_ > max_bytes_) {
                evict_if_needed_locked(std::string(), std::filesystem::path());
            }
            return true;
        } catch (const std::exception& e) {
            log_warn_locked("cache init exception", e.what());
            return false;
        } catch (...) {
            log_warn_locked("cache init unknown exception", nullptr);
            return false;
        }
    }

    bool enabled() const noexcept {
        return enabled_.load(std::memory_order_acquire);
    }

    uint64_t max_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return max_bytes_;
    }

    uint64_t tracked_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return tracked_bytes_;
    }

    std::filesystem::path expert_path(
        const uint8_t model_hash[32],
        uint16_t layer_id,
        uint16_t expert_id) const {
        if (!enabled_.load(std::memory_order_acquire) || !model_hash || is_all_zero_hash32(model_hash)) {
            return {};
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (!enabled_.load(std::memory_order_relaxed)) {
            return {};
        }
        return make_expert_path_locked(hex_encode_32(model_hash), layer_id, expert_id);
    }

    // Lightweight existence + exact file-size pre-check (non-mutating, no file read).
    bool has_entry_fast(const ExpertCacheKey& key) const noexcept {
        if (!enabled_.load(std::memory_order_acquire) || !is_valid_key(key)) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (!enabled_.load(std::memory_order_relaxed)) {
            return false;
        }
        try {
            const std::filesystem::path target_path =
                make_expert_path_locked(hex_encode_32(key.model_hash), key.layer_id, key.expert_id);
            std::error_code ec;
            const std::filesystem::file_status st = std::filesystem::symlink_status(target_path, ec);
            if (ec || !std::filesystem::exists(st) ||
                std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st)) {
                return false;
            }
            const uintmax_t actual_sz = std::filesystem::file_size(target_path, ec);
            if (ec) {
                return false;
            }
            return static_cast<uint64_t>(actual_sz) == expected_file_size(key);
        } catch (...) {
            return false;
        }
    }

    // Atomically write one expert entry to disk. Fail-safe: logs a rate-limited warning and
    // returns false on any I/O error without throwing.
    bool put(
        const ExpertCacheKey& key,
        const uint8_t* gate_ptr,
        const uint8_t* up_ptr,
        const uint8_t* down_ptr) noexcept {
        if (!enabled_.load(std::memory_order_acquire)) {
            return false;
        }
        if (!is_valid_key(key)) {
            return false;
        }
        if ((key.gate_len > 0u && !gate_ptr) ||
            (key.up_len > 0u && !up_ptr) ||
            (key.down_len > 0u && !down_ptr)) {
            return false;
        }

        std::lock_guard<std::mutex> lock(mu_);
        if (!enabled_.load(std::memory_order_relaxed)) {
            return false;
        }

        try {
            const std::string model_hex = hex_encode_32(key.model_hash);
            const std::filesystem::path layer_dir =
                root_dir_ / model_hex / format_layer_dir(key.layer_id);
            const std::filesystem::path target_path =
                layer_dir / format_expert_file(key.expert_id);

            std::error_code ec;
            std::filesystem::create_directories(layer_dir, ec);
            if (ec) {
                log_warn_locked("failed to create cache layer directory", ec.message().c_str());
                return false;
            }

            FastChecksum64 ck;
            if (key.gate_len > 0u) ck.update(gate_ptr, key.gate_len);
            if (key.up_len > 0u) ck.update(up_ptr, key.up_len);
            if (key.down_len > 0u) ck.update(down_ptr, key.down_len);
            const uint64_t checksum = ck.finish();

            uint8_t hdr[kHeaderSize] = {};
            encode_header(key, checksum, hdr);

            const uint64_t seq = tmp_seq_.fetch_add(1ull, std::memory_order_relaxed);
            const std::string tmp_name =
                target_path.filename().string() + ".tmp." +
                std::to_string(current_pid()) + "." + std::to_string(seq);
            const std::filesystem::path tmp_path = layer_dir / tmp_name;

            {
                std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
                if (!ofs) {
                    log_warn_locked("failed to open cache temp file for write", nullptr);
                    return false;
                }
                bool ok = write_exact(ofs, hdr, kHeaderSize);
                if (ok && key.gate_len > 0u) ok = write_exact(ofs, gate_ptr, key.gate_len);
                if (ok && key.up_len > 0u) ok = write_exact(ofs, up_ptr, key.up_len);
                if (ok && key.down_len > 0u) ok = write_exact(ofs, down_ptr, key.down_len);
                if (ok) {
                    ofs.flush();
                    ok = ofs.good();
                }
                ofs.close();
                if (!ok || ofs.fail()) {
                    std::error_code rm_ec;
                    std::filesystem::remove(tmp_path, rm_ec);
                    log_warn_locked("failed to write/flush cache temp file", nullptr);
                    return false;
                }
            }

            uint64_t prev_size = 0ull;
            {
                std::error_code st_ec;
                const std::filesystem::file_status st = std::filesystem::symlink_status(target_path, st_ec);
                if (!st_ec && std::filesystem::is_regular_file(st)) {
                    const uintmax_t sz = std::filesystem::file_size(target_path, st_ec);
                    if (!st_ec) {
                        prev_size = static_cast<uint64_t>(sz);
                    }
                }
            }

            if (!atomic_replace_file(tmp_path, target_path)) {
                std::error_code rm_ec;
                std::filesystem::remove(tmp_path, rm_ec);
                log_warn_locked("atomic rename into cache failed", nullptr);
                return false;
            }

            const uint64_t new_size = expected_file_size(key);
            if (tracked_bytes_ >= prev_size) {
                tracked_bytes_ -= prev_size;
            } else {
                tracked_bytes_ = 0ull;
            }
            if (tracked_bytes_ <= (std::numeric_limits<uint64_t>::max)() - new_size) {
                tracked_bytes_ += new_size;
            } else {
                tracked_bytes_ = (std::numeric_limits<uint64_t>::max)();
            }

            if (max_bytes_ > 0ull && tracked_bytes_ > max_bytes_) {
                evict_if_needed_locked(model_hex, target_path);
            }
            return true;
        } catch (const std::exception& e) {
            log_warn_locked("cache put exception", e.what());
            return false;
        } catch (...) {
            log_warn_locked("cache put unknown exception", nullptr);
            return false;
        }
    }

    // Strict validated read into caller-owned reusable vectors (avoids allocations on cache miss
    // and reuses vector capacity across hits).
    bool get(
        const ExpertCacheKey& key,
        std::vector<uint8_t>& out_gate,
        std::vector<uint8_t>& out_up,
        std::vector<uint8_t>& out_down) noexcept {
        if (!enabled_.load(std::memory_order_acquire)) {
            return false;
        }
        return get_impl(key, [&](uint8_t*& g_dst, uint8_t*& u_dst, uint8_t*& d_dst) -> bool {
            try {
                out_gate.resize(key.gate_len);
                out_up.resize(key.up_len);
                out_down.resize(key.down_len);
                g_dst = key.gate_len > 0u ? out_gate.data() : nullptr;
                u_dst = key.up_len > 0u ? out_up.data() : nullptr;
                d_dst = key.down_len > 0u ? out_down.data() : nullptr;
                return true;
            } catch (...) {
                return false;
            }
        });
    }

    // Strict validated read directly into caller-provided buffers (zero extra allocations).
    bool get_into(
        const ExpertCacheKey& key,
        uint8_t* out_gate,
        uint8_t* out_up,
        uint8_t* out_down) noexcept {
        if (!enabled_.load(std::memory_order_acquire)) {
            return false;
        }
        if ((key.gate_len > 0u && !out_gate) ||
            (key.up_len > 0u && !out_up) ||
            (key.down_len > 0u && !out_down)) {
            return false;
        }
        return get_impl(key, [&](uint8_t*& g_dst, uint8_t*& u_dst, uint8_t*& d_dst) -> bool {
            g_dst = out_gate;
            u_dst = out_up;
            d_dst = out_down;
            return true;
        });
    }

    void evict_if_needed(
        const uint8_t* protected_model_hash = nullptr,
        const std::filesystem::path& protected_path = {}) noexcept {
        if (!enabled_.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (!enabled_.load(std::memory_order_relaxed) || max_bytes_ == 0ull) {
            return;
        }
        try {
            const std::string active_hex =
                (protected_model_hash && !is_all_zero_hash32(protected_model_hash))
                    ? hex_encode_32(protected_model_hash)
                    : std::string();
            evict_if_needed_locked(active_hex, protected_path);
        } catch (...) {
        }
    }

private:
    static constexpr char kMagic[8] = { 'A', 'C', 'R', 'D', 'E', 'F', '0', '1' };

    static bool is_all_zero_hash32(const uint8_t* h) noexcept {
        if (!h) return true;
        uint8_t acc = 0u;
        for (size_t i = 0; i < 32u; ++i) {
            acc |= h[i];
        }
        return acc == 0u;
    }

    static bool is_valid_key(const ExpertCacheKey& key) noexcept {
        return key.model_hash != nullptr &&
               !is_all_zero_hash32(key.model_hash) &&
               key.n_embd > 0u &&
               key.ff_dim > 0u;
    }

    static uint64_t expected_file_size(const ExpertCacheKey& key) noexcept {
        return static_cast<uint64_t>(kHeaderSize) +
               static_cast<uint64_t>(key.gate_len) +
               static_cast<uint64_t>(key.up_len) +
               static_cast<uint64_t>(key.down_len);
    }

    static std::string hex_encode_32(const uint8_t h[32]) {
        static constexpr char kHex[17] = "0123456789abcdef";
        std::string out;
        out.resize(64u);
        for (size_t i = 0; i < 32u; ++i) {
            out[2u * i] = kHex[(h[i] >> 4) & 0x0fu];
            out[2u * i + 1u] = kHex[h[i] & 0x0fu];
        }
        return out;
    }

    static std::string format_layer_dir(uint16_t layer_id) {
        char buf[16] = {};
        std::snprintf(buf, sizeof(buf), "L%04u", static_cast<unsigned>(layer_id));
        return std::string(buf);
    }

    static bool is_tmp_filename(const std::filesystem::path& p) noexcept {
        try {
            const std::filesystem::path fname = p.filename();
            const auto& native = fname.native();
#if defined(_WIN32)
            return native.find(L".tmp.") != std::wstring::npos;
#else
            return native.find(".tmp.") != std::string::npos;
#endif
        } catch (...) {
            return false;
        }
    }

    static std::string format_expert_file(uint16_t expert_id) {
        char buf[24] = {};
        std::snprintf(buf, sizeof(buf), "E%05u.efx", static_cast<unsigned>(expert_id));
        return std::string(buf);
    }

    static unsigned long current_pid() noexcept {
#if defined(_WIN32)
        return static_cast<unsigned long>(GetCurrentProcessId());
#else
        return static_cast<unsigned long>(getpid());
#endif
    }

    static inline void write_le16(uint8_t* p, uint16_t v) noexcept {
        p[0] = static_cast<uint8_t>(v & 0xffu);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    }

    static inline void write_le32(uint8_t* p, uint32_t v) noexcept {
        p[0] = static_cast<uint8_t>(v & 0xffu);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
        p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
        p[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
    }

    static inline void write_le64(uint8_t* p, uint64_t v) noexcept {
        for (size_t i = 0; i < 8u; ++i) {
            p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffull);
        }
    }

    static inline uint16_t read_le16(const uint8_t* p) noexcept {
        return static_cast<uint16_t>(
            static_cast<uint16_t>(p[0]) |
            static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8));
    }

    static inline uint32_t read_le32(const uint8_t* p) noexcept {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    static inline uint64_t read_le64(const uint8_t* p) noexcept {
        return static_cast<uint64_t>(p[0]) |
               (static_cast<uint64_t>(p[1]) << 8) |
               (static_cast<uint64_t>(p[2]) << 16) |
               (static_cast<uint64_t>(p[3]) << 24) |
               (static_cast<uint64_t>(p[4]) << 32) |
               (static_cast<uint64_t>(p[5]) << 40) |
               (static_cast<uint64_t>(p[6]) << 48) |
               (static_cast<uint64_t>(p[7]) << 56);
    }

    static void encode_header(const ExpertCacheKey& key, uint64_t checksum, uint8_t hdr[kHeaderSize]) noexcept {
        std::memcpy(hdr + 0u, kMagic, 8u);
        std::memcpy(hdr + 8u, key.model_hash, 32u);
        write_le32(hdr + 40u, key.n_embd);
        write_le32(hdr + 44u, key.ff_dim);
        write_le16(hdr + 48u, key.layer_id);
        write_le16(hdr + 50u, key.expert_id);
        write_le32(hdr + 52u, key.gate_format_id);
        write_le32(hdr + 56u, key.up_format_id);
        write_le32(hdr + 60u, key.down_format_id);
        write_le32(hdr + 64u, key.act_type);
        write_le32(hdr + 68u, key.gate_len);
        write_le32(hdr + 72u, key.up_len);
        write_le32(hdr + 76u, key.down_len);
        write_le64(hdr + 80u, checksum);
    }

    static bool verify_header(
        const uint8_t hdr[kHeaderSize],
        const ExpertCacheKey& key,
        uint64_t& out_checksum) noexcept {
        if (std::memcmp(hdr + 0u, kMagic, 8u) != 0) return false;
        if (std::memcmp(hdr + 8u, key.model_hash, 32u) != 0) return false;
        if (read_le32(hdr + 40u) != key.n_embd) return false;
        if (read_le32(hdr + 44u) != key.ff_dim) return false;
        if (read_le16(hdr + 48u) != key.layer_id) return false;
        if (read_le16(hdr + 50u) != key.expert_id) return false;
        if (read_le32(hdr + 52u) != key.gate_format_id) return false;
        if (read_le32(hdr + 56u) != key.up_format_id) return false;
        if (read_le32(hdr + 60u) != key.down_format_id) return false;
        if (read_le32(hdr + 64u) != key.act_type) return false;
        if (read_le32(hdr + 68u) != key.gate_len) return false;
        if (read_le32(hdr + 72u) != key.up_len) return false;
        if (read_le32(hdr + 76u) != key.down_len) return false;
        out_checksum = read_le64(hdr + 80u);
        return true;
    }

    static bool write_exact(std::ofstream& ofs, const uint8_t* src, size_t n) {
        constexpr size_t kChunk = size_t{ 1u } << 28;
        size_t off = 0u;
        while (off < n) {
            const size_t step = (std::min)(kChunk, n - off);
            ofs.write(reinterpret_cast<const char*>(src + off), static_cast<std::streamsize>(step));
            if (!ofs) return false;
            off += step;
        }
        return true;
    }

    static bool read_exact(std::ifstream& ifs, uint8_t* dst, size_t n) {
        constexpr size_t kChunk = size_t{ 1u } << 28;
        size_t off = 0u;
        while (off < n) {
            const size_t step = (std::min)(kChunk, n - off);
            ifs.read(reinterpret_cast<char*>(dst + off), static_cast<std::streamsize>(step));
            if (!ifs || static_cast<size_t>(ifs.gcount()) != step) return false;
            off += step;
        }
        return true;
    }

    static bool atomic_replace_file(
        const std::filesystem::path& src,
        const std::filesystem::path& dst) noexcept {
#if defined(_WIN32)
        try {
            const std::wstring src_w = src.wstring();
            const std::wstring dst_w = dst.wstring();
            return MoveFileExW(src_w.c_str(), dst_w.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
        } catch (...) {
            return false;
        }
#else
        try {
            const std::string src_s = src.string();
            const std::string dst_s = dst.string();
            return ::rename(src_s.c_str(), dst_s.c_str()) == 0;
        } catch (...) {
            return false;
        }
#endif
    }

    std::filesystem::path make_expert_path_locked(
        const std::string& model_hex,
        uint16_t layer_id,
        uint16_t expert_id) const {
        return root_dir_ / model_hex / format_layer_dir(layer_id) / format_expert_file(expert_id);
    }

    void log_warn_locked(const char* msg, const char* detail) noexcept {
        if (warn_count_ >= kMaxWarnings) {
            return;
        }
        ++warn_count_;
        if (detail && *detail) {
            std::fprintf(stderr, "accord-expert-worker: disk cache warning: %s (%s)\n", msg, detail);
        } else {
            std::fprintf(stderr, "accord-expert-worker: disk cache warning: %s\n", msg);
        }
        if (warn_count_ == kMaxWarnings) {
            std::fprintf(stderr, "accord-expert-worker: disk cache warning limit reached; suppressing further warnings\n");
        }
    }

    void prune_empty_ancestors_locked(const std::filesystem::path& file_path) noexcept {
        try {
            std::error_code ec;
            const std::filesystem::path root_norm = root_dir_.lexically_normal();
            std::filesystem::path cur = file_path.parent_path();
            for (int depth = 0; depth < 2; ++depth) {
                if (cur.empty() || cur.lexically_normal() == root_norm) {
                    break;
                }
                if (!std::filesystem::is_directory(cur, ec) || ec) {
                    break;
                }
                if (!std::filesystem::is_empty(cur, ec) || ec) {
                    break;
                }
                std::filesystem::remove(cur, ec);
                if (ec) {
                    break;
                }
                cur = cur.parent_path();
            }
        } catch (...) {
        }
    }

    void remove_corrupt_locked(
        const std::filesystem::path& target_path,
        uint64_t actual_size,
        const char* reason) noexcept {
        try {
            log_warn_locked("deleting corrupted cache entry", reason);
            std::error_code rm_ec;
            if (std::filesystem::remove(target_path, rm_ec) && !rm_ec) {
                if (tracked_bytes_ >= actual_size) {
                    tracked_bytes_ -= actual_size;
                } else {
                    tracked_bytes_ = 0ull;
                }
                prune_empty_ancestors_locked(target_path);
            }
        } catch (...) {
        }
    }

    template <typename PrepareDstFn>
    bool get_impl(const ExpertCacheKey& key, PrepareDstFn&& prepare_dst) noexcept {
        if (!is_valid_key(key)) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (!enabled_.load(std::memory_order_relaxed)) {
            return false;
        }

        try {
            const std::filesystem::path target_path =
                make_expert_path_locked(hex_encode_32(key.model_hash), key.layer_id, key.expert_id);

            std::error_code ec;
            const std::filesystem::file_status st = std::filesystem::symlink_status(target_path, ec);
            if (ec || !std::filesystem::exists(st)) {
                return false;  // Normal cache miss.
            }
            if (std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st)) {
                if (!std::filesystem::is_directory(st)) {
                    remove_corrupt_locked(target_path, 0ull, "non-regular cache entry");
                }
                return false;
            }

            const uintmax_t actual_sz_raw = std::filesystem::file_size(target_path, ec);
            if (ec) {
                log_warn_locked("failed to stat cache entry", ec.message().c_str());
                return false;
            }
            const uint64_t actual_size = static_cast<uint64_t>(actual_sz_raw);
            const uint64_t exp_size = expected_file_size(key);
            if (actual_size != exp_size) {
                remove_corrupt_locked(target_path, actual_size, "file size mismatch");
                return false;
            }

            std::ifstream ifs(target_path, std::ios::binary);
            if (!ifs) {
                log_warn_locked("failed to open cache entry for read", nullptr);
                return false;
            }

            uint8_t hdr[kHeaderSize] = {};
            if (!read_exact(ifs, hdr, kHeaderSize)) {
                ifs.close();
                remove_corrupt_locked(target_path, actual_size, "short header read");
                return false;
            }

            uint64_t expected_checksum = 0ull;
            if (!verify_header(hdr, key, expected_checksum)) {
                ifs.close();
                remove_corrupt_locked(target_path, actual_size, "header metadata mismatch");
                return false;
            }

            uint8_t* g_dst = nullptr;
            uint8_t* u_dst = nullptr;
            uint8_t* d_dst = nullptr;
            if (!prepare_dst(g_dst, u_dst, d_dst)) {
                ifs.close();
                return false;
            }

            bool ok = true;
            if (ok && key.gate_len > 0u) ok = read_exact(ifs, g_dst, key.gate_len);
            if (ok && key.up_len > 0u) ok = read_exact(ifs, u_dst, key.up_len);
            if (ok && key.down_len > 0u) ok = read_exact(ifs, d_dst, key.down_len);
            ifs.close();

            if (!ok) {
                remove_corrupt_locked(target_path, actual_size, "short payload read");
                return false;
            }

            FastChecksum64 ck;
            if (key.gate_len > 0u) ck.update(g_dst, key.gate_len);
            if (key.up_len > 0u) ck.update(u_dst, key.up_len);
            if (key.down_len > 0u) ck.update(d_dst, key.down_len);
            if (ck.finish() != expected_checksum) {
                remove_corrupt_locked(target_path, actual_size, "payload checksum mismatch");
                return false;
            }

            return true;
        } catch (const std::exception& e) {
            log_warn_locked("cache get exception", e.what());
            return false;
        } catch (...) {
            log_warn_locked("cache get unknown exception", nullptr);
            return false;
        }
    }

    void evict_if_needed_locked(
        const std::string& active_model_hex,
        const std::filesystem::path& protected_path) {
        if (max_bytes_ == 0ull) {
            return;
        }

        struct Candidate {
            std::filesystem::path path;
            uint64_t size = 0ull;
            std::filesystem::file_time_type mtime{};
            bool is_active_model = false;
        };

        const std::filesystem::path protected_norm =
            protected_path.empty() ? std::filesystem::path() : protected_path.lexically_normal();
        const std::filesystem::path efx_ext(".efx");
        const std::filesystem::path active_model_dir =
            active_model_hex.empty() ? std::filesystem::path() : std::filesystem::path(active_model_hex);

        std::vector<Candidate> candidates;
        uint64_t scanned_bytes = 0ull;
        size_t total_files = 0u;

        std::error_code ec;
        std::filesystem::recursive_directory_iterator it(
            root_dir_, std::filesystem::directory_options::skip_permission_denied, ec);
        const std::filesystem::recursive_directory_iterator end;
        while (!ec && it != end) {
            try {
                std::error_code entry_ec;
                const std::filesystem::path p = it->path();
                const bool is_sym = it->is_symlink(entry_ec);
                const bool is_reg = !entry_ec && !is_sym && it->is_regular_file(entry_ec);
                if (is_reg && p.extension() == efx_ext) {
                    const uintmax_t sz_raw = it->file_size(entry_ec);
                    const uint64_t sz = entry_ec ? 0ull : static_cast<uint64_t>(sz_raw);
                    if (scanned_bytes <= (std::numeric_limits<uint64_t>::max)() - sz) {
                        scanned_bytes += sz;
                    } else {
                        scanned_bytes = (std::numeric_limits<uint64_t>::max)();
                    }
                    ++total_files;

                    const bool is_protected =
                        !protected_norm.empty() && p.lexically_normal() == protected_norm;
                    if (!is_protected) {
                        std::error_code mt_ec;
                        const auto mt = it->last_write_time(mt_ec);
                        const std::filesystem::path rel = p.lexically_relative(root_dir_);
                        const bool is_active =
                            !active_model_dir.empty() &&
                            !rel.empty() &&
                            rel.begin() != rel.end() &&
                            (*rel.begin()) == active_model_dir;
                        candidates.push_back(Candidate{
                            p,
                            sz,
                            mt_ec ? (std::filesystem::file_time_type::min)() : mt,
                            is_active
                        });
                    }
                }
            } catch (...) {
            }
            it.increment(ec);
        }

        tracked_bytes_ = scanned_bytes;
        if (tracked_bytes_ <= max_bytes_ || candidates.empty()) {
            return;
        }

        const uint64_t ninety_pct =
            (max_bytes_ / 10ull) * 9ull + ((max_bytes_ % 10ull) * 9ull) / 10ull;
        const uint64_t target_bytes =
            (total_files >= 10u && ninety_pct > 0ull) ? ninety_pct : max_bytes_;

        // Evict other models first, then oldest last_write_time first.
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.is_active_model != b.is_active_model) {
                return !a.is_active_model;
            }
            if (a.mtime != b.mtime) {
                return a.mtime < b.mtime;
            }
            return a.path < b.path;
        });

        for (const Candidate& c : candidates) {
            if (tracked_bytes_ <= target_bytes) {
                break;
            }
            std::error_code rm_ec;
            if (std::filesystem::remove(c.path, rm_ec) && !rm_ec) {
                if (tracked_bytes_ >= c.size) {
                    tracked_bytes_ -= c.size;
                } else {
                    tracked_bytes_ = 0ull;
                }
                prune_empty_ancestors_locked(c.path);
            }
        }
    }

    mutable std::mutex mu_;
    std::atomic<bool> enabled_{ false };
    std::filesystem::path root_dir_;
    uint64_t max_bytes_ = 0ull;
    uint64_t tracked_bytes_ = 0ull;
    uint32_t warn_count_ = 0u;
    std::atomic<uint64_t> tmp_seq_{ 1ull };
};

}  // namespace accord_expert_worker
