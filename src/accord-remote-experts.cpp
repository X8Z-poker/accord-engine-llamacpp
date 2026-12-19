// src/accord-remote-experts.cpp
//
// Accord Expert Fabric (ACRD op 24..27) remote MoE expert client for llama.cpp (MIT License).
// Connects to an external ACRD expert worker over TCP, performs KEEP_EXISTING delta sync with
// deterministic FIPS 180-4 SHA-256 model identity hashing, streams missing host-resident GGML
// expert slices directly without extra file I/O, and executes overlapped begin/finish RPCs.

#include "accord-remote-experts.h"

#if !defined(LLAMA_HAVE_ACCORD_REMOTE_EXPERTS)
#  if defined(__has_include)
#    if __has_include("accord_wire.h")
#      define LLAMA_HAVE_ACCORD_REMOTE_EXPERTS 1
#    else
#      define LLAMA_HAVE_ACCORD_REMOTE_EXPERTS 0
#    endif
#  else
#    define LLAMA_HAVE_ACCORD_REMOTE_EXPERTS 0
#  endif
#endif

#if LLAMA_HAVE_ACCORD_REMOTE_EXPERTS
#include "accord_wire.h"
#ifndef ACRD_ERR_TRANSPORT
#  define ACRD_ERR_TRANSPORT (-3)
#endif
#if !defined(ACCORD_REMOTE_EXPERTS_STANDALONE)
#include "ggml-backend.h"
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if LLAMA_HAVE_ACCORD_REMOTE_EXPERTS && !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

// ---------------------------------------------------------------------------
// Minimal self-contained FIPS 180-4 SHA-256 (MIT License)
// ---------------------------------------------------------------------------

struct sha256_ctx {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t  buf[64];
    size_t   buf_len;

    sha256_ctx() noexcept { reset(); }

    void reset() noexcept {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        total_bytes = 0;
        buf_len = 0;
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const size_t o = (size_t) i * 4;
            w[i] = ((uint32_t) block[o] << 24) |
                   ((uint32_t) block[o + 1] << 16) |
                   ((uint32_t) block[o + 2] << 8) |
                   ((uint32_t) block[o + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];
        uint32_t e = state[4];
        uint32_t f = state[5];
        uint32_t g = state[6];
        uint32_t h = state[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(const void * data, size_t len) noexcept {
        if (len == 0 || data == nullptr) {
            return;
        }
        const auto * p = static_cast<const uint8_t *>(data);
        total_bytes += len;

        if (buf_len > 0) {
            const size_t take = std::min(64 - buf_len, len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf, p, len);
            buf_len = len;
        }
    }

    void update_u32_le(uint32_t v) noexcept {
        const uint8_t b[4] = {
            (uint8_t) (v & 0xffu),
            (uint8_t) ((v >> 8) & 0xffu),
            (uint8_t) ((v >> 16) & 0xffu),
            (uint8_t) ((v >> 24) & 0xffu),
        };
        update(b, sizeof(b));
    }

    void update_u64_le(uint64_t v) noexcept {
        const uint8_t b[8] = {
            (uint8_t) (v & 0xffu),
            (uint8_t) ((v >> 8) & 0xffu),
            (uint8_t) ((v >> 16) & 0xffu),
            (uint8_t) ((v >> 24) & 0xffu),
            (uint8_t) ((v >> 32) & 0xffu),
            (uint8_t) ((v >> 40) & 0xffu),
            (uint8_t) ((v >> 48) & 0xffu),
            (uint8_t) ((v >> 56) & 0xffu),
        };
        update(b, sizeof(b));
    }

    void finalize(uint8_t out[32]) noexcept {
        const uint64_t bit_len = total_bytes * 8ull;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = (uint8_t) ((bit_len >> (56 - i * 8)) & 0xffu);
        }
        compress(buf);
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = (uint8_t) ((state[i] >> 24) & 0xffu);
            out[i * 4 + 1] = (uint8_t) ((state[i] >> 16) & 0xffu);
            out[i * 4 + 2] = (uint8_t) ((state[i] >> 8) & 0xffu);
            out[i * 4 + 3] = (uint8_t) (state[i] & 0xffu);
        }
    }
};

std::string trim_copy(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && std::isspace((unsigned char) s[b])) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace((unsigned char) s[e - 1])) {
        --e;
    }
    return s.substr(b, e - b);
}

void secure_zero_bytes(void * data, size_t len) noexcept {
    if (data == nullptr || len == 0u) {
        return;
    }
    volatile uint8_t * p = static_cast<volatile uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        p[i] = 0u;
    }
}

bool get_env_trimmed(const char * name, std::string & out) {
    out.clear();
#if defined(_WIN32)
    char * buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) {
        return false;
    }
    struct env_buf_guard {
        char * ptr = nullptr;
        ~env_buf_guard() {
            if (ptr != nullptr) {
                secure_zero_bytes(ptr, std::strlen(ptr));
                std::free(ptr);
            }
        }
    } buf_guard { buf };
    std::string val(buf);
#else
    const char * raw = std::getenv(name);
    if (raw == nullptr) {
        return false;
    }
    std::string val(raw);
#endif
    out = trim_copy(val);
    if (!val.empty()) {
        secure_zero_bytes(&val[0], val.size());
    }
    return !out.empty();
}

} // namespace

// Exposed for standalone unit testing without widening the frozen public header.
void accord_remote_sha256_for_test(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    sha256_ctx ctx;
    ctx.update(data, len);
    ctx.finalize(out);
}

#if !LLAMA_HAVE_ACCORD_REMOTE_EXPERTS

struct accord_remote_experts::impl {};

accord_remote_experts::accord_remote_experts(std::unique_ptr<impl> p) : pimpl(std::move(p)) {}
accord_remote_experts::~accord_remote_experts() = default;

std::unique_ptr<accord_remote_experts> accord_remote_experts::create_from_env(
        const llama_model & model,
        const std::vector<accord_remote_layer_tensors> & layers,
        std::string & err) {
    (void) model;
    (void) layers;
    err.clear();
    std::string addr;
    if (!get_env_trimmed("ACCORD_REMOTE_EXPERTS", addr)) {
        return nullptr;
    }
    err = "accord_remote_experts: built without accord-wire-c support (LLAMA_HAVE_ACCORD_REMOTE_EXPERTS=0)";
    return nullptr;
}

bool accord_remote_experts::holds(int32_t, int32_t) const noexcept { return false; }

bool accord_remote_experts::begin_layer(int32_t, const float *, int32_t, int32_t, const int32_t *, const float *, int32_t) {
    return false;
}

bool accord_remote_experts::finish_layer(int32_t, float *, int32_t, int32_t) {
    return false;
}

void accord_remote_experts::drain_inflight() noexcept {}

void accord_remote_experts::clear_error() noexcept {}
bool accord_remote_experts::has_error() const noexcept { return false; }
bool accord_remote_experts::take_error() noexcept { return false; }

accord_remote_stats accord_remote_experts::stats() const noexcept { return {}; }

void accord_remote_experts::log_stats(const char *) const {}

#else // LLAMA_HAVE_ACCORD_REMOTE_EXPERTS

namespace {

constexpr uint32_t kMaxExpertLayers         = 4096u;
constexpr uint32_t kMaxExpertNEmbd          = 65536u;
constexpr uint32_t kMaxExpertCount          = 65536u;
constexpr size_t   kMaxAssignmentsPerFrame  = 65536u;
constexpr size_t   kMaxLoadItemsPerFrame    = 4096u;
constexpr size_t   kMaxLoadBatchBytes       = 14u * 1024u * 1024u;
constexpr size_t   kHardMaxLoadFrameBytes   = 60u * 1024u * 1024u;
constexpr uint32_t kMaxEvalTokens               = 1024u;
constexpr uint32_t kMaxEvalPairs                = 8192u;
constexpr uint32_t kDefaultReconnectMaxAttempts = 3u;
constexpr uint32_t kMaxReconnectMaxAttempts     = 10u;

uint32_t reconnect_backoff_ms(uint32_t attempt_idx) noexcept {
    static constexpr uint32_t kBackoffMs[] = { 100u, 300u, 1000u };
    constexpr size_t kCount = sizeof(kBackoffMs) / sizeof(kBackoffMs[0]);
    return kBackoffMs[attempt_idx < kCount ? attempt_idx : (kCount - 1u)];
}

std::atomic<uint64_t> g_next_plan_epoch { 1ull };

struct scoped_zeroize_bytes32 {
    uint8_t bytes[32] = {};
    bool    has_value = false;
    void zeroize() noexcept {
        secure_zero_bytes(bytes, sizeof(bytes));
        has_value = false;
    }
    ~scoped_zeroize_bytes32() {
        zeroize();
    }
    scoped_zeroize_bytes32() = default;
    scoped_zeroize_bytes32(const scoped_zeroize_bytes32 &) = delete;
    scoped_zeroize_bytes32 & operator=(const scoped_zeroize_bytes32 &) = delete;
};

void secure_zero_string(std::string & s) noexcept {
    if (s.empty()) {
        return;
    }
    secure_zero_bytes(&s[0], s.size());
    s.clear();
}

struct scoped_zeroize_string {
    std::string value;
    void zeroize() noexcept {
        secure_zero_string(value);
    }
    ~scoped_zeroize_string() {
        zeroize();
    }
    scoped_zeroize_string() = default;
    scoped_zeroize_string(const scoped_zeroize_string &) = delete;
    scoped_zeroize_string & operator=(const scoped_zeroize_string &) = delete;
};

struct scoped_zeroize_vec {
    std::vector<uint8_t> data;
    void zeroize() noexcept {
        if (!data.empty()) {
            secure_zero_bytes(data.data(), data.size());
            data.clear();
        }
    }
    ~scoped_zeroize_vec() {
        zeroize();
    }
    scoped_zeroize_vec() = default;
    scoped_zeroize_vec(const scoped_zeroize_vec &) = delete;
    scoped_zeroize_vec & operator=(const scoped_zeroize_vec &) = delete;
};

bool parse_hex32_strict_span(const char * hex, size_t len, uint8_t out[32]) noexcept {
    if (hex == nullptr || len != 64u) {
        secure_zero_bytes(out, 32u);
        return false;
    }
    auto nib = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32u; ++i) {
        const int hi = nib(hex[2u * i]);
        const int lo = nib(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) {
            secure_zero_bytes(out, 32u);
            return false;
        }
        out[i] = (uint8_t) ((hi << 4) | lo);
    }
    return true;
}

bool parse_hex32_strict(const std::string & hex, uint8_t out[32]) noexcept {
    return parse_hex32_strict_span(hex.data(), hex.size(), out);
}

std::atomic<bool> g_warned_multi_endpoint { false };

bool parse_first_remote_endpoint(
        const std::string & raw,
        std::string & out_addr,
        size_t & out_count,
        std::string & err) {
    out_addr.clear();
    out_count = 0u;
    const std::string trimmed = trim_copy(raw);
    if (trimmed.empty()) {
        return false;
    }
    const size_t first_comma = trimmed.find(',');
    out_addr = trim_copy(first_comma == std::string::npos ? trimmed : trimmed.substr(0, first_comma));
    if (out_addr.empty()) {
        err = "ACCORD_REMOTE_EXPERTS has an empty first endpoint";
        return false;
    }
    out_count = 1u;
    if (first_comma != std::string::npos) {
        size_t pos = first_comma + 1u;
        while (pos <= trimmed.size()) {
            const size_t next_comma = trimmed.find(',', pos);
            const size_t end = (next_comma == std::string::npos) ? trimmed.size() : next_comma;
            if (!trim_copy(trimmed.substr(pos, end - pos)).empty()) {
                ++out_count;
            }
            if (next_comma == std::string::npos) {
                break;
            }
            pos = next_comma + 1u;
        }
    }
    if (out_count > 1u && !g_warned_multi_endpoint.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
            "accord_remote_experts: WARNING: ACCORD_REMOTE_EXPERTS lists %zu endpoints; "
            "using only the first endpoint '%s' (endpoints 2..%zu are ignored)\n",
            out_count, out_addr.c_str(), out_count);
        std::fflush(stderr);
    }
    return true;
}

bool read_secret_file_line_hex32(
        const std::string & path,
        size_t line_idx,
        uint8_t out[32],
        std::string & err) {
    secure_zero_bytes(out, 32u);
    if (path.empty()) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE must not be empty";
        return false;
    }

    constexpr size_t kMaxSecretFileBytes = 256u * 1024u;
    scoped_zeroize_vec buf;

#if defined(_WIN32)
    std::FILE * fp = nullptr;
    if (fopen_s(&fp, path.c_str(), "rb") != 0 || fp == nullptr) {
        err = "failed to open ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "'";
        return false;
    }
    struct file_guard {
        std::FILE * fp;
        ~file_guard() {
            if (fp != nullptr) {
                std::fclose(fp);
            }
        }
    } fg { fp };

    if (_fseeki64(fp, 0, SEEK_END) != 0) {
        err = "failed to seek ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "'";
        return false;
    }
    const long long sz = _ftelli64(fp);
    if (sz <= 0 || static_cast<uint64_t>(sz) > kMaxSecretFileBytes) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "' is empty or exceeds size limit";
        return false;
    }
    if (_fseeki64(fp, 0, SEEK_SET) != 0) {
        err = "failed to rewind ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "'";
        return false;
    }
    buf.data.resize(static_cast<size_t>(sz));
    const size_t n_read = std::fread(buf.data.data(), 1u, buf.data.size(), fp);
    if (n_read != buf.data.size()) {
        err = "failed to read ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "'";
        return false;
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "failed to open ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "'";
        return false;
    }
    struct fd_guard {
        int fd;
        ~fd_guard() {
            if (fd >= 0) {
                ::close(fd);
            }
        }
    } fg { fd };

    struct stat st = {};
    if (::fstat(fd, &st) != 0) {
        err = "failed to stat ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "'";
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "' is not a regular file";
        return false;
    }
    const unsigned mode = static_cast<unsigned>(st.st_mode & 0777u);
    if ((mode & 0077u) != 0u) {
        char mbuf[16] = {};
        std::snprintf(mbuf, sizeof(mbuf), "%04o", mode);
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "' has insecure permissions " +
              mbuf + " (expected 0600)";
        return false;
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > kMaxSecretFileBytes) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "' is empty or exceeds size limit";
        return false;
    }
    buf.data.resize(static_cast<size_t>(st.st_size));
    size_t got = 0u;
    while (got < buf.data.size()) {
        const ssize_t r = ::read(fd, buf.data.data() + got, buf.data.size() - got);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = "failed to read ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "'";
            return false;
        }
        if (r == 0) {
            break;
        }
        got += static_cast<size_t>(r);
    }
    buf.data.resize(got);
    if (got == 0u) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "' is empty";
        return false;
    }
#endif

    // Positional 1-line-per-key extraction (line_idx == endpoint index; never skip blank lines).
    const char * raw_ptr = reinterpret_cast<const char *>(buf.data.data());
    const size_t raw_len = buf.data.size();
    size_t cur_line = 0u;
    size_t pos = 0u;
    while (pos < raw_len) {
        size_t nl = pos;
        while (nl < raw_len && raw_ptr[nl] != '\n') {
            ++nl;
        }
        if (cur_line == line_idx) {
            size_t b = pos;
            size_t e = nl;
            while (b < e && (raw_ptr[b] == ' ' || raw_ptr[b] == '\t' || raw_ptr[b] == '\r')) {
                ++b;
            }
            while (e > b && (raw_ptr[e - 1u] == ' ' || raw_ptr[e - 1u] == '\t' || raw_ptr[e - 1u] == '\r')) {
                --e;
            }
            if (!parse_hex32_strict_span(raw_ptr + b, e - b, out)) {
                err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE line " + std::to_string(line_idx) +
                      " must be strictly 64 hex characters (32 bytes)";
                return false;
            }
            return true;
        }
        if (nl >= raw_len) {
            break;
        }
        pos = nl + 1u;
        ++cur_line;
    }

    err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE '" + path + "' missing secret line for endpoint index " +
          std::to_string(line_idx);
    return false;
}

inline uint64_t align_up_64(uint64_t x) noexcept {
    return (x + 63ull) & ~63ull;
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

bool parse_double_strict(const std::string & s, double & out) {
    if (s.empty()) {
        return false;
    }
    char * end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

bool parse_u32_strict(const std::string & s, uint32_t & out) {
    if (s.empty() || s[0] == '-') {
        return false;
    }
    char * end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = (uint32_t) v;
    return true;
}

bool parse_wire_quant(const std::string & raw, uint8_t & out_dtype, const char *& out_name) {
    const std::string q = to_lower_ascii(raw);
    if (q == "q8_0" || q == "q8") {
        out_dtype = ACRD_DTYPE_Q8_0;
        out_name  = "q8_0";
        return true;
    }
    if (q == "bf16") {
        out_dtype = ACRD_DTYPE_BF16;
        out_name  = "bf16";
        return true;
    }
    if (q == "f16" || q == "fp16") {
        out_dtype = ACRD_DTYPE_F16;
        out_name  = "f16";
        return true;
    }
    if (q == "f32" || q == "fp32") {
        out_dtype = ACRD_DTYPE_F32;
        out_name  = "f32";
        return true;
    }
    return false;
}

bool is_host_3d_contiguous_tensor(const ggml_tensor * t, size_t & out_expert_bytes) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] != 1) {
        return false;
    }
    if ((int) t->type < 0 || (uint32_t) t->type > 0xFFFFu) {
        return false;
    }
#if defined(ACCORD_REMOTE_EXPERTS_STANDALONE)
    if (t->buffer != nullptr) {
        return false;
    }
    if (t->nb[0] == 0 || t->nb[1] == 0) {
        return false;
    }
    const size_t row_bytes = t->nb[1];
#else
    if (t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer)) {
        return false;
    }
    if (!ggml_is_contiguous(t)) {
        return false;
    }
    const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
    if (row_bytes == 0 || t->nb[1] != row_bytes) {
        return false;
    }
#endif
    const uint64_t ne1 = (uint64_t) t->ne[1];
    if (row_bytes > std::numeric_limits<uint64_t>::max() / ne1) {
        return false;
    }
    const uint64_t expert_bytes = (uint64_t) row_bytes * ne1;
    if (expert_bytes == 0 || expert_bytes > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    if ((uint64_t) t->nb[2] != expert_bytes) {
        return false;
    }
    out_expert_bytes = (size_t) expert_bytes;
    return true;
}

struct validated_layer {
    int32_t             il         = -1;
    const ggml_tensor * gate       = nullptr;
    const ggml_tensor * up         = nullptr;
    const ggml_tensor * down       = nullptr;
    uint32_t            gate_type  = 0;
    uint32_t            up_type    = 0;
    uint32_t            down_type  = 0;
    uint32_t            n_embd     = 0;
    uint32_t            ff_dim     = 0;
    uint32_t            n_experts  = 0;
    uint32_t            gate_bytes = 0;
    uint32_t            up_bytes   = 0;
    uint32_t            down_bytes = 0;
    uint64_t            ram_bytes  = 0;
};

bool inspect_layer(const accord_remote_layer_tensors & in, validated_layer & out) {
    if (in.il < 0 || (uint32_t) in.il >= kMaxExpertLayers) {
        return false;
    }
    if (in.gate_exps == nullptr || in.up_exps == nullptr || in.down_exps == nullptr) {
        return false;
    }
    size_t g_bytes = 0;
    size_t u_bytes = 0;
    size_t d_bytes = 0;
    if (!is_host_3d_contiguous_tensor(in.gate_exps, g_bytes) ||
        !is_host_3d_contiguous_tensor(in.up_exps, u_bytes) ||
        !is_host_3d_contiguous_tensor(in.down_exps, d_bytes)) {
        return false;
    }
    const int64_t n_embd    = in.gate_exps->ne[0];
    const int64_t ff_dim    = in.gate_exps->ne[1];
    const int64_t n_experts = in.gate_exps->ne[2];
    if (in.up_exps->ne[0] != n_embd || in.up_exps->ne[1] != ff_dim || in.up_exps->ne[2] != n_experts) {
        return false;
    }
    if (in.down_exps->ne[0] != ff_dim || in.down_exps->ne[1] != n_embd || in.down_exps->ne[2] != n_experts) {
        return false;
    }
    if (n_embd <= 0 || n_embd > (int64_t) kMaxExpertNEmbd ||
        ff_dim <= 0 || ff_dim > (int64_t) std::numeric_limits<uint32_t>::max() ||
        n_experts <= 0 || n_experts > (int64_t) kMaxExpertCount) {
        return false;
    }

    out.il         = in.il;
    out.gate       = in.gate_exps;
    out.up         = in.up_exps;
    out.down       = in.down_exps;
    out.gate_type  = (uint32_t) in.gate_exps->type;
    out.up_type    = (uint32_t) in.up_exps->type;
    out.down_type  = (uint32_t) in.down_exps->type;
    out.n_embd     = (uint32_t) n_embd;
    out.ff_dim     = (uint32_t) ff_dim;
    out.n_experts  = (uint32_t) n_experts;
    out.gate_bytes = (uint32_t) g_bytes;
    out.up_bytes   = (uint32_t) u_bytes;
    out.down_bytes = (uint32_t) d_bytes;
    out.ram_bytes  = align_up_64(g_bytes) + align_up_64(u_bytes) + align_up_64(d_bytes);
    return true;
}

void hash_tensor_samples(sha256_ctx & sha, const ggml_tensor * t, uint32_t n_experts, uint32_t expert_bytes) noexcept {
    constexpr size_t kSampleBytes = 64;
    const auto * base = static_cast<const uint8_t *>(t->data);
    const size_t stride = t->nb[2];
    const uint32_t sample_experts[3] = { 0u, n_experts / 2u, n_experts - 1u };
    uint32_t prev = std::numeric_limits<uint32_t>::max();
    for (uint32_t e : sample_experts) {
        if (e == prev || e >= n_experts) {
            continue;
        }
        prev = e;
        const uint8_t * ptr = base + (size_t) e * stride;
        const size_t head = std::min<size_t>(kSampleBytes, expert_bytes);
        sha.update(ptr, head);
        if (expert_bytes > kSampleBytes) {
            const size_t mid_off = expert_bytes / 2u;
            const size_t mid_len = std::min<size_t>(kSampleBytes, expert_bytes - mid_off);
            sha.update(ptr + mid_off, mid_len);
            const size_t tail_off = expert_bytes - head;
            sha.update(ptr + tail_off, head);
        }
    }
}

void compute_model_hash(
        uint32_t n_layers,
        uint32_t n_experts,
        uint32_t n_embd,
        uint32_t ff_dim,
        const std::vector<validated_layer> & supported_layers,
        uint8_t out_hash[32]) noexcept {
    sha256_ctx sha;
    static constexpr char kDomain[] = "accord-remote-experts-v1";
    sha.update(kDomain, sizeof(kDomain));
    sha.update_u32_le(n_layers);
    sha.update_u32_le(n_experts);
    sha.update_u32_le(n_embd);
    sha.update_u32_le(ff_dim);
    sha.update_u32_le((uint32_t) supported_layers.size());
    for (const validated_layer & l : supported_layers) {
        sha.update_u32_le((uint32_t) l.il);
        sha.update_u32_le(l.gate_type);
        sha.update_u32_le(l.up_type);
        sha.update_u32_le(l.down_type);
        sha.update_u64_le(l.gate_bytes);
        sha.update_u64_le(l.up_bytes);
        sha.update_u64_le(l.down_bytes);
        hash_tensor_samples(sha, l.gate, n_experts, l.gate_bytes);
        hash_tensor_samples(sha, l.up,   n_experts, l.up_bytes);
        hash_tensor_samples(sha, l.down, n_experts, l.down_bytes);
    }
    sha.finalize(out_hash);

    bool all_zero = true;
    for (int i = 0; i < 32; ++i) {
        if (out_hash[i] != 0) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) {
        out_hash[0] = 1u;
    }
}

struct client_guard {
    acrd_expert_client_t * ptr = nullptr;
    explicit client_guard(acrd_expert_client_t * p) noexcept : ptr(p) {}
    ~client_guard() {
        if (ptr != nullptr) {
            acrd_expert_client_destroy(ptr);
        }
    }
    acrd_expert_client_t * release() noexcept {
        acrd_expert_client_t * p = ptr;
        ptr = nullptr;
        return p;
    }
    client_guard(const client_guard &) = delete;
    client_guard & operator=(const client_guard &) = delete;
};

bool resolve_connect_secret(
        const std::string & secret_file,
        const scoped_zeroize_bytes32 & saved_secret,
        scoped_zeroize_bytes32 & out_secret,
        std::string & err) {
    out_secret.zeroize();
    if (!secret_file.empty()) {
        if (!read_secret_file_line_hex32(secret_file, 0u, out_secret.bytes, err)) {
            return false;
        }
        out_secret.has_value = true;
        return true;
    }
    if (saved_secret.has_value) {
        std::memcpy(out_secret.bytes, saved_secret.bytes, sizeof(out_secret.bytes));
        out_secret.has_value = true;
    }
    return true;
}

int32_t assign_keep_existing(
        acrd_expert_client_t * client,
        uint64_t plan_epoch,
        uint32_t n_layers,
        uint32_t n_experts,
        uint32_t n_embd,
        uint32_t ff_dim,
        const uint8_t model_hash[32],
        const std::vector<acrd_expert_layer_spec_t> & layer_specs,
        const std::vector<acrd_expert_id_pair_t> & assignments,
        uint32_t & out_already_loaded,
        std::vector<size_t> & out_missing_indices,
        std::string & err) {
    out_already_loaded = 0u;
    out_missing_indices.clear();
    if (assignments.empty()) {
        err = "internal error: assign_keep_existing called with empty assignments";
        return -1;
    }

    const uint32_t assign_flags =
        ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH;
    std::vector<uint8_t> missing_bitmap((assignments.size() + 7u) / 8u, 0u);

    acrd_expert_assign_req_t assign_req = {};
    acrd_expert_assign_req_stamp_abi(&assign_req);
    assign_req.plan_epoch     = plan_epoch;
    assign_req.n_layers       = n_layers;
    assign_req.n_experts      = n_experts;
    assign_req.n_embd         = n_embd;
    assign_req.ff_dim         = ff_dim;
    assign_req.flags          = assign_flags;
    assign_req.has_model_hash = 1u;
    std::memcpy(assign_req.model_hash, model_hash, 32);
    assign_req.layer_specs    = layer_specs.data();
    assign_req.n_layer_specs  = layer_specs.size();
    assign_req.assignments    = assignments.data();
    assign_req.n_assignments  = assignments.size();

    acrd_expert_assign_rsp_t assign_rsp = {};
    acrd_expert_assign_rsp_stamp_abi(&assign_rsp);
    assign_rsp.out_missing_bitmap = missing_bitmap.data();
    assign_rsp.missing_bitmap_cap = missing_bitmap.size();

    char err_buf[512] = {};
    const int32_t assign_rc = acrd_expert_client_assign(
        client,
        &assign_req,
        &assign_rsp,
        err_buf,
        sizeof(err_buf));
    if (assign_rc != 0) {
        err = std::string("acrd_expert_client_assign failed: ") +
              (err_buf[0] != '\0' ? err_buf : "unknown error");
        return assign_rc;
    }
    if (assign_rsp.out_missing_bitmap_len != missing_bitmap.size()) {
        err = "worker returned unexpected missing_bitmap_len=" +
              std::to_string(assign_rsp.out_missing_bitmap_len) +
              " (expected " + std::to_string(missing_bitmap.size()) + ")";
        return -1;
    }
    const uint32_t already_loaded = assign_rsp.reused_count;

    // Validate missing_bitmap strictly against already_loaded and trailing zero-bit rules.
    const size_t rem_bits = assignments.size() & 7u;
    if (rem_bits != 0u) {
        const uint8_t valid_mask = (uint8_t) ((1u << rem_bits) - 1u);
        if ((missing_bitmap.back() & ~valid_mask) != 0u) {
            err = "worker returned non-zero trailing bits in KEEP_EXISTING missing_bitmap";
            return -1;
        }
    }

    out_missing_indices.reserve(assignments.size());
    for (size_t i = 0; i < assignments.size(); ++i) {
        if (((missing_bitmap[i >> 3] >> (i & 7u)) & 1u) != 0u) {
            out_missing_indices.push_back(i);
        }
    }
    if ((size_t) already_loaded > assignments.size() ||
        (size_t) already_loaded + out_missing_indices.size() != assignments.size()) {
        err = "worker KEEP_EXISTING mismatch: already_loaded=" + std::to_string(already_loaded) +
              " missing_bits=" + std::to_string(out_missing_indices.size()) +
              " total_assigned=" + std::to_string(assignments.size());
        return -1;
    }

    out_already_loaded = already_loaded;
    return 0;
}

int32_t stream_missing_experts(
        acrd_expert_client_t * client,
        uint64_t plan_epoch,
        const std::vector<acrd_expert_id_pair_t> & assignments,
        const std::vector<size_t> & missing_indices,
        const std::vector<const validated_layer *> & layer_by_id,
        uint64_t & out_streamed_bytes,
        std::string & err) {
    out_streamed_bytes = 0u;
    if (missing_indices.empty()) {
        return 0;
    }

    std::vector<acrd_expert_load_item_t> batch;
    batch.reserve(64);
    size_t batch_bytes = 0;
    char err_buf[512] = {};

    auto flush_batch = [&](uint32_t flags) -> int32_t {
        if (batch.empty()) {
            return 0;
        }
        acrd_expert_load_req_t load_req = {};
        acrd_expert_load_req_stamp_abi(&load_req);
        load_req.plan_epoch = plan_epoch;
        load_req.items      = batch.data();
        load_req.n_items    = batch.size();
        load_req.flags      = flags;
        load_req.reserved0  = 0;

        acrd_expert_load_rsp_t load_rsp = {};
        acrd_expert_load_rsp_stamp_abi(&load_rsp);

        err_buf[0] = '\0';
        const int32_t rc = acrd_expert_client_load(
            client,
            &load_req,
            &load_rsp,
            err_buf,
            sizeof(err_buf));
        if (rc != 0) {
            err = std::string("acrd_expert_client_load failed: ") +
                  (err_buf[0] != '\0' ? err_buf : "unknown error");
            return rc;
        }
        batch.clear();
        batch_bytes = 0;
        return 0;
    };

    for (size_t idx : missing_indices) {
        const acrd_expert_id_pair_t & p = assignments[idx];
        const validated_layer * vl = (p.layer_id < layer_by_id.size()) ? layer_by_id[p.layer_id] : nullptr;
        if (vl == nullptr ||
            vl->gate == nullptr || vl->gate->data == nullptr ||
            vl->up   == nullptr || vl->up->data   == nullptr ||
            vl->down == nullptr || vl->down->data == nullptr) {
            err = "internal error: missing host tensor source for layer_id=" + std::to_string(p.layer_id);
            return -1;
        }
        const size_t item_bytes =
            (size_t) vl->gate_bytes + (size_t) vl->up_bytes + (size_t) vl->down_bytes;
        if (item_bytes > kHardMaxLoadFrameBytes) {
            err = "single expert payload (" + std::to_string(item_bytes) +
                  " B) exceeds ACRD ExpertLoad frame limit";
            return -1;
        }
        if (!batch.empty() &&
            (batch.size() >= kMaxLoadItemsPerFrame || batch_bytes + item_bytes > kMaxLoadBatchBytes)) {
            const int32_t rc = flush_batch(0u);
            if (rc != 0) {
                return rc;
            }
        }
        const uint8_t * g_ptr = static_cast<const uint8_t *>(vl->gate->data) +
                                (size_t) p.expert_id * vl->gate->nb[2];
        const uint8_t * u_ptr = static_cast<const uint8_t *>(vl->up->data) +
                                (size_t) p.expert_id * vl->up->nb[2];
        const uint8_t * d_ptr = static_cast<const uint8_t *>(vl->down->data) +
                                (size_t) p.expert_id * vl->down->nb[2];
        batch.push_back(acrd_expert_load_item_t {
            p.layer_id,
            p.expert_id,
            g_ptr,
            vl->gate_bytes,
            u_ptr,
            vl->up_bytes,
            d_ptr,
            vl->down_bytes,
            nullptr,
            0u,
        });
        batch_bytes        += item_bytes;
        out_streamed_bytes += item_bytes;
    }
    return flush_batch(ACRD_EXPERT_LOAD_FLAG_FINAL);
}

} // namespace

struct accord_remote_experts::impl {
    acrd_expert_client_t * client = nullptr;
    uint64_t plan_epoch = 1ull;
    uint32_t n_layers   = 0;
    uint32_t n_experts  = 0;
    uint32_t n_embd     = 0;
    uint32_t ff_dim     = 0;
    uint8_t  wire_dtype = ACRD_DTYPE_Q8_0;
    uint32_t max_batch_tokens = kMaxEvalTokens;
    uint32_t timeout_s = 0;
    uint32_t reconnect_max_attempts = kDefaultReconnectMaxAttempts;
    std::string addr;
    std::string quant_name;

    // Retained metadata for bounded reconnect & KEEP_EXISTING resync.
    std::string secret_file;
    scoped_zeroize_bytes32 saved_secret;
    uint8_t model_hash[32] = {};
    std::vector<acrd_expert_layer_spec_t> layer_specs;
    std::vector<acrd_expert_id_pair_t> assignments;
    std::vector<validated_layer> supported_layers;
    std::vector<const validated_layer *> layer_by_id;

    // Flat immutable lock-free residency bitmap: bit (il * n_experts + e).
    std::vector<uint64_t> residency_bits;

    struct eval_chunk {
        uint32_t tok_begin  = 0;
        uint32_t tok_count  = 0;
        uint32_t pair_begin = 0;
        uint32_t pair_count = 0;
    };

    // Active in-flight RPC tracking (accessed sequentially on CPU compute thread).
    bool     inflight               = false;
    int32_t  inflight_layer         = -1;
    uint32_t inflight_pairs         = 0;
    uint16_t inflight_active_tokens = 0;
    uint32_t layer_reconnect_budget = 0;

    // Reusable hot-path scratch buffers (zero heap churn per layer).
    std::vector<uint16_t>                 scratch_active_tok;
    std::vector<acrd_expert_eval_pair_t>  scratch_pairs;
    std::vector<acrd_expert_eval_pair_t>  scratch_chunk_pairs;
    std::vector<eval_chunk>               scratch_chunks;
    std::vector<float>                    scratch_weights;
    std::vector<float>                    scratch_x_active;
    std::vector<float>                    scratch_eval_out;
    std::vector<float>                    drain_scratch;

    // Atomic stats counters for safe read from any thread.
    std::atomic<uint64_t> st_layers_dispatched { 0 };
    std::atomic<uint64_t> st_layers_skipped    { 0 };
    std::atomic<uint64_t> st_total_pairs       { 0 };
    std::atomic<uint64_t> st_remote_compute_us { 0 };
    std::atomic<uint64_t> st_wall_us           { 0 };
    std::atomic<uint64_t> st_host_wait_us      { 0 };
    std::atomic<uint64_t> st_reconnects_ok     { 0 };
    std::atomic<uint64_t> st_reconnects_failed { 0 };

    // Sticky failure flag set on any begin_layer / finish_layer error until consumed.
    std::atomic<bool> sticky_error { false };

    void close() noexcept {
        drain_inflight();
        if (client != nullptr) {
            acrd_expert_client_destroy(client);
            client = nullptr;
        }
        saved_secret.zeroize();
        secret_file.clear();
    }

    ~impl() {
        close();
    }

    void drop_dead_client() noexcept {
        inflight               = false;
        inflight_layer         = -1;
        inflight_pairs         = 0;
        inflight_active_tokens = 0;
        if (client != nullptr) {
            acrd_expert_client_destroy(client);
            client = nullptr;
        }
        saved_secret.zeroize();
    }

    uint16_t max_chunk_tokens_from(size_t start_ci) const noexcept {
        uint32_t m = 1u;
        for (size_t i = start_ci; i < scratch_chunks.size(); ++i) {
            m = std::max(m, scratch_chunks[i].tok_count);
        }
        return (uint16_t) std::min<uint32_t>(m, 65535u);
    }

    bool reconnect_and_resync(
            uint16_t min_batch_tokens,
            uint32_t & remaining_budget,
            std::string & out_err) {
        out_err.clear();
        inflight               = false;
        inflight_layer         = -1;
        inflight_pairs         = 0;
        inflight_active_tokens = 0;
        if (client != nullptr) {
            acrd_expert_client_destroy(client);
            client = nullptr;
        }

        if (reconnect_max_attempts == 0u || remaining_budget == 0u) {
            saved_secret.zeroize();
            if (reconnect_max_attempts > 0u) {
                st_reconnects_failed.fetch_add(1, std::memory_order_relaxed);
                out_err = "reconnect attempt budget exhausted";
            } else {
                out_err = "reconnect disabled (ACCORD_REMOTE_EXPERTS_RECONNECT_MAX=0)";
            }
            return false;
        }

        const uint32_t max_attempts = reconnect_max_attempts;
        while (remaining_budget > 0u) {
            out_err.clear();
            const uint32_t attempt_idx = (remaining_budget <= max_attempts)
                ? (max_attempts - remaining_budget)
                : 0u;
            --remaining_budget;

            std::this_thread::sleep_for(std::chrono::milliseconds(reconnect_backoff_ms(attempt_idx)));

            scoped_zeroize_bytes32 sec;
            if (!resolve_connect_secret(secret_file, saved_secret, sec, out_err)) {
                std::fprintf(stderr,
                    "accord_remote_experts: reconnect to %s aborted (secret error): %s\n",
                    addr.c_str(), out_err.c_str());
                std::fflush(stderr);
                remaining_budget = 0u;
                saved_secret.zeroize();
                st_reconnects_failed.fetch_add(1, std::memory_order_relaxed);
                return false;
            }

            acrd_expert_client_config_t cfg = {};
            acrd_expert_client_config_stamp_abi(&cfg);
            cfg.addr                  = addr.c_str();
            cfg.peer_id               = "accord-engine-llamacpp";
            cfg.expected_responder_id = nullptr;
            cfg.secret                = sec.has_value ? sec.bytes : nullptr;
            cfg.secret_len            = sec.has_value ? sizeof(sec.bytes) : 0u;
            cfg.secret_file_path      = nullptr;
            cfg.wire_dtype            = wire_dtype;
            cfg.initiator_role        = ACRD_ROLE_HOST;
            cfg.reserved0             = 0;
            cfg.io_timeout_secs       = timeout_s;

            acrd_expert_hello_t hello = {};
            acrd_expert_hello_stamp_abi(&hello);
            char err_buf[512] = {};
            client_guard guard(acrd_expert_client_connect(
                &cfg,
                &hello,
                err_buf,
                sizeof(err_buf)));
            sec.zeroize();

            if (guard.ptr == nullptr) {
                out_err = std::string("acrd_expert_client_connect(") + addr + ") failed: " +
                          (err_buf[0] != '\0' ? err_buf : "unknown error");
                std::fprintf(stderr,
                    "accord_remote_experts: reconnect attempt %u/%u to %s failed: %s\n",
                    attempt_idx + 1u, max_attempts, addr.c_str(), out_err.c_str());
                std::fflush(stderr);
                continue;
            }

            if ((hello.capabilities & ACRD_CAP_EXPERT_FABRIC) == 0u) {
                out_err = "reconnected worker at " + addr + " does not advertise ACRD_CAP_EXPERT_FABRIC";
            } else if (hello.n_formats > ACRD_EXPERT_MAX_FORMATS) {
                out_err = "reconnected worker at " + addr + " reported invalid n_formats=" +
                          std::to_string(hello.n_formats);
            } else {
                std::unordered_set<uint32_t> worker_formats;
                worker_formats.reserve(hello.n_formats);
                for (uint16_t i = 0; i < hello.n_formats; ++i) {
                    worker_formats.insert(hello.format_ids[i]);
                }
                for (const acrd_expert_id_pair_t & p : assignments) {
                    if (p.layer_id >= layer_specs.size()) {
                        out_err = "internal error: assigned layer_id out of range during reconnect";
                        break;
                    }
                    const acrd_expert_layer_spec_t & ls = layer_specs[p.layer_id];
                    if (worker_formats.count(ls.gate_format_id) == 0u ||
                        worker_formats.count(ls.up_format_id)   == 0u ||
                        worker_formats.count(ls.down_format_id) == 0u) {
                        out_err = "reconnected worker at " + addr +
                                  " no longer supports required format IDs for layer " +
                                  std::to_string(p.layer_id);
                        break;
                    }
                }
            }

            const uint32_t new_max_batch = hello.max_batch_tokens > 0u
                ? std::min<uint32_t>(hello.max_batch_tokens, kMaxEvalTokens)
                : kMaxEvalTokens;
            if (out_err.empty() && new_max_batch < (uint32_t) min_batch_tokens) {
                out_err = "reconnected worker at " + addr + " shrank max_batch_tokens=" +
                          std::to_string(new_max_batch) + " below required " +
                          std::to_string(min_batch_tokens);
            }
            if (!out_err.empty()) {
                std::fprintf(stderr,
                    "accord_remote_experts: reconnect to %s rejected (incompatible hello): %s\n",
                    addr.c_str(), out_err.c_str());
                std::fflush(stderr);
                remaining_budget = 0u;
                saved_secret.zeroize();
                st_reconnects_failed.fetch_add(1, std::memory_order_relaxed);
                return false;
            }

            const uint64_t next_epoch = plan_epoch + 1ull;
            uint32_t already_loaded = 0u;
            std::vector<size_t> missing_indices;
            const int32_t arc = assign_keep_existing(
                guard.ptr,
                next_epoch,
                n_layers,
                n_experts,
                n_embd,
                ff_dim,
                model_hash,
                layer_specs,
                assignments,
                already_loaded,
                missing_indices,
                out_err);
            if (arc == ACRD_ERR_TRANSPORT) {
                std::fprintf(stderr,
                    "accord_remote_experts: reconnect attempt %u/%u assign transport error: %s\n",
                    attempt_idx + 1u, max_attempts, out_err.c_str());
                std::fflush(stderr);
                continue;
            }
            if (arc != 0) {
                std::fprintf(stderr,
                    "accord_remote_experts: reconnect to %s failed during assign: %s\n",
                    addr.c_str(), out_err.c_str());
                std::fflush(stderr);
                remaining_budget = 0u;
                saved_secret.zeroize();
                st_reconnects_failed.fetch_add(1, std::memory_order_relaxed);
                return false;
            }

            uint64_t streamed_bytes = 0u;
            if (!missing_indices.empty()) {
                const int32_t lrc = stream_missing_experts(
                    guard.ptr,
                    next_epoch,
                    assignments,
                    missing_indices,
                    layer_by_id,
                    streamed_bytes,
                    out_err);
                if (lrc == ACRD_ERR_TRANSPORT) {
                    std::fprintf(stderr,
                        "accord_remote_experts: reconnect attempt %u/%u load transport error: %s\n",
                        attempt_idx + 1u, max_attempts, out_err.c_str());
                    std::fflush(stderr);
                    continue;
                }
                if (lrc != 0) {
                    std::fprintf(stderr,
                        "accord_remote_experts: reconnect to %s failed during load: %s\n",
                        addr.c_str(), out_err.c_str());
                    std::fflush(stderr);
                    remaining_budget = 0u;
                    saved_secret.zeroize();
                    st_reconnects_failed.fetch_add(1, std::memory_order_relaxed);
                    return false;
                }
            }

            client           = guard.release();
            plan_epoch       = next_epoch;
            max_batch_tokens = new_max_batch;
            st_reconnects_ok.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr,
                "accord_remote_experts: reconnected %s (reused=%u/%zu streamed=%zu epoch=%llu attempt=%u/%u)\n",
                addr.c_str(), already_loaded, assignments.size(), missing_indices.size(),
                (unsigned long long) plan_epoch, attempt_idx + 1u, max_attempts);
            std::fflush(stderr);
            return true;
        }

        if (out_err.empty()) {
            out_err = "reconnect attempts exhausted";
        }
        saved_secret.zeroize();
        st_reconnects_failed.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr,
            "accord_remote_experts: reconnect to %s failed after %u attempts: %s\n",
            addr.c_str(), max_attempts, out_err.c_str());
        std::fflush(stderr);
        return false;
    }

    bool eval_sync_with_retry(
            acrd_expert_eval_req_t & req,
            float * dst,
            uint16_t min_batch_tokens,
            uint32_t & budget,
            uint32_t & out_compute_us,
            uint32_t & out_wall_us,
            uint64_t & io_wait_us,
            char * err_buf,
            size_t err_cap) {
        for (;;) {
            req.plan_epoch = plan_epoch;
            err_buf[0] = '\0';
            const int32_t brc = acrd_expert_client_eval_begin(client, &req, err_buf, err_cap);
            if (brc != 0) {
                if (brc == ACRD_ERR_TRANSPORT && budget > 0u) {
                    std::string rec_err;
                    if (reconnect_and_resync(min_batch_tokens, budget, rec_err)) {
                        continue;
                    }
                    std::snprintf(err_buf, err_cap, "%s", rec_err.c_str());
                } else if (brc == ACRD_ERR_TRANSPORT) {
                    drop_dead_client();
                }
                return false;
            }

            out_compute_us = 0;
            out_wall_us = 0;
            err_buf[0] = '\0';
            const auto st0 = std::chrono::steady_clock::now();
            const int32_t frc = acrd_expert_client_eval_finish(
                client,
                dst,
                req.n_active_tokens,
                &out_compute_us,
                &out_wall_us,
                err_buf,
                err_cap);
            const auto st1 = std::chrono::steady_clock::now();
            io_wait_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(st1 - st0).count();
            if (frc == 0) {
                return true;
            }
            if (frc == ACRD_ERR_TRANSPORT && budget > 0u) {
                std::string rec_err;
                if (reconnect_and_resync(min_batch_tokens, budget, rec_err)) {
                    continue;
                }
                std::snprintf(err_buf, err_cap, "%s", rec_err.c_str());
            } else if (frc == ACRD_ERR_TRANSPORT) {
                drop_dead_client();
            }
            return false;
        }
    }

    inline bool holds_unchecked(uint32_t u_il, uint32_t u_e) const noexcept {
        const size_t bit = (size_t) u_il * (size_t) n_experts + (size_t) u_e;
        return ((residency_bits[bit >> 6] >> (bit & 63u)) & 1ull) != 0;
    }

    void drain_inflight() noexcept {
        scratch_chunks.clear();
        if (!inflight || client == nullptr) {
            inflight = false;
            inflight_layer = -1;
            inflight_pairs = 0;
            inflight_active_tokens = 0;
            return;
        }
        try {
            const uint16_t rows = std::max<uint16_t>(1u, inflight_active_tokens);
            const size_t elems = (size_t) rows * (size_t) n_embd;
            if (drain_scratch.size() < elems) {
                drain_scratch.resize(elems, 0.0f);
            }
            char err_buf[256] = {};
            (void) acrd_expert_client_eval_finish(
                client,
                drain_scratch.data(),
                rows,
                nullptr,
                nullptr,
                err_buf,
                sizeof(err_buf));
        } catch (...) {
            // Swallow all exceptions in noexcept drain path.
        }
        inflight = false;
        inflight_layer = -1;
        inflight_pairs = 0;
        inflight_active_tokens = 0;
    }
};

accord_remote_experts::accord_remote_experts(std::unique_ptr<impl> p) : pimpl(std::move(p)) {}
accord_remote_experts::~accord_remote_experts() = default;

std::unique_ptr<accord_remote_experts> accord_remote_experts::create_from_env(
        const llama_model & model,
        const std::vector<accord_remote_layer_tensors> & layers,
        std::string & err) {
    (void) model;
    err.clear();

    std::string raw_addr;
    if (!get_env_trimmed("ACCORD_REMOTE_EXPERTS", raw_addr)) {
        return nullptr;
    }
    std::string addr;
    size_t endpoint_count = 0u;
    if (!parse_first_remote_endpoint(raw_addr, addr, endpoint_count, err)) {
        return nullptr;
    }

    scoped_zeroize_bytes32 secret_raw;
    std::string secret_file;
    bool secret_from_env = false;
    {
        scoped_zeroize_string secret_hex;
        if (get_env_trimmed("ACCORD_REMOTE_EXPERTS_SECRET", secret_hex.value)) {
            const bool ok = parse_hex32_strict(secret_hex.value, secret_raw.bytes);
            secret_hex.zeroize();
            if (!ok) {
                err = "ACCORD_REMOTE_EXPERTS_SECRET must be strictly 64 hex characters (32 bytes)";
                return nullptr;
            }
            secret_raw.has_value = true;
            secret_from_env = true;
        } else if (get_env_trimmed("ACCORD_REMOTE_EXPERTS_SECRET_FILE", secret_file)) {
            if (!read_secret_file_line_hex32(secret_file, 0u, secret_raw.bytes, err)) {
                return nullptr;
            }
            secret_raw.has_value = true;
        }
    }

    uint8_t wire_dtype = ACRD_DTYPE_Q8_0;
    const char * quant_name = "q8_0";
    std::string quant_env;
    const bool explicit_quant = get_env_trimmed("ACCORD_REMOTE_EXPERTS_QUANT", quant_env);
    if (explicit_quant) {
        if (!parse_wire_quant(quant_env, wire_dtype, quant_name)) {
            err = "ACCORD_REMOTE_EXPERTS_QUANT must be one of q8_0|q8|bf16|f16|fp16|f32|fp32, got '" + quant_env + "'";
            return nullptr;
        }
    }

    double frac = 0.35;
    std::string frac_env;
    if (get_env_trimmed("ACCORD_REMOTE_EXPERTS_FRAC", frac_env)) {
        if (!parse_double_strict(frac_env, frac)) {
            err = "ACCORD_REMOTE_EXPERTS_FRAC is not a valid float: '" + frac_env + "'";
            return nullptr;
        }
    }
    frac = std::clamp(frac, 0.0, 1.0);
    if (frac <= 0.0) {
        return nullptr;
    }

    bool has_max_gib = false;
    double max_gib = 0.0;
    std::string max_gib_env;
    if (get_env_trimmed("ACCORD_REMOTE_EXPERTS_MAX_GIB", max_gib_env)) {
        if (!parse_double_strict(max_gib_env, max_gib) || max_gib < 0.0) {
            err = "ACCORD_REMOTE_EXPERTS_MAX_GIB must be a non-negative float, got '" + max_gib_env + "'";
            return nullptr;
        }
        has_max_gib = true;
        if (max_gib == 0.0) {
            return nullptr;
        }
    }

    uint32_t timeout_s = 0;
    std::string timeout_env;
    if (get_env_trimmed("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", timeout_env)) {
        if (!parse_u32_strict(timeout_env, timeout_s)) {
            err = "ACCORD_REMOTE_EXPERTS_TIMEOUT_S must be an unsigned integer, got '" + timeout_env + "'";
            return nullptr;
        }
    }

    uint32_t reconnect_max = kDefaultReconnectMaxAttempts;
    std::string reconnect_env;
    if (get_env_trimmed("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", reconnect_env)) {
        if (!parse_u32_strict(reconnect_env, reconnect_max)) {
            err = "ACCORD_REMOTE_EXPERTS_RECONNECT_MAX must be an unsigned integer, got '" + reconnect_env + "'";
            return nullptr;
        }
        reconnect_max = std::min(reconnect_max, kMaxReconnectMaxAttempts);
    }

    // Pre-scan host-readable separate 3D MoE layers before opening a TCP socket.
    std::vector<validated_layer> candidates;
    candidates.reserve(layers.size());
    std::unordered_set<int32_t> seen_layers;
    for (const accord_remote_layer_tensors & lt : layers) {
        validated_layer vl;
        if (!inspect_layer(lt, vl)) {
            continue;
        }
        if (!seen_layers.insert(vl.il).second) {
            continue;
        }
        candidates.push_back(vl);
    }
    if (candidates.empty()) {
        std::fprintf(stderr,
            "accord_remote_experts: no eligible host-resident 3D MoE layers found; remote experts disabled\n");
        std::fflush(stderr);
        return nullptr;
    }

    std::sort(candidates.begin(), candidates.end(),
        [](const validated_layer & a, const validated_layer & b) { return a.il < b.il; });

    if (wire_dtype == ACRD_DTYPE_Q8_0 && (candidates[0].n_embd % 32u) != 0u) {
        if (explicit_quant) {
            err = "ACCORD_REMOTE_EXPERTS_QUANT=q8_0 requires n_embd % 32 == 0 (got " +
                  std::to_string(candidates[0].n_embd) + ")";
            return nullptr;
        }
        std::fprintf(stderr,
            "accord_remote_experts: n_embd=%u is not a multiple of 32; falling back wire quant q8_0 -> f16\n",
            candidates[0].n_embd);
        wire_dtype = ACRD_DTYPE_F16;
        quant_name = "f16";
    }

    const auto t_start = std::chrono::steady_clock::now();

    acrd_expert_client_config_t cfg = {};
    acrd_expert_client_config_stamp_abi(&cfg);
    cfg.addr                  = addr.c_str();
    cfg.peer_id               = "accord-engine-llamacpp";
    cfg.expected_responder_id = nullptr;
    cfg.secret                = secret_raw.has_value ? secret_raw.bytes : nullptr;
    cfg.secret_len            = secret_raw.has_value ? sizeof(secret_raw.bytes) : 0u;
    cfg.secret_file_path      = nullptr;
    cfg.wire_dtype            = wire_dtype;
    cfg.initiator_role        = ACRD_ROLE_HOST;
    cfg.reserved0             = 0;
    cfg.io_timeout_secs       = timeout_s;

    acrd_expert_hello_t hello = {};
    acrd_expert_hello_stamp_abi(&hello);
    char err_buf[512] = {};
    client_guard client(acrd_expert_client_connect(
        &cfg,
        &hello,
        err_buf,
        sizeof(err_buf)));
    if (client.ptr == nullptr || reconnect_max == 0u || !secret_from_env) {
        secret_raw.zeroize();
    }
    if (client.ptr == nullptr) {
        err = std::string("acrd_expert_client_connect(") + addr + ") failed: " +
              (err_buf[0] != '\0' ? err_buf : "unknown error");
        return nullptr;
    }
    if ((hello.capabilities & ACRD_CAP_EXPERT_FABRIC) == 0) {
        err = "remote worker at " + addr + " does not advertise ACRD_CAP_EXPERT_FABRIC";
        return nullptr;
    }
    if (hello.n_formats > ACRD_EXPERT_MAX_FORMATS) {
        err = "remote worker at " + addr + " reported invalid n_formats=" + std::to_string(hello.n_formats);
        return nullptr;
    }

    std::unordered_set<uint32_t> worker_formats;
    worker_formats.reserve(hello.n_formats);
    for (uint16_t i = 0; i < hello.n_formats; ++i) {
        worker_formats.insert(hello.format_ids[i]);
    }

    // Filter candidate layers by worker-supported format IDs and uniform geometry.
    std::vector<validated_layer> supported;
    supported.reserve(candidates.size());
    uint32_t n_embd    = 0;
    uint32_t ff_dim    = 0;
    uint32_t n_experts = 0;

    for (const validated_layer & vl : candidates) {
        const bool types_ok =
            worker_formats.count(vl.gate_type) > 0 &&
            worker_formats.count(vl.up_type)   > 0 &&
            worker_formats.count(vl.down_type) > 0;
        if (!types_ok) {
            continue;
        }
        if (supported.empty()) {
            n_embd    = vl.n_embd;
            ff_dim    = vl.ff_dim;
            n_experts = vl.n_experts;
        } else if (vl.n_embd != n_embd || vl.ff_dim != ff_dim || vl.n_experts != n_experts) {
            std::fprintf(stderr,
                "accord_remote_experts: skipping layer %d due to geometry mismatch "
                "(got embd=%u ff=%u exp=%u, expected embd=%u ff=%u exp=%u)\n",
                vl.il, vl.n_embd, vl.ff_dim, vl.n_experts, n_embd, ff_dim, n_experts);
            continue;
        }
        supported.push_back(vl);
    }

    if (supported.empty()) {
        std::fprintf(stderr,
            "accord_remote_experts: worker %s supports %u format_ids; 0 compatible layers, disabling\n",
            addr.c_str(), (unsigned) hello.n_formats);
        std::fflush(stderr);
        return nullptr;
    }

    if (wire_dtype == ACRD_DTYPE_Q8_0 && (n_embd % 32u) != 0u) {
        err = "selected layers have n_embd=" + std::to_string(n_embd) +
              " which is incompatible with q8_0 wire quant";
        return nullptr;
    }

    const uint32_t n_layers = (uint32_t) supported.back().il + 1u;

    // Populate layer_specs for all 0..n_layers-1; skipped/dense layers carry supported[0]'s
    // valid format IDs and receive zero expert assignments.
    std::vector<acrd_expert_layer_spec_t> layer_specs(n_layers, acrd_expert_layer_spec_t {
        supported[0].gate_type,
        supported[0].up_type,
        supported[0].down_type,
        ACRD_EXPERT_ACT_SWIGLU,
    });
    std::vector<const validated_layer *> layer_by_id(n_layers, nullptr);
    for (const validated_layer & vl : supported) {
        layer_specs[vl.il] = acrd_expert_layer_spec_t {
            vl.gate_type,
            vl.up_type,
            vl.down_type,
            ACRD_EXPERT_ACT_SWIGLU,
        };
        layer_by_id[vl.il] = &vl;
    }

    uint8_t model_hash[32] = {};
    compute_model_hash(n_layers, n_experts, n_embd, ff_dim, supported, model_hash);

    // Compute RAM budget = min(worker_hello.max_ram_bytes, ACCORD_REMOTE_EXPERTS_MAX_GIB).
    uint64_t budget_bytes = hello.max_ram_bytes;
    if (has_max_gib) {
        const double cap_d = max_gib * 1024.0 * 1024.0 * 1024.0;
        const uint64_t cap_bytes = (cap_d >= (double) std::numeric_limits<uint64_t>::max())
            ? std::numeric_limits<uint64_t>::max()
            : (uint64_t) cap_d;
        budget_bytes = std::min(budget_bytes, cap_bytes);
    }

    const uint32_t want_per_layer = std::min<uint32_t>(
        n_experts, (uint32_t) std::floor((double) n_experts * frac));

    // Select tail experts round-robin across supported layers so tight RAM budgets
    // balance offload evenly across every layer.
    std::vector<acrd_expert_id_pair_t> assignments;
    assignments.reserve(std::min<size_t>(
        (size_t) supported.size() * (size_t) want_per_layer, kMaxAssignmentsPerFrame));
    uint64_t used_ram = 0;

    for (uint32_t off = 0; off < want_per_layer && assignments.size() < kMaxAssignmentsPerFrame; ++off) {
        const uint16_t exp_id = (uint16_t) (n_experts - 1u - off);
        bool added_any = false;
        for (const validated_layer & vl : supported) {
            if (assignments.size() >= kMaxAssignmentsPerFrame) {
                break;
            }
            if (vl.ram_bytes > budget_bytes || used_ram > budget_bytes - vl.ram_bytes) {
                continue;
            }
            assignments.push_back(acrd_expert_id_pair_t { (uint16_t) vl.il, exp_id });
            used_ram += vl.ram_bytes;
            added_any = true;
        }
        if (!added_any) {
            break;
        }
    }

    if (assignments.empty()) {
        std::fprintf(stderr,
            "accord_remote_experts: 0 experts selected (frac=%.3f, budget=%.2f GiB); remote experts disabled\n",
            frac, (double) budget_bytes / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stderr);
        return nullptr;
    }

    std::sort(assignments.begin(), assignments.end(),
        [](const acrd_expert_id_pair_t & a, const acrd_expert_id_pair_t & b) {
            return a.layer_id != b.layer_id ? a.layer_id < b.layer_id : a.expert_id < b.expert_id;
        });

    const uint64_t plan_epoch = g_next_plan_epoch.fetch_add(1ull, std::memory_order_relaxed);
    uint32_t already_loaded = 0u;
    std::vector<size_t> missing_indices;
    if (assign_keep_existing(
            client.ptr,
            plan_epoch,
            n_layers,
            n_experts,
            n_embd,
            ff_dim,
            model_hash,
            layer_specs,
            assignments,
            already_loaded,
            missing_indices,
            err) != 0) {
        return nullptr;
    }

    // Stream ONLY missing experts in <= 14 MiB ExpertLoad batches directly from host tensor memory.
    uint64_t streamed_bytes = 0u;
    if (stream_missing_experts(
            client.ptr,
            plan_epoch,
            assignments,
            missing_indices,
            layer_by_id,
            streamed_bytes,
            err) != 0) {
        return nullptr;
    }

    const double elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();

    std::fprintf(stderr,
        "accord_remote_experts: connected %s (quant=%s, layers=%zu/%u, n_expert=%u, n_embd=%u, ff_dim=%u) "
        "reused=%u/%zu streamed=%zu (%.2f GiB in %.2fs)\n",
        addr.c_str(), quant_name, supported.size(), n_layers, n_experts, n_embd, ff_dim,
        already_loaded, assignments.size(), missing_indices.size(),
        (double) streamed_bytes / (1024.0 * 1024.0 * 1024.0), elapsed_s);
    std::fflush(stderr);

    auto state = std::make_unique<impl>();
    state->client           = client.release();
    state->plan_epoch       = plan_epoch;
    state->n_layers         = n_layers;
    state->n_experts        = n_experts;
    state->n_embd           = n_embd;
    state->ff_dim           = ff_dim;
    state->wire_dtype       = wire_dtype;
    state->max_batch_tokens = hello.max_batch_tokens > 0
        ? std::min<uint32_t>(hello.max_batch_tokens, kMaxEvalTokens)
        : kMaxEvalTokens;
    state->addr                   = addr;
    state->quant_name             = quant_name;
    state->timeout_s              = timeout_s;
    state->reconnect_max_attempts = reconnect_max;
    if (reconnect_max > 0u) {
        if (!secret_file.empty()) {
            state->secret_file = secret_file;
        } else if (secret_from_env && secret_raw.has_value) {
            std::memcpy(state->saved_secret.bytes, secret_raw.bytes, sizeof(state->saved_secret.bytes));
            state->saved_secret.has_value = true;
        }
    }
    secret_raw.zeroize();
    std::memcpy(state->model_hash, model_hash, sizeof(state->model_hash));
    state->layer_specs      = std::move(layer_specs);
    state->assignments      = std::move(assignments);
    state->supported_layers = std::move(supported);
    state->layer_by_id.assign(n_layers, nullptr);
    for (const validated_layer & vl : state->supported_layers) {
        state->layer_by_id[vl.il] = &vl;
    }

    const size_t total_bits = (size_t) n_layers * (size_t) n_experts;
    state->residency_bits.assign((total_bits + 63u) / 64u, 0ull);
    for (const acrd_expert_id_pair_t & p : state->assignments) {
        const size_t bit = (size_t) p.layer_id * (size_t) n_experts + (size_t) p.expert_id;
        state->residency_bits[bit >> 6] |= (1ull << (bit & 63u));
    }

    state->scratch_active_tok.reserve(64);
    state->scratch_pairs.reserve(512);
    state->scratch_weights.reserve(512);
    state->scratch_x_active.reserve((size_t) 64 * (size_t) n_embd);
    state->scratch_eval_out.reserve((size_t) 64 * (size_t) n_embd);

    return std::unique_ptr<accord_remote_experts>(new accord_remote_experts(std::move(state)));
}

bool accord_remote_experts::holds(int32_t il, int32_t e) const noexcept {
    if (!pimpl || il < 0 || e < 0) {
        return false;
    }
    const uint32_t u_il = (uint32_t) il;
    const uint32_t u_e  = (uint32_t) e;
    if (u_il >= pimpl->n_layers || u_e >= pimpl->n_experts) {
        return false;
    }
    return pimpl->holds_unchecked(u_il, u_e);
}

bool accord_remote_experts::begin_layer(
        int32_t il,
        const float * cur_f32,
        int32_t n_embd,
        int32_t n_tokens,
        const int32_t * remote_ids,
        const float * weights_f32,
        int32_t n_expert_used) {
    if (!pimpl || pimpl->client == nullptr) {
        if (pimpl) {
            pimpl->sticky_error.store(true, std::memory_order_release);
        }
        return false;
    }
    if (pimpl->inflight) {
        std::fprintf(stderr,
            "accord_remote_experts: draining stale inflight RPC (layer %d) before starting layer %d\n",
            pimpl->inflight_layer, il);
        pimpl->drain_inflight();
    }
    if (n_tokens <= 0 || n_expert_used <= 0 || remote_ids == nullptr) {
        pimpl->st_layers_skipped.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (il < 0 || (uint32_t) il >= pimpl->n_layers) {
        pimpl->st_layers_skipped.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (cur_f32 == nullptr || weights_f32 == nullptr || n_embd != (int32_t) pimpl->n_embd || n_tokens > 65535) {
        std::fprintf(stderr,
            "accord_remote_experts: begin_layer(%d) invalid args (cur=%p, w=%p, n_embd=%d/%u, n_tokens=%d)\n",
            il, (const void *) cur_f32, (const void *) weights_f32, n_embd, pimpl->n_embd, n_tokens);
        pimpl->sticky_error.store(true, std::memory_order_release);
        return false;
    }

    auto & active_tok = pimpl->scratch_active_tok;
    auto & pairs      = pimpl->scratch_pairs;
    auto & weights    = pimpl->scratch_weights;
    auto & x_active   = pimpl->scratch_x_active;
    active_tok.clear();
    pairs.clear();
    weights.clear();
    x_active.clear();

    const uint32_t u_il = (uint32_t) il;
    const size_t n_used_sz = (size_t) n_expert_used;
    const size_t embd_sz   = (size_t) pimpl->n_embd;

    // ggml layout:
    //   remote_ids:  I32 [n_expert_used, n_tokens]     -> tok * n_expert_used + slot
    //   weights_f32: F32 [1, n_expert_used, n_tokens]  -> tok * n_expert_used + slot
    //   cur_f32:     F32 [n_embd, n_tokens]            -> tok * n_embd + d
    for (int32_t tok = 0; tok < n_tokens; ++tok) {
        int32_t active_idx = -1;
        const size_t tok_base = (size_t) tok * n_used_sz;
        for (int32_t slot = 0; slot < n_expert_used; ++slot) {
            const int32_t exp_id = remote_ids[tok_base + (size_t) slot];
            if (exp_id < 0) {
                continue;
            }
            if ((uint32_t) exp_id >= pimpl->n_experts || !pimpl->holds_unchecked(u_il, (uint32_t) exp_id)) {
                std::fprintf(stderr,
                    "accord_remote_experts: begin_layer(%d) requested non-resident expert %d\n",
                    il, exp_id);
                pimpl->sticky_error.store(true, std::memory_order_release);
                return false;
            }
            const float w = weights_f32[tok_base + (size_t) slot];
            if (!std::isfinite(w)) {
                std::fprintf(stderr,
                    "accord_remote_experts: begin_layer(%d) non-finite router weight at tok=%d slot=%d\n",
                    il, tok, slot);
                pimpl->sticky_error.store(true, std::memory_order_release);
                return false;
            }
            if (active_idx < 0) {
                active_idx = (int32_t) active_tok.size();
                active_tok.push_back((uint16_t) tok);
                const float * src_row = cur_f32 + (size_t) tok * embd_sz;
                x_active.insert(x_active.end(), src_row, src_row + embd_sz);
            }
            pairs.push_back(acrd_expert_eval_pair_t {
                (uint16_t) active_idx,
                (uint16_t) exp_id,
            });
            weights.push_back(w);
        }
    }

    if (pairs.empty()) {
        pimpl->scratch_chunks.clear();
        pimpl->st_layers_skipped.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    auto & chunks = pimpl->scratch_chunks;
    chunks.clear();
    const uint32_t max_toks = std::max<uint32_t>(1u, pimpl->max_batch_tokens);
    const bool needs_chunking = (active_tok.size() > max_toks || pairs.size() > kMaxEvalPairs);

    uint16_t first_tok_count = (uint16_t) active_tok.size();
    uint16_t first_pair_count = (uint16_t) pairs.size();
    if (needs_chunking) {
        // `pairs` are emitted in non-decreasing `active_tok_idx` order above.
        // Group contiguous active tokens into chunks within `(max_toks, kMaxEvalPairs)`;
        // if a single token exceeds `kMaxEvalPairs`, split its pairs across consecutive chunks
        // (finish_layer accumulates `+=` across chunks for multi-chunk dispatches).
        const uint32_t total_pairs = (uint32_t) pairs.size();
        uint32_t p = 0u;
        while (p < total_pairs) {
            const uint32_t tok_start = pairs[p].active_tok_idx;
            uint32_t tok_end = tok_start;
            uint32_t pair_end = p;
            while (pair_end < total_pairs) {
                const uint32_t t = pairs[pair_end].active_tok_idx;
                if (t - tok_start >= max_toks) {
                    break;
                }
                if (pair_end - p >= kMaxEvalPairs) {
                    break;
                }
                tok_end = t;
                ++pair_end;
            }
            const uint32_t p_count = pair_end - p;
            const uint32_t t_count = (tok_end - tok_start) + 1u;
            chunks.push_back(impl::eval_chunk { tok_start, t_count, p, p_count });
            p = pair_end;
        }
        first_tok_count = (uint16_t) chunks[0].tok_count;
        first_pair_count = (uint16_t) chunks[0].pair_count;
    }

    acrd_expert_eval_req_t eval_req = {};
    acrd_expert_eval_req_stamp_abi(&eval_req);
    eval_req.plan_epoch      = pimpl->plan_epoch;
    eval_req.layer_id        = u_il;
    eval_req.n_embd          = pimpl->n_embd;
    eval_req.n_active_tokens = first_tok_count;
    eval_req.n_pairs         = first_pair_count;
    eval_req.wire_dtype      = pimpl->wire_dtype;
    eval_req.eval_flags      = 0u;
    eval_req.reserved0       = 0u;
    eval_req.pairs           = pairs.data();
    eval_req.weights_f32     = weights.data();
    eval_req.x_f32           = x_active.data();

    pimpl->layer_reconnect_budget = pimpl->reconnect_max_attempts;
    const uint16_t min_batch = needs_chunking ? pimpl->max_chunk_tokens_from(0u) : first_tok_count;
    char err_buf[512] = {};
    int32_t rc = 0;
    for (;;) {
        eval_req.plan_epoch = pimpl->plan_epoch;
        err_buf[0] = '\0';
        rc = acrd_expert_client_eval_begin(
            pimpl->client,
            &eval_req,
            err_buf,
            sizeof(err_buf));
        if (rc == 0) {
            break;
        }
        if (rc == ACRD_ERR_TRANSPORT && pimpl->layer_reconnect_budget > 0u) {
            std::string rec_err;
            if (pimpl->reconnect_and_resync(min_batch, pimpl->layer_reconnect_budget, rec_err)) {
                continue;
            }
            std::snprintf(err_buf, sizeof(err_buf), "%s", rec_err.c_str());
        } else if (rc == ACRD_ERR_TRANSPORT) {
            pimpl->drop_dead_client();
        }
        break;
    }
    if (rc != 0) {
        std::fprintf(stderr,
            "accord_remote_experts: acrd_expert_client_eval_begin(layer=%d) failed: %s\n",
            il, err_buf[0] != '\0' ? err_buf : "unknown error");
        chunks.clear();
        pimpl->sticky_error.store(true, std::memory_order_release);
        return false;
    }

    pimpl->inflight               = true;
    pimpl->inflight_layer         = il;
    pimpl->inflight_pairs         = first_pair_count;
    pimpl->inflight_active_tokens = first_tok_count;
    return true;
}

bool accord_remote_experts::finish_layer(
        int32_t il,
        float * out_f32,
        int32_t n_embd,
        int32_t n_tokens) {
    if (!pimpl || pimpl->client == nullptr) {
        if (pimpl) {
            pimpl->sticky_error.store(true, std::memory_order_release);
        }
        return false;
    }
    if (out_f32 == nullptr || n_embd != (int32_t) pimpl->n_embd || n_tokens <= 0) {
        std::fprintf(stderr,
            "accord_remote_experts: finish_layer(%d) invalid args (dst=%p, n_embd=%d/%u, t=%d)\n",
            il, (void *) out_f32, n_embd, pimpl->n_embd, n_tokens);
        pimpl->drain_inflight();
        pimpl->sticky_error.store(true, std::memory_order_release);
        return false;
    }
    const size_t embd_sz  = (size_t) pimpl->n_embd;
    const size_t out_bytes = (size_t) n_tokens * embd_sz * sizeof(float);
    if (!pimpl->inflight) {
        std::memset(out_f32, 0, out_bytes);
        return true;
    }
    if (pimpl->inflight_layer != il) {
        std::fprintf(stderr,
            "accord_remote_experts: finish_layer(%d) mismatch against inflight layer %d\n",
            il, pimpl->inflight_layer);
        std::memset(out_f32, 0, out_bytes);
        pimpl->drain_inflight();
        pimpl->sticky_error.store(true, std::memory_order_release);
        return false;
    }

    const uint16_t n_active         = pimpl->inflight_active_tokens;
    const uint32_t dispatched_pairs = pimpl->inflight_pairs;
    const bool is_chunked           = !pimpl->scratch_chunks.empty();
    const bool direct_write         = !is_chunked && ((int32_t) n_active == n_tokens);

    float * recv_dst = out_f32;
    if (!direct_write) {
        const size_t need = (size_t) n_active * embd_sz;
        if (pimpl->scratch_eval_out.size() < need) {
            pimpl->scratch_eval_out.resize(need, 0.0f);
        }
        recv_dst = pimpl->scratch_eval_out.data();
    }

    uint32_t remote_compute_us = 0;
    uint32_t wall_us = 0;
    char err_buf[512] = {};

    const auto t0 = std::chrono::steady_clock::now();
    int32_t rc = acrd_expert_client_eval_finish(
        pimpl->client,
        recv_dst,
        n_active,
        &remote_compute_us,
        &wall_us,
        err_buf,
        sizeof(err_buf));
    const auto t1 = std::chrono::steady_clock::now();
    uint64_t total_wait_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    pimpl->inflight               = false;
    pimpl->inflight_layer         = -1;
    pimpl->inflight_pairs         = 0;
    pimpl->inflight_active_tokens = 0;

    if (rc == ACRD_ERR_TRANSPORT && pimpl->layer_reconnect_budget > 0u) {
        const uint16_t min_batch = is_chunked ? pimpl->max_chunk_tokens_from(0u) : n_active;
        std::string rec_err;
        if (pimpl->reconnect_and_resync(min_batch, pimpl->layer_reconnect_budget, rec_err)) {
            acrd_expert_eval_req_t retry_req = {};
            acrd_expert_eval_req_stamp_abi(&retry_req);
            retry_req.layer_id        = (uint32_t) il;
            retry_req.n_embd          = pimpl->n_embd;
            retry_req.n_active_tokens = n_active;
            retry_req.n_pairs         = (uint16_t) dispatched_pairs;
            retry_req.wire_dtype      = pimpl->wire_dtype;
            retry_req.eval_flags      = 0u;
            retry_req.reserved0       = 0u;
            retry_req.pairs           = pimpl->scratch_pairs.data();
            retry_req.weights_f32     = pimpl->scratch_weights.data();
            retry_req.x_f32           = pimpl->scratch_x_active.data();
            if (pimpl->eval_sync_with_retry(
                    retry_req,
                    recv_dst,
                    min_batch,
                    pimpl->layer_reconnect_budget,
                    remote_compute_us,
                    wall_us,
                    total_wait_us,
                    err_buf,
                    sizeof(err_buf))) {
                rc = 0;
            }
        } else {
            std::snprintf(err_buf, sizeof(err_buf), "%s", rec_err.c_str());
        }
    } else if (rc == ACRD_ERR_TRANSPORT) {
        pimpl->drop_dead_client();
    }

    if (rc != 0) {
        std::fprintf(stderr,
            "accord_remote_experts: acrd_expert_client_eval_finish(layer=%d) failed: %s\n",
            il, err_buf[0] != '\0' ? err_buf : "unknown error");
        pimpl->scratch_chunks.clear();
        std::memset(out_f32, 0, out_bytes);
        pimpl->sticky_error.store(true, std::memory_order_release);
        return false;
    }

    uint64_t total_pairs = dispatched_pairs;
    uint64_t total_remote_compute_us = remote_compute_us;
    uint64_t total_wall_us = wall_us;

    if (!is_chunked) {
        if (!direct_write) {
            std::memset(out_f32, 0, out_bytes);
            const auto & active_tok = pimpl->scratch_active_tok;
            const size_t row_bytes = embd_sz * sizeof(float);
            for (uint16_t a = 0; a < n_active; ++a) {
                const uint16_t tok = active_tok[a];
                if ((int32_t) tok < n_tokens) {
                    std::memcpy(
                        out_f32 + (size_t) tok * embd_sz,
                        recv_dst + (size_t) a * embd_sz,
                        row_bytes);
                }
            }
        }
    } else {
        std::memset(out_f32, 0, out_bytes);
        const auto & active_tok = pimpl->scratch_active_tok;
        auto accum_chunk = [&](const impl::eval_chunk & ch, const float * src) {
            for (uint32_t a = 0u; a < ch.tok_count; ++a) {
                const uint16_t tok = active_tok[ch.tok_begin + a];
                if ((int32_t) tok < n_tokens) {
                    float * dst_row = out_f32 + (size_t) tok * embd_sz;
                    const float * src_row = src + (size_t) a * embd_sz;
                    for (size_t d = 0u; d < embd_sz; ++d) {
                        dst_row[d] += src_row[d];
                    }
                }
            }
        };

        accum_chunk(pimpl->scratch_chunks[0], recv_dst);

        const size_t n_chunks = pimpl->scratch_chunks.size();
        auto & chunk_pairs = pimpl->scratch_chunk_pairs;
        for (size_t ci = 1u; ci < n_chunks; ++ci) {
            const impl::eval_chunk & ch = pimpl->scratch_chunks[ci];
            chunk_pairs.resize(ch.pair_count);
            for (uint32_t j = 0u; j < ch.pair_count; ++j) {
                const acrd_expert_eval_pair_t & sp = pimpl->scratch_pairs[ch.pair_begin + j];
                chunk_pairs[j] = acrd_expert_eval_pair_t {
                    (uint16_t) (sp.active_tok_idx - ch.tok_begin),
                    sp.expert_id,
                };
            }

            acrd_expert_eval_req_t sub_req = {};
            acrd_expert_eval_req_stamp_abi(&sub_req);
            sub_req.plan_epoch      = pimpl->plan_epoch;
            sub_req.layer_id        = (uint32_t) il;
            sub_req.n_embd          = pimpl->n_embd;
            sub_req.n_active_tokens = (uint16_t) ch.tok_count;
            sub_req.n_pairs         = (uint16_t) ch.pair_count;
            sub_req.wire_dtype      = pimpl->wire_dtype;
            sub_req.eval_flags      = 0u;
            sub_req.reserved0       = 0u;
            sub_req.pairs           = chunk_pairs.data();
            sub_req.weights_f32     = pimpl->scratch_weights.data() + ch.pair_begin;
            sub_req.x_f32           = pimpl->scratch_x_active.data() + (size_t) ch.tok_begin * embd_sz;

            const size_t need = (size_t) ch.tok_count * embd_sz;
            if (pimpl->scratch_eval_out.size() < need) {
                pimpl->scratch_eval_out.resize(need, 0.0f);
            }
            uint32_t sub_compute_us = 0;
            uint32_t sub_wall_us = 0;
            const uint16_t min_batch = pimpl->max_chunk_tokens_from(ci);
            if (!pimpl->eval_sync_with_retry(
                    sub_req,
                    pimpl->scratch_eval_out.data(),
                    min_batch,
                    pimpl->layer_reconnect_budget,
                    sub_compute_us,
                    sub_wall_us,
                    total_wait_us,
                    err_buf,
                    sizeof(err_buf))) {
                std::fprintf(stderr,
                    "accord_remote_experts: eval(layer=%d, chunk=%zu/%zu) failed: %s\n",
                    il, ci, n_chunks, err_buf[0] != '\0' ? err_buf : "unknown error");
                pimpl->scratch_chunks.clear();
                std::memset(out_f32, 0, out_bytes);
                pimpl->sticky_error.store(true, std::memory_order_release);
                return false;
            }

            accum_chunk(ch, pimpl->scratch_eval_out.data());
            total_pairs += ch.pair_count;
            total_remote_compute_us += sub_compute_us;
            total_wall_us += sub_wall_us;
        }
        pimpl->scratch_chunks.clear();
    }

    pimpl->st_layers_dispatched.fetch_add(1, std::memory_order_relaxed);
    pimpl->st_total_pairs.fetch_add(total_pairs, std::memory_order_relaxed);
    pimpl->st_remote_compute_us.fetch_add(total_remote_compute_us, std::memory_order_relaxed);
    pimpl->st_wall_us.fetch_add(total_wall_us, std::memory_order_relaxed);
    pimpl->st_host_wait_us.fetch_add(total_wait_us, std::memory_order_relaxed);
    return true;
}

void accord_remote_experts::drain_inflight() noexcept {
    if (pimpl) {
        pimpl->drain_inflight();
    }
}

void accord_remote_experts::clear_error() noexcept {
    if (pimpl) {
        pimpl->sticky_error.store(false, std::memory_order_release);
    }
}

bool accord_remote_experts::has_error() const noexcept {
    return pimpl ? pimpl->sticky_error.load(std::memory_order_acquire) : false;
}

bool accord_remote_experts::take_error() noexcept {
    return pimpl ? pimpl->sticky_error.exchange(false, std::memory_order_acq_rel) : false;
}

accord_remote_stats accord_remote_experts::stats() const noexcept {
    accord_remote_stats s;
    if (!pimpl) {
        return s;
    }
    s.layers_dispatched = pimpl->st_layers_dispatched.load(std::memory_order_relaxed);
    s.layers_skipped    = pimpl->st_layers_skipped.load(std::memory_order_relaxed);
    s.total_pairs       = pimpl->st_total_pairs.load(std::memory_order_relaxed);
    s.remote_compute_us = pimpl->st_remote_compute_us.load(std::memory_order_relaxed);
    s.wall_us           = pimpl->st_wall_us.load(std::memory_order_relaxed);
    s.host_wait_us      = pimpl->st_host_wait_us.load(std::memory_order_relaxed);
    s.reconnects_ok     = pimpl->st_reconnects_ok.load(std::memory_order_relaxed);
    s.reconnects_failed = pimpl->st_reconnects_failed.load(std::memory_order_relaxed);
    return s;
}

void accord_remote_experts::log_stats(const char * tag) const {
    const accord_remote_stats s = stats();
    const double denom = s.layers_dispatched > 0 ? (double) s.layers_dispatched : 1.0;
    const char * label = (tag != nullptr && tag[0] != '\0') ? tag : "summary";
    std::fprintf(stderr,
        "acrd_remote[%s]: dispatched=%llu skipped=%llu pairs=%llu "
        "remote_compute=%.3f ms/l wall=%.3f ms/l host_wait=%.3f ms/l",
        label,
        (unsigned long long) s.layers_dispatched,
        (unsigned long long) s.layers_skipped,
        (unsigned long long) s.total_pairs,
        (double) s.remote_compute_us / (1000.0 * denom),
        (double) s.wall_us / (1000.0 * denom),
        (double) s.host_wait_us / (1000.0 * denom));
    if (s.reconnects_ok > 0 || s.reconnects_failed > 0) {
        std::fprintf(stderr, " reconnects_ok=%llu reconnects_failed=%llu",
            (unsigned long long) s.reconnects_ok,
            (unsigned long long) s.reconnects_failed);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

// Exposed for standalone unit testing without widening the frozen public header.
bool accord_remote_parse_first_endpoint_for_test(
        const char * raw,
        std::string & out_addr,
        size_t & out_count,
        std::string & err) {
    err.clear();
    return parse_first_remote_endpoint(raw != nullptr ? std::string(raw) : std::string(), out_addr, out_count, err);
}

bool accord_remote_read_secret_file_line_for_test(
        const char * path,
        size_t line_idx,
        uint8_t out[32],
        std::string & err) {
    err.clear();
    return read_secret_file_line_hex32(path != nullptr ? std::string(path) : std::string(), line_idx, out, err);
}

void accord_remote_secure_zero_for_test(void * data, size_t len) noexcept {
    secure_zero_bytes(data, len);
}

bool accord_remote_parse_wire_quant_for_test(
        const char * raw,
        uint8_t & out_dtype,
        const char *& out_name) {
    return parse_wire_quant(raw != nullptr ? std::string(raw) : std::string(), out_dtype, out_name);
}

#endif // LLAMA_HAVE_ACCORD_REMOTE_EXPERTS
