// tests/test-accord-remote-experts.cpp
//
// Standalone unit & loopback integration tests for `accord_remote_experts` (MIT License).
// Verifies FIPS 180-4 SHA-256 vectors, zero-overhead unset env path, strict 64-hex secret
// enforcement, KEEP_EXISTING 0-byte reconnect / partial delta / model_hash mismatch full reload
// against an in-process C-ABI v4 `acrd_serve_expert_tcp` server, 0-RTT skip, synchronous cur_f32
// capture, drain_inflight, and exact `[n_embd, n_tokens]` weighted-reduce output in F32 & Q8_0.

#include "accord-remote-experts.h"
#include "accord_wire.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <process.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

extern void accord_remote_sha256_for_test(const uint8_t * data, size_t len, uint8_t out[32]) noexcept;
extern bool accord_remote_parse_first_endpoint_for_test(
    const char * raw, std::string & out_addr, size_t & out_count, std::string & err);
extern bool accord_remote_read_secret_file_line_for_test(
    const char * path, size_t line_idx, uint8_t out[32], std::string & err);
extern void accord_remote_secure_zero_for_test(void * data, size_t len) noexcept;
extern bool accord_remote_parse_wire_quant_for_test(
    const char * raw, uint8_t & out_dtype, const char *& out_name);

namespace {

#define TEST_CHECK(cond)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::fflush(stderr);                                                                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

void set_env_var(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value == nullptr || value[0] == '\0') {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

void clear_all_remote_env() {
    set_env_var("ACCORD_REMOTE_EXPERTS", nullptr);
    set_env_var("ACCORD_REMOTE_EXPERTS_SECRET", nullptr);
    set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", nullptr);
    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", nullptr);
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", nullptr);
    set_env_var("ACCORD_REMOTE_EXPERTS_MAX_GIB", nullptr);
    set_env_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", nullptr);
    set_env_var("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", nullptr);
    set_env_var("ACCORD_EDGE_SECRET_FILE", nullptr);
}

struct temp_secret_file {
    std::string path;

    explicit temp_secret_file(const std::string & content, bool insecure_unix_mode = false) {
        static std::atomic<uint64_t> counter { 1 };
#if defined(_WIN32)
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
        const std::filesystem::path p = std::filesystem::temp_directory_path() /
            ("acrd_remote_secret_test_" + std::to_string(pid) + "_" +
             std::to_string(counter.fetch_add(1)) + ".key");
        path = p.string();

#if defined(_WIN32)
        std::FILE * fp = nullptr;
        TEST_CHECK(fopen_s(&fp, path.c_str(), "wb") == 0 && fp != nullptr);
#else
        std::FILE * fp = std::fopen(path.c_str(), "wb");
        TEST_CHECK(fp != nullptr);
#endif
        if (!content.empty()) {
            TEST_CHECK(std::fwrite(content.data(), 1u, content.size(), fp) == content.size());
        }
        TEST_CHECK(std::fclose(fp) == 0);
#if !defined(_WIN32)
        TEST_CHECK(::chmod(path.c_str(), insecure_unix_mode ? 0644 : 0600) == 0);
#else
        (void) insecure_unix_mode;
#endif
    }

    ~temp_secret_file() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }

    temp_secret_file(const temp_secret_file &) = delete;
    temp_secret_file & operator=(const temp_secret_file &) = delete;
};

std::string hex_encode(const uint8_t * data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        s.push_back(kHex[(data[i] >> 4) & 0xf]);
        s.push_back(kHex[data[i] & 0xf]);
    }
    return s;
}

uint16_t pick_ephemeral_port() {
#if defined(_WIN32)
    WSADATA wsa = {};
    TEST_CHECK(WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    TEST_CHECK(fd != INVALID_SOCKET);
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    TEST_CHECK(fd >= 0);
#endif
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    TEST_CHECK(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    TEST_CHECK(bind(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) == 0);
    socklen_t len = sizeof(addr);
    TEST_CHECK(getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) == 0);
    const uint16_t port = ntohs(addr.sin_port);
#if defined(_WIN32)
    closesocket(fd);
#else
    close(fd);
#endif
    TEST_CHECK(port != 0);
    return port;
}

// ---------------------------------------------------------------------------
// Synthetic host F32 expert tensors and exact reference SwiGLU evaluator
// ---------------------------------------------------------------------------

struct synthetic_layer {
    int32_t il = 0;
    int32_t n_embd = 0;
    int32_t ff_dim = 0;
    int32_t n_experts = 0;
    std::vector<float> gate_data;
    std::vector<float> up_data;
    std::vector<float> down_data;
    ggml_tensor gate_t = {};
    ggml_tensor up_t   = {};
    ggml_tensor down_t = {};

    void init(int32_t layer_id, int32_t embd, int32_t ff, int32_t n_exp, ggml_type type = GGML_TYPE_F32) {
        il        = layer_id;
        n_embd    = embd;
        ff_dim    = ff;
        n_experts = n_exp;

        gate_data.resize((size_t) n_exp * (size_t) ff * (size_t) embd);
        up_data.resize((size_t) n_exp * (size_t) ff * (size_t) embd);
        down_data.resize((size_t) n_exp * (size_t) embd * (size_t) ff);

        // Deterministic small weights so F32 and Q8_0 stay well-conditioned.
        for (int32_t e = 0; e < n_exp; ++e) {
            for (int32_t r = 0; r < ff; ++r) {
                for (int32_t c = 0; c < embd; ++c) {
                    const float base = 0.02f * (float) (((layer_id * 13 + e * 7 + r * 3 + c) % 19) - 9);
                    const size_t idx = ((size_t) e * (size_t) ff + (size_t) r) * (size_t) embd + (size_t) c;
                    gate_data[idx] = base;
                    up_data[idx]   = 0.02f * (float) (((layer_id * 5 + e * 11 + r * 7 + c * 3) % 17) - 8);
                }
            }
            for (int32_t r = 0; r < embd; ++r) {
                for (int32_t c = 0; c < ff; ++c) {
                    const size_t idx = ((size_t) e * (size_t) embd + (size_t) r) * (size_t) ff + (size_t) c;
                    down_data[idx] = 0.025f * (float) (((layer_id * 17 + e * 5 + r * 11 + c) % 23) - 11);
                }
            }
        }

        const size_t elem_bytes = (type == GGML_TYPE_F16) ? 2u : sizeof(float);
        auto fill_tensor = [type, elem_bytes](ggml_tensor & t, int64_t ne0, int64_t ne1, int64_t ne2, void * ptr) {
            std::memset(&t, 0, sizeof(t));
            t.type   = type;
            t.buffer = nullptr;
            t.ne[0]  = ne0;
            t.ne[1]  = ne1;
            t.ne[2]  = ne2;
            t.ne[3]  = 1;
            t.nb[0]  = elem_bytes;
            t.nb[1]  = (size_t) ne0 * elem_bytes;
            t.nb[2]  = t.nb[1] * (size_t) ne1;
            t.nb[3]  = t.nb[2] * (size_t) ne2;
            t.data   = ptr;
        };

        fill_tensor(gate_t, embd, ff,   n_exp, gate_data.data());
        fill_tensor(up_t,   embd, ff,   n_exp, up_data.data());
        fill_tensor(down_t, ff,   embd, n_exp, down_data.data());
    }

    accord_remote_layer_tensors view() const {
        return accord_remote_layer_tensors { il, &gate_t, &up_t, &down_t };
    }
};

void ref_eval_expert_f32(
        const float * gate_w, // [ff_dim, n_embd]
        const float * up_w,   // [ff_dim, n_embd]
        const float * down_w, // [n_embd, ff_dim]
        int32_t n_embd,
        int32_t ff_dim,
        const float * x,
        float * y) {
    std::vector<float> mid((size_t) ff_dim, 0.0f);
    for (int32_t r = 0; r < ff_dim; ++r) {
        double g = 0.0;
        double u = 0.0;
        const float * gr = gate_w + (size_t) r * (size_t) n_embd;
        const float * ur = up_w   + (size_t) r * (size_t) n_embd;
        for (int32_t c = 0; c < n_embd; ++c) {
            g += (double) gr[c] * (double) x[c];
            u += (double) ur[c] * (double) x[c];
        }
        const double silu = g / (1.0 + std::exp(-g));
        mid[(size_t) r] = (float) (silu * u);
    }
    for (int32_t r = 0; r < n_embd; ++r) {
        double acc = 0.0;
        const float * dr = down_w + (size_t) r * (size_t) ff_dim;
        for (int32_t c = 0; c < ff_dim; ++c) {
            acc += (double) dr[c] * (double) mid[(size_t) c];
        }
        y[r] = (float) acc;
    }
}

// ---------------------------------------------------------------------------
// In-process mock ACRD v4 Expert Fabric server
// ---------------------------------------------------------------------------

struct stored_expert_blobs {
    std::vector<uint8_t> gate;
    std::vector<uint8_t> up;
    std::vector<uint8_t> down;
};

struct mock_v4_server {
    std::mutex mu;
    uint64_t max_ram_bytes = 64ull * 1024ull * 1024ull;
    uint32_t max_batch_tokens = 32;
    std::vector<uint32_t> supported_formats = { (uint32_t) GGML_TYPE_F32 };

    uint32_t n_layers  = 0;
    uint32_t n_experts = 0;
    uint32_t n_embd    = 0;
    uint32_t ff_dim    = 0;
    bool has_hash = false;
    std::array<uint8_t, 32> model_hash = {};
    std::vector<acrd_expert_layer_spec_t> layer_specs;
    std::set<std::pair<uint16_t, uint16_t>> assigned;
    std::map<std::pair<uint16_t, uint16_t>, stored_expert_blobs> loaded;

    // Counters observed by test assertions
    uint64_t hello_calls = 0;
    uint64_t assign_calls = 0;
    uint64_t load_calls = 0;
    uint64_t load_items_total = 0;
    uint64_t eval_calls = 0;
    uint32_t last_already_loaded = 0;
    uint64_t last_assign_plan_epoch = 0;
    uint64_t last_eval_plan_epoch = 0;
    uint16_t last_eval_active_tokens = 0;
    uint16_t last_eval_pairs = 0;
    std::array<uint8_t, 32> last_model_hash = {};
    std::vector<std::pair<uint16_t, uint16_t>> loaded_history;
    bool fail_next_eval = false;
    std::function<void(mock_v4_server &)> on_eval_hook;

    static int32_t on_hello(void * ud, acrd_expert_hello_t * out_hello) {
        auto * self = static_cast<mock_v4_server *>(ud);
        std::lock_guard<std::mutex> lk(self->mu);
        self->hello_calls++;
        acrd_expert_hello_stamp_abi(out_hello);
        out_hello->server_version   = 1;
        out_hello->cpu_threads      = 4;
        out_hello->max_ram_bytes    = self->max_ram_bytes;
        out_hello->capabilities     = ACRD_CAP_EXPERT_FABRIC;
        out_hello->max_batch_tokens = self->max_batch_tokens;
        out_hello->n_formats        = (uint16_t) self->supported_formats.size();
        out_hello->reserved0        = 0;
        for (size_t i = 0; i < self->supported_formats.size() && i < ACRD_EXPERT_MAX_FORMATS; ++i) {
            out_hello->format_ids[i] = self->supported_formats[i];
        }
        return 0;
    }

    static int32_t on_assign(
            void * ud,
            uint64_t plan_epoch,
            uint32_t n_layers,
            uint32_t n_experts,
            uint32_t n_embd,
            uint32_t ff_dim,
            uint32_t flags,
            const uint8_t * model_hash_32,
            const acrd_expert_layer_spec_t * layer_specs,
            size_t n_layer_specs,
            const acrd_expert_id_pair_t * assignments,
            size_t n_assignments,
            uint32_t * out_total_assigned,
            uint64_t * out_allocated_bytes,
            uint32_t * out_reused_count,
            uint8_t * out_missing_bitmap,
            size_t missing_bitmap_len) {
        auto * self = static_cast<mock_v4_server *>(ud);
        std::lock_guard<std::mutex> lk(self->mu);
        self->assign_calls++;
        self->last_assign_plan_epoch = plan_epoch;

        for (size_t i = 0; i < n_layer_specs; ++i) {
            if ((layer_specs[i].flags & ACRD_EXPERT_ACT_MASK) != ACRD_EXPERT_ACT_SWIGLU ||
                (layer_specs[i].flags & ~ACRD_EXPERT_ACT_MASK) != 0u) {
                return -1;
            }
        }

        const bool keep_existing = (flags & ACRD_ASSIGN_FLAG_KEEP_EXISTING) != 0;
        const bool has_incoming_hash = (flags & ACRD_ASSIGN_FLAG_HAS_MODEL_HASH) != 0 && model_hash_32 != nullptr;
        std::array<uint8_t, 32> incoming_hash = {};
        bool incoming_nonzero = false;
        if (has_incoming_hash) {
            std::memcpy(incoming_hash.data(), model_hash_32, 32);
            for (uint8_t b : incoming_hash) {
                if (b != 0) {
                    incoming_nonzero = true;
                    break;
                }
            }
            self->last_model_hash = incoming_hash;
        }

        auto specs_match = [&]() {
            if (self->layer_specs.size() != n_layer_specs) {
                return false;
            }
            for (size_t i = 0; i < n_layer_specs; ++i) {
                const auto & a = self->layer_specs[i];
                const auto & b = layer_specs[i];
                if (a.gate_format_id != b.gate_format_id ||
                    a.up_format_id   != b.up_format_id ||
                    a.down_format_id != b.down_format_id ||
                    a.flags          != b.flags) {
                    return false;
                }
            }
            return true;
        };

        const bool can_reuse =
            keep_existing &&
            has_incoming_hash &&
            incoming_nonzero &&
            self->has_hash &&
            self->model_hash == incoming_hash &&
            self->n_layers  == n_layers &&
            self->n_experts == n_experts &&
            self->n_embd    == n_embd &&
            self->ff_dim    == ff_dim &&
            specs_match();

        if (!can_reuse) {
            self->loaded.clear();
        }

        self->n_layers  = n_layers;
        self->n_experts = n_experts;
        self->n_embd    = n_embd;
        self->ff_dim    = ff_dim;
        self->has_hash  = has_incoming_hash && incoming_nonzero;
        if (self->has_hash) {
            self->model_hash = incoming_hash;
        }
        self->layer_specs.assign(layer_specs, layer_specs + n_layer_specs);

        self->assigned.clear();
        for (size_t i = 0; i < n_assignments; ++i) {
            self->assigned.insert({ assignments[i].layer_id, assignments[i].expert_id });
        }

        // Evict previously loaded experts not in the new assignment set.
        for (auto it = self->loaded.begin(); it != self->loaded.end(); ) {
            if (self->assigned.count(it->first) == 0) {
                it = self->loaded.erase(it);
            } else {
                ++it;
            }
        }

        uint32_t already = 0;
        if (keep_existing) {
            for (size_t i = 0; i < n_assignments; ++i) {
                const std::pair<uint16_t, uint16_t> key { assignments[i].layer_id, assignments[i].expert_id };
                if (self->loaded.count(key) > 0) {
                    already++;
                } else if (out_missing_bitmap != nullptr && (i >> 3) < missing_bitmap_len) {
                    out_missing_bitmap[i >> 3] |= (uint8_t) (1u << (i & 7u));
                }
            }
        }

        self->last_already_loaded = already;
        if (out_reused_count != nullptr) {
            *out_reused_count = already;
        }
        *out_total_assigned = (uint32_t) self->assigned.size();
        *out_allocated_bytes = (uint64_t) self->assigned.size() * 3ull * (uint64_t) n_embd * (uint64_t) ff_dim * sizeof(float);
        return 0;
    }

    static int32_t on_load(
            void * ud,
            uint64_t /*plan_epoch*/,
            uint32_t /*flags*/,
            const acrd_expert_load_item_t * items,
            size_t n_items,
            uint32_t * out_total_loaded,
            uint64_t * out_loaded_bytes) {
        auto * self = static_cast<mock_v4_server *>(ud);
        std::lock_guard<std::mutex> lk(self->mu);
        self->load_calls++;
        self->load_items_total += n_items;

        for (size_t i = 0; i < n_items; ++i) {
            const acrd_expert_load_item_t & it = items[i];
            if (it.extra_len != 0u) {
                return -1;
            }
            const std::pair<uint16_t, uint16_t> key { it.layer_id, it.expert_id };
            if (self->assigned.count(key) == 0) {
                return -1;
            }
            stored_expert_blobs b;
            b.gate.assign(it.gate_ptr, it.gate_ptr + it.gate_len);
            b.up.assign(it.up_ptr, it.up_ptr + it.up_len);
            b.down.assign(it.down_ptr, it.down_ptr + it.down_len);
            self->loaded[key] = std::move(b);
            self->loaded_history.push_back(key);
        }

        uint64_t bytes = 0;
        for (const auto & kv : self->loaded) {
            bytes += kv.second.gate.size() + kv.second.up.size() + kv.second.down.size();
        }
        *out_total_loaded = (uint32_t) self->loaded.size();
        *out_loaded_bytes = bytes;
        return 0;
    }

    static int32_t on_eval(
            void * ud,
            uint64_t plan_epoch,
            uint32_t layer_id,
            uint32_t n_embd,
            uint16_t n_active_tokens,
            uint16_t n_pairs,
            const acrd_expert_eval_pair_t * pairs,
            const float * weights_f32,
            const float * x_f32,
            float * out_f32,
            uint32_t * out_compute_us) {
        auto * self = static_cast<mock_v4_server *>(ud);
        std::lock_guard<std::mutex> lk(self->mu);
        self->eval_calls++;
        self->last_eval_plan_epoch = plan_epoch;
        self->last_eval_active_tokens = n_active_tokens;
        self->last_eval_pairs = n_pairs;

        if (self->on_eval_hook) {
            self->on_eval_hook(*self);
        }

        if (self->fail_next_eval) {
            self->fail_next_eval = false;
            return -1;
        }
        if (n_embd != self->n_embd) {
            return -1;
        }
        std::memset(out_f32, 0, (size_t) n_active_tokens * (size_t) n_embd * sizeof(float));
        std::vector<float> tmp((size_t) n_embd, 0.0f);
        for (uint16_t p = 0; p < n_pairs; ++p) {
            if (pairs[p].active_tok_idx >= n_active_tokens) {
                return -1;
            }
            const std::pair<uint16_t, uint16_t> key { (uint16_t) layer_id, pairs[p].expert_id };
            const auto it = self->loaded.find(key);
            if (it == self->loaded.end()) {
                return -1;
            }
            const auto & b = it->second;
            const size_t expected_bytes = (size_t) self->n_embd * (size_t) self->ff_dim * sizeof(float);
            if (b.gate.size() != expected_bytes || b.up.size() != expected_bytes || b.down.size() != expected_bytes) {
                return -1;
            }
            const float * x = x_f32 + (size_t) pairs[p].active_tok_idx * (size_t) n_embd;
            ref_eval_expert_f32(
                reinterpret_cast<const float *>(b.gate.data()),
                reinterpret_cast<const float *>(b.up.data()),
                reinterpret_cast<const float *>(b.down.data()),
                (int32_t) self->n_embd,
                (int32_t) self->ff_dim,
                x,
                tmp.data());
            const float w = weights_f32[p];
            float * dst = out_f32 + (size_t) pairs[p].active_tok_idx * (size_t) n_embd;
            for (uint32_t d = 0; d < n_embd; ++d) {
                dst[d] += w * tmp[d];
            }
        }
        if (out_compute_us != nullptr) {
            *out_compute_us = 42u;
        }
        return 0;
    }
};

std::unique_ptr<accord_remote_experts> connect_with_retry(
        const llama_model & dummy_model,
        const std::vector<accord_remote_layer_tensors> & layers,
        std::string & err) {
    for (int attempt = 0; attempt < 40; ++attempt) {
        err.clear();
        auto cli = accord_remote_experts::create_from_env(dummy_model, layers, err);
        if (cli) {
            return cli;
        }
        if (err.find("connect") == std::string::npos && err.find("refused") == std::string::npos) {
            return nullptr;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return nullptr;
}

void test_sha256_vectors() {
    uint8_t digest[32] = {};

    // 1. Empty string
    accord_remote_sha256_for_test(nullptr, 0, digest);
    TEST_CHECK(hex_encode(digest, 32) ==
               "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    // 2. "abc"
    const char * s1 = "abc";
    accord_remote_sha256_for_test(reinterpret_cast<const uint8_t *>(s1), 3, digest);
    TEST_CHECK(hex_encode(digest, 32) ==
               "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // 3. 56-byte NIST FIPS 180-4 two-block boundary vector
    const char * s2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    accord_remote_sha256_for_test(reinterpret_cast<const uint8_t *>(s2), std::strlen(s2), digest);
    TEST_CHECK(hex_encode(digest, 32) ==
               "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    // 4. 1,000,000 repetitions of 'a'
    std::vector<uint8_t> million_a(1000000u, (uint8_t) 'a');
    accord_remote_sha256_for_test(million_a.data(), million_a.size(), digest);
    TEST_CHECK(hex_encode(digest, 32) ==
               "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    std::printf("[PASS] FIPS 180-4 SHA-256 vectors\n");
}

void test_unset_env_returns_nullptr(const llama_model & dummy_model) {
    clear_all_remote_env();
    std::string err = "stale";
    auto cli = accord_remote_experts::create_from_env(dummy_model, {}, err);
    TEST_CHECK(cli == nullptr);
    TEST_CHECK(err.empty());

    set_env_var("ACCORD_REMOTE_EXPERTS", "   ");
    err = "stale";
    cli = accord_remote_experts::create_from_env(dummy_model, {}, err);
    TEST_CHECK(cli == nullptr);
    TEST_CHECK(err.empty());

    clear_all_remote_env();
    std::printf("[PASS] unset/empty env -> nullptr (0 overhead, 0 error)\n");
}

void test_endpoint_csv_and_secret_file_parsing_and_zeroize() {
    // 1. CSV endpoint parsing
    {
        std::string addr;
        size_t count = 0;
        std::string err;

        TEST_CHECK(accord_remote_parse_first_endpoint_for_test("127.0.0.1:30560", addr, count, err));
        TEST_CHECK(addr == "127.0.0.1:30560" && count == 1 && err.empty());

        TEST_CHECK(accord_remote_parse_first_endpoint_for_test(
            "  127.0.0.1:30560 , 192.0.2.2:30561 , 198.51.100.3:30562  ", addr, count, err));
        TEST_CHECK(addr == "127.0.0.1:30560" && count == 3 && err.empty());

        TEST_CHECK(accord_remote_parse_first_endpoint_for_test("127.0.0.1:30560,", addr, count, err));
        TEST_CHECK(addr == "127.0.0.1:30560" && count == 1 && err.empty());

        TEST_CHECK(!accord_remote_parse_first_endpoint_for_test(",127.0.0.1:30560", addr, count, err));
        TEST_CHECK(!err.empty());

        TEST_CHECK(!accord_remote_parse_first_endpoint_for_test(" , ", addr, count, err));
        TEST_CHECK(!err.empty());
    }

    // 2. 1-line and multi-line secret file parsing (LF & CRLF)
    uint8_t k0[32], k1[32], k2[32];
    for (uint8_t i = 0; i < 32; ++i) {
        k0[i] = static_cast<uint8_t>(0x10u + i);
        k1[i] = static_cast<uint8_t>(0x50u + i);
        k2[i] = static_cast<uint8_t>(0x90u + i);
    }
    const std::string h0 = hex_encode(k0, 32);
    const std::string h1 = hex_encode(k1, 32);
    const std::string h2 = hex_encode(k2, 32);

    {
        uint8_t out[32] = {};
        std::string err;

        // 1-line with LF
        temp_secret_file f_single_lf(h0 + "\n");
        TEST_CHECK(accord_remote_read_secret_file_line_for_test(f_single_lf.path.c_str(), 0, out, err));
        TEST_CHECK(std::memcmp(out, k0, 32) == 0 && err.empty());
        TEST_CHECK(!accord_remote_read_secret_file_line_for_test(f_single_lf.path.c_str(), 1, out, err));
        TEST_CHECK(!err.empty());

        // 1-line without trailing newline
        temp_secret_file f_single_bare(h0);
        std::memset(out, 0, sizeof(out));
        TEST_CHECK(accord_remote_read_secret_file_line_for_test(f_single_bare.path.c_str(), 0, out, err));
        TEST_CHECK(std::memcmp(out, k0, 32) == 0);

        // 1-line with CRLF
        temp_secret_file f_single_crlf(h0 + "\r\n");
        std::memset(out, 0, sizeof(out));
        TEST_CHECK(accord_remote_read_secret_file_line_for_test(f_single_crlf.path.c_str(), 0, out, err));
        TEST_CHECK(std::memcmp(out, k0, 32) == 0);

        // Multi-line (mixed CRLF / LF, no final newline on line 2)
        temp_secret_file f_multi(h0 + "\r\n" + h1 + "\n" + h2);
        TEST_CHECK(accord_remote_read_secret_file_line_for_test(f_multi.path.c_str(), 0, out, err));
        TEST_CHECK(std::memcmp(out, k0, 32) == 0);
        TEST_CHECK(accord_remote_read_secret_file_line_for_test(f_multi.path.c_str(), 1, out, err));
        TEST_CHECK(std::memcmp(out, k1, 32) == 0);
        TEST_CHECK(accord_remote_read_secret_file_line_for_test(f_multi.path.c_str(), 2, out, err));
        TEST_CHECK(std::memcmp(out, k2, 32) == 0);
        TEST_CHECK(!accord_remote_read_secret_file_line_for_test(f_multi.path.c_str(), 3, out, err));
        TEST_CHECK(!err.empty());

        // Blank line 0 must NOT silently skip to line 1
        temp_secret_file f_blank_first("\n" + h1 + "\n");
        std::memset(out, 0xCC, sizeof(out));
        TEST_CHECK(!accord_remote_read_secret_file_line_for_test(f_blank_first.path.c_str(), 0, out, err));
        for (uint8_t b : out) {
            TEST_CHECK(b == 0u);
        }

        // Invalid hex / raw: prefix rejected and output buffer zeroed
        temp_secret_file f_raw("raw:" + h0.substr(0, 60) + "\n");
        std::memset(out, 0xAA, sizeof(out));
        TEST_CHECK(!accord_remote_read_secret_file_line_for_test(f_raw.path.c_str(), 0, out, err));
        TEST_CHECK(err.find("64 hex") != std::string::npos);
        for (uint8_t b : out) {
            TEST_CHECK(b == 0u);
        }

        // Empty file rejected
        temp_secret_file f_empty("");
        TEST_CHECK(!accord_remote_read_secret_file_line_for_test(f_empty.path.c_str(), 0, out, err));
        TEST_CHECK(!err.empty());

        // Missing file rejected
        TEST_CHECK(!accord_remote_read_secret_file_line_for_test(
            (f_empty.path + ".nonexistent").c_str(), 0, out, err));
        TEST_CHECK(!err.empty());

#if !defined(_WIN32)
        // Unix 0600 permission check
        temp_secret_file f_insecure(h0 + "\n", true);
        TEST_CHECK(!accord_remote_read_secret_file_line_for_test(f_insecure.path.c_str(), 0, out, err));
        TEST_CHECK(err.find("0600") != std::string::npos);
#endif
    }

    // 3. Zeroization helper wipes live memory completely
    {
        uint8_t sensitive[32];
        std::memset(sensitive, 0xA5, sizeof(sensitive));
        accord_remote_secure_zero_for_test(sensitive, sizeof(sensitive));
        for (uint8_t b : sensitive) {
            TEST_CHECK(b == 0u);
        }
    }

    std::printf("[PASS] CSV endpoint parsing, 1-line/multi-line secret file parsing, and zeroization\n");
}

void verify_weighted_roundtrip(
        accord_remote_experts & cli,
        mock_v4_server & srv,
        const synthetic_layer & layer,
        int32_t il,
        float tol) {
    const int32_t n_embd = layer.n_embd;
    const int32_t n_tokens = 4;
    const int32_t n_expert_used = 3;

    // Input activations cur_f32: [n_embd, n_tokens]
    std::vector<float> cur_orig((size_t) n_tokens * (size_t) n_embd);
    for (int32_t tok = 0; tok < n_tokens; ++tok) {
        for (int32_t d = 0; d < n_embd; ++d) {
            cur_orig[(size_t) tok * (size_t) n_embd + (size_t) d] =
                0.25f * (float) (tok + 1) * std::sin(0.13f * (float) (d + 1) + 0.7f * (float) tok);
        }
    }
    std::vector<float> cur_mut = cur_orig;

    // remote_ids: I32 [n_expert_used, n_tokens] -> tok * n_expert_used + slot
    // Token 1 intentionally has zero remote hits to verify active-token deduplication & zeroing.
    const std::vector<int32_t> remote_ids = {
        /* tok 0 */ -1,  7, -1,
        /* tok 1 */ -1, -1, -1,
        /* tok 2 */  9, -1,  6,
        /* tok 3 */  7,  8, -1,
    };

    // router weights: F32 [1, n_expert_used, n_tokens] -> tok * n_expert_used + slot
    const std::vector<float> weights = {
        /* tok 0 */ 0.15f, 0.60f, 0.25f,
        /* tok 1 */ 0.50f, 0.30f, 0.20f,
        /* tok 2 */ 0.45f, 0.20f, 0.35f,
        /* tok 3 */ 0.70f, 0.25f, 0.05f,
    };

    // out_f32: F32 [n_embd, n_tokens] pre-filled with non-zero sentinels to prove complete overwrite/zeroing.
    std::vector<float> out_f32((size_t) n_tokens * (size_t) n_embd, 1234.5f);

    TEST_CHECK(cli.begin_layer(il, cur_mut.data(), n_embd, n_tokens, remote_ids.data(), weights.data(), n_expert_used));

    // Poison caller's cur_mut immediately to prove synchronous row capture in begin_layer.
    std::fill(cur_mut.begin(), cur_mut.end(), std::numeric_limits<float>::quiet_NaN());

    TEST_CHECK(cli.finish_layer(il, out_f32.data(), n_embd, n_tokens));

    {
        std::lock_guard<std::mutex> lk(srv.mu);
        TEST_CHECK(srv.last_eval_active_tokens == 3);
        TEST_CHECK(srv.last_eval_pairs == 5);
    }

    std::vector<float> single_out((size_t) n_embd, 0.0f);
    std::vector<float> expected((size_t) n_embd, 0.0f);
    for (int32_t tok = 0; tok < n_tokens; ++tok) {
        std::fill(expected.begin(), expected.end(), 0.0f);
        bool any_hit = false;
        for (int32_t slot = 0; slot < n_expert_used; ++slot) {
            const size_t idx = (size_t) tok * (size_t) n_expert_used + (size_t) slot;
            const int32_t exp_id = remote_ids[idx];
            if (exp_id < 0) {
                continue;
            }
            any_hit = true;
            const size_t e_sz = (size_t) layer.n_embd * (size_t) layer.ff_dim;
            ref_eval_expert_f32(
                layer.gate_data.data() + (size_t) exp_id * e_sz,
                layer.up_data.data()   + (size_t) exp_id * e_sz,
                layer.down_data.data() + (size_t) exp_id * e_sz,
                layer.n_embd,
                layer.ff_dim,
                cur_orig.data() + (size_t) tok * (size_t) n_embd,
                single_out.data());
            const float w = weights[idx];
            for (int32_t d = 0; d < n_embd; ++d) {
                expected[(size_t) d] += w * single_out[(size_t) d];
            }
        }
        const float * actual_row = out_f32.data() + (size_t) tok * (size_t) n_embd;
        if (!any_hit) {
            for (int32_t d = 0; d < n_embd; ++d) {
                TEST_CHECK(actual_row[d] == 0.0f);
            }
        } else {
            for (int32_t d = 0; d < n_embd; ++d) {
                const float diff = std::fabs(actual_row[d] - expected[(size_t) d]);
                if (diff > tol) {
                    std::fprintf(stderr,
                        "weighted mismatch il=%d tok=%d d=%d actual=%f expected=%f diff=%f tol=%f\n",
                        il, tok, d, actual_row[d], expected[(size_t) d], diff, tol);
                    TEST_CHECK(false);
                }
            }
        }
    }
}

void test_loopback_integration(const llama_model & dummy_model) {
    TEST_CHECK(acrd_cabi_version() == ACRD_CABI_VERSION);

    constexpr int32_t kEmbd    = 64;
    constexpr int32_t kFf      = 32;
    constexpr int32_t kExperts = 10;

    synthetic_layer layer1;
    synthetic_layer layer2_unsupported;
    synthetic_layer layer3;
    layer1.init(1, kEmbd, kFf, kExperts, GGML_TYPE_F32);
    layer2_unsupported.init(2, kEmbd, kFf, kExperts, GGML_TYPE_F16);
    layer3.init(3, kEmbd, kFf, kExperts, GGML_TYPE_F32);

    std::vector<accord_remote_layer_tensors> layers = {
        // Layer 0: null gate_exps (dense / merged) -> skipped cleanly
        accord_remote_layer_tensors { 0, nullptr, &layer1.up_t, &layer1.down_t },
        layer1.view(),
        // Layer 2: GGML_TYPE_F16 not in server's format_ids (F32-only) -> skipped cleanly
        layer2_unsupported.view(),
        layer3.view(),
    };

    const uint16_t port = pick_ephemeral_port();
    const std::string listen_addr = "127.0.0.1:" + std::to_string(port);
    uint8_t secret_bytes[32];
    for (uint8_t i = 0; i < 32; ++i) {
        secret_bytes[i] = (uint8_t) (0xA0u + i);
    }
    const std::string secret_hex = hex_encode(secret_bytes, sizeof(secret_bytes));

    mock_v4_server srv;
    std::atomic<uint8_t> stop_flag { 0 };

    std::thread srv_thread([&]() {
        acrd_server_config_t srv_cfg = {};
        acrd_server_config_stamp_abi(&srv_cfg);
        srv_cfg.listen_addr     = listen_addr.c_str();
        srv_cfg.peer_id         = "accord-expert-worker";
        srv_cfg.secret          = secret_bytes;
        srv_cfg.secret_len      = sizeof(secret_bytes);
        srv_cfg.io_timeout_secs = 15;

        acrd_expert_server_callbacks_t cbs = {};
        acrd_expert_server_callbacks_stamp_abi(&cbs);
        cbs.user_data = &srv;
        cbs.on_hello  = mock_v4_server::on_hello;
        cbs.on_assign = mock_v4_server::on_assign;
        cbs.on_load   = mock_v4_server::on_load;
        cbs.on_eval   = mock_v4_server::on_eval;

        const int32_t rc = acrd_serve_expert_tcp(
            &srv_cfg, &cbs, reinterpret_cast<const volatile uint8_t *>(&stop_flag));
        TEST_CHECK(rc == 0);
    });

    auto stop_server = [&]() {
        stop_flag.store(1, std::memory_order_release);
        if (srv_thread.joinable()) {
            srv_thread.join();
        }
    };

    // --- 0. Verify non-hex secret prefix is strictly rejected ---
    {
        clear_all_remote_env();
        set_env_var("ACCORD_REMOTE_EXPERTS", listen_addr.c_str());
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET", "not-a-64-hex-secret");
        std::string bad_err;
        auto bad_cli = accord_remote_experts::create_from_env(dummy_model, layers, bad_err);
        TEST_CHECK(bad_cli == nullptr);
        TEST_CHECK(bad_err.find("64 hex") != std::string::npos);
        std::printf("[PASS] non-64-hex secret strictly rejected\n");
    }

    // --- 1. Initial connect (F32, FRAC=0.4 -> 4 tail experts x 2 supported layers = 8) ---
    clear_all_remote_env();
    set_env_var("ACCORD_REMOTE_EXPERTS", listen_addr.c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_SECRET", secret_hex.c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
    set_env_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "10");

    std::string err;
    std::array<uint8_t, 32> hash_v1 = {};
    {
        auto cli = connect_with_retry(dummy_model, layers, err);
        if (!cli) {
            std::fprintf(stderr, "initial connect failed: %s\n", err.c_str());
        }
        TEST_CHECK(cli != nullptr);
        TEST_CHECK(err.empty());

        for (int32_t e = 0; e < kExperts; ++e) {
            TEST_CHECK(!cli->holds(0, e));
            TEST_CHECK(!cli->holds(2, e));
            TEST_CHECK(cli->holds(1, e) == (e >= 6));
            TEST_CHECK(cli->holds(3, e) == (e >= 6));
        }
        TEST_CHECK(!cli->holds(-1, 0));
        TEST_CHECK(!cli->holds(1, -1));
        TEST_CHECK(!cli->holds(1, kExperts));
        TEST_CHECK(!cli->holds(99, 0));

        {
            std::lock_guard<std::mutex> lk(srv.mu);
            TEST_CHECK(srv.last_already_loaded == 0);
            TEST_CHECK(srv.load_items_total == 8);
            hash_v1 = srv.last_model_hash;
            bool nonzero = false;
            for (uint8_t b : hash_v1) {
                if (b != 0) nonzero = true;
            }
            TEST_CHECK(nonzero);
        }

        // --- 2. 0-RTT skip when remote_ids has all -1 (finish_layer zeroes out_f32 cleanly) ---
        const std::vector<int32_t> all_neg(4 * 3, -1);
        const std::vector<float> dummy_w(4 * 3, 0.33f);
        std::vector<float> cur(4 * kEmbd, 1.0f);
        std::vector<float> dst(4 * kEmbd, 777.0f);
        const uint64_t evals_before = srv.eval_calls;
        TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, 4, all_neg.data(), dummy_w.data(), 3));
        TEST_CHECK(cli->finish_layer(1, dst.data(), kEmbd, 4));
        TEST_CHECK(srv.eval_calls == evals_before);
        TEST_CHECK(cli->stats().layers_skipped == 1);
        TEST_CHECK(cli->stats().layers_dispatched == 0);
        for (float v : dst) {
            TEST_CHECK(v == 0.0f);
        }

        // --- 3. Exact F32 weighted-reduce layout [n_embd, n_tokens] ---
        verify_weighted_roundtrip(*cli, srv, layer1, 1, 1e-5f);
        TEST_CHECK(cli->stats().layers_dispatched == 1);
        TEST_CHECK(cli->stats().total_pairs == 5);
        TEST_CHECK(cli->stats().remote_compute_us >= 42);

        // --- 4. drain_inflight() keeps connection healthy ---
        const std::vector<int32_t> one_hit = { 7, -1, -1 };
        const std::vector<float> one_w = { 0.8f, 0.1f, 0.1f };
        TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, 1, one_hit.data(), one_w.data(), 3));
        cli->drain_inflight();
        verify_weighted_roundtrip(*cli, srv, layer3, 3, 1e-5f);
        cli->log_stats("f32_test");
    }
    std::printf("[PASS] initial assign/load, unsupported layer skip, 0-RTT skip, F32 weighted-reduce, drain_inflight\n");

    // --- 5. KEEP_EXISTING 0-byte reconnect (same model, same FRAC=0.4) ---
    {
        const uint64_t loads_before = srv.load_calls;
        const uint64_t items_before = srv.load_items_total;
        auto cli = accord_remote_experts::create_from_env(dummy_model, layers, err);
        TEST_CHECK(cli != nullptr);
        {
            std::lock_guard<std::mutex> lk(srv.mu);
            TEST_CHECK(srv.last_already_loaded == 8);
            TEST_CHECK(srv.load_calls == loads_before);
            TEST_CHECK(srv.load_items_total == items_before);
            TEST_CHECK(srv.last_model_hash == hash_v1);
        }
    }
    std::printf("[PASS] KEEP_EXISTING 0-byte reconnect (0 ExpertLoad RPCs)\n");

    // --- 6. KEEP_EXISTING partial delta sync (FRAC 0.4 -> 0.6: 8 reused + 4 streamed) ---
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.6");
    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "q8_0");
    {
        const uint64_t items_before = srv.load_items_total;
        auto cli = accord_remote_experts::create_from_env(dummy_model, layers, err);
        TEST_CHECK(cli != nullptr);
        {
            std::lock_guard<std::mutex> lk(srv.mu);
            TEST_CHECK(srv.last_already_loaded == 8);
            TEST_CHECK(srv.load_items_total == items_before + 4);
            TEST_CHECK(srv.last_model_hash == hash_v1);
        }
        TEST_CHECK(cli->holds(1, 4) && cli->holds(1, 5) && !cli->holds(1, 3));
        TEST_CHECK(cli->holds(3, 4) && cli->holds(3, 5) && !cli->holds(3, 3));

        // --- 7. Q8_0 wire quant weighted-reduce accuracy ---
        verify_weighted_roundtrip(*cli, srv, layer3, 3, 5e-2f);
        cli->log_stats("q8_0_test");
    }
    std::printf("[PASS] KEEP_EXISTING partial delta sync + Q8_0 weighted-reduce\n");

    // --- 8. Different model_hash forces full reload ---
    layer1.gate_data[0] += 0.5f;
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
    {
        const uint64_t items_before = srv.load_items_total;
        auto cli = accord_remote_experts::create_from_env(dummy_model, layers, err);
        TEST_CHECK(cli != nullptr);
        {
            std::lock_guard<std::mutex> lk(srv.mu);
            TEST_CHECK(srv.last_model_hash != hash_v1);
            TEST_CHECK(srv.last_already_loaded == 0);
            TEST_CHECK(srv.load_items_total == items_before + 8);
        }
    }
    std::printf("[PASS] different model_hash invalidates KEEP_EXISTING and triggers full reload\n");

    // --- 9. Tight worker max_ram_bytes caps assigned experts evenly across layers ---
    {
        const uint64_t per_expert_bytes = 3ull * (uint64_t) kEmbd * (uint64_t) kFf * sizeof(float);
        {
            std::lock_guard<std::mutex> lk(srv.mu);
            srv.max_ram_bytes = 3ull * per_expert_bytes; // Fits 3 experts total across 2 layers (2 + 1)
        }
        set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "1.0");
        auto cli = accord_remote_experts::create_from_env(dummy_model, layers, err);
        TEST_CHECK(cli != nullptr);
        int held_l1 = 0;
        int held_l3 = 0;
        for (int32_t e = 0; e < kExperts; ++e) {
            if (cli->holds(1, e)) held_l1++;
            if (cli->holds(3, e)) held_l3++;
        }
        TEST_CHECK(held_l1 == 2 && held_l3 == 1);
        TEST_CHECK(cli->holds(1, 9) && cli->holds(1, 8) && cli->holds(3, 9));
    }
    std::printf("[PASS] worker max_ram_bytes budget capping balances tail experts across layers\n");

    // --- 10. ACCORD_REMOTE_EXPERTS_MAX_GIB caps below worker max_ram_bytes ---
    {
        const uint64_t per_expert_bytes = 3ull * (uint64_t) kEmbd * (uint64_t) kFf * sizeof(float);
        {
            std::lock_guard<std::mutex> lk(srv.mu);
            srv.max_ram_bytes = 64ull * 1024ull * 1024ull;
        }
        // 2.5 experts worth of GiB -> fits exactly 2 experts (1 per supported layer).
        const double cap_gib = (2.5 * (double) per_expert_bytes) / (1024.0 * 1024.0 * 1024.0);
        char cap_str[64] = {};
        std::snprintf(cap_str, sizeof(cap_str), "%.12f", cap_gib);
        set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "1.0");
        set_env_var("ACCORD_REMOTE_EXPERTS_MAX_GIB", cap_str);
        auto cli = accord_remote_experts::create_from_env(dummy_model, layers, err);
        TEST_CHECK(cli != nullptr);
        int held_l1 = 0;
        int held_l3 = 0;
        for (int32_t e = 0; e < kExperts; ++e) {
            if (cli->holds(1, e)) held_l1++;
            if (cli->holds(3, e)) held_l3++;
        }
        TEST_CHECK(held_l1 == 1 && held_l3 == 1);
        TEST_CHECK(cli->holds(1, 9) && cli->holds(3, 9));
    }
    std::printf("[PASS] ACCORD_REMOTE_EXPERTS_MAX_GIB budget cap\n");

    // --- 11. 1-line & multi-line ACCORD_REMOTE_EXPERTS_SECRET_FILE + CSV endpoint + ACCORD_EDGE_SECRET_FILE isolation ---
    {
        uint8_t other_key[32];
        uint8_t edge_key[32];
        for (uint8_t i = 0; i < 32; ++i) {
            other_key[i] = static_cast<uint8_t>(0x30u + i);
            edge_key[i]  = static_cast<uint8_t>(0x70u + i);
        }
        const std::string other_hex = hex_encode(other_key, 32);
        const std::string edge_hex  = hex_encode(edge_key, 32);

        temp_secret_file one_line_file(secret_hex + "\n");
        temp_secret_file multi_line_file(secret_hex + "\r\n" + other_hex + "\n");
        temp_secret_file bad_line0_file("not-valid-hex\n" + secret_hex + "\n");
        temp_secret_file edge_secret_file(edge_hex + "\n");

        // 11a. 1-line secret file (existing usage compatibility) + unrelated ACCORD_EDGE_SECRET_FILE
        clear_all_remote_env();
        set_env_var("ACCORD_REMOTE_EXPERTS", listen_addr.c_str());
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", one_line_file.path.c_str());
        set_env_var("ACCORD_EDGE_SECRET_FILE", edge_secret_file.path.c_str());
        set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
        set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
        {
            std::string f_err;
            auto cli = accord_remote_experts::create_from_env(dummy_model, layers, f_err);
            TEST_CHECK(cli != nullptr);
            TEST_CHECK(f_err.empty());
            verify_weighted_roundtrip(*cli, srv, layer3, 3, 1e-5f);
        }

        // 11b. Multi-line secret file (line 0) + CSV ACCORD_REMOTE_EXPERTS + unrelated ACCORD_EDGE_SECRET_FILE
        clear_all_remote_env();
        const std::string csv_addrs = "  " + listen_addr + " , 192.0.2.2:30561 ";
        set_env_var("ACCORD_REMOTE_EXPERTS", csv_addrs.c_str());
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", multi_line_file.path.c_str());
        set_env_var("ACCORD_EDGE_SECRET_FILE", edge_secret_file.path.c_str());
        set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
        set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
        {
            std::string f_err;
            auto cli = accord_remote_experts::create_from_env(dummy_model, layers, f_err);
            TEST_CHECK(cli != nullptr);
            TEST_CHECK(f_err.empty());
            verify_weighted_roundtrip(*cli, srv, layer3, 3, 1e-5f);
        }

        // 11c. Invalid line 0 in multi-line secret file rejected cleanly
        clear_all_remote_env();
        set_env_var("ACCORD_REMOTE_EXPERTS", csv_addrs.c_str());
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", bad_line0_file.path.c_str());
        {
            std::string f_err;
            auto cli = accord_remote_experts::create_from_env(dummy_model, layers, f_err);
            TEST_CHECK(cli == nullptr);
            TEST_CHECK(f_err.find("64 hex") != std::string::npos);
        }

        // 11d. Empty first CSV endpoint rejected cleanly
        clear_all_remote_env();
        const std::string bad_csv = "," + listen_addr;
        set_env_var("ACCORD_REMOTE_EXPERTS", bad_csv.c_str());
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", multi_line_file.path.c_str());
        {
            std::string f_err;
            auto cli = accord_remote_experts::create_from_env(dummy_model, layers, f_err);
            TEST_CHECK(cli == nullptr);
            TEST_CHECK(!f_err.empty());
        }
    }
    std::printf("[PASS] 1-line & multi-line ACCORD_REMOTE_EXPERTS_SECRET_FILE + CSV endpoints + ACCORD_EDGE_SECRET_FILE isolation\n");

    // --- 12. Sticky error propagation on validation, wire-limit overflow, and server RPC failure ---
    clear_all_remote_env();
    set_env_var("ACCORD_REMOTE_EXPERTS", listen_addr.c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_SECRET", secret_hex.c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
    set_env_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "10");
    {
        std::string e_err;
        auto cli = accord_remote_experts::create_from_env(dummy_model, layers, e_err);
        TEST_CHECK(cli != nullptr);
        TEST_CHECK(!cli->has_error());
        TEST_CHECK(!cli->take_error());

        // 12a. Non-finite router weight fails begin_layer and sets sticky error.
        const std::vector<float> cur1((size_t) kEmbd, 1.0f);
        const std::vector<int32_t> hit1 = { 7, -1, -1 };
        const std::vector<float> nan_w = { std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f };
        TEST_CHECK(!cli->begin_layer(1, cur1.data(), kEmbd, 1, hit1.data(), nan_w.data(), 3));
        TEST_CHECK(cli->has_error());
        TEST_CHECK(cli->take_error());
        TEST_CHECK(!cli->has_error());
        TEST_CHECK(!cli->take_error());

        // 12b. Active token count exceeding server max_batch_tokens (32) is transparently chunked
        // into sequential eval_begin/eval_finish RPCs with exact numeric parity and 0 sticky error.
        {
            constexpr int32_t kTotalTokens = 75; // 65 active tokens (10 skipped) -> 3 chunks (32 + 32 + 1)
            constexpr int32_t kUsed = 3;
            std::vector<float> cur_orig((size_t) kTotalTokens * (size_t) kEmbd);
            std::vector<int32_t> ids_over((size_t) kTotalTokens * (size_t) kUsed, -1);
            std::vector<float> w_over((size_t) kTotalTokens * (size_t) kUsed, 0.0f);
            int32_t expected_active = 0;
            uint64_t expected_pairs = 0;
            for (int32_t tok = 0; tok < kTotalTokens; ++tok) {
                for (int32_t d = 0; d < kEmbd; ++d) {
                    cur_orig[(size_t) tok * (size_t) kEmbd + (size_t) d] =
                        0.15f * std::sin(0.11f * (float) (d + 1) + 0.37f * (float) tok);
                }
                if (tok % 8 == 0) {
                    continue; // 10 inactive tokens (0, 8, 16, ..., 72) -> 65 active
                }
                expected_active++;
                const size_t base = (size_t) tok * (size_t) kUsed;
                ids_over[base + 0] = 6 + (tok % 4);
                w_over[base + 0]   = 0.6f;
                expected_pairs++;
                if (tok % 3 == 0) {
                    ids_over[base + 2] = 6 + ((tok + 2) % 4);
                    w_over[base + 2]   = 0.4f;
                    expected_pairs++;
                }
            }
            TEST_CHECK(expected_active == 65);
            std::vector<float> cur_mut = cur_orig;
            std::vector<float> out_over((size_t) kTotalTokens * (size_t) kEmbd, -999.0f);

            const uint64_t evals_before = srv.eval_calls;
            const auto stats_before = cli->stats();
            TEST_CHECK(cli->begin_layer(1, cur_mut.data(), kEmbd, kTotalTokens, ids_over.data(), w_over.data(), kUsed));
            // Poison caller buffer immediately to confirm all chunks use captured activations.
            std::fill(cur_mut.begin(), cur_mut.end(), std::numeric_limits<float>::quiet_NaN());
            TEST_CHECK(cli->finish_layer(1, out_over.data(), kEmbd, kTotalTokens));
            TEST_CHECK(!cli->has_error());

            {
                std::lock_guard<std::mutex> lk(srv.mu);
                TEST_CHECK(srv.eval_calls == evals_before + 3u); // 32 + 32 + 1
                TEST_CHECK(srv.last_eval_active_tokens == 1u);
            }
            const auto stats_after = cli->stats();
            TEST_CHECK(stats_after.layers_dispatched == stats_before.layers_dispatched + 1u);
            TEST_CHECK(stats_after.total_pairs == stats_before.total_pairs + expected_pairs);

            std::vector<float> single_out((size_t) kEmbd, 0.0f);
            std::vector<float> expected_row((size_t) kEmbd, 0.0f);
            const size_t e_sz = (size_t) layer1.n_embd * (size_t) layer1.ff_dim;
            for (int32_t tok = 0; tok < kTotalTokens; ++tok) {
                std::fill(expected_row.begin(), expected_row.end(), 0.0f);
                bool any_hit = false;
                for (int32_t s = 0; s < kUsed; ++s) {
                    const size_t idx = (size_t) tok * (size_t) kUsed + (size_t) s;
                    const int32_t eid = ids_over[idx];
                    if (eid < 0) continue;
                    any_hit = true;
                    ref_eval_expert_f32(
                        layer1.gate_data.data() + (size_t) eid * e_sz,
                        layer1.up_data.data()   + (size_t) eid * e_sz,
                        layer1.down_data.data() + (size_t) eid * e_sz,
                        kEmbd, kFf,
                        cur_orig.data() + (size_t) tok * (size_t) kEmbd,
                        single_out.data());
                    const float w = w_over[idx];
                    for (int32_t d = 0; d < kEmbd; ++d) {
                        expected_row[(size_t) d] += w * single_out[(size_t) d];
                    }
                }
                const float * actual_row = out_over.data() + (size_t) tok * (size_t) kEmbd;
                if (!any_hit) {
                    for (int32_t d = 0; d < kEmbd; ++d) {
                        TEST_CHECK(actual_row[d] == 0.0f);
                    }
                } else {
                    for (int32_t d = 0; d < kEmbd; ++d) {
                        TEST_CHECK(std::fabs(actual_row[d] - expected_row[(size_t) d]) <= 1e-5f);
                    }
                }
            }

            // drain_inflight after a chunked begin_layer discards pending chunks cleanly.
            TEST_CHECK(cli->begin_layer(1, cur_orig.data(), kEmbd, kTotalTokens, ids_over.data(), w_over.data(), kUsed));
            cli->drain_inflight();
            TEST_CHECK(!cli->has_error());
        }

        // 12c. Server-side eval failure causes finish_layer to fail, zero-fill dst, and set sticky error.
        {
            std::lock_guard<std::mutex> lk(srv.mu);
            srv.fail_next_eval = true;
        }
        const std::vector<float> good_w = { 0.8f, 0.1f, 0.1f };
        TEST_CHECK(cli->begin_layer(1, cur1.data(), kEmbd, 1, hit1.data(), good_w.data(), 3));
        std::vector<float> out1((size_t) kEmbd, 999.0f);
        TEST_CHECK(!cli->finish_layer(1, out1.data(), kEmbd, 1));
        for (float v : out1) {
            TEST_CHECK(v == 0.0f);
        }
        TEST_CHECK(cli->has_error());
        TEST_CHECK(cli->take_error());
        TEST_CHECK(!cli->has_error());
        {
            std::lock_guard<std::mutex> lk(srv.mu);
            srv.fail_next_eval = false;
        }
    }
    std::printf("[PASS] sticky error propagation on non-finite weight, chunked eval, and RPC failure\n");

    clear_all_remote_env();
    stop_server();
}

// ---------------------------------------------------------------------------
// In-process fault-injecting TCP proxy and reconnect / resync tests
// ---------------------------------------------------------------------------

#if defined(_WIN32)
using proxy_sock_t = SOCKET;
constexpr proxy_sock_t kInvalidProxySock = INVALID_SOCKET;
constexpr int kSockShutBoth = SD_BOTH;
inline void proxy_close_sock(proxy_sock_t s) { closesocket(s); }
#else
using proxy_sock_t = int;
constexpr proxy_sock_t kInvalidProxySock = -1;
constexpr int kSockShutBoth = SHUT_RDWR;
inline void proxy_close_sock(proxy_sock_t s) { close(s); }
#endif

enum class drop_mode : int {
    none = 0,
    fin  = 1,
    rst  = 2,
};

void proxy_set_rst_linger(proxy_sock_t s) {
    linger lg = {};
    lg.l_onoff = 1;
    lg.l_linger = 0;
    (void) setsockopt(s, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char *>(&lg), sizeof(lg));
}

int proxy_recv_some(proxy_sock_t s, char * buf, size_t len) {
#if defined(_WIN32)
    return ::recv(s, buf, static_cast<int>(len), 0);
#else
    return static_cast<int>(::recv(s, buf, len, 0));
#endif
}

bool proxy_send_all(proxy_sock_t s, const char * buf, int len) {
    int sent = 0;
#if defined(MSG_NOSIGNAL)
    constexpr int kFlags = MSG_NOSIGNAL;
#else
    constexpr int kFlags = 0;
#endif
    while (sent < len) {
#if defined(_WIN32)
        const int n = ::send(s, buf + sent, len - sent, kFlags);
#else
        const int n = static_cast<int>(::send(s, buf + sent, static_cast<size_t>(len - sent), kFlags));
#endif
        if (n <= 0) {
            return false;
        }
        sent += n;
    }
    return true;
}

class fault_injecting_proxy {
public:
    std::atomic<bool> drop_every_conn { false };
    std::atomic<int>  reject_next_accepts { 0 };
    std::atomic<int>  drop_next_s2c { 0 };
    std::atomic<int>  drop_next_c2s { 0 };
    std::atomic<uint64_t> accepted_conns { 0 };

    explicit fault_injecting_proxy(uint16_t upstream_port) : upstream_port_(upstream_port) {
#if defined(_WIN32)
        WSADATA wsa = {};
        TEST_CHECK(WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
#endif
        listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
        TEST_CHECK(listen_fd_ != kInvalidProxySock);
        sockaddr_in addr = {};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        TEST_CHECK(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
        TEST_CHECK(bind(listen_fd_, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) == 0);
        socklen_t len = sizeof(addr);
        TEST_CHECK(getsockname(listen_fd_, reinterpret_cast<sockaddr *>(&addr), &len) == 0);
        listen_port_ = ntohs(addr.sin_port);
        TEST_CHECK(listen(listen_fd_, 16) == 0);
        accept_thread_ = std::thread([this]() { accept_loop(); });
    }

    ~fault_injecting_proxy() {
        stop();
    }

    fault_injecting_proxy(const fault_injecting_proxy &) = delete;
    fault_injecting_proxy & operator=(const fault_injecting_proxy &) = delete;

    std::string addr() const {
        return "127.0.0.1:" + std::to_string(listen_port_);
    }

    void arm_drop_s2c(drop_mode mode) {
        drop_next_s2c.store(static_cast<int>(mode), std::memory_order_release);
    }

    void arm_drop_c2s(drop_mode mode) {
        drop_next_c2s.store(static_cast<int>(mode), std::memory_order_release);
    }

    void stop() {
        if (stop_flag_.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (listen_fd_ != kInvalidProxySock) {
                proxy_close_sock(listen_fd_);
                listen_fd_ = kInvalidProxySock;
            }
            for (const auto & c : conns_) {
                c->close_pair(drop_mode::fin);
            }
        }
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
        for (auto & t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
        conns_.clear();
    }

private:
    struct proxy_conn {
        std::mutex mu;
        proxy_sock_t client_fd = kInvalidProxySock;
        proxy_sock_t up_fd     = kInvalidProxySock;
        bool closed = false;

        void close_pair(drop_mode mode) {
            std::lock_guard<std::mutex> lk(mu);
            if (closed) {
                return;
            }
            closed = true;
            auto tear = [mode](proxy_sock_t & s) {
                if (s == kInvalidProxySock) {
                    return;
                }
                if (mode == drop_mode::rst) {
                    proxy_set_rst_linger(s);
                } else {
                    (void) shutdown(s, kSockShutBoth);
                }
                proxy_close_sock(s);
                s = kInvalidProxySock;
            };
            tear(client_fd);
            tear(up_fd);
        }
    };

    void accept_loop() {
        while (!stop_flag_.load(std::memory_order_acquire)) {
            proxy_sock_t lfd = kInvalidProxySock;
            {
                std::lock_guard<std::mutex> lk(mu_);
                lfd = listen_fd_;
            }
            if (lfd == kInvalidProxySock) {
                break;
            }
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(lfd, &rfds);
            timeval tv = {};
            tv.tv_sec = 0;
            tv.tv_usec = 20000;
#if defined(_WIN32)
            const int nfds = 0;
#else
            const int nfds = lfd + 1;
#endif
            const int ready = select(nfds, &rfds, nullptr, nullptr, &tv);
            if (ready <= 0) {
                continue;
            }
            proxy_sock_t cfd = accept(lfd, nullptr, nullptr);
            if (cfd == kInvalidProxySock) {
                continue;
            }
            accepted_conns.fetch_add(1, std::memory_order_relaxed);

            int rej = reject_next_accepts.load(std::memory_order_acquire);
            bool do_reject = drop_every_conn.load(std::memory_order_acquire);
            while (!do_reject && rej > 0) {
                if (reject_next_accepts.compare_exchange_weak(rej, rej - 1, std::memory_order_acq_rel)) {
                    do_reject = true;
                }
            }
            if (do_reject) {
                proxy_set_rst_linger(cfd);
                proxy_close_sock(cfd);
                continue;
            }

            proxy_sock_t ufd = socket(AF_INET, SOCK_STREAM, 0);
            if (ufd == kInvalidProxySock) {
                proxy_close_sock(cfd);
                continue;
            }
            sockaddr_in up_addr = {};
            up_addr.sin_family = AF_INET;
            up_addr.sin_port = htons(upstream_port_);
            (void) inet_pton(AF_INET, "127.0.0.1", &up_addr.sin_addr);
            if (connect(ufd, reinterpret_cast<const sockaddr *>(&up_addr), sizeof(up_addr)) != 0) {
                proxy_close_sock(ufd);
                proxy_close_sock(cfd);
                continue;
            }

            auto conn = std::make_shared<proxy_conn>();
            conn->client_fd = cfd;
            conn->up_fd = ufd;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_flag_.load(std::memory_order_acquire)) {
                    conn->close_pair(drop_mode::fin);
                    break;
                }
                conns_.push_back(conn);
                workers_.emplace_back([this, conn, cfd, ufd]() {
                    pump(conn, cfd, ufd, drop_next_c2s);
                });
                workers_.emplace_back([this, conn, cfd, ufd]() {
                    pump(conn, ufd, cfd, drop_next_s2c);
                });
            }
        }
    }

    void pump(const std::shared_ptr<proxy_conn> & conn, proxy_sock_t src, proxy_sock_t dst, std::atomic<int> & trigger) {
        char buf[16384];
        while (!stop_flag_.load(std::memory_order_acquire)) {
            const int n = proxy_recv_some(src, buf, sizeof(buf));
            if (n <= 0) {
                conn->close_pair(drop_mode::fin);
                return;
            }
            const int armed = trigger.exchange(0, std::memory_order_acq_rel);
            if (armed != 0) {
                conn->close_pair(static_cast<drop_mode>(armed));
                return;
            }
            if (!proxy_send_all(dst, buf, n)) {
                conn->close_pair(drop_mode::fin);
                return;
            }
        }
        conn->close_pair(drop_mode::fin);
    }

    uint16_t upstream_port_ = 0;
    uint16_t listen_port_ = 0;
    proxy_sock_t listen_fd_ = kInvalidProxySock;
    std::atomic<bool> stop_flag_ { false };
    std::mutex mu_;
    std::thread accept_thread_;
    std::vector<std::shared_ptr<proxy_conn>> conns_;
    std::vector<std::thread> workers_;
};

struct scoped_mock_server {
    mock_v4_server srv;
    std::atomic<uint8_t> stop_flag { 0 };
    std::atomic<bool> ready { false };
    uint16_t port = 0;
    std::array<uint8_t, 32> secret_bytes = {};
    std::string secret_hex;
    std::thread th;

    static void on_listening_cb(void * ctx, uint16_t /*bound_port*/) {
        static_cast<std::atomic<bool> *>(ctx)->store(true, std::memory_order_release);
    }

    scoped_mock_server() {
        port = pick_ephemeral_port();
        for (uint8_t i = 0; i < 32; ++i) {
            secret_bytes[i] = static_cast<uint8_t>(0xB0u + i);
        }
        secret_hex = hex_encode(secret_bytes.data(), secret_bytes.size());
        const std::string listen_addr = "127.0.0.1:" + std::to_string(port);
        th = std::thread([this, listen_addr]() {
            acrd_server_config_t srv_cfg = {};
            acrd_server_config_stamp_abi(&srv_cfg);
            srv_cfg.listen_addr      = listen_addr.c_str();
            srv_cfg.peer_id          = "accord-expert-worker";
            srv_cfg.secret           = secret_bytes.data();
            srv_cfg.secret_len       = secret_bytes.size();
            srv_cfg.io_timeout_secs  = 10;
            srv_cfg.on_listening     = on_listening_cb;
            srv_cfg.on_listening_ctx = &ready;

            acrd_expert_server_callbacks_t cbs = {};
            acrd_expert_server_callbacks_stamp_abi(&cbs);
            cbs.user_data = &srv;
            cbs.on_hello  = mock_v4_server::on_hello;
            cbs.on_assign = mock_v4_server::on_assign;
            cbs.on_load   = mock_v4_server::on_load;
            cbs.on_eval   = mock_v4_server::on_eval;

            const int32_t rc = acrd_serve_expert_tcp(
                &srv_cfg, &cbs, reinterpret_cast<const volatile uint8_t *>(&stop_flag));
            TEST_CHECK(rc == 0);
        });
        for (int i = 0; i < 400 && !ready.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        TEST_CHECK(ready.load(std::memory_order_acquire));
    }

    ~scoped_mock_server() {
        stop();
    }

    void stop() {
        stop_flag.store(1, std::memory_order_release);
        if (th.joinable()) {
            th.join();
        }
    }

    scoped_mock_server(const scoped_mock_server &) = delete;
    scoped_mock_server & operator=(const scoped_mock_server &) = delete;
};

void test_reconnect_zero_missing_fast_path_decode(const llama_model & dummy_model) {
    constexpr int32_t kEmbd = 64, kFf = 32, kExperts = 10;
    synthetic_layer layer1;
    layer1.init(1, kEmbd, kFf, kExperts, GGML_TYPE_F32);
    const std::vector<accord_remote_layer_tensors> layers = { layer1.view() };

    scoped_mock_server ms;
    fault_injecting_proxy proxy(ms.port);
    temp_secret_file sec_file(ms.secret_hex + "\n");

    clear_all_remote_env();
    set_env_var("ACCORD_REMOTE_EXPERTS", proxy.addr().c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", sec_file.path.c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
    set_env_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "5");

    std::string err;
    auto cli = connect_with_retry(dummy_model, layers, err);
    TEST_CHECK(cli != nullptr);

    std::vector<float> cur(2 * kEmbd, 0.0f);
    for (size_t i = 0; i < cur.size(); ++i) {
        cur[i] = 0.2f * std::sin(0.17f * static_cast<float>(i + 1));
    }
    const std::vector<int32_t> ids = { 6, 8, -1, 7, -1, 9 };
    const std::vector<float> w = { 0.4f, 0.6f, 0.0f, 0.7f, 0.0f, 0.3f };

    std::vector<float> ref_out(2 * kEmbd, 0.0f);
    TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, 2, ids.data(), w.data(), 3));
    TEST_CHECK(cli->finish_layer(1, ref_out.data(), kEmbd, 2));

    uint64_t assigns_before = 0, loads_before = 0, epoch_before = 0, evals_before = 0;
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        assigns_before = ms.srv.assign_calls;
        loads_before   = ms.srv.load_calls;
        epoch_before   = ms.srv.last_assign_plan_epoch;
        evals_before   = ms.srv.eval_calls;
        ms.srv.on_eval_hook = [&](mock_v4_server & s) {
            if (s.eval_calls == evals_before + 1u) {
                proxy.arm_drop_s2c(drop_mode::rst);
            }
        };
    }

    std::vector<float> out(2 * kEmbd, -123.0f);
    TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, 2, ids.data(), w.data(), 3));
    TEST_CHECK(cli->finish_layer(1, out.data(), kEmbd, 2));
    TEST_CHECK(!cli->has_error());
    TEST_CHECK(std::memcmp(out.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0);

    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        TEST_CHECK(ms.srv.assign_calls == assigns_before + 1u);
        TEST_CHECK(ms.srv.last_already_loaded == 4u);
        TEST_CHECK(ms.srv.load_calls == loads_before);
        TEST_CHECK(ms.srv.last_assign_plan_epoch == epoch_before + 1u);
        TEST_CHECK(ms.srv.last_eval_plan_epoch == epoch_before + 1u);
    }
    const auto st = cli->stats();
    TEST_CHECK(st.reconnects_ok == 1u);
    TEST_CHECK(st.reconnects_failed == 0u);
    TEST_CHECK(st.layers_dispatched == 2u);

    clear_all_remote_env();
    std::printf("[PASS] reconnect_zero_missing_fast_path_decode\n");
}

void test_reconnect_partial_and_full_reload_after_worker_wipe(const llama_model & dummy_model) {
    constexpr int32_t kEmbd = 64, kFf = 32, kExperts = 10;
    synthetic_layer layer1;
    layer1.init(1, kEmbd, kFf, kExperts, GGML_TYPE_F32);
    const std::vector<accord_remote_layer_tensors> layers = { layer1.view() };

    scoped_mock_server ms;
    fault_injecting_proxy proxy(ms.port);

    clear_all_remote_env();
    set_env_var("ACCORD_REMOTE_EXPERTS", proxy.addr().c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_SECRET", ms.secret_hex.c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
    set_env_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "5");

    std::string err;
    auto cli = connect_with_retry(dummy_model, layers, err);
    TEST_CHECK(cli != nullptr);

    std::vector<float> cur(kEmbd, 0.0f);
    for (int32_t d = 0; d < kEmbd; ++d) {
        cur[(size_t) d] = 0.19f * std::cos(0.23f * static_cast<float>(d + 1));
    }
    const std::vector<int32_t> ids = { 7, 9, -1 };
    const std::vector<float> w = { 0.55f, 0.45f, 0.0f };

    std::vector<float> ref_out(kEmbd, 0.0f);
    TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, 1, ids.data(), w.data(), 3));
    TEST_CHECK(cli->finish_layer(1, ref_out.data(), kEmbd, 1));

    // Partial wipe (1 of 4 experts) + FIN drop
    uint64_t items_before = 0, evals_before = 0;
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        items_before = ms.srv.load_items_total;
        evals_before = ms.srv.eval_calls;
        ms.srv.on_eval_hook = [&](mock_v4_server & s) {
            if (s.eval_calls == evals_before + 1u) {
                s.loaded.erase({ 1, 7 });
                proxy.arm_drop_s2c(drop_mode::fin);
            }
        };
    }
    std::vector<float> out(kEmbd, 999.0f);
    TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, 1, ids.data(), w.data(), 3));
    TEST_CHECK(cli->finish_layer(1, out.data(), kEmbd, 1));
    TEST_CHECK(!cli->has_error());
    TEST_CHECK(std::memcmp(out.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0);
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        TEST_CHECK(ms.srv.last_already_loaded == 3u);
        TEST_CHECK(ms.srv.load_items_total == items_before + 1u);
        TEST_CHECK(!ms.srv.loaded_history.empty());
        TEST_CHECK(ms.srv.loaded_history.back() == (std::pair<uint16_t, uint16_t>{ 1, 7 }));
    }

    // Full wipe (all 4 experts) + RST drop
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        items_before = ms.srv.load_items_total;
        evals_before = ms.srv.eval_calls;
        ms.srv.on_eval_hook = [&](mock_v4_server & s) {
            if (s.eval_calls == evals_before + 1u) {
                s.loaded.clear();
                // Reject 1st reconnect attempt to exercise backoff + multi-attempt recovery.
                proxy.reject_next_accepts.store(1, std::memory_order_release);
                proxy.arm_drop_s2c(drop_mode::rst);
            }
        };
    }
    std::fill(out.begin(), out.end(), -555.0f);
    TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, 1, ids.data(), w.data(), 3));
    TEST_CHECK(cli->finish_layer(1, out.data(), kEmbd, 1));
    TEST_CHECK(!cli->has_error());
    TEST_CHECK(std::memcmp(out.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0);
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        TEST_CHECK(ms.srv.last_already_loaded == 0u);
        TEST_CHECK(ms.srv.load_items_total == items_before + 4u);
    }
    TEST_CHECK(cli->stats().reconnects_ok == 2u);

    clear_all_remote_env();
    std::printf("[PASS] reconnect_partial_and_full_reload_after_worker_wipe\n");
}

void test_reconnect_mid_chunked_layer_no_double_accum(const llama_model & dummy_model) {
    constexpr int32_t kEmbd = 64, kFf = 32, kExperts = 10;
    synthetic_layer layer1;
    layer1.init(1, kEmbd, kFf, kExperts, GGML_TYPE_F32);
    const std::vector<accord_remote_layer_tensors> layers = { layer1.view() };

    scoped_mock_server ms;
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        ms.srv.max_batch_tokens = 2;
    }
    fault_injecting_proxy proxy(ms.port);

    clear_all_remote_env();
    set_env_var("ACCORD_REMOTE_EXPERTS", proxy.addr().c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_SECRET", ms.secret_hex.c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
    set_env_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "5");

    std::string err;
    auto cli = connect_with_retry(dummy_model, layers, err);
    TEST_CHECK(cli != nullptr);

    // 6 total tokens, 5 active (tok 2 inactive) -> 3 chunks (2 + 2 + 1)
    constexpr int32_t kToks = 6, kUsed = 3;
    std::vector<float> cur((size_t) kToks * (size_t) kEmbd, 0.0f);
    for (size_t i = 0; i < cur.size(); ++i) {
        cur[i] = 0.14f * std::sin(0.09f * static_cast<float>(i + 1));
    }
    const std::vector<int32_t> ids = {
        /* tok 0 */  6, -1,  9,
        /* tok 1 */  7, -1, -1,
        /* tok 2 */ -1, -1, -1,
        /* tok 3 */  8,  6, -1,
        /* tok 4 */  9, -1,  7,
        /* tok 5 */  6, -1, -1,
    };
    const std::vector<float> w = {
        0.5f, 0.0f, 0.5f,
        0.8f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
        0.3f, 0.7f, 0.0f,
        0.6f, 0.0f, 0.4f,
        0.9f, 0.0f, 0.0f,
    };
    constexpr uint64_t kExpectedPairs = 8u;

    std::vector<float> ref_out((size_t) kToks * (size_t) kEmbd, 0.0f);
    TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, kToks, ids.data(), w.data(), kUsed));
    TEST_CHECK(cli->finish_layer(1, ref_out.data(), kEmbd, kToks));

    uint64_t evals_before = 0, epoch_before = 0;
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        evals_before = ms.srv.eval_calls;
        epoch_before = ms.srv.last_assign_plan_epoch;
        ms.srv.on_eval_hook = [&](mock_v4_server & s) {
            // Chunk 1 is the 2nd eval of this layer.
            if (s.eval_calls == evals_before + 2u) {
                proxy.arm_drop_s2c(drop_mode::rst);
            }
        };
    }

    const auto st_before = cli->stats();
    std::vector<float> out((size_t) kToks * (size_t) kEmbd, 42.0f);
    TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, kToks, ids.data(), w.data(), kUsed));
    TEST_CHECK(cli->finish_layer(1, out.data(), kEmbd, kToks));
    TEST_CHECK(!cli->has_error());
    TEST_CHECK(std::memcmp(out.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0);

    const auto st_after = cli->stats();
    TEST_CHECK(st_after.layers_dispatched == st_before.layers_dispatched + 1u);
    TEST_CHECK(st_after.total_pairs == st_before.total_pairs + kExpectedPairs);
    TEST_CHECK(st_after.reconnects_ok == 1u);
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        TEST_CHECK(ms.srv.last_eval_plan_epoch == epoch_before + 1u);
    }

    clear_all_remote_env();
    std::printf("[PASS] reconnect_mid_chunked_layer_no_double_accum\n");
}

void test_reconnect_exhausted_fails_closed(const llama_model & dummy_model) {
    constexpr int32_t kEmbd = 64, kFf = 32, kExperts = 10;
    synthetic_layer layer1;
    layer1.init(1, kEmbd, kFf, kExperts, GGML_TYPE_F32);
    const std::vector<accord_remote_layer_tensors> layers = { layer1.view() };

    scoped_mock_server ms;
    fault_injecting_proxy proxy(ms.port);

    // Invalid ACCORD_REMOTE_EXPERTS_RECONNECT_MAX is rejected cleanly.
    clear_all_remote_env();
    set_env_var("ACCORD_REMOTE_EXPERTS", proxy.addr().c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_SECRET", ms.secret_hex.c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", "-1");
    {
        std::string bad_err;
        auto bad_cli = accord_remote_experts::create_from_env(dummy_model, layers, bad_err);
        TEST_CHECK(bad_cli == nullptr);
        TEST_CHECK(bad_err.find("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX") != std::string::npos);
    }

    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
    set_env_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "2");
    set_env_var("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", "2");

    std::string err;
    auto cli = connect_with_retry(dummy_model, layers, err);
    TEST_CHECK(cli != nullptr);

    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        ms.srv.on_eval_hook = [&](mock_v4_server &) {
            proxy.drop_every_conn.store(true, std::memory_order_release);
            proxy.arm_drop_s2c(drop_mode::rst);
        };
    }

    const std::vector<float> cur(kEmbd, 0.5f);
    const std::vector<int32_t> ids = { 7, -1, -1 };
    const std::vector<float> w = { 1.0f, 0.0f, 0.0f };
    std::vector<float> out(kEmbd, 1234.5f);

    const auto t0 = std::chrono::steady_clock::now();
    TEST_CHECK(cli->begin_layer(1, cur.data(), kEmbd, 1, ids.data(), w.data(), 3));
    TEST_CHECK(!cli->finish_layer(1, out.data(), kEmbd, 1));
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    TEST_CHECK(elapsed_s < 8.0);
    TEST_CHECK(cli->has_error());
    for (float v : out) {
        TEST_CHECK(v == 0.0f);
    }
    TEST_CHECK(cli->stats().reconnects_ok == 0u);
    TEST_CHECK(cli->stats().reconnects_failed == 1u);

    // Subsequent begin_layer fails immediately even after clear_error().
    cli->clear_error();
    const auto t1 = std::chrono::steady_clock::now();
    TEST_CHECK(!cli->begin_layer(1, cur.data(), kEmbd, 1, ids.data(), w.data(), 3));
    TEST_CHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() < 1.0);
    TEST_CHECK(cli->has_error());

    // RECONNECT_MAX=0 disables retries cleanly.
    proxy.drop_every_conn.store(false, std::memory_order_release);
    set_env_var("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", "0");
    auto cli0 = accord_remote_experts::create_from_env(dummy_model, layers, err);
    TEST_CHECK(cli0 != nullptr);
    const uint64_t accepts_before = proxy.accepted_conns.load(std::memory_order_relaxed);
    std::fill(out.begin(), out.end(), 77.0f);
    TEST_CHECK(cli0->begin_layer(1, cur.data(), kEmbd, 1, ids.data(), w.data(), 3));
    TEST_CHECK(!cli0->finish_layer(1, out.data(), kEmbd, 1));
    TEST_CHECK(proxy.accepted_conns.load(std::memory_order_relaxed) == accepts_before);
    TEST_CHECK(cli0->stats().reconnects_ok == 0u);
    TEST_CHECK(cli0->stats().reconnects_failed == 0u);
    for (float v : out) {
        TEST_CHECK(v == 0.0f);
    }

    clear_all_remote_env();
    std::printf("[PASS] reconnect_exhausted_fails_closed\n");
}

void test_reconnect_non_retriable_no_retry_and_hello_shrink(const llama_model & dummy_model) {
    constexpr int32_t kEmbd = 64, kFf = 32, kExperts = 10;
    synthetic_layer layer1;
    layer1.init(1, kEmbd, kFf, kExperts, GGML_TYPE_F32);
    const std::vector<accord_remote_layer_tensors> layers = { layer1.view() };

    scoped_mock_server ms;
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        ms.srv.max_batch_tokens = 4;
    }
    fault_injecting_proxy proxy(ms.port);

    clear_all_remote_env();
    set_env_var("ACCORD_REMOTE_EXPERTS", proxy.addr().c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_SECRET", ms.secret_hex.c_str());
    set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "f32");
    set_env_var("ACCORD_REMOTE_EXPERTS_FRAC", "0.4");
    set_env_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "5");

    std::string err;
    auto cli = connect_with_retry(dummy_model, layers, err);
    TEST_CHECK(cli != nullptr);

    const std::vector<float> cur4(4 * kEmbd, 0.25f);
    const std::vector<int32_t> ids4 = {
        6, -1, -1,
        7, -1, -1,
        8, -1, -1,
        9, -1, -1,
    };
    const std::vector<float> w4(12, 0.5f);
    std::vector<float> out4(4 * kEmbd, 88.0f);

    // 1. Remote on_eval = -1 must NOT reconnect, and keeps channel usable.
    uint64_t hellos_before = 0, assigns_before = 0;
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        ms.srv.fail_next_eval = true;
        hellos_before  = ms.srv.hello_calls;
        assigns_before = ms.srv.assign_calls;
    }
    TEST_CHECK(cli->begin_layer(1, cur4.data(), kEmbd, 4, ids4.data(), w4.data(), 3));
    TEST_CHECK(!cli->finish_layer(1, out4.data(), kEmbd, 4));
    TEST_CHECK(cli->has_error());
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        TEST_CHECK(ms.srv.hello_calls == hellos_before);
        TEST_CHECK(ms.srv.assign_calls == assigns_before);
    }
    TEST_CHECK(cli->stats().reconnects_ok == 0u);
    TEST_CHECK(cli->stats().reconnects_failed == 0u);
    cli->clear_error();
    TEST_CHECK(cli->begin_layer(1, cur4.data(), kEmbd, 4, ids4.data(), w4.data(), 3));
    TEST_CHECK(cli->finish_layer(1, out4.data(), kEmbd, 4));

    // 2. Worker shrinks max_batch_tokens below active chunk (4 -> 2) -> fail closed immediately (1 hello, 0 assign).
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        hellos_before  = ms.srv.hello_calls;
        assigns_before = ms.srv.assign_calls;
        ms.srv.on_eval_hook = [&](mock_v4_server & s) {
            s.max_batch_tokens = 2;
            proxy.arm_drop_s2c(drop_mode::rst);
        };
    }
    std::fill(out4.begin(), out4.end(), 99.0f);
    TEST_CHECK(cli->begin_layer(1, cur4.data(), kEmbd, 4, ids4.data(), w4.data(), 3));
    TEST_CHECK(!cli->finish_layer(1, out4.data(), kEmbd, 4));
    TEST_CHECK(cli->has_error());
    for (float v : out4) {
        TEST_CHECK(v == 0.0f);
    }
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        TEST_CHECK(ms.srv.hello_calls == hellos_before + 1u);
        TEST_CHECK(ms.srv.assign_calls == assigns_before);
        ms.srv.max_batch_tokens = 4;
        ms.srv.on_eval_hook = nullptr;
    }

    // 3. Worker drops required format ID on reconnect -> fail closed immediately (1 hello, 0 assign).
    auto cli2 = accord_remote_experts::create_from_env(dummy_model, layers, err);
    TEST_CHECK(cli2 != nullptr);
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        hellos_before  = ms.srv.hello_calls;
        assigns_before = ms.srv.assign_calls;
        ms.srv.on_eval_hook = [&](mock_v4_server & s) {
            s.supported_formats = { static_cast<uint32_t>(GGML_TYPE_F16) };
            proxy.arm_drop_s2c(drop_mode::rst);
        };
    }
    TEST_CHECK(cli2->begin_layer(1, cur4.data(), kEmbd, 4, ids4.data(), w4.data(), 3));
    TEST_CHECK(!cli2->finish_layer(1, out4.data(), kEmbd, 4));
    TEST_CHECK(cli2->has_error());
    {
        std::lock_guard<std::mutex> lk(ms.srv.mu);
        TEST_CHECK(ms.srv.hello_calls == hellos_before + 1u);
        TEST_CHECK(ms.srv.assign_calls == assigns_before);
    }

    clear_all_remote_env();
    std::printf("[PASS] reconnect_non_retriable_no_retry_and_hello_shrink\n");
}

void test_wire_quant_aliases() {
    struct quant_case {
        const char * input;
        uint8_t expected_dtype;
        const char * expected_name;
    };
    const quant_case cases[] = {
        { "q8_0", ACRD_DTYPE_Q8_0, "q8_0" },
        { "q8",   ACRD_DTYPE_Q8_0, "q8_0" },
        { "Q8",   ACRD_DTYPE_Q8_0, "q8_0" },
        { "bf16", ACRD_DTYPE_BF16, "bf16" },
        { "BF16", ACRD_DTYPE_BF16, "bf16" },
        { "f16",  ACRD_DTYPE_F16,  "f16"  },
        { "fp16", ACRD_DTYPE_F16,  "f16"  },
        { "FP16", ACRD_DTYPE_F16,  "f16"  },
        { "f32",  ACRD_DTYPE_F32,  "f32"  },
        { "fp32", ACRD_DTYPE_F32,  "f32"  },
        { "FP32", ACRD_DTYPE_F32,  "f32"  },
    };
    for (const auto & tc : cases) {
        uint8_t dtype = 0xFFu;
        const char * name = nullptr;
        TEST_CHECK(accord_remote_parse_wire_quant_for_test(tc.input, dtype, name));
        TEST_CHECK(dtype == tc.expected_dtype);
        TEST_CHECK(name != nullptr && std::strcmp(name, tc.expected_name) == 0);
    }
    for (const char * bad : { "", "q4_0", "int8", "fp8", "bogus" }) {
        uint8_t dtype = 0xFFu;
        const char * name = nullptr;
        TEST_CHECK(!accord_remote_parse_wire_quant_for_test(bad, dtype, name));
    }
    std::printf("[PASS] wire_quant_aliases\n");
}

} // namespace

int main() {
    alignas(64) uint8_t dummy_storage[64] = {};
    const auto & dummy_model = *reinterpret_cast<const llama_model *>(dummy_storage);

    test_sha256_vectors();
    test_unset_env_returns_nullptr(dummy_model);
    test_endpoint_csv_and_secret_file_parsing_and_zeroize();
    test_wire_quant_aliases();
    test_loopback_integration(dummy_model);
    test_reconnect_zero_missing_fast_path_decode(dummy_model);
    test_reconnect_partial_and_full_reload_after_worker_wipe(dummy_model);
    test_reconnect_mid_chunked_layer_no_double_accum(dummy_model);
    test_reconnect_exhausted_fails_closed(dummy_model);
    test_reconnect_non_retriable_no_retry_and_hello_shrink(dummy_model);

    std::printf("ALL accord-remote-experts TESTS PASSED!\n");
    return 0;
}
