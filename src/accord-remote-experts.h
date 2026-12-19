#pragma once
#include "ggml.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model;

struct accord_remote_layer_tensors {
    int32_t             il           = -1;
    const ggml_tensor * gate_exps    = nullptr;
    const ggml_tensor * up_exps      = nullptr;
    const ggml_tensor * down_exps    = nullptr;
};

struct accord_remote_stats {
    uint64_t layers_dispatched = 0;
    uint64_t layers_skipped    = 0;
    uint64_t total_pairs       = 0;
    uint64_t remote_compute_us = 0;
    uint64_t wall_us           = 0;
    uint64_t host_wait_us      = 0;
    uint64_t reconnects_ok     = 0;
    uint64_t reconnects_failed = 0;
};

class accord_remote_experts {
public:
    /// Returns nullptr cleanly (no error, zero overhead) when `ACCORD_REMOTE_EXPERTS` env var is unset/empty.
    /// Reads env:
    ///   ACCORD_REMOTE_EXPERTS             = "<host:port>" (required to enable)
    ///   ACCORD_REMOTE_EXPERTS_SECRET_FILE = "<path>" (optional 64-hex secret file; else ACCORD_EDGE_SECRET_FILE / ACCORD_CLUSTER_SECRET)
    ///   ACCORD_REMOTE_EXPERTS_SECRET      = "<64-char hex>" (optional; strictly 64 hex chars -> 32 B)
    ///   ACCORD_REMOTE_EXPERTS_QUANT       = "q8_0|bf16|f16|f32" (default "q8_0")
    ///   ACCORD_REMOTE_EXPERTS_FRAC        = "<0.0..1.0>" (default 0.35: tail fraction of experts per supported layer to assign remotely, capped by worker max_ram_bytes and ACCORD_REMOTE_EXPERTS_MAX_GIB)
    ///   ACCORD_REMOTE_EXPERTS_MAX_GIB     = "<float>" (optional cap)
    ///   ACCORD_REMOTE_EXPERTS_TIMEOUT_S     = "<uint>" (optional I/O timeout in seconds)
    ///   ACCORD_REMOTE_EXPERTS_RECONNECT_MAX = "<uint>" (optional max reconnect attempts on transport drop; default 3, clamped 0..10; 0 disables reconnect)
    static std::unique_ptr<accord_remote_experts> create_from_env(
        const llama_model & model,
        const std::vector<accord_remote_layer_tensors> & layers,
        std::string & err);

    ~accord_remote_experts();

    /// Lock-free O(1) residency check for layer `il`, expert `e`.
    bool holds(int32_t il, int32_t e) const noexcept;

    /// Called by `ggml_custom_4d` (`n_tasks=1`) at START of CPU split:
    /// Scans `remote_ids` (`I32 [n_expert_used, n_tokens]`, `-1` for non-remote slots),
    /// pairs each remote hit with its router weight from `weights_f32` (`F32 [1, n_expert_used, n_tokens]`),
    /// packs active token rows from `cur_f32` (`F32 [n_embd, n_tokens]`), and dispatches
    /// weighted-reduce `acrd_expert_client_eval_begin` asynchronously. 0 hits -> 0 RTT immediate return.
    bool begin_layer(
        int32_t il,
        const float * cur_f32,
        int32_t n_embd,
        int32_t n_tokens,
        const int32_t * remote_ids,
        const float * weights_f32,
        int32_t n_expert_used);

    /// Called by `ggml_custom_4d` (`n_tasks=1`) at END of CPU split:
    /// Waits for `acrd_expert_client_eval_finish` and writes the weighted remote expert sum
    /// into `out_f32` (`F32 [n_embd, n_tokens]`), zeroing rows for tokens with 0 remote hits.
    bool finish_layer(
        int32_t il,
        float * out_f32,
        int32_t n_embd,
        int32_t n_tokens);

    /// Drains any in-flight RPC safely (called on error/teardown).
    void drain_inflight() noexcept;

    /// Clears any sticky error recorded by begin_layer / finish_layer.
    void clear_error() noexcept;

    /// Returns true if begin_layer / finish_layer failed since the last clear or take.
    bool has_error() const noexcept;

    /// Atomically returns and clears the sticky error flag.
    bool take_error() noexcept;

    accord_remote_stats stats() const noexcept;
    void log_stats(const char * tag) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
    explicit accord_remote_experts(std::unique_ptr<impl> p);
};
