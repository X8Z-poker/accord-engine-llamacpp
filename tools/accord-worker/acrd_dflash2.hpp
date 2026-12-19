// tools/accord-worker/acrd_dflash2.hpp
//
// DFlash / DFlash2 block-diffusion speculative drafter for `accord-engine-llamacpp` (MIT License).
//
// Drives upstream `llama.cpp` `LLM_ARCH_DFLASH` (variants `DFLASH` and `DFLASH2`) using only the
// public C API in `llama.h`, with zero dependency on `common`.
//
// Multi-stage tap convention:
//   - Upstream `llama.cpp` stores 1-based layer-input indices `lid` in `dflash.target_layers`
//     (where `lid` is passed directly to `llama_set_embeddings_layer_inp(ctx_tgt, lid, true)` and
//     `llama_get_embeddings_layer_inp(ctx_tgt, lid)`, capturing the post-layer hidden state of
//     0-based layer `lid - 1`).
//   - For each `lid` in `[cfg.stage_lo, cfg.stage_hi]`, this drafter extracts features locally from
//     `ctx_tgt`. For each `lid < cfg.stage_lo`, it looks up `remote_taps` by 0-based post-layer
//     `layer_id = lid - 1` (matching `TapOrder::PostLayer` and Head's `--tap-layers`).
//   - `on_prefill_chunk` expects per-chunk calls with `n_tokens <= llama_n_batch(ctx_tgt)` whenever
//     local target layers are extracted, so `llama_get_embeddings_layer_inp` matches the chunk.
#pragma once

#include "acrd_wrapper.hpp"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace accord_llama_dflash2 {

struct DFlash2Config {
    std::string draft_model_path;
    int draft_max = 0;                 // 0 = auto (block_size - 1, clamped by max_window - 1)
    float draft_p_min = 0.05f;
    int draft_ngl = -1;                // -1 = auto (999 on GPU, 0 on CPU)
    uint32_t max_window = 16;
    ggml_type kv_type = GGML_TYPE_F16;
    bool is_cpu_only = false;
    bool offload_kqv = true;
    bool op_offload = true;
    llama_flash_attn_type flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    int n_threads = 4;
    int n_threads_batch = 4;
    ggml_backend_dev_t primary_gpu_dev = nullptr;
    bool is_multi_device = false;
    bool target_on_gpu = false;
    int32_t stage_lo = 0;              // Tail target stage_lo
    int32_t stage_hi = 0;              // Tail target stage_hi (== total_layers)
    bool head_output = false;          // True when running on Stage 0 in HeadOutput mode
};

struct DFlash2Snap {
    std::vector<uint8_t> dft_kv_state;
    uint32_t dft_pos = 0;
    std::vector<float> pending_target_ctx; // last committed target hidden features for next draft if needed
    uint32_t pending_n_rows = 0;
    bool valid = false;
};

struct TapSlice {
    uint32_t layer_id;    // 0-based model layer index
    uint32_t tap_width;   // floats per row (== target n_embd)
    uint32_t n_rows;
    const float* data;    // [n_rows * tap_width]
};

struct LocalTapSlice {
    uint32_t lid;         // 1-based layer_inp index matching llama_get_embeddings_layer_inp
    uint32_t tap_width;   // floats per row (== target n_embd)
    uint32_t n_rows;
    const float* data;    // [n_rows * tap_width]
};

namespace detail {

struct GgufDeleter {
    void operator()(gguf_context* g) const noexcept {
        if (g) gguf_free(g);
    }
};
using GgufPtr = std::unique_ptr<gguf_context, GgufDeleter>;

struct ModelDeleter {
    void operator()(llama_model* m) const noexcept {
        if (m) llama_model_free(m);
    }
};
using ModelPtr = std::unique_ptr<llama_model, ModelDeleter>;

struct ContextDeleter {
    void operator()(llama_context* c) const noexcept {
        if (c) llama_free(c);
    }
};
using ContextPtr = std::unique_ptr<llama_context, ContextDeleter>;

struct BatchExtDeleter {
    void operator()(llama_batch_ext* b) const noexcept {
        if (b) llama_batch_ext_free(b);
    }
};
using BatchExtPtr = std::unique_ptr<llama_batch_ext, BatchExtDeleter>;

inline int32_t parse_meta_i32(const llama_model* model, const char* key, int32_t fallback) noexcept {
    if (!model || !key) {
        return fallback;
    }
    char buf[64] = {};
    if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) <= 0) {
        return fallback;
    }
    char* end = nullptr;
    const long long val = std::strtoll(buf, &end, 10);
    if (end == buf || val < static_cast<long long>(std::numeric_limits<int32_t>::min()) ||
        val > static_cast<long long>(std::numeric_limits<int32_t>::max())) {
        return fallback;
    }
    return static_cast<int32_t>(val);
}

inline bool parse_meta_bool(const llama_model* model, const char* key, bool fallback) noexcept {
    if (!model || !key) {
        return fallback;
    }
    char buf[32] = {};
    if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) <= 0) {
        return fallback;
    }
    if (std::strcmp(buf, "true") == 0 || std::strcmp(buf, "1") == 0) {
        return true;
    }
    if (std::strcmp(buf, "false") == 0 || std::strcmp(buf, "0") == 0) {
        return false;
    }
    return fallback;
}

// Inspect GGUF header before calling llama_model_load_from_file so incompatible
// schemas produce a clear, actionable error message.
inline void validate_dflash_gguf_header(const std::string& path, llama_token& out_meta_mask_id) {
    out_meta_mask_id = -1;
    gguf_init_params gp{};
    gp.no_alloc = true;
    gp.ctx = nullptr;

    GgufPtr gguf(gguf_init_from_file(path.c_str(), gp));
    if (!gguf) {
        throw std::runtime_error("DFlash2: failed to open draft GGUF header: " + path);
    }

    const int64_t arch_key = gguf_find_key(gguf.get(), "general.architecture");
    if (arch_key < 0 || gguf_get_kv_type(gguf.get(), arch_key) != GGUF_TYPE_STRING) {
        throw std::runtime_error(
            "DFlash2: draft GGUF is missing string key 'general.architecture': " + path);
    }

    const char* arch_raw = gguf_get_val_str(gguf.get(), arch_key);
    const std::string arch = arch_raw ? arch_raw : "";
    if (arch != "dflash" && arch != "dflash2") {
        throw std::runtime_error(
            "DFlash2: draft GGUF has general.architecture='" + arch +
            "' (expected 'dflash' or 'dflash2'): " + path);
    }

    // Detect non-upstream Strata tensor naming (e.g. dflash.fc.weight / dflash.selector.*).
    const bool has_upstream_fc =
        (gguf_find_tensor(gguf.get(), "fc.weight") >= 0) ||
        (gguf_find_tensor(gguf.get(), "blk.0.ctx_mix.weight") >= 0);
    const bool has_strata_names =
        (gguf_find_tensor(gguf.get(), "dflash.fc.weight") >= 0) ||
        (gguf_find_tensor(gguf.get(), "dflash.selector.hidden_proj.weight") >= 0) ||
        (gguf_find_tensor(gguf.get(), "dflash.selector.pred_codebook.weight") >= 0);
    if (!has_upstream_fc && has_strata_names) {
        throw std::runtime_error(
            "DFlash2: draft GGUF '" + path + "' uses Strata tensor names "
            "(e.g. 'dflash.fc.weight', 'dflash.selector.hidden_proj.weight'); "
            "accord-engine-llamacpp requires an upstream llama.cpp-format DFlash/DFlash2 GGUF "
            "('fc.weight', 'enc_output_norm.weight', 'selector_hidden.weight', "
            "'selector_predecessor.weight', 'selector_successor.weight', and tokenizer metadata)");
    }

    const int64_t mask_key = gguf_find_key(gguf.get(), "dflash.mask_token_id");
    if (mask_key >= 0) {
        const enum gguf_type mtype = gguf_get_kv_type(gguf.get(), mask_key);
        if (mtype == GGUF_TYPE_UINT32) {
            const uint32_t v = gguf_get_val_u32(gguf.get(), mask_key);
            if (v <= static_cast<uint32_t>(std::numeric_limits<llama_token>::max())) {
                out_meta_mask_id = static_cast<llama_token>(v);
            }
        } else if (mtype == GGUF_TYPE_INT32) {
            out_meta_mask_id = static_cast<llama_token>(gguf_get_val_i32(gguf.get(), mask_key));
        } else if (mtype == GGUF_TYPE_UINT64) {
            const uint64_t v = gguf_get_val_u64(gguf.get(), mask_key);
            if (v <= static_cast<uint64_t>(std::numeric_limits<llama_token>::max())) {
                out_meta_mask_id = static_cast<llama_token>(v);
            }
        } else if (mtype == GGUF_TYPE_INT64) {
            const int64_t v = gguf_get_val_i64(gguf.get(), mask_key);
            if (v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<llama_token>::max())) {
                out_meta_mask_id = static_cast<llama_token>(v);
            }
        }
    }
}

}  // namespace detail

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter() {
        clear_state();
    }

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Load DFlash / DFlash2 GGUF, inspect target_layer_ids & block_size,
    // enable llama_set_embeddings_layer_inp(ctx_tgt, lid, true) for all target_layer_ids
    // whose lid falls inside [stage_lo, stage_hi].
    // Throws std::runtime_error on incompatible model or missing required target_layer_ids.
    void init(const DFlash2Config& cfg, const llama_model* model_tgt, llama_context* ctx_tgt) {
        clear_state();

        if (!model_tgt || !ctx_tgt) {
            throw std::runtime_error("DFlash2Drafter::init requires non-null target model and context");
        }
        if (cfg.draft_model_path.empty()) {
            throw std::runtime_error("DFlash2Drafter::init requires non-empty draft_model_path");
        }

        llama_token meta_mask_id = -1;
        detail::validate_dflash_gguf_header(cfg.draft_model_path, meta_mask_id);

        const int32_t total_tgt_layers = llama_model_n_layer(model_tgt);
        if (total_tgt_layers <= 0) {
            throw std::runtime_error("DFlash2: target model reports invalid layer count");
        }
        const int32_t stage_lo = (cfg.stage_lo >= 0) ? cfg.stage_lo : 0;
        const int32_t stage_hi = (cfg.stage_hi > 0) ? cfg.stage_hi : total_tgt_layers;
        if (stage_lo >= stage_hi || stage_hi > total_tgt_layers) {
            throw std::runtime_error(
                "DFlash2: invalid stage layer range [" + std::to_string(stage_lo) + ".." +
                std::to_string(stage_hi) + ") for target with " +
                std::to_string(total_tgt_layers) + " layers");
        }

        const int eff_ngl = (cfg.draft_ngl >= 0) ? cfg.draft_ngl : (cfg.is_cpu_only ? 0 : 999);
        const bool use_gpu = (!cfg.is_cpu_only && eff_ngl > 0 && cfg.primary_gpu_dev != nullptr);

        llama_model_params dmp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { use_gpu ? cfg.primary_gpu_dev : nullptr, nullptr };
        dmp.devices = devs;
        dmp.main_gpu = 0;
        dmp.split_mode = LLAMA_SPLIT_MODE_NONE;
        dmp.n_gpu_layers = use_gpu ? eff_ngl : 0;
        dmp.load_mtp = false;

        detail::ModelPtr dmodel(llama_model_load_from_file(cfg.draft_model_path.c_str(), dmp));
        if (!dmodel) {
            throw std::runtime_error("DFlash2: failed to load draft model: " + cfg.draft_model_path);
        }

        const llama_dflash_variant variant = llama_model_dflash_variant(dmodel.get());
        if (variant != LLAMA_DFLASH_VARIANT_DFLASH && variant != LLAMA_DFLASH_VARIANT_DFLASH2) {
            throw std::runtime_error(
                "DFlash2: draft model '" + cfg.draft_model_path +
                "' is not a supported DFlash/DFlash2 variant (variant=" +
                std::to_string(static_cast<int>(variant)) + ")");
        }

        const int32_t* raw_lids = llama_model_target_layer_ids(dmodel.get());
        const uint32_t raw_lids_n = llama_model_target_layer_ids_n(dmodel.get());
        if (!raw_lids || raw_lids_n == 0) {
            throw std::runtime_error("DFlash2: draft model is missing target_layer_ids");
        }

        const int32_t n_embd_tgt = llama_model_n_embd(model_tgt);
        const int32_t n_embd_dec = llama_model_n_embd(dmodel.get());
        if (n_embd_tgt <= 0 || n_embd_dec <= 0) {
            throw std::runtime_error("DFlash2: invalid target or draft hidden dimension");
        }
        if (n_embd_tgt != n_embd_dec) {
            throw std::runtime_error(
                "DFlash2: hidden dimension mismatch (target n_embd=" +
                std::to_string(n_embd_tgt) + ", draft n_embd=" +
                std::to_string(n_embd_dec) + ")");
        }
        const uint64_t enc_width_u64 =
            static_cast<uint64_t>(raw_lids_n) * static_cast<uint64_t>(n_embd_tgt);
        if (enc_width_u64 == 0 ||
            enc_width_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("DFlash2: concatenated encoder feature width overflow");
        }
        const int32_t n_embd_enc = static_cast<int32_t>(enc_width_u64);

        const int32_t blk_sz = detail::parse_meta_i32(dmodel.get(), "dflash.block_size", 16);
        if (blk_sz < 2) {
            throw std::runtime_error(
                "DFlash2: invalid dflash.block_size=" + std::to_string(blk_sz) + " (expected >= 2)");
        }
        const bool causal_attn = detail::parse_meta_bool(dmodel.get(), "dflash.attention.causal", false);

        const llama_vocab* v_tgt = llama_model_get_vocab(model_tgt);
        const llama_vocab* v_dft = llama_model_get_vocab(dmodel.get());
        const int32_t n_vocab_tgt = v_tgt ? llama_vocab_n_tokens(v_tgt) : 0;
        const int32_t n_vocab_dft = v_dft ? llama_vocab_n_tokens(v_dft) : 0;
        if (n_vocab_tgt <= 0 || n_vocab_dft <= 0) {
            throw std::runtime_error("DFlash2: target or draft model has empty vocabulary");
        }

        llama_token mask_tok = llama_vocab_mask(v_dft);
        if (mask_tok < 0 && meta_mask_id >= 0) {
            mask_tok = meta_mask_id;
        }
        if (mask_tok < 0) {
            mask_tok = llama_vocab_mask(v_tgt);
        }
        if (mask_tok < 0 || mask_tok >= n_vocab_dft) {
            throw std::runtime_error(
                "DFlash2: draft model has no valid mask_token_id (got " +
                std::to_string(mask_tok) + ", draft vocab=" + std::to_string(n_vocab_dft) + ")");
        }

        int32_t selector_top_k = 0;
        if (variant == LLAMA_DFLASH_VARIANT_DFLASH2) {
            selector_top_k = llama_model_dflash_selector_top_k(dmodel.get());
            if (selector_top_k <= 0) {
                throw std::runtime_error("DFlash2: selector_top_k must be > 0 for DFlash2 variant");
            }
            const int64_t lattice_needed =
                static_cast<int64_t>(selector_top_k) * (static_cast<int64_t>(selector_top_k) + 1);
            if (static_cast<int64_t>(n_embd_dec) < lattice_needed) {
                throw std::runtime_error(
                    "DFlash2: draft n_embd (" + std::to_string(n_embd_dec) +
                    ") is too small for selector lattice (" + std::to_string(lattice_needed) + ")");
            }
        }

        // Validate and classify each target layer index.
        // Upstream llama.cpp passes target_layer_ids[k] directly as `lid` to
        // llama_set_embeddings_layer_inp / llama_get_embeddings_layer_inp, where `lid` in [1..n_layer]
        // corresponds to 0-based post-layer index `layer_id = lid - 1`.
        std::vector<uint32_t> target_lids;
        std::vector<uint32_t> req_layer_ids;
        std::vector<uint32_t> local_target_lids;
        std::vector<bool> is_local_lid;
        target_lids.reserve(raw_lids_n);
        req_layer_ids.reserve(raw_lids_n);
        local_target_lids.reserve(raw_lids_n);
        is_local_lid.reserve(raw_lids_n);
        bool has_local = false;
        bool has_remote = false;

        for (uint32_t k = 0; k < raw_lids_n; ++k) {
            const int32_t lid_i = raw_lids[k];
            if (lid_i < 0 || lid_i > total_tgt_layers) {
                throw std::runtime_error(
                    "DFlash2: target_layer_ids[" + std::to_string(k) + "]=" +
                    std::to_string(lid_i) + " is out of range [0.." +
                    std::to_string(total_tgt_layers) + "]");
            }
            const uint32_t lid = static_cast<uint32_t>(lid_i);
            const bool local = (lid_i >= stage_lo && lid_i <= stage_hi);
            if (!local && lid == 0) {
                throw std::runtime_error(
                    "DFlash2: target_layer_ids[" + std::to_string(k) +
                    "]=0 (pre-layer-0 embedding) cannot be provided via remote post-layer taps on stage_lo=" +
                    std::to_string(stage_lo));
            }
            target_lids.push_back(lid);
            req_layer_ids.push_back(lid > 0 ? (lid - 1u) : 0u);
            is_local_lid.push_back(local);
            if (local) {
                has_local = true;
                if (std::find(local_target_lids.begin(), local_target_lids.end(), lid) ==
                    local_target_lids.end()) {
                    local_target_lids.push_back(lid);
                }
            } else {
                has_remote = true;
            }
        }

        // Build draft context parameters matching upstream common/speculative.cpp.
        ggml_type eff_kv_type = cfg.kv_type;
        if (eff_kv_type == GGML_TYPE_F8_E4M3) {
            eff_kv_type = GGML_TYPE_F16;
        }
        if (cfg.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(eff_kv_type)) {
            eff_kv_type = GGML_TYPE_F16;
        }

        const uint32_t blk_u32 = static_cast<uint32_t>(blk_sz);
        const uint32_t tgt_n_batch = llama_n_batch(ctx_tgt);
        const uint32_t tgt_n_ubatch = llama_n_ubatch(ctx_tgt);

        llama_context_params dcp = llama_context_default_params();
        dcp.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
        dcp.ctx_other = ctx_tgt;
        dcp.n_ctx = llama_n_ctx(ctx_tgt);
        dcp.n_batch = (std::max)(tgt_n_batch, blk_u32);
        dcp.n_ubatch = (std::min)(dcp.n_batch, (std::max)(tgt_n_ubatch, blk_u32));
        dcp.n_seq_max = (std::max)(1u, llama_n_seq_max(ctx_tgt));
        dcp.n_rs_seq = 0;
        dcp.n_outputs_max = blk_u32;
        dcp.n_outputs_max_per_seq = blk_u32;
        dcp.n_threads = (std::max)(1, cfg.n_threads);
        dcp.n_threads_batch = (std::max)(1, cfg.n_threads_batch);
        dcp.type_k = eff_kv_type;
        dcp.type_v = eff_kv_type;
        dcp.embeddings = false;
        dcp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        dcp.attention_type = causal_attn ? LLAMA_ATTENTION_TYPE_CAUSAL : LLAMA_ATTENTION_TYPE_NON_CAUSAL;
        dcp.offload_kqv = use_gpu && cfg.offload_kqv;
        dcp.op_offload = cfg.op_offload;
        dcp.flash_attn_type = cfg.flash_attn_type;

        detail::ContextPtr dctx(llama_init_from_model(dmodel.get(), dcp));
        if (!dctx) {
            throw std::runtime_error(
                "DFlash2: failed to create draft context for " + cfg.draft_model_path);
        }

        detail::BatchExtPtr b_inject(llama_batch_ext_init(dctx.get()));
        detail::BatchExtPtr b_draft(llama_batch_ext_init(dctx.get()));
        if (!b_inject || !b_draft) {
            throw std::runtime_error("DFlash2: failed to allocate draft llama_batch_ext handles");
        }

        // Configure draft context extraction and attention mode to match upstream speculative.cpp.
        if (variant == LLAMA_DFLASH_VARIANT_DFLASH2) {
            llama_set_embeddings_nextn(dctx.get(), true, /*masked=*/false);
        } else {
            llama_set_embeddings_nextn(dctx.get(), true, /*masked=*/true);
        }
        llama_set_causal_attn(dctx.get(), causal_attn);

        // Register local target-layer input extractions on ctx_tgt.
        for (size_t k = 0; k < target_lids.size(); ++k) {
            if (is_local_lid[k]) {
                llama_set_embeddings_layer_inp(ctx_tgt, target_lids[k], true);
            }
        }

        // When all target tap layers are local on a single shared GPU device and strictly ascending,
        // keep layer inputs on-device (`layer_inp_dev`) so ctx_dft reads them via `embd_row` with
        // zero GPU->CPU->transpose->GPU roundtrips. Multi-stage PP (`has_remote`), CPU-only, or
        // multi-device configurations keep the host concatenation path intact.
        const char* dflash_dev_env = std::getenv("LLAMA_DFLASH_DEV");
        const bool dflash_dev_env_allow = (dflash_dev_env == nullptr || std::atoi(dflash_dev_env) != 0);
        const bool ascending_lids =
            accord_llama_wrapper::are_target_layers_strictly_ascending(target_lids);
        bool use_dev_features = accord_llama_wrapper::can_use_dflash2_dev_features(
            cfg.is_cpu_only,
            cfg.is_multi_device,
            has_remote,
            cfg.target_on_gpu,
            use_gpu,
            ascending_lids,
            dflash_dev_env_allow,
            cfg.head_output);
        if (use_dev_features) {
            llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
            use_dev_features = llama_supports_embd_row(dctx.get());
            if (!use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
            }
        }

        // Commit state only after every validation & allocation succeeded.
        tgt_ctx_ = ctx_tgt;
        model_dft_ = std::move(dmodel);
        ctx_dft_ = std::move(dctx);
        batch_inject_ = std::move(b_inject);
        batch_draft_ = std::move(b_draft);

        variant_ = variant;
        stage_lo_ = stage_lo;
        stage_hi_ = stage_hi;
        n_embd_tgt_ = n_embd_tgt;
        n_embd_dec_ = n_embd_dec;
        n_embd_enc_ = n_embd_enc;
        n_vocab_tgt_ = n_vocab_tgt;
        n_vocab_dft_ = n_vocab_dft;
        block_size_ = blk_sz;
        mask_token_id_ = mask_tok;
        selector_top_k_ = selector_top_k;
        draft_max_ = cfg.draft_max;
        draft_p_min_ = std::clamp(cfg.draft_p_min, 0.0f, 1.0f);
        max_window_ = std::clamp<uint32_t>(cfg.max_window, 1u, 16u);
        tgt_n_batch_ = tgt_n_batch;
        dft_n_ctx_ = llama_n_ctx_seq(ctx_dft_.get());
        dft_n_ubatch_ = llama_n_ubatch(ctx_dft_.get());
        target_lids_ = std::move(target_lids);
        required_layer_ids_ = std::move(req_layer_ids);
        local_target_lids_ = std::move(local_target_lids);
        is_local_lid_ = std::move(is_local_lid);
        has_local_layers_ = has_local;
        has_remote_layers_ = has_remote;
        use_dev_features_ = use_dev_features;
        dft_pos_ = 0;
        last_prefill_end_pos_ = 0;
        desynced_ = false;
        active_ = true;
    }

    bool active() const noexcept { return active_; }
    bool uses_dev_features() const noexcept { return use_dev_features_; }
    bool has_local_layers() const noexcept { return has_local_layers_; }
    int32_t block_size() const noexcept { return block_size_; }
    const std::vector<uint32_t>& required_layer_ids() const noexcept { return required_layer_ids_; }
    const std::vector<uint32_t>& local_target_lids() const noexcept { return local_target_lids_; }

    // Called during PrefillChunk (non-final chunks, or per-chunk inside run_chunked_decode) so
    // DFlash/DFlash2 builds target hidden context for the prompt prefix.
    // Combines remote_taps (for lid < stage_lo, matched by layer_id == lid - 1) and local
    // llama_get_embeddings_layer_inp(ctx_tgt, lid) (for lid in [stage_lo, stage_hi]).
    // NOTE: Requires per-chunk `n_tokens <= llama_n_batch(ctx_tgt)` whenever local layers exist.
    void on_prefill_chunk(llama_context* ctx_tgt,
                          llama_seq_id seq_id,
                          uint32_t pos0,
                          uint32_t n_tokens,
                          const TapSlice* remote_taps,
                          size_t n_remote_taps,
                          const LocalTapSlice* local_taps = nullptr,
                          size_t n_local_taps = 0) {
        if (!active_ || !ctx_dft_ || n_tokens == 0) {
            return;
        }
        if (pos0 == 0) {
            desynced_ = false;
        }
        if (desynced_) {
            return;
        }

        if (static_cast<uint64_t>(pos0) + static_cast<uint64_t>(n_tokens) >
            static_cast<uint64_t>(dft_n_ctx_)) {
            desynced_ = true;
            return;
        }

        inject_target_features(
            ctx_tgt, seq_id, pos0,
            /*row_offset_local=*/0,
            /*row_offset_remote=*/0,
            /*n_inject=*/n_tokens,
            /*expected_remote_rows=*/n_tokens,
            remote_taps, n_remote_taps,
            local_taps, n_local_taps);

        dft_pos_ = pos0 + n_tokens;
        last_prefill_end_pos_ = dft_pos_;
    }

    // Called during StageOutputStep (both PREFILL_FINAL and Decode verify window) right AFTER
    // target decode & local verify commit (`kept` tokens committed at [pos0 .. pos0 + kept)).
    // Extracts local + remote taps for [0 .. kept), updates DFlash/DFlash2 context, and appends
    // up to `min(max_draft_tokens, block_size - 1)` draft tokens anchored on `bonus` to
    // `out_next_window` (caller already appended `bonus` when not EOS).
    void on_verify_and_propose(llama_context* ctx_tgt,
                               llama_seq_id seq_id,
                               uint32_t pos0,
                               uint32_t n_eval_tokens,
                               uint32_t kept,
                               llama_token bonus,
                               uint32_t max_draft_tokens,
                               const std::function<bool(llama_token)>& is_eos,
                               const TapSlice* remote_taps,
                               size_t n_remote_taps,
                               std::vector<uint32_t>& out_next_window,
                               const LocalTapSlice* local_taps = nullptr,
                               size_t n_local_taps = 0) {
        if (!active_ || !ctx_dft_) {
            return;
        }
        if (kept > n_eval_tokens) {
            throw std::runtime_error(
                "DFlash2: kept (" + std::to_string(kept) +
                ") exceeds n_eval_tokens (" + std::to_string(n_eval_tokens) + ")");
        }
        if (pos0 == 0 && last_prefill_end_pos_ == 0) {
            desynced_ = false;
        }
        if (desynced_) {
            return;
        }

        const uint64_t committed_pos_u64 =
            static_cast<uint64_t>(pos0) + static_cast<uint64_t>(kept);
        if (committed_pos_u64 > static_cast<uint64_t>(dft_n_ctx_)) {
            desynced_ = true;
            return;
        }
        const uint32_t committed_pos = static_cast<uint32_t>(committed_pos_u64);

        llama_memory_t mem_dft = llama_get_memory(ctx_dft_.get());
        const llama_pos kv_max = mem_dft ? llama_memory_seq_pos_max(mem_dft, seq_id) : -1;
        const bool already_injected_all =
            (kept > 0) &&
            (kept == n_eval_tokens) &&
            (last_prefill_end_pos_ == committed_pos) &&
            (dft_pos_ == committed_pos) &&
            (kv_max + 1 == static_cast<llama_pos>(committed_pos));

        if (!already_injected_all && kept > 0) {
            // Support both single-chunk calls (all rows start at pos0) and partial chunked
            // PREFILL_FINAL where earlier chunks [pos0 .. last_prefill_end_pos_) were already
            // injected via on_prefill_chunk and only the tail chunk remains in ctx_tgt.
            uint32_t inject_pos = pos0;
            uint32_t remote_off = 0;
            uint32_t n_inject = kept;
            if (kept == n_eval_tokens &&
                last_prefill_end_pos_ > pos0 &&
                last_prefill_end_pos_ < committed_pos &&
                dft_pos_ == last_prefill_end_pos_ &&
                kv_max + 1 == static_cast<llama_pos>(last_prefill_end_pos_)) {
                inject_pos = last_prefill_end_pos_;
                remote_off = last_prefill_end_pos_ - pos0;
                n_inject = committed_pos - last_prefill_end_pos_;
            }

            inject_target_features(
                ctx_tgt, seq_id, inject_pos,
                /*row_offset_local=*/0,
                /*row_offset_remote=*/remote_off,
                /*n_inject=*/n_inject,
                /*expected_remote_rows=*/n_eval_tokens,
                remote_taps, n_remote_taps,
                local_taps, n_local_taps);

            dft_pos_ = committed_pos;
        } else if (kept == 0) {
            trim_dft_kv(seq_id, pos0);
            dft_pos_ = pos0;
        }

        // Consume the prefill marker now that verify/propose has synced committed_pos.
        last_prefill_end_pos_ = 0;

        // Do not propose past EOS or when drafting is disabled for this step.
        if (max_draft_tokens == 0 || (is_eos && is_eos(bonus))) {
            return;
        }
        if (bonus < 0 || bonus >= n_vocab_dft_) {
            return;
        }

        const uint32_t max_block_draft = static_cast<uint32_t>(block_size_ - 1);
        const uint32_t max_win_draft = (max_window_ > 1u) ? (max_window_ - 1u) : 0u;
        const uint32_t configured_cap =
            (draft_max_ > 0) ? static_cast<uint32_t>(draft_max_) : max_block_draft;
        const uint32_t remaining_win =
            (max_window_ > static_cast<uint32_t>(out_next_window.size()))
                ? (max_window_ - static_cast<uint32_t>(out_next_window.size()))
                : 0u;
        const uint32_t n_draft = (std::min)({
            max_draft_tokens,
            max_block_draft,
            max_win_draft,
            configured_cap,
            remaining_win,
        });
        if (n_draft == 0) {
            return;
        }

        const uint32_t n_block_tokens = n_draft + 1u;
        if (static_cast<uint64_t>(committed_pos) + static_cast<uint64_t>(n_block_tokens) >
                static_cast<uint64_t>(dft_n_ctx_) ||
            n_block_tokens > dft_n_ubatch_) {
            return;
        }

        // Ensure no stale draft KV remains at >= committed_pos before decoding the noise block.
        trim_dft_kv(seq_id, committed_pos);

        llama_batch_ext_clear(batch_draft_.get());
        const bool need_logits = (variant_ == LLAMA_DFLASH_VARIANT_DFLASH);
        for (uint32_t i = 0; i < n_block_tokens; ++i) {
            const llama_token tok = (i == 0) ? bonus : mask_token_id_;
            const int32_t idx = llama_batch_ext_add_token(batch_draft_.get(), seq_id, tok);
            if (idx < 0) {
                return;
            }
            const llama_pos p = static_cast<llama_pos>(committed_pos + i);
            const llama_pos pos_arr[4] = { p, p, p, 0 };
            if (!llama_batch_ext_set_pos(batch_draft_.get(), idx, pos_arr)) {
                return;
            }
            llama_batch_ext_set_output_logits(batch_draft_.get(), idx, need_logits);
        }

        const int32_t rc = llama_process(ctx_dft_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_draft_.get());
        if (rc == 0) {
            if (variant_ == LLAMA_DFLASH_VARIANT_DFLASH2) {
                read_dflash2_lattice(n_block_tokens, is_eos, out_next_window);
            } else {
                read_dflash1_logits(n_block_tokens, is_eos, out_next_window);
            }
        }

        // Evict the temporary noise-block K/V [committed_pos, +inf) immediately so ctx_dft_
        // only ever retains committed target-feature K/V across callback boundaries.
        trim_dft_kv(seq_id, committed_pos);
    }

    void on_finalize_turn(llama_context* ctx_tgt,
                          llama_seq_id seq_id,
                          uint32_t expected_pos,
                          bool flushed_one,
                          const TapSlice* remote_taps,
                          size_t n_remote_taps) {
        if (!active_ || !ctx_dft_) {
            return;
        }
        last_prefill_end_pos_ = 0;

        if (!flushed_one) {
            trim_dft_kv(seq_id, expected_pos);
            if (dft_pos_ > expected_pos) {
                dft_pos_ = expected_pos;
            }
            return;
        }

        if (desynced_) {
            return;
        }

        if (static_cast<uint64_t>(expected_pos) + 1ull > static_cast<uint64_t>(dft_n_ctx_)) {
            desynced_ = true;
            return;
        }

        // ACRD FinalizeTurn does not currently carry remote taps across stages.
        // If remote layers are required and none were supplied, trim stale KV at >= expected_pos
        // and allow DFlash's position-indexed KV cache to skip this single boundary token cleanly.
        if (has_remote_layers_ && (!remote_taps || n_remote_taps == 0)) {
            trim_dft_kv(seq_id, expected_pos);
            dft_pos_ = expected_pos + 1u;
            return;
        }

        inject_target_features(
            ctx_tgt, seq_id, expected_pos,
            /*row_offset_local=*/0,
            /*row_offset_remote=*/0,
            /*n_inject=*/1,
            /*expected_remote_rows=*/1,
            remote_taps, n_remote_taps);

        dft_pos_ = expected_pos + 1u;
    }

    void on_reset(llama_seq_id seq_id) {
        if (ctx_dft_) {
            llama_memory_t mem = llama_get_memory(ctx_dft_.get());
            if (mem) {
                if (seq_id < 0) {
                    llama_memory_clear(mem, true);
                } else {
                    llama_memory_seq_rm(mem, seq_id, -1, -1);
                }
            }
        }
        dft_pos_ = 0;
        last_prefill_end_pos_ = 0;
        desynced_ = false;
    }

    DFlash2Snap save_snap(llama_seq_id seq_id) const {
        DFlash2Snap snap;
        if (!active_ || !ctx_dft_ || desynced_) {
            return snap;
        }
        llama_context* ctx = ctx_dft_.get();
        llama_synchronize(ctx);
        const size_t need = llama_state_seq_get_size(ctx, seq_id);
        if (need == 0) {
            if (dft_pos_ == 0) {
                snap.dft_pos = 0;
                snap.valid = true;
            }
            return snap;
        }
        snap.dft_kv_state.resize(need);
        const size_t written = llama_state_seq_get_data(
            ctx, snap.dft_kv_state.data(), snap.dft_kv_state.size(), seq_id);
        if (written == 0) {
            snap.dft_kv_state.clear();
            return snap;
        }
        snap.dft_kv_state.resize(written);
        snap.dft_pos = dft_pos_;
        snap.pending_n_rows = 0;
        snap.valid = true;
        return snap;
    }

    void restore_snap(llama_seq_id seq_id, const DFlash2Snap& snap) {
        if (!active_ || !ctx_dft_) {
            return;
        }
        llama_memory_t mem = llama_get_memory(ctx_dft_.get());
        if (mem) {
            llama_memory_seq_rm(mem, seq_id, -1, -1);
        }
        last_prefill_end_pos_ = 0;

        if (!snap.valid) {
            dft_pos_ = 0;
            desynced_ = true;
            return;
        }
        if (snap.dft_kv_state.empty()) {
            dft_pos_ = 0;
            desynced_ = (snap.dft_pos != 0);
            return;
        }

        const size_t read = llama_state_seq_set_data(
            ctx_dft_.get(), snap.dft_kv_state.data(), snap.dft_kv_state.size(), seq_id);
        if (read == 0) {
            if (mem) {
                llama_memory_seq_rm(mem, seq_id, -1, -1);
            }
            dft_pos_ = 0;
            desynced_ = true;
            return;
        }

        dft_pos_ = snap.dft_pos;
        if (mem) {
            const llama_pos pmax = llama_memory_seq_pos_max(mem, seq_id);
            if (pmax >= 0) {
                const uint32_t kv_end = static_cast<uint32_t>(pmax + 1);
                if (kv_end > dft_pos_) {
                    dft_pos_ = kv_end;
                }
            }
        }
        desynced_ = false;
    }

private:
    void clear_state() noexcept {
        active_ = false;
        const bool had_dev_features = use_dev_features_;
        llama_context* prev_tgt = tgt_ctx_;
        batch_draft_.reset();
        batch_inject_.reset();
        ctx_dft_.reset();
        model_dft_.reset();
        if (had_dev_features && prev_tgt) {
            llama_set_embeddings_layer_inp_dev(prev_tgt, false);
        }
        tgt_ctx_ = nullptr;
        use_dev_features_ = false;
        variant_ = LLAMA_DFLASH_VARIANT_NONE;
        stage_lo_ = 0;
        stage_hi_ = 0;
        n_embd_tgt_ = 0;
        n_embd_dec_ = 0;
        n_embd_enc_ = 0;
        n_vocab_tgt_ = 0;
        n_vocab_dft_ = 0;
        block_size_ = 0;
        mask_token_id_ = -1;
        selector_top_k_ = 0;
        draft_max_ = 0;
        draft_p_min_ = 0.05f;
        max_window_ = 16;
        tgt_n_batch_ = 0;
        dft_n_ctx_ = 0;
        dft_n_ubatch_ = 0;
        target_lids_.clear();
        required_layer_ids_.clear();
        local_target_lids_.clear();
        is_local_lid_.clear();
        has_local_layers_ = false;
        has_remote_layers_ = false;
        dft_pos_ = 0;
        last_prefill_end_pos_ = 0;
        desynced_ = false;
        features_buf_.clear();
    }

    void trim_dft_kv(llama_seq_id seq_id, uint32_t pos_from) {
        if (!ctx_dft_) {
            return;
        }
        llama_memory_t mem = llama_get_memory(ctx_dft_.get());
        if (!mem) {
            return;
        }
        if (pos_from == 0) {
            llama_memory_seq_rm(mem, seq_id, -1, -1);
            return;
        }
        const llama_pos pmax = llama_memory_seq_pos_max(mem, seq_id);
        if (pmax >= static_cast<llama_pos>(pos_from)) {
            if (!llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(pos_from), -1)) {
                desynced_ = true;
            }
        }
    }

    const float* resolve_layer_source(llama_context* ctx_tgt,
                                      size_t k,
                                      uint32_t row_offset_local,
                                      uint32_t row_offset_remote,
                                      uint32_t n_inject,
                                      uint32_t expected_remote_rows,
                                      const TapSlice* remote_taps,
                                      size_t n_remote_taps,
                                      const LocalTapSlice* local_taps,
                                      size_t n_local_taps) const {
        const uint32_t lid = target_lids_[k];
        if (is_local_lid_[k]) {
            if (local_taps != nullptr || n_local_taps > 0) {
                if (!local_taps && n_local_taps > 0) {
                    throw std::runtime_error("DFlash2: local_taps pointer is null with non-zero count");
                }
                const LocalTapSlice* found = nullptr;
                for (size_t j = 0; j < n_local_taps; ++j) {
                    if (local_taps[j].lid == lid) {
                        if (found != nullptr) {
                            throw std::runtime_error(
                                "DFlash2: duplicate buffered local tap for lid=" + std::to_string(lid));
                        }
                        found = &local_taps[j];
                    }
                }
                if (!found) {
                    throw std::runtime_error(
                        "DFlash2: missing buffered local tap for lid=" + std::to_string(lid));
                }
                if (!found->data) {
                    throw std::runtime_error(
                        "DFlash2: buffered local tap for lid=" + std::to_string(lid) +
                        " has null data pointer");
                }
                if (found->tap_width != static_cast<uint32_t>(n_embd_tgt_)) {
                    throw std::runtime_error(
                        "DFlash2: buffered local tap width mismatch for lid=" + std::to_string(lid) +
                        " (got " + std::to_string(found->tap_width) + ", expected " +
                        std::to_string(n_embd_tgt_) + ")");
                }
                const uint64_t need_local_end =
                    static_cast<uint64_t>(row_offset_local) + static_cast<uint64_t>(n_inject);
                if (found->n_rows < need_local_end) {
                    throw std::runtime_error(
                        "DFlash2: buffered local tap n_rows mismatch for lid=" + std::to_string(lid) +
                        " (got " + std::to_string(found->n_rows) + ", needed >= " +
                        std::to_string(need_local_end) + ")");
                }
                return found->data + static_cast<size_t>(row_offset_local) * static_cast<size_t>(n_embd_tgt_);
            }
            if (!ctx_tgt) {
                throw std::runtime_error(
                    "DFlash2: ctx_tgt is null while reading local layer_inp[" +
                    std::to_string(lid) + "]");
            }
            if (static_cast<uint64_t>(row_offset_local) + static_cast<uint64_t>(n_inject) >
                static_cast<uint64_t>(tgt_n_batch_)) {
                throw std::runtime_error(
                    "DFlash2: local extraction range [" + std::to_string(row_offset_local) + ".." +
                    std::to_string(row_offset_local + n_inject) + ") exceeds target n_batch (" +
                    std::to_string(tgt_n_batch_) + "); pass per-chunk calls to on_prefill_chunk");
            }
            const float* base = llama_get_embeddings_layer_inp(ctx_tgt, lid);
            if (!base) {
                throw std::runtime_error(
                    "DFlash2: llama_get_embeddings_layer_inp(ctx_tgt, " +
                    std::to_string(lid) + ") returned null");
            }
            return base + static_cast<size_t>(row_offset_local) * static_cast<size_t>(n_embd_tgt_);
        }

        // Remote layer (lid < stage_lo): match Accord 0-based post-layer `layer_id = lid - 1`.
        const uint32_t want_layer_id = required_layer_ids_[k];
        if (!remote_taps && n_remote_taps > 0) {
            throw std::runtime_error("DFlash2: remote_taps pointer is null with non-zero count");
        }
        const TapSlice* found = nullptr;
        for (size_t j = 0; j < n_remote_taps; ++j) {
            if (remote_taps[j].layer_id == want_layer_id) {
                if (found != nullptr) {
                    throw std::runtime_error(
                        "DFlash2: duplicate remote tap for layer_id=" +
                        std::to_string(want_layer_id));
                }
                found = &remote_taps[j];
            }
        }
        if (!found) {
            throw std::runtime_error(
                "DFlash2: missing required remote tap for 0-based layer_id=" +
                std::to_string(want_layer_id) + " (target_layer_inp lid=" +
                std::to_string(lid) + " outside local stage [" + std::to_string(stage_lo_) +
                ".." + std::to_string(stage_hi_) + "]; supplied remote_taps=" +
                std::to_string(n_remote_taps) +
                "). Ensure peer stage passes --tap-layers " +
                std::to_string(want_layer_id));
        }
        if (!found->data) {
            throw std::runtime_error(
                "DFlash2: remote tap for layer_id=" + std::to_string(want_layer_id) +
                " has null data pointer");
        }
        if (found->tap_width != static_cast<uint32_t>(n_embd_tgt_)) {
            throw std::runtime_error(
                "DFlash2: remote tap width mismatch for layer_id=" +
                std::to_string(want_layer_id) + " (got " +
                std::to_string(found->tap_width) + ", expected " +
                std::to_string(n_embd_tgt_) + ")");
        }
        const bool is_chunk_sliced =
            (row_offset_remote > 0 && found->n_rows == n_inject);
        const uint32_t eff_remote_off = is_chunk_sliced ? 0u : row_offset_remote;
        const uint64_t need_remote_end =
            static_cast<uint64_t>(eff_remote_off) + static_cast<uint64_t>(n_inject);
        if (found->n_rows < need_remote_end ||
            (expected_remote_rows > 0 && found->n_rows != expected_remote_rows &&
             found->n_rows != n_inject)) {
            throw std::runtime_error(
                "DFlash2: remote tap n_rows mismatch for layer_id=" +
                std::to_string(want_layer_id) + " (got " +
                std::to_string(found->n_rows) + ", expected " +
                std::to_string(expected_remote_rows) + " / needed >= " +
                std::to_string(need_remote_end) + ")");
        }

        return found->data + static_cast<size_t>(eff_remote_off) * static_cast<size_t>(n_embd_tgt_);
    }

    void inject_target_features(llama_context* ctx_tgt,
                                llama_seq_id seq_id,
                                uint32_t pos0,
                                uint32_t row_offset_local,
                                uint32_t row_offset_remote,
                                uint32_t n_inject,
                                uint32_t expected_remote_rows,
                                const TapSlice* remote_taps,
                                size_t n_remote_taps,
                                const LocalTapSlice* local_taps = nullptr,
                                size_t n_local_taps = 0) {
        if (n_inject == 0) {
            return;
        }

        if (use_dev_features_ && local_taps == nullptr && n_local_taps == 0) {
            if (!ctx_tgt) {
                throw std::runtime_error("DFlash2: ctx_tgt is null while reading device layer inputs");
            }
            if (static_cast<uint64_t>(row_offset_local) + static_cast<uint64_t>(n_inject) >
                static_cast<uint64_t>(tgt_n_batch_)) {
                throw std::runtime_error(
                    "DFlash2: local device extraction range [" + std::to_string(row_offset_local) + ".." +
                    std::to_string(row_offset_local + n_inject) + ") exceeds target n_batch (" +
                    std::to_string(tgt_n_batch_) + "); pass per-chunk calls to on_prefill_chunk");
            }

            // Remove any existing draft KV at >= pos0 before injecting verified target features.
            trim_dft_kv(seq_id, pos0);
            if (desynced_) {
                return;
            }

            const uint32_t chunk_cap = (std::max)(1u, dft_n_ubatch_);
            for (uint32_t off = 0; off < n_inject; off += chunk_cap) {
                const uint32_t n_chunk = (std::min)(chunk_cap, n_inject - off);
                llama_batch_ext_clear(batch_inject_.get());
                for (uint32_t i = 0; i < n_chunk; ++i) {
                    const int32_t dev_row = static_cast<int32_t>(row_offset_local + off + i);
                    const int32_t idx =
                        llama_batch_ext_add_embd_row(batch_inject_.get(), seq_id, dev_row);
                    if (idx < 0) {
                        throw std::runtime_error(
                            "DFlash2: llama_batch_ext_add_embd_row failed (" +
                            std::to_string(idx) + ")");
                    }
                    const llama_pos p = static_cast<llama_pos>(pos0 + off + i);
                    // Supply 4-element M-RoPE position [p, p, p, 0]; 1D RoPE models read pos_arr[0].
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    if (!llama_batch_ext_set_pos(batch_inject_.get(), idx, pos_arr)) {
                        throw std::runtime_error("DFlash2: llama_batch_ext_set_pos (inject dev) failed");
                    }
                    llama_batch_ext_set_output_logits(batch_inject_.get(), idx, false);
                }

                const int32_t rc =
                    llama_process(ctx_dft_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_inject_.get());
                if (rc != 0) {
                    throw std::runtime_error(
                        "DFlash2: llama_process(inject dev) failed with code " + std::to_string(rc));
                }
            }
            return;
        }

        const size_t n_layers = target_lids_.size();
        std::vector<const float*> layer_ptrs(n_layers, nullptr);
        for (size_t k = 0; k < n_layers; ++k) {
            layer_ptrs[k] = resolve_layer_source(
                ctx_tgt, k, row_offset_local, row_offset_remote,
                n_inject, expected_remote_rows, remote_taps, n_remote_taps,
                local_taps, n_local_taps);
        }

        // Remove any existing draft KV at >= pos0 before injecting verified target features.
        trim_dft_kv(seq_id, pos0);
        if (desynced_) {
            return;
        }

        const uint32_t chunk_cap = (std::max)(1u, dft_n_ubatch_);
        const size_t embd_tgt_sz = static_cast<size_t>(n_embd_tgt_);
        const size_t embd_enc_sz = static_cast<size_t>(n_embd_enc_);
        const size_t row_bytes = embd_tgt_sz * sizeof(float);

        for (uint32_t off = 0; off < n_inject; off += chunk_cap) {
            const uint32_t n_chunk = (std::min)(chunk_cap, n_inject - off);
            features_buf_.resize(static_cast<size_t>(n_chunk) * embd_enc_sz);

            // Concatenate [n_target_layers * n_embd] per token in exact target_layer_ids order.
            for (size_t k = 0; k < n_layers; ++k) {
                const float* src_layer = layer_ptrs[k];
                for (uint32_t i = 0; i < n_chunk; ++i) {
                    float* dst = features_buf_.data() +
                                 static_cast<size_t>(i) * embd_enc_sz +
                                 k * embd_tgt_sz;
                    const float* src = src_layer + static_cast<size_t>(off + i) * embd_tgt_sz;
                    std::memcpy(dst, src, row_bytes);
                }
            }

            llama_batch_ext_clear(batch_inject_.get());
            for (uint32_t i = 0; i < n_chunk; ++i) {
                const llama_embd embd{
                    features_buf_.data() + static_cast<size_t>(i) * embd_enc_sz,
                    1,
                    embd_enc_sz,
                };
                const int32_t idx = llama_batch_ext_add_embd(batch_inject_.get(), seq_id, embd);
                if (idx < 0) {
                    throw std::runtime_error(
                        "DFlash2: llama_batch_ext_add_embd failed (" + std::to_string(idx) + ")");
                }
                const llama_pos p = static_cast<llama_pos>(pos0 + off + i);
                // Supply 4-element M-RoPE position [p, p, p, 0]; 1D RoPE models read pos_arr[0].
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                if (!llama_batch_ext_set_pos(batch_inject_.get(), idx, pos_arr)) {
                    throw std::runtime_error("DFlash2: llama_batch_ext_set_pos (inject) failed");
                }
                llama_batch_ext_set_output_logits(batch_inject_.get(), idx, false);
            }

            const int32_t rc =
                llama_process(ctx_dft_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_inject_.get());
            if (rc != 0) {
                throw std::runtime_error(
                    "DFlash2: llama_process(inject) failed with code " + std::to_string(rc));
            }
        }
    }

    void read_dflash2_lattice(uint32_t n_block_tokens,
                              const std::function<bool(llama_token)>& is_eos,
                              std::vector<uint32_t>& out_next_window) const {
        const float* lattice = llama_get_embeddings_nextn(ctx_dft_.get());
        if (!lattice || selector_top_k_ <= 0) {
            return;
        }

        const int32_t top_k = selector_top_k_;
        const size_t stride = static_cast<size_t>(n_embd_dec_);
        int32_t predecessor = 0;

        for (uint32_t i = 1; i < n_block_tokens; ++i) {
            const float* row = lattice + static_cast<size_t>(i) * stride;
            const float* scores =
                row + static_cast<size_t>(top_k) +
                static_cast<size_t>(predecessor) * static_cast<size_t>(top_k);

            int32_t best_k = -1;
            float max_s = -std::numeric_limits<float>::infinity();
            for (int32_t k = 0; k < top_k; ++k) {
                const float s = scores[k];
                if (!std::isnan(s) && s > max_s) {
                    max_s = s;
                    best_k = k;
                }
            }
            if (best_k < 0 || !std::isfinite(max_s)) {
                break;
            }
            predecessor = best_k;

            if (draft_p_min_ > 0.0f) {
                double sum = 0.0;
                const double max_d = static_cast<double>(max_s);
                for (int32_t k = 0; k < top_k; ++k) {
                    const float s = scores[k];
                    if (std::isfinite(s)) {
                        const double d = static_cast<double>(s) - max_d;
                        if (d > -80.0) {
                            sum += std::exp(d);
                        }
                    }
                }
                if (!(sum > 0.0) || !std::isfinite(sum) ||
                    (1.0 / sum) < static_cast<double>(draft_p_min_)) {
                    break;
                }
            }

            const float raw_tok = row[predecessor];
            if (!std::isfinite(raw_tok)) {
                break;
            }
            const long long tok_ll = std::llround(static_cast<double>(raw_tok));
            if (tok_ll < 0 || tok_ll >= static_cast<long long>(n_vocab_tgt_)) {
                break;
            }
            const llama_token tok = static_cast<llama_token>(tok_ll);
            out_next_window.push_back(static_cast<uint32_t>(tok));
            if (is_eos && is_eos(tok)) {
                break;
            }
        }
    }

    void read_dflash1_logits(uint32_t n_block_tokens,
                             const std::function<bool(llama_token)>& is_eos,
                             std::vector<uint32_t>& out_next_window) const {
        for (uint32_t i = 1; i < n_block_tokens; ++i) {
            const float* logits = llama_get_logits_ith(ctx_dft_.get(), static_cast<int32_t>(i));
            llama_token tok = -1;
            float prob = 0.0f;
            if (!accord_llama_wrapper::select_top1_with_prob(logits, n_vocab_dft_, tok, prob, draft_p_min_)) {
                break;
            }
            if (tok < 0 || tok >= n_vocab_tgt_ || prob < draft_p_min_) {
                break;
            }
            out_next_window.push_back(static_cast<uint32_t>(tok));
            if (is_eos && is_eos(tok)) {
                break;
            }
        }
    }

    // Declaration order guarantees destruction order: batch_* -> ctx_dft_ -> model_dft_.
    llama_context* tgt_ctx_ = nullptr;
    detail::ModelPtr model_dft_;
    detail::ContextPtr ctx_dft_;
    detail::BatchExtPtr batch_inject_;
    detail::BatchExtPtr batch_draft_;

    bool active_ = false;
    bool use_dev_features_ = false;
    llama_dflash_variant variant_ = LLAMA_DFLASH_VARIANT_NONE;
    int32_t stage_lo_ = 0;
    int32_t stage_hi_ = 0;
    int32_t n_embd_tgt_ = 0;
    int32_t n_embd_dec_ = 0;
    int32_t n_embd_enc_ = 0;
    int32_t n_vocab_tgt_ = 0;
    int32_t n_vocab_dft_ = 0;
    int32_t block_size_ = 0;
    llama_token mask_token_id_ = -1;
    int32_t selector_top_k_ = 0;
    int draft_max_ = 0;
    float draft_p_min_ = 0.05f;
    uint32_t max_window_ = 16;
    uint32_t tgt_n_batch_ = 0;
    uint32_t dft_n_ctx_ = 0;
    uint32_t dft_n_ubatch_ = 0;

    std::vector<uint32_t> target_lids_;         // 1-based layer_inp indices for llama_set/get_embeddings_layer_inp
    std::vector<uint32_t> required_layer_ids_;  // 0-based post-layer IDs (lid - 1) for TapOrder::PostLayer
    std::vector<uint32_t> local_target_lids_;   // Unique 1-based layer_inp indices owned by this local stage
    std::vector<bool> is_local_lid_;
    bool has_local_layers_ = false;
    bool has_remote_layers_ = false;

    uint32_t dft_pos_ = 0;
    uint32_t last_prefill_end_pos_ = 0;
    bool desynced_ = false;
    std::vector<float> features_buf_;
};

}  // namespace accord_llama_dflash2
