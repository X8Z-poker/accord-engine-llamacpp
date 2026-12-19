// tools/accord-worker/acrd_ext_mtp.hpp
//
// Standalone companion external MTP (NextN) speculative drafter for
// `accord-engine-llamacpp` (MIT License).
//
// Loads a standalone external MTP GGUF (`mparams.load_mtp = true`,
// `LLAMA_CONTEXT_TYPE_MTP`), drives `ctx_dft` in lockstep with `ctx_tgt`
// across prefill chunks, verification/rollback windows, FinalizeTurn,
// ResetSession, and SaveState/RestoreState, and supports single-head,
// chained multi-head, shared-memory, and `d2t` trimmed-vocab MTP files.
#pragma once

#include "acrd_wrapper.hpp"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace accord_llama_ext_mtp {

struct ExtMtpConfig {
    std::string draft_model_path;
    int draft_max = 0;                 // 0 = auto (min(max_window - 1, 4))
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
};

struct ExtMtpSnap {
    std::vector<uint8_t> dft_kv_state;
    std::vector<float> pending_h;
    std::vector<llama_token> committed_tokens;
    bool desynced = false;
    bool valid = false;
};

namespace detail {

struct GgufDeleter {
    void operator()(gguf_context* c) const noexcept {
        if (c) gguf_free(c);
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

inline std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

inline bool read_gguf_str_opt(const gguf_context* ctx, const char* key, std::string& out) {
    out.clear();
    if (!ctx || !key) return false;
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_STRING) {
        return false;
    }
    const char* val = gguf_get_val_str(ctx, kid);
    if (!val) return false;
    out.assign(val);
    return true;
}

inline bool read_gguf_u64_opt(const gguf_context* ctx, const char* key, uint64_t& out) {
    out = 0;
    if (!ctx || !key) return false;
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) return false;
    switch (gguf_get_kv_type(ctx, kid)) {
    case GGUF_TYPE_UINT8:
        out = static_cast<uint64_t>(gguf_get_val_u8(ctx, kid));
        return true;
    case GGUF_TYPE_INT8: {
        const int8_t v = gguf_get_val_i8(ctx, kid);
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    case GGUF_TYPE_UINT16:
        out = static_cast<uint64_t>(gguf_get_val_u16(ctx, kid));
        return true;
    case GGUF_TYPE_INT16: {
        const int16_t v = gguf_get_val_i16(ctx, kid);
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    case GGUF_TYPE_UINT32:
        out = static_cast<uint64_t>(gguf_get_val_u32(ctx, kid));
        return true;
    case GGUF_TYPE_INT32: {
        const int32_t v = gguf_get_val_i32(ctx, kid);
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    case GGUF_TYPE_UINT64:
        out = gguf_get_val_u64(ctx, kid);
        return true;
    case GGUF_TYPE_INT64: {
        const int64_t v = gguf_get_val_i64(ctx, kid);
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    default:
        return false;
    }
}

inline bool starts_with(const char* str, const char* prefix) noexcept {
    if (!str || !prefix) return false;
    const size_t n = std::strlen(prefix);
    return std::strncmp(str, prefix, n) == 0;
}

inline bool is_blk_nextn_tensor(const char* name, const char* suffix) noexcept {
    if (!name || !suffix || !starts_with(name, "blk.")) return false;
    const char* p = name + 4;
    if (*p < '0' || *p > '9') return false;
    while (*p >= '0' && *p <= '9') {
        ++p;
    }
    if (*p != '.') return false;
    ++p;
    return std::strcmp(p, suffix) == 0;
}

struct GgufMtpProbe {
    bool valid = false;
    std::string arch;
    std::string arch_lower;
    bool is_dflash_or_eagle = false;
    bool is_gemma4_assistant = false;
    uint64_t block_count = 0;
    uint64_t n_layer_nextn = 0;
    bool has_eh_proj = false;
    bool has_nextn_tensor = false;
    bool has_trunk_layer0 = false;
    bool has_tok_embd = false;
    bool has_output_norm = false;
    bool has_output_head = false;
    bool has_d2t = false;
    int64_t d2t_size = 0;
    ggml_type d2t_type = GGML_TYPE_COUNT;
    int64_t output_head_rows = 0;
    int64_t shared_head_rows = 0;
};

inline GgufMtpProbe probe_gguf_mtp(const std::string& path) {
    GgufMtpProbe info;
    if (path.empty()) return info;

    gguf_init_params gp = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };
    GgufPtr ctx(gguf_init_from_file(path.c_str(), gp));
    if (!ctx) return info;

    info.valid = true;
    read_gguf_str_opt(ctx.get(), "general.architecture", info.arch);
    info.arch_lower = to_lower_ascii(info.arch);

    if (info.arch_lower == "dflash" || info.arch_lower == "dflash2" ||
        info.arch_lower == "dspark" || info.arch_lower == "lilicorr" ||
        info.arch_lower == "eagle3") {
        info.is_dflash_or_eagle = true;
    }
    if (info.arch_lower == "gemma4-assistant") {
        info.is_gemma4_assistant = true;
    }

    if (!info.arch.empty()) {
        read_gguf_u64_opt(ctx.get(), (info.arch + ".block_count").c_str(), info.block_count);
        read_gguf_u64_opt(ctx.get(), (info.arch + ".nextn_predict_layers").c_str(), info.n_layer_nextn);
    }

    const int64_t n_tensors = gguf_get_n_tensors(ctx.get());
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* name = gguf_get_tensor_name(ctx.get(), i);
        if (!name || name[0] == '\0') continue;

        if (is_blk_nextn_tensor(name, "nextn.eh_proj.weight") ||
            std::strstr(name, ".nextn.eh_proj") != nullptr) {
            info.has_eh_proj = true;
            info.has_nextn_tensor = true;
        } else if (std::strstr(name, ".nextn.") != nullptr ||
                   starts_with(name, "nextn.") ||
                   starts_with(name, "mtp.")) {
            info.has_nextn_tensor = true;
        }

        if (starts_with(name, "blk.0.") && std::strstr(name, ".nextn.") == nullptr) {
            info.has_trunk_layer0 = true;
        }

        if (std::strcmp(name, "token_embd.weight") == 0) {
            info.has_tok_embd = true;
            info.has_output_head = true;  // tied-embedding fallback
        } else if (is_blk_nextn_tensor(name, "nextn.embed_tokens.weight")) {
            info.has_tok_embd = true;
        }

        if (std::strcmp(name, "output_norm.weight") == 0 ||
            is_blk_nextn_tensor(name, "nextn.shared_head_norm.weight") ||
            is_blk_nextn_tensor(name, "nextn.hc_head_norm.weight")) {
            info.has_output_norm = true;
        }

        if (std::strcmp(name, "output.weight") == 0) {
            info.has_output_head = true;
            const int64_t* ne = gguf_get_tensor_ne(ctx.get(), i);
            if (ne) info.output_head_rows = ne[1];
        } else if (is_blk_nextn_tensor(name, "nextn.shared_head_head.weight")) {
            info.has_output_head = true;
            const int64_t* ne = gguf_get_tensor_ne(ctx.get(), i);
            if (ne) info.shared_head_rows = ne[1];
        } else if (std::strcmp(name, "d2t") == 0) {
            info.has_d2t = true;
            const int64_t* ne = gguf_get_tensor_ne(ctx.get(), i);
            const bool is_1d = ne && ne[0] > 0 && ne[1] == 1 && ne[2] == 1 && ne[3] == 1;
            info.d2t_size = is_1d ? ne[0] : 0;
            info.d2t_type = gguf_get_tensor_type(ctx.get(), i);
        }
    }

    return info;
}

inline bool check_vocabs_compatible(const llama_model* model_tgt,
                                    const llama_model* model_dft,
                                    std::string& reason_out) {
    constexpr int32_t kMaxVocabDiff = 128;
    constexpr int32_t kStartTokenId = 5;

    const llama_vocab* v_tgt = model_tgt ? llama_model_get_vocab(model_tgt) : nullptr;
    const llama_vocab* v_dft = model_dft ? llama_model_get_vocab(model_dft) : nullptr;
    if (!v_tgt || !v_dft) {
        reason_out = "missing target or external MTP vocabulary";
        return false;
    }

    const auto type_tgt = llama_vocab_type(v_tgt);
    const auto type_dft = llama_vocab_type(v_dft);
    if (type_tgt != type_dft) {
        reason_out = "vocab type mismatch (target=" + std::to_string(static_cast<int>(type_tgt)) +
                     ", draft=" + std::to_string(static_cast<int>(type_dft)) + ")";
        return false;
    }

    if (llama_vocab_get_add_bos(v_tgt) != llama_vocab_get_add_bos(v_dft) ||
        (llama_vocab_get_add_bos(v_tgt) && llama_vocab_bos(v_tgt) != llama_vocab_bos(v_dft))) {
        reason_out = "BOS token configuration mismatch";
        return false;
    }

    if (llama_vocab_get_add_eos(v_tgt) != llama_vocab_get_add_eos(v_dft) ||
        (llama_vocab_get_add_eos(v_tgt) && llama_vocab_eos(v_tgt) != llama_vocab_eos(v_dft))) {
        reason_out = "EOS token configuration mismatch";
        return false;
    }

    const int32_t n_tgt = llama_vocab_n_tokens(v_tgt);
    const int32_t n_dft = llama_vocab_n_tokens(v_dft);
    const int32_t diff = (n_tgt > n_dft) ? (n_tgt - n_dft) : (n_dft - n_tgt);
    if (diff > kMaxVocabDiff) {
        reason_out = "vocab size mismatch (target=" + std::to_string(n_tgt) +
                     ", draft=" + std::to_string(n_dft) + ")";
        return false;
    }

    const int32_t check_end = (std::min)(n_tgt, n_dft);
    for (int32_t i = kStartTokenId; i < check_end; ++i) {
        const char* t_tgt = llama_vocab_get_text(v_tgt, i);
        const char* t_dft = llama_vocab_get_text(v_dft, i);
        if ((t_tgt == nullptr) != (t_dft == nullptr) ||
            (t_tgt != nullptr && std::strcmp(t_tgt, t_dft) != 0)) {
            reason_out = "vocab token text mismatch at id " + std::to_string(i);
            return false;
        }
    }

    return true;
}

}  // namespace detail

// Lightweight GGUF header probe: returns true if `path` is a companion external MTP GGUF
// (contains `blk.<N>.nextn.eh_proj.weight` or `nextn_predict_layers > 0` without full trunk,
// or is an upstream standalone MTP model loadable with `load_mtp = true`).
inline bool is_external_mtp_gguf(const std::string& path) {
    const detail::GgufMtpProbe info = detail::probe_gguf_mtp(path);
    if (!info.valid || info.is_dflash_or_eagle) {
        return false;
    }
    if (info.is_gemma4_assistant) {
        return info.n_layer_nextn > 0 || info.has_nextn_tensor;
    }
    const bool no_trunk = !info.has_trunk_layer0 ||
                          (info.block_count > 0 && info.n_layer_nextn >= info.block_count);
    if (info.has_nextn_tensor && no_trunk) {
        return true;
    }
    if (info.n_layer_nextn > 0 && !info.has_trunk_layer0) {
        return true;
    }
    return false;
}

class ExtMtpDrafter {
public:
    ExtMtpDrafter() = default;
    ~ExtMtpDrafter() {
        reset_members();
    }

    ExtMtpDrafter(const ExtMtpDrafter&) = delete;
    ExtMtpDrafter& operator=(const ExtMtpDrafter&) = delete;

    // Load companion external MTP GGUF (`mparams.load_mtp = true`, `LLAMA_CONTEXT_TYPE_MTP`),
    // enable `llama_set_embeddings_nextn(ctx_tgt, true, false)` on target context,
    // verify dimension match (`llama_model_n_embd_out(model_tgt)` vs external MTP expected hidden width).
    void init(const ExtMtpConfig& cfg, const llama_model* model_tgt, llama_context* ctx_tgt) {
        reset_members();

        if (!model_tgt || !ctx_tgt) {
            throw std::runtime_error("ExtMtpDrafter::init requires non-null target model and context");
        }
        if (cfg.draft_model_path.empty()) {
            throw std::runtime_error("ExtMtpDrafter::init requires a non-empty --draft-model path");
        }

        // Pre-validate GGUF header and tensor layout to fail fast with actionable messages
        // before llama.cpp graph construction can hit an internal GGML_ASSERT.
        const detail::GgufMtpProbe probe = detail::probe_gguf_mtp(cfg.draft_model_path);
        if (!probe.valid) {
            throw std::runtime_error("failed to read external MTP GGUF header: " + cfg.draft_model_path);
        }
        if (probe.is_dflash_or_eagle) {
            throw std::runtime_error(
                "external MTP drafter does not accept architecture '" + probe.arch +
                "' (use the matching DFlash/DFlash2 drafter): " + cfg.draft_model_path);
        }
        if (probe.n_layer_nextn == 0) {
            throw std::runtime_error(
                "external MTP GGUF declares 0 nextn_predict_layers: " + cfg.draft_model_path);
        }

        if (!probe.is_gemma4_assistant) {
            if (!probe.has_nextn_tensor) {
                throw std::runtime_error(
                    "external MTP GGUF contains no NextN/MTP weight tensors (expected "
                    "blk.<N>.nextn.eh_proj.weight): " + cfg.draft_model_path);
            }
            if (!probe.has_tok_embd) {
                throw std::runtime_error(
                    "external MTP GGUF omits token_embd.weight and nextn.embed_tokens.weight; "
                    "upstream llama.cpp standalone MTP requires token embeddings inside the "
                    "companion MTP GGUF: " + cfg.draft_model_path);
            }
            if (!probe.has_output_norm) {
                throw std::runtime_error(
                    "external MTP GGUF omits output_norm.weight / nextn.shared_head_norm.weight / "
                    "nextn.hc_head_norm.weight: " + cfg.draft_model_path);
            }
            if (!probe.has_output_head) {
                throw std::runtime_error(
                    "external MTP GGUF omits LM head (output.weight / nextn.shared_head_head.weight / "
                    "token_embd.weight): " + cfg.draft_model_path);
            }
            if (probe.has_d2t) {
                if (probe.d2t_size <= 0 || probe.d2t_type != GGML_TYPE_I32) {
                    throw std::runtime_error(
                        "external MTP GGUF has invalid d2t tensor (expected 1D I32 with size > 0): " +
                        cfg.draft_model_path);
                }
                const int64_t selected_head_rows =
                    (probe.shared_head_rows > 0) ? probe.shared_head_rows : probe.output_head_rows;
                if (selected_head_rows <= 0 || selected_head_rows != probe.d2t_size) {
                    throw std::runtime_error(
                        "external MTP GGUF d2t length (" + std::to_string(probe.d2t_size) +
                        ") does not match LM head output rows (" + std::to_string(selected_head_rows) +
                        "): " + cfg.draft_model_path);
                }
            }
        } else {
            char tgt_arch_buf[64] = {};
            const int32_t arch_len = llama_model_meta_val_str(
                model_tgt, "general.architecture", tgt_arch_buf, sizeof(tgt_arch_buf));
            const std::string tgt_arch = (arch_len > 0)
                ? detail::to_lower_ascii(std::string(tgt_arch_buf, static_cast<size_t>(arch_len)))
                : std::string();
            if (tgt_arch != "gemma4") {
                throw std::runtime_error(
                    "gemma4-assistant external MTP requires a gemma4 target model (got '" +
                    tgt_arch + "')");
            }
            if (llama_get_memory(ctx_tgt) == nullptr) {
                throw std::runtime_error(
                    "gemma4-assistant external MTP requires shared target KV cache and is unsupported in --head-output mode");
            }
        }

        const int eff_ngl = (cfg.draft_ngl >= 0) ? cfg.draft_ngl : (cfg.is_cpu_only ? 0 : 999);
        const bool use_gpu = (!cfg.is_cpu_only && eff_ngl > 0 && cfg.primary_gpu_dev != nullptr);

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { use_gpu ? cfg.primary_gpu_dev : nullptr, nullptr };
        mp.devices = devs;
        mp.main_gpu = 0;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = use_gpu ? eff_ngl : 0;
        mp.load_mtp = true;

        detail::ModelPtr dmodel;
        try {
            dmodel.reset(llama_model_load_from_file(cfg.draft_model_path.c_str(), mp));
        } catch (const std::exception& e) {
            throw std::runtime_error(
                std::string("failed to load external MTP GGUF (") + cfg.draft_model_path + "): " + e.what());
        }
        if (!dmodel) {
            throw std::runtime_error(
                "failed to load external MTP GGUF with load_mtp=true: " + cfg.draft_model_path);
        }

        const int32_t n_mtp_layers = llama_model_n_layer_nextn(dmodel.get());
        if (n_mtp_layers <= 0) {
            throw std::runtime_error(
                "loaded external MTP GGUF reports 0 nextn layers: " + cfg.draft_model_path);
        }

        // Verify hidden-state width compatibility before allocating context/graph.
        const int32_t tgt_n_embd_out = llama_model_n_embd_out(model_tgt);
        const int32_t dft_n_embd_out = llama_model_n_embd_out(dmodel.get());
        if (tgt_n_embd_out <= 0 || dft_n_embd_out <= 0 || tgt_n_embd_out != dft_n_embd_out) {
            throw std::runtime_error(
                "external MTP hidden width mismatch: target h_nextn width=" +
                std::to_string(tgt_n_embd_out) + ", external MTP width=" +
                std::to_string(dft_n_embd_out) + " (" + cfg.draft_model_path + ")");
        }

        std::string vocab_reason;
        if (!detail::check_vocabs_compatible(model_tgt, dmodel.get(), vocab_reason)) {
            throw std::runtime_error(
                "external MTP vocabulary incompatible with target model: " + vocab_reason);
        }

        const llama_vocab* v_tgt = llama_model_get_vocab(model_tgt);
        const llama_vocab* v_dft = llama_model_get_vocab(dmodel.get());
        const int32_t tgt_n_vocab = v_tgt ? llama_vocab_n_tokens(v_tgt) : 0;
        const int32_t dft_n_vocab = v_dft ? llama_vocab_n_tokens(v_dft) : 0;
        if (tgt_n_vocab <= 0 || dft_n_vocab <= 0) {
            throw std::runtime_error("external MTP or target model has empty vocabulary");
        }
        if (probe.has_d2t && probe.d2t_size > static_cast<int64_t>(dft_n_vocab)) {
            throw std::runtime_error(
                "external MTP d2t table size (" + std::to_string(probe.d2t_size) +
                ") exceeds draft vocab size (" + std::to_string(dft_n_vocab) + ")");
        }

        llama_context_params cp = llama_context_default_params();
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.n_ctx = llama_n_ctx(ctx_tgt);
        cp.n_batch = llama_n_batch(ctx_tgt);
        cp.n_ubatch = llama_n_ubatch(ctx_tgt);
        cp.n_seq_max = 1;
        cp.n_rs_seq = 0;
        cp.n_threads = (std::max)(1, cfg.n_threads);
        cp.n_threads_batch = (std::max)(1, cfg.n_threads_batch);
        cp.type_k = cfg.kv_type;
        cp.type_v = cfg.kv_type;
        cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.offload_kqv = use_gpu ? cfg.offload_kqv : false;
        cp.op_offload = cfg.op_offload;
        cp.flash_attn_type = cfg.flash_attn_type;
        cp.ctx_other = ctx_tgt;

        detail::ContextPtr dctx;
        try {
            dctx.reset(llama_init_from_model(dmodel.get(), cp));
        } catch (const std::exception& e) {
            throw std::runtime_error(
                std::string("failed to create external MTP context: ") + e.what());
        }
        if (!dctx) {
            throw std::runtime_error(
                "llama_init_from_model(LLAMA_CONTEXT_TYPE_MTP) returned null for: " +
                cfg.draft_model_path);
        }

        detail::BatchExtPtr dbatch(llama_batch_ext_init(dctx.get()));
        if (!dbatch) {
            throw std::runtime_error("llama_batch_ext_init failed for external MTP context");
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked=*/false);
        llama_set_embeddings_nextn(dctx.get(), true, /*masked=*/true);

        const bool is_mem_shared = (llama_get_ctx_other(dctx.get()) == ctx_tgt);
        const bool chain_heads = (n_mtp_layers > 1 && !is_mem_shared);
        const char* mtp_dev_env = std::getenv("ACCORD_MTP_DEV");
        const bool mtp_dev_env_allow = (mtp_dev_env == nullptr || std::atoi(mtp_dev_env) != 0);
        bool dev_rows = false;
        if (accord_llama_wrapper::can_use_mtp_dev_rows(
                cfg.is_cpu_only,
                cfg.is_multi_device,
                is_mem_shared,
                chain_heads,
                cfg.target_on_gpu,
                use_gpu,
                mtp_dev_env_allow)) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) &&
                       llama_set_ctx_state_src(dctx.get(), ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(dctx.get(), nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }

        tgt_ctx_ = ctx_tgt;
        dft_model_ = std::move(dmodel);
        dft_ctx_ = std::move(dctx);
        dft_batch_ = std::move(dbatch);
        n_embd_state_ = dft_n_embd_out;
        n_mtp_layers_ = n_mtp_layers;
        tgt_n_vocab_ = tgt_n_vocab;
        dft_n_vocab_ = dft_n_vocab;
        tgt_n_batch_ = (std::max)(1u, llama_n_batch(ctx_tgt));
        tgt_n_seq_max_ = (std::max)(1u, llama_n_seq_max(ctx_tgt));
        dft_n_ctx_ = llama_n_ctx_seq(dft_ctx_.get());
        dft_n_batch_ = (std::max)(1u, llama_n_batch(dft_ctx_.get()));
        max_window_ = std::clamp<uint32_t>(cfg.max_window, 1u, 16u);
        draft_max_ = cfg.draft_max;
        draft_p_min_ = std::clamp(cfg.draft_p_min, 0.0f, 1.0f);
        is_mem_shared_ = is_mem_shared;
        chain_heads_ = chain_heads;
        dev_rows_ = dev_rows;
        desynced_ = false;
        pending_h_.assign(static_cast<size_t>(n_embd_state_), 0.0f);
        committed_tokens_.clear();
        last_chunk_verify_h_.clear();
        last_chunk_pos0_ = 0;
        last_chunk_len_ = 0;
        last_chunk_valid_ = false;
        chain_h_.clear();
        step_h_.clear();
        active_ = true;
    }

    bool active() const noexcept {
        return active_ && dft_model_ != nullptr && dft_ctx_ != nullptr && dft_batch_ != nullptr;
    }

    bool uses_dev_rows() const noexcept { return dev_rows_; }

    void on_prefill_chunk(llama_context* ctx_tgt,
                          llama_seq_id seq_id,
                          uint32_t pos0,
                          uint32_t n_tokens,
                          const uint32_t* token_ids) {
        if (!active() || !ctx_tgt || n_tokens == 0) return;

        if (pos0 == 0) {
            begin_new_sequence(seq_id);
        }
        if (desynced_) return;

        const auto plan = accord_llama_wrapper::plan_mtp_deferred_decode(
            pos0, n_tokens, n_tokens, dft_n_ctx_, tgt_n_batch_, tgt_n_seq_max_, seq_id, dev_rows_);
        if (!token_ids || !plan.valid || (dev_rows_ && !plan.use_dev_rows)) {
            mark_desynced();
            return;
        }

        const size_t row_floats = static_cast<size_t>(n_embd_state_);
        const size_t row_bytes = row_floats * sizeof(float);

        if (plan.use_dev_rows) {
            if (!is_mem_shared_) {
                if (!feed_verified_rows_dev(ctx_tgt, seq_id, pos0, n_tokens, token_ids, plan.pending_dev_slot)) {
                    mark_desynced();
                    return;
                }
            }
            if (!llama_get_embeddings_nextn_rows(ctx_tgt, plan.next_pending_row, 1, pending_h_.data())) {
                mark_desynced();
                return;
            }
            last_chunk_verify_h_.clear();
            last_chunk_pos0_ = pos0;
            last_chunk_len_ = n_tokens;
            last_chunk_valid_ = true;
            update_committed_tokens(pos0, n_tokens, token_ids);
            return;
        }

        const float* h_tgt = llama_get_embeddings_nextn(ctx_tgt);
        if (!h_tgt) {
            mark_desynced();
            return;
        }

        if (!is_mem_shared_) {
            if (!feed_verified_rows(seq_id, pos0, n_tokens, token_ids, h_tgt)) {
                mark_desynced();
                return;
            }
        }

        last_chunk_verify_h_.resize(static_cast<size_t>(n_tokens) * row_floats);
        std::memcpy(last_chunk_verify_h_.data(), h_tgt, static_cast<size_t>(n_tokens) * row_bytes);
        last_chunk_pos0_ = pos0;
        last_chunk_len_ = n_tokens;
        last_chunk_valid_ = true;

        std::memcpy(pending_h_.data(),
                    last_chunk_verify_h_.data() + static_cast<size_t>(n_tokens - 1) * row_floats,
                    row_bytes);
        update_committed_tokens(pos0, n_tokens, token_ids);
    }

    void on_verify_and_propose(llama_context* ctx_tgt,
                               llama_seq_id seq_id,
                               uint32_t pos0,
                               uint32_t n_eval_tokens,
                               uint32_t kept,
                               const uint32_t* eval_token_ids,
                               llama_token bonus,
                               uint32_t max_draft_tokens,
                               const std::function<bool(llama_token)>& is_eos,
                               std::vector<uint32_t>& out_next_window) {
        if (!active() || !ctx_tgt) return;

        if (n_eval_tokens == 0 || kept == 0 || kept > n_eval_tokens) {
            mark_desynced();
            return;
        }

        const uint64_t committed_end64 = static_cast<uint64_t>(pos0) + static_cast<uint64_t>(kept);
        if (committed_end64 > static_cast<uint64_t>(dft_n_ctx_)) {
            mark_desynced();
            return;
        }
        const uint32_t committed_end = static_cast<uint32_t>(committed_end64);
        const size_t row_floats = static_cast<size_t>(n_embd_state_);
        const size_t row_bytes = row_floats * sizeof(float);

        // Support both calling patterns:
        //   (a) on_prefill_chunk already fed the tail ending at pos0 + n_eval_tokens;
        //   (b) on_verify_and_propose directly consumes ctx_tgt's just-decoded h_nextn rows
        //       for ONLY the accepted [0..kept) tokens.
        const uint64_t eval_end64 = static_cast<uint64_t>(pos0) + static_cast<uint64_t>(n_eval_tokens);
        const uint64_t last_end64 =
            static_cast<uint64_t>(last_chunk_pos0_) + static_cast<uint64_t>(last_chunk_len_);
        const bool already_fed =
            last_chunk_valid_ &&
            eval_end64 == last_end64 &&
            committed_end > last_chunk_pos0_ &&
            committed_end <= static_cast<uint32_t>(last_end64);

        if (already_fed) {
            last_chunk_valid_ = false;
            if (!desynced_) {
                const uint32_t idx_in_last = (committed_end - 1u) - last_chunk_pos0_;
                if (idx_in_last < last_chunk_len_) {
                    if (dev_rows_) {
                        if (idx_in_last != last_chunk_len_ - 1u &&
                            !llama_get_embeddings_nextn_rows(
                                ctx_tgt, static_cast<int64_t>(idx_in_last), 1, pending_h_.data())) {
                            mark_desynced();
                        }
                    } else {
                        std::memcpy(pending_h_.data(),
                                    last_chunk_verify_h_.data() + static_cast<size_t>(idx_in_last) * row_floats,
                                    row_bytes);
                    }
                } else {
                    mark_desynced();
                }
            }
            if (!is_mem_shared_ && !desynced_) {
                if (!trim_kv_from(seq_id, committed_end)) {
                    mark_desynced();
                }
            }
            if (committed_tokens_.size() > committed_end) {
                committed_tokens_.resize(committed_end);
            }
        } else {
            last_chunk_valid_ = false;
            if (pos0 == 0) {
                begin_new_sequence(seq_id);
            }
            if (!desynced_) {
                const auto plan = accord_llama_wrapper::plan_mtp_deferred_decode(
                    pos0, n_eval_tokens, kept, dft_n_ctx_, tgt_n_batch_, tgt_n_seq_max_, seq_id, dev_rows_);
                if (!eval_token_ids || !plan.valid || (dev_rows_ && !plan.use_dev_rows)) {
                    mark_desynced();
                } else if (plan.use_dev_rows) {
                    if (!is_mem_shared_) {
                        if (!feed_verified_rows_dev(
                                ctx_tgt, seq_id, pos0, plan.n_decode, eval_token_ids, plan.pending_dev_slot)) {
                            mark_desynced();
                        }
                    }
                    if (!desynced_) {
                        if (!llama_get_embeddings_nextn_rows(
                                ctx_tgt, plan.next_pending_row, 1, pending_h_.data())) {
                            mark_desynced();
                        } else {
                            update_committed_tokens(pos0, plan.n_decode, eval_token_ids);
                        }
                    }
                } else {
                    const float* h_tgt = llama_get_embeddings_nextn(ctx_tgt);
                    if (!h_tgt) {
                        mark_desynced();
                    } else {
                        if (!is_mem_shared_) {
                            if (!feed_verified_rows(seq_id, pos0, plan.n_decode, eval_token_ids, h_tgt)) {
                                mark_desynced();
                            }
                        }
                        if (!desynced_) {
                            std::memcpy(pending_h_.data(),
                                        h_tgt + static_cast<size_t>(plan.next_pending_row) * row_floats,
                                        row_bytes);
                            update_committed_tokens(pos0, plan.n_decode, eval_token_ids);
                        }
                    }
                }
            }
        }

        if (desynced_ || max_draft_tokens == 0) return;
        if (is_eos && is_eos(bonus)) return;

        const uint32_t k_draft = effective_draft_cap(max_draft_tokens);
        if (k_draft == 0) return;

        propose_tokens(seq_id, bonus, committed_end, k_draft, is_eos, out_next_window);
    }

    void on_finalize_turn(llama_context* ctx_tgt,
                          llama_seq_id seq_id,
                          uint32_t expected_pos,
                          uint32_t flushed_token,
                          bool flushed_one) {
        if (!active()) return;

        if (flushed_one) {
            const bool already_fed =
                last_chunk_valid_ &&
                last_chunk_pos0_ == expected_pos &&
                last_chunk_len_ == 1u;
            last_chunk_valid_ = false;
            if (already_fed) {
                return;
            }
            if (!ctx_tgt) {
                mark_desynced();
                return;
            }
            if (expected_pos == 0) {
                begin_new_sequence(seq_id);
            }
            if (desynced_) return;
            const auto plan = accord_llama_wrapper::plan_mtp_deferred_decode(
                expected_pos, 1u, 1u, dft_n_ctx_, tgt_n_batch_, tgt_n_seq_max_, seq_id, dev_rows_);
            if (!plan.valid || (dev_rows_ && !plan.use_dev_rows)) {
                mark_desynced();
                return;
            }
            const uint32_t tok = flushed_token;
            if (plan.use_dev_rows) {
                if (!is_mem_shared_) {
                    if (!feed_verified_rows_dev(ctx_tgt, seq_id, expected_pos, 1u, &tok, plan.pending_dev_slot)) {
                        mark_desynced();
                        return;
                    }
                }
                if (!llama_get_embeddings_nextn_rows(ctx_tgt, 0, 1, pending_h_.data())) {
                    mark_desynced();
                    return;
                }
                update_committed_tokens(expected_pos, 1u, &tok);
                return;
            }
            const float* h_tgt = llama_get_embeddings_nextn(ctx_tgt);
            if (!h_tgt) {
                mark_desynced();
                return;
            }
            if (!is_mem_shared_) {
                if (!feed_verified_rows(seq_id, expected_pos, 1u, &tok, h_tgt)) {
                    mark_desynced();
                    return;
                }
            }
            const size_t row_bytes = static_cast<size_t>(n_embd_state_) * sizeof(float);
            std::memcpy(pending_h_.data(), h_tgt, row_bytes);
            update_committed_tokens(expected_pos, 1u, &tok);
            return;
        }

        // Not flushing a new token: roll back any KV at >= expected_pos.
        const uint64_t last_end64 =
            static_cast<uint64_t>(last_chunk_pos0_) + static_cast<uint64_t>(last_chunk_len_);
        bool recovered_pending = false;
        if (!is_mem_shared_) {
            llama_memory_t mem = llama_get_memory(dft_ctx_.get());
            if (mem) {
                const llama_pos cur_max = llama_memory_seq_pos_max(mem, seq_id);
                if (cur_max >= static_cast<llama_pos>(expected_pos)) {
                    if (!llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(expected_pos), -1)) {
                        mark_desynced();
                    } else if (expected_pos == 0) {
                        std::fill(pending_h_.begin(), pending_h_.end(), 0.0f);
                        recovered_pending = true;
                    } else if (last_chunk_valid_ &&
                               expected_pos > last_chunk_pos0_ &&
                               static_cast<uint64_t>(expected_pos) <= last_end64) {
                        const uint32_t idx = (expected_pos - 1u) - last_chunk_pos0_;
                        if (dev_rows_) {
                            if (ctx_tgt &&
                                llama_get_embeddings_nextn_rows(
                                    ctx_tgt, static_cast<int64_t>(idx), 1, pending_h_.data())) {
                                recovered_pending = true;
                            }
                        } else {
                            const size_t row_floats = static_cast<size_t>(n_embd_state_);
                            std::memcpy(pending_h_.data(),
                                        last_chunk_verify_h_.data() + static_cast<size_t>(idx) * row_floats,
                                        row_floats * sizeof(float));
                            recovered_pending = true;
                        }
                    }
                    if (!recovered_pending && !desynced_) {
                        // Rolled back past previously committed tokens without cached h row.
                        mark_desynced();
                    }
                }
            }
        }
        last_chunk_valid_ = false;
        if (committed_tokens_.size() > expected_pos) {
            committed_tokens_.resize(expected_pos);
        }
    }

    void on_reset(llama_seq_id seq_id) {
        if (!active()) return;

        if (!is_mem_shared_ && dft_ctx_) {
            llama_memory_t mem = llama_get_memory(dft_ctx_.get());
            if (mem) {
                if (seq_id < 0) {
                    llama_memory_clear(mem, true);
                } else {
                    llama_memory_seq_rm(mem, seq_id, -1, -1);
                }
            }
        }
        std::fill(pending_h_.begin(), pending_h_.end(), 0.0f);
        committed_tokens_.clear();
        last_chunk_verify_h_.clear();
        last_chunk_pos0_ = 0;
        last_chunk_len_ = 0;
        last_chunk_valid_ = false;
        chain_h_.clear();
        step_h_.clear();
        desynced_ = false;
    }

    ExtMtpSnap save_snap(llama_seq_id seq_id) const {
        ExtMtpSnap snap;
        if (!active()) return snap;

        snap.pending_h = pending_h_;
        snap.committed_tokens = committed_tokens_;
        snap.desynced = desynced_;

        if (!is_mem_shared_ && !desynced_ && dft_ctx_) {
            llama_synchronize(dft_ctx_.get());
            const size_t need = llama_state_seq_get_size(dft_ctx_.get(), seq_id);
            if (need > 0) {
                snap.dft_kv_state.resize(need);
                const size_t written = llama_state_seq_get_data(
                    dft_ctx_.get(), snap.dft_kv_state.data(), snap.dft_kv_state.size(), seq_id);
                if (written > 0) {
                    snap.dft_kv_state.resize(written);
                } else {
                    snap.dft_kv_state.clear();
                    snap.desynced = true;
                }
            }
        }

        snap.valid = true;
        return snap;
    }

    void restore_snap(llama_seq_id seq_id, const ExtMtpSnap& snap) {
        if (!active()) return;

        last_chunk_valid_ = false;
        last_chunk_verify_h_.clear();
        last_chunk_pos0_ = 0;
        last_chunk_len_ = 0;

        if (!snap.valid || snap.pending_h.size() != pending_h_.size()) {
            if (!is_mem_shared_ && dft_ctx_) {
                llama_memory_t mem = llama_get_memory(dft_ctx_.get());
                if (mem) llama_memory_seq_rm(mem, seq_id, -1, -1);
            }
            std::fill(pending_h_.begin(), pending_h_.end(), 0.0f);
            committed_tokens_.clear();
            desynced_ = true;
            return;
        }

        pending_h_ = snap.pending_h;
        committed_tokens_ = snap.committed_tokens;
        desynced_ = snap.desynced;

        if (!is_mem_shared_ && dft_ctx_) {
            llama_memory_t mem = llama_get_memory(dft_ctx_.get());
            if (mem) {
                llama_memory_seq_rm(mem, seq_id, -1, -1);
            }
            if (!desynced_) {
                if (!snap.dft_kv_state.empty()) {
                    const size_t read = llama_state_seq_set_data(
                        dft_ctx_.get(), snap.dft_kv_state.data(), snap.dft_kv_state.size(), seq_id);
                    if (read == 0) {
                        if (mem) llama_memory_seq_rm(mem, seq_id, -1, -1);
                        desynced_ = true;
                    }
                } else if (!committed_tokens_.empty()) {
                    // Snapshot had non-empty committed history but no saved KV state.
                    desynced_ = true;
                }
            }
        }
    }

private:
    void reset_members() noexcept {
        active_ = false;
        const bool had_dev_rows = dev_rows_;
        llama_context* prev_tgt = tgt_ctx_;
        if (had_dev_rows && dft_ctx_) {
            llama_set_ctx_state_src(dft_ctx_.get(), nullptr);
        }
        dft_batch_.reset();
        dft_ctx_.reset();
        dft_model_.reset();
        if (had_dev_rows && prev_tgt) {
            llama_set_embeddings_nextn_dev(prev_tgt, false);
        }
        tgt_ctx_ = nullptr;
        n_embd_state_ = 0;
        n_mtp_layers_ = 1;
        tgt_n_vocab_ = 0;
        dft_n_vocab_ = 0;
        tgt_n_batch_ = 512;
        tgt_n_seq_max_ = 1;
        dft_n_ctx_ = 0;
        dft_n_batch_ = 512;
        max_window_ = 16;
        draft_max_ = 0;
        draft_p_min_ = 0.05f;
        is_mem_shared_ = false;
        chain_heads_ = false;
        dev_rows_ = false;
        desynced_ = false;
        pending_h_.clear();
        committed_tokens_.clear();
        last_chunk_verify_h_.clear();
        last_chunk_pos0_ = 0;
        last_chunk_len_ = 0;
        last_chunk_valid_ = false;
        chain_h_.clear();
        step_h_.clear();
    }

    void begin_new_sequence(llama_seq_id seq_id) {
        if (!is_mem_shared_ && dft_ctx_) {
            llama_memory_t mem = llama_get_memory(dft_ctx_.get());
            if (mem) {
                llama_memory_seq_rm(mem, seq_id, -1, -1);
            }
        }
        std::fill(pending_h_.begin(), pending_h_.end(), 0.0f);
        committed_tokens_.clear();
        last_chunk_valid_ = false;
        last_chunk_verify_h_.clear();
        desynced_ = false;
    }

    void mark_desynced() noexcept {
        desynced_ = true;
        last_chunk_valid_ = false;
    }

    uint32_t effective_draft_cap(uint32_t req_max_draft_tokens) const noexcept {
        if (!active() || max_window_ <= 1u || req_max_draft_tokens == 0u) return 0u;
        const uint32_t max_allowed = max_window_ - 1u;
        const uint32_t configured = (draft_max_ > 0)
            ? static_cast<uint32_t>(draft_max_)
            : (std::min)(max_allowed, 4u);
        uint32_t cap = (std::min)({ req_max_draft_tokens, max_allowed, configured });
        if (chain_heads_ && n_mtp_layers_ > 0) {
            cap = (std::min)(cap, static_cast<uint32_t>(n_mtp_layers_));
        }
        return cap;
    }

    bool trim_kv_from(llama_seq_id seq_id, uint32_t pos) noexcept {
        if (is_mem_shared_ || !dft_ctx_) return true;
        llama_memory_t mem = llama_get_memory(dft_ctx_.get());
        if (!mem) return true;
        if (llama_memory_seq_pos_max(mem, seq_id) >= static_cast<llama_pos>(pos)) {
            return llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(pos), -1);
        }
        return true;
    }

    void update_committed_tokens(uint32_t pos0, uint32_t n_tokens, const uint32_t* token_ids) {
        if (!token_ids || n_tokens == 0) return;
        if (committed_tokens_.size() > pos0) {
            committed_tokens_.resize(pos0);
        }
        if (committed_tokens_.size() == pos0) {
            committed_tokens_.reserve(static_cast<size_t>(pos0) + static_cast<size_t>(n_tokens));
            for (uint32_t i = 0; i < n_tokens; ++i) {
                committed_tokens_.push_back(static_cast<llama_token>(token_ids[i]));
            }
        }
    }

    // Feed verified (token_ids[k], h_{pos0 + k - 1}) pairs for k in [0 .. n_tokens) into ctx_dft
    // using target's device-side h_nextn buffer (zero GPU->CPU->GPU roundtrip).
    bool feed_verified_rows_dev(llama_context* ctx_tgt,
                                llama_seq_id seq_id,
                                uint32_t pos0,
                                uint32_t n_tokens,
                                const uint32_t* token_ids,
                                int32_t pending_dev_slot) {
        if (n_tokens == 0) return true;
        if (!ctx_tgt || !token_ids || !dft_ctx_ || !dft_batch_ || pending_dev_slot < 0) return false;

        llama_memory_t mem = llama_get_memory(dft_ctx_.get());
        if (mem) {
            const llama_pos cur_max = llama_memory_seq_pos_max(mem, seq_id);
            if (pos0 > 0u && cur_max + 1 < static_cast<llama_pos>(pos0)) {
                return false;
            }
            if (cur_max >= static_cast<llama_pos>(pos0)) {
                if (!llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(pos0), -1)) {
                    return false;
                }
            }
        }

        if (!llama_set_embeddings_nextn_rows(ctx_tgt, pending_dev_slot, 1, pending_h_.data())) {
            return false;
        }

        uint32_t off = 0;
        while (off < n_tokens) {
            const uint32_t chunk = (std::min)(n_tokens - off, dft_n_batch_);
            const uint32_t chunk_pos = pos0 + off;

            llama_batch_ext_clear(dft_batch_.get());
            for (uint32_t k = 0; k < chunk; ++k) {
                const uint32_t abs_k = off + k;
                const llama_token tid = static_cast<llama_token>(token_ids[abs_k]);
                if (tid < 0 || tid >= dft_n_vocab_) {
                    return false;
                }
                const int32_t idx = llama_batch_ext_add_token(dft_batch_.get(), seq_id, tid);
                if (idx < 0) return false;

                const llama_pos p = static_cast<llama_pos>(chunk_pos + k);
                if (!llama_batch_ext_set_pos(dft_batch_.get(), idx, &p)) return false;
                llama_batch_ext_set_output_logits(dft_batch_.get(), idx, false);

                const int32_t srow =
                    accord_llama_wrapper::mtp_dev_state_row_for_token(abs_k, pending_dev_slot);
                if (!llama_batch_ext_set_embd_state_row(dft_batch_.get(), idx, srow)) {
                    return false;
                }
            }

            if (llama_process(dft_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, dft_batch_.get()) != 0) {
                return false;
            }

            off += chunk;
        }

        return true;
    }

    // Feed verified (token_ids[k], h_{pos0 + k - 1}) pairs for k in [0 .. n_tokens) into ctx_dft.
    bool feed_verified_rows(llama_seq_id seq_id,
                            uint32_t pos0,
                            uint32_t n_tokens,
                            const uint32_t* token_ids,
                            const float* h_tgt) {
        if (n_tokens == 0) return true;
        if (!token_ids || !h_tgt || !dft_ctx_ || !dft_batch_) return false;

        llama_memory_t mem = llama_get_memory(dft_ctx_.get());
        if (mem) {
            const llama_pos cur_max = llama_memory_seq_pos_max(mem, seq_id);
            if (pos0 > 0u && cur_max + 1 < static_cast<llama_pos>(pos0)) {
                return false;
            }
            if (cur_max >= static_cast<llama_pos>(pos0)) {
                if (!llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(pos0), -1)) {
                    return false;
                }
            }
        }

        const size_t row_floats = static_cast<size_t>(n_embd_state_);
        uint32_t off = 0;
        while (off < n_tokens) {
            const uint32_t chunk = (std::min)(n_tokens - off, dft_n_batch_);
            const uint32_t chunk_pos = pos0 + off;

            llama_batch_ext_clear(dft_batch_.get());
            for (uint32_t k = 0; k < chunk; ++k) {
                const uint32_t abs_k = off + k;
                const llama_token tid = static_cast<llama_token>(token_ids[abs_k]);
                if (tid < 0 || tid >= dft_n_vocab_) {
                    return false;
                }
                const int32_t idx = llama_batch_ext_add_token(dft_batch_.get(), seq_id, tid);
                if (idx < 0) return false;

                const llama_pos p = static_cast<llama_pos>(chunk_pos + k);
                if (!llama_batch_ext_set_pos(dft_batch_.get(), idx, &p)) return false;
                llama_batch_ext_set_output_logits(dft_batch_.get(), idx, false);

                const float* h_row = (abs_k == 0u)
                    ? pending_h_.data()
                    : (h_tgt + static_cast<size_t>(abs_k - 1u) * row_floats);
                if (!llama_batch_ext_set_embd_state(
                        dft_batch_.get(), idx, llama_embd{ h_row, 1u, row_floats })) {
                    return false;
                }
            }

            bool ok = true;
            for (int32_t head = 0; head < n_mtp_layers_; ++head) {
                if (chain_heads_) {
                    if (mem) {
                        llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(chunk_pos), -1);
                    }
                    llama_set_nextn_layer_offset(dft_ctx_.get(), head);
                }
                if (llama_process(dft_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, dft_batch_.get()) != 0) {
                    ok = false;
                    break;
                }
            }
            if (chain_heads_) {
                llama_set_nextn_layer_offset(dft_ctx_.get(), 0);
            }
            if (!ok) return false;

            off += chunk;
        }

        return true;
    }

    void propose_tokens(llama_seq_id seq_id,
                        llama_token bonus,
                        uint32_t pos_anchor,
                        uint32_t k_draft,
                        const std::function<bool(llama_token)>& is_eos,
                        std::vector<uint32_t>& out_next_window) {
        if (!dft_ctx_ || !dft_batch_ || desynced_ || k_draft == 0u || pos_anchor >= dft_n_ctx_) {
            return;
        }
        if (bonus < 0 || bonus >= dft_n_vocab_ || bonus >= tgt_n_vocab_) {
            return;
        }

        llama_memory_t mem = llama_get_memory(dft_ctx_.get());
        if (!is_mem_shared_ && mem &&
            llama_memory_seq_pos_max(mem, seq_id) >= static_cast<llama_pos>(pos_anchor)) {
            if (!llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(pos_anchor), -1)) {
                mark_desynced();
                return;
            }
        }

        const size_t row_floats = static_cast<size_t>(n_embd_state_);
        llama_batch_ext_clear(dft_batch_.get());
        int32_t last_idx = llama_batch_ext_add_token(dft_batch_.get(), seq_id, bonus);
        if (last_idx < 0) return;

        const llama_pos p0 = static_cast<llama_pos>(pos_anchor);
        if (!llama_batch_ext_set_pos(dft_batch_.get(), last_idx, &p0)) return;
        llama_batch_ext_set_output_logits(dft_batch_.get(), last_idx, true);
        if (!llama_batch_ext_set_embd_state(
                dft_batch_.get(), last_idx, llama_embd{ pending_h_.data(), 1u, row_floats })) {
            return;
        }

        std::vector<llama_token> drafted;
        drafted.reserve(k_draft);
        if (chain_heads_) {
            chain_h_.assign(pending_h_.begin(), pending_h_.end());
        }

        for (uint32_t step = 0; step < k_draft; ++step) {
            if (out_next_window.size() >= max_window_) break;

            if (chain_heads_) {
                if (mem) {
                    llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(pos_anchor), -1);
                }
                llama_set_nextn_layer_offset(dft_ctx_.get(), static_cast<int32_t>(step));
            }

            if (llama_process(dft_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, dft_batch_.get()) != 0) {
                break;
            }

            const float* logits = llama_get_logits_ith(dft_ctx_.get(), last_idx);
            const float* h_row = llama_get_embeddings_nextn_ith(dft_ctx_.get(), last_idx);

            llama_token id = -1;
            float prob = 0.0f;
            if (!accord_llama_wrapper::select_top1_with_prob(logits, dft_n_vocab_, id, prob, draft_p_min_)) break;
            if (id < 0 || id >= tgt_n_vocab_ || prob < draft_p_min_) break;

            out_next_window.push_back(static_cast<uint32_t>(id));
            drafted.push_back(id);
            if (is_eos && is_eos(id)) break;
            if (step + 1u >= k_draft || !h_row || id >= dft_n_vocab_) break;

            const uint32_t next_pos = is_mem_shared_ ? pos_anchor : (pos_anchor + step + 1u);
            if (next_pos >= dft_n_ctx_) break;

            llama_batch_ext_clear(dft_batch_.get());
            if (chain_heads_) {
                const size_t n_rows = drafted.size() + 1u;
                if (n_rows > static_cast<size_t>(dft_n_batch_)) break;
                chain_h_.insert(chain_h_.end(), h_row, h_row + row_floats);
                bool build_ok = true;
                for (size_t t = 0; t < n_rows; ++t) {
                    const llama_token tok = (t == 0u) ? bonus : drafted[t - 1u];
                    const int32_t idx = llama_batch_ext_add_token(dft_batch_.get(), seq_id, tok);
                    if (idx < 0) {
                        build_ok = false;
                        break;
                    }
                    const llama_pos pt = static_cast<llama_pos>(pos_anchor + static_cast<uint32_t>(t));
                    if (!llama_batch_ext_set_pos(dft_batch_.get(), idx, &pt)) {
                        build_ok = false;
                        break;
                    }
                    llama_batch_ext_set_output_logits(dft_batch_.get(), idx, t + 1u == n_rows);
                    if (!llama_batch_ext_set_embd_state(
                            dft_batch_.get(), idx,
                            llama_embd{ chain_h_.data() + t * row_floats, 1u, row_floats })) {
                        build_ok = false;
                        break;
                    }
                    last_idx = idx;
                }
                if (!build_ok) break;
            } else {
                // Copy h_row out of dft_ctx_'s internal buffer before the next decode step.
                step_h_.assign(h_row, h_row + row_floats);
                const int32_t idx = llama_batch_ext_add_token(dft_batch_.get(), seq_id, id);
                if (idx < 0) break;
                const llama_pos np = static_cast<llama_pos>(next_pos);
                if (!llama_batch_ext_set_pos(dft_batch_.get(), idx, &np)) break;
                llama_batch_ext_set_output_logits(dft_batch_.get(), idx, true);
                if (!llama_batch_ext_set_embd_state(
                        dft_batch_.get(), idx, llama_embd{ step_h_.data(), 1u, row_floats })) {
                    break;
                }
                last_idx = idx;
            }
        }

        if (chain_heads_) {
            llama_set_nextn_layer_offset(dft_ctx_.get(), 0);
        }

        // Immediately trim speculative draft KV at >= pos_anchor so ctx_dft KV stays
        // strictly aligned with target committed pos at every callback boundary.
        if (!is_mem_shared_ && mem &&
            llama_memory_seq_pos_max(mem, seq_id) >= static_cast<llama_pos>(pos_anchor)) {
            (void) llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(pos_anchor), -1);
        }
    }

    // Member declaration order ensures bottom-up destruction: batch -> ctx -> model.
    llama_context* tgt_ctx_ = nullptr;
    detail::ModelPtr dft_model_;
    detail::ContextPtr dft_ctx_;
    detail::BatchExtPtr dft_batch_;

    bool active_ = false;
    int32_t n_embd_state_ = 0;
    int32_t n_mtp_layers_ = 1;
    int32_t tgt_n_vocab_ = 0;
    int32_t dft_n_vocab_ = 0;
    uint32_t tgt_n_batch_ = 512;
    uint32_t tgt_n_seq_max_ = 1;
    uint32_t dft_n_ctx_ = 0;
    uint32_t dft_n_batch_ = 512;
    uint32_t max_window_ = 16;
    int draft_max_ = 0;
    float draft_p_min_ = 0.05f;
    bool is_mem_shared_ = false;
    bool chain_heads_ = false;
    bool dev_rows_ = false;
    bool desynced_ = false;

    std::vector<float> pending_h_;
    std::vector<llama_token> committed_tokens_;
    std::vector<float> last_chunk_verify_h_;
    uint32_t last_chunk_pos0_ = 0;
    uint32_t last_chunk_len_ = 0;
    bool last_chunk_valid_ = false;
    std::vector<float> chain_h_;
    std::vector<float> step_h_;
};

}  // namespace accord_llama_ext_mtp
