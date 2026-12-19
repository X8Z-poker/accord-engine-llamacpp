// tools/accord-worker/acrd_drafter.hpp
//
// Unified speculative drafter for `accord-engine-llamacpp` (MIT License).
// Supports four native Tail-stage drafting modes using upstream llama.cpp C APIs:
//   1. External autoregressive draft model (`--draft-model` / `--drafter draft`)
//   2. Embedded NextN / MTP head (`--drafter mtp` or `--drafter auto` when model has MTP layers)
//   3. External companion MTP GGUF (`--draft-model <mtp.gguf>` via `acrd_ext_mtp.hpp`)
//   4. DFlash / DFlash2 block-diffusion drafter (`--drafter dflash2 --draft-model <dflash.gguf>`
//      or auto-dispatched from GGUF arch via `acrd_dflash2.hpp`, single-stage and 2-stage TapBlock)
//
// All methods are exception-safe when called inside worker callback try/catch blocks and
// maintain exact KV / hidden-state lockstep with the target context across prefill chunks,
// verify accept/rollback windows, FinalizeTurn, ResetSession, and SaveState/RestoreState.
#pragma once

#include "acrd_dflash2.hpp"
#include "acrd_ext_mtp.hpp"
#include "acrd_wrapper.hpp"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace accord_llama_drafter {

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

enum class DrafterKind {
    None = 0,
    External = 1,
    Mtp = 2,
    ExtMtp = 3,
    DFlash2 = 4,
};

struct DrafterConfig {
    std::string mode = "auto";             // "none" | "auto" | "mtp" | "dflash2" | "draft"
    std::string draft_model_path;
    int draft_max = 0;                     // 0 = auto
    float draft_p_min = 0.05f;             // minimum top-1 probability threshold
    int draft_ngl = -1;                    // -1 = auto (999 on GPU, 0 on CPU)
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
    int32_t stage_lo = 0;                  // Output owner target stage_lo
    int32_t stage_hi = 0;                  // Output owner target stage_hi
    bool head_output = false;              // True when running on Stage 0 in HeadOutput mode
    llama_context* mtp_state_ctx = nullptr; // Optional h_nextn producer context (HeadOutput uses head_output_ctx)
};

struct DrafterSnap {
    std::vector<llama_token> committed_tokens;
    std::vector<llama_token> dft_kv_tokens;
    std::vector<float> mtp_pending_h;
    std::vector<uint8_t> aux_kv_state;
    accord_llama_dflash2::DFlash2Snap dflash2_snap;
    accord_llama_ext_mtp::ExtMtpSnap ext_mtp_snap;
    bool has_aux_kv = false;
    bool mtp_desynced = false;

    uint64_t aux_bytes() const noexcept {
        return static_cast<uint64_t>(aux_kv_state.size()) +
               static_cast<uint64_t>(dflash2_snap.dft_kv_state.size()) +
               static_cast<uint64_t>(ext_mtp_snap.dft_kv_state.size());
    }
};

struct DraftGgufProbe {
    bool opened = false;
    std::string arch;
    bool has_tok_embd = false;
    bool is_dflash = false;
    bool is_ext_mtp = false;
};

inline bool is_dflash_arch_name(const std::string& raw) {
    std::string lo = raw;
    for (char& c : lo) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return lo == "dflash" || lo == "dflash2";
}

// Lightweight header-only GGUF probe for `--draft-model` dispatch (zero weight allocation).
inline DraftGgufProbe probe_draft_gguf(const std::string& path) {
    DraftGgufProbe res;
    if (path.empty()) return res;
    gguf_init_params gp{};
    gp.no_alloc = true;
    gp.ctx = nullptr;
    gguf_context* gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx) return res;
    res.opened = true;
    const int64_t kid = gguf_find_key(gctx, "general.architecture");
    if (kid >= 0 && gguf_get_kv_type(gctx, kid) == GGUF_TYPE_STRING) {
        const char* s = gguf_get_val_str(gctx, kid);
        if (s) res.arch = s;
    }
    res.has_tok_embd = (gguf_find_tensor(gctx, "token_embd.weight") >= 0);
    gguf_free(gctx);

    res.is_dflash = is_dflash_arch_name(res.arch);
    if (!res.is_dflash) {
        res.is_ext_mtp = accord_llama_ext_mtp::is_external_mtp_gguf(path);
    }
    return res;
}

inline int32_t query_model_mtp_layers(const llama_model* model) noexcept {
    if (!model) return 0;
#if defined(LLAMA_ACCORD_HAS_MTP_QUERY_API)
    return llama_model_n_mtp_layers(model);
#else
    return llama_model_n_layer_nextn(model);
#endif
}

// Vocab compatibility check matching upstream common_speculative_are_compatible.
inline bool are_vocabs_compatible(const llama_model* model_tgt,
                                  const llama_model* model_dft,
                                  std::string& reason_out) {
    constexpr int32_t kMaxVocabDiff = 128;
    constexpr int32_t kStartTokenId = 5;

    const llama_vocab* v_tgt = model_tgt ? llama_model_get_vocab(model_tgt) : nullptr;
    const llama_vocab* v_dft = model_dft ? llama_model_get_vocab(model_dft) : nullptr;
    if (!v_tgt || !v_dft) {
        reason_out = "missing target or draft vocabulary";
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

    const int32_t check_end = std::min(n_tgt, n_dft);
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

class SpeculativeDrafter {
public:
    using EosPredicate = std::function<bool(llama_token)>;

    SpeculativeDrafter() = default;
    ~SpeculativeDrafter() {
        cleanup_mtp_dev_rows();
    }

    SpeculativeDrafter(const SpeculativeDrafter&) = delete;
    SpeculativeDrafter& operator=(const SpeculativeDrafter&) = delete;

    DrafterKind kind() const noexcept { return kind_; }
    bool is_active() const noexcept { return kind_ != DrafterKind::None; }
    bool is_external() const noexcept { return kind_ == DrafterKind::External; }
    bool is_mtp() const noexcept { return kind_ == DrafterKind::Mtp; }
    bool is_ext_mtp() const noexcept { return kind_ == DrafterKind::ExtMtp; }
    bool is_dflash2() const noexcept { return kind_ == DrafterKind::DFlash2; }
    bool needs_head_local_taps() const noexcept {
        return kind_ == DrafterKind::DFlash2 && dflash2_.has_local_layers();
    }
    const std::vector<uint32_t>& dflash2_local_target_lids() const noexcept {
        return dflash2_.local_target_lids();
    }
    int draft_max() const noexcept { return draft_max_; }
    float draft_p_min() const noexcept { return draft_p_min_; }

    const char* kind_name() const noexcept {
        switch (kind_) {
        case DrafterKind::External: return "draft";
        case DrafterKind::Mtp:      return "mtp";
        case DrafterKind::ExtMtp:   return "mtp";
        case DrafterKind::DFlash2:  return "dflash2";
        case DrafterKind::None:
        default:                    return "none";
        }
    }

    // Decide whether target model loading should enable `mp.load_mtp` (for embedded MTP blocks,
    // or on partial Tail stages to retain `token_embd.weight` when DFlash2/ExtMTP shares it).
    static bool should_load_target_mtp(bool has_output_head,
                                       bool is_partial_stage,
                                       const std::string& drafter_mode,
                                       const std::string& draft_model_path,
                                       int32_t probe_n_mtp_layers) {
        if (!has_output_head) return false;
        if (drafter_mode == "none") return false;
        if (!draft_model_path.empty()) {
            // Partial Tail stages keep `token_embd.weight` via `load_mtp` when a DFlash2 or
            // external MTP draft model omits its own `token_embd.weight`.
            if (is_partial_stage) {
                const DraftGgufProbe dp = probe_draft_gguf(draft_model_path);
                if (dp.opened && (dp.is_dflash || dp.is_ext_mtp) && !dp.has_tok_embd) {
                    return true;
                }
            }
            return false;
        }
        if (drafter_mode == "draft" || drafter_mode == "dflash2") return false;
        if (drafter_mode == "mtp") {
            if (probe_n_mtp_layers <= 0) {
                throw std::runtime_error(
                    "--drafter mtp requested, but model has 0 embedded MTP/NextN layers "
                    "(pass --draft-model <mtp.gguf> for an external MTP drafter)");
            }
            return true;
        }
        // "auto" with no --draft-model: activate embedded MTP if present.
        return probe_n_mtp_layers > 0;
    }

    // Initialize the drafter on the Tail stage after target model + context are ready.
    bool init(llama_model* tgt_model,
              llama_context* tgt_ctx,
              const DrafterConfig& cfg,
              EosPredicate is_eos_fn,
              std::string& diag_msg) {
        cleanup_mtp_dev_rows();
        kind_ = DrafterKind::None;
        tgt_model_ = tgt_model;
        tgt_ctx_ = tgt_ctx;
        mtp_tgt_ctx_ = cfg.mtp_state_ctx ? cfg.mtp_state_ctx : tgt_ctx;
        tgt_vocab_ = tgt_model ? llama_model_get_vocab(tgt_model) : nullptr;
        tgt_n_vocab_ = tgt_vocab_ ? llama_vocab_n_tokens(tgt_vocab_) : 0;
        max_window_ = std::clamp<uint32_t>(cfg.max_window, 1u, 16u);
        draft_max_ = cfg.draft_max;
        draft_p_min_ = std::clamp(cfg.draft_p_min, 0.0f, 1.0f);
        is_eos_ = std::move(is_eos_fn);
        diag_msg.clear();

        if (!tgt_model || !tgt_ctx || cfg.mode == "none") {
            return false;
        }

        if (cfg.mode == "dflash2") {
            if (cfg.draft_model_path.empty()) {
                throw std::runtime_error("--drafter dflash2 requires --draft-model <path>");
            }
            const DraftGgufProbe dp = probe_draft_gguf(cfg.draft_model_path);
            if (!dp.opened) {
                throw std::runtime_error(
                    "failed to open --draft-model for --drafter dflash2: " + cfg.draft_model_path);
            }
            if (!dp.is_dflash) {
                throw std::runtime_error(
                    "--drafter dflash2 requires a dflash/dflash2 GGUF, got architecture '" +
                    dp.arch + "' in " + cfg.draft_model_path);
            }
            init_dflash2(cfg, diag_msg);
            return true;
        }

        if (cfg.mode == "mtp") {
            if (!cfg.draft_model_path.empty()) {
                const DraftGgufProbe dp = probe_draft_gguf(cfg.draft_model_path);
                if (!dp.opened) {
                    throw std::runtime_error(
                        "failed to open --draft-model for --drafter mtp: " + cfg.draft_model_path);
                }
                if (dp.is_dflash) {
                    throw std::runtime_error(
                        "--drafter mtp cannot use dflash/dflash2 draft model '" +
                        cfg.draft_model_path + "' (use --drafter dflash2)");
                }
                if (!dp.is_ext_mtp) {
                    throw std::runtime_error(
                        "--drafter mtp with --draft-model requires an external MTP GGUF: " +
                        cfg.draft_model_path);
                }
                init_ext_mtp(cfg, diag_msg);
                return true;
            }
            const int32_t n_mtp = query_model_mtp_layers(tgt_model);
            if (n_mtp <= 0) {
                throw std::runtime_error(
                    "--drafter mtp requested, but model has 0 embedded MTP/NextN layers "
                    "(pass --draft-model <mtp.gguf> for an external MTP drafter)");
            }
            if (init_mtp(cfg, n_mtp, /*strict_mtp=*/true, diag_msg)) {
                return true;
            }
            return false;
        }

        const bool has_draft_path = !cfg.draft_model_path.empty();
        if (cfg.mode == "draft" && !has_draft_path) {
            throw std::runtime_error("--drafter draft requires --draft-model <path>");
        }

        if (has_draft_path && (cfg.mode == "draft" || cfg.mode == "auto")) {
            const DraftGgufProbe dp = probe_draft_gguf(cfg.draft_model_path);
            if (dp.opened && dp.is_dflash) {
                init_dflash2(cfg, diag_msg);
                return true;
            }
            if (dp.opened && dp.is_ext_mtp) {
                init_ext_mtp(cfg, diag_msg);
                return true;
            }
            init_external(cfg, diag_msg);
            return true;
        }

        // "auto" with no --draft-model: activate embedded MTP if present.
        if (cfg.mode == "auto") {
            const int32_t n_mtp = query_model_mtp_layers(tgt_model);
            if (n_mtp > 0 && init_mtp(cfg, n_mtp, /*strict_mtp=*/false, diag_msg)) {
                return true;
            }
        }

        return false;
    }

    uint32_t effective_draft_cap(uint32_t req_max_draft_tokens) const noexcept {
        if (!is_active() || max_window_ <= 1 || req_max_draft_tokens == 0) return 0;
        const uint32_t max_allowed = max_window_ - 1;
        uint32_t configured = 0;
        if (draft_max_ > 0) {
            configured = static_cast<uint32_t>(draft_max_);
        } else if (kind_ == DrafterKind::DFlash2) {
            const int32_t bs = dflash2_.block_size();
            configured = (bs > 1) ? static_cast<uint32_t>(bs - 1) : std::min<uint32_t>(max_allowed, 7u);
        } else if (kind_ == DrafterKind::ExtMtp) {
            configured = std::min<uint32_t>(max_allowed, 4u);
        } else {
            configured = std::min<uint32_t>(max_allowed, 5u);
        }
        uint32_t cap = std::min<uint32_t>({req_max_draft_tokens, max_allowed, configured});
        if (kind_ == DrafterKind::Mtp && mtp_chain_heads_ && mtp_n_layers_ > 0) {
            cap = std::min<uint32_t>(cap, static_cast<uint32_t>(mtp_n_layers_));
        } else if (kind_ == DrafterKind::DFlash2) {
            const int32_t bs = dflash2_.block_size();
            if (bs > 1) {
                cap = std::min<uint32_t>(cap, static_cast<uint32_t>(bs - 1));
            }
        }
        return cap;
    }

    // Called inside target's run_chunked_decode right after each committed prefill chunk.
    // Verify and single-token decode steps defer MTP catch-up into on_verify_and_propose so
    // mtp_ctx_ only decodes the accepted [0..kept) prefix without over-decode or rollback churn.
    void on_target_chunk_decoded(llama_seq_id seq_id,
                                 uint32_t chunk_pos,
                                 uint32_t chunk_len,
                                 const uint32_t* token_ids,
                                 bool output_all,
                                 bool chunk_has_last_output) {
        advance_mtp_from_target(
            seq_id, chunk_pos, chunk_len, /*kept=*/chunk_len,
            token_ids, output_all, chunk_has_last_output);
    }

    // Called on intermediate Tail PrefillChunk (and non-final chunks of multi-chunk PREFILL_FINAL),
    // and on the final chunk of PREFILL_FINAL when EOS terminates before drafting.
    void on_prefill_chunk(llama_seq_id seq_id,
                          uint32_t pos,
                          uint32_t n_tokens,
                          const uint32_t* token_ids,
                          const accord_llama_dflash2::TapSlice* remote_taps = nullptr,
                          size_t n_remote_taps = 0,
                          const accord_llama_dflash2::LocalTapSlice* local_taps = nullptr,
                          size_t n_local_taps = 0) {
        if (n_tokens == 0) return;
        if (kind_ == DrafterKind::External) {
            if (!token_ids) return;
            update_committed_tokens(pos, n_tokens, token_ids);
            sync_external_kv(seq_id, pos + n_tokens);
        } else if (kind_ == DrafterKind::Mtp) {
            advance_mtp_from_target(
                seq_id, pos, n_tokens, /*kept=*/n_tokens, token_ids,
                /*output_all=*/false, /*chunk_has_last_output=*/true);
        } else if (kind_ == DrafterKind::ExtMtp) {
            ext_mtp_.on_prefill_chunk(mtp_tgt_ctx_, seq_id, pos, n_tokens, token_ids);
        } else if (kind_ == DrafterKind::DFlash2) {
            dflash2_.on_prefill_chunk(
                tgt_ctx_, seq_id, pos, n_tokens, remote_taps, n_remote_taps, local_taps, n_local_taps);
        }
    }

    // Called at end of PREFILL_FINAL after target sampled t0 (caller already pushed t0 to next_window_out).
    void propose_after_prefill(llama_seq_id seq_id,
                               uint32_t req_pos,
                               uint32_t n_tokens,
                               const uint32_t* token_ids,
                               llama_token t0,
                               uint32_t max_draft_tokens,
                               std::vector<uint32_t>& next_window_out,
                               const accord_llama_dflash2::TapSlice* remote_taps = nullptr,
                               size_t n_remote_taps = 0,
                               const accord_llama_dflash2::LocalTapSlice* local_taps = nullptr,
                               size_t n_local_taps = 0) {
        if (!is_active()) return;
        const uint32_t target_pos = req_pos + n_tokens;
        const uint32_t cap = effective_draft_cap(max_draft_tokens);

        if (kind_ == DrafterKind::External) {
            if (token_ids && n_tokens > 0) {
                update_committed_tokens(req_pos, n_tokens, token_ids);
            }
            if (cap == 0) {
                if (committed_tokens_.size() == target_pos) {
                    sync_external_kv(seq_id, target_pos);
                }
                return;
            }
            if (committed_tokens_.size() != target_pos) return;
            if (!sync_external_kv(seq_id, target_pos)) return;
            propose_external_tokens(seq_id, t0, target_pos, cap, next_window_out);
        } else if (kind_ == DrafterKind::Mtp) {
            advance_mtp_from_target(
                seq_id, req_pos, n_tokens, /*kept=*/n_tokens, token_ids,
                /*output_all=*/false, /*chunk_has_last_output=*/true);
            if (cap == 0 || mtp_desynced_) return;
            propose_mtp_tokens(seq_id, t0, target_pos, cap, next_window_out);
        } else if (kind_ == DrafterKind::ExtMtp) {
            ext_mtp_.on_verify_and_propose(
                mtp_tgt_ctx_, seq_id, req_pos, n_tokens, /*kept=*/n_tokens,
                token_ids, t0, cap, is_eos_, next_window_out);
        } else if (kind_ == DrafterKind::DFlash2) {
            dflash2_.on_verify_and_propose(
                tgt_ctx_, seq_id, req_pos, n_tokens, /*kept=*/n_tokens,
                t0, cap, is_eos_, remote_taps, n_remote_taps, next_window_out,
                local_taps, n_local_taps);
        }
    }

    // Called after target decode/verify step (both n == 1 and n > 1).
    // Caller already pushed `bonus` into `next_window_out` when `!stopped_eos`.
    void on_verify_and_propose(llama_seq_id seq_id,
                               uint32_t req_pos,
                               uint32_t n_tokens,
                               const uint32_t* token_ids,
                               uint32_t kept,
                               uint32_t accepted_count,
                               bool stopped_eos,
                               llama_token bonus,
                               uint32_t max_draft_tokens,
                               std::vector<uint32_t>& next_window_out,
                               const accord_llama_dflash2::TapSlice* remote_taps = nullptr,
                               size_t n_remote_taps = 0,
                               const accord_llama_dflash2::LocalTapSlice* local_taps = nullptr,
                               size_t n_local_taps = 0) {
        (void) accepted_count;
        if (!is_active()) return;
        const uint32_t target_committed_pos = req_pos + kept;
        const uint32_t cap = stopped_eos ? 0u : effective_draft_cap(max_draft_tokens);

        if (kind_ == DrafterKind::External) {
            if (token_ids && kept > 0) {
                update_committed_tokens(req_pos, kept, token_ids);
            }
            if (stopped_eos) {
                trim_external_kv_to(seq_id, std::min(dft_pos_, target_committed_pos));
                return;
            }
            if (committed_tokens_.size() != target_committed_pos) return;
            if (!sync_external_kv(seq_id, target_committed_pos)) return;
            if (cap > 0) {
                propose_external_tokens(seq_id, bonus, target_committed_pos, cap, next_window_out);
            }
        } else if (kind_ == DrafterKind::Mtp) {
            if (kept > 0) {
                advance_mtp_from_target(
                    seq_id, req_pos, n_tokens, kept, token_ids,
                    /*output_all=*/true, /*chunk_has_last_output=*/true);
            } else {
                mtp_desynced_ = true;
                if (!mtp_is_mem_shared_ && mtp_ctx_) {
                    llama_memory_t mtp_mem = llama_get_memory(mtp_ctx_.get());
                    if (mtp_mem &&
                        llama_memory_seq_pos_max(mtp_mem, seq_id) >= static_cast<llama_pos>(req_pos)) {
                        (void) llama_memory_seq_rm(mtp_mem, seq_id, static_cast<llama_pos>(req_pos), -1);
                    }
                }
            }
            if (stopped_eos || cap == 0 || mtp_desynced_) return;
            propose_mtp_tokens(seq_id, bonus, target_committed_pos, cap, next_window_out);
        } else if (kind_ == DrafterKind::ExtMtp) {
            ext_mtp_.on_verify_and_propose(
                mtp_tgt_ctx_, seq_id, req_pos, n_tokens, kept,
                token_ids, bonus, cap, is_eos_, next_window_out);
        } else if (kind_ == DrafterKind::DFlash2) {
            dflash2_.on_verify_and_propose(
                tgt_ctx_, seq_id, req_pos, n_tokens, kept,
                bonus, cap, is_eos_, remote_taps, n_remote_taps, next_window_out,
                local_taps, n_local_taps);
        }
    }

    void on_finalize_turn(llama_seq_id seq_id,
                          uint32_t expected_pos,
                          uint32_t pending_token,
                          bool flushed_one = false,
                          const accord_llama_dflash2::TapSlice* remote_taps = nullptr,
                          size_t n_remote_taps = 0) {
        constexpr uint32_t kNoPending = 0xFFFF'FFFFu;
        if (kind_ == DrafterKind::External) {
            if (committed_tokens_.size() > expected_pos) {
                committed_tokens_.resize(expected_pos);
            }
            if (pending_token != kNoPending && committed_tokens_.size() == expected_pos) {
                committed_tokens_.push_back(static_cast<llama_token>(pending_token));
            }
            trim_external_kv_to(seq_id, std::min(dft_pos_, expected_pos));
        } else if (kind_ == DrafterKind::Mtp) {
            if (flushed_one && pending_token != kNoPending) {
                const uint32_t tok = pending_token;
                advance_mtp_from_target(
                    seq_id, expected_pos, /*chunk_len=*/1u, /*kept=*/1u, &tok,
                    /*output_all=*/false, /*chunk_has_last_output=*/true);
            } else if (!mtp_is_mem_shared_ && mtp_ctx_) {
                llama_memory_t mtp_mem = llama_get_memory(mtp_ctx_.get());
                if (mtp_mem &&
                    llama_memory_seq_pos_max(mtp_mem, seq_id) >= static_cast<llama_pos>(expected_pos)) {
                    if (!llama_memory_seq_rm(mtp_mem, seq_id, static_cast<llama_pos>(expected_pos), -1)) {
                        mtp_desynced_ = true;
                    } else if (expected_pos == 0) {
                        std::fill(mtp_pending_h_.begin(), mtp_pending_h_.end(), 0.0f);
                    }
                }
            }
        } else if (kind_ == DrafterKind::ExtMtp) {
            ext_mtp_.on_finalize_turn(mtp_tgt_ctx_, seq_id, expected_pos, pending_token, flushed_one);
        } else if (kind_ == DrafterKind::DFlash2) {
            dflash2_.on_finalize_turn(tgt_ctx_, seq_id, expected_pos, flushed_one, remote_taps, n_remote_taps);
        }
    }

    void on_reset(llama_seq_id seq_id, bool all_slots) {
        if (kind_ == DrafterKind::External) {
            if (dft_ctx_) {
                llama_memory_t mem = llama_get_memory(dft_ctx_.get());
                if (mem) {
                    if (all_slots) {
                        llama_memory_clear(mem, true);
                    } else {
                        llama_memory_seq_rm(mem, seq_id, -1, -1);
                        if (dft_use_seq_backup_ && seq_id == 0) {
                            llama_memory_seq_rm(mem, 1, -1, -1);
                        }
                    }
                }
            }
            dft_pos_ = 0;
            dft_has_backup_ = false;
            dft_backup_pos_ = 0;
            dft_kv_tokens_.clear();
            committed_tokens_.clear();
        } else if (kind_ == DrafterKind::Mtp) {
            if (mtp_ctx_ && !mtp_is_mem_shared_) {
                llama_memory_t mem = llama_get_memory(mtp_ctx_.get());
                if (mem) {
                    if (all_slots) {
                        llama_memory_clear(mem, true);
                    } else {
                        llama_memory_seq_rm(mem, seq_id, -1, -1);
                    }
                }
            }
            std::fill(mtp_pending_h_.begin(), mtp_pending_h_.end(), 0.0f);
            mtp_desynced_ = false;
        } else if (kind_ == DrafterKind::ExtMtp) {
            ext_mtp_.on_reset(all_slots ? 0 : seq_id);
        } else if (kind_ == DrafterKind::DFlash2) {
            dflash2_.on_reset(all_slots ? 0 : seq_id);
        }
    }

    uint64_t save_snap(llama_seq_id seq_id, uint64_t remaining_budget_bytes, DrafterSnap& out) {
        out = DrafterSnap{};
        if (!is_active()) return 0;

        if (kind_ == DrafterKind::External) {
            out.committed_tokens = committed_tokens_;
            // Trim any uncommitted speculative draft tokens beyond committed_tokens_ before snapshotting.
            trim_external_kv_to(seq_id, static_cast<uint32_t>(committed_tokens_.size()));
            out.dft_kv_tokens = dft_kv_tokens_;
            if (dft_ctx_ && remaining_budget_bytes > 0) {
                llama_synchronize(dft_ctx_.get());
                const size_t need = llama_state_seq_get_size(dft_ctx_.get(), seq_id);
                if (need > 0 && static_cast<uint64_t>(need) <= remaining_budget_bytes) {
                    out.aux_kv_state.resize(need);
                    const size_t w = llama_state_seq_get_data(
                        dft_ctx_.get(), out.aux_kv_state.data(), out.aux_kv_state.size(), seq_id);
                    if (w > 0) {
                        out.aux_kv_state.resize(w);
                        out.has_aux_kv = true;
                        return static_cast<uint64_t>(w);
                    }
                    out.aux_kv_state.clear();
                }
            }
            return 0;
        }

        if (kind_ == DrafterKind::Mtp) {
            out.mtp_pending_h = mtp_pending_h_;
            out.mtp_desynced = mtp_desynced_;
            if (mtp_ctx_ && !mtp_is_mem_shared_ && !mtp_desynced_ && remaining_budget_bytes > 0) {
                llama_synchronize(mtp_ctx_.get());
                const size_t need = llama_state_seq_get_size(mtp_ctx_.get(), seq_id);
                if (need > 0 && static_cast<uint64_t>(need) <= remaining_budget_bytes) {
                    out.aux_kv_state.resize(need);
                    const size_t w = llama_state_seq_get_data(
                        mtp_ctx_.get(), out.aux_kv_state.data(), out.aux_kv_state.size(), seq_id);
                    if (w > 0) {
                        out.aux_kv_state.resize(w);
                        out.has_aux_kv = true;
                        return static_cast<uint64_t>(w);
                    }
                    out.aux_kv_state.clear();
                }
            }
            return 0;
        }

        if (kind_ == DrafterKind::ExtMtp) {
            accord_llama_ext_mtp::ExtMtpSnap snap = ext_mtp_.save_snap(seq_id);
            const uint64_t bytes = static_cast<uint64_t>(snap.dft_kv_state.size());
            if (snap.valid && bytes <= remaining_budget_bytes) {
                out.ext_mtp_snap = std::move(snap);
                out.has_aux_kv = !out.ext_mtp_snap.dft_kv_state.empty();
                return bytes;
            }
            return 0;
        }

        if (kind_ == DrafterKind::DFlash2) {
            accord_llama_dflash2::DFlash2Snap snap = dflash2_.save_snap(seq_id);
            const uint64_t bytes = static_cast<uint64_t>(snap.dft_kv_state.size());
            if (snap.valid && bytes <= remaining_budget_bytes) {
                out.dflash2_snap = std::move(snap);
                out.has_aux_kv = !out.dflash2_snap.dft_kv_state.empty();
                return bytes;
            }
            return 0;
        }

        return 0;
    }

    void restore_snap(llama_seq_id seq_id, const DrafterSnap& snap, uint32_t restored_pos) {
        if (!is_active()) return;

        if (kind_ == DrafterKind::External) {
            committed_tokens_ = snap.committed_tokens;
            if (committed_tokens_.size() > restored_pos) {
                committed_tokens_.resize(restored_pos);
            }
            if (dft_ctx_) {
                llama_memory_t mem = llama_get_memory(dft_ctx_.get());
                if (mem) {
                    llama_memory_seq_rm(mem, seq_id, -1, -1);
                    if (dft_use_seq_backup_ && seq_id == 0) {
                        llama_memory_seq_rm(mem, 1, -1, -1);
                    }
                }
                dft_has_backup_ = false;
                dft_backup_pos_ = 0;
                if (snap.has_aux_kv && !snap.aux_kv_state.empty()) {
                    const size_t r = llama_state_seq_set_data(
                        dft_ctx_.get(), snap.aux_kv_state.data(), snap.aux_kv_state.size(), seq_id);
                    if (r > 0) {
                        const llama_pos pmax = mem ? llama_memory_seq_pos_max(mem, seq_id) : -1;
                        dft_pos_ = (pmax >= 0) ? static_cast<uint32_t>(pmax + 1) : 0u;
                        if (dft_pos_ == snap.dft_kv_tokens.size() && dft_pos_ <= restored_pos) {
                            dft_kv_tokens_ = snap.dft_kv_tokens;
                            return;
                        }
                        if (dft_pos_ == committed_tokens_.size()) {
                            dft_kv_tokens_ = committed_tokens_;
                            return;
                        }
                    }
                }
                // Fallback: clear draft KV so next step cleanly replays committed_tokens_.
                if (mem) llama_memory_seq_rm(mem, seq_id, -1, -1);
                dft_pos_ = 0;
                dft_kv_tokens_.clear();
            }
            return;
        }

        if (kind_ == DrafterKind::Mtp) {
            if (snap.mtp_pending_h.size() == mtp_pending_h_.size()) {
                mtp_pending_h_ = snap.mtp_pending_h;
                mtp_desynced_ = snap.mtp_desynced;
            } else {
                std::fill(mtp_pending_h_.begin(), mtp_pending_h_.end(), 0.0f);
                mtp_desynced_ = true;
            }
            if (mtp_ctx_ && !mtp_is_mem_shared_) {
                llama_memory_t mem = llama_get_memory(mtp_ctx_.get());
                if (mem) llama_memory_seq_rm(mem, seq_id, -1, -1);
                if (!mtp_desynced_ && snap.has_aux_kv && !snap.aux_kv_state.empty()) {
                    const size_t r = llama_state_seq_set_data(
                        mtp_ctx_.get(), snap.aux_kv_state.data(), snap.aux_kv_state.size(), seq_id);
                    if (r == 0) {
                        if (mem) llama_memory_seq_rm(mem, seq_id, -1, -1);
                        mtp_desynced_ = true;
                    }
                } else if (restored_pos > 0) {
                    // MTP KV state was not captured for this snapshot; disable drafting until reset.
                    mtp_desynced_ = true;
                }
            }
            return;
        }

        if (kind_ == DrafterKind::ExtMtp) {
            if (snap.ext_mtp_snap.valid) {
                ext_mtp_.restore_snap(seq_id, snap.ext_mtp_snap);
            } else {
                ext_mtp_.on_reset(seq_id);
            }
            return;
        }

        if (kind_ == DrafterKind::DFlash2) {
            if (snap.dflash2_snap.valid) {
                dflash2_.restore_snap(seq_id, snap.dflash2_snap);
            } else {
                dflash2_.on_reset(seq_id);
            }
            return;
        }
    }

private:
    void cleanup_mtp_dev_rows() noexcept {
        const bool had_dev_rows = mtp_dev_rows_;
        if (had_dev_rows && mtp_ctx_) {
            llama_set_ctx_state_src(mtp_ctx_.get(), nullptr);
        }
        mtp_batch_.reset();
        mtp_ctx_.reset();
        if (had_dev_rows && mtp_tgt_ctx_) {
            llama_set_embeddings_nextn_dev(mtp_tgt_ctx_, false);
        }
        mtp_dev_rows_ = false;
    }

    // Advance embedded MTP context and pending_h over accepted tokens `[0..kept)` from target's
    // most recently decoded single chunk (`chunk_len <= mtp_tgt_n_batch_`).
    // When `mtp_dev_rows_` is active, reads target's device `h_nextn` buffer directly on GPU.
    void advance_mtp_from_target(llama_seq_id seq_id,
                                 uint32_t chunk_pos,
                                 uint32_t chunk_len,
                                 uint32_t kept,
                                 const uint32_t* token_ids,
                                 bool output_all,
                                 bool chunk_has_last_output) {
        if (kind_ != DrafterKind::Mtp || chunk_len == 0) return;

        // A new sequence starting at pos 0 resets pending_h and clears any prior desync flag.
        if (chunk_pos == 0) {
            std::fill(mtp_pending_h_.begin(), mtp_pending_h_.end(), 0.0f);
            mtp_desynced_ = false;
        }
        if (mtp_desynced_) return;

        const auto plan = accord_llama_wrapper::plan_mtp_deferred_decode(
            chunk_pos, chunk_len, kept, mtp_n_ctx_, mtp_tgt_n_batch_, mtp_tgt_n_seq_max_,
            seq_id, mtp_dev_rows_);
        if (!token_ids || !plan.valid || (mtp_dev_rows_ && !plan.use_dev_rows)) {
            mtp_desynced_ = true;
            return;
        }

        const size_t row_floats = static_cast<size_t>(mtp_n_embd_state_);
        const size_t row_bytes = row_floats * sizeof(float);

        if (!mtp_is_mem_shared_) {
            // Drop any stale speculative draft KV at >= chunk_pos before writing verified pairs,
            // and guard against position gaps if an earlier chunk lacked token_ids.
            llama_memory_t mtp_mem = llama_get_memory(mtp_ctx_.get());
            if (mtp_mem) {
                const llama_pos cur_max = llama_memory_seq_pos_max(mtp_mem, seq_id);
                if (chunk_pos > 0 && cur_max + 1 < static_cast<llama_pos>(chunk_pos)) {
                    mtp_desynced_ = true;
                    return;
                }
                if (cur_max >= static_cast<llama_pos>(chunk_pos)) {
                    if (!llama_memory_seq_rm(mtp_mem, seq_id, static_cast<llama_pos>(chunk_pos), -1)) {
                        mtp_desynced_ = true;
                        return;
                    }
                }
            }

            const float* h_tgt = nullptr;
            if (plan.use_dev_rows) {
                if (!llama_set_embeddings_nextn_rows(
                        mtp_tgt_ctx_, plan.pending_dev_slot, 1, mtp_pending_h_.data())) {
                    mtp_desynced_ = true;
                    return;
                }
            } else {
                h_tgt = llama_get_embeddings_nextn(mtp_tgt_ctx_);
                if (!h_tgt) {
                    mtp_desynced_ = true;
                    return;
                }
            }

            llama_batch_ext_clear(mtp_batch_.get());
            for (uint32_t k = 0; k < plan.n_decode; ++k) {
                const llama_token tid = static_cast<llama_token>(token_ids[k]);
                if (tid < 0 || tid >= tgt_n_vocab_) {
                    mtp_desynced_ = true;
                    return;
                }
                const int32_t idx = llama_batch_ext_add_token(mtp_batch_.get(), seq_id, tid);
                if (idx < 0) {
                    mtp_desynced_ = true;
                    return;
                }
                const llama_pos p = static_cast<llama_pos>(chunk_pos + k);
                if (!llama_batch_ext_set_pos(mtp_batch_.get(), idx, &p)) {
                    mtp_desynced_ = true;
                    return;
                }
                llama_batch_ext_set_output_logits(mtp_batch_.get(), idx, false);
                if (plan.use_dev_rows) {
                    const int32_t srow = accord_llama_wrapper::mtp_dev_state_row_for_token(
                        k, plan.pending_dev_slot);
                    if (!llama_batch_ext_set_embd_state_row(mtp_batch_.get(), idx, srow)) {
                        mtp_desynced_ = true;
                        return;
                    }
                } else {
                    const float* h_row = (k == 0)
                        ? mtp_pending_h_.data()
                        : (h_tgt + static_cast<size_t>(k - 1) * row_floats);
                    if (!llama_batch_ext_set_embd_state(
                            mtp_batch_.get(), idx, llama_embd{h_row, 1, row_floats})) {
                        mtp_desynced_ = true;
                        return;
                    }
                }
            }

            bool ok = true;
            for (int32_t head = 0; head < mtp_n_layers_; ++head) {
                if (mtp_chain_heads_) {
                    if (mtp_mem) {
                        llama_memory_seq_rm(mtp_mem, seq_id, static_cast<llama_pos>(chunk_pos), -1);
                    }
                    llama_set_nextn_layer_offset(mtp_ctx_.get(), head);
                }
                if (llama_process(mtp_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, mtp_batch_.get()) != 0) {
                    ok = false;
                    break;
                }
            }
            if (mtp_chain_heads_) {
                llama_set_nextn_layer_offset(mtp_ctx_.get(), 0);
            }
            if (!ok) {
                mtp_desynced_ = true;
                return;
            }

            if (plan.use_dev_rows) {
                if (!llama_get_embeddings_nextn_rows(
                        mtp_tgt_ctx_, plan.next_pending_row, 1, mtp_pending_h_.data())) {
                    mtp_desynced_ = true;
                    return;
                }
            } else {
                std::memcpy(mtp_pending_h_.data(),
                            h_tgt + static_cast<size_t>(plan.next_pending_row) * row_floats,
                            row_bytes);
            }
        } else {
            // Shared-memory MTP (e.g. Gemma 4 assistant): target masked extraction only yields output rows.
            if (!output_all && !chunk_has_last_output) {
                return;
            }
            const int32_t ith = output_all ? plan.next_pending_row : -1;
            const float* h = llama_get_embeddings_nextn_ith(mtp_tgt_ctx_, ith);
            if (!h) {
                mtp_desynced_ = true;
                return;
            }
            std::memcpy(mtp_pending_h_.data(), h, row_bytes);
        }
    }

    void init_dflash2(const DrafterConfig& cfg, std::string& diag_msg) {
        accord_llama_dflash2::DFlash2Config dcfg;
        dcfg.draft_model_path = cfg.draft_model_path;
        dcfg.draft_max = cfg.draft_max;
        dcfg.draft_p_min = draft_p_min_;
        dcfg.draft_ngl = cfg.draft_ngl;
        dcfg.max_window = max_window_;
        dcfg.kv_type = cfg.kv_type;
        dcfg.is_cpu_only = cfg.is_cpu_only;
        dcfg.offload_kqv = cfg.offload_kqv;
        dcfg.op_offload = cfg.op_offload;
        dcfg.flash_attn_type = cfg.flash_attn_type;
        dcfg.n_threads = cfg.n_threads;
        dcfg.n_threads_batch = cfg.n_threads_batch;
        dcfg.primary_gpu_dev = cfg.primary_gpu_dev;
        dcfg.is_multi_device = cfg.is_multi_device;
        dcfg.target_on_gpu = cfg.target_on_gpu;
        dcfg.stage_lo = cfg.stage_lo;
        dcfg.stage_hi = cfg.stage_hi;
        dcfg.head_output = cfg.head_output;

        dflash2_.init(dcfg, tgt_model_, tgt_ctx_);
        if (!dflash2_.active()) {
            throw std::runtime_error("DFlash2Drafter::init succeeded but active() is false");
        }
        kind_ = DrafterKind::DFlash2;

        std::string layers_csv;
        const auto& req_layers = dflash2_.required_layer_ids();
        for (size_t i = 0; i < req_layers.size(); ++i) {
            if (i > 0) layers_csv.push_back(',');
            layers_csv += std::to_string(req_layers[i]);
        }
        diag_msg = "dflash2(block_size=" + std::to_string(dflash2_.block_size()) +
                   ", taps=[" + layers_csv + "], dev_features=" +
                   std::string(dflash2_.uses_dev_features() ? "yes" : "no") +
                   ", p_min=" + std::to_string(draft_p_min_) + ")";
    }

    void init_ext_mtp(const DrafterConfig& cfg, std::string& diag_msg) {
        accord_llama_ext_mtp::ExtMtpConfig ecfg;
        ecfg.draft_model_path = cfg.draft_model_path;
        ecfg.draft_max = cfg.draft_max;
        ecfg.draft_p_min = draft_p_min_;
        ecfg.draft_ngl = cfg.draft_ngl;
        ecfg.max_window = max_window_;
        ecfg.kv_type = cfg.kv_type;
        ecfg.is_cpu_only = cfg.is_cpu_only;
        ecfg.offload_kqv = cfg.offload_kqv;
        ecfg.op_offload = cfg.op_offload;
        ecfg.flash_attn_type = cfg.flash_attn_type;
        ecfg.n_threads = cfg.n_threads;
        ecfg.n_threads_batch = cfg.n_threads_batch;
        ecfg.primary_gpu_dev = cfg.primary_gpu_dev;
        ecfg.is_multi_device = cfg.is_multi_device;
        ecfg.target_on_gpu = cfg.target_on_gpu;

        ext_mtp_.init(ecfg, tgt_model_, mtp_tgt_ctx_);
        if (!ext_mtp_.active()) {
            throw std::runtime_error("ExtMtpDrafter::init succeeded but active() is false");
        }
        kind_ = DrafterKind::ExtMtp;
        diag_msg = "mtp(external, dev_rows=" +
                   std::string(ext_mtp_.uses_dev_rows() ? "yes" : "no") +
                   ", p_min=" + std::to_string(draft_p_min_) + ")";
    }

    void init_external(const DrafterConfig& cfg, std::string& diag_msg) {
        const int eff_ngl = (cfg.draft_ngl >= 0) ? cfg.draft_ngl : (cfg.is_cpu_only ? 0 : 999);
        const bool use_gpu = (!cfg.is_cpu_only && eff_ngl > 0 && cfg.primary_gpu_dev != nullptr);

        llama_model_params dmp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = {use_gpu ? cfg.primary_gpu_dev : nullptr, nullptr};
        dmp.devices = devs;
        dmp.main_gpu = 0;
        dmp.split_mode = LLAMA_SPLIT_MODE_NONE;
        dmp.n_gpu_layers = use_gpu ? eff_ngl : 0;
        dmp.load_mtp = false;

        ModelPtr dmodel(llama_model_load_from_file(cfg.draft_model_path.c_str(), dmp));
        if (!dmodel) {
            throw std::runtime_error("failed to load --draft-model: " + cfg.draft_model_path);
        }

        std::string reason;
        if (!are_vocabs_compatible(tgt_model_, dmodel.get(), reason)) {
            throw std::runtime_error(
                "external --draft-model vocabulary incompatible with target model: " + reason);
        }

        const bool use_seq_backup =
            llama_model_is_recurrent(dmodel.get()) || llama_model_is_hybrid(dmodel.get());

        llama_context_params dcp = llama_context_default_params();
        dcp.n_ctx = llama_n_ctx(tgt_ctx_);
        dcp.n_batch = llama_n_batch(tgt_ctx_);
        dcp.n_ubatch = llama_n_ubatch(tgt_ctx_);
        dcp.kv_unified = use_seq_backup;
        dcp.n_seq_max = use_seq_backup ? 2 : 1;
        dcp.n_rs_seq = 0;
        dcp.n_threads = cfg.n_threads;
        dcp.n_threads_batch = cfg.n_threads_batch;
        dcp.type_k = cfg.kv_type;
        dcp.type_v = cfg.kv_type;
        dcp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        dcp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        dcp.offload_kqv = use_gpu;
        dcp.op_offload = true;
        dcp.flash_attn_type = cfg.flash_attn_type;

        ContextPtr dctx(llama_init_from_model(dmodel.get(), dcp));
        if (!dctx) {
            throw std::runtime_error("failed to create context for --draft-model: " + cfg.draft_model_path);
        }
        llama_set_causal_attn(dctx.get(), true);

        BatchExtPtr dbatch(llama_batch_ext_init(dctx.get()));
        if (!dbatch) {
            throw std::runtime_error("failed to create batch for --draft-model");
        }

        const llama_vocab* dvocab = llama_model_get_vocab(dmodel.get());
        dft_n_vocab_ = dvocab ? llama_vocab_n_tokens(dvocab) : 0;
        dft_n_ctx_ = llama_n_ctx_seq(dctx.get());
        dft_n_batch_ = llama_n_batch(dctx.get());
        dft_pos_ = 0;
        dft_use_seq_backup_ = use_seq_backup;
        dft_has_backup_ = false;
        dft_backup_pos_ = 0;
        dft_kv_tokens_.clear();
        committed_tokens_.clear();

        dft_model_ = std::move(dmodel);
        dft_ctx_ = std::move(dctx);
        dft_batch_ = std::move(dbatch);
        kind_ = DrafterKind::External;

        diag_msg = "draft(external, ngl=" + std::to_string(use_gpu ? eff_ngl : 0) +
                   ", p_min=" + std::to_string(draft_p_min_) + ")";
    }

    bool init_mtp(const DrafterConfig& cfg,
                  int32_t n_mtp_layers,
                  bool strict_mtp,
                  std::string& diag_msg) {
        llama_context_params mcp = llama_context_default_params();
        mcp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        mcp.n_ctx = llama_n_ctx(mtp_tgt_ctx_);
        mcp.n_batch = llama_n_batch(mtp_tgt_ctx_);
        mcp.n_ubatch = llama_n_ubatch(mtp_tgt_ctx_);
        mcp.n_seq_max = 1;
        mcp.n_rs_seq = 0;
        mcp.n_threads = cfg.n_threads;
        mcp.n_threads_batch = cfg.n_threads_batch;
        mcp.type_k = cfg.kv_type;
        mcp.type_v = cfg.kv_type;
        mcp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        mcp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        mcp.offload_kqv = cfg.offload_kqv;
        mcp.op_offload = cfg.op_offload;
        mcp.flash_attn_type = cfg.flash_attn_type;
        mcp.ctx_other = mtp_tgt_ctx_;

        ContextPtr mctx;
        try {
            mctx.reset(llama_init_from_model(tgt_model_, mcp));
        } catch (const std::exception& e) {
            if (strict_mtp) {
                throw std::runtime_error(std::string("failed to initialize MTP drafter context: ") + e.what());
            }
            std::fprintf(stderr, "[accord-wrapper:llamacpp] note: embedded MTP init skipped (%s)\n", e.what());
            std::fflush(stderr);
            return false;
        }
        if (!mctx) {
            if (strict_mtp) {
                throw std::runtime_error("llama_init_from_model(LLAMA_CONTEXT_TYPE_MTP) returned null");
            }
            std::fprintf(stderr, "[accord-wrapper:llamacpp] note: embedded MTP context unavailable; drafting disabled\n");
            std::fflush(stderr);
            return false;
        }

        BatchExtPtr mbatch(llama_batch_ext_init(mctx.get()));
        if (!mbatch) {
            if (strict_mtp) {
                throw std::runtime_error("llama_batch_ext_init failed for MTP context");
            }
            return false;
        }

        mtp_n_embd_state_ = llama_model_n_embd_out(tgt_model_);
        mtp_n_layers_ = std::max<int32_t>(1, n_mtp_layers);
        mtp_n_ctx_ = llama_n_ctx_seq(mctx.get());
        mtp_tgt_n_batch_ = std::max<uint32_t>(1u, llama_n_batch(mtp_tgt_ctx_));
        mtp_tgt_n_seq_max_ = std::max<uint32_t>(1u, llama_n_seq_max(mtp_tgt_ctx_));
        mtp_is_mem_shared_ = (llama_get_ctx_other(mctx.get()) == mtp_tgt_ctx_);
        mtp_chain_heads_ = (mtp_n_layers_ > 1 && !mtp_is_mem_shared_);
        mtp_desynced_ = false;
        mtp_dev_rows_ = false;

        llama_set_embeddings_nextn(mtp_tgt_ctx_, true, /*masked=*/mtp_is_mem_shared_);
        llama_set_embeddings_nextn(mctx.get(), true, /*masked=*/true);

        const char* mtp_dev_env = std::getenv("ACCORD_MTP_DEV");
        const bool mtp_dev_env_allow = (mtp_dev_env == nullptr || std::atoi(mtp_dev_env) != 0);
        if (accord_llama_wrapper::can_use_mtp_dev_rows(
                cfg.is_cpu_only,
                cfg.is_multi_device,
                mtp_is_mem_shared_,
                mtp_chain_heads_,
                cfg.target_on_gpu,
                /*draft_on_gpu=*/cfg.target_on_gpu,
                mtp_dev_env_allow)) {
            mtp_dev_rows_ = llama_set_embeddings_nextn_dev(mtp_tgt_ctx_, true) &&
                            llama_set_ctx_state_src(mctx.get(), mtp_tgt_ctx_);
            if (!mtp_dev_rows_) {
                llama_set_ctx_state_src(mctx.get(), nullptr);
                llama_set_embeddings_nextn_dev(mtp_tgt_ctx_, false);
            }
        }

        mtp_pending_h_.assign(static_cast<size_t>(mtp_n_embd_state_), 0.0f);
        mtp_chain_h_.clear();

        mtp_ctx_ = std::move(mctx);
        mtp_batch_ = std::move(mbatch);
        kind_ = DrafterKind::Mtp;

        diag_msg = "mtp(layers=" + std::to_string(mtp_n_layers_) +
                   ", shared_mem=" + std::string(mtp_is_mem_shared_ ? "yes" : "no") +
                   ", dev_rows=" + std::string(mtp_dev_rows_ ? "yes" : "no") +
                   ", p_min=" + std::to_string(draft_p_min_) + ")";
        return true;
    }

    void update_committed_tokens(uint32_t pos, uint32_t n_tokens, const uint32_t* token_ids) {
        if (!token_ids || n_tokens == 0) return;
        if (committed_tokens_.size() > pos) {
            committed_tokens_.resize(pos);
        }
        if (committed_tokens_.size() == pos) {
            committed_tokens_.reserve(pos + n_tokens);
            for (uint32_t i = 0; i < n_tokens; ++i) {
                committed_tokens_.push_back(static_cast<llama_token>(token_ids[i]));
            }
        }
    }

    void trim_external_kv_to(llama_seq_id seq_id, uint32_t target_pos) {
        if (!dft_ctx_ || dft_pos_ <= target_pos) return;
        llama_memory_t mem = llama_get_memory(dft_ctx_.get());
        if (mem) {
            if (!llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(target_pos), -1)) {
                // For recurrent/hybrid draft models, 1-token speculative steps cannot be partially
                // rolled back with seq_rm; restore the committed seq-1 checkpoint so sync_external_kv
                // only replays the 1..=kept accepted tokens instead of re-prefilling from pos 0.
                if (dft_use_seq_backup_ && seq_id == 0 && dft_has_backup_ &&
                    dft_backup_pos_ <= target_pos && dft_backup_pos_ <= dft_kv_tokens_.size()) {
                    llama_memory_seq_rm(mem, 0, -1, -1);
                    llama_memory_seq_cp(mem, 1, 0, -1, -1);
                    dft_pos_ = dft_backup_pos_;
                    dft_kv_tokens_.resize(dft_backup_pos_);
                    return;
                }
                llama_memory_seq_rm(mem, seq_id, -1, -1);
                if (dft_use_seq_backup_ && seq_id == 0) {
                    llama_memory_seq_rm(mem, 1, -1, -1);
                }
                dft_has_backup_ = false;
                dft_backup_pos_ = 0;
                dft_pos_ = 0;
                dft_kv_tokens_.clear();
                return;
            }
        }
        dft_pos_ = target_pos;
        if (dft_kv_tokens_.size() > target_pos) {
            dft_kv_tokens_.resize(target_pos);
        }
    }

    bool sync_external_kv(llama_seq_id seq_id, uint32_t target_pos) {
        if (!dft_ctx_ || committed_tokens_.size() < target_pos || target_pos > dft_n_ctx_) {
            return false;
        }
        const uint32_t max_common = std::min<uint32_t>(
            std::min<uint32_t>(dft_pos_, static_cast<uint32_t>(dft_kv_tokens_.size())),
            target_pos);
        uint32_t common = 0;
        while (common < max_common && dft_kv_tokens_[common] == committed_tokens_[common]) {
            ++common;
        }

        if (dft_pos_ > common) {
            trim_external_kv_to(seq_id, common);
            // If trim fell back to full clear (e.g. recurrent draft model), dft_pos_ is now 0.
        }

        uint32_t cur = dft_pos_;
        while (cur < target_pos) {
            const uint32_t chunk = std::min<uint32_t>(target_pos - cur, dft_n_batch_);
            llama_batch_ext_clear(dft_batch_.get());
            for (uint32_t i = 0; i < chunk; ++i) {
                const llama_token tid = committed_tokens_[cur + i];
                if (tid < 0 || tid >= dft_n_vocab_) return false;
                const int32_t idx = llama_batch_ext_add_token(dft_batch_.get(), seq_id, tid);
                if (idx < 0) return false;
                const llama_pos p = static_cast<llama_pos>(cur + i);
                if (!llama_batch_ext_set_pos(dft_batch_.get(), idx, &p)) return false;
                llama_batch_ext_set_output_logits(dft_batch_.get(), idx, false);
            }
            if (llama_process(dft_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, dft_batch_.get()) != 0) {
                return false;
            }
            for (uint32_t i = 0; i < chunk; ++i) {
                dft_kv_tokens_.push_back(committed_tokens_[cur + i]);
            }
            cur += chunk;
            dft_pos_ = cur;
        }
        return true;
    }

    void propose_external_tokens(llama_seq_id seq_id,
                                 llama_token bonus,
                                 uint32_t pos0,
                                 uint32_t k_draft,
                                 std::vector<uint32_t>& next_window_out) {
        if (!dft_ctx_ || k_draft == 0 || pos0 >= dft_n_ctx_) return;
        if (bonus < 0 || bonus >= dft_n_vocab_) return;

        // Checkpoint committed state at pos0 into seq 1 before mutating seq 0 with speculative
        // 1-token draft steps, enabling O(1) rollback on recurrent/hybrid draft models.
        if (dft_use_seq_backup_ && seq_id == 0) {
            llama_memory_t mem = llama_get_memory(dft_ctx_.get());
            if (mem) {
                llama_memory_seq_rm(mem, 1, -1, -1);
                llama_memory_seq_cp(mem, 0, 1, -1, -1);
                dft_backup_pos_ = pos0;
                dft_has_backup_ = true;
            }
        }

        // Decode `bonus` at pos0 with logits enabled to propose d1.
        llama_batch_ext_clear(dft_batch_.get());
        int32_t idx = llama_batch_ext_add_token(dft_batch_.get(), seq_id, bonus);
        if (idx < 0) return;
        llama_pos p0 = static_cast<llama_pos>(pos0);
        if (!llama_batch_ext_set_pos(dft_batch_.get(), idx, &p0)) return;
        llama_batch_ext_set_output_logits(dft_batch_.get(), idx, true);
        if (llama_process(dft_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, dft_batch_.get()) != 0) {
            return;
        }
        dft_kv_tokens_.push_back(bonus);
        dft_pos_ = pos0 + 1;

        for (uint32_t step = 0; step < k_draft; ++step) {
            if (next_window_out.size() >= max_window_) break;
            const float* logits = llama_get_logits_ith(dft_ctx_.get(), 0);
            llama_token id = -1;
            float prob = 0.0f;
            if (!accord_llama_wrapper::select_top1_with_prob(logits, dft_n_vocab_, id, prob, draft_p_min_)) break;
            if (id < 0 || id >= tgt_n_vocab_ || prob < draft_p_min_) break;

            next_window_out.push_back(static_cast<uint32_t>(id));
            if (is_eos_ && is_eos_(id)) break;
            if (step + 1 >= k_draft || dft_pos_ >= dft_n_ctx_ || id >= dft_n_vocab_) break;

            llama_batch_ext_clear(dft_batch_.get());
            idx = llama_batch_ext_add_token(dft_batch_.get(), seq_id, id);
            if (idx < 0) break;
            const llama_pos np = static_cast<llama_pos>(dft_pos_);
            if (!llama_batch_ext_set_pos(dft_batch_.get(), idx, &np)) break;
            llama_batch_ext_set_output_logits(dft_batch_.get(), idx, true);
            if (llama_process(dft_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, dft_batch_.get()) != 0) {
                break;
            }
            dft_kv_tokens_.push_back(id);
            ++dft_pos_;
        }
    }

    void propose_mtp_tokens(llama_seq_id seq_id,
                            llama_token bonus,
                            uint32_t pos0,
                            uint32_t k_draft,
                            std::vector<uint32_t>& next_window_out) {
        if (!mtp_ctx_ || mtp_desynced_ || k_draft == 0 || pos0 >= mtp_n_ctx_) return;
        if (bonus < 0 || bonus >= tgt_n_vocab_) return;

        llama_memory_t mtp_mem = llama_get_memory(mtp_ctx_.get());
        if (!mtp_is_mem_shared_ && mtp_mem &&
            llama_memory_seq_pos_max(mtp_mem, seq_id) >= static_cast<llama_pos>(pos0)) {
            if (!llama_memory_seq_rm(mtp_mem, seq_id, static_cast<llama_pos>(pos0), -1)) {
                mtp_desynced_ = true;
                return;
            }
        }

        const size_t row_floats = static_cast<size_t>(mtp_n_embd_state_);
        llama_batch_ext_clear(mtp_batch_.get());
        int32_t last_idx = llama_batch_ext_add_token(mtp_batch_.get(), seq_id, bonus);
        if (last_idx < 0) return;
        const llama_pos p0 = static_cast<llama_pos>(pos0);
        if (!llama_batch_ext_set_pos(mtp_batch_.get(), last_idx, &p0)) return;
        llama_batch_ext_set_output_logits(mtp_batch_.get(), last_idx, true);
        if (!llama_batch_ext_set_embd_state(
                mtp_batch_.get(), last_idx, llama_embd{mtp_pending_h_.data(), 1, row_floats})) {
            return;
        }

        std::vector<llama_token> drafted;
        drafted.reserve(k_draft);
        if (mtp_chain_heads_) {
            mtp_chain_h_.assign(mtp_pending_h_.begin(), mtp_pending_h_.end());
        }

        for (uint32_t step = 0; step < k_draft; ++step) {
            if (next_window_out.size() >= max_window_) break;

            if (mtp_chain_heads_) {
                if (mtp_mem) {
                    llama_memory_seq_rm(mtp_mem, seq_id, static_cast<llama_pos>(pos0), -1);
                }
                llama_set_nextn_layer_offset(mtp_ctx_.get(), static_cast<int32_t>(step));
            }

            if (llama_process(mtp_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, mtp_batch_.get()) != 0) {
                break;
            }

            const float* logits = llama_get_logits_ith(mtp_ctx_.get(), last_idx);
            const float* h_row = llama_get_embeddings_nextn_ith(mtp_ctx_.get(), last_idx);

            llama_token id = -1;
            float prob = 0.0f;
            if (!accord_llama_wrapper::select_top1_with_prob(logits, tgt_n_vocab_, id, prob, draft_p_min_)) break;
            if (id < 0 || id >= tgt_n_vocab_ || prob < draft_p_min_) break;

            next_window_out.push_back(static_cast<uint32_t>(id));
            drafted.push_back(id);
            if (is_eos_ && is_eos_(id)) break;
            if (step + 1 >= k_draft || !h_row) break;

            const uint32_t next_pos = mtp_is_mem_shared_ ? pos0 : (pos0 + step + 1);
            if (next_pos >= mtp_n_ctx_) break;

            llama_batch_ext_clear(mtp_batch_.get());
            if (mtp_chain_heads_) {
                mtp_chain_h_.insert(mtp_chain_h_.end(), h_row, h_row + row_floats);
                const size_t n_rows = drafted.size() + 1;
                bool build_ok = true;
                for (size_t t = 0; t < n_rows; ++t) {
                    const llama_token tok = (t == 0) ? bonus : drafted[t - 1];
                    const int32_t idx = llama_batch_ext_add_token(mtp_batch_.get(), seq_id, tok);
                    if (idx < 0) {
                        build_ok = false;
                        break;
                    }
                    const llama_pos pt = static_cast<llama_pos>(pos0 + t);
                    if (!llama_batch_ext_set_pos(mtp_batch_.get(), idx, &pt)) {
                        build_ok = false;
                        break;
                    }
                    llama_batch_ext_set_output_logits(mtp_batch_.get(), idx, t + 1 == n_rows);
                    if (!llama_batch_ext_set_embd_state(
                            mtp_batch_.get(), idx,
                            llama_embd{mtp_chain_h_.data() + t * row_floats, 1, row_floats})) {
                        build_ok = false;
                        break;
                    }
                    last_idx = idx;
                }
                if (!build_ok) break;
            } else {
                // Copy h_row out of mtp_ctx_'s internal embeddings buffer before the next decode step.
                mtp_step_h_.assign(h_row, h_row + row_floats);
                const int32_t idx = llama_batch_ext_add_token(mtp_batch_.get(), seq_id, id);
                if (idx < 0) break;
                const llama_pos np = static_cast<llama_pos>(next_pos);
                if (!llama_batch_ext_set_pos(mtp_batch_.get(), idx, &np)) break;
                llama_batch_ext_set_output_logits(mtp_batch_.get(), idx, true);
                if (!llama_batch_ext_set_embd_state(
                        mtp_batch_.get(), idx, llama_embd{mtp_step_h_.data(), 1, row_floats})) {
                    break;
                }
                last_idx = idx;
            }
        }

        if (mtp_chain_heads_) {
            llama_set_nextn_layer_offset(mtp_ctx_.get(), 0);
        }

        // Clean up speculative draft KV at >= pos0 immediately so MTP KV always matches
        // target committed position at every callback boundary (safe for SaveState / FinalizeTurn).
        if (!mtp_is_mem_shared_ && mtp_mem &&
            llama_memory_seq_pos_max(mtp_mem, seq_id) >= static_cast<llama_pos>(pos0)) {
            (void) llama_memory_seq_rm(mtp_mem, seq_id, static_cast<llama_pos>(pos0), -1);
        }
    }

    DrafterKind kind_ = DrafterKind::None;
    llama_model* tgt_model_ = nullptr;
    llama_context* tgt_ctx_ = nullptr;
    llama_context* mtp_tgt_ctx_ = nullptr;
    const llama_vocab* tgt_vocab_ = nullptr;
    int32_t tgt_n_vocab_ = 0;
    uint32_t max_window_ = 16;
    int draft_max_ = 0;
    float draft_p_min_ = 0.05f;
    EosPredicate is_eos_;

    // External draft model state
    ModelPtr dft_model_;
    ContextPtr dft_ctx_;
    BatchExtPtr dft_batch_;
    int32_t dft_n_vocab_ = 0;
    uint32_t dft_n_ctx_ = 0;
    uint32_t dft_n_batch_ = 512;
    uint32_t dft_pos_ = 0;
    bool dft_use_seq_backup_ = false;
    bool dft_has_backup_ = false;
    uint32_t dft_backup_pos_ = 0;
    std::vector<llama_token> dft_kv_tokens_;
    std::vector<llama_token> committed_tokens_;

    // Embedded MTP state
    ContextPtr mtp_ctx_;
    BatchExtPtr mtp_batch_;
    int32_t mtp_n_embd_state_ = 0;
    int32_t mtp_n_layers_ = 1;
    uint32_t mtp_n_ctx_ = 0;
    uint32_t mtp_tgt_n_batch_ = 512;
    uint32_t mtp_tgt_n_seq_max_ = 1;
    bool mtp_is_mem_shared_ = false;
    bool mtp_chain_heads_ = false;
    bool mtp_dev_rows_ = false;
    bool mtp_desynced_ = false;
    std::vector<float> mtp_pending_h_;
    std::vector<float> mtp_chain_h_;
    std::vector<float> mtp_step_h_;

    // External companion MTP & DFlash2 drafters
    accord_llama_ext_mtp::ExtMtpDrafter ext_mtp_;
    accord_llama_dflash2::DFlash2Drafter dflash2_;
};

}  // namespace accord_llama_drafter
