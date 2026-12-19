#pragma once

// Consolidated Accord multi-stage execution helpers for llama.cpp.
// Keeps core and model hooks minimal and rebase-friendly against upstream/master.
// Single-stage defaults (il_load_end == -1, il_start == 0, il_end == -1) remain
// 100% behavior-identical to upstream.

#include "llama-arch.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-memory.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

struct accord_stage_window {
    int32_t l0;
    int32_t l1;
    bool    is_head;
    bool    is_final;
    bool    is_active;
};

static inline accord_stage_window accord_stage_bounds(const llama_cparams & cparams, int64_t n_layer_in) {
    const int32_t n_layer = (int32_t) n_layer_in;
    const int32_t l0      = cparams.il_start > 0 ? cparams.il_start : 0;
    const int32_t l1      = (cparams.il_end < 0 || cparams.il_end > n_layer) ? n_layer : cparams.il_end;
    const bool    is_fin  = (l1 == n_layer) && !cparams.skip_output_head;
    return {
        l0,
        l1,
        l0 == 0,
        is_fin,
        l0 > 0 || !is_fin,
    };
}

static inline bool accord_is_non_final_stage(const llama_cparams & cparams, int64_t n_layer) {
    return cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
           (cparams.skip_output_head || (cparams.il_end >= 0 && cparams.il_end < (int32_t) n_layer));
}

static inline bool accord_is_output_head_only(const llama_cparams & cparams, const llama_hparams & hparams) {
    return cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
           !cparams.skip_output_head &&
           hparams.n_layer() > 0 &&
           cparams.il_start >= (int32_t) hparams.n_layer();
}

static inline bool accord_has_stage_window(const llama_cparams & cparams, const llama_hparams & hparams) {
    return cparams.il_start > 0 ||
           cparams.skip_output_head ||
           (cparams.il_end >= 0 && cparams.il_end < (int32_t) hparams.n_layer());
}

static inline bool accord_stage_uses_hidden_in(const llama_cparams & cparams, const ggml_tensor * tok_embd) {
    return cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
           (tok_embd == nullptr || cparams.il_start > 0);
}

static inline bool accord_stage_uses_hc_hidden_in(const llama_cparams & cparams, const llama_hparams & hparams) {
    return cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
           cparams.il_start > 0 && hparams.dsv4_hc_mult > 1;
}

static inline bool accord_stage_uses_1d_pos(const llama_cparams & cparams) {
    return cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP && cparams.il_start > 0;
}

// Wraps a memory layer filter to restrict allocated cache/state layers to [st_l0, st_l1).
// On final/Tail stage (st_l1 == n_layer) with embedded MTP blocks (n_layer_all > n_layer),
// also permits MTP layers [n_layer, n_layer_all) so Tail MTP contexts allocate their KV/indexer
// memory while non-final stages allocate zero MTP memory.
static inline llama_memory_i::layer_filter_cb accord_stage_filter(
        const llama_cparams & cparams,
        const llama_hparams & hparams,
        llama_memory_i::layer_filter_cb orig) {
    if (!accord_has_stage_window(cparams, hparams)) {
        return orig;
    }

    const int32_t n_layer     = (int32_t) hparams.n_layer();
    const int32_t n_layer_all = (int32_t) hparams.n_layer_all;
    const int32_t st_l0       = cparams.il_start > 0 ? cparams.il_start : 0;
    const int32_t st_l1       = (cparams.il_end >= 0 && cparams.il_end <= n_layer)
                                ? cparams.il_end : n_layer;
    const bool    include_mtp = (st_l1 == n_layer) && !cparams.skip_output_head && (n_layer_all > n_layer);

    return [st_l0, st_l1, n_layer, n_layer_all, include_mtp, orig = std::move(orig)](int32_t il) -> bool {
        const bool in_stage = (il >= st_l0 && il < st_l1) ||
                              (include_mtp && il >= n_layer && il < n_layer_all);
        return in_stage && (!orig || orig(il));
    };
}

static inline bool accord_arch_supports_mtp(llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_XING4_0:
            return true;
        default:
            return false;
    }
}

static inline bool accord_model_has_mtp_weights(
        llm_arch arch,
        const llama_hparams & hparams,
        const llama_model_loader & ml) {
    if (!accord_arch_supports_mtp(arch) ||
        hparams.n_layer_nextn == 0 ||
        hparams.router_layer >= 0 ||
        hparams.n_layer_all <= hparams.n_layer()) {
        return false;
    }
    const std::string probe = LLM_TN(arch)(LLM_TENSOR_NEXTN_EH_PROJ, "weight", (int) hparams.n_layer()).str();
    if (ml.files.empty()) {
        return ml.metadata != nullptr && gguf_find_tensor(ml.metadata, probe.c_str()) >= 0;
    }
    return ml.get_weight(probe.c_str()) != nullptr;
}

// Returns true when tensor `tn` should be skipped for the stage load window [il_load_start, il_load_end).
// May adjust `flags` for tied-embedding tails and optional globals.
// No-op (returns false without modifying `flags`) when il_load_end < 0.
static inline bool accord_stage_should_skip_tensor(
        llm_arch arch,
        const llama_model_params & params,
        const llama_hparams & hparams,
        bool load_mtp,
        bool has_mtp_weights,
        bool has_tok_embd,
        const LLM_TN_IMPL & tn,
        int & flags) {
    if (params.il_load_end < 0 && !params.skip_output_head) {
        return false;
    }

    const int32_t n_layer     = (int32_t) hparams.n_layer();
    const int32_t n_layer_all = (int32_t) hparams.n_layer_all;
    const int32_t eff_end     = params.il_load_end < 0 ? n_layer : params.il_load_end;
    const bool    is_tail     = (eff_end >= n_layer) && !params.skip_output_head;
    const bool    keep_output = is_tail || params.load_output_head;
    const bool    has_mtp     = has_mtp_weights && accord_arch_supports_mtp(arch) && n_layer_all > n_layer;

    if (tn.bid >= 0) {
        // Final/Tail stage (or HeadOutput stage with load_output_head) keeps embedded MTP blocks
        // (upstream TENSOR_SKIP still governs !load_mtp).
        if (keep_output && has_mtp && tn.bid >= n_layer && tn.bid < n_layer_all) {
            return false;
        }
        return tn.bid < params.il_load_start || tn.bid >= eff_end;
    }

    // Global tensors (tn.bid == -1)
    if (tn.tensor == LLM_TENSOR_PER_LAYER_TOKEN_EMBD && hparams.ple_n_heads > 0) {
        bool has_ple = false;
        const int32_t lo = std::max<int32_t>(0, params.il_load_start);
        const int32_t hi = std::min<int32_t>(n_layer_all, eff_end);
        for (int32_t il = lo; il < hi; ++il) {
            if (hparams.is_ple(il)) {
                has_ple = true;
                break;
            }
        }
        if (!has_ple) {
            return true;
        }
    }

    // Non-head slices skip input token_embd unless loaded as tied output, OR kept for Tail drafters (MTP / DFlash2).
    const bool keep_tok_embd_for_tail = keep_output && load_mtp;
    if (params.il_load_start > 0 && tn.tensor == LLM_TENSOR_TOKEN_EMBD &&
            !(flags & llama_model_loader::TENSOR_DUPLICATED) && !keep_tok_embd_for_tail) {
        return true;
    }

    // Non-final slices skip final output head tensors unless load_output_head is enabled.
    if (!keep_output) {
        if (tn.tensor == LLM_TENSOR_OUTPUT ||
            tn.tensor == LLM_TENSOR_OUTPUT_NORM ||
            tn.tensor == LLM_TENSOR_CLS ||
            tn.tensor == LLM_TENSOR_CLS_OUT ||
            tn.tensor == LLM_TENSOR_CLS_NORM ||
            tn.tensor == LLM_TENSOR_DENSE_2_OUT ||
            tn.tensor == LLM_TENSOR_DENSE_3_OUT ||
            tn.tensor == LLM_TENSOR_D2T ||
            tn.tensor == LLM_TENSOR_HC_HEAD_NORM ||
            tn.tensor == LLM_TENSOR_HC_HEAD_DOWN ||
            tn.tensor == LLM_TENSOR_HC_HEAD_UP ||
            tn.tensor == LLM_TENSOR_HC_HEAD_FN ||
            tn.tensor == LLM_TENSOR_HC_HEAD_BASE ||
            tn.tensor == LLM_TENSOR_HC_HEAD_SCALE ||
            (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & llama_model_loader::TENSOR_DUPLICATED))) {
            return true;
        }
    }

    // Tied-embedding tail guard: avoid TENSOR_DUPLICATED when tok_embd was not loaded.
    if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & llama_model_loader::TENSOR_DUPLICATED) && !has_tok_embd) {
        flags &= ~llama_model_loader::TENSOR_DUPLICATED;
    }
    flags |= llama_model_loader::TENSOR_NOT_REQUIRED;
    return false;
}

static inline void accord_stage_record_exit_inp(
        std::vector<ggml_tensor *> & t_layer_inp,
        const accord_stage_window & stage,
        ggml_tensor * inpL) {
    if ((size_t) stage.l1 < t_layer_inp.size()) {
        t_layer_inp[stage.l1] = inpL;
    }
}

// Publishes `cur` as `res->t_embd` and returns true for non-final stages (or when final_norm is null).
static inline bool accord_stage_early_return_embd(
        const llm_graph_context & ctx,
        const accord_stage_window & stage,
        const ggml_tensor * final_norm,
        ggml_tensor * cur) {
    if (stage.is_final && final_norm != nullptr) {
        return false;
    }
    ctx.res->t_embd = cur;
    ctx.cb(ctx.res->t_embd, "stage_out", -1);
    ggml_build_forward_expand(ctx.gf, ctx.res->t_embd);
    return true;
}

// Estimates KV cache + recurrent state bytes for layers in [stage_lo, stage_hi) using parsed
// model hyperparameters (hybrid recurrent vs attention split, per-layer GQA/MLA head dims,
// KV-sharing, SWA window capping, sparse indexer keys, and recurrent rollback/replay state).
static inline uint64_t accord_stage_estimate_kv_bytes(
        llm_arch arch,
        const llama_hparams & hparams,
        int32_t stage_lo,
        int32_t stage_hi,
        int32_t max_context,
        ggml_type type_k,
        ggml_type type_v,
        uint32_t n_rs_seq) {
    const int32_t n_layer = (int32_t) hparams.n_layer();
    const int32_t lo      = std::max<int32_t>(0, stage_lo);
    const int32_t hi      = (stage_hi < 0 || stage_hi > n_layer) ? n_layer : stage_hi;
    if (lo >= hi || max_context <= 0) {
        return 0;
    }

    const uint64_t kv_ctx         = (uint64_t) max_context;
    const bool     is_recr_arch   = llm_arch_is_recurrent(arch);
    const bool     is_hybrid_arch = llm_arch_is_hybrid(arch);
    const bool     dual_attn_recr =
        arch == LLM_ARCH_FALCON_H1 ||
        arch == LLM_ARCH_INKLING2 ||
        arch == LLM_ARCH_INKLING2_LOOP ||
        arch == LLM_ARCH_ZAYA1;
    const bool     is_mla  = hparams.is_mla();
    const bool     has_swa = hparams.swa_type != LLAMA_SWA_TYPE_NONE && hparams.n_swa > 0;
    // Matches llama_kv_cache_iswa conservative window sizing: GGML_PAD(min(ctx, n_swa + ubatch), 256).
    const uint64_t swa_ctx = has_swa
        ? std::min<uint64_t>(kv_ctx, (uint64_t) GGML_PAD((uint32_t) hparams.n_swa + 2048u, 256u))
        : kv_ctx;

    const bool uses_rs_replay = n_rs_seq > 0 && (
        arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP ||
        arch == LLM_ARCH_CLOVER_MOE ||
        arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 || arch == LLM_ARCH_GLM5_NEXT ||
        arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_RAON1_MINI);

    uint64_t total_bytes = 0;
    for (int32_t il = lo; il < hi; ++il) {
        const uint32_t uil = (uint32_t) il;
        const bool layer_recr = is_recr_arch || (is_hybrid_arch && (dual_attn_recr || hparams.is_recr(uil)));
        const bool layer_attn = !is_recr_arch &&
                                (!is_hybrid_arch || dual_attn_recr || !hparams.is_recr(uil)) &&
                                hparams.has_kv(uil);

        if (layer_attn) {
            const uint32_t k_dim   = hparams.n_embd_k_gqa(uil);
            const uint32_t v_dim   = is_mla ? 0u : hparams.n_embd_v_gqa(uil);
            const uint64_t ctx_len = (has_swa && hparams.is_swa(uil)) ? swa_ctx : kv_ctx;
            if (k_dim > 0) {
                total_bytes += (uint64_t) ggml_row_size(type_k, k_dim) * ctx_len;
            }
            if (v_dim > 0) {
                total_bytes += (uint64_t) ggml_row_size(type_v, v_dim) * ctx_len;
            }
            if (hparams.indexer_head_size > 0 &&
                (arch == LLM_ARCH_QWEN4EXP || hparams.is_indexer_full(uil))) {
                total_bytes += (uint64_t) ggml_row_size(GGML_TYPE_F16, hparams.indexer_head_size) * kv_ctx;
            }
        }

        if (layer_recr) {
            const uint64_t r_elems = (uint64_t) hparams.n_embd_r();
            const uint64_t s_elems = (uint64_t) hparams.n_embd_s();
            const uint64_t p_elems = (hparams.ple_conv_state() > 0 && hparams.is_ple(uil))
                ? (uint64_t) hparams.ple_conv_state()
                : 0ull;
            const uint64_t rs_mult = uses_rs_replay ? 1ull : (1ull + (uint64_t) n_rs_seq);
            total_bytes += (r_elems + s_elems + p_elems) * sizeof(float) * rs_mult;
            if (uses_rs_replay) {
                const uint64_t n_pend = (uint64_t) n_rs_seq + 1ull;
                const bool     kda    = hparams.n_embd_head_kda != 0;
                const uint64_t n_k    = kda ? (uint64_t) hparams.n_embd_head_kda * hparams.n_head()
                                            : (uint64_t) hparams.ssm_d_state * hparams.ssm_n_group;
                const uint64_t n_v    = kda ? n_k : (uint64_t) hparams.ssm_d_inner;
                const uint64_t n_gb   = kda ? n_k : (uint64_t) hparams.ssm_dt_rank;
                total_bytes += (n_k + n_v + 2ull * n_gb) * n_pend * sizeof(float);
            }
        }
    }

    return total_bytes;
}
