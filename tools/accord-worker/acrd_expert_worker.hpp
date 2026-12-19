// tools/accord-worker/acrd_expert_worker.hpp
//
// MIT License.
// Standalone & embedded Accord ACRD C-ABI v4 Expert Fabric worker (`op = 24..=27`)
// implemented purely on standard `ggml` backends (CPU / CUDA / Vulkan / Metal / OpenCL / Hexagon / HIP).
// Shares `run_accord_worker_impl` with Stage worker so desktop (`accord-engine-llamacpp`) and
// iOS staticlib (`accord_llamacpp_worker`) expose the same `--accord-expert-worker` mode.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace accord_expert_worker {

// Returns true if `argv[1..argc)` before `--` selects `--accord-expert-worker`
// or the subcommand `accord-expert-worker`.
bool is_expert_worker_argv(int argc, const char* const* argv) noexcept;

// Marks process-wide ggml backend registry initialization so subsequent in-process
// `--no-residency` requests detect that Metal device init has already occurred without
// prematurely triggering static backend registration.
void note_ggml_backends_initialized() noexcept;
bool are_ggml_backends_initialized() noexcept;

// Runs the ACRD C-ABI v4 Expert Fabric worker (or `--selftest` / `--help`).
// - `edge_secret_hex`: optional 64-char hex secret (NULL or "" falls back to --secret-file / env).
// - `stop_flag`: optional cooperative shutdown flag; when non-NULL and non-zero, stops cleanly.
// - `err_buf` / `err_cap`: optional NUL-terminated UTF-8 error output buffer.
int run(
    int argc,
    const char* const* argv,
    const char* edge_secret_hex,
    const volatile uint8_t* stop_flag,
    char* err_buf,
    size_t err_cap);

}  // namespace accord_expert_worker
