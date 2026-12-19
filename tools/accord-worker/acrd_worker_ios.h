// tools/accord-worker/acrd_worker_ios.h
//
// C-ABI entry points for embedding `accord-engine-llamacpp` as a static library
// (`accord_llamacpp_worker`, compiled with `LLAMA_ACCORD_STATIC_LIB=1`) inside
// iOS / iPadOS or other single-process hosts (MIT License).
//
// Function pointer signatures match `accord_ios_engine_vtable_t` in `accord_ios_agent.h`.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Write `--accord-capabilities` JSON (UTF-8, NUL-terminated) into `out_buf`.
 * On success, stores byte length (excluding NUL) in `*out_len` (if non-NULL) and returns 0.
 * If `out_buf` is NULL or `out_cap` is too small (including NUL terminator), stores required
 * byte length (excluding NUL) in `*out_len` (if non-NULL) and returns non-zero.
 */
int accord_llamacpp_get_capabilities_json(
    void* ctx,
    char* out_buf,
    size_t out_cap,
    size_t* out_len
);

/*
 * Write `--accord-probe` JSON (UTF-8, NUL-terminated) into `out_buf`.
 * On success, stores byte length (excluding NUL) in `*out_len` (if non-NULL) and returns 0.
 * If `out_buf` is NULL or `out_cap` is too small (including NUL terminator), stores required
 * byte length (excluding NUL) in `*out_len` (if non-NULL) and returns non-zero.
 */
int accord_llamacpp_get_probe_json(
    void* ctx,
    char* out_buf,
    size_t out_cap,
    size_t* out_len
);

/*
 * Run the ACRD 0.6.0 stage worker in-process using `argv` (same CLI syntax as
 * `accord-engine-llamacpp accord-worker ...`).
 *
 * - `edge_secret_hex`: optional 64-char hex edge secret (NULL or "" falls back to env/file).
 * - `stop_flag`: optional pointer to cooperative stop flag; when non-NULL and set to non-zero,
 *   the worker exits cleanly and releases all model/context/Metal buffers before returning 0.
 * - `err_buf` / `err_cap`: optional NUL-terminated UTF-8 error buffer populated on non-zero return.
 */
int accord_llamacpp_run_worker(
    void* ctx,
    int argc,
    const char* const* argv,
    const char* edge_secret_hex,
    const volatile uint8_t* stop_flag,
    char* err_buf,
    size_t err_cap
);

/*
 * Engine-neutral link-time C-ABI symbols consumed by Accord's iOS worker shell
 * (`Accord/mobile/ios`). Thin forwarders to the `accord_llamacpp_*` entry points.
 */
const char* accord_ios_engine_plugin_name(void);

int accord_ios_engine_capabilities_json(
    void* ctx,
    char* out_buf,
    size_t out_cap,
    size_t* out_len
);

int accord_ios_engine_probe_json(
    void* ctx,
    char* out_buf,
    size_t out_cap,
    size_t* out_len
);

int accord_ios_engine_run_worker(
    void* ctx,
    int argc,
    const char* const* argv,
    const char* edge_secret_hex,
    const volatile uint8_t* stop_flag,
    char* err_buf,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif
