# `accord-engine-llamacpp`

[日本語版はこちら (ACCORD_PLUGIN_README.ja.md)](ACCORD_PLUGIN_README.ja.md)

`accord-engine-llamacpp` is an MIT-licensed [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`5dbb1917`, zero diffs under `ggml/`) plugin fork for [`Accord`](https://github.com/X8Z-poker/Accord) (`ACRD 0.6.0` / C-ABI v4).

- **Single-binary modes**: Covers Stage PP (`head`, `stage`, and `tail`, including same-process `--head-output`), Expert Fabric Host (`ACCORD_REMOTE_EXPERTS`), and Expert Fabric Worker (`--accord-expert-worker`, dynamically probing backend-supported GGML quantization formats).
- **Backends and targets**: Supports CPU (AVX2, AVX-512, NEON, KleidiAI), CUDA, Vulkan, Metal, HIP, OpenCL, and Qualcomm Hexagon NPU, plus an iOS/iPadOS static library target (`accord_llamacpp_worker`).
- **Upstream diff boundary**: See [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) for the isolated patch footprint and rebase checklist.

Register the binary with `accord` (or place it in the same directory as `accord`):

```bash
accord plugin add /path/to/accord-engine-llamacpp
accord plugin ls
```

> **Disclaimer**: Adapter and hook code in this fork was written with AI coding agents and has not received human line-by-line review or a third-party security audit.
> Hardware verification is limited to the maintainer's personal hardware setups.
> This software is provided **AS IS** under the MIT License, without warranty, liability, or any ongoing maintenance commitment.

---

## 1. Execution Modes & Argument Passing

### 1.1 Top-Level Binary Dispatch

`--accord-expert-worker` takes priority first; otherwise, the executable scans arguments before a literal `--` separator left-to-right and dispatches on the first matching flag:

- `--accord-expert-worker` (or `accord-expert-worker`, checked first): Runs the Expert Fabric TCP worker (`op = 24..=27`). Flags are passed directly with no `--` separator. When launched remotely via `StartExpertWorker`, `--cache-dir` and `--mmap-slab-dir` are rejected over the network; configure local paths in the worker's `<ACCORD_HOME>/local.toml` (`[local].expert_cache_dir`, `[local].expert_cache_max_gib`).
- `--accord-capabilities`: Prints the static capability manifest JSON (`protocol: "acrd-0.6"`) to `stdout` without initializing GPUs and exits `0`.
- `--accord-probe`: Loads registered `ggml` backends, prints hardware discovery JSON (`schema_version: 1`) to `stdout`, and exits `0`.
- `--help` / `-h`: Prints top-level usage to `stderr` and exits `0` (must appear before `--`; passing `--help` after `--` fails as an unknown `engine_args` flag).
- Default (`accord-worker` or `[outer flags] [-- <engine_args...>]`): Runs the Stage PP host or worker process when none of the flags above match.

### 1.2 Stage PP Argument Precedence & Restrictions

- **Outer flags (before `--`)**: Generated automatically by `accord`. Passing raw `llama.cpp` flags such as `-ngl`, `-fa`, `--cpu-moe`, `-b`, `-ub`, or `-ot` before `--` fails outer flag validation.
- **Inner `<engine_args>` (after `--`)**: For **Stage PP** workers, merged by `accord` in deterministic order (`cluster.toml [local].engine_args` -> worker `local.toml [local].engine_args` -> `cluster.toml [islands.<id>].engine_args` -> `accord up -- <ARGS>`) and evaluated left-to-right (**last-wins**). Whenever an inner flag overrides an outer ResourceBox value, the wrapper logs `[accord-wrapper:llamacpp] override: ...` to `stderr`. Note: `accord` does **not** forward `local.toml [local].engine_args` to `--accord-expert-worker` (`StartExpertWorker` receives only `cluster.toml [islands.<id>].engine_args`); if the same node can run both roles, avoid putting role-specific incompatible flags in `[local].engine_args`.
- **Flags forbidden after `--`**: The 25 Accord-managed boundary and topology flags (`--listen`, `--bind`, `--worker-id`, `--island`, `--edge-kind`, `--allowed-initiator-id`, `--allowed-initiator-roles`, `--secret-file`, `--stage-id`, `--role`, `--first-layer`, `--end-layer`, `--head-output`, `--model`, `--slice`, `--manifest-id`, `--slice-sha256`, `--virtual-slice`, `--plan-epoch`, `--wire-quant`, `--tap-layers`, `--draft-sha256`, `--devices`, `--device-vram-budgets`, `--device-splits`) are explicitly rejected after `--`. Outer-only flags (`--backend`, `--vram-budget-bytes`, `--spill-budget-bytes`, `--trace-stage`, `--trace-stage-log`) are also rejected as unknown arguments after `--`.
- **RAM budget interaction caveat**: Passing `--ram-budget-bytes` or `--memory-cap-bytes` after `--` clears any outer `--ram-keep-mib` constraint unless `--ram-keep-mib` is also explicitly specified after `--`. When both remain active, the effective cap is `min(ram_budget_mib, avail_ram_mib - ram_keep_mib)`.

---

## 2. Stage PP CLI Options

### 2.1 Tunable Engine Options (After `--` / `engine_args`)

Long flags accept either space-separated (`--flag val`) or inline (`--flag=val`) values unless noted otherwise.

#### Device & Threading

| Flag / Aliases | Default | Valid Values | Description & Caveats |
| :--- | :--- | :--- | :--- |
| `--device`, `--gpu`, `-dev <N>` | `0` (or outer `--device`) | `0..255` | Single-GPU device index within the selected backend. Rejected when multi-GPU `--devices` (2+ devices) is active. |
| `--cpu-cores`, `-t`, `--threads`, `--cpu-threads <SPEC>` | `auto` (`max(1, logical / 2)` if `logical > 2`, else `logical`) | Count `1..4096` or range/CSV (`0-7`, `0,2,4,6`) | Decode compute thread count (`cp.n_threads`). Range and CSV specs resolve to total thread count (`1..4096`). |
| `-tb`, `--threads-batch <SPEC>` | `auto` (matches `--threads`) | `0`, `auto`, count `1..4096`, or range/CSV | Prefill and batch thread count (`cp.n_threads_batch`). Accepted after `--` only. |

#### Context, Batching, KV Cache & Flash Attention

| Flag / Aliases | Default | Valid Values | Description & Caveats |
| :--- | :--- | :--- | :--- |
| `--ctx`, `--max-context`, `-c`, `--ctx-size <N>` | `8192` (clamped `>= 128` at context init) | `64..16777216` (`2^24`) | Context window length (`cp.n_ctx`). **Caveat**: Overriding after `--` does not update the `accord` HTTP gateway's `--ctx` limit; set `--ctx` on `accord up` so gateway and workers match. |
| `--kv`, `--kv-cache`, `-ctk <FMT>` | `auto` (`f16`) | `auto`, `f16` (`fp16`), `bf16`, `q8_0` (`q8`), `q4_0` (`q4`), `f32` (`fp32`) | Sets both K and V cache data types (`type_k`, `type_v`). Quantized KV (`q8_0`, `q4_0`) assumes Flash Attention support (`-ctk` is after `--` only). |
| `--max-chunk`, `-b`, `--batch-size <N>` | `auto` by backend/OS | `1..INT_MAX` (clamped `>= min_ubatch`) | Logical batch ceiling (`cp.n_batch`). `auto` defaults: `2048` on CUDA and HIP; `1024` on Vulkan, Metal, OpenCL, and desktop CPU; `512` on Hexagon and mobile (iOS/Android) CPU. |
| `-ub`, `--ubatch-size <N>` | `auto` by backend/OS | `1..INT_MAX` (clamped `min_ubatch..=n_batch`) | Physical micro-batch size (`cp.n_ubatch`, after `--` only). `auto` defaults: `1024` on CUDA, HIP, desktop Vulkan, and macOS Metal; `512` on OpenCL, CPU, and mobile Vulkan; `256` on Hexagon and iOS Metal. |
| `--max-window <N>` | `16` | `1..INT_MAX` (clamped to `1..16`) | Maximum speculative verification window rows. Sizes recurrent-state rollback snapshots (`n_rs_seq = max_window - 1` when a drafter can trigger rollback, else `0`). |
| `--flash-attn`, `-fa [MODE]` | `auto` | Bare `-fa` (`on`), `auto`, `on`/`1`/`true`, `off`/`0`/`false` | Flash Attention mode (`LLAMA_FLASH_ATTN_TYPE_*`). Accepted after `--` only. |
| `--io-timeout-secs <N>` | `600` | `0..86400` (`0` -> `600s`) | Per-connection ACRD TCP socket I/O timeout in seconds. |

#### Memory Budgets, GPU Offload & MoE Placement

| Flag / Aliases | Default | Valid Values | Description & Caveats |
| :--- | :--- | :--- | :--- |
| `--vram-reserve-mib`, `--vram-margin`, `--vram-margin-mb <N\|auto>` | `auto` | `0..INT_MAX` (outer); `auto`, `-1`, `0..INT_MAX` (inner) | Free VRAM headroom reserved during `ngl=auto` fit. `auto` reserves `1024 MiB` on discrete/desktop GPUs, `640 MiB` on iOS Metal with `mmap` (`256 MiB` with `--no-mmap`/`--mlock`), and `512 MiB` on UMA OpenCL, plus `768 MiB` compute scratch overhead (`320 MiB` on iOS Metal `--no-mmap`/`--mlock`, `0 MiB` extra on iOS Metal `mmap`). On Hexagon (when `GGML_HEXAGON_MBUF` is unset), single-session usable vmem caps at `2750 MiB` within UMA headroom. On Windows 11 WDDM, `>= 1728` is recommended. |
| `--ram-budget-bytes`, `--memory-cap-bytes <BYTES\|auto>` | `auto` (`-1`) | `0..UINT64_MAX` (outer); `auto`, `-1`, `0..UINT64_MAX` (inner) | Host RAM budget in bytes (`0` disables implicit CPU MoE auto-spill under `ngl=auto`). Passing this after `--` clears outer `--ram-keep-mib` unless `--ram-keep-mib` is re-specified after `--`. |
| `--ram-keep-mib <MIB\|auto>` | `auto` (unset) | `0..UINT64_MAX` (outer); `auto`, `-1`, `0..UINT64_MAX` (inner) | Minimum free host RAM in MiB to preserve (`avail_ram - ram_keep_mib`). Combined with `--ram-budget-bytes` via `min(...)`. |
| `-ngl`, `--n-gpu-layers <auto\|all\|N>` | `auto` (`-1`) | `auto` (`-1`), `all` (`999`), `0..INT_MAX` | GPU layer offload count (after `--` only). `auto` sets `0` on CPU; on GPU, fits all stage layers (`999`) if weights + KV + scratch fit usable VRAM. For MoE models exceeding usable VRAM (when `-ot` is empty and `ram_cap != 0`), `auto` retains dense attention/GDN/KV on GPU (`ngl=999`) and spills excess MoE layers to host RAM (`n_cpu_moe` / `cpu_moe`) before dropping dense layers. |
| `--cpu-moe [BOOL]` | `false` | Bare flag (`true`) or `=BOOL` | Places all MoE expert tensors (`blk.*.ffn_(gate\|up\|down\|gate_up)_exps`) in host CPU memory (after `--` only). |
| `--n-cpu-moe`, `-ncmoe <N>` | `0` | `0..INT_MAX` | Places MoE expert tensors of the first `N` layers in the assigned stage (`[stage_lo .. min(stage_hi, stage_lo + N))`) in host CPU memory (after `--` only). |
| `--op-offload [BOOL]`, `--no-op-offload` | `auto` (`false` if CPU MoE active, else `true`) | Bare flag or `=BOOL` (`--no-op-offload` takes no value) | Controls `cp.op_offload` for host-resident tensor ops (after `--` only). Defaults to `false` when `cpu_moe` or `n_cpu_moe > 0` is active to prevent per-token PCIe weight copies. |
| `--moe-cache-size <SIZE>` | `0` (auto on GPU EP Host, else disabled) | Bytes or `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB` (1024-based) | Allocates a GPU VRAM ClassLRU cache for host-resident MoE experts (`cp.moe_cache_size`, after `--` only). When omitted (`0`) on a non-Hexagon GPU MoE backend with non-empty `ACCORD_REMOTE_EXPERTS`, auto-computed from usable VRAM headroom (minimum `256 MiB`). |
| `-ot`, `--override-tensor <REGEX=BUFT>` | empty | Non-empty `llama.cpp` buffer override spec (repeatable) | Appends raw `tensor_buft_overrides` rules (after `--` only). Passing any `-ot` rule disables implicit MoE `cpu_moe` / `n_cpu_moe` auto-fit under `-ngl auto`. |
| `--mmap [BOOL]`, `--no-mmap` | `auto` | Bare flag or `=BOOL` (`--no-mmap` takes no value) | Overrides model load mode (after `--` only). When unset, uses eager RAM (`NONE`) for CPU MoE if stage weights fit safe RAM headroom (`min(avail - 4 GiB, 75% avail)` and `<= ram_cap`), or falls back to `MMAP` to prevent OOM (iOS Metal defaults to `MMAP`). |
| `--mlock [BOOL]`, `--no-mlock` | `false` | Bare flag or `=BOOL` (`--no-mlock` takes no value) | Locks model weights in physical RAM (`MLOCK` with `--no-mmap`, else `MMAP_MLOCK`; after `--` only). |
| `--no-host [BOOL]`, `--host-buf [BOOL]` | `auto` (`true` on Hexagon unless `GGML_HEXAGON_HOSTBUF!=0`, else `false`) | Bare flag or `=BOOL` | Controls `mp.no_host` (`--host-buf` is the inverse of `--no-host`; after `--` only). Defaults to `no_host=true` on Hexagon NPU to avoid FastRPC IOVA exhaustion and RMS_NORM host-buffer corruption. |

#### Speculative Decoding & Logging

| Flag / Aliases | Default | Valid Values | Description & Caveats |
| :--- | :--- | :--- | :--- |
| `--drafter <MODE>` | `auto` | `auto`, `none` (`off`), `mtp` (`nextn`), `dflash2` (`dflash`), `draft` (`external`) | Output-owner speculative drafter mode. `auto` selects `--draft-model` (auto-detecting DFlash/DFlash2, external MTP, or standard draft GGUF) if given, else embedded MTP/NextN layers if present in the target GGUF, else `none`. |
| `--no-draft` | — | Bare flag (no value) | Disables speculative drafting; alias for `--drafter none` (after `--` only). |
| `--draft-model <PATH>` | empty | Path to `.gguf` file | Companion draft GGUF (DFlash/DFlash2, external MTP, or autoregressive draft model). Reserves `draft_gguf_bytes + 512 MiB` during GPU VRAM auto-fit when `--draft-ngl != 0`. |
| `--draft-max`, `--draft-n-max <auto\|0\|N>` | `0` (`auto`) | `auto`, `0`, `1..INT_MAX` | Maximum draft tokens proposed per step, clamped to `max_window - 1` (after `--` only). **Warning**: `0` means `auto`, **not** disabled; use `--drafter none` or `--no-draft` to turn drafting off. `auto` caps: DFlash/DFlash2 `block_size - 1` (or `min(max_window - 1, 7)`), external MTP `min(max_window - 1, 4)`, embedded MTP `min(max_window - 1, 5)` (and `<= n_mtp_layers` when chained), external draft `min(max_window - 1, 5)`. |
| `--draft-p-min <FLOAT>` | `0.05` | `0.0..=1.0` | Minimum top-1 softmax probability required to accept a proposed draft token (after `--` only). |
| `--draft-ngl`, `--n-gpu-layers-draft`, `-ngld <auto\|all\|N>` | `auto` (`-1`) | `auto` (`-1`), `all` (`999`), `0..INT_MAX` | GPU layer offload count for `--draft-model` (after `--` only). `auto` resolves to `999` on GPU backends and `0` on CPU. |
| `--verbose-llama-log [BOOL]` | `false` | Bare flag or `=BOOL` | Retains upstream `llama.cpp` `INFO`/`DEBUG` startup logs on `stderr` (after `--` only; default suppresses below `WARN` so wrapper diagnostics fit within `accord`'s 32-line stderr tail). |

### 2.2 Accord-Managed Outer Flags (Before `--` Only)

These flags are generated by `accord` when spawning stage processes (`--ctx`, `--kv`, `--device`, `--drafter`, `--draft-model`, `--io-timeout-secs`, `--vram-reserve-mib`, `--ram-budget-bytes`, `--ram-keep-mib`, `--cpu-cores`, `--max-chunk`, and `--max-window` are also accepted before `--` as outer ResourceBox inputs). Note that Stage PP mode does **not** accept `--secret-file` on the CLI; stage authentication uses either the C API secret parameter or the `ACCORD_EDGE_SECRET_FILE` / `ACCORD_CLUSTER_SECRET` environment variables (whereas `--accord-expert-worker` accepts `--secret-file <PATH>` directly).

| Outer Flag | Default | Description |
| :--- | :--- | :--- |
| `--model`, `--slice <PATH>` | required | Source GGUF or stage slice file path. |
| `--listen`, `--bind <ADDR>` | `127.0.0.1:30552` | TCP bind address (`tcp://` prefix is stripped if present). |
| `--worker-id <ID>` | `llamacpp.stage_0` | Responder peer ID (takes precedence over `--island`). |
| `--island <ID>` | — | Fallback responder peer ID when `--worker-id` is omitted. |
| `--allowed-initiator-id <ID>` | any | Restrict accepted ACRD initiator peer ID. |
| `--stage-id <N>` | `0` | Stage index (`0..65535`). |
| `--role <head\|stage\|tail>` | `tail` (`head` if `--head-output`) | ACRD stage role. |
| `--first-layer <LO>` | `0` | Inclusive start layer index (`>= 0`). |
| `--end-layer <HI>` | `total_layers` | Exclusive end layer index (`> first_layer`). |
| `--head-output [BOOL]` | `false` | Runs the stateless output head and drafter inside Stage 0 (`--first-layer 0`, `--role head`, `end_layer < total_layers`). |
| `--wire-quant <FMT>` | `q8_0` | Inter-stage activation quantization (`q8_0`/`q8`, `bf16`, `f16`/`fp16`, `f32`/`fp32`). |
| `--tap-layers <CSV>` | empty | Comma-separated 0-based post-layer tap indices inside `[first_layer, end_layer)` for multi-stage DFlash2. |
| `--manifest-id <HEX64>` | zeros | 64-character hex model manifest SHA-256. |
| `--slice-sha256 <HEX64\|virtual>` | zeros | 64-character hex slice SHA-256, or `virtual` to enable `--virtual-slice`. |
| `--virtual-slice [BOOL]` | `false` | Load `[first_layer, end_layer)` directly from the unsplit GGUF. |
| `--plan-epoch <U64>` | `1` | Monotonic execution plan epoch. |
| `--backend <NAME>` | `auto` | Compute backend (`auto`, `cuda`, `vulkan`/`vk`, `metal`, `hip`/`rocm`, `opencl`/`cl`, `hexagon`/`htp`, `cpu`). |
| `--devices <CSV>` | empty | Distinct GPU indices (`0..255`, e.g. `0,1`) for multi-GPU stage coalescing. |
| `--device-vram-budgets <CSV>` | empty | Per-device VRAM byte caps (count must equal `--devices`). |
| `--device-splits <CSV>` | empty | Strictly increasing layer split indices (count must equal `len(--devices) - 1`). |
| `--vram-budget-bytes <BYTES>` | `auto` | ResourceBox VRAM cap in bytes. |
| `--spill-budget-bytes <BYTES>` | `auto` | ResourceBox disk spill budget metadata in bytes. |
| `--trace-stage [BOOL]` | `false` | Enable per-stage execution trace logging. |
| `--edge-kind`, `--allowed-initiator-roles`, `--draft-sha256`, `--trace-stage-log` | — | Accepted before `--` as compatibility no-ops. |

---

## 3. Expert Fabric (EP) Options

### 3.1 EP Worker CLI Flags (`--accord-expert-worker`)

Pass these flags directly after `--accord-expert-worker` (do not insert `--`).

| Flag | Default | Valid Values | Description & Caveats |
| :--- | :--- | :--- | :--- |
| `--listen <HOST:PORT>` | `0.0.0.0:30552` | `<host:port>` or `tcp://<host:port>` | TCP listen address for Expert Fabric RPCs (`op = 24..=27`). |
| `--backend <NAME>` | `cpu` | `cpu`, `cuda`, `vulkan` (`vk`), `metal`, `opencl` (`cl`), `hexagon` (`htp`), `hip` (`rocm`), `auto` | Compute backend for `ggml_mul_mat_id` 3D expert slabs. |
| `--gpu <INDEX>` | `0` | `>= 0` | GPU device index for non-CPU backends (clears `--device` name filter). |
| `--device <NAME\|INDEX>` | unset | Non-negative index or name substring | Selects a non-CPU `ggml` device by index or case-insensitive name/description match. |
| `--threads <N>` | `auto` (physical cores) | `1..GGML_MAX_N_THREADS` | CPU threadpool worker count. Auto-detects physical CPU cores; pinning physical core count is recommended on SMT x86 CPUs (e.g. `--threads 8` on 8C/16T). |
| `--poll <0..100>` | `50` | `0..100` | CPU threadpool spin-poll level (`0` disables busy-spin; `100` spins continuously). |
| `--max-ram-gib <FLOAT>` | `auto` | `> 0.0` | Soft memory cap in GiB for expert slabs. `auto`: CPU `min(avail - 4 GiB, 75% avail)`; desktop GPU `free_vram - 1728 MiB`; Hexagon `min(avail - 2 GiB, 60% avail)` (or `GGML_HEXAGON_MBUF - 512 MiB`); Android UMA clamped to `min(avail - 2 GiB, 60% avail)`; iOS Metal `metal_working_set - 640 MiB` with `--mmap-slabs` (`safe_ios_avail - 512 MiB` without). |
| `--hexagon-sessions <auto\|1..4>` | `auto` (or `ACCORD_HEXAGON_SESSIONS`) | `auto`, `1..4` (supports `=VAL`) | Partitions layers contiguously across virtual Hexagon sessions (`HTP0:0..N-1`) via Painter's Partition DP when `--device` is unset and `--gpu 0`. `auto` uses `1` for budgets `<= 3.1 GiB`, else `clamp(ceil(budget / 3.0 GiB), 1, 4)`. |
| `--cache-dir <DIR>` | disabled | Non-empty directory path | Local SSD cache directory for content-addressed (`model_hash` + geometry + layer/expert ID) persistence across restarts. **Worker `local.toml` (`[local].expert_cache_dir`) or standalone CLI only**; rejected in remote `StartExpertWorker` `engine_args`. |
| `--cache-max-gib <FLOAT>` | unlimited | `> 0.0` | Maximum disk space in GiB used by `--cache-dir` (also settable via `[local].expert_cache_max_gib`). |
| `--mmap-slabs`, `--no-mmap-slabs`, `--mmap-slabs=<BOOL>` | `off` (`true` on iOS Metal via `accord`) | Bare flags or `=BOOL` | Uses read-only page-aligned file-backed `mmap` slabs via `buffer_from_host_ptr` (**Metal** and **CPU** backends only; unsupported on OpenCL and discrete GPUs without host-pointer mapping). Enabled by default on iOS/iPadOS Metal via `accord` to keep weights off Jetsam `phys_footprint`. |
| `--mmap-slab-dir <DIR>` | `<cache-dir>/mmap_slabs` or `<TMPDIR>/accord_mmap_slabs_*` | Non-empty directory path | Directory for `--mmap-slabs` backing files (implies `--mmap-slabs`). **Local/standalone only**; rejected in remote `StartExpertWorker` `engine_args`. |
| `--no-residency` | `off` | Bare flag | Sets `GGML_METAL_NO_RESIDENCY=1` before Metal backend initialization. |
| `--worker-id`, `--peer-id <ID>` | `accord-expert-worker` | Non-empty peer ID | Responder peer ID used in the ACRD mutual authentication handshake. |
| `--allowed-initiator-id <ID>` | empty (any) | Peer ID string | Optional initiator peer ID filter. |
| `--secret-file <PATH>` | empty (env fallback) | File path (`0600` on Unix) | Path to a 64-character hex shared secret file (falls back to `ACCORD_EDGE_SECRET_FILE` or `ACCORD_CLUSTER_SECRET`). |
| `--io-timeout-secs <N>` | `300` | `0..86400` (`0` -> `300s`) | Per-connection socket I/O timeout in seconds. Raise to `600` for manual standalone runs streaming multi-GiB loads over 1GbE or USB. |
| `--selftest` | `off` | Bare flag | Runs unit tests, all 4 activation types (`SwiGLU`, `GeGLU`, `ReGLU`, `SiLU_NoGate`), quant/grouped-GEMM parity, and TCP C-ABI v4 loopback checks, then exits. |
| `--selftest-mmap-ladder` | `off` | Bare flag | Runs a staged read-only `mmap` slab memory-ladder diagnostic up to device headroom, removes temporary files, and exits. |
| `--selftest-perf` | `off` | Bare flag (+ tuning flags) | Runs up to 4 Decode-1T and Prefill-Batch microbenchmark cases (3 when `active_k == 8` or `experts < 8`) and exits. Tunable via `--quant <TYPE>` (`q4_k`), `--embd <N>` (`2048`), `--ff <N>` (`1536`), `--experts <N>` (`32`), `--layers <N>` (`8`), `--active-k <N>` (`4`), and `--iters <N>` (`32`). |
| `--help`, `-h` | — | Bare flag | Prints `--accord-expert-worker` usage to `stderr` and exits `0`. |

### 3.2 EP Host Requirements & Behavior

For `accord-engine-llamacpp` to offload cold MoE experts as an Expert Fabric Host, all of the following conditions must hold:

1. **Compiled with remote expert support**: Built with `-DACCORD_WIRE_C_INCLUDE_DIR` and `-DACCORD_WIRE_C_LIB` pointing to `accord-wire-c` (C-ABI v4), which automatically enables the CMake variable `LLAMA_ACCORD_REMOTE_EXPERTS` (defining `LLAMA_HAVE_ACCORD_REMOTE_EXPERTS=1` at compile time).
2. **GPU execution with host-resident MoE weights**: A GPU backend must be active (`split_mode != TENSOR`), and at least one layer's MoE expert tensors must reside in host CPU memory (via `-ngl auto` overflow fit, `--cpu-moe`, or `--n-cpu-moe N`).
3. **Non-zero `cp.moe_cache_size`**: `llama_moe_cache` requires `cp.moe_cache_size > 0` large enough to hold at least `n_expert_used` slots. When `-- --moe-cache-size` is omitted (`0`) on a non-Hexagon GPU MoE backend with non-empty `ACCORD_REMOTE_EXPERTS`, `accord-engine-llamacpp` auto-computes `cp.moe_cache_size` from usable VRAM headroom.
4. **Standard split 3D SwiGLU MoE tensors**: Eligible layers must have contiguous host-resident 3D `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` tensors with uniform `(n_embd, ff_dim, n_experts)` geometry supported by the worker, without fused `ffn_gate_up_exps`, expert biases, `ffn_post_exp_norm`, `swiglu_clamp_exp`, weight/input scale tensors, or Hadamard rotation.
5. **First endpoint only**: `ACCORD_REMOTE_EXPERTS` connects to a single worker (`host:port`). If multiple comma-separated endpoints are set, `accord-engine-llamacpp` logs a warning and connects only to the first `host:port` entry, assigning tail experts (`n_experts - 1` downward) round-robin across eligible layers.

---

## 4. Environment Variables

### 4.1 Expert Fabric Host Variables

| Variable | Default | Scope | Description |
| :--- | :--- | :--- | :--- |
| `ACCORD_REMOTE_EXPERTS` | unset | EP Host | Target EP worker TCP address (`host:port`). If comma-separated, only the first entry is used. |
| `ACCORD_REMOTE_EXPERTS_SECRET` | unset | EP Host | 64-character hex (32-byte) shared HMAC secret. Takes precedence over `ACCORD_REMOTE_EXPERTS_SECRET_FILE`; zeroized immediately after connect when reconnect is disabled (`ACCORD_REMOTE_EXPERTS_RECONNECT_MAX=0`), or retained in memory and zeroized on teardown when reconnect is enabled. |
| `ACCORD_REMOTE_EXPERTS_SECRET_FILE` | unset | EP Host | Path to a regular file (`0600` on Unix, `<= 256 KiB`) containing a 64-character hex secret on line 1. |
| `ACCORD_REMOTE_EXPERTS_QUANT` | `q8_0` | EP Host | Activation wire quantization (`q8_0`/`q8`, `bf16`, `f16`/`fp16`, `f32`/`fp32`). Automatically falls back from `q8_0` to `f16` when unset and `n_embd % 32 != 0` (explicit `q8_0` with `n_embd % 32 != 0` fails). |
| `ACCORD_REMOTE_EXPERTS_FRAC` | `0.35` | EP Host | Per-layer expert fraction (`0.0..=1.0`, clamped) requested for remote offload (`<= 0.0` disables remote offload). Left unset by `accord up` for user tuning. |
| `ACCORD_REMOTE_EXPERTS_MAX_GIB` | worker `max_ram_bytes` | EP Host | Non-negative float cap in GiB bounding remote expert RAM (`min(worker_max_ram, cap)`; `0.0` disables remote offload). |
| `ACCORD_REMOTE_EXPERTS_TIMEOUT_S` | `0` (`300s` C-ABI default) | EP Host | Unsigned integer socket I/O timeout in seconds for EP client RPCs (`0` uses the `300s` client default). |
| `ACCORD_REMOTE_EXPERTS_RECONNECT_MAX` | `3` | EP Host | Maximum bounded reconnect and `KEEP_EXISTING` resync attempts on transport drops (`0..=10`, clamped; `0` disables reconnect). Non-transport RPC errors fail closed without retry. |

### 4.2 Authentication & Worker Runtime Variables

| Variable | Default | Scope | Description |
| :--- | :--- | :--- | :--- |
| `ACCORD_EDGE_SECRET_FILE` | unset | Stage / EP Worker | Path to a 64-character hex secret file (`0600` on Unix; `"raw:"` prefix forbidden) read by `accord-wire-c` when no in-memory secret or `--secret-file` is given. |
| `ACCORD_CLUSTER_SECRET` | unset | Stage / EP Worker | Fallback 64-character hex secret string read by `accord-wire-c` when neither `--secret-file` nor `ACCORD_EDGE_SECRET_FILE` is set. |
| `ACCORD_HEXAGON_SESSIONS` | unset (`auto`) | EP Worker (Hexagon) | Virtual Hexagon session count (`auto` or `1..4`) used when `--hexagon-sessions` is not passed on the CLI. |
| `ACCORD_MTP_DEV` | `1` (enabled) | Stage PP (MTP) | Enables zero-copy GPU `h_nextn` state handoff for embedded and external MTP on single-GPU runs. Set `0` to force host-memory state copies. |
| `LLAMA_DFLASH_DEV` | `1` (enabled) | Stage PP (DFlash2) | Enables zero-copy GPU `layer_inp_dev` feature handoff when all DFlash/DFlash2 tap layers are local, strictly ascending, not in `--head-output` mode, and on a single GPU. Set `0` to force host concatenation. |
| `ACCORD_HOME` | OS default | Stage / EP Worker | Accord data directory; on Android OpenCL builds, `<ACCORD_HOME>/cl-cache` is used when `GGML_OPENCL_KERNEL_CACHE_DIR` is unset. |
| `TMPDIR` | `/tmp` (`/data/local/tmp` on Android) | EP Worker (Unix) | Temporary directory root for ephemeral `--mmap-slabs` files and `--selftest` secret files. |

### 4.3 MoE Cache & Backend Variables

| Variable | Default | Scope | Description |
| :--- | :--- | :--- | :--- |
| `LLAMA_MOE_CACHE_IN_GRAPH` | `1` (enabled) | Stage PP (`--moe-cache-size`) | Enables device-side in-graph cache lookup/fill for micro-batches of `<= 8` tokens. Automatically disabled when `ACCORD_REMOTE_EXPERTS`, CPU miss share, Hadamard rotation, or trace logging is active; set `0` to force host lookup. |
| `GGML_HEXAGON_HOSTBUF` | `0` (auto-set when unset on Stage PP `hexagon` / Android `auto` and Android `--accord-probe`) | Stage PP / Probe (Hexagon) | Auto-set to `0` before backend load on Stage PP (`hexagon` or Android `auto`, paired with `mp.no_host = true`) and Android `--accord-probe` to prevent Hexagon v73 IOVA exhaustion and RMS_NORM corruption; EP worker keeps `ggml-hexagon` default `true`. Set `1` to re-enable Hexagon rpcmem host buffers. |
| `GGML_HEXAGON_MBUF` | `512M,1G,0` (`total=0` = unconstrained) | Stage / EP Worker (Hexagon) | Upstream `ggml-hexagon` 3-element CSV `dyn,static,total` cap (default `512M,1G,0`). Only the 3rd element (`total`) affects reported device memory (passing a single value such as `4G` only changes `dyn`); when `total > 0`, auto-fit sizes from `total - 512 MiB` (reserving `512 MiB` for HTP scratch) instead of system `MemAvailable`. |
| `GGML_HEXAGON_DEVICES` | auto (`HTP0:0,..` on multi-session) | EP Worker (Hexagon) | Explicit Hexagon virtual device list. If already non-empty in the environment, `--hexagon-sessions` leaves it unchanged. |
| `GGML_METAL_NO_RESIDENCY` | unset (`0`) | Stage / EP Worker (Metal) | Disables Metal residency sets when set to `1` before backend initialization (also set by `--no-residency` on EP Worker). |
| `GGML_OPENCL_KERNEL_CACHE_DIR` | `<ACCORD_HOME>/cl-cache` (Android) | Stage / EP Worker (OpenCL) | Directory for compiled OpenCL kernel cache files; auto-populated and created on Android when unset. |

Purely upstream tuning knobs and general engine options are documented in the upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) docs and `--help`.

---

## 5. Configuration Examples

### 5.1 Stage PP Passthrough Flags

Forward Flash Attention, quantized KV cache, and Windows 11 WDDM VRAM margin flags to the Host stage process via `accord up --` (note that `--vram-reserve` is an `accord up` CLI flag, distinct from the engine inner flag `--vram-reserve-mib` after `--`):

```bash
accord up /models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
  --ctx 32768 --kv q8 --vram-reserve 1728 \
  -- -fa on
```

### 5.2 Expert Fabric (EP) Host

Enable the GPU VRAM MoE cache (`--moe-cache-size 2G`) and tune `ACCORD_REMOTE_EXPERTS_FRAC` when running `accord-engine-llamacpp` as an EP Host:

```bash
ACCORD_REMOTE_EXPERTS_FRAC=0.45 \
accord up /models/Qwen3.8-125B-UD-IQ4_XS.gguf \
  -c cluster.toml \
  -- --cpu-moe --moe-cache-size 2G -fa on
```

### 5.3 Expert Fabric (EP) Worker

Configure worker-local SSD expert caching and thread count in `<ACCORD_HOME>/local.toml` on the worker machine (used automatically by `accord link`):

```toml
[local]
engine = "accord-engine-llamacpp"
backend = "cpu"
expert_threads = 8
expert_cache_dir = "/var/cache/accord-ep"
expert_cache_max_gib = 40.0
```

Because `accord` does **not** merge `local.toml [local].engine_args` into `--accord-expert-worker` (to prevent stage-only flags from breaking expert workers), pass extra EP worker flags (such as `--poll`) via `cluster.toml [islands.<id>].engine_args` on the coordinator host instead:

```toml
[islands.ep_cpu]
role = "expert"
engine_args = ["--poll", "50"]
```

Or run `--accord-expert-worker` manually as a standalone authenticated process (example IP uses RFC 5737 `TEST-NET-1`):

```bash
accord-engine-llamacpp --accord-expert-worker \
  --listen 192.0.2.30:30552 \
  --backend cpu \
  --threads 8 \
  --max-ram-gib 20 \
  --cache-dir /var/cache/accord-ep \
  --secret-file /etc/accord/ep_secret.hex \
  --io-timeout-secs 600
```

---

## 6. Source Build & Repository Guides

<details>
<summary>Building from Source & Verification</summary>

First, build `accord-wire-c` (C-ABI v4) from [`X8Z-poker/Accord`](https://github.com/X8Z-poker/Accord):

```bash
cd /path/to/Accord
cargo build --release -p accord-wire-c
```

Next, from the `accord-engine-llamacpp` repository root, configure and build `accord-engine-llamacpp` out-of-tree, pointing to `accord_wire.h` and the compiled `accord-wire-c` library:

```bash
cd /path/to/accord-engine-llamacpp
cmake -S . -B /path/to/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_ACCORD_WORKER=ON \
  -DACCORD_WIRE_C_INCLUDE_DIR=/path/to/Accord/crates/accord-wire-c/include \
  -DACCORD_WIRE_C_LIB=/path/to/Accord/target/release/libaccord_wire_c.a
cmake --build /path/to/build --target accord-engine-llamacpp accord_llamacpp_wrapper_test test-accord-remote-experts -j
```

Backend and platform notes:

- Add `-DGGML_CUDA=ON`, `-DGGML_VULKAN=ON`, `-DGGML_METAL=ON`, or `-DGGML_HIP=ON` for GPU backends.
- On Linux `x86_64` local builds, add `-DGGML_NATIVE=ON` (or `-DCMAKE_CXX_FLAGS="-march=native"`) to enable instruction sets supported by the build host (e.g., AVX2/AVX-512/FMA/F16C).
- On Windows MSVC, pass `accord_wire_c.dll.lib` to `-DACCORD_WIRE_C_LIB` and place `accord_wire_c.dll` next to `accord-engine-llamacpp.exe`.
- For iOS/iPadOS static library builds, add `-DLLAMA_ACCORD_IOS_STATIC=ON` (produces target `accord_llamacpp_worker`).

Verify the build with CTest, capability/hardware probes, and the Expert Fabric loopback self-test:

```bash
ctest --test-dir /path/to/build -R "accord_llamacpp_wrapper_test|test-accord-remote-experts" --output-on-failure
/path/to/build/bin/accord-engine-llamacpp --accord-capabilities
/path/to/build/bin/accord-engine-llamacpp --accord-probe
/path/to/build/bin/accord-engine-llamacpp --accord-expert-worker --backend cpu --selftest
```

</details>

- [AGENTS.md](AGENTS.md) — Plugin repository rules, diff boundaries, and verification checklist.
- [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) — Upstream `llama.cpp` patch footprint and synchronization workflow.
- [LICENSE](LICENSE) — MIT License.
