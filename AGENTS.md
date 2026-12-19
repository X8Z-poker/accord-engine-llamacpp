# AGENTS.md — accord-engine-llamacpp

This repository is the **MIT-licensed Accord `ACRD 0.6.0` plugin fork** of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp). Upstream `ggml-org/llama.cpp` PR-submission rules do not apply here.

## 1. Keep Upstream Diffs Thin and Rebase-Friendly

- Keep all Accord plugin code under `tools/accord-worker/` (`acrd_worker.cpp`, `acrd_expert_worker.{cpp,hpp}`, `acrd_expert_cache.hpp`, `acrd_expert_mmap.hpp`, `acrd_wrapper.hpp`, `acrd_drafter.hpp`, `acrd_dflash2.hpp`, `acrd_ext_mtp.hpp`, `acrd_worker_ios.h`, `acrd_wrapper_test.cpp`).
- Keep shared multi-stage core helpers consolidated in `src/llama-accord-stage.h`, remote expert host integration in `src/accord-remote-experts.{h,cpp}` and `src/llama-moe-cache.{h,cpp}`, and minimize per-file changes under `src/` and `src/models/`.
- Single-stage defaults (`il_load_end == -1`, `il_start == 0`, `il_end == -1`, `load_output_head == false`, `skip_output_head == false`) must remain behavior-identical to upstream `llama.cpp`.
- See [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) and [ACCORD_PLUGIN_README.md](ACCORD_PLUGIN_README.md) before modifying core hooks or syncing with upstream (keep this `AGENTS.md` on rebase).

## 2. License and Repository Hygiene

- **MIT License**: Do not copy code, kernels, or test assets from copyleft (GPL/AGPL) or non-MIT third-party engines.
- **No private IPs or personal paths**: Never include RFC 1918 LAN IPs (`10/8`, `172.16/12`, `192.168/16`) or personal home directory paths in code, tests, examples, or docs. Use `127.0.0.1` or RFC 5737 `TEST-NET` (`192.0.2.x`, `198.51.100.x`, `203.0.113.x`) for examples.
- **No unrequested `git push`**: Keep changes as local commits until the user explicitly asks to push.

## 3. Code Style and Verification

- Write standard, portable C++17 using public `llama.h` and `accord_wire.h` APIs in `tools/accord-worker/` (avoid depending on `common/` internals or adding OS-specific mobile hacks to core `llama.cpp`).
- Build outside the repository tree; do not leave untracked build artifacts or temporary files in the repo.
- After changes, verify:
  1. `accord_llamacpp_wrapper_test` and `test-accord-remote-experts` pass.
  2. `accord-engine-llamacpp --accord-capabilities` and `--accord-probe` succeed.
  3. `accord-engine-llamacpp --accord-expert-worker --backend cpu --selftest` passes.
  4. Any multi-stage or drafter change passes greedy parity against single-stage `--drafter none`.
  5. Zero license or hygiene leaks across modified files.
