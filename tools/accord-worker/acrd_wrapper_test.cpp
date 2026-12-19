// tools/accord-worker/acrd_wrapper_test.cpp - Unit tests for Accord ResourceBox + raw engine_args
// wrapper for `accord-engine-llamacpp` (MIT License; header-only, no GPU or llama.cpp required).
#include "acrd_wrapper.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_cpu_cores() {
    using namespace accord_llama_wrapper;
    CHECK(parse_cpu_cores_spec("8") == 8);
    CHECK(parse_cpu_cores_spec("0-17") == 18);
    CHECK(parse_cpu_cores_spec("0-3,8-11") == 8);
    CHECK(parse_cpu_cores_spec("0,2,4,6") == 4);
    CHECK(parse_cpu_cores_spec(" 0 - 3 , 6 ") == 5);
    for (const char* bad : {"0", "", "   ", "7-2", "abc", "0-3,", ",0-3", "1,,2", "-4", "+4", "0-5000", "4097"}) {
        bool threw = false;
        try {
            (void) parse_cpu_cores_spec(bad);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_preserves_native_auto_defaults_when_omitted() {
    using namespace accord_llama_wrapper;
    const char* argv[] = {
        "accord-engine-llamacpp", "accord-worker",
        "--listen", "tcp://127.0.0.1:30552",
        "--worker-id", "llamacpp.stage_0",
        "--model", "model.gguf",
        "--stage-id", "0",
        "--role", "tail",
        "--first-layer", "0",
        "--end-layer", "40",
        "--slice-sha256", "VIRTUAL",
    };
    const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 44ull * kGiB);
    CHECK(lp.listen_addr == "127.0.0.1:30552");
    CHECK(lp.worker_id == "llamacpp.stage_0");
    CHECK(lp.virtual_slice);
    CHECK(lp.slice_hex.empty());
    CHECK(lp.backend == "auto");
    CHECK(lp.device_idx == 0);
    CHECK(lp.multi_devices.empty());
    CHECK(lp.device_vram_budgets.empty());
    CHECK(lp.device_splits.empty());
    CHECK(lp.max_context == 8192);
    CHECK(lp.kv_str.empty());
    CHECK(!lp.draft);
    CHECK(lp.drafter_mode == "auto");
    CHECK(lp.draft_max == 0);
    CHECK(std::fabs(lp.draft_p_min - 0.05f) < 1e-6f);
    CHECK(lp.draft_ngl == -1);
    CHECK(!lp.verbose_llama_log);
    CHECK(!lp.trace_stage);
    CHECK(!lp.resource_box.vram_budget_bytes.has_value());
    CHECK(!lp.resource_box.vram_reserve_mib.has_value());
    CHECK(!lp.resource_box.ram_budget_bytes.has_value());
    CHECK(!lp.resource_box.ram_keep_mib.has_value());
    CHECK(!lp.resource_box.spill_budget_bytes.has_value());
    CHECK(!lp.resource_box.cpu_cores.has_value());
    CHECK(!lp.resource_box.max_chunk.has_value());
    CHECK(!lp.resource_box.max_window.has_value());
    CHECK(lp.n_gpu_layers == -1);
    CHECK(lp.n_threads == 0);
    CHECK(lp.n_threads_batch == 0);
    CHECK(lp.n_batch == 0);
    CHECK(lp.n_ubatch == 0);
    CHECK(lp.max_window == 16);
    CHECK(lp.vram_reserve_mib == -1);
    CHECK(lp.ram_cap_mib == -1);
    CHECK(!lp.cpu_moe);
    CHECK(lp.n_cpu_moe == 0);
    CHECK(!lp.op_offload.has_value());
    CHECK(lp.moe_cache_size_bytes == 0);
    CHECK(lp.flash_attn == -1);
    CHECK(!lp.use_mmap.has_value());
    CHECK(!lp.use_mlock);
    CHECK(lp.override_tensors.empty());
    CHECK(lp.overrides.empty());
    CHECK(lp.summary_line.find("[accord-wrapper:llamacpp]") != std::string::npos);
    CHECK(lp.summary_line.find("vram_budget=auto") != std::string::npos);
    CHECK(lp.summary_line.find("overrides=0") != std::string::npos);
    CHECK(lp.summary_line.find("dev=0") != std::string::npos);
    CHECK(lp.summary_line.find("drafter=auto") != std::string::npos);
}

void test_group_a_all_flags_and_island_fallback() {
    using namespace accord_llama_wrapper;
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--bind", "192.0.2.10:30553",
            "--island", "island_alpha",
            "--edge-kind", "host-to-worker",
            "--allowed-initiator-id", "accord_host",
            "--allowed-initiator-roles", "host,gateway",
            "--stage-id", "2",
            "--role", "stage",
            "--first-layer", "4",
            "--end-layer", "20",
            "--slice", "slice.gguf",
            "--manifest-id", "deadbeef",
            "--slice-sha256", "cafebabe",
            "--virtual-slice",
            "--plan-epoch", "7",
            "--wire-quant", "bf16",
            "--tap-layers", "5,10,15",
            "--backend", "CUDA",
            "--device", "1",
            "--max-context", "16384",
            "--kv-cache", "q8_0",
            "--drafter", "none",
            "--draft-model", "draft.gguf",
            "--draft-sha256", "0123456789abcdef",
            "--io-timeout-secs", "120",
            "--trace-stage",
            "--trace-stage-log", "trace.jsonl",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 44ull * kGiB);
        CHECK(lp.listen_addr == "192.0.2.10:30553");
        CHECK(lp.worker_id == "island_alpha");
        CHECK(lp.allowed_initiator_id == "accord_host");
        CHECK(lp.stage_id == 2);
        CHECK(lp.role_str == "stage");
        CHECK(lp.first_layer == 4);
        CHECK(lp.end_layer == 20 && lp.end_layer_set);
        CHECK(lp.model_path == "slice.gguf");
        CHECK(lp.manifest_hex == "deadbeef");
        CHECK(lp.slice_hex == "cafebabe");
        CHECK(lp.virtual_slice);
        CHECK(lp.plan_epoch == 7);
        CHECK(lp.wire_quant_str == "bf16");
        CHECK(lp.tap_layers.size() == 3 && lp.tap_layers[0] == 5 && lp.tap_layers[2] == 15);
        CHECK(lp.backend == "cuda");
        CHECK(lp.device_idx == 1);
        CHECK(lp.max_context == 16384);
        CHECK(lp.kv_str == "q8_0");
        CHECK(!lp.draft);
        CHECK(lp.drafter_mode == "none");
        CHECK(lp.draft_model_path == "draft.gguf");
        CHECK(lp.io_timeout_secs == 120);
        CHECK(lp.trace_stage);
    }
    // Explicit --worker-id must win over --island regardless of order.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--worker-id", "explicit_id",
            "--island", "island_ignored",
            "--model", "m.gguf",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 44ull * kGiB);
        CHECK(lp.worker_id == "explicit_id");
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--island", "island_first",
            "--worker-id", "explicit_second",
            "--model", "m.gguf",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 44ull * kGiB);
        CHECK(lp.worker_id == "explicit_second");
    }
    // Explicit --backend OpenCL normalizes to lowercase "opencl" in summary_line.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--backend", "OpenCL",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 12ull * kGiB);
        CHECK(lp.backend == "opencl");
        CHECK(lp.summary_line.find("backend=opencl") != std::string::npos);
    }
    // Explicit --backend Hexagon normalizes to lowercase "hexagon" in summary_line
    // and preserves auto GPU/HTP layer offload (n_gpu_layers == -1).
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--backend", "Hexagon",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 12ull * kGiB);
        CHECK(lp.backend == "hexagon");
        CHECK(lp.n_gpu_layers == -1);
        CHECK(lp.summary_line.find("backend=hexagon") != std::string::npos);
        const std::string caps = build_capabilities_json_with_backends({"opencl", "hexagon", "cpu"}, {});
        CHECK(caps.find("\"hexagon\"") != std::string::npos);
    }
}

void test_ram_budget_zero_and_keep_mib_loosening_tightening_and_auto_revert() {
    using namespace accord_llama_wrapper;
    const uint64_t avail_44gib = 44ull * kGiB; // 45056 MiB

    // 1. --ram-budget-bytes 0 must be explicit 0 (NOT auto -1).
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--ram-budget-bytes", "0",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, avail_44gib);
        CHECK(lp.resource_box.ram_budget_bytes.has_value() && *lp.resource_box.ram_budget_bytes == 0);
        CHECK(lp.ram_cap_mib == 0);
    }

    // 2. Pitfall #3: Relaxing -- --ram-keep-mib from 16384 to 8192 must INCREASE ram_cap_mib.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--ram-keep-mib", "16384",
            "--",
            "--ram-keep-mib", "8192",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, avail_44gib);
        CHECK(lp.ram_cap_mib == 36864); // 45056 - 8192
        CHECK(lp.overrides.size() == 1);
        CHECK(lp.overrides[0].field == "ram_keep_mib");
        CHECK(lp.overrides[0].format_line().find("[accord-wrapper:llamacpp] override: ram_keep_mib") != std::string::npos);
    }

    // 3. Tightening -- --ram-keep-mib from 8192 to 20480 must DECREASE ram_cap_mib.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--ram-keep-mib", "8192",
            "--",
            "--ram-keep-mib", "20480",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, avail_44gib);
        CHECK(lp.ram_cap_mib == 24576); // 45056 - 20480
        CHECK(lp.overrides.size() == 1);
    }

    // 4. Pitfall #3: Explicit raw --ram-budget-bytes ONLY must supersede Accord's --ram-keep-mib.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--ram-keep-mib", "16384", // would cap at 28672 MiB
            "--",
            "--ram-budget-bytes", "38654705664", // 36 GiB = 36864 MiB
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, avail_44gib);
        CHECK(lp.ram_cap_mib == 36864);
        CHECK(lp.overrides.size() == 1);
        CHECK(lp.overrides[0].field == "ram_cap_mib");
    }

    // 5. Pitfall #4: Reverting Accord --ram-budget-bytes + --ram-keep-mib back to auto (-1).
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--ram-budget-bytes", "17179869184",
            "--ram-keep-mib", "16384",
            "--",
            "--ram-budget-bytes", "-1",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, avail_44gib);
        CHECK(lp.ram_cap_mib == -1);
        CHECK(lp.overrides.size() == 1);
        CHECK(lp.overrides[0].engine_arg_value == "auto");
    }

    // 6. Both Accord --ram-budget-bytes (32 GiB) and --ram-keep-mib (16 GiB), then raw --ram-keep-mib 8192 -> 32 GiB.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--ram-budget-bytes", "34359738368", // 32 GiB = 32768 MiB
            "--ram-keep-mib", "16384",
            "--",
            "--ram-keep-mib", "8192",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, avail_44gib);
        CHECK(lp.ram_cap_mib == 32768);
        CHECK(lp.overrides.size() == 1);
    }

    // 7. Helper: avail_ram_bytes = nullopt with only ram_keep_mib returns -1 (auto).
    CHECK(compute_effective_ram_cap_mib(std::nullopt, 16384ull, std::nullopt) == -1);
    CHECK(compute_effective_ram_cap_mib(0ull, 16384ull, std::nullopt) == 0);
}

void test_llamacpp_native_flags_and_last_wins_and_overrides() {
    using namespace accord_llama_wrapper;
    const char* argv[] = {
        "accord-engine-llamacpp", "accord-worker",
        "--model", "m.gguf",
        "--device", "0",
        "--ctx", "8192",
        "--kv", "f16",
        "--vram-budget-bytes", "12884901888", // 12 GiB
        "--vram-reserve-mib", "1728",
        "--cpu-cores", "0-17",
        "--max-chunk", "1024",
        "--max-window", "32", // clamped to 16
        "--",
        "-ngl", "20",
        "--n-gpu-layers=40",          // last-wins over 20
        "-t", "12",
        "--threads", "14",            // last-wins over 12 (accord was 18)
        "-tb", "16",
        "-b", "512",                  // overrides accord 1024
        "-ub", "256",
        "--max-window", "8",          // overrides accord 16
        "-c", "16384",
        "--ctx-size", "32768",        // last-wins, overrides accord 8192
        "-ctk", "q8_0",               // overrides accord f16
        "-dev", "1",                  // overrides accord 0
        "--vram-margin", "2048",      // overrides accord 1728
        "--cpu-moe",
        "--n-cpu-moe", "10",
        "-ncmoe", "24",               // last-wins over 10
        "--op-offload",
        "--no-op-offload",            // last-wins -> false
        "--moe-cache-size", "4GiB",
        "-fa", "off",
        "--flash-attn", "on",         // last-wins -> 1
        "--mmap",
        "--no-mmap",                  // last-wins -> false
        "--mlock",
        "-ot", "blk\\.0\\.ffn_.*=CPU",
        "--override-tensor=blk\\.1\\.ffn_.*=CPU",
        "--io-timeout-secs", "900",
        "--drafter", "mtp",
        "--no-draft",                 // last-wins -> none
        "--draft-model", "d.gguf",
    };
    const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 44ull * kGiB);
    CHECK(lp.n_gpu_layers == 40);
    CHECK(lp.n_threads == 14);
    CHECK(lp.n_threads_batch == 16);
    CHECK(lp.n_batch == 512);
    CHECK(lp.n_ubatch == 256);
    CHECK(lp.max_window == 8);
    CHECK(lp.max_context == 32768);
    CHECK(lp.kv_str == "q8_0");
    CHECK(lp.device_idx == 1);
    CHECK(lp.vram_reserve_mib == 2048);
    CHECK(lp.cpu_moe);
    CHECK(lp.n_cpu_moe == 24);
    CHECK(lp.op_offload.has_value() && *lp.op_offload == false);
    CHECK(lp.moe_cache_size_bytes == 4ull * kGiB);
    CHECK(lp.flash_attn == 1);
    CHECK(lp.use_mmap.has_value() && *lp.use_mmap == false);
    CHECK(lp.use_mlock);
    CHECK(lp.override_tensors.size() == 2);
    CHECK(lp.override_tensors[0] == "blk\\.0\\.ffn_.*=CPU");
    CHECK(lp.override_tensors[1] == "blk\\.1\\.ffn_.*=CPU");
    CHECK(lp.io_timeout_secs == 900);
    CHECK(!lp.draft);
    CHECK(lp.drafter_mode == "none");
    CHECK(lp.draft_model_path == "d.gguf");

    // Overrides: threads, n_batch, max_window, ctx, kv, device, vram_reserve_mib = 7
    CHECK(lp.overrides.size() == 7);
    bool has_ctx_note = false;
    for (const auto& ov : lp.overrides) {
        if (ov.field == "ctx") {
            const std::string line = ov.format_line();
            has_ctx_note =
                (line.find("[accord-wrapper:llamacpp] override: ctx") != std::string::npos) &&
                (line.find("accord=8192 -> engine_args=32768") != std::string::npos) &&
                (line.find("Gateway --ctx may differ") != std::string::npos);
        }
    }
    CHECK(has_ctx_note);
    CHECK(lp.summary_line.find("[accord-wrapper:llamacpp] box=(") != std::string::npos);
    CHECK(lp.summary_line.find("overrides=7") != std::string::npos);
    CHECK(lp.summary_line.find("vram_budget=12884901888B") != std::string::npos);
    CHECK(lp.summary_line.find("drafter=none") != std::string::npos);

    // Pitfall #7 helper: 16 GiB GPU with 12 GiB budget -> 4096 MiB reserve (> 2048 MiB).
    CHECK(compute_effective_vram_reserve_mib(lp, 16ull * kGiB) == 4096);
    // If GPU is 12 GiB -> budget doesn't force extra reserve, keeps 2048 MiB.
    CHECK(compute_effective_vram_reserve_mib(lp, 12ull * kGiB) == 2048);

    // Bare -fa and -fa auto variants + last-wins reverting ctx back to Accord value (0 overrides).
    {
        const char* argv2[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--ctx", "8192",
            "--",
            "-fa",
            "--ctx", "4096",
            "--ctx", "8192",
        };
        const auto lp2 = parse_launch_argv(static_cast<int>(std::size(argv2)), argv2, 44ull * kGiB);
        CHECK(lp2.flash_attn == 1);
        CHECK(lp2.max_context == 8192);
        CHECK(lp2.overrides.empty());
    }
    {
        const char* argv3[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--",
            "-fa", "auto",
            "-ngl", "auto",
        };
        const auto lp3 = parse_launch_argv(static_cast<int>(std::size(argv3)), argv3, 44ull * kGiB);
        CHECK(lp3.flash_attn == -1);
        CHECK(lp3.n_gpu_layers == -1);
    }
}

void test_rejects_all_25_forbidden_flags_and_equals_form() {
    using namespace accord_llama_wrapper;
    const char* kAll25[] = {
        "--listen", "--bind", "--worker-id", "--island", "--edge-kind",
        "--allowed-initiator-id", "--allowed-initiator-roles", "--secret-file",
        "--stage-id", "--role", "--first-layer", "--end-layer", "--head-output",
        "--model", "--slice", "--manifest-id", "--slice-sha256",
        "--virtual-slice", "--plan-epoch", "--wire-quant",
        "--tap-layers", "--draft-sha256",
        "--devices", "--device-vram-budgets", "--device-splits",
    };
    CHECK(std::size(kAll25) == 25);

    for (const char* flag : kAll25) {
        CHECK(is_forbidden_raw_flag(flag));
        const std::string eq_form = std::string(flag) + "=val";
        CHECK(is_forbidden_raw_flag(eq_form));

        // Space-separated form
        {
            const char* argv[] = {
                "accord-engine-llamacpp", "accord-worker",
                "--model", "m.gguf",
                "--", flag, "1",
            };
            bool threw = false;
            std::string msg;
            try {
                (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
            } catch (const std::exception& e) {
                threw = true;
                msg = e.what();
            }
            CHECK(threw && msg.find("cannot override Accord-managed boundary flag") != std::string::npos);
        }

        // Inline --flag=val form
        {
            const char* argv[] = {
                "accord-engine-llamacpp", "accord-worker",
                "--model", "m.gguf",
                "--", eq_form.c_str(),
            };
            bool threw = false;
            std::string msg;
            try {
                (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
            } catch (const std::exception& e) {
                threw = true;
                msg = e.what();
            }
            CHECK(threw && msg.find("cannot override Accord-managed boundary flag") != std::string::npos);
        }
    }
    CHECK(!is_forbidden_raw_flag("--ctx"));
    CHECK(!is_forbidden_raw_flag("-ngl"));
    CHECK(!is_forbidden_raw_flag("--draft-max"));
}

void test_multi_gpu_coalescing_flags_valid_and_invalid() {
    using namespace accord_llama_wrapper;

    // 1. Valid 2-GPU coalescing with budgets & split.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--backend", "cuda",
            "--devices", "0,1",
            "--device-vram-budgets", "12884901888,10737418240",
            "--device-splits", "22",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 44ull * kGiB);
        CHECK(lp.multi_devices.size() == 2 && lp.multi_devices[0] == 0 && lp.multi_devices[1] == 1);
        CHECK(lp.device_vram_budgets.size() == 2 &&
              lp.device_vram_budgets[0] == 12884901888ull &&
              lp.device_vram_budgets[1] == 10737418240ull);
        CHECK(lp.device_splits.size() == 1 && lp.device_splits[0] == 22u);
        CHECK(lp.summary_line.find("devices=0,1") != std::string::npos);
        CHECK(lp.summary_line.find(", dev=") == std::string::npos);
    }

    // 2. Valid 3-GPU coalescing with order independence (splits/budgets before devices) + inline `=`.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--device-splits=12, 26",
            "--device-vram-budgets=8589934592,8589934592,17179869184",
            "--devices=2, 0, 255",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 44ull * kGiB);
        CHECK(lp.multi_devices.size() == 3 &&
              lp.multi_devices[0] == 2 && lp.multi_devices[1] == 0 && lp.multi_devices[2] == 255);
        CHECK(lp.device_vram_budgets.size() == 3);
        CHECK(lp.device_splits.size() == 2 && lp.device_splits[0] == 12u && lp.device_splits[1] == 26u);
        CHECK(lp.summary_line.find("devices=2,0,255") != std::string::npos);
    }

    // 3. Valid single entry in --devices with matching single budget (no splits).
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--devices", "0",
            "--device-vram-budgets", "16106127360",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 44ull * kGiB);
        CHECK(lp.multi_devices.size() == 1 && lp.multi_devices[0] == 0);
        CHECK(lp.device_vram_budgets.size() == 1);
    }

    // 4. Invalid --devices values (empty, duplicates, out of range, malformed CSV).
    for (const char* bad : {"", "   ", "0,0", "1,0,1", "-1", "256", "0,256", "0,", ",0", "0,,1", "abc"}) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--devices", bad,
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 5. Invalid --device-vram-budgets values and length mismatch with --devices.
    for (const char* bad : {"", "   ", "-1", "abc", "1024,", ",1024", "1024,,2048"}) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--device-vram-budgets", bad,
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--devices", "0,1",
            "--device-vram-budgets", "8589934592",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--devices", "0,1",
            "--device-vram-budgets", "8589934592,8589934592,8589934592",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 6. Invalid --device-splits values (empty, non-increasing, overflow, wrong count for k devices).
    for (const char* bad : {"", "   ", "-1", "abc", "10,", ",10", "10,,20", "10,10", "20,10", "10,30,20", "4294967296"}) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--device-splits", bad,
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    // k = 1 with splits -> rejected
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--devices", "0",
            "--device-splits", "10",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    // k = 2 with 2 splits (needs 1) -> rejected
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--devices", "0,1",
            "--device-splits", "10,20",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    // k = 3 with 1 split (needs 2) -> rejected
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--devices", "0,1,2",
            "--device-splits", "10",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 7. --device-splits boundary checks (first_layer < split < end_layer) and n_dev <= end_layer - first_layer.
    {
        // Valid boundary inside [8, 24)
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "8",
            "--end-layer", "24",
            "--devices", "0,1",
            "--device-splits", "16",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.device_splits.size() == 1 && lp.device_splits[0] == 16u);
    }
    // split <= first_layer -> rejected
    for (const char* bad_split : {"0", "8"}) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "8",
            "--end-layer", "24",
            "--devices", "0,1",
            "--device-splits", bad_split,
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    // split >= end_layer -> rejected
    for (const char* bad_split : {"24", "30"}) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "8",
            "--end-layer", "24",
            "--devices", "0,1",
            "--device-splits", bad_split,
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    // n_dev > end_layer - first_layer -> rejected
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "8",
            "--end-layer", "10",
            "--devices", "0,1,2",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    // Raw --device / --gpu / -dev rejected when multi-device --devices (2+) is active.
    for (const char* dev_flag : {"--device", "--gpu", "-dev"}) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--devices", "0,1",
            "--", dev_flag, "1",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_drafter_flags_normalization_overrides_and_quiet_log() {
    using namespace accord_llama_wrapper;

    // 1. Normalization table in Group A.
    struct NormCase {
        const char* input;
        const char* expected_mode;
        bool expected_draft;
    };
    const NormCase kCases[] = {
        {"none",     "none",    false},
        {"OFF",      "none",    false},
        {"auto",     "auto",    false},
        {"AUTO",     "auto",    false},
        {"mtp",      "mtp",     true},
        {"NextN",    "mtp",     true},
        {"dflash2",  "dflash2", true},
        {"DFlash",   "dflash2", true},
        {"DFLASH2",  "dflash2", true},
        {"draft",    "draft",   true},
        {"External", "draft",   true},
    };
    for (const auto& tc : kCases) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--drafter", tc.input,
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.drafter_mode == tc.expected_mode);
        CHECK(lp.draft == tc.expected_draft);
        CHECK(lp.summary_line.find(std::string("drafter=") + tc.expected_mode) != std::string::npos);
    }

    // 1b. Group C --drafter dflash2 / dflash normalization and override tracking.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--drafter", "dflash2",
            "--",
            "--drafter", "dflash", // normalizes to "dflash2" -> matches Accord -> 0 overrides
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.drafter_mode == "dflash2");
        CHECK(lp.draft);
        CHECK(lp.overrides.empty());
        CHECK(lp.summary_line.find("drafter=dflash2") != std::string::npos);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--drafter", "mtp",
            "--",
            "--drafter", "dflash", // overrides mtp -> dflash2
            "--draft-model", "dflash2_draft.gguf",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.drafter_mode == "dflash2");
        CHECK(lp.draft);
        CHECK(lp.draft_model_path == "dflash2_draft.gguf");
        CHECK(lp.overrides.size() == 1);
        CHECK(lp.overrides[0].field == "drafter");
        CHECK(lp.overrides[0].accord_value == "mtp");
        CHECK(lp.overrides[0].engine_arg_value == "dflash2");
        CHECK(lp.overrides[0].format_line().find("accord=mtp -> engine_args=dflash2") != std::string::npos);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--drafter", "dflash2",
            "--",
            "--no-draft",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.drafter_mode == "none");
        CHECK(!lp.draft);
        CHECK(lp.overrides.size() == 1);
        CHECK(lp.overrides[0].field == "drafter");
        CHECK(lp.overrides[0].accord_value == "dflash2");
        CHECK(lp.overrides[0].engine_arg_value == "none");
    }

    // 2. Reject unknown --drafter values in both Group A and Group C.
    for (const char* bad : {"", "dflash3", "eagle", "eagle3", "bogus", "1"}) {
        {
            const char* argv[] = {
                "accord-engine-llamacpp", "accord-worker",
                "--model", "m.gguf",
                "--drafter", bad,
            };
            bool threw = false;
            std::string msg;
            try {
                (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
            } catch (const std::exception& e) {
                threw = true;
                msg = e.what();
            }
            CHECK(threw && msg.find("unsupported --drafter") != std::string::npos);
        }
        {
            const char* argv[] = {
                "accord-engine-llamacpp", "accord-worker",
                "--model", "m.gguf",
                "--", "--drafter", bad,
            };
            bool threw = false;
            std::string msg;
            try {
                (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
            } catch (const std::exception& e) {
                threw = true;
                msg = e.what();
            }
            CHECK(threw && msg.find("unsupported --drafter") != std::string::npos);
        }
    }

    // 3. Group C overrides on Accord --drafter and --draft-model + tuning flags + --verbose-llama-log.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--drafter", "mtp",
            "--draft-model", "accord_draft.gguf",
            "--",
            "--drafter", "external",
            "--draft-model", "user_draft.gguf",
            "--draft-max", "8",
            "--draft-n-max=4",               // last-wins over 8
            "--draft-p-min", "0.15",
            "--draft-ngl", "12",
            "--n-gpu-layers-draft", "24",
            "-ngld=32",                      // last-wins over 24
            "--verbose-llama-log",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.drafter_mode == "draft");
        CHECK(lp.draft);
        CHECK(lp.draft_model_path == "user_draft.gguf");
        CHECK(lp.draft_max == 4);
        CHECK(std::fabs(lp.draft_p_min - 0.15f) < 1e-6f);
        CHECK(lp.draft_ngl == 32);
        CHECK(lp.verbose_llama_log);
        CHECK(lp.overrides.size() == 2);
        CHECK(lp.overrides[0].field == "drafter");
        CHECK(lp.overrides[0].accord_value == "mtp");
        CHECK(lp.overrides[0].engine_arg_value == "draft");
        CHECK(lp.overrides[1].field == "draft_model");
        CHECK(lp.overrides[1].accord_value == "accord_draft.gguf");
        CHECK(lp.overrides[1].engine_arg_value == "user_draft.gguf");
        CHECK(lp.summary_line.find("drafter=draft") != std::string::npos);
        CHECK(lp.summary_line.find("draft_max=4") != std::string::npos);
        CHECK(lp.summary_line.find("verbose_log=on") != std::string::npos);
    }

    // 4. --no-draft supersedes Accord --drafter mtp -> 1 override; reverting back clears override.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--drafter", "mtp",
            "--",
            "--no-draft",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.drafter_mode == "none");
        CHECK(!lp.draft);
        CHECK(lp.overrides.size() == 1);
        CHECK(lp.overrides[0].field == "drafter");
        CHECK(lp.overrides[0].accord_value == "mtp");
        CHECK(lp.overrides[0].engine_arg_value == "none");
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--drafter", "mtp",
            "--",
            "--drafter", "draft",
            "--drafter", "nextn", // normalized to "mtp" -> matches Accord -> 0 overrides
            "--draft-max", "auto",
            "--draft-p-min", "0.0",
            "--draft-ngl", "auto",
            "--verbose-llama-log=true",
            "--verbose-llama-log=false",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.drafter_mode == "mtp");
        CHECK(lp.draft);
        CHECK(lp.overrides.empty());
        CHECK(lp.draft_max == 0);
        CHECK(lp.draft_p_min == 0.0f);
        CHECK(lp.draft_ngl == -1);
        CHECK(!lp.verbose_llama_log);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--",
            "--draft-p-min", "1.0",
            "-ngld", "all",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(std::fabs(lp.draft_p_min - 1.0f) < 1e-6f);
        CHECK(lp.draft_ngl == 999);
    }

    // 5. Invalid Group C drafter tuning & log values rejected.
    const char* kBadPairs[][2] = {
        {"--draft-max", "-1"},
        {"--draft-n-max", "abc"},
        {"--draft-p-min", "-0.01"},
        {"--draft-p-min", "1.01"},
        {"--draft-p-min", "nan"},
        {"--draft-p-min", "inf"},
        {"--draft-p-min", "-inf"},
        {"--draft-p-min", "0x1p-1"},
        {"--draft-p-min", "abc"},
        {"--draft-p-min", ""},
        {"--draft-ngl", "-2"},
        {"-ngld", "bogus"},
    };
    for (const auto& pair : kBadPairs) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", pair[0], pair[1],
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    for (const char* bad_inline : {"--verbose-llama-log=bogus", "--no-draft=1"}) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", bad_inline,
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_rejects_typos_and_raw_help_and_invalid_ranges() {
    using namespace accord_llama_wrapper;
    // Unknown typo flag in engine_args
    for (const char* bad : {"--bogus-flag", "--help", "-h", "--accord-capabilities", "--accord-probe"}) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", bad,
        };
        bool threw = false;
        std::string msg;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        CHECK(threw && msg.find("unknown accord-engine-llamacpp argument") != std::string::npos);
    }

    // end-layer <= first-layer rejected
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "10",
            "--end-layer", "10",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // Invalid flash-attn value rejected
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "-fa", "bogus",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // Empty --listen / --bind / --worker-id rejected
    for (const auto& pair : std::vector<std::array<const char*, 2>>{
             {"--listen", ""},
             {"--listen", "tcp://"},
             {"--bind", ""},
             {"--worker-id", ""},
         }) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            pair[0], pair[1],
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // --io-timeout-secs accepts 86400 and rejects > 86400 in both outer and inner args
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--io-timeout-secs", "86400",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.io_timeout_secs == 86400u);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "--io-timeout-secs", "86400",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.io_timeout_secs == 86400u);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--io-timeout-secs", "86401",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "--io-timeout-secs", "86401",
        };
        bool threw = false;
        try {
            (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_clamp_ios_available_memory_bytes() {
    using namespace accord_llama_wrapper;

    // 1. 6 GiB device (<= 10 GiB -> 74% cap = 4767413698 bytes)
    const uint64_t total_6g = 6ull * kGiB;
    const uint64_t cap_6g = (total_6g * 74ull) / 100ull;
    CHECK(clamp_ios_available_memory_bytes(total_6g, 4ull * kGiB) == 4ull * kGiB);
    CHECK(clamp_ios_available_memory_bytes(total_6g, 5ull * kGiB) == cap_6g);

    // 2. 8 GiB iPad Air over-report (<= 10 GiB -> 74% cap = 6356551598 bytes)
    const uint64_t total_8g = 8ull * kGiB;
    const uint64_t cap_8g = (total_8g * 74ull) / 100ull;
    CHECK(clamp_ios_available_memory_bytes(total_8g, 7ull * kGiB) == cap_8g);
    CHECK(clamp_ios_available_memory_bytes(total_8g, 5500ull * kMiB) == 5500ull * kMiB);

    // 3. Exact 10 GiB boundary still uses 74% cap
    const uint64_t total_10g = 10ull * kGiB;
    const uint64_t cap_10g = (total_10g * 74ull) / 100ull;
    CHECK(clamp_ios_available_memory_bytes(total_10g, 9ull * kGiB) == cap_10g);

    // 4. 12 GiB iPhone (> 10 GiB -> 88% cap = 11338713661 bytes), respecting 6 GiB OS process cap
    const uint64_t total_12g = 12ull * kGiB;
    const uint64_t cap_12g = (total_12g * 88ull) / 100ull;
    CHECK(clamp_ios_available_memory_bytes(total_12g, 6ull * kGiB) == 6ull * kGiB);
    CHECK(clamp_ios_available_memory_bytes(total_12g, 11ull * kGiB) == cap_12g);

    // 5. 16 GiB iPad Pro (> 10 GiB -> 88% cap = 15118284881 bytes)
    const uint64_t total_16g = 16ull * kGiB;
    const uint64_t cap_16g = (total_16g * 88ull) / 100ull;
    CHECK(clamp_ios_available_memory_bytes(total_16g, 14ull * kGiB) == 14ull * kGiB);
    CHECK(clamp_ios_available_memory_bytes(total_16g, 15ull * kGiB) == cap_16g);

    // 6. SideStore stripped entitlement (3.0 GiB headroom on 8 GiB / 16 GiB devices)
    const uint64_t sidestore_3g = 3ull * kGiB;
    CHECK(clamp_ios_available_memory_bytes(total_8g, sidestore_3g) == sidestore_3g);
    CHECK(clamp_ios_available_memory_bytes(total_16g, sidestore_3g) == sidestore_3g);

    // 7. Zero fallback (proc_avail == 0 -> 50% of physical RAM)
    CHECK(clamp_ios_available_memory_bytes(total_8g, 0ull) == 4ull * kGiB);
    CHECK(clamp_ios_available_memory_bytes(total_16g, 0ull) == 8ull * kGiB);
    CHECK(clamp_ios_available_memory_bytes(0ull, 0ull) == 0ull);

    // 8. C-ABI argv without argv[0] program name (subcommand-first and flag-first forms)
    {
        const char* argv[] = {
            "accord-worker",
            "--listen", "tcp://127.0.0.1:30552",
            "--model", "m.gguf",
            "--backend", "metal",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, cap_8g);
        CHECK(lp.listen_addr == "127.0.0.1:30552");
        CHECK(lp.model_path == "m.gguf");
        CHECK(lp.backend == "metal");
    }
    {
        const char* argv[] = {
            "--listen", "tcp://127.0.0.1:30553",
            "--model", "m2.gguf",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, cap_8g);
        CHECK(lp.listen_addr == "127.0.0.1:30553");
        CHECK(lp.model_path == "m2.gguf");
    }
}

void test_compute_ios_metal_usable_vram_bytes() {
    using namespace accord_llama_wrapper;

    // 1. 8 GiB iPad Air (M3) exact numbers: phys=8 GiB, proc_avail=4980 MiB, metal_total=5461 MiB.
    const uint64_t phys_8g = 8ull * kGiB;
    const uint64_t proc_avail_8g = 4980ull * kMiB;
    const uint64_t safe_ios_8g = clamp_ios_available_memory_bytes(phys_8g, proc_avail_8g);
    const uint64_t metal_8g = 5461ull * kMiB; // ~5.33 GiB (recommendedMaxWorkingSetSize)
    CHECK(safe_ios_8g == proc_avail_8g);

    // 1a. Probe reports actual Metal working set (5461 MiB), not clamped to proc_avail (4980 MiB).
    {
        uint64_t out_total = 0ull;
        uint64_t out_free = 0ull;
        resolve_ios_metal_probe_memory_bytes(metal_8g, metal_8g, phys_8g, proc_avail_8g, out_total, out_free);
        CHECK(out_total == metal_8g);
        CHECK(out_free == metal_8g);

        // Partial allocation preserves actual free_b <= total_b.
        resolve_ios_metal_probe_memory_bytes(metal_8g, 4200ull * kMiB, phys_8g, proc_avail_8g, out_total, out_free);
        CHECK(out_total == metal_8g);
        CHECK(out_free == 4200ull * kMiB);

        // Saturated Metal working set (metal_total > 0, metal_free == 0) preserves out_free == 0.
        resolve_ios_metal_probe_memory_bytes(metal_8g, 0ull, phys_8g, proc_avail_8g, out_total, out_free);
        CHECK(out_total == metal_8g);
        CHECK(out_free == 0ull);

        // Fallback to clamp_ios_available_memory_bytes only when Metal reports total == 0.
        resolve_ios_metal_probe_memory_bytes(0ull, 0ull, phys_8g, proc_avail_8g, out_total, out_free);
        CHECK(out_total == safe_ios_8g);
        CHECK(out_free == safe_ios_8g);

        // Clamp total <= phys_total and free <= total.
        resolve_ios_metal_probe_memory_bytes(9ull * kGiB, 10ull * kGiB, phys_8g, proc_avail_8g, out_total, out_free);
        CHECK(out_total == phys_8g);
        CHECK(out_free == phys_8g);
        resolve_ios_metal_probe_memory_bytes(metal_8g, 6000ull * kMiB, phys_8g, proc_avail_8g, out_total, out_free);
        CHECK(out_total == metal_8g);
        CHECK(out_free == metal_8g);
    }

    // 1b. Stage mmap=true: 5461 - 640 = 4821 MiB (4.71 GiB) usable VRAM, zero double-subtracted overhead.
    {
        const uint64_t usable_mmap = compute_ios_metal_usable_vram_bytes(metal_8g, safe_ios_8g, /*use_mmap=*/true, -1);
        const uint64_t overhead_mmap = compute_ios_metal_stage_compute_overhead_bytes(/*use_mmap=*/true);
        CHECK(usable_mmap == 4821ull * kMiB);
        CHECK(overhead_mmap == 0ull);
        // 8L (4086 MiB + 280 MiB KV) and 9L (4598 MiB + 160 MiB KV) fit cleanly; 10L Q4 exceeds.
        CHECK(4086ull * kMiB + 280ull * kMiB + overhead_mmap <= usable_mmap);
        CHECK(4598ull * kMiB + 160ull * kMiB + overhead_mmap <= usable_mmap);
        CHECK(5110ull * kMiB + 160ull * kMiB + overhead_mmap > usable_mmap);
    }

    // 1c. Stage mmap=false (--no-mmap): strictly clamped to proc_avail (4980 MiB) minus 256 MiB reserve.
    {
        const uint64_t usable_nommap =
            compute_ios_metal_usable_vram_bytes(metal_8g, safe_ios_8g, /*use_mmap=*/false, -1);
        const uint64_t overhead_nommap = compute_ios_metal_stage_compute_overhead_bytes(/*use_mmap=*/false);
        CHECK(usable_nommap == (4980ull - 256ull) * kMiB);
        CHECK(overhead_nommap == kIosMetalComputeOverheadBytes);
        // 8L fits; 9L exceeds Jetsam-clamped non-mmap budget.
        CHECK(4086ull * kMiB + 280ull * kMiB + overhead_nommap <= usable_nommap);
        CHECK(4598ull * kMiB + 160ull * kMiB + overhead_nommap > usable_nommap);
    }

    // 1d. Stage explicit --vram-reserve-mib respected verbatim, clamping safely at 0.
    {
        CHECK(compute_ios_metal_usable_vram_bytes(metal_8g, safe_ios_8g, /*use_mmap=*/true, 512) ==
              (5461ull - 512ull) * kMiB);
        CHECK(compute_ios_metal_usable_vram_bytes(metal_8g, safe_ios_8g, /*use_mmap=*/true, 1024) ==
              (5461ull - 1024ull) * kMiB);
        CHECK(compute_ios_metal_usable_vram_bytes(metal_8g, safe_ios_8g, /*use_mmap=*/false, 512) ==
              (4980ull - 512ull) * kMiB);
        CHECK(compute_ios_metal_usable_vram_bytes(100ull * kMiB, safe_ios_8g, /*use_mmap=*/true, 512) == 0ull);
        CHECK(compute_ios_metal_usable_vram_bytes(100ull * kMiB, safe_ios_8g, /*use_mmap=*/false, 512) == 0ull);
    }

    // 1e. Stage anonymous KV + compute scratch Jetsam guard (safe_ios - 256 MiB).
    {
        const uint64_t anon_8g = compute_ios_metal_anon_jetsam_budget_bytes(safe_ios_8g);
        CHECK(anon_8g == (4980ull - 256ull) * kMiB);
        CHECK(310ull * kMiB + kIosMetalComputeOverheadBytes <= anon_8g);
        CHECK(4500ull * kMiB + kIosMetalComputeOverheadBytes > anon_8g);
        CHECK(compute_ios_metal_anon_jetsam_budget_bytes(128ull * kMiB) == 0ull);
    }

    // 1f. EP worker auto budget: mmap=true -> 5461 - 640 = 4821 MiB; mmap=false -> 4980 - 512 = 4468 MiB.
    {
        CHECK(compute_ios_metal_ep_auto_budget_bytes(metal_8g, safe_ios_8g, /*use_mmap_slabs=*/true) ==
              4821ull * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(metal_8g, safe_ios_8g, /*use_mmap_slabs=*/false) ==
              4468ull * kMiB);
    }

    // 2. Edge case: metal_free = 0 (fallback to safe_ios_avail).
    {
        CHECK(compute_ios_metal_usable_vram_bytes(0ull, safe_ios_8g, /*use_mmap=*/true, -1) ==
              (4980ull - 640ull) * kMiB);
        CHECK(compute_ios_metal_usable_vram_bytes(0ull, safe_ios_8g, /*use_mmap=*/false, -1) ==
              (4980ull - 256ull) * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(0ull, safe_ios_8g, /*use_mmap_slabs=*/true) ==
              4468ull * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(0ull, safe_ios_8g, /*use_mmap_slabs=*/false) ==
              4468ull * kMiB);
        // Both 0 -> Stage saturates at 0, EP returns kIosEpMinAutoBudgetBytes (256 MiB).
        CHECK(compute_ios_metal_usable_vram_bytes(0ull, 0ull, /*use_mmap=*/true, -1) == 0ull);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(0ull, 0ull, /*use_mmap_slabs=*/true) ==
              kIosEpMinAutoBudgetBytes);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(0ull, 0ull, /*use_mmap_slabs=*/false) ==
              kIosEpMinAutoBudgetBytes);
    }

    // 3. Edge case: small device (4 GiB RAM: metal_total=2730 MiB, proc_avail=2500 MiB) + tiny metal_free.
    {
        const uint64_t phys_4g = 4ull * kGiB;
        const uint64_t safe_4g = clamp_ios_available_memory_bytes(phys_4g, 2500ull * kMiB);
        const uint64_t metal_4g = 2730ull * kMiB;
        CHECK(safe_4g == 2500ull * kMiB);
        CHECK(compute_ios_metal_usable_vram_bytes(metal_4g, safe_4g, /*use_mmap=*/true, -1) ==
              (2730ull - 640ull) * kMiB);
        CHECK(compute_ios_metal_usable_vram_bytes(metal_4g, safe_4g, /*use_mmap=*/false, -1) ==
              (2500ull - 256ull) * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(metal_4g, safe_4g, /*use_mmap_slabs=*/true) ==
              (2730ull - 640ull) * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(metal_4g, safe_4g, /*use_mmap_slabs=*/false) ==
              (2500ull - 512ull) * kMiB);
        // Tiny Metal working set <= 640 + 256 MiB uses 3/4 ratio floored at 256 MiB.
        CHECK(compute_ios_metal_ep_auto_budget_bytes(800ull * kMiB, safe_4g, /*use_mmap_slabs=*/true) ==
              600ull * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(200ull * kMiB, safe_4g, /*use_mmap_slabs=*/true) ==
              kIosEpMinAutoBudgetBytes);
    }

    // 4. Edge case: large 16 GiB iPad Pro (metal_total=10922 MiB = 10.67 GiB).
    {
        const uint64_t phys_16g = 16ull * kGiB;
        const uint64_t safe_16g = clamp_ios_available_memory_bytes(phys_16g, 12000ull * kMiB);
        const uint64_t metal_16g = 10922ull * kMiB; // ~10.67 GiB
        CHECK(safe_16g == 12000ull * kMiB);
        CHECK(compute_ios_metal_usable_vram_bytes(metal_16g, safe_16g, /*use_mmap=*/true, -1) ==
              (10922ull - 640ull) * kMiB);
        CHECK(compute_ios_metal_usable_vram_bytes(metal_16g, safe_16g, /*use_mmap=*/false, -1) ==
              (10922ull - 256ull) * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(metal_16g, safe_16g, /*use_mmap_slabs=*/true) ==
              (10922ull - 640ull) * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(metal_16g, safe_16g, /*use_mmap_slabs=*/false) ==
              (10922ull - 512ull) * kMiB);

        // SideStore stripped entitlement (3 GiB proc_avail): mmap uses Metal working set while
        // non-mmap and anonymous KV guard stay clamped to 3 GiB.
        const uint64_t sidestore_3g = 3ull * kGiB;
        CHECK(compute_ios_metal_usable_vram_bytes(metal_16g, sidestore_3g, /*use_mmap=*/true, -1) ==
              (10922ull - 640ull) * kMiB);
        CHECK(compute_ios_metal_usable_vram_bytes(metal_16g, sidestore_3g, /*use_mmap=*/false, -1) ==
              (3072ull - 256ull) * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(metal_16g, sidestore_3g, /*use_mmap_slabs=*/true) ==
              (10922ull - 640ull) * kMiB);
        CHECK(compute_ios_metal_ep_auto_budget_bytes(metal_16g, sidestore_3g, /*use_mmap_slabs=*/false) ==
              (3072ull - 512ull) * kMiB);
        CHECK(compute_ios_metal_anon_jetsam_budget_bytes(sidestore_3g) == (3072ull - 256ull) * kMiB);
    }
}

void test_capabilities_json_advertises_expert_role() {
    using namespace accord_llama_wrapper;
    const std::string cpu_json = build_capabilities_json_with_backends({"cpu"}, {});
    CHECK(cpu_json.find("\"plugin\": \"accord-engine-llamacpp\"") != std::string::npos);
    CHECK(cpu_json.find("\"protocol\": \"acrd-0.6\"") != std::string::npos);
    CHECK(cpu_json.find("\"backends\": [\"cpu\"]") != std::string::npos);
    CHECK(cpu_json.find("\"multi_device_backends\": []") != std::string::npos);
    CHECK(cpu_json.find("\"roles\": [\"head\", \"stage\", \"tail\", \"expert\"]") != std::string::npos);

    const std::string cuda_json = build_capabilities_json_with_backends({"cuda", "cpu"}, {"cuda"});
    CHECK(cuda_json.find("\"backends\": [\"cuda\", \"cpu\"]") != std::string::npos);
    CHECK(cuda_json.find("\"multi_device_backends\": [\"cuda\"]") != std::string::npos);
    CHECK(cuda_json.find("\"roles\": [\"head\", \"stage\", \"tail\", \"expert\"]") != std::string::npos);
}

void test_extract_generation_suffix_ids() {
    using namespace accord_llama_wrapper;

    // 1. Normal ChatML / Qwen3-style thinking-off suffix:
    //    no_gen:   <|im_start|>user\nhi<|im_end|>\n
    //    with_gen: <|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
    {
        const std::vector<int32_t> no_gen = {151644, 872, 198, 6151, 151645, 198};
        const std::vector<int32_t> suffix_expected = {151644, 77091, 198, 151667, 271, 151668, 271};
        std::vector<int32_t> with_gen = no_gen;
        with_gen.insert(with_gen.end(), suffix_expected.begin(), suffix_expected.end());

        CHECK(token_lcp_len(no_gen, with_gen) == no_gen.size());
        const auto suffix = extract_generation_suffix_ids(no_gen, with_gen);
        CHECK(suffix == suffix_expected);
    }

    // 2. Multi-turn prefix consistency (thinking-off):
    //    Turn k renders with trailing `<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    //    while Turn k+1's historical assistant turn omits `<think>\n\n</think>\n\n` and renders
    //    `<|im_start|>assistant\n<reply><|im_end|>\n<|im_start|>user\n<next><|im_end|>\n...`.
    //    Verify Turn k's cached prefix `with_gen_k[..lcp_k]` is an exact prefix of Turn k+1.
    {
        const std::vector<int32_t> turn1_no_gen = {
            151644, 8948, 198, 2610, 151645, 198, // <|im_start|>system\nYou<|im_end|>\n
            151644, 872,  198, 6151, 151645, 198, // <|im_start|>user\nhi<|im_end|>\n
        };
        const std::vector<int32_t> think_off_suffix = {
            151644, 77091, 198, 151667, 271, 151668, 271, // <|im_start|>assistant\n<think>\n\n</think>\n\n
        };
        std::vector<int32_t> turn1_with_gen = turn1_no_gen;
        turn1_with_gen.insert(turn1_with_gen.end(), think_off_suffix.begin(), think_off_suffix.end());

        const auto turn1_suffix = extract_generation_suffix_ids(turn1_no_gen, turn1_with_gen);
        CHECK(turn1_suffix == think_off_suffix);
        const size_t turn1_cached_prefix_len = turn1_with_gen.size() - turn1_suffix.size();
        CHECK(turn1_cached_prefix_len == turn1_no_gen.size());

        // Turn 2: historical assistant turn omits `<think>\n\n</think>\n\n`.
        std::vector<int32_t> turn2_no_gen = turn1_no_gen;
        const std::vector<int32_t> turn2_delta = {
            151644, 77091, 198, 14990, 151645, 198, // <|im_start|>assistant\nhello<|im_end|>\n
            151644, 872,   198, 1828,  151645, 198, // <|im_start|>user\nnext<|im_end|>\n
        };
        turn2_no_gen.insert(turn2_no_gen.end(), turn2_delta.begin(), turn2_delta.end());
        std::vector<int32_t> turn2_with_gen = turn2_no_gen;
        turn2_with_gen.insert(turn2_with_gen.end(), think_off_suffix.begin(), think_off_suffix.end());

        // Turn 1's cached prefix matches Turn 2's prefix token-for-token.
        const std::vector<int32_t> turn1_cached_prefix(
            turn1_with_gen.begin(),
            turn1_with_gen.begin() + static_cast<std::ptrdiff_t>(turn1_cached_prefix_len));
        CHECK(token_lcp_len(turn1_cached_prefix, turn2_with_gen) == turn1_cached_prefix.size());
        CHECK(token_lcp_len(turn1_cached_prefix, turn2_no_gen) == turn1_cached_prefix.size());

        // Turn 2's own suffix extraction isolates only Turn 2's trailing generation prompt.
        const auto turn2_suffix = extract_generation_suffix_ids(turn2_no_gen, turn2_with_gen);
        CHECK(turn2_suffix == think_off_suffix);
        CHECK(turn2_with_gen.size() - turn2_suffix.size() == turn2_no_gen.size());
    }

    // 3. Empty no_gen (e.g. add_ass=false rendering failed) or empty with_gen -> empty suffix.
    {
        const std::vector<int32_t> empty;
        const std::vector<int32_t> prompt = {1, 2, 3, 4};
        CHECK(extract_generation_suffix_ids(empty, prompt).empty());
        CHECK(extract_generation_suffix_ids(prompt, empty).empty());
        CHECK(extract_generation_suffix_ids(empty, empty).empty());
    }

    // 4. Identical vectors (lcp == size) or with_gen shorter than no_gen -> empty suffix.
    {
        const std::vector<uint32_t> same = {10u, 20u, 30u};
        CHECK(token_lcp_len(same, same) == same.size());
        CHECK(extract_generation_suffix_ids(same, same).empty());

        const std::vector<uint32_t> longer_no_gen = {10u, 20u, 30u, 40u};
        CHECK(token_lcp_len(longer_no_gen, same) == same.size());
        CHECK(extract_generation_suffix_ids(longer_no_gen, same).empty());
    }

    // 5. Diverging prefix safety:
    //    5a. Complete divergence at token 0 (lcp == 0) must safely return empty rather than
    //        treating the entire prompt as a generation suffix.
    {
        const std::vector<int32_t> no_gen = {100, 200, 300};
        const std::vector<int32_t> with_gen = {999, 200, 300, 400};
        CHECK(token_lcp_len(no_gen, with_gen) == 0);
        CHECK(extract_generation_suffix_ids(no_gen, with_gen).empty());
    }
    //    5b. Boundary BPE merge (e.g. trailing token merges with generation prompt start):
    //        LCP stops before the merged token, keeping `with_gen[..lcp]` a true common prefix.
    {
        const std::vector<int32_t> no_gen = {1, 10, 20, 198};        // ends with "\n"
        const std::vector<int32_t> with_gen = {1, 10, 20, 271, 770}; // "\n\n" merged + "assistant"
        CHECK(token_lcp_len(no_gen, with_gen) == 3);
        const auto suffix = extract_generation_suffix_ids(no_gen, with_gen);
        const std::vector<int32_t> expected = {271, 770};
        CHECK(suffix == expected);
    }
}

void test_hexagon_multi_session_helpers() {
    using namespace accord_llama_wrapper;

    // 1. compute_hexagon_session_count edge cases (auto & explicit)
    CHECK(compute_hexagon_session_count(0ull, 0) == 1u);
    CHECK(compute_hexagon_session_count(2ull * kGiB, 0) == 1u);
    CHECK(compute_hexagon_session_count(static_cast<uint64_t>(3.1 * static_cast<double>(kGiB)), 0) == 1u);
    CHECK(compute_hexagon_session_count((31ull * kGiB) / 10ull, 0) == 1u);
    CHECK(compute_hexagon_session_count(static_cast<uint64_t>(3.94 * static_cast<double>(kGiB)), 0) == 2u);
    CHECK(compute_hexagon_session_count(6ull * kGiB, 0) == 2u);
    CHECK(compute_hexagon_session_count(6ull * kGiB + 1ull, 0) == 3u);
    CHECK(compute_hexagon_session_count(static_cast<uint64_t>(7.6 * static_cast<double>(kGiB)), 0) == 3u);
    CHECK(compute_hexagon_session_count(9ull * kGiB, 0) == 3u);
    CHECK(compute_hexagon_session_count(14ull * kGiB, 0) == 4u);
    CHECK(compute_hexagon_session_count((std::numeric_limits<uint64_t>::max)(), 0) == 4u);

    CHECK(compute_hexagon_session_count(14ull * kGiB, 1) == 1u);
    CHECK(compute_hexagon_session_count(1ull * kGiB, 2) == 2u);
    CHECK(compute_hexagon_session_count(1ull * kGiB, 3) == 3u);
    CHECK(compute_hexagon_session_count(1ull * kGiB, 4) == 4u);
    CHECK(compute_hexagon_session_count(1ull * kGiB, 9) == 4u);

    // 2. format_hexagon_devices_env
    CHECK(format_hexagon_devices_env(0u).empty());
    CHECK(format_hexagon_devices_env(1u).empty());
    CHECK(format_hexagon_devices_env(2u) == "HTP0:0,HTP0:1");
    CHECK(format_hexagon_devices_env(3u) == "HTP0:0,HTP0:1,HTP0:2");
    CHECK(format_hexagon_devices_env(4u) == "HTP0:0,HTP0:1,HTP0:2,HTP0:3");
    CHECK(format_hexagon_devices_env(7u) == "HTP0:0,HTP0:1,HTP0:2,HTP0:3");

    // 3. parse_hexagon_sessions_spec
    {
        int s = -1;
        CHECK(parse_hexagon_sessions_spec("auto", s) && s == 0);
        CHECK(parse_hexagon_sessions_spec(" AUTO ", s) && s == 0);
        CHECK(parse_hexagon_sessions_spec("1", s) && s == 1);
        CHECK(parse_hexagon_sessions_spec("2", s) && s == 2);
        CHECK(parse_hexagon_sessions_spec("3", s) && s == 3);
        CHECK(parse_hexagon_sessions_spec("4", s) && s == 4);
        for (const char* bad : {"", " ", "0", "5", "-1", "2x", "htp0"}) {
            CHECK(!parse_hexagon_sessions_spec(bad, s));
        }
    }

    // 4. Contiguous balanced multi-session layer partitioning (1D Painter's Partition DP)
    {
        // Equal 10 layers (500 MiB each), S=2 -> L0..L4 -> S0, L5..L9 -> S1 (100% contiguous).
        const std::vector<uint64_t> equal_10(10u, 500ull * kMiB);
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(2u, equal_10, {}, &loads);
        CHECK(sid.size() == 10u);
        CHECK(loads.size() == 2u);
        for (size_t i = 0u; i < 5u; ++i) CHECK(sid[i] == 0u);
        for (size_t i = 5u; i < 10u; ++i) CHECK(sid[i] == 1u);
        CHECK(loads[0] == 5ull * 500ull * kMiB);
        CHECK(loads[1] == 5ull * 500ull * kMiB);
        CHECK(loads[0] <= 3ull * kGiB && loads[1] <= 3ull * kGiB);
        // Deterministic repeat produces identical placement.
        CHECK(assign_layers_to_sessions(2u, equal_10, {}) == sid);
    }
    {
        // Equal 8 layers, S=2 -> L0..L3 -> S0, L4..L7 -> S1.
        const std::vector<uint64_t> equal_8(8u, 500ull);
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(2u, equal_8, {}, &loads);
        CHECK(sid.size() == 8u);
        for (size_t i = 0u; i < 4u; ++i) CHECK(sid[i] == 0u);
        for (size_t i = 4u; i < 8u; ++i) CHECK(sid[i] == 1u);
        CHECK(loads[0] == 2000ull && loads[1] == 2000ull);
    }
    {
        // Unequal [500 x 5, 250 x 5], S=2 -> L0..L3 -> S0 (2000), L4..L9 -> S1 (1750).
        const std::vector<uint64_t> unequal_10 = {
            500ull, 500ull, 500ull, 500ull, 500ull,
            250ull, 250ull, 250ull, 250ull, 250ull,
        };
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(2u, unequal_10, {}, &loads);
        CHECK(sid.size() == 10u);
        for (size_t i = 0u; i < 4u; ++i) CHECK(sid[i] == 0u);
        for (size_t i = 4u; i < 10u; ++i) CHECK(sid[i] == 1u);
        CHECK(loads[0] == 2000ull);
        CHECK(loads[1] == 1750ull);
    }
    {
        // Unequal [100, 50, 50, 100], S=2 -> L0..L1 -> S0 (150), L2..L3 -> S1 (150).
        const std::vector<uint64_t> symmetric_4 = { 100ull, 50ull, 50ull, 100ull };
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(2u, symmetric_4, {}, &loads);
        CHECK(sid.size() == 4u);
        CHECK(sid[0] == 0u && sid[1] == 0u && sid[2] == 1u && sid[3] == 1u);
        CHECK(loads[0] == 150ull && loads[1] == 150ull);
    }
    {
        // Unequal sizes + unassigned (0-byte) layers: contiguous split balances to 2.0 GiB / 2.0 GiB.
        const std::vector<uint64_t> sizes = {
            512ull * kMiB,
            0ull,
            1024ull * kMiB,
            512ull * kMiB,
            1024ull * kMiB,
            0ull,
            1024ull * kMiB,
        };
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(2u, sizes, {}, &loads);
        CHECK(sid.size() == sizes.size());
        CHECK(sid[0] == 0u && sid[1] == 0u && sid[2] == 0u && sid[3] == 0u);
        CHECK(sid[4] == 1u && sid[5] == 0u && sid[6] == 1u);
        CHECK(loads[0] == 2048ull * kMiB);
        CHECK(loads[1] == 2048ull * kMiB);
    }
    {
        // Fewer active layers than sessions (m=2, S=4): K=2 contiguous ranges on S0 and S1.
        const std::vector<uint64_t> two_layers = { 300ull, 0ull, 400ull };
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(4u, two_layers, {}, &loads);
        CHECK(sid.size() == 3u && sid[0] == 0u && sid[1] == 0u && sid[2] == 1u);
        CHECK(loads.size() == 4u && loads[0] == 300ull && loads[1] == 400ull && loads[2] == 0ull && loads[3] == 0ull);
    }
    {
        // Empty layer list returns empty assignment and zero loads.
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(3u, {}, {}, &loads);
        CHECK(sid.empty());
        CHECK(loads.size() == 3u && loads[0] == 0ull && loads[1] == 0ull && loads[2] == 0ull);
    }

    // 5. KEEP_EXISTING session-pinning stability and adjacency tie-break across reconnects
    {
        // Existing plan: L0 (1 GiB) on S0, L1 (1 GiB) on S1, L2 (1 GiB) on S0, L5 empty.
        // Reconnect keeps L0, L1, L2 pinned and adds L3 (0.5 GiB) + L4 (0.5 GiB);
        // both new layers must land on S1 (1.0 -> 2.0 GiB) to balance S0 (2.0 GiB) while keeping
        // L0/L1/L2 pinned on their original sessions.
        const std::vector<uint64_t> sizes = {
            1024ull * kMiB,
            1024ull * kMiB,
            1024ull * kMiB,
            512ull * kMiB,
            512ull * kMiB,
            0ull,
        };
        const std::vector<int32_t> pinned = {0, 1, 0, -1, -1, 1};
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(2u, sizes, pinned, &loads);
        CHECK(sid[0] == 0u);
        CHECK(sid[1] == 1u);
        CHECK(sid[2] == 0u);
        CHECK(sid[3] == 1u);
        CHECK(sid[4] == 1u);
        CHECK(sid[5] == 0u); // empty layer ignored and mapped to 0
        CHECK(loads[0] == 2048ull * kMiB);
        CHECK(loads[1] == 2048ull * kMiB);
    }
    {
        // Tie-break on equal session loads prefers the immediately preceding assigned layer's session.
        const std::vector<uint64_t> sizes = { 1000ull, 1000ull, 500ull };
        const std::vector<int32_t> pinned = { 0, 1, -1 };
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(2u, sizes, pinned, &loads);
        CHECK(sid[0] == 0u && sid[1] == 1u && sid[2] == 1u);
        CHECK(loads[0] == 1000ull && loads[1] == 1500ull);
    }
    {
        // Single-session mode always maps every layer to session 0.
        const std::vector<uint64_t> sizes = { 100ull, 0ull, 200ull };
        std::vector<uint64_t> loads;
        const auto sid = assign_layers_to_sessions(1u, sizes, {0, -1, 2}, &loads);
        CHECK(sid.size() == 3u && sid[0] == 0u && sid[1] == 0u && sid[2] == 0u);
        CHECK(loads.size() == 1u && loads[0] == 300ull);
    }
}

void test_pp_wave_helpers() {
    using namespace accord_llama_wrapper;

    // 1. compute_effective_n_rs_seq & compute_drafter_could_rollback
    CHECK(compute_effective_n_rs_seq(16u, false) == 0u);
    CHECK(compute_effective_n_rs_seq(1u, true) == 0u);
    CHECK(compute_effective_n_rs_seq(1u, false) == 0u);
    CHECK(compute_effective_n_rs_seq(16u, true) == 15u);
    CHECK(compute_effective_n_rs_seq(6u, true) == 5u);

    // Non-output stages receive `--drafter none` from Accord; rollback depends only on eff_window > 1.
    {
        const bool rb_non_out_none_w8 = compute_drafter_could_rollback(false, 8u, "none", 0, false);
        CHECK(rb_non_out_none_w8);
        CHECK(compute_effective_n_rs_seq(8u, rb_non_out_none_w8) == 7u);

        const bool rb_non_out_none_w1 = compute_drafter_could_rollback(false, 1u, "none", 0, false);
        CHECK(!rb_non_out_none_w1);
        CHECK(compute_effective_n_rs_seq(1u, rb_non_out_none_w1) == 0u);

        const bool rb_non_out_auto_w8 = compute_drafter_could_rollback(false, 8u, "auto", 0, false);
        CHECK(rb_non_out_auto_w8);
        CHECK(compute_effective_n_rs_seq(8u, rb_non_out_auto_w8) == 7u);

        const bool rb_non_out_auto_w1 = compute_drafter_could_rollback(false, 1u, "auto", 2, true);
        CHECK(!rb_non_out_auto_w1);
        CHECK(compute_effective_n_rs_seq(1u, rb_non_out_auto_w1) == 0u);

        // Output stages gate rollback on drafter_mode and MTP / draft model availability.
        const bool rb_out_none_w8 = compute_drafter_could_rollback(true, 8u, "none", 2, true);
        CHECK(!rb_out_none_w8);
        CHECK(compute_effective_n_rs_seq(8u, rb_out_none_w8) == 0u);

        const bool rb_out_dflash2_w8 = compute_drafter_could_rollback(true, 8u, "dflash2", 0, true);
        CHECK(rb_out_dflash2_w8);
        CHECK(compute_effective_n_rs_seq(8u, rb_out_dflash2_w8) == 7u);

        const bool rb_out_auto_empty_w8 = compute_drafter_could_rollback(true, 8u, "auto", 0, false);
        CHECK(!rb_out_auto_empty_w8);
        CHECK(compute_effective_n_rs_seq(8u, rb_out_auto_empty_w8) == 0u);

        const bool rb_out_auto_mtp_w8 = compute_drafter_could_rollback(true, 8u, "auto", 1, false);
        CHECK(rb_out_auto_mtp_w8);
        CHECK(compute_effective_n_rs_seq(8u, rb_out_auto_mtp_w8) == 7u);

        const bool rb_out_auto_draft_w8 = compute_drafter_could_rollback(true, 8u, "auto", 0, true);
        CHECK(rb_out_auto_draft_w8);
        CHECK(compute_effective_n_rs_seq(8u, rb_out_auto_draft_w8) == 7u);

        const bool rb_out_mtp_w1 = compute_drafter_could_rollback(true, 1u, "mtp", 1, false);
        CHECK(rb_out_mtp_w1);
        CHECK(compute_effective_n_rs_seq(1u, rb_out_mtp_w1) == 0u);
    }

    // 2. compute_default_batch_ubatch (desktop tuning + strict Hexagon / iOS Metal guard preservation)
    {
        const auto cuda = compute_default_batch_ubatch(false, "cuda", false, false);
        CHECK(cuda.batch == 2048u && cuda.ubatch == 1024u);
        const auto hip = compute_default_batch_ubatch(false, "hip", false, false);
        CHECK(hip.batch == 2048u && hip.ubatch == 1024u);
        const auto vk_desk = compute_default_batch_ubatch(false, "vulkan", false, false);
        CHECK(vk_desk.batch == 1024u && vk_desk.ubatch == 1024u);
        const auto vk_android = compute_default_batch_ubatch(false, "vulkan", false, true);
        CHECK(vk_android.batch == 1024u && vk_android.ubatch == 512u);
        const auto metal_mac = compute_default_batch_ubatch(false, "metal", false, false);
        CHECK(metal_mac.batch == 1024u && metal_mac.ubatch == 1024u);
        // iOS Metal and Hexagon defaults preserve mobile safety ceilings.
        const auto metal_ios = compute_default_batch_ubatch(false, "metal", true, false);
        CHECK(metal_ios.batch == 1024u && metal_ios.ubatch == 256u);
        const auto hex = compute_default_batch_ubatch(false, "hexagon", false, true);
        CHECK(hex.batch == 512u && hex.ubatch == 256u);
        const auto ocl = compute_default_batch_ubatch(false, "opencl", false, true);
        CHECK(ocl.batch == 1024u && ocl.ubatch == 512u);
        const auto cpu_desk = compute_default_batch_ubatch(true, "cpu", false, false);
        CHECK(cpu_desk.batch == 1024u && cpu_desk.ubatch == 512u);
        const auto cpu_mob = compute_default_batch_ubatch(true, "cpu", false, true);
        CHECK(cpu_mob.batch == 512u && cpu_mob.ubatch == 512u);
    }

    // 3. Hybrid / SWA / custom key+value head-dim KV estimator fallback
    {
        // Dense 40-layer GQA (2 KV heads, key_dim=256, value_dim=256, F16, ctx=8192)
        StageKvFallbackParams dense;
        dense.stage_lo = 0;
        dense.stage_hi = 40;
        dense.max_context = 8192;
        dense.n_head_kv = 2;
        dense.key_length = 256;
        dense.value_length = 256;
        dense.kv_elem_bytes = 2.0;
        const uint64_t dense_bytes = estimate_stage_kv_bytes_fallback(dense);
        // 40 * 8192 * 2 * (256 + 256) * 2 = 671,088,640 B (640 MiB)
        CHECK(dense_bytes == 640ull * kMiB);

        // Hybrid 3:1 GDN (full_attention_interval = 4 -> 10 attention + 30 recurrent layers)
        StageKvFallbackParams hybrid = dense;
        hybrid.full_attention_interval = 4u;
        hybrid.recurrent_layer_bytes = 2ull * kMiB;
        hybrid.n_rs_seq = 0u;
        const uint64_t hybrid_bytes = estimate_stage_kv_bytes_fallback(hybrid);
        // 10 * 16 MiB (KV) + 30 * 2 MiB (recurrent) = 220 MiB (vs 640 MiB naive)
        CHECK(hybrid_bytes == 220ull * kMiB);

        // SWA with 5:1 pattern (sliding_window=1024 -> padded ctx 3072 vs full 32768)
        StageKvFallbackParams swa;
        swa.stage_lo = 0;
        swa.stage_hi = 10;
        swa.max_context = 32768;
        swa.n_head_kv = 4;
        swa.key_length = 128;
        swa.value_length = 128;
        swa.sliding_window = 1024u;
        swa.sliding_window_pattern = 5u; // layers 4 and 9 full, 8 layers SWA
        swa.kv_elem_bytes = 2.0;
        const uint64_t swa_bytes = estimate_stage_kv_bytes_fallback(swa);
        // 2 full layers: 2 * 32768 * 4 * 256 * 2 = 128 MiB
        // 8 SWA layers (ctx = pad(1024+2048, 256) = 3072): 8 * 3072 * 4 * 256 * 2 = 48 MiB
        CHECK(swa_bytes == 176ull * kMiB);
    }

    // 4. True LRU victim selection
    {
        struct Entry {
            uint64_t last_access_seq = 0;
            uint64_t bytes = 0;
        };
        std::unordered_map<uint64_t, Entry> m;
        CHECK(find_lru_map_victim(m) == m.end());
        m[10] = Entry{5u, 100ull};
        m[20] = Entry{2u, 200ull};
        m[30] = Entry{9u, 300ull};
        auto v1 = find_lru_map_victim(m);
        CHECK(v1 != m.end() && v1->first == 20ull);
        // Touching key 20 makes key 10 the LRU victim.
        v1->second.last_access_seq = 12u;
        auto v2 = find_lru_map_victim(m);
        CHECK(v2 != m.end() && v2->first == 10ull);
    }
}

void test_drafter_dev_zero_copy_and_deferred_mtp_helpers() {
    using namespace accord_llama_wrapper;

    // 1. MTP device-row eligibility (`can_use_mtp_dev_rows`)
    CHECK(can_use_mtp_dev_rows(
        /*is_cpu_only=*/false, /*is_multi_device=*/false, /*is_mem_shared=*/false,
        /*chain_heads=*/false, /*target_on_gpu=*/true, /*draft_on_gpu=*/true, /*env_allow=*/true));
    // CPU-only, multi-device, shared-memory, chained-heads, CPU-draft, or env-disabled must fall back to host.
    CHECK(!can_use_mtp_dev_rows(true,  false, false, false, true,  true,  true));
    CHECK(!can_use_mtp_dev_rows(false, true,  false, false, true,  true,  true));
    CHECK(!can_use_mtp_dev_rows(false, false, true,  false, true,  true,  true));
    CHECK(!can_use_mtp_dev_rows(false, false, false, true,  true,  true,  true));
    CHECK(!can_use_mtp_dev_rows(false, false, false, false, false, true,  true));
    CHECK(!can_use_mtp_dev_rows(false, false, false, false, true,  false, true));
    CHECK(!can_use_mtp_dev_rows(false, false, false, false, true,  true,  false));

    // 2. Deferred MTP `[0..kept)` verify plan, chunk guard, and state-row mapping
    {
        // Typical verify step: n=6 tokens, kept=3 accepted tokens on single-GPU dev path.
        const auto p = plan_mtp_deferred_decode(
            /*chunk_pos=*/100u, /*chunk_len=*/6u, /*kept=*/3u,
            /*mtp_n_ctx=*/8192u, /*tgt_n_batch=*/2048u, /*tgt_n_seq_max=*/1u,
            /*seq_id=*/0, /*dev_rows_enabled=*/true);
        CHECK(p.valid);
        CHECK(p.use_dev_rows);
        CHECK(p.n_decode == 3u);
        CHECK(p.pending_dev_slot == 2048);
        CHECK(p.next_pending_row == 2);
        CHECK(mtp_dev_state_row_for_token(0u, p.pending_dev_slot) == 2048);
        CHECK(mtp_dev_state_row_for_token(1u, p.pending_dev_slot) == 0);
        CHECK(mtp_dev_state_row_for_token(2u, p.pending_dev_slot) == 1);
    }
    {
        // Single-token decode / 0-accepted verify step: kept=1.
        const auto p = plan_mtp_deferred_decode(
            /*chunk_pos=*/0u, /*chunk_len=*/6u, /*kept=*/1u,
            /*mtp_n_ctx=*/8192u, /*tgt_n_batch=*/512u, /*tgt_n_seq_max=*/2u,
            /*seq_id=*/1, /*dev_rows_enabled=*/true);
        CHECK(p.valid);
        CHECK(p.use_dev_rows);
        CHECK(p.n_decode == 1u);
        CHECK(p.pending_dev_slot == 513);
        CHECK(p.next_pending_row == 0);
        CHECK(mtp_dev_state_row_for_token(0u, p.pending_dev_slot) == 513);
    }
    {
        // Host fallback mode (dev_rows_enabled=false): plan is valid with use_dev_rows=false.
        const auto p = plan_mtp_deferred_decode(
            /*chunk_pos=*/64u, /*chunk_len=*/8u, /*kept=*/5u,
            /*mtp_n_ctx=*/4096u, /*tgt_n_batch=*/512u, /*tgt_n_seq_max=*/1u,
            /*seq_id=*/0, /*dev_rows_enabled=*/false);
        CHECK(p.valid);
        CHECK(!p.use_dev_rows);
        CHECK(p.n_decode == 5u);
        CHECK(p.pending_dev_slot == -1);
        CHECK(p.next_pending_row == 4);
    }
    {
        // Out-of-range seq_id disables dev_rows while keeping bounds metadata explicit.
        const auto p = plan_mtp_deferred_decode(
            /*chunk_pos=*/0u, /*chunk_len=*/4u, /*kept=*/2u,
            /*mtp_n_ctx=*/4096u, /*tgt_n_batch=*/512u, /*tgt_n_seq_max=*/1u,
            /*seq_id=*/1, /*dev_rows_enabled=*/true);
        CHECK(p.valid);
        CHECK(!p.use_dev_rows);
        CHECK(p.pending_dev_slot == -1);
    }
    {
        // Guard rejections: multi-chunk batch (chunk_len > tgt_n_batch), kept == 0,
        // kept > chunk_len, chunk_len == 0, or context overflow.
        CHECK(!plan_mtp_deferred_decode(0u, 2049u, 4u, 8192u, 2048u, 1u, 0, true).valid);
        CHECK(!plan_mtp_deferred_decode(0u, 4u, 0u, 8192u, 2048u, 1u, 0, true).valid);
        CHECK(!plan_mtp_deferred_decode(0u, 4u, 5u, 8192u, 2048u, 1u, 0, true).valid);
        CHECK(!plan_mtp_deferred_decode(0u, 0u, 0u, 8192u, 2048u, 1u, 0, true).valid);
        CHECK(!plan_mtp_deferred_decode(8190u, 4u, 3u, 8192u, 2048u, 1u, 0, true).valid);
        CHECK(plan_mtp_deferred_decode(8190u, 4u, 2u, 8192u, 2048u, 1u, 0, true).valid);
    }

    // 3. DFlash2 local vs remote mode selection & ascending target-layer check
    {
        CHECK(are_target_layers_strictly_ascending(std::vector<uint32_t>{1u, 8u, 16u, 24u, 31u}));
        CHECK(are_target_layers_strictly_ascending(std::vector<uint32_t>{5u}));
        CHECK(!are_target_layers_strictly_ascending(std::vector<uint32_t>{}));
        CHECK(!are_target_layers_strictly_ascending(std::vector<uint32_t>{1u, 8u, 8u, 24u}));
        CHECK(!are_target_layers_strictly_ascending(std::vector<uint32_t>{1u, 16u, 8u, 24u}));

        // Local single-GPU with strictly ascending target layers -> dev features enabled.
        CHECK(can_use_dflash2_dev_features(
            /*is_cpu_only=*/false, /*is_multi_device=*/false, /*has_remote_layers=*/false,
            /*target_on_gpu=*/true, /*draft_on_gpu=*/true,
            /*target_layers_strictly_ascending=*/true, /*env_allow=*/true));
        // Multi-stage PP (has_remote_layers=true) MUST keep host concatenation path.
        CHECK(!can_use_dflash2_dev_features(false, false, true,  true,  true,  true,  true));
        // CPU-only, multi-device, CPU target/draft, non-ascending layers, or LLAMA_DFLASH_DEV=0 -> host.
        CHECK(!can_use_dflash2_dev_features(true,  false, false, true,  true,  true,  true));
        CHECK(!can_use_dflash2_dev_features(false, true,  false, true,  true,  true,  true));
        CHECK(!can_use_dflash2_dev_features(false, false, false, false, true,  true,  true));
        CHECK(!can_use_dflash2_dev_features(false, false, false, true,  false, true,  true));
        CHECK(!can_use_dflash2_dev_features(false, false, false, true,  true,  false, true));
        CHECK(!can_use_dflash2_dev_features(false, false, false, true,  true,  true,  false));
    }
}

void test_head_output_flags_validation_and_capabilities() {
    using namespace accord_llama_wrapper;

    // 1. Default head_output is false; bare --head-output enables it and defaults role to "head".
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "0",
            "--end-layer", "16",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(!lp.head_output);
        CHECK(lp.summary_line.find("head_output=on") == std::string::npos);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--role", "head",
            "--first-layer", "0",
            "--end-layer", "16",
            "--head-output",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.head_output);
        CHECK(lp.role_str == "head");
        CHECK(lp.summary_line.find("head_output=on") != std::string::npos);
    }
    {
        // Omitted --role promotes cleanly to "head" when --head-output is active.
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "0",
            "--end-layer", "16",
            "--head-output=true",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(lp.head_output);
        CHECK(lp.role_str == "head");
    }
    {
        // Explicit --head-output=false keeps head_output disabled and allows any role/stage.
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--role", "stage",
            "--first-layer", "16",
            "--end-layer", "32",
            "--head-output=false",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
        CHECK(!lp.head_output);
        CHECK(lp.role_str == "stage");
    }

    // 2. Reject invalid --head-output values, non-zero --first-layer, non-head --role, and raw engine_args override.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--head-output=bogus",
        };
        bool threw = false;
        try { (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv); }
        catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--role", "head",
            "--first-layer", "4",
            "--end-layer", "16",
            "--head-output",
        };
        bool threw = false;
        try { (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv); }
        catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
    for (const char* bad_role : {"stage", "tail"}) {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--role", bad_role,
            "--first-layer", "0",
            "--end-layer", "16",
            "--head-output",
        };
        bool threw = false;
        try { (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv); }
        catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
    CHECK(is_forbidden_raw_flag("--head-output"));
    CHECK(is_forbidden_raw_flag("--head-output=true"));
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "--head-output",
        };
        bool threw = false;
        std::string msg;
        try { (void) parse_launch_argv(static_cast<int>(std::size(argv)), argv); }
        catch (const std::exception& e) { threw = true; msg = e.what(); }
        CHECK(threw && msg.find("cannot override Accord-managed boundary flag") != std::string::npos);
    }

    // 3. Runtime stage bounds validation: requires stage_lo == 0 && stage_hi < total_layers.
    validate_head_output_stage(/*head_output=*/false, 16, 32, 32);
    validate_head_output_stage(/*head_output=*/true, 0, 16, 32);
    for (const auto& tc : std::vector<std::array<int32_t, 3>>{
             {0, 32, 32},   // full model (stage_hi == n_layer)
             {1, 16, 32},   // non-zero stage_lo
             {0, 0, 32},    // empty stage
             {0, 33, 32},   // stage_hi > n_layer
             {0, 16, 0},    // invalid total_layers
         }) {
        bool threw = false;
        try {
            validate_head_output_stage(/*head_output=*/true, tc[0], tc[1], tc[2]);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 4. --accord-capabilities JSON advertises "head_output": true.
    {
        const std::string caps_json = build_capabilities_json_with_backends({"cuda", "cpu"}, {"cuda"});
        CHECK(caps_json.find("\"head_output\": true") != std::string::npos);
    }

    // 5. Capability bit & callback resolution across HeadOutput, TailOutput, and pure Stage.
    {
        // HeadOutput Stage 0 with drafter: advertises IN_PLACE_HEAD_EMBED + OUTPUT_HEAD + STAGE_OUTPUT_STEP +
        // TOKENIZER + NATIVE_DRAFT + NO_HIDDEN_OUT + VIRTUAL_SLICE; registers on_stage_output_step, NOT on_collect_taps.
        const auto ho_draft = resolve_stage_capabilities(
            /*is_first_stage=*/true, /*is_final_stage=*/false, /*head_output=*/true,
            /*has_vocab=*/true, /*drafter_active=*/true, /*has_owned_taps=*/true);
        CHECK(ho_draft.in_place_head_embed);
        CHECK(ho_draft.output_head);
        CHECK(ho_draft.stage_output_step);
        CHECK(ho_draft.tokenizer);
        CHECK(ho_draft.native_draft);
        CHECK(ho_draft.no_hidden_out);
        CHECK(ho_draft.virtual_slice);
        CHECK(ho_draft.register_on_stage_output_step);
        CHECK(ho_draft.register_on_chat_prepare_json);
        CHECK(!ho_draft.register_on_collect_taps);

        // HeadOutput Stage 0 without drafter: native_draft is false.
        const auto ho_nodraft = resolve_stage_capabilities(
            true, false, true, true, false, false);
        CHECK(ho_nodraft.in_place_head_embed && ho_nodraft.output_head && ho_nodraft.stage_output_step);
        CHECK(ho_nodraft.tokenizer && ho_nodraft.register_on_chat_prepare_json);
        CHECK(!ho_nodraft.native_draft);
        CHECK(ho_nodraft.register_on_stage_output_step);

        // Remote pure Stage (Stage 1..N-1 in HeadOutput): no output head, no stage_output_step,
        // no tokenizer/chat_prepare_json, collects taps.
        const auto remote_stage = resolve_stage_capabilities(
            false, false, false, true, false, true);
        CHECK(!remote_stage.in_place_head_embed);
        CHECK(!remote_stage.output_head);
        CHECK(!remote_stage.stage_output_step);
        CHECK(!remote_stage.tokenizer);
        CHECK(!remote_stage.native_draft);
        CHECK(!remote_stage.register_on_stage_output_step);
        CHECK(!remote_stage.register_on_chat_prepare_json);
        CHECK(remote_stage.register_on_collect_taps);

        // Remote pure Stage reaching final layer (Stage N-1 with --role stage under HeadOutput):
        // resolve_is_final_stage must be false, skipping output head & stage_output_step while collecting wire taps.
        {
            const char* argv[] = {
                "accord-engine-llamacpp", "accord-worker",
                "--model", "m.gguf",
                "--stage-id", "1",
                "--role", "stage",
                "--first-layer", "8",
                "--end-layer", "40",
                "--tap-layers", "12,24,36",
            };
            const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv);
            CHECK(!lp.head_output);
            CHECK(lp.role_str == "stage");
            const bool role_is_stage = (to_lower_ascii(lp.role_str) == "stage");
            CHECK(!resolve_is_final_stage(lp.end_layer, 40, role_is_stage));
            CHECK(resolve_is_final_stage(lp.end_layer, 40, /*role_is_stage=*/false));
            CHECK(!resolve_is_final_stage(20, 40, /*role_is_stage=*/false));

            const auto stage_last = resolve_stage_capabilities(
                /*is_first_stage=*/false,
                /*is_final_stage=*/resolve_is_final_stage(lp.end_layer, 40, role_is_stage),
                /*head_output=*/lp.head_output,
                /*has_vocab=*/true,
                /*drafter_active=*/false,
                /*has_owned_taps=*/!lp.tap_layers.empty());
            CHECK(!stage_last.in_place_head_embed);
            CHECK(!stage_last.output_head);
            CHECK(!stage_last.stage_output_step);
            CHECK(!stage_last.tokenizer);
            CHECK(!stage_last.native_draft);
            CHECK(!stage_last.register_on_stage_output_step);
            CHECK(!stage_last.register_on_chat_prepare_json);
            CHECK(stage_last.register_on_collect_taps);
        }

        // Standard TailOutput Stage N-1: unchanged.
        const auto tail_out = resolve_stage_capabilities(
            false, true, false, true, true, false);
        CHECK(!tail_out.in_place_head_embed);
        CHECK(tail_out.output_head && tail_out.stage_output_step && tail_out.tokenizer && tail_out.native_draft);
        CHECK(tail_out.register_on_stage_output_step);
        CHECK(tail_out.register_on_chat_prepare_json);
        CHECK(!tail_out.register_on_collect_taps);
    }
}

void test_hexagon_stage_guard_helpers_and_flags() {
    using namespace accord_llama_wrapper;

    // 1. compute_hexagon_auto_budget_bytes (matches acrd_expert_worker.cpp).
    CHECK(compute_hexagon_auto_budget_bytes(0ull, 0ull) == 2ull * kGiB);
    // 8 GiB avail -> min(8 GiB - 2 GiB = 6 GiB, 60% = 4.8 GiB) = 4.8 GiB.
    CHECK(compute_hexagon_auto_budget_bytes(0ull, 8ull * kGiB) ==
          (8ull * kGiB / 100ull) * 60ull + ((8ull * kGiB % 100ull) * 60ull) / 100ull);
    // 4 GiB avail -> min(2 GiB, 2.4 GiB) = 2 GiB.
    CHECK(compute_hexagon_auto_budget_bytes(0ull, 4ull * kGiB) == 2ull * kGiB);
    // Tight RAM (1 GiB avail) -> clamped to kHexagonMinAutoBudgetBytes (256 MiB).
    CHECK(compute_hexagon_auto_budget_bytes(0ull, 1ull * kGiB) == 256ull * kMiB);
    // Explicit GGML_HEXAGON_MBUF cap (dev_base = 4 GiB) -> 4 GiB - 512 MiB = 3584 MiB.
    CHECK(compute_hexagon_auto_budget_bytes(4ull * kGiB, 12ull * kGiB) == 3584ull * kMiB);
    // Small dev_base (512 MiB <= 768 MiB) -> max(256 MiB, 75% = 384 MiB) = 384 MiB.
    CHECK(compute_hexagon_auto_budget_bytes(512ull * kMiB, 12ull * kGiB) == 384ull * kMiB);
    // Tiny dev_base (128 MiB) -> floor 256 MiB.
    CHECK(compute_hexagon_auto_budget_bytes(128ull * kMiB, 12ull * kGiB) == 256ull * kMiB);

    // 2. compute_hexagon_stage_usable_vram_bytes:
    // 2a. Default (0, 0) single-session on 8 GiB avail -> clamped to 2750 MiB safe vmem ceiling.
    CHECK(compute_hexagon_stage_usable_vram_bytes(0ull, 0ull, 8ull * kGiB, std::nullopt, -1, true) ==
          2750ull * kMiB);
    // 2b. Default (0, 0) multi-session on 8 GiB avail -> UMA cap (~4.8 GiB), NOT clamped to 2750 MiB.
    const uint64_t uma_8gib = compute_hexagon_auto_budget_bytes(0ull, 8ull * kGiB);
    CHECK(uma_8gib > 2750ull * kMiB);
    CHECK(compute_hexagon_stage_usable_vram_bytes(0ull, 0ull, 8ull * kGiB, std::nullopt, -1, false) ==
          uma_8gib);
    // 2c. Default (0, 0) single-session on 4 GiB avail -> UMA cap 2048 MiB (< 2750 MiB).
    CHECK(compute_hexagon_stage_usable_vram_bytes(0ull, 0ull, 4ull * kGiB, std::nullopt, -1, true) ==
          2048ull * kMiB);
    // 2d. Default (0, 0) single-session with unknown avail_ram (0) -> 2 GiB fallback.
    CHECK(compute_hexagon_stage_usable_vram_bytes(0ull, 0ull, 0ull, std::nullopt, -1, true) ==
          2048ull * kMiB);
    // 2e. Explicit vram_budget override above 2750 MiB up to UMA cap on single-session.
    CHECK(compute_hexagon_stage_usable_vram_bytes(0ull, 0ull, 8ull * kGiB, 3500ull * kMiB, -1, true) ==
          3500ull * kMiB);
    // 2f. Explicit vram_budget above UMA cap is still bounded by UMA cap when avail_ram > 0.
    CHECK(compute_hexagon_stage_usable_vram_bytes(0ull, 0ull, 8ull * kGiB, 6ull * kGiB, -1, true) ==
          uma_8gib);
    // 2g. Explicit vram_budget with avail_ram == 0 honors exact explicit value.
    CHECK(compute_hexagon_stage_usable_vram_bytes(0ull, 0ull, 0ull, 3500ull * kMiB, -1, true) ==
          3500ull * kMiB);
    // 2h. GGML_HEXAGON_MBUF dev_total > 0: 4 GiB MBUF on 8 GiB avail -> 3584 MiB (not clamped to 2750 MiB).
    CHECK(compute_hexagon_stage_usable_vram_bytes(4ull * kGiB, 4ull * kGiB, 8ull * kGiB, std::nullopt, -1, true) ==
          3584ull * kMiB);
    // 2i. GGML_HEXAGON_MBUF dev_total > 0 still stays bounded by UMA cap on smaller RAM (4 GiB -> 2048 MiB).
    CHECK(compute_hexagon_stage_usable_vram_bytes(4ull * kGiB, 4ull * kGiB, 4ull * kGiB, std::nullopt, -1, true) ==
          2048ull * kMiB);
    // 2j. GGML_HEXAGON_MBUF dev_total > 0 with explicit vram_reserve_mib=1024 -> 4096 - 1024 = 3072 MiB.
    CHECK(compute_hexagon_stage_usable_vram_bytes(4ull * kGiB, 4ull * kGiB, 12ull * kGiB, std::nullopt, 1024, true) ==
          3072ull * kMiB);
    // 2k. GGML_HEXAGON_MBUF dev_total > 0 with explicit vram_budget < MBUF -> honors explicit budget.
    CHECK(compute_hexagon_stage_usable_vram_bytes(4ull * kGiB, 4ull * kGiB, 12ull * kGiB, 2048ull * kMiB, -1, true) ==
          2048ull * kMiB);

    // 3. --no-host / --host-buf parsing & last-wins semantics in engine_args.
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--backend", "hexagon",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 8ull * kGiB);
        CHECK(!lp.no_host.has_value());
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "--no-host",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 8ull * kGiB);
        CHECK(lp.no_host.has_value() && *lp.no_host == true);
        CHECK(lp.summary_line.find("no_host=on") != std::string::npos);
    }
    {
        const char* argv[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "--host-buf",
        };
        const auto lp = parse_launch_argv(static_cast<int>(std::size(argv)), argv, 8ull * kGiB);
        CHECK(lp.no_host.has_value() && *lp.no_host == false);
        CHECK(lp.summary_line.find("no_host=off") != std::string::npos);
    }
    {
        // Last-wins: --no-host then --host-buf -> false; --host-buf then --no-host -> true.
        const char* argv1[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "--no-host", "--host-buf",
        };
        const auto lp1 = parse_launch_argv(static_cast<int>(std::size(argv1)), argv1, 8ull * kGiB);
        CHECK(lp1.no_host.has_value() && *lp1.no_host == false);

        const char* argv2[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "--host-buf", "--no-host",
        };
        const auto lp2 = parse_launch_argv(static_cast<int>(std::size(argv2)), argv2, 8ull * kGiB);
        CHECK(lp2.no_host.has_value() && *lp2.no_host == true);
    }
    {
        // Inline boolean forms and invalid values.
        const char* argv1[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "--no-host=false",
        };
        const auto lp1 = parse_launch_argv(static_cast<int>(std::size(argv1)), argv1);
        CHECK(lp1.no_host.has_value() && *lp1.no_host == false);

        const char* argv2[] = {
            "accord-engine-llamacpp", "accord-worker",
            "--model", "m.gguf",
            "--", "--host-buf=0",
        };
        const auto lp2 = parse_launch_argv(static_cast<int>(std::size(argv2)), argv2);
        CHECK(lp2.no_host.has_value() && *lp2.no_host == true);

        for (const char* bad : {"--no-host=maybe", "--host-buf=invalid"}) {
            const char* bad_argv[] = {
                "accord-engine-llamacpp", "accord-worker",
                "--model", "m.gguf",
                "--", bad,
            };
            bool threw = false;
            try {
                (void) parse_launch_argv(static_cast<int>(std::size(bad_argv)), bad_argv);
            } catch (const std::exception&) {
                threw = true;
            }
            CHECK(threw);
        }
    }

    // 4. resolve_stage_model_no_host & is_hexagon_hostbuf_enabled (H1).
    CHECK(!is_hexagon_hostbuf_enabled(nullptr));
    CHECK(!is_hexagon_hostbuf_enabled(""));
    CHECK(!is_hexagon_hostbuf_enabled("0"));
    CHECK(is_hexagon_hostbuf_enabled("1"));
    CHECK(resolve_stage_model_no_host(std::nullopt, "hexagon", nullptr) == true);
    CHECK(resolve_stage_model_no_host(std::nullopt, "hexagon", "0") == true);
    CHECK(resolve_stage_model_no_host(std::nullopt, "hexagon", "1") == false);
    CHECK(resolve_stage_model_no_host(true, "hexagon", "1") == true);
    CHECK(resolve_stage_model_no_host(false, "hexagon", "0") == false);
    CHECK(resolve_stage_model_no_host(std::nullopt, "cuda", "0") == false);
    CHECK(resolve_stage_model_no_host(true, "cuda", nullptr) == true);

    // 5. compute_default_batch_ubatch (H2: Hexagon default batch=512 / ubatch=256).
    {
        const auto hex = compute_default_batch_ubatch(false, "hexagon", false, true);
        CHECK(hex.batch == 512u && hex.ubatch == 256u);
        const auto hex_desk = compute_default_batch_ubatch(false, "hexagon", false, false);
        CHECK(hex_desk.batch == 512u && hex_desk.ubatch == 256u);
    }

    // 6. H4: resolve_stage_load_mode & resolve_stage_lazy_mode (Hexagon PLE / low-RAM OOM guard).
    {
        CHECK(std::string(stage_load_mode_name(StageLoadMode::Auto)) == "auto");
        CHECK(std::string(stage_load_mode_name(StageLoadMode::None)) == "none");
        CHECK(std::string(stage_load_mode_name(StageLoadMode::Mmap)) == "mmap");
        CHECK(std::string(stage_load_mode_name(StageLoadMode::Mlock)) == "mlock");
        CHECK(std::string(stage_load_mode_name(StageLoadMode::MmapMlock)) == "mmap_mlock");

        // Explicit --mlock / --mmap / --no-mmap always win.
        CHECK(resolve_stage_load_mode(true, std::nullopt, false, false) == StageLoadMode::MmapMlock);
        CHECK(resolve_stage_load_mode(true, true, false, false) == StageLoadMode::MmapMlock);
        CHECK(resolve_stage_load_mode(true, false, false, false) == StageLoadMode::Mlock);
        CHECK(resolve_stage_load_mode(false, true, false, true) == StageLoadMode::Mmap);
        CHECK(resolve_stage_load_mode(false, false, false, false) == StageLoadMode::None);
        CHECK(resolve_stage_load_mode(false, false, true, false) == StageLoadMode::None);

        // CPU MoE spill branch preserved.
        CHECK(resolve_stage_load_mode(false, std::nullopt, true, true) == StageLoadMode::None);
        CHECK(resolve_stage_load_mode(false, std::nullopt, true, false) == StageLoadMode::Mmap);

        // Non-CPU-MoE branch: Auto when weights fit safe eager RAM; Mmap when they do not (H4).
        CHECK(resolve_stage_load_mode(false, std::nullopt, false, true) == StageLoadMode::Auto);
        CHECK(resolve_stage_load_mode(false, std::nullopt, false, false) == StageLoadMode::Mmap);

        // StageLazyMode names & resolution.
        CHECK(std::string(stage_lazy_mode_name(StageLazyMode::Auto)) == "auto");
        CHECK(std::string(stage_lazy_mode_name(StageLazyMode::On)) == "on");
        CHECK(std::string(stage_lazy_mode_name(StageLazyMode::Off)) == "off");

        // Hexagon always forces lazy_mode=On (even when fits_ram_for_eager_load is true).
        CHECK(resolve_stage_lazy_mode("hexagon", true) == StageLazyMode::On);
        CHECK(resolve_stage_lazy_mode("hexagon", false) == StageLazyMode::On);
        // Non-Hexagon forces lazy_mode=On whenever weights do not fit safe eager RAM, else Auto.
        CHECK(resolve_stage_lazy_mode("cuda", true) == StageLazyMode::Auto);
        CHECK(resolve_stage_lazy_mode("cuda", false) == StageLazyMode::On);
        CHECK(resolve_stage_lazy_mode("opencl", true) == StageLazyMode::Auto);
        CHECK(resolve_stage_lazy_mode("opencl", false) == StageLazyMode::On);
        CHECK(resolve_stage_lazy_mode("cpu", true) == StageLazyMode::Auto);
        CHECK(resolve_stage_lazy_mode("cpu", false) == StageLazyMode::On);
    }
}

void test_head_output_overlapped_prefill_and_local_tap_queue() {
    using namespace accord_llama_wrapper;

    // 1. DFlash2 device zero-copy must be disabled in HeadOutput mode so host local taps
    //    are captured into the FIFO queue before overlapped PrefillChunk(k+1) runs.
    CHECK(can_use_dflash2_dev_features(false, false, false, true, true, true, true, false));
    CHECK(!can_use_dflash2_dev_features(false, false, false, true, true, true, true, true));

    // 2. validate_head_output_step_position:
    //    - Overlapped intermediate prefill feed (OP_FLAG_NO_HIDDEN_OUT && !OP_FLAG_PREFILL_FINAL)
    //      accepts Stage 0 cur_pos >= req_pos + n_tokens and returns req_pos + n_tokens.
    CHECK(validate_head_output_step_position(/*cur_pos=*/512u, /*req_pos=*/0u, /*n=*/512u, true) == 512u);
    CHECK(validate_head_output_step_position(/*cur_pos=*/1024u, /*req_pos=*/0u, /*n=*/512u, true) == 512u);
    CHECK(validate_head_output_step_position(/*cur_pos=*/1280u, /*req_pos=*/512u, /*n=*/512u, true) == 1024u);
    //    - Overlapped feed fails closed when Stage 0 has not forwarded through req_pos + n_tokens.
    {
        bool threw = false;
        try {
            (void) validate_head_output_step_position(/*cur_pos=*/511u, /*req_pos=*/0u, /*n=*/512u, true);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    //    - Non-overlapped steps (PREFILL_FINAL / decode / verify) require strict equality.
    CHECK(validate_head_output_step_position(/*cur_pos=*/1280u, /*req_pos=*/1024u, /*n=*/256u, false) == 1280u);
    for (uint32_t bad_cur : {1279u, 1281u, 1536u}) {
        bool threw = false;
        try {
            (void) validate_head_output_step_position(bad_cur, 1024u, 256u, false);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    //    - Zero tokens and u32 overflow fail closed.
    {
        bool threw_zero = false;
        try {
            (void) validate_head_output_step_position(512u, 0u, 0u, true);
        } catch (const std::exception&) {
            threw_zero = true;
        }
        CHECK(threw_zero);

        bool threw_ovf = false;
        try {
            (void) validate_head_output_step_position(0xFFFF'FFFFu, 0xFFFF'FFFFu, 2u, true);
        } catch (const std::exception&) {
            threw_ovf = true;
        }
        CHECK(threw_ovf);
    }

    // 3. HeadLocalTapQueue FIFO ordering under overlapped prefill:
    //    Push(chunk 0: pos=0, n=4) -> Push(chunk 1: pos=4, n=3) -> Pop(0, 4) ->
    //    Push(chunk 2: pos=7, n=2) -> Pop(4, 3) -> Pop(7, 2).
    auto make_chunk = [](uint32_t pos, uint32_t n_tok, float tag) {
        HeadLocalTapChunk c;
        c.pos = pos;
        c.n_tokens = n_tok;
        HeadLocalTapLayer l1;
        l1.lid = 2u;
        l1.tap_width = 4u;
        l1.data.assign(static_cast<size_t>(n_tok) * 4u, tag);
        HeadLocalTapLayer l2;
        l2.lid = 10u;
        l2.tap_width = 4u;
        l2.data.assign(static_cast<size_t>(n_tok) * 4u, tag + 100.0f);
        c.layers.push_back(std::move(l1));
        c.layers.push_back(std::move(l2));
        return c;
    };

    HeadLocalTapQueue q;
    CHECK(q.empty() && q.size() == 0u);
    q.push(make_chunk(0u, 4u, 1.0f));
    q.push(make_chunk(4u, 3u, 2.0f));
    CHECK(q.size() == 2u);

    {
        const auto c0 = q.pop_exact(0u, 4u);
        CHECK(c0.pos == 0u && c0.n_tokens == 4u && c0.layers.size() == 2u);
        CHECK(c0.layers[0].lid == 2u && c0.layers[0].data[0] == 1.0f && c0.layers[0].data.back() == 1.0f);
        CHECK(c0.layers[1].lid == 10u && c0.layers[1].data[0] == 101.0f);
    }
    CHECK(q.size() == 1u);

    q.push(make_chunk(7u, 2u, 3.0f));
    CHECK(q.size() == 2u);

    {
        const auto c1 = q.pop_exact(4u, 3u);
        CHECK(c1.pos == 4u && c1.n_tokens == 3u && c1.layers[0].data[0] == 2.0f);
        const auto c2 = q.pop_exact(7u, 2u);
        CHECK(c2.pos == 7u && c2.n_tokens == 2u && c2.layers[1].data[0] == 103.0f);
    }
    CHECK(q.empty());

    // 4. Fail-closed checks: empty pop, wrong pos, wrong n_tokens, non-monotonic push, bad layer size.
    {
        bool threw = false;
        try {
            (void) q.pop_exact(0u, 1u);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    q.push(make_chunk(10u, 4u, 5.0f));
    {
        bool threw_pos = false;
        try {
            (void) q.pop_exact(11u, 4u);
        } catch (const std::exception&) {
            threw_pos = true;
        }
        CHECK(threw_pos);

        bool threw_len = false;
        try {
            (void) q.pop_exact(10u, 3u);
        } catch (const std::exception&) {
            threw_len = true;
        }
        CHECK(threw_len);

        // Queue entry remains intact after failed peek/pop mismatch until cleared.
        CHECK(q.size() == 1u);

        bool threw_overlap = false;
        try {
            q.push(make_chunk(12u, 2u, 6.0f));
        } catch (const std::exception&) {
            threw_overlap = true;
        }
        CHECK(threw_overlap);

        HeadLocalTapChunk bad_sz = make_chunk(14u, 2u, 7.0f);
        bad_sz.layers[0].data.pop_back();
        bool threw_sz = false;
        try {
            q.push(std::move(bad_sz));
        } catch (const std::exception&) {
            threw_sz = true;
        }
        CHECK(threw_sz);
    }

    // 5. discard_from(rollback_pos) preserves earlier chunks and drops rolled-back tail chunks.
    q.push(make_chunk(14u, 4u, 8.0f));
    CHECK(q.size() == 2u);
    q.discard_from(18u); // no-op when rollback_pos >= back_end
    CHECK(q.size() == 2u);
    q.discard_from(14u); // drops [14..18), preserves [10..14)
    CHECK(q.size() == 1u);
    {
        const auto c = q.pop_exact(10u, 4u);
        CHECK(c.pos == 10u && c.n_tokens == 4u);
    }
    CHECK(q.empty());

    // 6. clear() (reset / restore_state / finalize_turn) empties the queue cleanly.
    q.push(make_chunk(0u, 2u, 9.0f));
    q.push(make_chunk(2u, 2u, 10.0f));
    q.clear();
    CHECK(q.empty());
    {
        bool threw = false;
        try {
            (void) q.pop_exact(0u, 2u);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 7. Depth ceiling fail-closed at kMaxDepth.
    for (size_t i = 0; i < HeadLocalTapQueue::kMaxDepth; ++i) {
        q.push(make_chunk(static_cast<uint32_t>(i), 1u, static_cast<float>(i)));
    }
    CHECK(q.size() == HeadLocalTapQueue::kMaxDepth);
    {
        bool threw = false;
        try {
            q.push(make_chunk(static_cast<uint32_t>(HeadLocalTapQueue::kMaxDepth), 1u, 99.0f));
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    q.clear();
}

void test_select_top1_with_prob() {
    using namespace accord_llama_wrapper;
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    int32_t id = -99;
    float prob = -1.0f;

    // Invalid inputs
    CHECK(!select_top1_with_prob(nullptr, 4, id, prob, 0.5f));
    const float single[1] = { 1.0f };
    CHECK(!select_top1_with_prob(single, 0, id, prob, 0.5f));
    const float all_bad[3] = { nan_v, -inf_v, nan_v };
    CHECK(!select_top1_with_prob(all_bad, 3, id, prob, 0.0f));
    const float has_pos_inf[3] = { 1.0f, inf_v, 2.0f };
    CHECK(!select_top1_with_prob(has_pos_inf, 3, id, prob, 0.0f));

    // Argmax-only fast path (p_min <= 0.0f) skips softmax and returns out_prob = 1.0f.
    const float uniform[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    CHECK(select_top1_with_prob(uniform, 4, id, prob, 0.0f));
    CHECK(id == 0 && prob == 1.0f);
    CHECK(select_top1_with_prob(uniform, 4, id, prob, -0.5f));
    CHECK(id == 0 && prob == 1.0f);

    // Exact softmax probability when above p_min (with -INF and NaN ignored, best_id not first).
    const float logits[6] = { -inf_v, 0.0f, nan_v, 2.0f, 1.0f, -100.0f };
    const double ref_sum = std::exp(0.0 - 2.0) + 1.0 + std::exp(1.0 - 2.0);
    const float ref_prob = static_cast<float>(1.0 / ref_sum);
    CHECK(select_top1_with_prob(logits, 6, id, prob, 0.01f));
    CHECK(id == 3 && std::fabs(prob - ref_prob) < 1e-6f);

    // Threshold just below ref_prob accepts and stays exact.
    CHECK(select_top1_with_prob(logits, 6, id, prob, ref_prob - 1e-4f));
    CHECK(id == 3 && prob >= ref_prob - 1e-4f && std::fabs(prob - ref_prob) < 1e-6f);

    // Threshold just above ref_prob rejects (out_prob < p_min).
    CHECK(select_top1_with_prob(logits, 6, id, prob, ref_prob + 1e-4f));
    CHECK(id == 3 && prob < ref_prob + 1e-4f);

    // Early-exit upper bound: 100 equal logits -> exact prob 0.01, p_min = 0.25 -> inv = 4.
    // Exits at sum_exp = 5.0 (out_prob = 0.2f < 0.25f) before visiting all 100 entries.
    std::vector<float> flat(100, 3.0f);
    flat[95] = 3.0f; // tie still picks lowest index 0
    CHECK(select_top1_with_prob(flat.data(), 100, id, prob, 0.25f));
    CHECK(id == 0 && prob < 0.25f && prob >= 0.01f);
    CHECK(std::fabs(prob - 0.2f) < 1e-6f);

    // Early-exit when best_id is at the tail (best_id's 1.0 is counted upfront).
    flat[99] = 3.0001f;
    CHECK(select_top1_with_prob(flat.data(), 100, id, prob, 0.25f));
    CHECK(id == 99 && prob < 0.25f && prob > 0.19f);

    // p_min > 1.0f always returns out_prob = 0.0f.
    CHECK(select_top1_with_prob(single, 1, id, prob, 1.5f));
    CHECK(id == 0 && prob == 0.0f);

    // p_min == 1.0f accepts a single finite logit (prob == 1.0) and rejects a tie (prob == 0.5).
    CHECK(select_top1_with_prob(single, 1, id, prob, 1.0f));
    CHECK(id == 0 && prob == 1.0f);
    const float tie2[2] = { 4.0f, 4.0f };
    CHECK(select_top1_with_prob(tie2, 2, id, prob, 1.0f));
    CHECK(id == 0 && prob < 1.0f);

    // Negative logits with large magnitude and -INF tail.
    const float neg[4] = { -1000.0f, -999.0f, -inf_v, -1050.0f };
    const float ref_neg = static_cast<float>(1.0 / (1.0 + std::exp(-1.0)));
    CHECK(select_top1_with_prob(neg, 4, id, prob, 0.1f));
    CHECK(id == 1 && std::fabs(prob - ref_neg) < 1e-6f);
}

void test_query_available_ram_live() {
    using namespace accord_llama_wrapper;
#if defined(_WIN32) || defined(__linux__) || defined(__APPLE__)
    const auto avail = query_available_ram_bytes();
    CHECK(avail.has_value() && *avail > 0);
#endif
}

} // namespace

int main() {
    test_cpu_cores();
    test_preserves_native_auto_defaults_when_omitted();
    test_group_a_all_flags_and_island_fallback();
    test_ram_budget_zero_and_keep_mib_loosening_tightening_and_auto_revert();
    test_llamacpp_native_flags_and_last_wins_and_overrides();
    test_rejects_all_25_forbidden_flags_and_equals_form();
    test_multi_gpu_coalescing_flags_valid_and_invalid();
    test_drafter_flags_normalization_overrides_and_quiet_log();
    test_rejects_typos_and_raw_help_and_invalid_ranges();
    test_clamp_ios_available_memory_bytes();
    test_compute_ios_metal_usable_vram_bytes();
    test_capabilities_json_advertises_expert_role();
    test_extract_generation_suffix_ids();
    test_hexagon_multi_session_helpers();
    test_pp_wave_helpers();
    test_drafter_dev_zero_copy_and_deferred_mtp_helpers();
    test_head_output_flags_validation_and_capabilities();
    test_hexagon_stage_guard_helpers_and_flags();
    test_head_output_overlapped_prefill_and_local_tap_queue();
    test_select_top1_with_prob();
    test_query_available_ram_live();
    if (g_failures > 0) {
        std::fprintf(stderr, "llamacpp_acrd_wrapper_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "llamacpp_acrd_wrapper_test: all tests passed\n");
    return 0;
}
