# `accord-engine-llamacpp`

[English version (ACCORD_PLUGIN_README.md)](ACCORD_PLUGIN_README.md)

`accord-engine-llamacpp` は、[`Accord`](https://github.com/X8Z-poker/Accord)（`ACRD 0.6.0` / C-ABI v4）向けに [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)（ベースコミット `5dbb1917`、`ggml/` 配下は差分ゼロ）をフォークした MIT ライセンスのプラグインです。

- 単一バイナリでの動作モード: 1 つの実行ファイルで Stage PP（同一プロセス `--head-output` を含む `head`、`stage`、`tail`）、Expert Fabric ホスト（`ACCORD_REMOTE_EXPERTS`）、および Expert Fabric ワーカー（`--accord-expert-worker`、バックエンド対応の GGML 量子化形式を動的に検出）を兼ねます。
- 対応バックエンドとターゲット: CPU（AVX2、AVX-512、NEON、KleidiAI）、CUDA、Vulkan、Metal、HIP、OpenCL、Qualcomm Hexagon NPU に加え、iOS / iPadOS 向け静的ライブラリターゲット（`accord_llamacpp_worker`）に対応します。
- 上流との差分境界: パッチ対象ファイルの一覧とリベース手順は [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) を参照してください。

`accord` にバイナリを登録します（または `accord` と同じフォルダに配置します）。

```bash
accord plugin add /path/to/accord-engine-llamacpp
accord plugin ls
```

> **免責事項**: このフォークのアダプタおよびフック部分のコードは AI コーディングエージェントを用いて作成されており、人間による全行レビューや第三者のセキュリティ監査は受けていません。
> 実機での動作確認はメンテナ個人の所有ハードウェア構成に限られています。
> 本ソフトウェアは MIT License のもとで現状有姿（**AS IS**）で提供され、動作保証、損害賠償責任、および継続的なメンテナンスの約束はありません。

---

## 1. 実行モードと引数の渡し方

### 1.1 トップレベルの起動モード判定

`--accord-expert-worker` を最初に優先し、それ以外はリテラル区切り `--` より前の引数を左から走査して最初に現れたフラグで動作モードを決定します。

- `--accord-expert-worker`（または `accord-expert-worker`、最優先）: Expert Fabric TCP ワーカー（`op = 24..=27`）として起動します。`--` 区切りを使わず、専用フラグを直接渡します。リモートから `StartExpertWorker` 経由で起動する場合、ネットワーク越しの `--cache-dir` と `--mmap-slab-dir` 指定は拒否されるため、ワーカー側の `<ACCORD_HOME>/local.toml`（`[local].expert_cache_dir`、`[local].expert_cache_max_gib`）でローカルパスを設定してください。
- `--accord-capabilities`: GPU を初期化せずに機能マニフェスト JSON（`protocol: "acrd-0.6"`）を `stdout` へ出力し、終了コード `0` で終了します。
- `--accord-probe`: 登録済みの `ggml` バックエンドを読み込み、ハードウェア検出 JSON（`schema_version: 1`）を `stdout` へ出力して終了コード `0` で終了します。
- `--help` / `-h`: トップレベルの使い方を `stderr` へ出力して終了コード `0` で終了します（`--` より前に置く必要があります。`--` より後ろに渡すと未知の `engine_args` としてエラーになります）。
- 既定モード（`accord-worker` または `[外側フラグ] [-- <engine_args...>]`）: 上記のフラグがいずれも現れない場合、Stage PP のホストまたはワーカーとして起動します。

### 1.2 Stage PP の引数優先順位と制約

- 外側フラグ（`--` より前）: `accord` が自動生成します。`-ngl`、`-fa`、`--cpu-moe`、`-b`、`-ub`、`-ot` などの `llama.cpp` 固有フラグを `--` より前に置くと外側フラグ検証でエラーになります。
- 内側 `<engine_args>`（`--` より後ろ）: **Stage PP** ワーカー向けには、`accord` によって `cluster.toml [local].engine_args` -> ワーカー `local.toml [local].engine_args` -> `cluster.toml [islands.<id>].engine_args` -> `accord up -- <ARGS>` の順に連結され、左から右へ評価（**後勝ち / last-wins**）されます。内側のフラグが外側の ResourceBox 指定値を上書きすると、`stderr` に `[accord-wrapper:llamacpp] override: ...` が出力されます。なお `accord` はワーカー側の `local.toml [local].engine_args` を `--accord-expert-worker` には**渡しません**（`StartExpertWorker` には `cluster.toml [islands.<id>].engine_args` のみが転送されます）。同一ノードで両ロールを兼ねる可能性がある場合は、片方のロール専用の非互換フラグを `[local].engine_args` に混ぜないよう注意してください。
- `--` 以降で禁止されるフラグ: Accord が管理する 25 個の境界・トポロジフラグ（`--listen`、`--bind`、`--worker-id`、`--island`、`--edge-kind`、`--allowed-initiator-id`、`--allowed-initiator-roles`、`--secret-file`、`--stage-id`、`--role`、`--first-layer`、`--end-layer`、`--head-output`、`--model`、`--slice`、`--manifest-id`、`--slice-sha256`、`--virtual-slice`、`--plan-epoch`、`--wire-quant`、`--tap-layers`、`--draft-sha256`、`--devices`、`--device-vram-budgets`、`--device-splits`）は `--` 以降では拒否されます。外側専用フラグ（`--backend`、`--vram-budget-bytes`、`--spill-budget-bytes`、`--trace-stage`、`--trace-stage-log`）も `--` 以降では未知の引数として拒否されます。
- RAM 予算フラグの相互作用に関する注意: `--` より後ろで `--ram-budget-bytes` または `--memory-cap-bytes` を指定すると、`--` より後ろで `--ram-keep-mib` もあわせて再指定しない限り、外側の `--ram-keep-mib` 制約は解除されます。両方が有効な場合の実効上限は `min(ram_budget_mib, avail_ram_mib - ram_keep_mib)` です。

---

## 2. Stage PP CLI オプション

### 2.1 調整可能なエンジンオプション（`--` 以降 / `engine_args`）

特に記載がない限り、長いフラグは空白区切り（`--flag val`）と `=` 結合（`--flag=val`）の両方を受け付けます。

#### デバイスとスレッド

| フラグ / 別名 | 既定値 | 有効値 | 説明・注意点 |
| :--- | :--- | :--- | :--- |
| `--device`, `--gpu`, `-dev <N>` | `0`（または外側 `--device`） | `0..255` | 選択されたバックエンド内の単一 GPU インデックスです。マルチ GPU の `--devices`（2 基以上）が有効な場合は拒否されます。 |
| `--cpu-cores`, `-t`, `--threads`, `--cpu-threads <SPEC>` | `auto`（`logical > 2` なら `max(1, logical / 2)`、それ以外は `logical`） | 個数 `1..4096` または範囲・CSV（`0-7`, `0,2,4,6`） | デコード計算スレッド数（`cp.n_threads`）です。範囲や CSV 指定は合計スレッド数（`1..4096`）へ換算されます。 |
| `-tb`, `--threads-batch <SPEC>` | `auto`（`--threads` と同値） | `0`, `auto`, 個数 `1..4096`, 範囲・CSV | Prefill およびバッチ処理時のスレッド数（`cp.n_threads_batch`）です。`--` 以降でのみ指定できます。 |

#### コンテキスト・バッチ・KV キャッシュ・Flash Attention

| フラグ / 別名 | 既定値 | 有効値 | 説明・注意点 |
| :--- | :--- | :--- | :--- |
| `--ctx`, `--max-context`, `-c`, `--ctx-size <N>` | `8192`（初期化時に `>= 128` へクランプ） | `64..16777216` (`2^24`) | コンテキスト長（`cp.n_ctx`）です。**注意**: `--` 以降で上書きしても `accord` HTTP ゲートウェイ側の `--ctx` 上限は変わらないため、通常は `accord up --ctx` 側で揃えてください。 |
| `--kv`, `--kv-cache`, `-ctk <FMT>` | `auto` (`f16`) | `auto`, `f16` (`fp16`), `bf16`, `q8_0` (`q8`), `q4_0` (`q4`), `f32` (`fp32`) | K と V 両方の KV キャッシュ型（`type_k`, `type_v`）を設定します。量子化 KV（`q8_0`, `q4_0`）は Flash Attention 対応を前提とします（`-ctk` は `--` 以降専用）。 |
| `--max-chunk`, `-b`, `--batch-size <N>` | バックエンド・OS 別 `auto` | `1..INT_MAX`（`>= min_ubatch` にクランプ） | 論理バッチ上限（`cp.n_batch`）です。`auto` 既定値: CUDA / HIP は `2048`、Vulkan / Metal / OpenCL / デスクトップ CPU は `1024`、Hexagon およびモバイル（iOS / Android）CPU は `512`。 |
| `-ub`, `--ubatch-size <N>` | バックエンド・OS 別 `auto` | `1..INT_MAX`（`min_ubatch..=n_batch` にクランプ） | 物理マイクロバッチサイズ（`cp.n_ubatch`、`--` 以降専用）です。`auto` 既定値: CUDA / HIP / デスクトップ Vulkan / macOS Metal は `1024`、OpenCL / CPU / モバイル Vulkan は `512`、Hexagon および iOS Metal は `256`。 |
| `--max-window <N>` | `16` | `1..INT_MAX`（`1..16` にクランプ） | 投機的検証ウィンドウの最大行数です。ドラフタによるロールバックが起こり得る構成では再帰状態スナップショット数（`n_rs_seq = max_window - 1`、不要時は `0`）の算出にも使われます。 |
| `--flash-attn`, `-fa [MODE]` | `auto` | 値なし `-fa` (`on`), `auto`, `on`/`1`/`true`, `off`/`0`/`false` | Flash Attention モード（`LLAMA_FLASH_ATTN_TYPE_*`）です。`--` 以降でのみ指定できます。 |
| `--io-timeout-secs <N>` | `600` | `0..86400`（`0` は `600s`） | 接続ごとの ACRD TCP ソケット I/O タイムアウト秒数です。 |

#### メモリ予算・GPU オフロード・MoE 配置

| フラグ / 別名 | 既定値 | 有効値 | 説明・注意点 |
| :--- | :--- | :--- | :--- |
| `--vram-reserve-mib`, `--vram-margin`, `--vram-margin-mb <N\|auto>` | `auto` | `0..INT_MAX`（外側）; `auto`, `-1`, `0..INT_MAX`（内側） | `ngl=auto` 計算時に確保する空き VRAM 余裕量です。`auto` は単体/デスクトップ GPU で `1024 MiB`、iOS Metal `mmap` 時に `640 MiB`（`--no-mmap`/`--mlock` 時は `256 MiB`）、UMA OpenCL で `512 MiB` を確保し、さらに計算スクラッチ分として `768 MiB`（iOS Metal `--no-mmap`/`--mlock` 時は `320 MiB`、iOS Metal `mmap` 時は `640 MiB` に内包されるため追加 `0 MiB`）を差し引きます。Hexagon（`GGML_HEXAGON_MBUF` 未設定時）の単一セッションでは UMA 上限内で `2750 MiB` に制限されます。Windows 11 WDDM 環境では `>= 1728` を推奨します。 |
| `--ram-budget-bytes`, `--memory-cap-bytes <BYTES\|auto>` | `auto` (`-1`) | `0..UINT64_MAX`（外側）; `auto`, `-1`, `0..UINT64_MAX`（内側） | ホスト RAM 上限バイト数です（`0` を渡すと `ngl=auto` 時の暗黙 CPU MoE 退避を禁止します）。`--` 以降で指定すると、`--ram-keep-mib` も `--` 以降で再指定しない限り外側の `--ram-keep-mib` は解除されます。 |
| `--ram-keep-mib <MIB\|auto>` | `auto`（未設定） | `0..UINT64_MAX`（外側）; `auto`, `-1`, `0..UINT64_MAX`（内側） | 空きとして残す最小ホスト RAM 容量（MiB、`avail_ram - ram_keep_mib`）です。`--ram-budget-bytes` とは `min(...)` で合成されます。 |
| `-ngl`, `--n-gpu-layers <auto\|all\|N>` | `auto` (`-1`) | `auto` (`-1`), `all` (`999`), `0..INT_MAX` | GPU オフロード層数（`--` 以降専用）です。`auto` は CPU 時に `0`、GPU 時は重み・KV・スクラッチが収まれば全担当層（`999`）を載せます。MoE モデルが VRAM を超える場合（`-ot` 未指定かつ `ram_cap != 0`）、Dense / Attention / GDN / KV を GPU に残したまま（`ngl=999`）超過分の MoE 層だけをホスト RAM へ逃がします（`n_cpu_moe` / `cpu_moe`）。 |
| `--cpu-moe [BOOL]` | `false` | 値なし（`true`）または `=BOOL` | 全層の MoE エキスパート重み（`blk.*.ffn_(gate\|up\|down\|gate_up)_exps`）をホスト CPU メモリに配置します（`--` 以降専用）。 |
| `--n-cpu-moe`, `-ncmoe <N>` | `0` | `0..INT_MAX` | 担当ステージ先頭から `N` 層分（`[stage_lo .. min(stage_hi, stage_lo + N))`）の MoE エキスパート重みをホスト CPU メモリに配置します（`--` 以降専用）。 |
| `--op-offload [BOOL]`, `--no-op-offload` | `auto`（CPU MoE 有効時は `false`、それ以外は `true`） | 値なしまたは `=BOOL`（`--no-op-offload` は値不可） | ホスト常駐テンソル演算の `cp.op_offload` を切り替えます（`--` 以降専用）。`cpu_moe` または `n_cpu_moe > 0` のときは毎トークンの PCIe 重み転送を防ぐため既定で `false` になります。 |
| `--moe-cache-size <SIZE>` | `0`（GPU EP ホスト時は自動、他は無効） | バイト数または `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`（1024 進） | ホスト常駐 MoE エキスパート用の GPU VRAM ClassLRU キャッシュ容量（`cp.moe_cache_size`、`--` 以降専用）です。非 Hexagon の GPU MoE バックエンドで `ACCORD_REMOTE_EXPERTS` が非空のときは、未指定（`0`）でも使用可能 VRAM の余裕分から自動計算されます（最小 `256 MiB`）。 |
| `-ot`, `--override-tensor <REGEX=BUFT>` | 空 | 空でない `llama.cpp` バッファ上書き指定（複数指定可） | 生の `tensor_buft_overrides` ルールを追加します（`--` 以降専用）。1 つでも指定すると `-ngl auto` による暗黙の `cpu_moe` / `n_cpu_moe` 自動調整は無効になります。 |
| `--mmap [BOOL]`, `--no-mmap` | `auto` | 値なしまたは `=BOOL`（`--no-mmap` は値不可） | 重みロード方式を上書きします（`--` 以降専用）。未指定時は、CPU MoE 使用中でもステージ重みが安全な RAM 余裕（`min(avail - 4 GiB, 75% avail)` かつ `<= ram_cap`）に収まれば一括 RAM 読み込み（`NONE`）、超える場合は OOM 回避のため `MMAP` を選びます（iOS Metal は既定で `MMAP`）。 |
| `--mlock [BOOL]`, `--no-mlock` | `false` | 値なしまたは `=BOOL`（`--no-mlock` は値不可） | モデル重みを物理 RAM にロックします（`--no-mmap` 併用時は `MLOCK`、それ以外は `MMAP_MLOCK`、`--` 以降専用）。 |
| `--no-host [BOOL]`, `--host-buf [BOOL]` | `auto`（Hexagon で `GGML_HEXAGON_HOSTBUF` 非ゼロ以外は `true`、他は `false`） | 値なしまたは `=BOOL` | `mp.no_host` を制御します（`--host-buf` は `--no-host` の反転、`--` 以降専用）。Hexagon NPU では FastRPC の IOVA 枯渇と RMS_NORM 破損を避けるため既定で `no_host=true` になります。 |

#### 投機的デコードとログ出力

| フラグ / 別名 | 既定値 | 有効値 | 説明・注意点 |
| :--- | :--- | :--- | :--- |
| `--drafter <MODE>` | `auto` | `auto`, `none` (`off`), `mtp` (`nextn`), `dflash2` (`dflash`), `draft` (`external`) | 出力ヘッド保持ステージの投機的ドラフタモードです。`auto` は `--draft-model` があれば GGUF ヘッダから DFlash/DFlash2・外部 MTP・通常ドラフトを自動判別し、なければターゲット GGUF 内の埋め込み MTP/NextN 層を使い、どちらもなければ `none` になります。 |
| `--no-draft` | — | 値なしフラグ | 投機的ドラフトを無効化します。`--drafter none` の別名です（`--` 以降専用）。 |
| `--draft-model <PATH>` | 空 | `.gguf` ファイルパス | 補助ドラフト GGUF（DFlash/DFlash2、外部 MTP、または自己回帰ドラフトモデル）を指定します。GPU オフロード有効時（`--draft-ngl != 0`）は VRAM 自動計算で `draft_gguf_bytes + 512 MiB` を予約します。 |
| `--draft-max`, `--draft-n-max <auto\|0\|N>` | `0` (`auto`) | `auto`, `0`, `1..INT_MAX` | 1 ステップあたりの最大ドラフト提案トークン数で、`max_window - 1` 以下にクランプされます（`--` 以降専用）。**警告**: `0` は無効化ではなく `auto` を意味します。無効化には `--drafter none` または `--no-draft` を使ってください。`auto` 上限: DFlash/DFlash2 は `block_size - 1`（または `min(max_window - 1, 7)`）、外部 MTP は `min(max_window - 1, 4)`、埋め込み MTP は `min(max_window - 1, 5)`（多段連結時は `<= n_mtp_layers`）、外部ドラフトは `min(max_window - 1, 5)`。 |
| `--draft-p-min <FLOAT>` | `0.05` | `0.0..=1.0` | ドラフトトークンの提案を継続する最小 top-1 ソフトマックス確率閾値です（`--` 以降専用）。 |
| `--draft-ngl`, `--n-gpu-layers-draft`, `-ngld <auto\|all\|N>` | `auto` (`-1`) | `auto` (`-1`), `all` (`999`), `0..INT_MAX` | `--draft-model` の GPU オフロード層数です（`--` 以降専用）。`auto` は GPU バックエンド時に `999`、CPU 時に `0` となります。 |
| `--verbose-llama-log [BOOL]` | `false` | 値なしまたは `=BOOL` | 上流 `llama.cpp` の起動時 `INFO` / `DEBUG` ログを `stderr` に残します（`--` 以降専用。既定では `accord` の stderr 末尾 32 行にラッパー診断行を収めるため `WARN` 未満を抑止します）。 |

### 2.2 Accord 管理の外側フラグ（`--` より前のみ）

以下は `accord` がステージプロセス起動時に生成する外側フラグです（`--ctx`、`--kv`、`--device`、`--drafter`、`--draft-model`、`--io-timeout-secs`、`--vram-reserve-mib`、`--ram-budget-bytes`、`--ram-keep-mib`、`--cpu-cores`、`--max-chunk`、`--max-window` も外側の ResourceBox 入力として `--` より前で受け付けます）。なお Stage PP モードは CLI の `--secret-file` を**受け付けません**。ステージ認証の共有鍵は C API 引数または環境変数 `ACCORD_EDGE_SECRET_FILE` / `ACCORD_CLUSTER_SECRET` で渡します（`--accord-expert-worker` は `--secret-file <PATH>` を直接受け付けます）。

| 外側フラグ | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--model`, `--slice <PATH>` | 必須 | 元 GGUF またはステージスライスのファイルパスです。 |
| `--listen`, `--bind <ADDR>` | `127.0.0.1:30552` | TCP 待受アドレスです（先頭の `tcp://` は除去されます）。 |
| `--worker-id <ID>` | `llamacpp.stage_0` | 応答側ピア ID です（`--island` より優先されます）。 |
| `--island <ID>` | — | `--worker-id` 省略時の応答側ピア ID です。 |
| `--allowed-initiator-id <ID>` | 制限なし | 接続を許可する開始側ピア ID を制限します。 |
| `--stage-id <N>` | `0` | ステージ番号（`0..65535`）です。 |
| `--role <head\|stage\|tail>` | `tail`（`--head-output` 時は `head`） | ACRD ステージロールです。 |
| `--first-layer <LO>` | `0` | 担当開始レイヤ番号（`>= 0`、閉区間）です。 |
| `--end-layer <HI>` | `total_layers` | 担当終了レイヤ番号（`> first_layer`、半開区間）です。 |
| `--head-output [BOOL]` | `false` | Stage 0 プロセス内でステートレス出力ヘッドとドラフタを同居実行します（`--first-layer 0`、`--role head`、`end_layer < total_layers` が必須）。 |
| `--wire-quant <FMT>` | `q8_0` | ステージ間アクティベーション量子化形式（`q8_0`/`q8`, `bf16`, `f16`/`fp16`, `f32`/`fp32`）です。 |
| `--tap-layers <CSV>` | 空 | 多段 DFlash2 用に `[first_layer, end_layer)` 内で抽出する 0 始まりのレイヤ後タップ番号（カンマ区切り）です。 |
| `--manifest-id <HEX64>` | 全ゼロ | 64 桁 16 進数のモデルマニフェスト SHA-256 です。 |
| `--slice-sha256 <HEX64\|virtual>` | 全ゼロ | 64 桁 16 進数のスライス SHA-256、または `--virtual-slice` を有効にする `virtual` です。 |
| `--virtual-slice [BOOL]` | `false` | 分割せず元の GGUF から `[first_layer, end_layer)` を直接読み込みます。 |
| `--plan-epoch <U64>` | `1` | 単調増加する実行プランエポック番号です。 |
| `--backend <NAME>` | `auto` | 計算バックエンド（`auto`, `cuda`, `vulkan`/`vk`, `metal`, `hip`/`rocm`, `opencl`/`cl`, `hexagon`/`htp`, `cpu`）です。 |
| `--devices <CSV>` | 空 | マルチ GPU ステージ統合で束ねる重複のない GPU 番号列（`0..255`、例: `0,1`）です。 |
| `--device-vram-budgets <CSV>` | 空 | デバイスごとの VRAM 上限バイト数列（要素数は `--devices` と同数）です。 |
| `--device-splits <CSV>` | 空 | 狭義単調増加のレイヤ分割境界列（要素数は `len(--devices) - 1`）です。 |
| `--vram-budget-bytes <BYTES>` | `auto` | ResourceBox VRAM 上限バイト数です。 |
| `--spill-budget-bytes <BYTES>` | `auto` | ResourceBox ディスク退避予算メタデータ（バイト数）です。 |
| `--trace-stage [BOOL]` | `false` | ステージ内の実行トレースログを有効化します。 |
| `--edge-kind`, `--allowed-initiator-roles`, `--draft-sha256`, `--trace-stage-log` | — | 互換用の no-op として `--` より前でのみ受け付けます。 |

---

## 3. Expert Fabric (EP) オプション

### 3.1 EP ワーカー CLI フラグ（`--accord-expert-worker`）

`--accord-expert-worker` の後ろへ直接指定します（`--` は挟みません）。

| フラグ | 既定値 | 有効値 | 説明・注意点 |
| :--- | :--- | :--- | :--- |
| `--listen <HOST:PORT>` | `0.0.0.0:30552` | `<host:port>` または `tcp://<host:port>` | Expert Fabric RPC（`op = 24..=27`）の TCP 待受アドレスです。 |
| `--backend <NAME>` | `cpu` | `cpu`, `cuda`, `vulkan` (`vk`), `metal`, `opencl` (`cl`), `hexagon` (`htp`), `hip` (`rocm`), `auto` | `ggml_mul_mat_id` 3D エキスパートスラブを実行する計算バックエンドです。 |
| `--gpu <INDEX>` | `0` | `>= 0` | 非 CPU バックエンド使用時の GPU デバイス番号です（`--device` の名前指定を解除します）。 |
| `--device <NAME\|INDEX>` | 未設定 | 非負整数またはデバイス名部分文字列 | 非 CPU `ggml` デバイスを番号または大文字小文字を区別しない名前・説明文の部分一致で選択します。 |
| `--threads <N>` | `auto`（物理コア数） | `1..GGML_MAX_N_THREADS` | CPU スレッドプールのワーカースレッド数です。既定で物理コア数を自動検出します。SMT 対応 x86 CPU では物理コア数への固定（例: 8C/16T なら `--threads 8`）を推奨します。 |
| `--poll <0..100>` | `50` | `0..100` | CPU スレッドプールのスピンポーリング強度です（`0` でスピンなし、`100` で常時スピン）。 |
| `--max-ram-gib <FLOAT>` | `auto` | `> 0.0` | エキスパートスラブ用のソフトメモリ上限（GiB）です。`auto`: CPU は `min(avail - 4 GiB, 75% avail)`、デスクトップ GPU は `free_vram - 1728 MiB`、Hexagon は `min(avail - 2 GiB, 60% avail)`（または `GGML_HEXAGON_MBUF - 512 MiB`）、Android UMA は `min(avail - 2 GiB, 60% avail)` でクランプ、iOS Metal は `--mmap-slabs` 時 `metal_working_set - 640 MiB`（無効時は `safe_ios_avail - 512 MiB`）。 |
| `--hexagon-sessions <auto\|1..4>` | `auto`（または `ACCORD_HEXAGON_SESSIONS`） | `auto`, `1..4`（`=VAL` 可） | `--device` 未指定かつ `--gpu 0` のときに、Painter's Partition DP で連続レイヤ区間を仮想 Hexagon セッション（`HTP0:0..N-1`）へ分割配置します。`auto` は予算 `<= 3.1 GiB` で `1`、それを超える場合は `clamp(ceil(budget / 3.0 GiB), 1, 4)` を選びます。 |
| `--cache-dir <DIR>` | 無効 | 空でないディレクトリパス | 再起動間でエキスパート重みを保持する内容アドレス指定（`model_hash` + 形状 + 層/エキスパート番号）のローカル SSD キャッシュ先です。**ワーカー `local.toml`（`[local].expert_cache_dir`）または単体起動専用**であり、リモート `StartExpertWorker` の `engine_args` では拒否されます。 |
| `--cache-max-gib <FLOAT>` | 無制限 | `> 0.0` | `--cache-dir` が使用する最大ディスク容量（GiB）です（`[local].expert_cache_max_gib` でも設定可）。 |
| `--mmap-slabs`, `--no-mmap-slabs`, `--mmap-slabs=<BOOL>` | `off`（`accord` 経由の iOS Metal は `true`） | 値なしまたは `=BOOL` | ページ境界整列済みの読み取り専用ファイルバック `mmap` スラブを `buffer_from_host_ptr` で割り当てます（**Metal** と **CPU** バックエンドのみ対応。OpenCL やホストポインタ非対応 dGPU では使用不可）。iOS / iPadOS Metal では Jetsam `phys_footprint` を消費しないよう `accord` が既定で有効化します。 |
| `--mmap-slab-dir <DIR>` | `<cache-dir>/mmap_slabs` または `<TMPDIR>/accord_mmap_slabs_*` | 空でないディレクトリパス | `--mmap-slabs` 用バッキングファイルの配置先です（指定すると `--mmap-slabs` も有効になります）。**ローカル管理または単体起動専用**であり、リモート `StartExpertWorker` の `engine_args` では拒否されます。 |
| `--no-residency` | `off` | 値なしフラグ | Metal バックエンド初期化前に `GGML_METAL_NO_RESIDENCY=1` を設定します。 |
| `--worker-id`, `--peer-id <ID>` | `accord-expert-worker` | 空でないピア ID | ACRD 相互認証ハンドシェイクで通知する応答側ピア ID です。 |
| `--allowed-initiator-id <ID>` | 空（制限なし） | ピア ID 文字列 | 接続を受け入れる開始側ピア ID を制限します。 |
| `--secret-file <PATH>` | 空（環境変数へフォールバック） | ファイルパス（Unix は `0600`） | 64 桁 16 進数の共有シークレットファイルのパスです（省略時は `ACCORD_EDGE_SECRET_FILE` または `ACCORD_CLUSTER_SECRET` を参照）。 |
| `--io-timeout-secs <N>` | `300` | `0..86400`（`0` は `300s`） | 接続ごとのソケット I/O タイムアウト秒数です。1GbE や USB 越しに数 GiB の重みを流し込む手動単体起動時は `600` への引き上げを推奨します。 |
| `--selftest` | `off` | 値なしフラグ | 単体テスト、4 種の活性化関数（`SwiGLU`, `GeGLU`, `ReGLU`, `SiLU_NoGate`）、量子化・Grouped GEMM 一致確認、および TCP C-ABI v4 ループバック検証を実行して終了します。 |
| `--selftest-mmap-ladder` | `off` | 値なしフラグ | デバイス余裕上限まで段階的に読み取り専用 `mmap` スラブを増やすメモリラダー診断を実行し、一時ファイルを削除して終了します。 |
| `--selftest-perf` | `off` | 値なしフラグ（調整フラグ併用可） | Decode-1T と Prefill-Batch のマイクロベンチマークを最大 4 ケース（`active_k == 8` または `experts < 8` のときは 3 ケース）実行して終了します。`--quant <TYPE>` (`q4_k`)、`--embd <N>` (`2048`)、`--ff <N>` (`1536`)、`--experts <N>` (`32`)、`--layers <N>` (`8`)、`--active-k <N>` (`4`)、`--iters <N>` (`32`) で条件を変更できます。 |
| `--help`, `-h` | — | 値なしフラグ | `--accord-expert-worker` の使い方を `stderr` に出力して終了コード `0` で終了します。 |

### 3.2 EP ホストの動作要件と挙動

`accord-engine-llamacpp` が Expert Fabric ホストとして低頻度 MoE エキスパートをリモートへオフロードするには、以下の条件をすべて満たす必要があります。

1. リモートエキスパート有効ビルド: `-DACCORD_WIRE_C_INCLUDE_DIR` と `-DACCORD_WIRE_C_LIB` に `accord-wire-c`（C-ABI v4）を指定してビルドされ、CMake 変数 `LLAMA_ACCORD_REMOTE_EXPERTS` が自動的に有効化されていること（コンパイル時に `LLAMA_HAVE_ACCORD_REMOTE_EXPERTS=1` を定義）。
2. GPU 実行かつホスト常駐 MoE 重みの存在: GPU バックエンドが有効（`split_mode != TENSOR`）であり、かつ `-ngl auto` による VRAM 超過時の自動退避、`--cpu-moe`、または `--n-cpu-moe N` によって少なくとも 1 層の MoE エキスパート重みがホスト CPU メモリに置かれていること。
3. 正の `cp.moe_cache_size`: `llama_moe_cache` の生成には `n_expert_used` スロット以上を確保できる `cp.moe_cache_size > 0` が必要です。非 Hexagon の GPU MoE バックエンドで `ACCORD_REMOTE_EXPERTS` が非空の場合、`-- --moe-cache-size` を省略（`0`）しても使用可能 VRAM の余裕分から自動計算されます。
4. 標準 3 分割 3D SwiGLU テンソル構造: 対象層が連続したホスト常駐 3D テンソル `ffn_gate_exps`、`ffn_up_exps`、`ffn_down_exps` を持ち、全対象層で同一の `(n_embd, ff_dim, n_experts)` 形状かつワーカー対応フォーマットであること（結合 `ffn_gate_up_exps`、バイアス、`ffn_post_exp_norm`、`swiglu_clamp_exp`、重み/入力スケールテンソル、アダマール回転を持つ層は除外されます）。
5. 単一接続先（先頭エンドポイントのみ）: `ACCORD_REMOTE_EXPERTS` は単一の `host:port` に接続します。カンマ区切りで複数指定された場合は警告を出し、先頭の `host:port` のみを使用して末尾側エキスパート（`n_experts - 1` から降順）を対象層へラウンドロビン割り当てします。

---

## 4. 環境変数リファレンス

### 4.1 Expert Fabric ホスト環境変数

| 環境変数 | 既定値 | 対象 | 説明 |
| :--- | :--- | :--- | :--- |
| `ACCORD_REMOTE_EXPERTS` | 未設定 | EP ホスト | 接続先 EP ワーカーの TCP アドレス（`host:port`）です。カンマ区切り時は先頭のみ使用されます。 |
| `ACCORD_REMOTE_EXPERTS_SECRET` | 未設定 | EP ホスト | 64 桁 16 進数（32 バイト）の共有 HMAC シークレットです。`ACCORD_REMOTE_EXPERTS_SECRET_FILE` より優先されます。再接続無効時（`ACCORD_REMOTE_EXPERTS_RECONNECT_MAX=0`）は接続直後に、再接続有効時は終了時にメモリ上でゼロ消去されます。 |
| `ACCORD_REMOTE_EXPERTS_SECRET_FILE` | 未設定 | EP ホスト | 1 行目に 64 桁 16 進数シークレットを格納した通常ファイル（Unix では権限 `0600`、`<= 256 KiB`）のパスです。 |
| `ACCORD_REMOTE_EXPERTS_QUANT` | `q8_0` | EP ホスト | アクティベーションのワイヤ量子化形式（`q8_0`/`q8`, `bf16`, `f16`/`fp16`, `f32`/`fp32`）です。未設定時に `n_embd % 32 != 0` のモデルでは自動的に `f16` へフォールバックします（明示 `q8_0` 指定時はエラーになります）。 |
| `ACCORD_REMOTE_EXPERTS_FRAC` | `0.35` | EP ホスト | 各層でリモートへオフロードするエキスパート割合（`0.0..=1.0` にクランプ、`<= 0.0` で無効）です。ユーザーが調整できるよう `accord up` はこの変数を上書きしません。 |
| `ACCORD_REMOTE_EXPERTS_MAX_GIB` | ワーカーの `max_ram_bytes` | EP ホスト | リモートエキスパート RAM 使用量の上限（GiB、非負浮動小数、`min(worker_max_ram, cap)`、`0.0` はオフロード無効化）です。 |
| `ACCORD_REMOTE_EXPERTS_TIMEOUT_S` | `0`（C-ABI 既定 `300s`） | EP ホスト | EP クライアント RPC のソケット I/O タイムアウト秒数（符号なし整数、`0` は既定の `300s`）です。 |
| `ACCORD_REMOTE_EXPERTS_RECONNECT_MAX` | `3` | EP ホスト | 通信切断時の再接続と `KEEP_EXISTING` 再同期の最大試行回数です（`0..=10` にクランプ、`0` で再接続を無効化）。通信以外の RPC エラーでは再試行せず終了します。 |

### 4.2 認証およびワーカー実行時環境変数

| 環境変数 | 既定値 | 対象 | 説明 |
| :--- | :--- | :--- | :--- |
| `ACCORD_EDGE_SECRET_FILE` | 未設定 | Stage / EP ワーカー | メモリ渡しシークレットや `--secret-file` がない場合に `accord-wire-c` が読み込む 64 桁 16 進数シークレットファイル（Unix は `0600`、`"raw:"` 接頭辞は禁止）のパスです。 |
| `ACCORD_CLUSTER_SECRET` | 未設定 | Stage / EP ワーカー | `--secret-file` も `ACCORD_EDGE_SECRET_FILE` も未設定のときに `accord-wire-c` が参照する 64 桁 16 進数シークレット文字列です。 |
| `ACCORD_HEXAGON_SESSIONS` | 未設定（`auto`） | EP ワーカー（Hexagon） | CLI で `--hexagon-sessions` が省略されたときに使われる仮想 Hexagon セッション数（`auto` または `1..4`）です。 |
| `ACCORD_MTP_DEV` | `1`（有効） | Stage PP（MTP） | 単一 GPU 実行時の埋め込み・外部 MTP 向けゼロコピー GPU `h_nextn` 状態受け渡しを制御します。`0` でホストメモリ経由を強制します。 |
| `LLAMA_DFLASH_DEV` | `1`（有効） | Stage PP（DFlash2） | DFlash/DFlash2 の全タップ層がローカル・狭義昇順・非 `--head-output`・単一 GPU のときに、ゼロコピー GPU `layer_inp_dev` 受け渡しを有効化します。`0` でホスト結合を強制します。 |
| `ACCORD_HOME` | OS 既定 | Stage / EP ワーカー | Accord のデータディレクトリです。Android OpenCL ビルドでは `GGML_OPENCL_KERNEL_CACHE_DIR` 未設定時に `<ACCORD_HOME>/cl-cache` の基準パスとして使われます。 |
| `TMPDIR` | `/tmp`（Android は `/data/local/tmp`） | EP ワーカー（Unix） | 一時的な `--mmap-slabs` ファイルおよび `--selftest` 用シークレットファイルの作成先ルートです。 |

### 4.3 MoE キャッシュおよびバックエンド環境変数

| 環境変数 | 既定値 | 対象 | 説明 |
| :--- | :--- | :--- | :--- |
| `LLAMA_MOE_CACHE_IN_GRAPH` | `1`（有効） | Stage PP（`--moe-cache-size`） | `<= 8` トークンのマイクロバッチで計算グラフ内のデバイス側キャッシュ検索・充填を有効化します。`ACCORD_REMOTE_EXPERTS`、CPU ミス分担、アダマール回転、またはトレース出力が有効な場合は自動的に無効化されます（`0` でホスト側検索を強制）。 |
| `GGML_HEXAGON_HOSTBUF` | `0`（Stage PP `hexagon` / Android `auto` および Android `--accord-probe` で未設定時に自動設定） | Stage PP / Probe（Hexagon） | Hexagon v73 での IOVA 枯渇と RMS_NORM 破損を防ぐため、Stage PP（`hexagon` または Android `auto`、あわせて `mp.no_host = true`）および Android `--accord-probe` ではバックエンド読み込み前に未設定時 `0` を自動設定します（EP ワーカーでは `ggml-hexagon` 既定の `true` のままです）。`1` を明示すると rpcmem ホストバッファを再度有効化できます。 |
| `GGML_HEXAGON_MBUF` | `512M,1G,0`（`total=0` は無制限） | Stage / EP ワーカー（Hexagon） | 上流 `ggml-hexagon` の 3 要素 CSV `dyn,static,total` 上限（既定 `512M,1G,0`）です。デバイスメモリ容量に効くのは第 3 要素（`total`）のみで、`4G` のような単一値指定は `dyn` しか変わりません。`total > 0` の場合、自動計算ではシステム `MemAvailable` ではなく HTP スクラッチ用に `512 MiB` を予約した `total - 512 MiB` を基準にします。 |
| `GGML_HEXAGON_DEVICES` | 自動（マルチセッション時は `HTP0:0,..`） | EP ワーカー（Hexagon） | 明示的な Hexagon 仮想デバイス一覧です。環境変数として既に非空の値が設定されている場合、`--hexagon-sessions` はその値を変更しません。 |
| `GGML_METAL_NO_RESIDENCY` | 未設定（`0`） | Stage / EP ワーカー（Metal） | バックエンド初期化前に `1` を設定すると Metal residency set を無効化します（EP ワーカーの `--no-residency` でも設定されます）。 |
| `GGML_OPENCL_KERNEL_CACHE_DIR` | `<ACCORD_HOME>/cl-cache`（Android） | Stage / EP ワーカー（OpenCL） | コンパイル済み OpenCL カーネルキャッシュの保存先ディレクトリです。Android で未設定の場合は自動的に設定・作成されます。 |

純粋に上流由来の調整項目や一般的なエンジンオプションは、上流の [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) ドキュメントおよび `--help` を参照してください。

---

## 5. 設定例

### 5.1 Stage PP のパススルー指定

`accord up --` を使って、ホストのステージプロセスへ Flash Attention、量子化 KV キャッシュ、および Windows 11 WDDM 向け VRAM マージンを渡す例です（`--vram-reserve` は `accord up` 側の CLI フラグであり、`--` 以降のエンジン側フラグ `--vram-reserve-mib` とは別名です）。

```bash
accord up /models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
  --ctx 32768 --kv q8 --vram-reserve 1728 \
  -- -fa on
```

### 5.2 Expert Fabric (EP) ホスト

`accord-engine-llamacpp` を EP ホストとして使うため、GPU VRAM MoE キャッシュ（`--moe-cache-size 2G`）を有効化し、`ACCORD_REMOTE_EXPERTS_FRAC` を調整する例です。

```bash
ACCORD_REMOTE_EXPERTS_FRAC=0.45 \
accord up /models/Qwen3.8-125B-UD-IQ4_XS.gguf \
  -c cluster.toml \
  -- --cpu-moe --moe-cache-size 2G -fa on
```

### 5.3 Expert Fabric (EP) ワーカー

ワーカーマシンの `<ACCORD_HOME>/local.toml` でローカル SSD エキスパートキャッシュとスレッド数を設定する例です（`accord link` 待機時に自動適用されます）。

```toml
[local]
engine = "accord-engine-llamacpp"
backend = "cpu"
expert_threads = 8
expert_cache_dir = "/var/cache/accord-ep"
expert_cache_max_gib = 40.0
```

`accord` は Stage PP 用のフラグ混入を防ぐため `local.toml [local].engine_args` を `--accord-expert-worker` へ転送しません。`--poll` などの追加フラグはコーディネータ側の `cluster.toml [islands.<id>].engine_args` に記述してください。

```toml
[islands.ep_cpu]
role = "expert"
engine_args = ["--poll", "50"]
```

または、認証シークレットファイルを指定して `--accord-expert-worker` を手動で単体起動する例です（例示 IP は RFC 5737 `TEST-NET-1` を使用しています）。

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

## 6. ソースビルドとリポジトリガイド

<details>
<summary>ソースからのビルドと動作確認</summary>

まず [`X8Z-poker/Accord`](https://github.com/X8Z-poker/Accord) から `accord-wire-c`（C-ABI v4）をビルドします。

```bash
cd /path/to/Accord
cargo build --release -p accord-wire-c
```

次に `accord-engine-llamacpp` のリポジトリルートへ移動し、リポジトリツリーの外にビルドディレクトリを指定して、`accord_wire.h` とビルド済みの `accord-wire-c` ライブラリを参照して構成・ビルドします。

```bash
cd /path/to/accord-engine-llamacpp
cmake -S . -B /path/to/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_ACCORD_WORKER=ON \
  -DACCORD_WIRE_C_INCLUDE_DIR=/path/to/Accord/crates/accord-wire-c/include \
  -DACCORD_WIRE_C_LIB=/path/to/Accord/target/release/libaccord_wire_c.a
cmake --build /path/to/build --target accord-engine-llamacpp accord_llamacpp_wrapper_test test-accord-remote-experts -j
```

バックエンド・プラットフォーム別の補足は以下のとおりです。

- GPU バックエンドを有効にする場合は `-DGGML_CUDA=ON`、`-DGGML_VULKAN=ON`、`-DGGML_METAL=ON`、または `-DGGML_HIP=ON` を追加します。
- Linux `x86_64` のローカルビルドでは `-DGGML_NATIVE=ON`（または `-DCMAKE_CXX_FLAGS="-march=native"`）を追加すると、ビルドホストが対応する命令セット（AVX2 / AVX-512 / FMA / F16C 等）が有効になります。
- Windows MSVC では `-DACCORD_WIRE_C_LIB` に `accord_wire_c.dll.lib` を指定し、`accord-engine-llamacpp.exe` と同じフォルダに `accord_wire_c.dll` を配置します。
- iOS / iPadOS 向け静的ライブラリをビルドする場合は `-DLLAMA_ACCORD_IOS_STATIC=ON` を追加します（ターゲット `accord_llamacpp_worker` が生成されます）。

CTest、機能・ハードウェアプローブ、および Expert Fabric のループバック自己診断でビルドを検証します。

```bash
ctest --test-dir /path/to/build -R "accord_llamacpp_wrapper_test|test-accord-remote-experts" --output-on-failure
/path/to/build/bin/accord-engine-llamacpp --accord-capabilities
/path/to/build/bin/accord-engine-llamacpp --accord-probe
/path/to/build/bin/accord-engine-llamacpp --accord-expert-worker --backend cpu --selftest
```

</details>

- [AGENTS.md](AGENTS.md) — プラグインリポジトリの開発方針、差分境界、検証チェックリスト。
- [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) — 上流 `llama.cpp` に対するパッチ範囲と同期手順。
- [LICENSE](LICENSE) — MIT License。
