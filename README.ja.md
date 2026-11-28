# m5progemma4

[English](README.md) | [日本語](README.ja.md)

**`m5gemma4 v9`** — Apple M5 Pro 向けの Gemma 4 12B Unified `oQ6e` 推論エンジンです。ビルドと推論では C++20、Objective-C++、Metal 4.1、Metal Performance Primitives (NAX)、macOS 標準フレームワークを使います。Hugging Face client はモデルファイルを取得します。

### リリースのハイライト

| 機能 | 検証値または範囲 |
|---|---|
| 合成 Prefill | T=512 で **960.47 tok/s**、host 同期 wall time、3 process 中央値 |
| RingBuffer Decode | prompt 265 tokens、出力 200 tokens、3 process 中央値で no-MTP **24.10 tok/s** に対し default **115.77 tok/s** |
| NAX dense GEMM | 4096×4096 matrix で FP16 **29.43 TFLOPS** |
| Process-primed startup | max-seq 4096 adaptive MTP の Engine load **814.62 ms**、Combined startup **1,012.46 ms** |
| Vision と audio | 添付ごとの attention mask に対応する統合 native image/audio 入力経路 |
| 実行時依存関係 | C++20、Objective-C++、Metal、macOS 標準フレームワーク |

## 対象システム

MacBook Pro `Mac17,9`、Apple M5 Pro、CPU 18 コア（Super 6 + Performance 12）、GPU 20 コア、ユニファイドメモリ 64 GiB で検証しました。検証時のソフトウェアは macOS 27.0.1 (26A434) と Xcode 27.2 (27B52) です。M5 Pro 構成を対象とし、Metal 4.1 / MPP NAX に対応する macOS が必要です。

## クイックスタート

Xcode 27.2 と Hugging Face Hub CLI (`hf`) を用意し、`m5progemma4` をクローンしてリポジトリ直下で実行します。

```sh
git clone https://github.com/kekke-9NC/m5progemma4.git
cd m5progemma4
hf download Jundot/gemma-4-12B-it-oQ6e-mtp --revision e088e22eb3a2ea6ee6928cbb3c8441e3cd74b0be --local-dir ./model
make
./m5gemma4 --prompt "日本の首都はどこですか？一文で答えてください。"
```

ダウンロードされるファイルには、`oQ6e` のモデルシャード 2 個、公開元が配布する同じリビジョンの `model-mtp.safetensors`、トークナイザーファイルが含まれます。モデルファイルは [Jundot のモデルリポジトリ](https://huggingface.co/Jundot/gemma-4-12B-it-oQ6e-mtp/tree/main) から取得します。Loader は公開元の MTP 重みを同じスナップショットから読み込みます。実行ファイルは既定で `./model`、`./weights`、現在のディレクトリ、または実行ファイルの隣にある互換モデルを探します。設定の優先順位は CLI オプション、環境変数、自動検出の順です。

| 設定 | 環境変数 | 自動時の動作 |
|---|---|---|
| `--model <dir>` | `M5GEMMA4_MODEL_DIR` | 標準のモデルディレクトリを検索 |
| `--mtp <file>` | `M5GEMMA4_MTP_PATH` | モデルまたは実行ファイルの近くから `model-mtp.safetensors` を検索 |
| `--shader <file>` | `M5GEMMA4_SHADER_PATH` | 同梱の Metal ソースを使用 |

`make` は `m5gemma4` 実行ファイルをビルドし、`make clean` は実行ファイルと中間オブジェクトを削除します。

`make check-deps` はリンクライブラリを表示し、`make test` は組み込みのトークン ID 正確性比較を実行します。

## 実行例

### テキスト

```sh
./m5gemma4 --prompt "投機デコードを2文で説明してください。" --max-tokens 128
./m5gemma4 --no-mtp --prompt "一語で答えてください：準備できましたか？"
./m5gemma4 --think --prompt "手順を考えてから答えてください：17 × 19"
```

### 画像と音声の添付

添付ファイルはコマンドラインで指定した順に処理します。`--image` と `--audio` は複数回指定できます。音声は入力のみです。

```sh
./m5gemma4 --image photo.png --prompt "見える形と文字を説明してください。"
./m5gemma4 --image first.png --image second.jpg --prompt "2枚を比較してください。"
./m5gemma4 --audio question.wav --max-tokens 64
./m5gemma4 --image slide.heic --audio question.m4a --prompt "スライドを参照して音声の質問に答えてください。"
```

画像と音声のデコードには ImageIO と AVFoundation を使います。これらの macOS フレームワークは PNG、JPEG、HEIC、TIFF、WebP、WAV、M4A、MP3、CAF、AAC などを扱います。モデル入力の上限には、添付トークン、プロンプトトークン、指定した生成長を含めます。`--max-seq` の既定値は 4096 で、モデル設定の上限内で使います。

### プロファイルと正確性の確認

```sh
./m5gemma4 --bench
./m5gemma4 --profile --profile-pos 2048
./m5gemma4 --profile-prefill 781
./m5gemma4 --metrics --prompt "短い挨拶を返してください。"

# 短い診断セットと全計測セット
python3 scripts/run_benchmarks.py --quick --json bench_results/quick.json --markdown bench_results/quick.md
python3 scripts/run_benchmarks.py --full --json bench_results/full.json --markdown bench_results/full.md
```

`--bench` は内蔵のテキストプロンプト 3 件で通常デコードと投機デコードを実行し、生成トークン ID を比較します。不一致があれば失敗ステータスを返します。`--metrics` は計測値と生成トークン ID を JSON で出力します。プロファイル出力には計測処理が含まれ、診断値として扱います。

ベンチマーク runner の `--quick` は短い診断セットを実行し、`--full` は全計測セットを実行します。どちらの例も JSON と Markdown のレポートを保存します。

## コマンドラインオプション

| オプション | 用途 |
|---|---|
| `--version`、`-h`、`--help` | バージョンまたは使い方を表示 |
| `--model <dir>` | モデルディレクトリ。`M5GEMMA4_MODEL_DIR` を上書き |
| `--mtp <file>` | Native MTP ドラフト重み。`M5GEMMA4_MTP_PATH` を上書き |
| `--shader <file>` | Metal シェーダーソース。`M5GEMMA4_SHADER_PATH` を上書き |
| `--prompt <text>` | ユーザープロンプト |
| `--image <file>` | 画像を添付。複数指定可 |
| `--audio <file>` | 音声を添付。複数指定可 |
| `--max-tokens <n>` | 生成トークンの上限（既定 128） |
| `--max-seq <n>` | シーケンス長の上限（既定 4096） |
| `--temp <f>` | サンプリング温度。既定値 0 は Greedy デコード |
| `--top-p <f>` | Top-p サンプリング閾値（既定 0.95） |
| `--think` | Gemma 4 の thinking mode を有効化 |
| `--no-mtp` | 投機デコードを無効化 |
| `--no-ngram` | プロンプト／コンテキスト N-gram Lookup による投機を無効化 |
| `--no-tree` | 線形 MTP ドラフトを使う（既定） |
| `--draft-k <n>` | MTP ドラフト数、1〜7。`0` は適応型 3〜7（既定） |
| `--mtp-q4` | すべての MTP 層を 4-bit で量子化 |
| `--bench` | 通常生成と投機生成のトークン ID を比較 |
| `--profile` | カーネルごとの GPU 時間を表示 |
| `--profile-pos <n>` | `--profile` 用の合成 KV 位置（既定 64） |
| `--profile-prefill <n>` | n トークンの合成入力で Prefill GPU ステージを計測 |
| `--roofline` | モデルをロードする前に GPU DRAM copy と NAX 行列 throughput を計測 |
| `--metrics` | 計測値と生成トークン ID を JSON で出力 |

## アーキテクチャ

- **Decode QMV:** group size 64 の 4/6/8-bit packed weights を coalesced `uint4` ロードとハードウェア bit 抽出で処理します。`T=1` 経路では活性化を device memory から直接読みます。
- **投機検証:** barrier を使わない threadgroup 内 Split-K SGMM で複数の候補トークンを並列検証します。4 層 MTP drafter は backbone の第 46 層 Sliding KV と第 47 層 Full Attention KV を共有し、ドラフトと検証を 1 本の command buffer で実行します。MTP drafter は最大 7 トークンを提案します。Prompt/context N-gram Lookup は確定済みコンテキストにあるテキストを候補として提案します。直前の Lookup 候補がすべて一致した場合に限り、wide lookup は最大 15 トークンを検証できます。Lookup 候補も backbone の検証を通ります。
- **Prefill:** 長い入力には Direct-A `128×64` タイルとダブルバッファ化した B タイルを使います。v9 の Prefill Attention は `T ≥ 64` で NAX `32×64` FlashAttention タイルを使い、online softmax と causal、sliding-window、同じ画像内の双方向マスクに対応します。
- **マルチモーダル入力:** 画像と音声の添付をモデル埋め込みへ射影する統合経路です。1 つの添付内の画像トークン同士は Sliding Attention 層で双方向に参照できます。音声、テキスト、区切りトークン、Full Attention 層は Causal Attention を使います。画像／音声テンソルは 64-byte 境界に整列してロードし、`MTLResidencySet` に登録します。
- **実行環境:** C++20、Objective-C++、macOS 標準フレームワークで動作します。ビルド時と推論時に外部 ML フレームワークは不要です。

```mermaid
flowchart LR
  A[プロンプトと添付] --> B[統合入力処理]
  B --> C[Prefill と KV cache]
  C --> D{次のトークン候補}
  D -->|MTP 最大 7| E[4 層 drafter\n第 46・47 層 KV を共有]
  D -->|コンテキスト照合| F[N-gram Lookup\nwide 経路は最大 15]
  E --> G[48 層 backbone で検証]
  F --> G
  G --> H[一致したトークンを採択]
  H --> D
  I[画像／音声テンソル] --> J[64-byte 整列並列ローダー]
  J --> K[MTLResidencySet]
  K --> B
```

SGMM 検証 kernel は simdgroup ごとに独立した K 分割を割り当てます。各グループがレジスタに部分結果を積算するため、K loop 内では threadgroup barrier を使いません。NAX prefill 行列経路は activation tile を device memory から直接読み、weight tile を double buffer で切り替えます。Attention 経路は NAX `32×64` tile に online softmax を適用します。

```text
Split-K SGMM:  simdgroup 0 ── K 分割 0 ─┐
               simdgroup 1 ── K 分割 1 ─┼─> 部分結果を集約 -> 出力行
               simdgroup 2 ── K 分割 2 ─┤
               simdgroup 3 ── K 分割 3 ─┘
               (K loop 内 barrier なし)

Prefill NAX:   device activation A ───────────┐
               packed weight B tile [0] ── NAX matmul ──> 出力
               packed weight B tile [1] <── double-buffered K loop
               Direct-A: 128×64 tokens, Attention: 32×64 tiles
```

## 検証と計測方法

Greedy の正確性確認では、EOS が出力された場合の EOS を含めて生成 token ID 列全体を比較します。`--bench` はテキストプロンプト 3 件で通常デコードと投機デコードを照合します。マルチモーダル検証では同じ prompt と添付を使い、MTP 有効／無効の両方を実行します。性能値は各表に明記した計測範囲に基づきます。Prefill throughput は host 同期 Prefill の入力 token 数 ÷ 時間です。Decode throughput は Prefill を除く生成 token 数 ÷ Decode 時間です。GPU stage 合計と host wall time はそれぞれ別の計測範囲です。Roofline と Prefill stage は GPU timestamp で計測します。Decode profile は GPU の submit と完了を含む host 同期 elapsed time で計測します。

最終 QA では clean build を実行し、warning と error は 0 件でした。`make check-deps` は macOS 標準 framework と library を 11 件表示しました。`make test` は組み込み 3 ケースすべて PASS、quick runner は 11/11 PASS でした。最終 full report は 121 行の raw sample 363 件で、各行 3 process 実行、Prefill recovery は 0 件でした。

無効な初回 Prefill 結果を注入した QA では、その結果を破棄して同じ経路で再実行しました。復旧した出力は baseline と token ID 24 件すべて一致しました。無効結果が 2 回続いた場合は生成テキストを stream する前に終了します。PAD のみが出る初回 Prefill は 2 件で観測しましたが、連続 36 回の stress launch では再現しませんでした。数値または driver の原因は未確定です。

## v9 GPU ベンチマーク

次の計測は MacBook Pro `Mac17,9`、Apple M5 Pro、macOS 27.0.1 (26A434)、Xcode 27.2 (27B52) で行いました。`n=3` の各 sample は別々の engine process です。sample を直列に実行し、その中央値を表に示します。Filesystem と Metal cache の状態は macOS に任せました。Roofline と Prefill stage は GPU timestamp で計測しました。Decode profile は GPU の submit と完了を含む host 同期 elapsed time です。Peak RSS と process 起動時間は kernel 計測と別に示します。

| 計測結果 | 中央値 | 範囲 |
|---|---:|---|
| DRAM streaming copy | **251.45 GB/s** | 1 GiB 読み書き GPU copy microbenchmark |
| NAX FP16 行列 throughput | **29.43 TFLOPS** | 4096×4096 FP16 GEMM、GPU timestamp |
| 合成 Prefill T=4096 | **815.69 tok/s** | host 同期 Prefill 5,021.53 ms |
| T=1 packed-weight aggregate | **274.52 GB/s** | 5 decode groups の packed weight/scale/bias bytes 合計 ÷ kernel time 合計 |

T=1 packed-weight rate は別々の kernel をまとめた派生値です。byte 数に activation と KV traffic は含みません。Standalone copy は別の streaming workload を測定します。

ローカル JSON と Markdown 出力を指定して再計測できます。

```sh
python3 scripts/run_benchmarks.py --full --groups roofline,prefill,decode,verification,position --json bench_results/gpu.json --markdown bench_results/gpu.md
```

生成される `bench_results` ファイルはローカル計測データです。以下の値は検証済み 3 sample の中央値から転記しています。

### 1. Roofline microbenchmark

`--roofline` はモデルをロードする前に GPU throughput を計測します。各 runner process は source と destination が各 512 MiB の streaming copy buffer を測り、続けて 64×64 NAX tile を使う 4096×4096 dense GEMM を計測します。engine は 2 回 warmup し、各処理を GPU timestamp で 7 回計測します。表は engine process 3 回の測定値の中央値です。

| 計測 | 中央値 | 相対値 |
|---|---:|---:|
| DRAM copy | 251.45 GB/s | dispatch あたり 1 GiB 転送 |
| NAX FP16 | 29.43 TFLOPS | 実測 BF16 値の 101.8% |
| NAX BF16 | 28.92 TFLOPS | FP16/BF16 比の比較値 |
| NAX INT8 | 52.91 TOPS | integer matrix microbenchmark |

FP16/BF16 の比率は、この harness で計測した 2 種類の dense GEMM throughput の比較です。

### 2. 合成 Prefill

Wall time は合成 Prefill の host 同期時間です。throughput は入力 token 数 ÷ wall time です。Stage 時間と割合は 48 層 backbone の GPU timestamp です。Matmul TFLOPS は `2 × 10.90e9 × T / matmul_seconds` で求めます。最終列はアプリの Matmul rate を独立した NAX FP16 microbenchmark 29.43 TFLOPS と比較します。この比率は異なる workload 間の比較値です。

| 入力 | n | Wall ms | tok/s | Matmul ms | Attention ms | Other ms | GPU に占める Attention | Matmul TFLOPS | FP16 microbench 比 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T=32 | 3 | 95.77 | 334.13 | 85.19 | 1.52 | 3.20 | 1.69% | 8.19 | 27.8% |
| T=64 | 3 | 106.19 | 602.72 | 91.46 | 1.51 | 6.03 | 1.56% | 15.26 | 51.8% |
| T=128 | 3 | 173.73 | 736.76 | 155.79 | 3.37 | 8.80 | 2.00% | 17.91 | 60.9% |
| T=256 | 3 | 283.65 | 902.51 | 250.80 | 11.34 | 15.02 | 4.10% | 22.25 | 75.6% |
| T=273 | 3 | 394.74 | 691.60 | 360.92 | 12.43 | 15.47 | 3.22% | 16.49 | 56.0% |
| T=512 | 3 | 533.07 | 960.47 | 463.92 | 32.62 | 30.25 | 6.19% | 24.06 | 81.7% |
| T=546 | 3 | 657.29 | 830.68 | 582.48 | 36.90 | 31.91 | 5.67% | 20.43 | 69.4% |
| T=781 | 3 | 929.06 | 840.64 | 810.37 | 67.06 | 46.37 | 7.27% | 21.01 | 71.4% |
| T=1024 | 3 | 1,106.44 | 925.49 | 925.78 | 107.88 | 65.45 | 9.80% | 24.11 | 81.9% |
| T=1536 | 3 | 1,691.87 | 907.87 | 1,378.28 | 209.21 | 98.32 | 12.41% | 24.29 | 82.5% |
| T=2048 | 3 | 2,344.43 | 873.56 | 1,887.10 | 317.38 | 133.71 | 13.57% | 23.66 | 80.4% |
| T=3072 | 3 | 3,626.12 | 847.19 | 2,833.86 | 586.38 | 199.66 | 16.20% | 23.63 | 80.3% |
| T=4096 | 3 | 5,021.53 | 815.69 | 3,842.34 | 900.17 | 272.91 | 17.95% | 23.24 | 79.0% |

### 3. Decode profiler と verification 幅

以下は KV position 64 の合成 profile における kernel stage の中央値です。Packed-weight GB/s は、その stage に割り当てた packed weight、scale、bias payload を GPU time で割った値です。Activation と KV byte 数は含みません。48 層のその他時間は各 sample で backbone 合計から表示された 4 つの projection stage を引き、その後中央値を求めました。

| Stage | 中央値 ms | Packed-weight GB/s |
|---|---:|---:|
| 48 層 QKV projection、T=1 | 4.60 | 271.30 |
| 48 層 O projection、T=1 | 2.78 | 260.26 |
| 48 層 Fused Gate+Up+GeGLU、T=1 | 16.42 | 281.98 |
| 48 層 Down projection、T=1 | 8.36 | 276.92 |
| 48 層 backbone、T=1、LM Head を除く | 33.99 | 262.33 |
| 48 層 backbone のその他処理、派生値 | 1.49 | — |
| LM Head、262K vocabulary、T=1 | 2.95 | 277.25 |
| Phase B、K× MTP draft、4 層 + 4-bit head | 5.67 | — |
| └─ Phase B 内の K× `mtp_lm_head_q4` | 2.74 | — |
| Phase C、QKV Split-K SGMM | 5.36 | 232.83 |
| Phase C、O Split-K SGMM | 3.38 | 214.06 |
| Phase C、Fused Split-K GeGLU | 18.62 | 248.66 |
| Phase C、Down Split-K SGMM | 10.64 | 217.58 |
| Phase C、48 層 backbone 合計 | 40.15 | 222.08 |
| Phase D、batched Split-K SGMM LM Head | 3.53 | 231.70 |

T=1 の 5 group（QKV、O、Fused Gate+Up+GeGLU、Down、LM Head）を合わせた per-process packed payload rate の中央値は **274.52 GB/s** です。単独 copy 計測は **251.45 GB/s** です。両計測は cache 状態と計測範囲が異なります。Single-step backbone の packed-payload rate は **262.33 GB/s** で、Apple 公表の unified-memory bandwidth 307 GB/s の 85.45%、read+write copy 結果の 104.33% に相当します。これらの比率は異なるアクセスパターンを比較しています。Packed payload 値には activation と KV traffic は含まれません。

### 4. Context 長の影響

Phase B (draft)、Phase C (48 層 verification)、Phase D (batched LM Head) は GPU profile の時間です。合計時間は sample ごとに足してから中央値を求めました。Upper-bound 列は verification batch 幅を合計時間で割った値です。これは合成 profile 上の上限値で、実測生成 throughput ではありません。`C+D` は Lookup が候補 batch 全体を用意すると仮定し、MTP draft 時間を除いた値です。

| Draft K | Verify T | T=1 Backbone + LM ms | B ms | C ms | D ms | B+C+D ms | B+C+D upper tok/s | C+D ms | C+D upper tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 36.93 | 1.30 | 39.61 | 3.43 | 44.31 | 45.14 | 43.04 | 46.47 |
| 3 | 4 | 37.41 | 3.49 | 40.20 | 3.50 | 47.44 | 84.32 | 43.70 | 91.53 |
| 5 | 6 | 37.84 | 5.88 | 40.00 | 3.49 | 49.37 | 121.53 | 43.49 | 137.96 |
| 7 | 8 | 36.89 | 8.24 | 40.27 | 3.47 | 51.82 | 154.38 | 43.84 | 182.48 |
| 11 | 12 | 38.10 | 12.50 | 60.45 | 5.18 | 77.99 | 153.87 | 65.63 | 182.84 |
| 15 | 16 | 37.35 | 16.83 | 63.05 | 5.44 | 85.32 | 187.53 | 68.49 | 233.61 |

Production MTP は最大 7 token を draft します。K=11 と K=15 は benchmark 専用の wide verification profile です。CLI の `--draft-k` は最大 7 までです。Wide N-gram Lookup は直前の Lookup 候補が完全一致した後に限り最大 15 候補を供給できます。

| 合成 KV position | Verify T | T=1 Backbone + LM ms | B+C+D ms | B+C+D upper tok/s | C+D ms | C+D upper tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 6 | 36.83 | 49.65 | 120.85 | 43.70 | 137.30 |
| 512 | 6 | 41.39 | 56.04 | 107.07 | 48.54 | 123.61 |
| 1024 | 6 | 45.05 | 64.03 | 93.71 | 54.71 | 109.67 |
| 2048 | 6 | 47.43 | 68.26 | 87.90 | 57.65 | 104.08 |
| 3072 | 6 | 49.35 | 74.09 | 80.98 | 62.13 | 96.57 |

これらの position 行では B+C+D を各 sample 内で合計してから中央値を求めました。T=1 Backbone+LM も各 sample の backbone と LM Head の合計から中央値を算出しています。各行は別々の process 3 回で計測しました。Position は合成 KV 長です。

### 5. テキスト生成

Runner は Greedy workload 8 種を 5 条件で実行します。`no-mtp` は参照出力です。4 つの投機条件では別々の 3 実行それぞれを対応する `no-mtp` 出力と比較し、EOS が出力された場合は EOS も照合しました。`3/3` は 3 比較すべてで ID が一致したことを示します。Sampling は temperature 0.7、top-p 0.95、engine 固定 RNG seed で実行しました。Greedy 比較欄は N/A です。Sampling 中は MTP と Lookup は動作しません。

`Prefill ms` と `Prefill tok/s` は host 同期入力処理の範囲です。`Decode tok/s` は Prefill 後の生成を計測します。`Tokens/step` は採択した生成幅の平均です。`Draft match %` は候補採択率です。`Lookup/Wide` は通常と wide N-gram Lookup の step 数です。

| Workload | 条件 | n | Prompt tokens | Prefill ms | Prefill tok/s | Decode tok/s | Tokens/step | Draft match % | Lookup/Wide | Exact IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 日本語技術解説 | no-mtp | 3 | 41 | 95.21 | 430.63 | 25.70 | 1.00 | — | 0 / 0 | Reference |
| 日本語技術解説 | no-ngram | 3 | 41 | 96.08 | 426.72 | 47.35 | 2.78 | 40.80 | 0 / 0 | 3/3 |
| 日本語技術解説 | default | 3 | 41 | 95.23 | 430.55 | 48.74 | 2.78 | 40.80 | 0 / 0 | 3/3 |
| 日本語技術解説 | mtp-q4 | 3 | 41 | 96.31 | 425.70 | 45.82 | 2.61 | 37.98 | 0 / 0 | 3/3 |
| 日本語技術解説 | k7 | 3 | 41 | 97.24 | 421.62 | 51.25 | 3.12 | 31.87 | 0 / 0 | 3/3 |
| C++20 | no-mtp | 3 | 43 | 95.56 | 450.00 | 25.37 | 1.00 | — | 0 / 0 | Reference |
| C++20 | no-ngram | 3 | 43 | 95.33 | 451.06 | 58.15 | 3.46 | 50.45 | 0 / 0 | 3/3 |
| C++20 | default | 3 | 43 | 95.47 | 450.40 | 58.92 | 3.46 | 50.45 | 0 / 0 | 3/3 |
| C++20 | mtp-q4 | 3 | 43 | 95.15 | 451.90 | 59.83 | 3.46 | 50.45 | 0 / 0 | 3/3 |
| C++20 | k7 | 3 | 43 | 95.14 | 451.99 | 61.81 | 3.70 | 38.93 | 0 / 0 | 3/3 |
| 日本語長文要約 | no-mtp | 3 | 781 | 961.63 | 812.16 | 21.78 | 1.00 | — | 0 / 0 | Reference |
| 日本語長文要約 | no-ngram | 3 | 781 | 987.50 | 790.89 | 66.45 | 5.14 | 70.73 | 0 / 0 | 3/3 |
| 日本語長文要約 | default | 3 | 781 | 952.32 | 820.10 | 70.41 | 5.14 | 70.73 | 1 / 0 | 3/3 |
| 日本語長文要約 | mtp-q4 | 3 | 781 | 938.56 | 832.12 | 71.39 | 5.14 | 70.73 | 1 / 0 | 3/3 |
| 日本語長文要約 | k7 | 3 | 781 | 931.68 | 838.27 | 68.78 | 5.14 | 59.18 | 1 / 0 | 3/3 |
| 英語技術解説 | no-mtp | 3 | 41 | 95.97 | 427.21 | 25.34 | 1.00 | — | 0 / 0 | Reference |
| 英語技術解説 | no-ngram | 3 | 41 | 95.74 | 428.26 | 50.66 | 3.06 | 46.21 | 0 / 0 | 3/3 |
| 英語技術解説 | default | 3 | 41 | 94.41 | 434.25 | 51.78 | 3.06 | 46.21 | 0 / 0 | 3/3 |
| 英語技術解説 | mtp-q4 | 3 | 41 | 95.64 | 428.67 | 52.82 | 3.11 | 46.71 | 0 / 0 | 3/3 |
| 英語技術解説 | k7 | 3 | 41 | 95.88 | 427.63 | 53.78 | 3.33 | 33.90 | 0 / 0 | 3/3 |
| Python algorithms | no-mtp | 3 | 29 | 92.77 | 312.61 | 25.21 | 1.00 | — | 0 / 0 | Reference |
| Python algorithms | no-ngram | 3 | 29 | 91.98 | 315.30 | 59.93 | 3.62 | 53.33 | 0 / 0 | 3/3 |
| Python algorithms | default | 3 | 29 | 92.54 | 313.37 | 61.39 | 3.62 | 53.33 | 0 / 0 | 3/3 |
| Python algorithms | mtp-q4 | 3 | 29 | 92.17 | 314.64 | 65.08 | 3.83 | 54.04 | 0 / 0 | 3/3 |
| Python algorithms | k7 | 3 | 29 | 91.87 | 315.65 | 64.16 | 3.98 | 42.57 | 0 / 0 | 3/3 |
| RingBuffer コード編集 | no-mtp | 3 | 265 | 394.63 | 671.51 | 24.10 | 1.00 | — | 0 / 0 | Reference |
| RingBuffer コード編集 | no-ngram | 3 | 265 | 393.69 | 673.12 | 116.81 | 7.65 | 96.11 | 0 / 0 | 3/3 |
| RingBuffer コード編集 | default | 3 | 265 | 389.84 | 679.76 | 115.77 | 8.29 | 77.43 | 12 / 8 | 3/3 |
| RingBuffer コード編集 | mtp-q4 | 3 | 265 | 390.34 | 678.89 | 119.34 | 8.29 | 77.43 | 12 / 8 | 3/3 |
| RingBuffer コード編集 | k7 | 3 | 265 | 395.55 | 669.95 | 127.25 | 8.65 | 81.48 | 12 / 7 | 3/3 |
| JSON 抽出 | no-mtp | 3 | 106 | 160.30 | 661.27 | 25.18 | 1.00 | — | 0 / 0 | Reference |
| JSON 抽出 | no-ngram | 3 | 106 | 160.95 | 658.60 | 131.35 | 7.89 | 100.00 | 0 / 0 | 3/3 |
| JSON 抽出 | default | 3 | 106 | 161.82 | 655.04 | 130.68 | 7.47 | 93.89 | 1 / 0 | 3/3 |
| JSON 抽出 | mtp-q4 | 3 | 106 | 161.01 | 658.32 | 130.11 | 7.47 | 93.89 | 1 / 0 | 3/3 |
| JSON 抽出 | k7 | 3 | 106 | 160.26 | 661.44 | 130.87 | 7.47 | 92.48 | 2 / 0 | 3/3 |
| 日本語技術解説、thinking | no-mtp | 3 | 43 | 95.91 | 448.32 | 25.77 | 1.00 | — | 0 / 0 | Reference |
| 日本語技術解説、thinking | no-ngram | 3 | 43 | 95.26 | 451.42 | 59.95 | 3.53 | 51.41 | 0 / 0 | 3/3 |
| 日本語技術解説、thinking | default | 3 | 43 | 96.01 | 447.87 | 62.48 | 3.53 | 51.41 | 0 / 0 | 3/3 |
| 日本語技術解説、thinking | mtp-q4 | 3 | 43 | 95.82 | 448.75 | 66.09 | 3.63 | 52.57 | 0 / 0 | 3/3 |
| 日本語技術解説、thinking | k7 | 3 | 43 | 96.02 | 447.83 | 65.92 | 3.85 | 41.23 | 0 / 0 | 3/3 |
| 英語技術解説、sampling | no-mtp | 3 | 41 | 95.34 | 430.06 | 25.12 | 1.00 | — | 0 / 0 | N/A |
| 英語技術解説、sampling | no-ngram | 3 | 41 | 97.99 | 418.42 | 25.16 | 1.00 | — | 0 / 0 | N/A |
| 英語技術解説、sampling | default | 3 | 41 | 94.76 | 432.67 | 25.17 | 1.00 | — | 0 / 0 | N/A |
| 英語技術解説、sampling | mtp-q4 | 3 | 41 | 95.41 | 429.71 | 25.08 | 1.00 | — | 0 / 0 | N/A |
| 英語技術解説、sampling | k7 | 3 | 41 | 98.03 | 418.25 | 25.07 | 1.00 | — | 0 / 0 | N/A |

8 つの Greedy workload は日本語技術解説、C++20、日本語長文要約、英語技術解説、Python algorithms、RingBuffer コード編集、JSON 抽出、日本語 technical thinking です。固定 seed の英語 sampling 行は同じプロンプトで stochastic decoding を行います。96 件の Greedy text 比較と 45 件の Greedy media 比較は、すべて token ID 列が一致しました。Sampling 行の Greedy exact-ID gate は N/A です。英語 Q4 Decode の中央値は 52.82 tok/s で、各測定値は 61.99、52.82、49.80 tok/s でした。3 回すべてを掲載し、GPU 温度は記録していません。RingBuffer の default は no-MTP baseline 24.10 tok/s に対し 115.77 tok/s でした。no-ngram linear variant は 116.81 tok/s でした。Default Lookup は 12 step を担当し、そのうち 8 step が wide でした。この workload では wide 経路で ID が一致し、平均採択 token 数は増えました。

### 6. マルチモーダル生成

この計測表は画像、音声、複合入力の fixture 15 件で構成しています。各 fixture で no-MTP を 3 回、default-MTP を 3 回実行しました。Exact IDs は EOS を含め、対応する baseline/MTP 出力を比較しています。Semantic は各出力を fixture の期待回答と照合した結果です。`CPU ms/item` は各添付の host 前処理時間です。`GPU ms/item` は host からの投入と完了待ちを含む同期射影時間です。`Media setup ms` は buffer 準備時間です。Prefill は host 同期、Decode tok/s は Prefill 後の生成を計測します。

| Case | 条件 | n | 添付 | Soft tokens | CPU ms/item | GPU ms/item | Media setup ms | Prefill ms | Decode tok/s | Exact IDs | Semantic |
|---|---|---:|---|---|---|---|---:|---:|---:|---|---|
| 正方形画像 | no-mtp | 3 | 384×384 | 256 | 8.67 | 10.38 | 0.48 | 385.84 | 17.31 | Reference | 3/3 |
| 正方形画像 | default | 3 | 384×384 | 256 | 8.45 | 10.29 | 0.48 | 390.74 | 38.99 | 3/3 | 3/3 |
| 横長画像 | no-mtp | 3 | 1920×1080 | 264 | 23.02 | 11.31 | 0.47 | 387.06 | 17.22 | Reference | 3/3 |
| 横長画像 | default | 3 | 1920×1080 | 264 | 23.09 | 11.10 | 0.49 | 391.98 | 37.68 | 3/3 | 3/3 |
| 縦長画像 | no-mtp | 3 | 1080×1920 | 264 | 22.35 | 10.23 | 0.48 | 388.46 | 17.21 | Reference | 0/3 |
| 縦長画像 | default | 3 | 1080×1920 | 264 | 22.59 | 10.43 | 0.51 | 386.70 | 19.75 | 3/3 | 0/3 |
| 4K 画像 | no-mtp | 3 | 3840×2160 | 264 | 68.97 | 11.79 | 0.49 | 388.30 | 17.20 | Reference | 3/3 |
| 4K 画像 | default | 3 | 3840×2160 | 264 | 68.26 | 11.45 | 0.50 | 388.12 | 38.34 | 3/3 | 3/3 |
| 正方形画像 1 枚 | no-mtp | 3 | 384×384 | 256 | 8.73 | 10.56 | 0.48 | 385.66 | 17.02 | Reference | 3/3 |
| 正方形画像 1 枚 | default | 3 | 384×384 | 256 | 8.58 | 10.34 | 0.49 | 393.20 | 37.76 | 3/3 | 3/3 |
| 画像 2 枚 | no-mtp | 3 | 384×384 ×2 | 256 ×2 | 8.71 / 4.29 | 9.95 / 4.59 | 0.63 | 634.83 | 16.32 | Reference | 3/3 |
| 画像 2 枚 | default | 3 | 384×384 ×2 | 256 ×2 | 8.74 / 4.34 | 10.40 / 4.62 | 0.63 | 636.17 | 34.39 | 3/3 | 3/3 |
| 画像 4 枚 | no-mtp | 3 | 384×384 ×4 | 256 ×4 | 8.70 / 4.29 / 4.25 / 4.37 | 10.27 / 4.48 / 4.58 / 3.94 | 0.94 | 1,189.99 | 14.38 | Reference | 3/3 |
| 画像 4 枚 | default | 3 | 384×384 ×4 | 256 ×4 | 8.51 / 4.31 / 4.23 / 4.27 | 10.69 / 4.34 / 3.56 / 3.15 | 0.96 | 1,201.19 | 30.95 | 3/3 | 3/3 |
| 画像 8 枚 | no-mtp | 3 | 384×384 ×8 | 256 ×8 | 8.65 / 4.29 / 4.23 / 4.29 / 4.27 / 4.37 / 4.27 / 4.32 | 10.44 / 4.14 / 3.87 / 3.84 / 2.82 / 2.72 / 2.21 / 2.21 | 1.58 | 2,363.54 | 14.05 | Reference | 3/3 |
| 画像 8 枚 | default | 3 | 384×384 ×8 | 256 ×8 | 8.55 / 4.32 / 4.31 / 4.34 / 4.31 / 4.38 / 4.29 / 4.34 | 10.30 / 4.45 / 3.18 / 3.06 / 2.96 / 2.40 / 3.28 / 2.24 | 1.63 | 2,342.16 | 28.24 | 3/3 | 3/3 |
| 英語音声、短 | no-mtp | 3 | Samantha、4.83 s | 121 | 5.33 | 2.42 | 0.12 | 261.49 | 13.33 | Reference | 3/3 |
| 英語音声、短 | default | 3 | Samantha、4.83 s | 121 | 4.92 | 2.51 | 0.12 | 260.82 | 20.14 | 3/3 | 3/3 |
| 英語音声、3.39 s | no-mtp | 3 | Samantha、3.39 s | 85 | 5.23 | 2.18 | 0.10 | 160.68 | 22.77 | Reference | 3/3 |
| 英語音声、3.39 s | default | 3 | Samantha、3.39 s | 85 | 4.69 | 2.25 | 0.10 | 160.79 | 59.37 | 3/3 | 3/3 |
| 英語音声、中 | no-mtp | 3 | Samantha、9.71 s | 243 | 5.56 | 2.51 | 0.16 | 384.99 | 13.02 | Reference | 3/3 |
| 英語音声、中 | default | 3 | Samantha、9.71 s | 243 | 5.45 | 2.64 | 0.15 | 384.19 | 19.05 | 3/3 | 3/3 |
| 英語音声、長 | no-mtp | 3 | Samantha、25.67 s | 642 | 6.99 | 2.94 | 0.27 | 788.19 | 11.60 | Reference | 3/3 |
| 英語音声、長 | default | 3 | Samantha、25.67 s | 642 | 6.91 | 3.41 | 0.27 | 764.39 | 16.58 | 3/3 | 3/3 |
| 日本語音声 | no-mtp | 3 | Kyoko、4.26 s | 107 | 5.16 | 2.37 | 0.12 | 260.05 | 0.00 | Reference | 3/3 |
| 日本語音声 | default | 3 | Kyoko、4.26 s | 107 | 5.31 | 2.43 | 0.10 | 260.11 | 0.00 | 3/3 | 3/3 |
| 正方形画像 + 英語音声 | no-mtp | 3 | 384×384 + Samantha、4.83 s | 256 + 121 | 8.54 / 2.03 | 10.29 / 0.89 | 0.50 | 511.02 | 20.63 | Reference | 3/3 |
| 正方形画像 + 英語音声 | default | 3 | 384×384 + Samantha、4.83 s | 256 + 121 | 8.50 / 2.02 | 10.66 / 0.80 | 0.52 | 498.90 | 53.88 | 3/3 | 3/3 |
| 画像 2 枚 + 日本語音声 | no-mtp | 3 | 384×384 ×2 + Kyoko、4.26 s | 256 ×2 + 107 | 8.63 / 4.42 / 2.15 | 10.38 / 4.40 / 0.83 | 0.67 | 771.47 | 20.80 | Reference | 3/3 |
| 画像 2 枚 + 日本語音声 | default | 3 | 384×384 ×2 + Kyoko、4.26 s | 256 ×2 + 107 | 8.50 / 4.27 / 2.08 | 10.34 / 7.66 / 0.86 | 0.69 | 775.17 | 40.40 | 3/3 | 3/3 |

3.39 秒の Samantha 音声では、両モードが「The answer is 37.」を返しました。日本語音声 fixture は Prefill のみで 1 トークン回答（`東京`）が完結して終了したため、Prefill 後の Decode トークン数が 0 となり `Decode tok/s` は `0.00` と記録されています。45 件の Greedy media 比較はすべて token 単位で一致しました。音声と複合入力の semantic check は全件 PASS でした。縦長画像 fixture には `ORBIT7` が写っています。no-MTP と MTP のどちらも両モードの 3 回すべてで `ORBIT?` を返しました。Exact IDs は一致し、semantic check は合計 6/6 出力で失敗しました。MTP parity と画像読取品質を分けて確認できます。

2 枚の画像と日本語音声を使った探索的な no-MTP 実行で、padding の出力が 1 回ありました。続く独立した baseline/MTP の 3 ペアでは期待回答を返しました。公式 matrix の同じ case でも exact-ID 3/3、semantic 3/3 でした。単発出力の原因は確認できていません。

### 7. 起動時間とピークメモリ

`Engine load` は engine と backbone のロード区間です。Tokenizer と MTP のロード時間を除きます。`Combined startup` は runner が engine load、tokenizer load、MTP load を足した値です。Weight 時間は別列に示します。Media の各行では画像／音声用モデル重み 80.42 MiB をロードします。Peak RSS は macOS `time -l` の値です。First observed 行の filesystem と Metal cache の状態は制御していません。Process-primed 行は同じオプションで直前に行った未記録の起動に続けて実行しました。制御した cold-cache 計測はありません。

| 構成 | Cache state | Mode | n | Combined startup ms | Engine load ms | Weight ms | Metal ms | Tokenizer ms | MTP ms | Media weights MiB | KV MiB | Peak RSS GiB | Process wall s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| max-seq 4096 | First observed | no-mtp | 3 | 963.13 | 832.91 | 622.46 | 4.34 | 130.22 | 0.00 | 0.00 | 1,344.00 | 13.57 | 1.17 |
| max-seq 4096 | First observed | default | 3 | 998.81 | 814.80 | 627.71 | 4.35 | 128.83 | 57.93 | 0.00 | 1,344.00 | 13.57 | 1.19 |
| max-seq 4096 | First observed | mtp-q4 | 3 | 1,015.67 | 814.88 | 623.20 | 4.37 | 143.19 | 57.59 | 0.00 | 1,344.00 | 13.57 | 1.22 |
| max-seq 2048 | First observed | default | 3 | 1,028.87 | 809.73 | 632.40 | 4.38 | 161.11 | 58.03 | 0.00 | 672.00 | 13.57 | 1.20 |
| max-seq 2048 | First observed | no-mtp | 3 | 967.03 | 811.85 | 623.93 | 4.29 | 135.41 | 0.00 | 0.00 | 672.00 | 13.57 | 1.16 |
| max-seq 2048 | First observed | mtp-q4 | 3 | 1,003.24 | 821.86 | 624.89 | 4.35 | 135.08 | 57.22 | 0.00 | 672.00 | 13.57 | 1.18 |
| max-seq 2048 + media | First observed | no-mtp | 3 | 959.52 | 824.13 | 634.39 | 4.56 | 135.39 | 0.00 | 80.42 | 672.00 | 13.72 | 1.57 |
| max-seq 2048 + media | First observed | default | 3 | 1,019.88 | 829.88 | 632.52 | 4.55 | 142.14 | 57.80 | 80.42 | 672.00 | 13.72 | 1.65 |
| max-seq 4096 + media | First observed | no-mtp | 3 | 977.19 | 854.30 | 632.50 | 4.54 | 150.51 | 0.00 | 80.42 | 1,344.00 | 13.72 | 1.62 |
| max-seq 4096 + media | First observed | default | 3 | 1,042.84 | 849.40 | 635.20 | 4.59 | 127.98 | 58.35 | 80.42 | 1,344.00 | 13.72 | 1.67 |
| max-seq 4096 | Process-primed | no-mtp | 3 | 964.82 | 819.33 | 622.51 | 4.38 | 145.49 | 0.00 | 0.00 | 1,344.00 | 13.57 | 1.15 |
| max-seq 4096 | Process-primed | default | 3 | 1,012.46 | 814.62 | 625.26 | 4.31 | 137.16 | 58.15 | 0.00 | 1,344.00 | 13.57 | 1.17 |
| max-seq 4096 | Process-primed | mtp-q4 | 3 | 1,058.92 | 849.38 | 628.64 | 4.39 | 133.49 | 57.95 | 0.00 | 1,344.00 | 13.57 | 1.22 |
| max-seq 2048 | Process-primed | default | 3 | 1,026.82 | 809.31 | 624.18 | 4.44 | 158.73 | 58.79 | 0.00 | 672.00 | 13.57 | 1.22 |
| max-seq 2048 | Process-primed | no-mtp | 3 | 951.23 | 823.37 | 625.01 | 4.37 | 153.37 | 0.00 | 0.00 | 672.00 | 13.57 | 1.10 |
| max-seq 2048 | Process-primed | mtp-q4 | 3 | 1,024.05 | 825.63 | 625.01 | 4.28 | 141.32 | 57.88 | 0.00 | 672.00 | 13.57 | 1.23 |
| max-seq 2048 + media | Process-primed | no-mtp | 3 | 963.32 | 826.22 | 628.85 | 4.61 | 149.58 | 0.00 | 80.42 | 672.00 | 13.72 | 1.58 |
| max-seq 2048 + media | Process-primed | default | 3 | 1,026.25 | 814.99 | 628.12 | 4.55 | 135.41 | 57.51 | 80.42 | 672.00 | 13.72 | 1.60 |
| max-seq 4096 + media | Process-primed | no-mtp | 3 | 969.14 | 828.05 | 636.08 | 4.59 | 139.86 | 0.00 | 80.42 | 1,344.00 | 13.72 | 1.58 |
| max-seq 4096 + media | Process-primed | default | 3 | 1,039.90 | 852.66 | 636.09 | 4.52 | 126.30 | 58.39 | 80.42 | 1,344.00 | 13.72 | 1.64 |

max-seq 4096 の process-primed adaptive MTP 条件では、Engine load が **814.62 ms**、Combined startup が **1,012.46 ms** でした。Peak process RSS の単発最大値は **13.775 GiB** です。表には各行の RSS 中央値を示します。Media 添付ありの行で最大中央値は 13.72 GiB でした。

## 8. リビジョンの変遷と LM Studio 比較

以下は元の開発記録にある v1〜v9 と LM Studio の過去データです。リビジョン間でベンチマーク方法と計測範囲が変わっています。特に、合成入力の GPU timestamp Prefill、エンドツーエンドのホスト Prefill、Decode のみの tok/s は別の指標です。

| 過去の計測 | LM Studio (MLX) | v1 | v2 | v3 | v4 | v5 |
|---|---:|---:|---:|---:|---:|---:|
| モデルのウォームロード | 12.82 s | 7.44 s | 10.46 s（コールド） | 1.31 s | 0.97 s | 0.95 s |
| 短文 TTFT | 2,418 ms | 299 ms | 115.7 ms | 107.9 ms | 106.5 ms | 105.0–118.4 ms |
| 長文 Prefill、781 tokens | — | — | 2,541 ms / 307 tok/s | 1,791 ms / 436 tok/s | 1,785 ms / 438 tok/s | 1,775 ms / 440 tok/s |
| 通常の `T=1` Decode | 30.46 tok/s | 20.91 tok/s | 22.31 tok/s | 23.17 tok/s | 24.25 tok/s | 24.48 tok/s |
| 過去の投機 Decode、Test 1 | — | 20.91 tok/s | 28.78 tok/s | 36.21 tok/s | 50.24 tok/s | 50.98 tok/s |
| 過去の投機 Decode、Test 2 | — | — | 34.96 tok/s | 45.02 tok/s | 62.02 tok/s | 62.54 tok/s |
| 過去の投機 Decode、Test 3 | — | — | 41.99 tok/s | 46.79 tok/s | 60.51 tok/s | 71.16 tok/s |

過去の v5 表では GPU DRAM streaming の実測上限 255.2 GB/s とカーネル単位の値を報告しました。この値は Apple が公表したユニファイドメモリ帯域と測定範囲が異なります。v9 の別の低温単発計測では、合成入力 `T=2048` の Prefill が **2,196.0 ms / 932.6 tok/s**、Attention GPU 時間が 307.3 ms でした。この単発値は 3 回中央値とは別の計測です。

次の表に合成 Prefill の過去値をリビジョンごとに示します。これは `--profile-prefill` の集計値で、エンドツーエンドのリクエスト時間ではありません。v7〜v9 は交互に各 3 回実行した中央値です。v6 は v6 から v7 への比較記録にある同一環境の過去値です。

| 合成入力 | v6 (ms / tok/s) | v7 (ms / tok/s) | v8 (ms / tok/s) | v9 (ms / tok/s) |
|---:|---:|---:|---:|---:|
| T=273 | 559.80 / 487.7 | 406.80 / 671.1 | 411.96 / 662.7 | 391.30 / 697.7 |
| T=546 | 1,112.40 / 490.9 | 684.30 / 797.9 | 689.13 / 792.3 | 639.83 / 853.4 |
| T=781 | 1,716.60 / 455.0 | 977.50 / 799.0 | 994.24 / 785.5 | 896.54 / 871.1 |
| T=2048 | 5,548.30 / 369.1 | 2,532.40 / 808.7 | 2,615.97 / 782.9 | 2,253.06 / 909.0 |

### v9 release A/B 計測

Original build と release build は同じ model weight、shader、設定を使いました。各 launch 順で両 build を直列に 3 回ずつ実行しました。T=781 Prefill は host 同期 wall time で、48 層 GPU stage は GPU counter timestamp です。T=1 と K=5 の `--profile` 値は GPU submit と完了を含む host elapsed で、warmup 後の 5 launch の平均値です。表は中央値で、original build の値を先に、release build の値を後に示します。Pooled 値は各 build の 6 回すべてを使います。4 指標すべてで、観測方向は launch 順に応じて逆転しました。各 build 6 sample の pooled 中央値は近い値です。全 run を含めています。

| 指標 | Original → release、各 n=3 | Release → original、各 n=3 | Pooled、各 n=6 |
|---|---:|---:|---:|
| T=781 Prefill wall ms | 903.317 / 924.712 | 923.748 / 908.905 | 913.386 / 913.592 |
| T=781 48 層 GPU ms | 897.436 / 919.261 | 918.232 / 902.989 | 907.588 / 907.695 |
| T=1 backbone `--profile` host ms、LM Head を除く | 34.00 / 35.41 | 35.52 / 33.85 | 35.110 / 34.635 |
| K=5 B+C+D `--profile` host ms | 48.72 / 50.65 | 49.01 / 48.62 | 48.855 / 49.585 |

### 不採用になった試作

- **Direct INT8 NAX 経路:** 試験した形状では動的量子化を含むカーネル時間が 2 倍を超え、出力にも差がありました（最大絶対誤差 0.0062〜0.0246）。前の経路を維持しました。
- **適応型 Tree 検証:** 分岐を強制した日本語プロンプトでは速度が 54.89 から 41.67 tok/s に低下しました。直線経路を強制した条件でも 54.90 から 53.40 tok/s へ低下しました。公開版の検証器は線形 MTP ドラフトを使います。
- **高ビット MTP drafter:** 試験した Q8 head はドラフト段階の時間を 5.93 ms から 8.25 ms に増やし、再現性ある Decode 向上は確認できませんでした。既定の混合精度 drafter を維持しました。
- **初期の Tiled FlashAttention 試作:** 最初の split-half-precision 版は 781 tokens で参照実装より Attention が遅く（555.3 ms 対 364.4 ms）。BF16 版はテスト 1 件で最初の生成トークンが変わりました。これらは v7 の D-Split と v9 の NAX 実装より前の試作 kernel です。

Gate/Up 融合、より大きい NAX タイル、初期の NAX Attention 形状を含むその他の不採用案については、精度と計測結果を元の開発記録に残しています。これらは試作結果として区別しています。

## コントリビューション

ビルド、正確性の確認、プルリクエストの手順は [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。

## ライセンスとモデルの利用条件

このリポジトリのソースコードは MIT License で提供します。詳細は [LICENSE](LICENSE) を参照してください。モデル重みには各モデルの利用条件が適用されます。[Gemma terms](https://gemma.ai/resources/terms/) は Gemma 4 の利用者に [Gemma 4 Apache 2.0 terms](https://gemma.ai/resources/apache-2/) を案内しています。[Jundot のモデルカード](https://huggingface.co/Jundot/gemma-4-12B-it-oQ6e-mtp) もモデルと Google MTP 重みについて Apache-2.0 と記載しています。モデルファイルを再配布する場合は、適用されるモデル利用条件を確認してください。

## 参考資料

- モデルファイル: [Jundot/gemma-4-12B-it-oQ6e-mtp](https://huggingface.co/Jundot/gemma-4-12B-it-oQ6e-mtp/tree/main)
- Apple: [Metal Performance Primitives Programming Guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)
- Apple: [MacBook Pro 技術仕様](https://www.apple.com/macbook-pro/specs/)
- 画像処理とマルチモーダル実装の参考: [Hugging Face Transformers Gemma 4 Unified](https://github.com/huggingface/transformers/tree/e5bbd1d6fe33295fa200d34dabfbc20579d249cf/src/transformers/models/gemma4_unified)
- Attention と投機デコードの参考: [FlashAttention-2](https://arxiv.org/abs/2307.08691)、[SpecInfer](https://arxiv.org/abs/2305.09781)
