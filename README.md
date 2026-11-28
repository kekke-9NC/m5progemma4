# m5progemma4

[English](README.md) | [日本語](README.ja.md)

**`m5gemma4 v9`** — A C++20 / Objective-C++ inference engine for the Gemma 4 12B Unified `oQ6e` model, built for Apple M5 Pro. Build and inference use Metal 4.1, Metal Performance Primitives (NAX), and macOS system frameworks. The Hugging Face client downloads model files.

### Release highlights

| Feature | Verified result or scope |
|---|---|
| Synthetic Prefill | **960.47 tok/s** at T=512, host-synchronized wall time, three-process median |
| RingBuffer decode | **115.77 tok/s** default against **24.10 tok/s** no-MTP, 265 prompt tokens and 200 generated tokens, three-process median |
| NAX dense GEMM | **29.43 TFLOPS** FP16 on 4096×4096 matrices |
| Process-primed startup | **814.62 ms** engine load and **1,012.46 ms** combined startup at max-seq 4096 with adaptive MTP |
| Vision and audio | Unified native image and audio input path with per-attachment attention masking |
| Runtime dependencies | C++20, Objective-C++, Metal and macOS system frameworks |

## Target system

Validated on a MacBook Pro `Mac17,9` with Apple M5 Pro, 18 CPU cores (6 super + 12 performance), 20 GPU cores, and 64 GiB unified memory. Validation software versions were macOS 27.0.1 (26A434) and Xcode 27.2 (27B52). The engine targets this M5 Pro configuration and requires macOS with Metal 4.1 / MPP NAX support.

## Quick start

Install Xcode 27.2 and the Hugging Face Hub CLI (`hf`). Clone `m5progemma4` and run from the repository root:

```sh
git clone https://github.com/kekke-9NC/m5progemma4.git
cd m5progemma4
hf download Jundot/gemma-4-12B-it-oQ6e-mtp --revision e088e22eb3a2ea6ee6928cbb3c8441e3cd74b0be --local-dir ./model
make
./m5gemma4 --prompt "What is the capital of Japan? Answer in one sentence."
```

The pinned snapshot contains the two `oQ6e` model shards, the publisher's exact standalone `model-mtp.safetensors`, and tokenizer files. The loader consumes the publisher's MTP weights as provided. The [publisher's model repository](https://huggingface.co/Jundot/gemma-4-12B-it-oQ6e-mtp/tree/main) is the source of these files. By default, the executable looks for a compatible model in `./model`, `./weights`, the current directory, or alongside the executable. Configuration priority follows CLI options, environment variables, then automatic discovery.

| Setting | Environment variable | Automatic behavior |
|---|---|---|
| `--model <dir>` | `M5GEMMA4_MODEL_DIR` | Search standard model directories |
| `--mtp <file>` | `M5GEMMA4_MTP_PATH` | Find `model-mtp.safetensors` near the model or executable |
| `--shader <file>` | `M5GEMMA4_SHADER_PATH` | Use the bundled Metal source |

Use `make clean` to remove the executable and intermediate object files. `make` builds the `m5gemma4` executable.

Run `make check-deps` to inspect linked libraries and `make test` to run the built-in token-ID correctness comparison.

## Examples

### Text

```sh
./m5gemma4 --prompt "Explain speculative decoding in two sentences." --max-tokens 128
./m5gemma4 --no-mtp --prompt "Answer with one word: ready?"
./m5gemma4 --think --prompt "Work through this problem, then give the answer: 17 × 19"
```

### Image and audio attachments

Attachments are processed in the order given on the command line. Repeat `--image` or `--audio` to attach multiple files. Audio is input-only.

```sh
./m5gemma4 --image photo.png --prompt "Describe the visible shapes and text."
./m5gemma4 --image first.png --image second.jpg --prompt "Compare the two images."
./m5gemma4 --audio question.wav --max-tokens 64
./m5gemma4 --image slide.heic --audio question.m4a --prompt "Answer the spoken question using the slide."
```

ImageIO and AVFoundation provide image and audio decoding for formats such as PNG, JPEG, HEIC, TIFF, WebP, WAV, M4A, MP3, CAF, and AAC. The model input limit includes attachment tokens, prompt tokens, and the requested generation allowance. `--max-seq` defaults to 4096 and follows the model configuration's limit.

### Profiling and correctness

```sh
./m5gemma4 --bench
./m5gemma4 --profile --profile-pos 2048
./m5gemma4 --profile-prefill 781
./m5gemma4 --metrics --prompt "Return a short greeting."

# Short diagnostic set and complete measurement set
python3 scripts/run_benchmarks.py --quick --json bench_results/quick.json --markdown bench_results/quick.md
python3 scripts/run_benchmarks.py --full --json bench_results/full.json --markdown bench_results/full.md
```

`--bench` compares baseline decoding with speculative decoding on three built-in text prompts by generated token ID. It returns a failing status on a mismatch. `--metrics` emits JSON measurements and generated token IDs. The benchmark runner's `--quick` mode runs a short diagnostic set, and `--full` runs the full measurement set. Both examples save JSON and Markdown reports. Profiling output includes instrumentation and serves as a diagnostic measurement.

## Command-line options

| Option | Purpose |
|---|---|
| `--version`, `-h`, `--help` | Print version or usage |
| `--model <dir>` | Model directory. Overrides `M5GEMMA4_MODEL_DIR` |
| `--mtp <file>` | Native MTP draft weights. Overrides `M5GEMMA4_MTP_PATH` |
| `--shader <file>` | Metal shader source. Overrides `M5GEMMA4_SHADER_PATH` |
| `--prompt <text>` | User prompt |
| `--image <file>` | Attach an image. Repeatable |
| `--audio <file>` | Attach audio. Repeatable |
| `--max-tokens <n>` | Maximum generated tokens (default 128) |
| `--max-seq <n>` | Maximum sequence length (default 4096) |
| `--temp <f>` | Sampling temperature, default 0 for greedy decoding |
| `--top-p <f>` | Top-p sampling threshold (default 0.95) |
| `--think` | Enable Gemma 4 thinking mode |
| `--no-mtp` | Disable speculative decoding |
| `--no-ngram` | Disable prompt/context N-gram lookup speculation |
| `--no-tree` | Keep linear MTP drafts (the default) |
| `--draft-k <n>` | MTP draft count, 1–7. `0` selects adaptive 3–7 by default |
| `--mtp-q4` | Quantize all MTP layers to 4-bit |
| `--bench` | Compare baseline and speculative output token IDs |
| `--profile` | Print per-kernel GPU timings |
| `--profile-pos <n>` | Synthetic KV position for `--profile` (default 64) |
| `--profile-prefill <n>` | Profile prefill GPU stages for a synthetic input of n tokens |
| `--roofline` | Measure GPU DRAM copy and NAX matrix throughput before model loading |
| `--metrics` | Emit JSON measurements and generated token IDs |

## Architecture

- **Decode QMV:** group-64 packed 4/6/8-bit weights use coalesced `uint4` loads and hardware bit extraction. The `T=1` path uses direct device-memory activation loads.
- **Speculative verification:** zero-barrier in-threadgroup Split-K SGMM verifies multiple candidate tokens in parallel. The MTP drafter has four layers, shares the backbone's layer-46 sliding KV and layer-47 full-attention KV, and keeps draft plus verification on one command buffer. MTP drafts up to seven tokens. Prompt/context N-gram lookup can propose text already present in the confirmed context. A wide lookup can test up to 15 tokens only after the previous lookup candidate matches completely. Lookup candidates still pass through backbone verification.
- **Prefill:** NAX kernels use Direct-A `128×64` tiles with double-buffered B tiles for longer inputs. The v9 prefill attention path uses NAX `32×64` FlashAttention tiles for `T ≥ 64`, with online softmax and causal, sliding-window, and same-image bidirectional masking.
- **Multimodal input:** a unified image/audio path projects attachments into model embeddings. Image tokens from one attachment can attend bidirectionally to each other in sliding-attention layers. Audio, text, separators, and full-attention layers use causal attention. Image/audio tensors are loaded on 64-byte boundaries and registered with `MTLResidencySet`.
- **Runtime:** C++20 and Objective-C++ with system frameworks. There is no external ML framework dependency at build or inference time.

```mermaid
flowchart LR
  A[Prompt and attachments] --> B[Unified input preparation]
  B --> C[Prefill and KV cache]
  C --> D{Next token proposal}
  D -->|MTP, up to 7| E[4-layer drafter\nshares layer 46 and 47 KV]
  D -->|context match| F[N-gram lookup\nwide path up to 15]
  E --> G[48-layer backbone verification]
  F --> G
  G --> H[Accept matching tokens]
  H --> D
  I[Image/audio tensors] --> J[64-byte aligned parallel loader]
  J --> K[MTLResidencySet]
  K --> B
```

The SGMM verification kernel assigns independent K slices to simdgroups. Each group accumulates partial results in registers, and each K slice advances independently. The NAX prefill matrix path streams activation tiles directly from device memory and double-buffers weight tiles. The attention path applies online softmax across NAX `32×64` tiles.

```text
Split-K SGMM:  simdgroup 0 ── K slice 0 ─┐
               simdgroup 1 ── K slice 1 ─┼─> reduce partials -> output rows
               simdgroup 2 ── K slice 2 ─┤
               simdgroup 3 ── K slice 3 ─┘
               (no barrier inside the K loop)

Prefill NAX:   device activation A ───────────┐
               packed weight B tile [0] ── NAX matmul ──> output
               packed weight B tile [1] <── double-buffered K loop
               Direct-A: 128×64 tokens, attention: 32×64 tiles
```

## Validation and measurement method

Greedy correctness uses the complete generated token ID sequence, including EOS when emitted. `--bench` checks three text prompts across baseline and speculative decoding. Multimodal checks use matching prompts and attachments with MTP enabled and disabled. Performance runs use the exact scope stated beside each result. Prefill throughput divides input tokens by host-synchronized Prefill time. Decode throughput divides generated tokens by decode time and excludes Prefill unless the table states otherwise. GPU stage sums and host wall-clock times report separate scopes. Roofline and Prefill stage measurements use GPU timestamps. Decode profile measurements use host-synchronized elapsed time around GPU submission and completion.

Final QA used a clean build with zero warnings and errors. `make check-deps` listed 11 macOS system frameworks and libraries. `make test` passed 3/3 built-in cases, and the quick runner passed 11/11 cases. The final full report contains 363 raw samples across 121 rows, with three process samples per row and zero Prefill recoveries.

An injected invalid first-Prefill result was discarded and replayed through the same path. The recovered output matched the baseline across all 24 token IDs. Two consecutive invalid results exit before generated text is streamed. The historical PAD-only first-Prefill event appeared in two test cases and was absent during 36 consecutive stress launches. Its numerical or driver cause remains unconfirmed.

## Verified v9 GPU benchmarks

The following measurements were collected on MacBook Pro `Mac17,9`, Apple M5 Pro, macOS 27.0.1 (26A434), with Xcode 27.2 (27B52). Each `n=3` sample is a separate engine process. Samples ran serially and the table reports their medians. macOS controlled the filesystem and Metal caches. Roofline and Prefill stage values use GPU timestamps. Decode profile values use host-synchronized elapsed time around GPU submission and completion. Peak RSS and process startup measurements are reported separately from kernel timings.

| Measured result | Median | Scope |
|---|---:|---|
| DRAM streaming copy | **251.45 GB/s** | 1 GiB read+write GPU copy microbenchmark |
| NAX FP16 matrix throughput | **29.43 TFLOPS** | 4096×4096 FP16 GEMM, GPU timestamp |
| Synthetic prefill at T=4096 | **815.69 tok/s** | 5,021.53 ms host-synchronized Prefill |
| T=1 packed-weight aggregate | **274.52 GB/s** | Five decode groups, combined packed weight/scale/bias bytes divided by combined kernel time |

The T=1 packed-weight rate is a derived aggregate across separate kernels. Its byte count excludes activation and KV traffic. The standalone copy measurement represents a separate streaming workload.

Reproduce the measurements with local JSON and Markdown outputs:

```sh
python3 scripts/run_benchmarks.py --full --groups roofline,prefill,decode,verification,position --json bench_results/gpu.json --markdown bench_results/gpu.md
```

The generated `bench_results` files are local run artifacts. The values below are transcribed from the verified three-sample medians.

### 1. Roofline microbenchmarks

`--roofline` measures GPU throughput before model loading. Each runner process measures a 512 MiB source and destination streaming-copy buffer, then a 4096×4096 dense GEMM using 64×64 NAX tiles. The engine takes two warmups and seven GPU-timestamp samples per operation. The table shows the median of the three engine-process results.

| Measurement | Median | Relative result |
|---|---:|---:|
| DRAM copy | 251.45 GB/s | 1 GiB transferred per dispatch |
| NAX FP16 | 29.43 TFLOPS | 101.8% of the measured BF16 result |
| NAX BF16 | 28.92 TFLOPS | Reference for the FP16/BF16 ratio |
| NAX INT8 | 52.91 TOPS | Integer matrix microbenchmark |

The FP16/BF16 percentage compares measured throughput for two dense GEMM formats in this harness.

### 2. Synthetic Prefill

The wall time is host-synchronized time for synthetic Prefill. Throughput is input tokens divided by that time. The stage times and stage percentages use GPU timestamps for the 48-layer backbone. Matmul TFLOPS uses `2 × 10.90e9 × T / matmul_seconds`. The last column compares that application Matmul rate with the independent 29.43 TFLOPS NAX FP16 microbenchmark. This ratio compares two different workloads.

| Input | n | Wall ms | tok/s | Matmul ms | Attention ms | Other ms | Attention % of GPU | Matmul TFLOPS | FP16 microbench ratio |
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

### 3. Decode profiler and verification width

These are kernel-stage medians from a synthetic profile at KV position 64. Packed-weight GB/s divides the packed weight, scale, and bias payload attributed to a stage by that stage's GPU time. Activation and KV bytes are excluded. The 48-layer overhead is derived per sample by subtracting the four displayed projection-stage times from the displayed backbone total, then taking the median.

| Stage | Median ms | Packed-weight GB/s |
|---|---:|---:|
| 48-layer QKV projection, T=1 | 4.60 | 271.30 |
| 48-layer O projection, T=1 | 2.78 | 260.26 |
| 48-layer Fused Gate+Up+GeGLU, T=1 | 16.42 | 281.98 |
| 48-layer Down projection, T=1 | 8.36 | 276.92 |
| 48-layer backbone, T=1, LM Head excluded | 33.99 | 262.33 |
| Other 48-layer backbone work, derived | 1.49 | — |
| LM Head, 262K vocabulary, T=1 | 2.95 | 277.25 |
| Phase B, K× MTP draft, 4-layer + 4-bit head | 5.67 | — |
| └─ K× `mtp_lm_head_q4` within Phase B | 2.74 | — |
| Phase C, QKV Split-K SGMM | 5.36 | 232.83 |
| Phase C, O Split-K SGMM | 3.38 | 214.06 |
| Phase C, Fused Split-K GeGLU | 18.62 | 248.66 |
| Phase C, Down Split-K SGMM | 10.64 | 217.58 |
| Phase C, full 48-layer backbone | 40.15 | 222.08 |
| Phase D, batched Split-K SGMM LM Head | 3.53 | 231.70 |

Across the five T=1 groups (QKV, O, Fused Gate+Up+GeGLU, Down, and LM Head), the median per-process combined packed payload rate is **274.52 GB/s**. The standalone copy measurement is **251.45 GB/s**. The single-step backbone packed-payload rate is **262.33 GB/s**, equal to 85.45% of Apple's advertised 307 GB/s unified-memory bandwidth and 104.33% of the read+write copy result. These ratios compare different access patterns. The packed-payload figure excludes activation and KV traffic.

### 4. Context length sensitivity

Phase B (draft), Phase C (48-layer verification), and Phase D (batched LM Head) use GPU profile timings. Combined durations below are calculated for each sample before taking the median. The upper-bound columns divide the verified batch width by the combined time. They are idealized profile bounds. The `C+D` bound assumes a lookup provides the full candidate batch and excludes MTP draft time.

| Draft K | Verify T | T=1 Backbone + LM ms | B ms | C ms | D ms | B+C+D ms | B+C+D upper tok/s | C+D ms | C+D upper tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 36.93 | 1.30 | 39.61 | 3.43 | 44.31 | 45.14 | 43.04 | 46.47 |
| 3 | 4 | 37.41 | 3.49 | 40.20 | 3.50 | 47.44 | 84.32 | 43.70 | 91.53 |
| 5 | 6 | 37.84 | 5.88 | 40.00 | 3.49 | 49.37 | 121.53 | 43.49 | 137.96 |
| 7 | 8 | 36.89 | 8.24 | 40.27 | 3.47 | 51.82 | 154.38 | 43.84 | 182.48 |
| 11 | 12 | 38.10 | 12.50 | 60.45 | 5.18 | 77.99 | 153.87 | 65.63 | 182.84 |
| 15 | 16 | 37.35 | 16.83 | 63.05 | 5.44 | 85.32 | 187.53 | 68.49 | 233.61 |

Production MTP drafts at most seven tokens. K=11 and K=15 are benchmark-only wide verification profiles. The CLI accepts `--draft-k` values through 7. Wide N-gram Lookup can supply up to 15 candidates only after the preceding lookup candidate matches completely.

| Synthetic KV position | Verify T | T=1 Backbone + LM ms | B+C+D ms | B+C+D upper tok/s | C+D ms | C+D upper tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 6 | 36.83 | 49.65 | 120.85 | 43.70 | 137.30 |
| 512 | 6 | 41.39 | 56.04 | 107.07 | 48.54 | 123.61 |
| 1024 | 6 | 45.05 | 64.03 | 93.71 | 54.71 | 109.67 |
| 2048 | 6 | 47.43 | 68.26 | 87.90 | 57.65 | 104.08 |
| 3072 | 6 | 49.35 | 74.09 | 80.98 | 62.13 | 96.57 |

For these position rows, B+C+D is the median of per-sample phase sums. T=1 Backbone+LM is the median of each sample's backbone and LM Head sum. Every row has three separate process samples. The positions are synthetic KV lengths.

### 5. Text generation

The runner executes eight Greedy workloads in five variants. `no-mtp` supplies the reference output. Exact-ID results for the four speculative variants compare each of three separate runs against the corresponding `no-mtp` run, including EOS when emitted. A `3/3` result means all three comparisons matched. Sampling uses temperature 0.7, top-p 0.95, and the engine's fixed RNG seed. Greedy comparison is marked N/A for sampling. MTP and lookup are inactive during sampling.

`Prefill ms` and `Prefill tok/s` cover host-synchronized input processing. `Decode tok/s` covers generation after Prefill. `Tokens/step` is the average accepted generation width. `Draft match %` is the candidate acceptance ratio. `Lookup/Wide` counts are the number of normal and wide N-gram lookup steps.

| Workload | Variant | n | Prompt tokens | Prefill ms | Prefill tok/s | Decode tok/s | Tokens/step | Draft match % | Lookup/Wide | Exact IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Japanese technical | no-mtp | 3 | 41 | 95.21 | 430.63 | 25.70 | 1.00 | — | 0 / 0 | Reference |
| Japanese technical | no-ngram | 3 | 41 | 96.08 | 426.72 | 47.35 | 2.78 | 40.80 | 0 / 0 | 3/3 |
| Japanese technical | default | 3 | 41 | 95.23 | 430.55 | 48.74 | 2.78 | 40.80 | 0 / 0 | 3/3 |
| Japanese technical | mtp-q4 | 3 | 41 | 96.31 | 425.70 | 45.82 | 2.61 | 37.98 | 0 / 0 | 3/3 |
| Japanese technical | k7 | 3 | 41 | 97.24 | 421.62 | 51.25 | 3.12 | 31.87 | 0 / 0 | 3/3 |
| C++20 | no-mtp | 3 | 43 | 95.56 | 450.00 | 25.37 | 1.00 | — | 0 / 0 | Reference |
| C++20 | no-ngram | 3 | 43 | 95.33 | 451.06 | 58.15 | 3.46 | 50.45 | 0 / 0 | 3/3 |
| C++20 | default | 3 | 43 | 95.47 | 450.40 | 58.92 | 3.46 | 50.45 | 0 / 0 | 3/3 |
| C++20 | mtp-q4 | 3 | 43 | 95.15 | 451.90 | 59.83 | 3.46 | 50.45 | 0 / 0 | 3/3 |
| C++20 | k7 | 3 | 43 | 95.14 | 451.99 | 61.81 | 3.70 | 38.93 | 0 / 0 | 3/3 |
| Japanese long summary | no-mtp | 3 | 781 | 961.63 | 812.16 | 21.78 | 1.00 | — | 0 / 0 | Reference |
| Japanese long summary | no-ngram | 3 | 781 | 987.50 | 790.89 | 66.45 | 5.14 | 70.73 | 0 / 0 | 3/3 |
| Japanese long summary | default | 3 | 781 | 952.32 | 820.10 | 70.41 | 5.14 | 70.73 | 1 / 0 | 3/3 |
| Japanese long summary | mtp-q4 | 3 | 781 | 938.56 | 832.12 | 71.39 | 5.14 | 70.73 | 1 / 0 | 3/3 |
| Japanese long summary | k7 | 3 | 781 | 931.68 | 838.27 | 68.78 | 5.14 | 59.18 | 1 / 0 | 3/3 |
| English technical | no-mtp | 3 | 41 | 95.97 | 427.21 | 25.34 | 1.00 | — | 0 / 0 | Reference |
| English technical | no-ngram | 3 | 41 | 95.74 | 428.26 | 50.66 | 3.06 | 46.21 | 0 / 0 | 3/3 |
| English technical | default | 3 | 41 | 94.41 | 434.25 | 51.78 | 3.06 | 46.21 | 0 / 0 | 3/3 |
| English technical | mtp-q4 | 3 | 41 | 95.64 | 428.67 | 52.82 | 3.11 | 46.71 | 0 / 0 | 3/3 |
| English technical | k7 | 3 | 41 | 95.88 | 427.63 | 53.78 | 3.33 | 33.90 | 0 / 0 | 3/3 |
| Python algorithms | no-mtp | 3 | 29 | 92.77 | 312.61 | 25.21 | 1.00 | — | 0 / 0 | Reference |
| Python algorithms | no-ngram | 3 | 29 | 91.98 | 315.30 | 59.93 | 3.62 | 53.33 | 0 / 0 | 3/3 |
| Python algorithms | default | 3 | 29 | 92.54 | 313.37 | 61.39 | 3.62 | 53.33 | 0 / 0 | 3/3 |
| Python algorithms | mtp-q4 | 3 | 29 | 92.17 | 314.64 | 65.08 | 3.83 | 54.04 | 0 / 0 | 3/3 |
| Python algorithms | k7 | 3 | 29 | 91.87 | 315.65 | 64.16 | 3.98 | 42.57 | 0 / 0 | 3/3 |
| RingBuffer code edit | no-mtp | 3 | 265 | 394.63 | 671.51 | 24.10 | 1.00 | — | 0 / 0 | Reference |
| RingBuffer code edit | no-ngram | 3 | 265 | 393.69 | 673.12 | 116.81 | 7.65 | 96.11 | 0 / 0 | 3/3 |
| RingBuffer code edit | default | 3 | 265 | 389.84 | 679.76 | 115.77 | 8.29 | 77.43 | 12 / 8 | 3/3 |
| RingBuffer code edit | mtp-q4 | 3 | 265 | 390.34 | 678.89 | 119.34 | 8.29 | 77.43 | 12 / 8 | 3/3 |
| RingBuffer code edit | k7 | 3 | 265 | 395.55 | 669.95 | 127.25 | 8.65 | 81.48 | 12 / 7 | 3/3 |
| JSON extraction | no-mtp | 3 | 106 | 160.30 | 661.27 | 25.18 | 1.00 | — | 0 / 0 | Reference |
| JSON extraction | no-ngram | 3 | 106 | 160.95 | 658.60 | 131.35 | 7.89 | 100.00 | 0 / 0 | 3/3 |
| JSON extraction | default | 3 | 106 | 161.82 | 655.04 | 130.68 | 7.47 | 93.89 | 1 / 0 | 3/3 |
| JSON extraction | mtp-q4 | 3 | 106 | 161.01 | 658.32 | 130.11 | 7.47 | 93.89 | 1 / 0 | 3/3 |
| JSON extraction | k7 | 3 | 106 | 160.26 | 661.44 | 130.87 | 7.47 | 92.48 | 2 / 0 | 3/3 |
| Japanese technical, thinking | no-mtp | 3 | 43 | 95.91 | 448.32 | 25.77 | 1.00 | — | 0 / 0 | Reference |
| Japanese technical, thinking | no-ngram | 3 | 43 | 95.26 | 451.42 | 59.95 | 3.53 | 51.41 | 0 / 0 | 3/3 |
| Japanese technical, thinking | default | 3 | 43 | 96.01 | 447.87 | 62.48 | 3.53 | 51.41 | 0 / 0 | 3/3 |
| Japanese technical, thinking | mtp-q4 | 3 | 43 | 95.82 | 448.75 | 66.09 | 3.63 | 52.57 | 0 / 0 | 3/3 |
| Japanese technical, thinking | k7 | 3 | 43 | 96.02 | 447.83 | 65.92 | 3.85 | 41.23 | 0 / 0 | 3/3 |
| English technical, sampling | no-mtp | 3 | 41 | 95.34 | 430.06 | 25.12 | 1.00 | — | 0 / 0 | N/A |
| English technical, sampling | no-ngram | 3 | 41 | 97.99 | 418.42 | 25.16 | 1.00 | — | 0 / 0 | N/A |
| English technical, sampling | default | 3 | 41 | 94.76 | 432.67 | 25.17 | 1.00 | — | 0 / 0 | N/A |
| English technical, sampling | mtp-q4 | 3 | 41 | 95.41 | 429.71 | 25.08 | 1.00 | — | 0 / 0 | N/A |
| English technical, sampling | k7 | 3 | 41 | 98.03 | 418.25 | 25.07 | 1.00 | — | 0 / 0 | N/A |

The eight Greedy workloads are Japanese technical explanation, C++20, Japanese long summary, English technical explanation, Python algorithms, RingBuffer code editing, JSON extraction, and Japanese technical explanation in thinking mode. The fixed-seed English sampling rows use the same prompt with stochastic decoding. The RingBuffer default produced 115.77 tok/s against 24.10 tok/s for its baseline. It matched the no-ngram linear variant's 116.81 tok/s. Default lookup completed 12 steps, including 8 wide steps. For this workload, the wide path preserved exact IDs and increased average accepted tokens per step. Across the 96 Greedy text comparisons and 45 Greedy media comparisons, every paired sequence matched. Sampling rows use a greedy exact-ID gate marked N/A. The English Q4 decode median was 52.82 tok/s from runs at 61.99, 52.82, and 49.80 tok/s. All three runs are retained. GPU temperatures were not recorded.

### 6. Multimodal generation

The matrix contains 15 image, audio, and mixed-input fixtures. Each fixture has three no-MTP runs and three default-MTP runs. Exact IDs compare the paired baseline and MTP outputs, including EOS. Semantic checks compare each result with the fixture's expected answer. `CPU ms/item` records host preprocessing for each attachment. `GPU ms/item` records synchronized projection time, including host submission and completion wait. `Media setup ms` covers buffer preparation. Prefill is host-synchronized, and Decode tok/s covers generation after Prefill.

| Case | Mode | n | Attachments | Soft tokens | CPU ms/item | GPU ms/item | Media setup ms | Prefill ms | Decode tok/s | Exact IDs | Semantic |
|---|---|---:|---|---|---|---|---:|---:|---:|---|---|
| Square image | no-mtp | 3 | 384×384 | 256 | 8.67 | 10.38 | 0.48 | 385.84 | 17.31 | Reference | 3/3 |
| Square image | default | 3 | 384×384 | 256 | 8.45 | 10.29 | 0.48 | 390.74 | 38.99 | 3/3 | 3/3 |
| Wide image | no-mtp | 3 | 1920×1080 | 264 | 23.02 | 11.31 | 0.47 | 387.06 | 17.22 | Reference | 3/3 |
| Wide image | default | 3 | 1920×1080 | 264 | 23.09 | 11.10 | 0.49 | 391.98 | 37.68 | 3/3 | 3/3 |
| Tall image | no-mtp | 3 | 1080×1920 | 264 | 22.35 | 10.23 | 0.48 | 388.46 | 17.21 | Reference | 0/3 |
| Tall image | default | 3 | 1080×1920 | 264 | 22.59 | 10.43 | 0.51 | 386.70 | 19.75 | 3/3 | 0/3 |
| 4K image | no-mtp | 3 | 3840×2160 | 264 | 68.97 | 11.79 | 0.49 | 388.30 | 17.20 | Reference | 3/3 |
| 4K image | default | 3 | 3840×2160 | 264 | 68.26 | 11.45 | 0.50 | 388.12 | 38.34 | 3/3 | 3/3 |
| One square image | no-mtp | 3 | 384×384 | 256 | 8.73 | 10.56 | 0.48 | 385.66 | 17.02 | Reference | 3/3 |
| One square image | default | 3 | 384×384 | 256 | 8.58 | 10.34 | 0.49 | 393.20 | 37.76 | 3/3 | 3/3 |
| Two images | no-mtp | 3 | 384×384 ×2 | 256 ×2 | 8.71 / 4.29 | 9.95 / 4.59 | 0.63 | 634.83 | 16.32 | Reference | 3/3 |
| Two images | default | 3 | 384×384 ×2 | 256 ×2 | 8.74 / 4.34 | 10.40 / 4.62 | 0.63 | 636.17 | 34.39 | 3/3 | 3/3 |
| Four images | no-mtp | 3 | 384×384 ×4 | 256 ×4 | 8.70 / 4.29 / 4.25 / 4.37 | 10.27 / 4.48 / 4.58 / 3.94 | 0.94 | 1,189.99 | 14.38 | Reference | 3/3 |
| Four images | default | 3 | 384×384 ×4 | 256 ×4 | 8.51 / 4.31 / 4.23 / 4.27 | 10.69 / 4.34 / 3.56 / 3.15 | 0.96 | 1,201.19 | 30.95 | 3/3 | 3/3 |
| Eight images | no-mtp | 3 | 384×384 ×8 | 256 ×8 | 8.65 / 4.29 / 4.23 / 4.29 / 4.27 / 4.37 / 4.27 / 4.32 | 10.44 / 4.14 / 3.87 / 3.84 / 2.82 / 2.72 / 2.21 / 2.21 | 1.58 | 2,363.54 | 14.05 | Reference | 3/3 |
| Eight images | default | 3 | 384×384 ×8 | 256 ×8 | 8.55 / 4.32 / 4.31 / 4.34 / 4.31 / 4.38 / 4.29 / 4.34 | 10.30 / 4.45 / 3.18 / 3.06 / 2.96 / 2.40 / 3.28 / 2.24 | 1.63 | 2,342.16 | 28.24 | 3/3 | 3/3 |
| English audio, short | no-mtp | 3 | Samantha, 4.83 s | 121 | 5.33 | 2.42 | 0.12 | 261.49 | 13.33 | Reference | 3/3 |
| English audio, short | default | 3 | Samantha, 4.83 s | 121 | 4.92 | 2.51 | 0.12 | 260.82 | 20.14 | 3/3 | 3/3 |
| English audio, 3.39 s | no-mtp | 3 | Samantha, 3.39 s | 85 | 5.23 | 2.18 | 0.10 | 160.68 | 22.77 | Reference | 3/3 |
| English audio, 3.39 s | default | 3 | Samantha, 3.39 s | 85 | 4.69 | 2.25 | 0.10 | 160.79 | 59.37 | 3/3 | 3/3 |
| English audio, medium | no-mtp | 3 | Samantha, 9.71 s | 243 | 5.56 | 2.51 | 0.16 | 384.99 | 13.02 | Reference | 3/3 |
| English audio, medium | default | 3 | Samantha, 9.71 s | 243 | 5.45 | 2.64 | 0.15 | 384.19 | 19.05 | 3/3 | 3/3 |
| English audio, long | no-mtp | 3 | Samantha, 25.67 s | 642 | 6.99 | 2.94 | 0.27 | 788.19 | 11.60 | Reference | 3/3 |
| English audio, long | default | 3 | Samantha, 25.67 s | 642 | 6.91 | 3.41 | 0.27 | 764.39 | 16.58 | 3/3 | 3/3 |
| Japanese audio | no-mtp | 3 | Kyoko, 4.26 s | 107 | 5.16 | 2.37 | 0.12 | 260.05 | 0.00 | Reference | 3/3 |
| Japanese audio | default | 3 | Kyoko, 4.26 s | 107 | 5.31 | 2.43 | 0.10 | 260.11 | 0.00 | 3/3 | 3/3 |
| Square image + English audio | no-mtp | 3 | 384×384 + Samantha, 4.83 s | 256 + 121 | 8.54 / 2.03 | 10.29 / 0.89 | 0.50 | 511.02 | 20.63 | Reference | 3/3 |
| Square image + English audio | default | 3 | 384×384 + Samantha, 4.83 s | 256 + 121 | 8.50 / 2.02 | 10.66 / 0.80 | 0.52 | 498.90 | 53.88 | 3/3 | 3/3 |
| Two images + Japanese audio | no-mtp | 3 | 384×384 ×2 + Kyoko, 4.26 s | 256 ×2 + 107 | 8.63 / 4.42 / 2.15 | 10.38 / 4.40 / 0.83 | 0.67 | 771.47 | 20.80 | Reference | 3/3 |
| Two images + Japanese audio | default | 3 | 384×384 ×2 + Kyoko, 4.26 s | 256 ×2 + 107 | 8.50 / 4.27 / 2.08 | 10.34 / 7.66 / 0.86 | 0.69 | 775.17 | 40.40 | 3/3 | 3/3 |

Both 3.39-second Samantha runs returned “The answer is 37.” The Japanese audio fixture returned a single-token answer (`東京`) directly from Prefill, so zero post-Prefill decode tokens ran (`Decode tok/s` is reported as `0.00`). All 45 paired Greedy media comparisons match token-for-token. Audio and mixed-input semantic checks passed across the suite. The tall portrait fixture contains `ORBIT7`. Both no-MTP and MTP returned `ORBIT?` in all three repeats for each mode, so exact IDs matched while semantic checks failed in 6/6 outputs. This distinguishes MTP parity from image-reading quality.

An exploratory non-MTP run with two images and Japanese audio returned padding once. Three independent follow-up baseline/MTP pairs produced the expected answers. The official matrix reports 3/3 exact-ID matches and 3/3 semantic checks for that case. The cause of the isolated result remains unconfirmed.

### 7. Startup and peak memory

`Engine load` is the engine and backbone load interval. It excludes tokenizer and MTP loading. `Combined startup` is the runner's sum of engine load, tokenizer load, and MTP load. Weight time is shown separately. Media rows load 80.42 MiB of image/audio model weights. Peak RSS is reported by macOS `time -l`. The first-observed rows ran with uncontrolled filesystem and Metal cache state. Each process-primed row immediately followed an unreported launch with the same options. The results include no controlled cold-cache measurement.

| Configuration | Cache state | Mode | n | Combined startup ms | Engine load ms | Weight ms | Metal ms | Tokenizer ms | MTP ms | Media weights MiB | KV MiB | Peak RSS GiB | Process wall s |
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

The process-primed adaptive MTP result at max-seq 4096 loaded the engine in **814.62 ms** and completed combined startup in **1,012.46 ms**. Peak process RSS reached **13.775 GiB** in one sample. The table shows per-row median RSS. Its highest median was 13.72 GiB in media-enabled runs.

## 8. Revision history and LM Studio comparison

The following v1–v9 and LM Studio figures are retained as historical context from the original engineering log. The benchmark harness and scopes changed across revisions. In particular, a synthetic GPU-timestamp prefill, an end-to-end host prefill, and a decode-only tok/s result measure different things.

| Historical measurement | LM Studio (MLX) | v1 | v2 | v3 | v4 | v5 |
|---|---:|---:|---:|---:|---:|---:|
| Warm model load | 12.82 s | 7.44 s | 10.46 s (cold) | 1.31 s | 0.97 s | 0.95 s |
| Short-prompt TTFT | 2,418 ms | 299 ms | 115.7 ms | 107.9 ms | 106.5 ms | 105.0–118.4 ms |
| Long prefill, 781 tokens | — | — | 2,541 ms / 307 tok/s | 1,791 ms / 436 tok/s | 1,785 ms / 438 tok/s | 1,775 ms / 440 tok/s |
| Ordinary `T=1` decode | 30.46 tok/s | 20.91 tok/s | 22.31 tok/s | 23.17 tok/s | 24.25 tok/s | 24.48 tok/s |
| Historical speculative decode, Test 1 | — | 20.91 tok/s | 28.78 tok/s | 36.21 tok/s | 50.24 tok/s | 50.98 tok/s |
| Historical speculative decode, Test 2 | — | — | 34.96 tok/s | 45.02 tok/s | 62.02 tok/s | 62.54 tok/s |
| Historical speculative decode, Test 3 | — | — | 41.99 tok/s | 46.79 tok/s | 60.51 tok/s | 71.16 tok/s |

The historical v5 table reported a 255.2 GB/s measured GPU DRAM streaming ceiling and separate kernel-level figures. That achieved synthetic ceiling differs from Apple's advertised unified-memory bandwidth. A separate low-temperature, single-run v9 synthetic prefill recorded **2,196.0 ms / 932.6 tok/s at T=2048**, with 307.3 ms of attention GPU time. This single observation has a separate scope from the three-run medians.

The following archived synthetic prefill results show each revision separately. They use aggregate `--profile-prefill` timing, while the end-to-end request time uses a separate boundary. The v7–v9 columns are alternating three-run medians. The v6 figures are historical same-environment measurements recorded for the v6-to-v7 comparison.

| Synthetic input | v6 (ms / tok/s) | v7 (ms / tok/s) | v8 (ms / tok/s) | v9 (ms / tok/s) |
|---:|---:|---:|---:|---:|
| T=273 | 559.80 / 487.7 | 406.80 / 671.1 | 411.96 / 662.7 | 391.30 / 697.7 |
| T=546 | 1,112.40 / 490.9 | 684.30 / 797.9 | 689.13 / 792.3 | 639.83 / 853.4 |
| T=781 | 1,716.60 / 455.0 | 977.50 / 799.0 | 994.24 / 785.5 | 896.54 / 871.1 |
| T=2048 | 5,548.30 / 369.1 | 2,532.40 / 808.7 | 2,615.97 / 782.9 | 2,253.06 / 909.0 |

### v9 release A/B timing

The original and release builds used the same model weights, shader, and settings. Each build ran three times serially in each launch order. T=781 Prefill is host-synchronized wall time, and its 48-layer GPU stage uses GPU-counter timestamps. T=1 and K=5 `--profile` values are host elapsed around GPU submission and completion, averaged across five launches after warmup. The table reports medians with original-build values first and release-build values second. Pooled values use all six runs per build. The observed direction reversed with launch order across all four metrics. Pooled medians are close in these six samples per build. Every run is included.

| Metric | Original → release, n=3 each | Release → original, n=3 each | Pooled, n=6 each |
|---|---:|---:|---:|
| T=781 Prefill wall ms | 903.317 / 924.712 | 923.748 / 908.905 | 913.386 / 913.592 |
| T=781 48-layer GPU ms | 897.436 / 919.261 | 918.232 / 902.989 | 907.588 / 907.695 |
| T=1 backbone `--profile` host ms, LM Head excluded | 34.00 / 35.41 | 35.52 / 33.85 | 35.110 / 34.635 |
| K=5 B+C+D `--profile` host ms | 48.72 / 50.65 | 49.01 / 48.62 | 48.855 / 49.585 |

### Rejected prototypes

- **Direct INT8 NAX path:** dynamic quantization increased end-to-end kernel time by more than 2× in the tested shapes and introduced output differences (maximum absolute error 0.0062–0.0246). The implementation retained the previous path.
- **Adaptive tree verification:** tested branching reduced throughput in the forced-branch Japanese prompt from 54.89 to 41.67 tok/s. The forced straight path also fell from 54.90 to 53.40 tok/s. The shipped verifier uses linear MTP drafts.
- **Higher-bit MTP drafter:** the tested Q8 head increased draft phase time from 5.93 to 8.25 ms, with no repeatable decode gain observed. The default mixed-precision drafter was retained.
- **Earlier tiled FlashAttention candidates:** the first split-half-precision prototype was slower than the reference at 781 tokens (555.3 vs 364.4 ms of attention). A BF16 variant changed the first generated token in one test. These experiments predate the v7 D-Split and v9 NAX implementations and describe prototype kernels.

Other rejected experiments, including Gate/Up fusion, wider NAX tiles, and early NAX attention shapes, are documented in the original engineering record with measured accuracy and timing outcomes. Those prototype results are excluded from release performance claims.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for build, correctness, and pull request guidance.

## License and model terms

The source code in this repository is licensed under the MIT License. See [LICENSE](LICENSE). Model weights retain their own terms. The [Gemma terms](https://gemma.ai/resources/terms/) direct Gemma 4 users to the [Gemma 4 Apache 2.0 terms](https://gemma.ai/resources/apache-2/). The [Jundot model card](https://huggingface.co/Jundot/gemma-4-12B-it-oQ6e-mtp) declares Apache-2.0 for the model and its Google MTP weights. Review the applicable model terms before redistributing model files.

## References

- Model files: [Jundot/gemma-4-12B-it-oQ6e-mtp](https://huggingface.co/Jundot/gemma-4-12B-it-oQ6e-mtp/tree/main)
- Apple: [Metal Performance Primitives Programming Guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)
- Apple: [MacBook Pro technical specifications](https://www.apple.com/macbook-pro/specs/)
- Image processor and multimodal reference implementation: [Hugging Face Transformers Gemma 4 Unified](https://github.com/huggingface/transformers/tree/e5bbd1d6fe33295fa200d34dabfbc20579d249cf/src/transformers/models/gemma4_unified)
- Attention and speculative decoding background: [FlashAttention-2](https://arxiv.org/abs/2307.08691), [SpecInfer](https://arxiv.org/abs/2305.09781)
