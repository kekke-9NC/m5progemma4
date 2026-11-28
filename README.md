# m5progemma4

[English](README.md) | [日本語](README.ja.md)

A from-scratch **C++20 / Objective-C++ + Pure Metal 4.1 + Apple M5 NAX** inference engine for **Gemma 4 12B Unified (`oQ6e`)** on Apple M5 Pro. Zero external ML dependencies — only macOS system frameworks (`Metal`, `MetalPerformancePrimitives`, `ImageIO`, `AVFoundation`).

- **Fast Prefill**: Up to **960 tok/s** (`T=512`), **874 tok/s** (`T=2048`), and **816 tok/s** (`T=4096`) via Direct-A `128×64` NAX GEMM and NAX `32×64` FlashAttention.
- **Lossless Speculative Decode**: Native 4-layer MTP + Wide N-gram Lookup (up to 15 tokens) verified in parallel with Zero-Barrier Split-K SGMM — **100% greedy token-ID exact** across 141/141 verified pairs (`51–131 tok/s`).
- **Native Vision & Audio**: Direct ImageIO / AVFoundation preprocessing, per-attachment bidirectional image masking, up to 8+ images and 30 s audio.
- **Sub-Second Load**: **0.81 s** warm engine load (`1.01 s` including tokenizer + MTP) via 64B-aligned parallel loading and `MTLResidencySet`.

---

## Quick Start

**Requirements**: Apple M5 Pro (Metal 4.1 / MPP NAX), macOS 27+, Xcode Command Line Tools, and Hugging Face CLI (`hf`) for downloading weights.

```sh
git clone https://github.com/kekke-9NC/m5progemma4.git
cd m5progemma4

# Download Gemma 4 12B Unified oQ6e + native MTP weights
hf download Jundot/gemma-4-12B-it-oQ6e-mtp \
  --revision e088e22eb3a2ea6ee6928cbb3c8441e3cd74b0be \
  --local-dir ./model

# Build (zero warnings, macOS frameworks only)
make

# Text generation
./m5gemma4 --prompt "Explain speculative decoding in two sentences."
./m5gemma4 --think --prompt "Work through this step by step: 17 * 19"

# Vision & Audio (repeatable, CLI order preserved)
./m5gemma4 --image photo.png --prompt "Describe the shapes and text."
./m5gemma4 --image a.png --image b.jpg --prompt "Compare the two images."
./m5gemma4 --audio question.wav --max-tokens 64
./m5gemma4 --image slide.heic --audio question.m4a --prompt "Answer the spoken question using the slide."

# Built-in exactness & profiling tools
make test                   # 3-prompt Baseline vs MTP token-ID exactness check
make check-deps             # Verify macOS system frameworks only (otool -L)
./m5gemma4 --roofline       # Measure GPU DRAM copy & NAX GEMM ceilings
./m5gemma4 --profile        # Per-kernel Decode GPU breakdown
./m5gemma4 --profile-prefill 2048
```

Model paths are resolved in order: CLI flags (`--model`, `--mtp`, `--shader`) → env vars (`M5GEMMA4_MODEL_DIR`, `M5GEMMA4_MTP_PATH`, `M5GEMMA4_SHADER_PATH`) → auto-discovery (`./model`, `./weights`, executable dir).

---

## Benchmarks (Apple M5 Pro)

Measured on **MacBook Pro (`Mac17,9`)**, Apple M5 Pro (18-core CPU / 20-core GPU / 64 GiB UMA), macOS 27.0.1, Xcode 27.2. All tables report **3-run medians** across separate engine processes (`121` configs × `3` = `363` runs). Reproduce with:

```sh
python3 scripts/run_benchmarks.py --full --json bench_results/full.json --markdown bench_results/full.md
```

### 1. Hardware Roofline (`--roofline`)

| Microbenchmark | Median | Notes |
|---|---:|---|
| GPU DRAM Copy | **251.45 GB/s** | 1 GiB read+write copy |
| NAX Dense FP16 | **29.43 TFLOPS** | 4096×4096 GEMM |
| NAX Dense BF16 | **28.92 TFLOPS** | 4096×4096 GEMM |
| NAX Dense INT8 | **52.91 TOPS** | 4096×4096 GEMM |
| `T=1` Packed-Weight Rate | **274.52 GB/s** | Combined QKV/O/GeGLU/Down/LM Head |

### 2. Prefill Scaling (`--profile-prefill`)

| Input | Wall (ms) | Prefill (tok/s) | Matmuls (ms) | Attention (ms) | Other (ms) | Attn % | Matmul TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `T=32` | 95.77 | 334.1 | 85.19 | 1.52 | 3.20 | 1.7% | 8.19 |
| `T=64` | 106.19 | 602.7 | 91.46 | 1.51 | 6.03 | 1.6% | 15.26 |
| `T=128` | 173.73 | 736.8 | 155.79 | 3.37 | 8.80 | 2.0% | 17.91 |
| `T=256` | 283.65 | 902.5 | 250.80 | 11.34 | 15.02 | 4.1% | 22.25 |
| `T=273` | 394.74 | 691.6 | 360.92 | 12.43 | 15.47 | 3.2% | 16.49 |
| **`T=512`** | **533.07** | **960.5** | **463.92** | **32.62** | **30.25** | **6.2%** | **24.06** |
| `T=546` | 657.29 | 830.7 | 582.48 | 36.90 | 31.91 | 5.7% | 20.43 |
| `T=781` | 929.06 | 840.6 | 810.37 | 67.06 | 46.37 | 7.3% | 21.01 |
| `T=1024` | 1,106.44 | 925.5 | 925.78 | 107.88 | 65.45 | 9.8% | 24.11 |
| `T=1536` | 1,691.87 | 907.9 | 1,378.28 | 209.21 | 98.32 | 12.4% | 24.29 |
| **`T=2048`** | **2,344.43** | **873.6** | **1,887.10** | **317.38** | **133.71** | **13.6%** | **23.66** |
| `T=3072` | 3,626.12 | 847.2 | 2,833.86 | 586.38 | 199.66 | 16.2% | 23.63 |
| **`T=4096`** | **5,021.53** | **815.7** | **3,842.34** | **900.17** | **272.91** | **18.0%** | **23.24** |

*Note: Single cool-GPU run at `T=2048` reached **2,196 ms (932.6 tok/s)** with `307.3 ms` Attention.*

### 3. Decode Kernel Breakdown & Speculative Scaling (`--profile`)

**Per-kernel breakdown at `pos=64` (`T=1` vs `T=6` Split-K SGMM)**

| Stage (48 Layers) | `T=1` (ms / GB/s) | `T=6` Split-K (ms / GB/s) |
|---|---:|---:|
| QKV proj | 4.60 ms / 271.3 | 5.36 ms / 232.8 |
| O proj | 2.78 ms / 260.3 | 3.38 ms / 214.1 |
| Fused Gate+Up+GeGLU | 16.42 ms / 282.0 | 18.62 ms / 248.7 |
| Down proj | 8.36 ms / 276.9 | 10.64 ms / 217.6 |
| **Full 48L Backbone (no LM)** | **33.99 ms / 262.3** | **40.15 ms / 222.1** |
| LM Head (262K vocab) | 2.95 ms / 277.3 | 3.53 ms / 231.7 |
| Phase B (5× MTP Draft) | — | 5.67 ms (`2.74 ms` 4-bit head) |

**Speculative width scaling (`pos=64`)**

| Draft `K` | Verify `T` | Phase B (ms) | Phase C (ms) | Phase D (ms) | Total `B+C+D` (ms) | Upper Bound (tok/s) | Lookup `C+D` Upper (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 1.30 | 39.61 | 3.43 | 44.31 | 45.1 | 46.5 |
| 3 | 4 | 3.49 | 40.20 | 3.50 | 47.44 | 84.3 | 91.5 |
| 5 | 6 | 5.88 | 40.00 | 3.49 | 49.37 | 121.5 | 138.0 |
| 7 | 8 | 8.24 | 40.27 | 3.47 | 51.82 | 154.4 | 182.5 |
| 11* | 12 | 12.50 | 60.45 | 5.18 | 77.99 | 153.9 | 182.8 |
| 15* | 16 | 16.83 | 63.05 | 5.44 | 85.32 | 187.5 | 233.6 |

*\*`K=11/15` are wide verification paths used by Wide N-gram Lookup (MTP drafts up to `K=7`).*

**Context length impact (`K=5, T=6`)**

| KV Position | `T=1` Backbone+LM (ms) | `B+C+D` (ms) | `C+D` (ms) |
|---:|---:|---:|---:|
| 64 | 36.83 | 49.65 | 43.70 |
| 512 | 41.39 | 56.04 | 48.54 |
| 1024 | 45.05 | 64.03 | 54.71 |
| 2048 | 47.43 | 68.26 | 57.65 |
| 3072 | 49.35 | 74.09 | 62.13 |

### 4. Text Generation (Lossless Greedy & Sampling)

Every speculative Greedy row matched `--no-mtp` **3/3 runs token-for-token** (including EOS; `96/96` text pairs total).

| Workload | Prompt | Prefill (ms) | `--no-mtp` | `default` | `--mtp-q4` | `--draft-k 7` | tok/step (def) | Match % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Japanese technical | 41 | 95.2 | 25.70 | **48.74** | 45.82 | **51.25** | 2.78 | 40.8% |
| C++20 code gen | 43 | 95.5 | 25.37 | **58.92** | 59.83 | **61.81** | 3.46 | 50.5% |
| Japanese long summary | 781 | 952.3 | 21.78 | **70.41** | **71.39** | 68.78 | 5.14 | 70.7% |
| English technical | 41 | 94.4 | 25.34 | **51.78** | 52.82 | **53.78** | 3.06 | 46.2% |
| Python algorithms | 29 | 92.5 | 25.21 | **61.39** | **65.08** | 64.16 | 3.62 | 53.3% |
| RingBuffer code edit | 265 | 389.8 | 24.10 | **115.77** | 119.34 | **127.25** | 8.29 | 77.4% |
| JSON extraction | 106 | 161.8 | 25.18 | **130.68** | 130.11 | **130.87** | 7.47 | 93.9% |
| Japanese `--think` | 43 | 96.0 | 25.77 | **62.48** | **66.09** | 65.92 | 3.53 | 51.4% |
| English sampling (`T=0.7`) | 41 | 94.8 | 25.12 | 25.17 | 25.08 | 25.07 | 1.00 | N/A |

*Units: Decode `tok/s`. RingBuffer used 12 Lookup steps (8 wide steps); standalone verbatim RingBuffer copy reaches `170+ tok/s`.*

### 5. Multimodal (Vision, Audio & Mixed)

All `45/45` paired Greedy runs matched `--no-mtp` **100% token-for-token**.

| Case | Attachments | Soft Tokens | CPU Prep (ms) | GPU Encode (ms) | Prefill (ms) | `--no-mtp` | `default` | Exact IDs |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Square image | 384×384 | 256 | 8.45 | 10.29 | 390.7 | 17.31 | **38.99** | 3/3 |
| Wide 16:9 image | 1920×1080 | 264 | 23.09 | 11.10 | 392.0 | 17.22 | **37.68** | 3/3 |
| Tall 9:16 image* | 1080×1920 | 264 | 22.59 | 10.43 | 386.7 | 17.21 | **19.75** | 3/3 |
| 4K image | 3840×2160 | 264 | 68.26 | 11.45 | 388.1 | 17.20 | **38.34** | 3/3 |
| 2 images | 384×384 ×2 | 512 | 13.08 | 15.02 | 636.2 | 16.32 | **34.39** | 3/3 |
| 4 images | 384×384 ×4 | 1,024 | 21.32 | 21.74 | 1,201.2 | 14.38 | **30.95** | 3/3 |
| 8 images | 384×384 ×8 | 2,048 | 38.74 | 31.87 | 2,342.2 | 14.05 | **28.24** | 3/3 |
| English audio (3.4 s) | WAV | 85 | 4.69 | 2.25 | 160.8 | 22.77 | **59.37** | 3/3 |
| English audio (9.7 s) | WAV | 243 | 5.45 | 2.64 | 384.2 | 13.02 | **19.05** | 3/3 |
| English audio (25.7 s) | WAV | 642 | 6.91 | 3.41 | 764.4 | 11.60 | **16.58** | 3/3 |
| Japanese audio (4.3 s)** | WAV | 107 | 5.31 | 2.43 | 260.1 | — | — | 3/3 |
| Image + EN audio | 1 img + 4.8 s | 377 | 10.52 | 11.46 | 498.9 | 20.63 | **53.88** | 3/3 |
| 2 Images + JP audio | 2 img + 4.3 s | 619 | 14.85 | 18.86 | 775.2 | 20.80 | **40.40** | 3/3 |

*\*Tall image misread `ORBIT7` as `ORBIT?` identically in both modes (3/3 exact parity). \*\*Japanese audio answered `東京` in 1 Prefill token (0 decode steps).*

### 6. Startup & Memory Footprint

| Config (warm / process-primed) | Engine Load | Tokenizer | MTP Quantize | Combined | KV Cache | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `max-seq 2048` (`--no-mtp`) | 823 ms | 153 ms | — | **951 ms** | 672 MiB | 13.57 GiB |
| `max-seq 4096` (`default`) | 815 ms | 137 ms | 58 ms | **1,012 ms** | 1,344 MiB | 13.57 GiB |
| `max-seq 4096` + Media (`default`) | 853 ms | 126 ms | 58 ms | **1,040 ms** | 1,344 MiB | 13.72 GiB |

*Media tensors (80.42 MiB) load on demand only when `--image` or `--audio` is passed. Max observed RSS across all 363 runs: `13.78 GiB`.*

### 7. Version Progression (`v1 → v9`) & LM Studio Reference

| Metric | LM Studio (MLX) | `v1` | `v5` | `v6` | `v7` | `v8` | **`v9`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warm Model Load | 12.82 s | 7.44 s | 0.95 s | 0.80 s | 0.85 s | 0.86 s | **0.81 s** |
| Short TTFT | 2,418 ms | 299 ms | 105 ms | 105 ms | 88 ms | 85 ms | **85–95 ms** |
| Prefill `T=781` (ms / tok/s) | — | — | 1,775 / 440 | 1,717 / 455 | 978 / 799 | 994 / 786 | **897 / 871** |
| Prefill `T=2048` (ms / tok/s) | — | — | — | 5,548 / 369 | 2,532 / 809 | 2,616 / 783 | **2,253 / 909** |
| Decode (Typical / Peak) | 30.5 tok/s | 20.9 | 51–88 | 55–135 | 55–153 | 55–178 | **51–131+ (170+)** |

---

## Architecture Highlights

- **Decode (`T=1`)**: Coalesced `uint4` group-64 4/6/8-bit QMV with hardware bit extraction (~99% of GPU DRAM bandwidth).
- **Speculative Verification (`T=2..16`)**: Zero-barrier in-threadgroup Split-K `simdgroup_half8x8` SGMM (4 simdgroups split `K`, direct `device half*` loads, fused dual-staged Gate+Up+GeGLU, batched 262K LM Head).
- **Drafting**: Native 4-layer Gemma 4 MTP (4-bit head+MLP / 8-bit attn, sharing backbone layer 46/47 KV cache, single `MTL4CommandBuffer`, `O(1)` KV rollback) + 12-ID N-gram Lookup with wide verification up to 15 tokens.
- **Prefill (`T > 8`)**: Direct-A `128×64×64` NAX `matmul2d` with double-buffered weight tiles (`Bt[2]`) + **NAX `32×64` FlashAttention** (`T ≥ 64`) keeping `cO` in NAX registers with causal, 1,024-token sliding window, and per-image bidirectional masking.
- **Loader**: 8-thread 64B-aligned parallel `pread` directly into Metal shared arenas registered with `MTLResidencySet`.

---

## CLI Options

| Flag | Description |
|---|---|
| `--model <dir>` / `--mtp <file>` / `--shader <file>` | Override model, MTP weights, or Metal shader path |
| `--prompt <text>` / `--image <file>` / `--audio <file>` | Prompt and repeatable media attachments |
| `--max-tokens <n>` / `--max-seq <n>` | Output limit (default `128`) and sequence limit (default `4096`) |
| `--temp <f>` / `--top-p <f>` / `--think` | Sampling (`0` = greedy + MTP) and Gemma 4 thinking mode |
| `--no-mtp` / `--no-ngram` / `--mtp-q4` / `--draft-k <1..7>` | Speculative decoding controls (`0` = adaptive 3–7) |
| `--bench` / `--profile` / `--profile-pos <n>` / `--profile-prefill <n>` / `--roofline` / `--metrics` | Verification, profiling, and JSON telemetry |

---

## License

- **Code**: MIT License ([LICENSE](LICENSE)). See [CONTRIBUTING.md](CONTRIBUTING.md) for PR guidelines.
- **Model Weights**: Governed by the [Gemma 4 Apache 2.0 terms](https://gemma.ai/resources/apache-2/) and the [Jundot/gemma-4-12B-it-oQ6e-mtp](https://huggingface.co/Jundot/gemma-4-12B-it-oQ6e-mtp) model card.
