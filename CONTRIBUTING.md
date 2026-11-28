# Contributing

Thank you for helping improve m5progemma4 (`m5gemma4`). Contributions should preserve greedy token-ID correctness and keep measurements tied to a clear workload and timing scope.

## Requirements

- Apple silicon with Metal 4.1 and MPP NAX support. The validated target is MacBook Pro `Mac17,9` with M5 Pro.
- macOS 27.0.1 and Xcode 27.2 for reproducing the published measurements.
- Xcode command line tools, `make`, and a compatible Gemma 4 12B Unified `oQ6e` model snapshot. The Hugging Face Hub CLI is needed only to download model files.

The inference executable uses macOS system frameworks for model execution. The Hugging Face Hub CLI downloads model files.

## Build and local checks

From the repository root, run:

```sh
make clean
make
make check-deps
make test
```

`make check-deps` lists linked libraries with `otool -L`. Confirm that the executable links to macOS system frameworks. `make test` runs the built-in three-prompt benchmark and compares baseline with speculative decoding by generated token ID, including EOS when emitted.

For media-path changes, run paired checks on the same image/audio inputs with MTP enabled and disabled. Compare token IDs and EOS, then confirm that the outputs answer the test prompt. Keep test media and downloaded model weights out of commits.

## Correctness expectations

- Preserve greedy output token IDs across baseline and MTP decoding for prompts covered by the change.
- Check repeated runs for deterministic token IDs.
- Exercise boundary shapes affected by a kernel change, including short and long prefill lengths and the relevant KV positions.
- For an attention change, cover causal masks, the 1,024-token sliding window, and same-image bidirectional spans.
- For loader or quantization changes, compare tensor outputs against the established path and verify model-file hashes remain unchanged.
- Record any known mismatch or unsupported input clearly. Assess correctness with the complete token ID sequence and EOS state.

## Performance changes

Before reporting a speedup, name the exact workload, input and generated token counts, timing boundary, device and software versions, temperature or draft settings, and number of repetitions. Report medians from alternating A/B runs when comparing revisions. Keep host wall-clock measurements separate from GPU timestamp breakdowns. Separate Prefill throughput from Decode throughput. Include warm or cold model-load state and memory use when reporting loading measurements.

Use the benchmark runner for performance changes:

```sh
python3 scripts/run_benchmarks.py --quick --json bench_results/quick.json --markdown bench_results/quick.md
python3 scripts/run_benchmarks.py --full --json bench_results/full.json --markdown bench_results/full.md
```

`--quick` runs a short diagnostic pass and `--full` runs the complete measurement set. Preserve the JSON and Markdown outputs with the change report. Use three-run medians for summary claims and describe one-off values as individual observations.

## Pull request checklist

- [ ] The change has a focused description and identifies affected kernels or runtime paths.
- [ ] `make clean` and `make` complete with zero warnings and errors.
- [ ] `make check-deps` shows only intended system dependencies.
- [ ] `make test` passes token-ID comparisons.
- [ ] Relevant multimodal, boundary-shape, and deterministic-output checks pass.
- [ ] Performance claims state their workload, timing scope, hardware, software, and run count.
- [ ] README changes are made in both English and Japanese when user-facing behavior or measured claims change.
- [ ] Model weights, private machine paths, local logs, and unrelated generated files stay out of the pull request.
- [ ] Code changes are licensed under MIT. Model weights retain their own applicable terms.

## Model terms

The repository's MIT license applies to its code. Model weights retain their applicable terms. Review the Gemma 4 Apache 2.0 terms and the model publisher's card before redistributing model files. See the license links in the README.
