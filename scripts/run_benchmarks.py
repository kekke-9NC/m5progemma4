#!/usr/bin/env python3
"""Run the m5gemma4 v9 benchmark matrix using Python and macOS system tools."""

import argparse
import fnmatch
import hashlib
import json
import os
import re
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS_PREFIX = "[M5GEMMA4_METRICS] "
PREFILL_SIZES = (32, 64, 128, 256, 273, 512, 546, 781, 1024, 1536, 2048, 3072, 4096)
DRAFT_SIZES = (1, 3, 5, 7, 11, 15)
POSITIONS = (64, 512, 1024, 2048, 3072)
VARIANTS = {
    "no-mtp": ("--no-mtp",),
    "no-ngram": ("--no-ngram",),
    "default": (),
    "mtp-q4": ("--mtp-q4",),
    "k7": ("--draft-k", "7"),
}
GROUPS = ("prefill", "decode", "verification", "position", "text", "media", "load", "roofline")
NUM = r"([\d.]+)"
PREFILL_LINE = re.compile(
    rf"\[GPU timestamp prefill\] T=(\d+) wall={NUM} ms \({NUM} tok/s\) \| "
    rf"48L GPU: Matmuls={NUM} ms Attention={NUM} ms Other={NUM} ms Total={NUM} ms"
)
PROFILE_LINE = re.compile(rf"^[ \t]+(.+?):[ \t]*{NUM} ms[ \t]*$", re.MULTILINE)

JP_TECH = "Apple SiliconのユニファイドメモリとMetal 4におけるLLM推論最適化の要点を、技術的に詳しく解説してください。"
CPP = "C++20でスレッドセーフなリングバッファ（固定サイズ、push/pop対応）を簡潔に実装してください。"
LONG_JP = "以下の文章を要約してください。\n" + (
    "Apple M5 ProはユニファイドメモリとMetal 4のNeural Acceleratorを活用することで、"
    "ローカル環境でも大規模言語モデルのプレフィルとデコードを高速に実行できます。"
) * 20
EN_TECH = ("Explain how unified memory, memory bandwidth, and tiled matrix multiplication affect "
           "prefill and token-by-token decoding in a local language model.")
RING_SOURCE = """template<class T, std::size_t N>
class RingBuffer {
    std::array<T, N> buffer_{};
    std::size_t read_ = 0, write_ = 0, size_ = 0;
    mutable std::mutex mutex_;
public:
    bool push(T value) {
        std::lock_guard lock(mutex_);
        if (size_ == N) return false;
        buffer_[write_] = std::move(value);
        write_ = (write_ + 1) % N;
        ++size_;
        return true;
    }
    std::optional<T> pop() {
        std::lock_guard lock(mutex_);
        if (size_ == 0) return std::nullopt;
        T value = std::move(buffer_[read_]);
        read_ = (read_ + 1) % N;
        --size_;
        return value;
    }
};"""
TEXT_WORKLOADS = (
    ("jp-technical", JP_TECH, 128, ()),
    ("cpp20", CPP, 160, ()),
    ("jp-long-summary", LONG_JP, 96, ()),
    ("en-technical", EN_TECH, 200, ()),
    ("python-algorithms", "Implement Dijkstra's shortest path in Python with heapq and explain its time complexity.",
     200, ()),
    ("ringbuffer-edit", "Copy this C++20 class, changing only read_ and write_ to head_ and tail_. "
     "Output the full changed class without commentary.\n\n" + RING_SOURCE, 200, ()),
    ("json-extraction", "Extract names, dates and amounts as a JSON array with keys name, date, and amount. "
     "Return JSON only. Aiko Tanaka paid 120.50 on 2026-04-18. Jordan Li paid 17.05 on 2026-04-21. "
     "On 2026-04-26, Ana Martinez paid 403.90.", 160, ()),
    ("jp-technical-think", JP_TECH, 128, ("--think",)),
    ("en-technical-sampling", EN_TECH, 200, ("--temp", "0.7", "--top-p", "0.95")),
)

IMAGE_CASES = {
    "@square": (384, 384, "ORBIT7", (30, 158, 80), "triangle"),
    "@second": (384, 384, "NOVA4", (40, 110, 220), "circle"),
    "@wide": (1920, 1080, "ORBIT7", (30, 158, 80), "triangle"),
    "@tall": (1080, 1920, "ORBIT7", (30, 158, 80), "triangle"),
    "@4k": (3840, 2160, "ORBIT7", (30, 158, 80), "triangle"),
}
AUDIO_CASES = {
    "@en-short": ("Samantha", "The answer digits are three and seven. Three, seven. Thirty-seven.", 145),
    "@en-three-seconds": ("Samantha", "The answer digits are three and seven. Three, seven.", 160),
    "@en-medium": ("Samantha", "For this speech recognition test, please listen carefully to the entire sentence "
                   "before you answer. The answer digits are three and seven. Together they make thirty-seven.", 155),
    "@en-long": ("Samantha", "This recording accompanies a benchmark for a local audio language model. Please "
                 "listen to the whole recording before writing your answer. The question asks for one number. In "
                 "the classroom, the teacher writes the number on the board and asks everyone to write it down. "
                 "Take your time, and make sure that you listen for both digits before giving your final answer. "
                 "The answer digits are three and seven. Together they make thirty-seven.", 145),
    "@jp": ("Kyoko", "日本の首都を答えてください。答えは東京です。", 155),
}
IMAGE_PROMPT = "Read the code written below the shape. Return the code only."
EN_AUDIO_PROMPT = "Transcribe the answer digits spoken in the audio. Return the two digits together."
JP_AUDIO_PROMPT = "音声の中で答えとして言われた都市名だけを日本語で書いてください。"


def media_workloads():
    sizes = [(f"image-{name[1:]}", (name,), IMAGE_PROMPT, ("ORBIT7",))
             for name in ("@square", "@wide", "@tall", "@4k")]
    counts = [(f"images-{count}", ("@square",) * count, IMAGE_PROMPT, ("ORBIT7",))
              for count in (1, 2, 4, 8)]
    audio = [(f"audio-{name[1:]}", (name,), EN_AUDIO_PROMPT, ("37",))
             for name in ("@en-short", "@en-three-seconds", "@en-medium", "@en-long")]
    return sizes + counts + audio + [
        ("audio-jp", ("@jp",), JP_AUDIO_PROMPT, ("東京",)),
        ("image-en-audio", ("@square", "@en-short"),
         "Read the black code printed below the green triangle. Transcribe the two answer digits from the audio. "
         "Write one line in plain text, with the printed code first, a comma, and the two spoken digits together.",
         ("ORBIT7", "37")),
        ("two-images-jp-audio", ("@square", "@second", "@jp"),
         "三角形の下の黒い英数字、円の下の黒い英数字、音声の中の都市名を、この順にカンマで区切って1行で書いてください。説明は不要です。",
         ("ORBIT7", "NOVA4", "東京")),
    ]


def attachment_arguments(names):
    return tuple(item for name in names for item in ("--image" if name in IMAGE_CASES else "--audio", name))


GLYPHS = {
    "O": (14, 17, 17, 17, 17, 17, 14), "R": (30, 17, 17, 30, 20, 18, 17),
    "B": (30, 17, 17, 30, 17, 17, 30), "I": (31, 4, 4, 4, 4, 4, 31),
    "T": (31, 4, 4, 4, 4, 4, 4), "7": (31, 1, 2, 4, 8, 8, 8),
    "N": (17, 25, 25, 21, 19, 19, 17), "V": (17, 17, 17, 17, 17, 10, 4),
    "A": (14, 17, 17, 31, 17, 17, 17), "4": (2, 6, 10, 18, 31, 2, 2),
}


def png_chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def write_png(path, width, height, code, color, shape):
    unit = min(width, height)
    center = width // 2
    shape_top, shape_height = height // 2 - unit // 3, unit // 2
    font_scale = max(1, unit // 60)
    text_x = center - (6 * len(code) - 1) * font_scale // 2
    text_top = height // 2 + unit // 4
    paper = b"\xff\xff\xff"
    ink = b"\x12\x12\x12"
    color = bytes(color)
    compressor = zlib.compressobj()
    chunks = []
    for y in range(height):
        row = bytearray(paper * width)
        relative_y = y - shape_top
        if 0 <= relative_y < shape_height:
            if shape == "triangle":
                radius = relative_y // 2
            else:
                half = shape_height / 2
                radius = int(max(0, half * half - (relative_y - half) ** 2) ** 0.5)
            row[3 * (center - radius):3 * (center + radius + 1)] = color * (2 * radius + 1)
        glyph_row = (y - text_top) // font_scale
        if 0 <= glyph_row < 7:
            for index, char in enumerate(code):
                mask = GLYPHS[char][glyph_row]
                for bit in range(5):
                    if mask & (1 << (4 - bit)):
                        x = text_x + (6 * index + bit) * font_scale
                        row[3 * x:3 * (x + font_scale)] = ink * font_scale
        chunks.append(compressor.compress(b"\x00" + row))
    chunks.append(compressor.flush())
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + png_chunk(b"IDAT", b"".join(chunks)) + png_chunk(b"IEND", b""))


def say_wav(path, voice, text, rate):
    say = ["/usr/bin/say", "-v", voice, "-r", str(rate)]
    wav = subprocess.run([*say, "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(path), text],
                         capture_output=True)
    if wav.returncode:
        aiff = path.with_suffix(".aiff")
        subprocess.run([*say, "-o", str(aiff), text], capture_output=True, check=True)
        subprocess.run(["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(path)],
                       capture_output=True, check=True)
        aiff.unlink()
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def create_fixture(directory, name):
    if name in IMAGE_CASES:
        width, height, code, color, shape = IMAGE_CASES[name]
        path = directory / (name[1:] + ".png")
        write_png(path, width, height, code, color, shape)
        return path, {"fixture": name[1:], "kind": "image", "width": width, "height": height}
    voice, text, rate = AUDIO_CASES[name]
    path = directory / (name[1:] + ".wav")
    seconds = say_wav(path, voice, text, rate)
    if name == "@en-long" and not 25 <= seconds <= 30:
        path.unlink()
        seconds = say_wav(path, voice, text, round(rate * seconds / 27.5))
        if not 25 <= seconds <= 30:
            raise ValueError(f"The English long audio was {seconds:.2f} seconds; expected 25–30 seconds")
    return path, {"fixture": name[1:], "kind": "audio", "seconds": seconds, "voice": voice}


@dataclass(frozen=True)
class Case:
    group: str
    name: str
    variant: str
    arguments: tuple
    metadata: dict

    @property
    def key(self):
        return f"{self.group}/{self.name}/{self.variant}"


def make_cases(quick):
    cases = [
        Case("prefill", f"T{count}", "default", ("--profile-prefill", str(count)), {"T": count})
        for count in ((64, 273) if quick else PREFILL_SIZES)
    ]
    cases.append(Case("decode", "per-kernel", "default", ("--profile",), {"K": 5, "position": 64}))
    if not quick:
        cases.extend(
            Case("verification", f"K{k}", "default", ("--profile", "--draft-k", str(k)),
                 {"K": k, "position": 64}) for k in DRAFT_SIZES
        )
        cases.extend(
            Case("position", f"pos{pos}", "default", ("--profile", "--profile-pos", str(pos)),
                 {"K": 5, "position": pos}) for pos in POSITIONS
        )
    for name, prompt, limit, options in TEXT_WORKLOADS[:1] if quick else TEXT_WORKLOADS:
        settings = {"max_tokens": limit, "think": "--think" in options, "sampling": "--temp" in options}
        if name == "jp-long-summary":
            settings["expected_prompt_tokens"] = 781
        if settings["sampling"]:
            settings["rng_seed"] = "0x9E3779B97F4A7C15"
        for variant in ("no-mtp", "default") if quick else VARIANTS:
            cases.append(Case("text", name, variant, ("--prompt", prompt, "--max-tokens", str(limit), *options),
                              settings))
    for name, attachments, prompt, expected in media_workloads():
        if quick and name not in {"image-square", "audio-en-short"}:
            continue
        for variant in ("no-mtp", "default"):
            limit = 64 if name in {"image-en-audio", "two-images-jp-audio"} else 28
            cases.append(Case("media", name, variant,
                              ("--prompt", prompt, "--max-tokens", str(limit), "--max-seq", "4096",
                               *attachment_arguments(attachments)),
                              {"attachments": attachments, "expected_output": expected}))
    load_cases = (("baseline", "no-mtp", 4096), ("adaptive", "default", 4096))
    if not quick:
        load_cases += (("all-q4", "mtp-q4", 4096), ("adaptive", "default", 2048),
                       ("baseline", "no-mtp", 2048), ("all-q4", "mtp-q4", 2048))
    for label, variant, max_seq in load_cases:
        cases.append(Case("load", f"{label}-{max_seq}", variant,
                          ("--max-seq", str(max_seq), "--max-tokens", "1"), {"max_seq": max_seq}))
    if not quick:
        for max_seq in (2048, 4096):
            for variant in ("no-mtp", "default"):
                cases.append(Case("load", f"media-{max_seq}", variant,
                                  ("--max-seq", str(max_seq), "--max-tokens", "1", "--prompt", IMAGE_PROMPT,
                                   *attachment_arguments(("@square", "@en-short"))),
                                  {"max_seq": max_seq, "attachments": ("@square", "@en-short")}))
        startup = [case for case in cases if case.group == "load"]
        cases.extend(Case(case.group, f"{case.name}-warm", case.variant, case.arguments,
                          {**case.metadata, "cache": "process-primed"}) for case in startup)
        cases.append(Case("roofline", "gpu-microbench", "default", ("--roofline",), {}))
    return cases


def command_text(args):
    return subprocess.check_output(args, text=True).strip()


def hardware():
    gpu = json.loads(command_text(("/usr/sbin/system_profiler", "SPDisplaysDataType", "-json")))
    gpu = gpu.get("SPDisplaysDataType", [{}])[0]
    return {
        "machine": command_text(("/usr/sbin/sysctl", "-n", "hw.model")),
        "chip": command_text(("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")),
        "memory_bytes": int(command_text(("/usr/sbin/sysctl", "-n", "hw.memsize"))),
        "cpu_cores": int(command_text(("/usr/sbin/sysctl", "-n", "hw.ncpu"))),
        "gpu_cores": int(gpu["sppci_cores"]) if "sppci_cores" in gpu else None,
        "macos": command_text(("/usr/bin/sw_vers", "-productVersion")),
        "macos_build": command_text(("/usr/bin/sw_vers", "-buildVersion")),
    }


def parse_prefill(output):
    match = PREFILL_LINE.search(output)
    if not match:
        raise ValueError("Prefill profile output is missing")
    count = int(match[1])
    wall, _, matmul, attention, other, total = map(float, match.groups()[1:])
    return {
        "T": count, "wall_ms": wall, "tok_s": count * 1000 / wall, "matmul_ms": matmul,
        "attention_ms": attention, "other_ms": other, "gpu_backbone_ms": total,
        "attention_pct": 100 * attention / total, "matmul_tflops": 2 * 10.90e9 * count / (matmul / 1000) / 1e12,
    }


def parse_profile(output, metadata, payload):
    breakdown = output.partition("=== GPU Breakdown:")[2]
    kernels = {label.strip(): float(value) for label, value in PROFILE_LINE.findall(breakdown)}
    b = kernels.get("Phase B: K x MTP Draft (4L + 4b Head)")
    c = kernels["Phase C: FULL 48L Backbone (SplitK)"]
    d = kernels["Phase D: Batched SplitK-SGMM LM Head"]
    t = metadata["K"] + 1
    verify_sum = c + d
    total = (b or 0) + verify_sum
    labels_to_bytes = {
        "48L QKV proj (T=1)": "qkv_bytes", "48L O proj (T=1)": "o_bytes",
        "48L Fused Gate+Up+GeGLU (T=1)": "gate_up_bytes", "48L Down proj (T=1)": "down_bytes",
        "LM Head 262K (T=1)": "lm_head_bytes", "Phase C: 48L QKV proj (SplitK-SGMM)": "qkv_bytes",
        "Phase C: 48L O proj (SplitK-SGMM)": "o_bytes", "Phase C: 48L Fused SplitK-GeGLU": "gate_up_bytes",
        "Phase C: 48L Down proj (SplitK-SGMM)": "down_bytes", "Phase D: Batched SplitK-SGMM LM Head": "lm_head_bytes",
    }
    bytes_read = {label: payload[key] for label, key in labels_to_bytes.items()}
    bytes_read["FULL 48L Backbone (T=1, no LM)"] = sum(payload[key] for key in
        ("qkv_bytes", "o_bytes", "gate_up_bytes", "down_bytes"))
    bytes_read["Phase C: FULL 48L Backbone (SplitK)"] = bytes_read["FULL 48L Backbone (T=1, no LM)"]
    return {
        "K": metadata["K"], "T": t, "position": metadata["position"],
        "t1_backbone_ms": kernels["FULL 48L Backbone (T=1, no LM)"],
        "t1_lm_head_ms": kernels["LM Head 262K (T=1)"],
        "phase_b_ms": b, "phase_c_ms": c, "phase_d_ms": d,
        "phase_bcd_ms": total, "phase_cd_ms": verify_sum,
        "tokens_upper_bound": t, "bcd_upper_bound_tps": 1000 * t / total,
        "lookup_cd_upper_bound_tps": 1000 * t / verify_sum,
        "kernels_ms": kernels, "kernel_payload_bytes": bytes_read,
        "kernel_payload_gb_s": {label: count / kernels[label] / 1e6 for label, count in bytes_read.items()},
    }


def generation_metrics(record):
    steps = record["steps"]
    drafted = record["drafted_tokens"]
    record["tokens_per_step"] = record["accepted_tokens"] / steps if steps else None
    record["draft_match_pct"] = 100 * (record["accepted_tokens"] - steps) / drafted if drafted else None
    return record


def parse_metrics(output, case):
    records = [json.loads(line[len(METRICS_PREFIX):]) for line in output.split("\n")
               if line.startswith(METRICS_PREFIX)]
    if case.group == "roofline":
        record = next((row for row in records if row["type"] == "roofline"), None)
        if record is None:
            raise ValueError("Engine did not emit roofline metrics")
        return {"roofline": record}
    load = next((row for row in records if row["type"] == "load"), None)
    if load is None:
        raise ValueError("Engine did not emit load metrics")
    if case.group != "prefill" and case.variant != "no-mtp" and not load["mtp_loaded"]:
        raise ValueError("MTP weights were not loaded. Set --mtp or M5GEMMA4_MTP_PATH.")
    load["combined_startup_ms"] = load["load_ms"] + load["tokenizer_ms"] + load["mtp_ms"]
    result = {"load": load}
    if case.group == "prefill":
        result["prefill"] = parse_prefill(output)
        recovery = next((row for row in records if row["type"] == "prefill_recovery"), {})
        result["prefill"]["prefill_retries"] = recovery.get("prefill_retries", 0)
        result["prefill"]["prefill_recovery_ms"] = recovery.get("prefill_recovery_ms", 0.0)
    elif case.group in {"decode", "verification", "position"}:
        payload = next((row for row in records if row["type"] == "profile"), None)
        if payload is None:
            raise ValueError("Engine did not emit profile weight payload metrics")
        result["profile"] = parse_profile(output, case.metadata, payload)
    else:
        record = next((row for row in records if row["type"] == "generation"), None)
        if record is None:
            raise ValueError("Engine did not emit generation metrics")
        expected_tokens = case.metadata.get("expected_prompt_tokens")
        if expected_tokens and record["prompt_tokens"] != expected_tokens:
            raise ValueError(f"Expected {expected_tokens} prompt tokens, got {record['prompt_tokens']}")
        result["generation"] = generation_metrics(record)
        expected = case.metadata.get("expected_output")
        if expected:
            text = unicodedata.normalize("NFKC", record["text"]).upper()
            compact = re.sub(r"\s+", "", text)
            result["semantic_pass"] = all(
                re.search(rf"(?<!\d){term}(?!\d)", text) if term.isdecimal() else term in compact
                for term in expected
            )
    return result


def run_timed_process(command, timeout):
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True) as proc:
        try:
            output, errors = proc.communicate(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
    return proc.returncode, output.decode("utf-8", errors="replace"), errors.decode("utf-8", errors="replace")


def run_case(case, args, engine, fixtures):
    options = ["--metrics"]
    for flag in ("model", "mtp", "shader"):
        override = getattr(args, flag)
        if override is not None:
            options.extend((f"--{flag}", str(override)))
    case_args = [str(fixtures[item][0]) if item in fixtures else item for item in case.arguments]
    command = ["/usr/bin/time", "-l", str(engine), *options, *VARIANTS[case.variant], *case_args]
    start = time.monotonic()
    returncode, output, errors = run_timed_process(command, args.timeout)
    elapsed = time.monotonic() - start
    diagnostics = [line for line in errors.splitlines() if line.startswith(("Prefill discarded", "FATAL:"))]
    if returncode:
        details = " | ".join(diagnostics) or next(iter(errors.splitlines()), "no diagnostic")
        raise ValueError(f"Engine exited {returncode}: {details}")
    rss = re.search(r"^\s*(\d+)\s+maximum resident set size\s*$", errors, re.MULTILINE)
    if not rss:
        raise ValueError("macOS time -l did not report peak RSS")
    result = {
        "process_wall_s": elapsed, "peak_rss_bytes": int(rss[1]),
        **({"fixtures": [fixtures[name][1] for name in case.metadata["attachments"]]}
           if "attachments" in case.metadata else {}),
        **parse_metrics(output, case),
    }
    if diagnostics:
        result["diagnostics"] = [redact(message, args, None) for message in diagnostics]
    return result


def medians(values):
    """Summarize numeric fields while retaining raw values and token IDs per process."""
    result = {}
    for key, value in values[0].items():
        if any(key not in row for row in values):
            continue
        items = [row[key] for row in values]
        if isinstance(value, dict):
            result[key] = medians(items)
        elif all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in items):
            result[key] = statistics.median(items)
        elif key in {"media", "fixtures"} and all(isinstance(item, list) and len(item) == len(value) for item in items):
            result[key] = [medians([item[index] for item in items]) for index in range(len(value))]
        elif key not in {"token_ids", "text"} and all(item == value for item in items):
            result[key] = value
    return result


def summarize(runs):
    groups = {}
    for row in runs:
        groups.setdefault(row["key"], []).append(row)
    summary = []
    baselines = {(row["group"], row["name"], row["repeat"]): row for row in runs
                 if row["variant"] == "no-mtp" and "measurement" in row}
    for rows in groups.values():
        first = rows[0]
        successful = [row["measurement"] for row in rows if "measurement" in row]
        item = {key: first[key] for key in ("key", "group", "name", "variant", "metadata")}
        item.update(samples=len(successful), failed=len(rows) - len(successful))
        if successful:
            item["median"] = medians(successful)
        if item["group"] in {"text", "media"}:
            tokens = [result["generation"]["token_ids"] for result in successful]
            if tokens:
                item["stable_token_ids"] = all(ids == tokens[0] for ids in tokens)
            pairs = []
            for row in rows:
                baseline = baselines.get((row["group"], row["name"], row["repeat"]))
                if (baseline and row["variant"] != "no-mtp" and "measurement" in row and
                        all(baseline.get(key) == row.get(key) for key in ("engine_sha256", "script_sha256", "inputs"))):
                    ids = row["measurement"]["generation"]["token_ids"]
                    pairs.append(ids == baseline["measurement"]["generation"]["token_ids"])
            if item["metadata"].get("sampling"):
                item["exact_token_ids"] = {"mode": "sampling_not_applicable"}
            elif pairs:
                item["exact_token_ids"] = {"mode": "greedy", "matched": sum(pairs), "compared": len(pairs)}
            if item["group"] == "media" and successful:
                item["semantic"] = {"passed": sum(result["semantic_pass"] for result in successful),
                                    "compared": len(successful)}
        summary.append(item)
    return summary


def md_table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def exact_display(row):
    exact = row.get("exact_token_ids")
    if exact and exact["mode"] == "sampling_not_applicable":
        return "N/A"
    return f'{exact["matched"]}/{exact["compared"]}' if exact else "—"


def markdown(report):
    hw = report["hardware"]
    lines = ["# m5gemma4 v9 benchmarks", "",
             f'{hw["machine"]} · {hw["chip"]} · macOS {hw["macos"]} ({hw["macos_build"]}) · '
             f'{hw["cpu_cores"]} CPU cores · {hw["gpu_cores"]} GPU cores · '
             f'{hw["memory_bytes"] / 2**30:g} GiB unified memory', "",
             "Each sample is a separate engine process. Samples ran serially and tables use medians. "
             "The filesystem and Metal caches were left to macOS. Peak RSS comes from macOS `time -l`.", ""]
    summary = report["summary"]
    roofline = [row for row in summary if row["group"] == "roofline" and row["samples"]]
    if roofline:
        lines += ["## GPU microbenchmark roofline", ""]
        lines += md_table(("n", "DRAM GB/s", "NAX FP16 TFLOPS", "NAX BF16 TFLOPS", "NAX INT8 TOPS"),
                          [(row["samples"], *(number(metrics.get(key)) for key in
                            ("dram_gb_s", "fp16_tflops", "bf16_tflops", "int8_tops")))
                           for row in roofline for metrics in [row["median"]["roofline"]]])
        lines += ["", "These are measured microbenchmarks. The JSON includes the method and any unavailable result.", ""]
    prefill = [row for row in summary if row["group"] == "prefill" and row["samples"]]
    if prefill:
        lines += ["## Synthetic prefill", ""]
        lines += md_table(("T", "n", "Wall ms", "tok/s", "Matmul ms", "Attention ms", "Other ms",
                           "Attention % of GPU", "Matmul TFLOPS"),
                          [(p["T"], row["samples"], *(number(p[key]) for key in
                            ("wall_ms", "tok_s", "matmul_ms", "attention_ms", "other_ms", "attention_pct", "matmul_tflops")))
                           for row in prefill for p in [row["median"]["prefill"]]])
        lines += ["", "Matmul TFLOPS uses `2 × 10.90e9 × T / matmul_seconds / 1e12`. "
                  "Attention share uses the 48-layer GPU backbone duration.", ""]
    for group, heading in (("decode", "Decode kernels"), ("verification", "Draft verification"),
                           ("position", "KV position sweep")):
        rows = [row for row in summary if row["group"] == group and row["samples"]]
        if not rows:
            continue
        lines += [f"## {heading}", ""]
        if group == "decode":
            for row in rows:
                profile = row["median"]["profile"]
                lines += md_table(("Kernel group", "Median ms", "Packed weight GB/s"),
                                  [(label, number(value), number(profile["kernel_payload_gb_s"].get(label)))
                                   for label, value in profile["kernels_ms"].items()]) + [""]
            lines += ["Packed weight GB/s divides packed weight, scale and bias bytes by the timed group. "
                      "The numerator excludes activation and KV traffic.", ""]
        lines += md_table(("Position", "K", "T / bound", "n", "T=1 48L ms", "B ms", "C / 48L ms", "D ms",
                           "B+C+D ms", "B+C+D upper tok/s", "C+D ms", "C+D upper tok/s"),
                          [(p["position"], p["K"], p["T"], row["samples"],
                            *(number(p[key]) for key in ("t1_backbone_ms", "phase_b_ms", "phase_c_ms",
                              "phase_d_ms", "phase_bcd_ms", "bcd_upper_bound_tps", "phase_cd_ms",
                              "lookup_cd_upper_bound_tps")))
                           for row in rows for p in [row["median"]["profile"]]])
        lines += ["", "B is a synthetic draft dispatch series. Production MTP uses up to seven drafts. "
                  "Wide lookup supplies candidates to C and D, so the C+D column excludes draft work. "
                  "Positions use a synthetic KV length.", ""]
    text_rows = [row for row in summary if row["group"] == "text" and row["samples"]]
    if text_rows:
        lines += ["## Text generation", ""]
        lines += md_table(("Case", "Variant", "n", "Prompt tokens", "Prefill ms", "Prefill tok/s", "Decode tok/s",
                           "Tokens/step", "Draft match %", "Lookup steps", "Wide steps", "Exact IDs"),
                          [(row["name"], row["variant"], row["samples"], number(gen["prompt_tokens"], 0),
                            *(number(gen[key]) for key in ("prefill_ms", "prefill_tps", "decode_tps",
                                                           "tokens_per_step", "draft_match_pct")),
                            number(gen["lookup_steps"], 0), number(gen["wide_lookup_steps"], 0), exact_display(row))
                           for row in text_rows for gen in [row["median"]["generation"]]])
        lines += ["", "Exact IDs compare each variant with the matching `--no-mtp` repeat and include any emitted "
                  "end-of-sequence token. The JSON contains every raw token ID. Sampling uses temperature 0.7, "
                  "top-p 0.95, and the engine’s fixed RNG seed. MTP and lookup are inactive during sampling. "
                  "The thinking and sampling rows share their "
                  "prompts with the corresponding Japanese and English technical rows.", ""]
    media = [row for row in summary if row["group"] == "media" and row["samples"]]
    if media:
        lines += ["## Media and token parity", ""]
        lines += md_table(("Case", "Variant", "n", "Attachments", "Soft tokens/image or audio", "CPU ms/item", "GPU ms/item",
                           "Media setup ms", "Prefill ms", "Decode tok/s", "Exact IDs", "Semantic checks"),
                          [(row["name"], row["variant"], row["samples"],
                            " / ".join(f'{item["width"]}×{item["height"]}' if item["kind"] == "image"
                                       else f'{item["voice"]} {item["seconds"]:.2f} s'
                                       for item in row["median"]["fixtures"]),
                            " / ".join(number(entry["soft_tokens"], 0) for entry in gen["media"]),
                            " / ".join(number(entry["cpu_ms"]) for entry in gen["media"]),
                            " / ".join(number(entry["gpu_ms"]) for entry in gen["media"]),
                            number(gen["media_gpu_prepare_ms"]), number(gen["prefill_ms"]), number(gen["decode_tps"]),
                            exact_display(row), f'{semantic["passed"]}/{semantic["compared"]}')
                           for row in media for gen in [row["median"]["generation"]]
                           for semantic in [row["semantic"]]])
        lines += ["", "Media columns follow attachment order. GPU projection includes host submission and the "
                  "completion wait. Media setup covers buffer preparation. Fixture sizes, audio durations and "
                  "decoded answers are in the JSON.", ""]
    load = [row for row in summary if row["group"] == "load" and row["samples"]]
    if load:
        lines += ["## Startup and peak RSS", ""]
        lines += md_table(("Case", "Variant", "n", "Combined startup ms", "Engine load ms", "Weight ms", "Metal ms", "Tokenizer ms", "MTP ms",
                           "Media weights MiB", "KV MiB", "Peak RSS GiB", "Process wall s"),
                          [(row["name"], row["variant"], row["samples"], *(number(item[key]) for key in
                            ("combined_startup_ms", "load_ms", "weight_load_ms", "metal_compile_ms", "tokenizer_ms", "mtp_ms")),
                            number(item["media_weight_bytes"] / 2**20), number(item["kv_bytes"] / 2**20),
                            number(row["median"]["peak_rss_bytes"] / 2**30), number(row["median"]["process_wall_s"]))
                           for row in load for item in [row["median"]["load"]]])
        lines += ["", "Combined startup sums engine load, tokenizer load and MTP load. Warm rows immediately "
                  "follow an unreported launch with the same options. Other rows show "
                  "observed process startup with uncontrolled macOS cache state. Weight load includes media "
                  "weights in media rows. Media models are loaded only when an attachment is present.", ""]
    failures = [row for row in report["runs"] if "error" in row]
    recoveries = [(row, data) for row in report["runs"] if "measurement" in row
                  for data in [row["measurement"].get("prefill", row["measurement"].get("generation", {}))]
                  if data.get("prefill_retries", 0)]
    if recoveries:
        lines += ["## Prefill recoveries", ""]
        lines += [f'- `{row["key"]}` repeat {row["repeat"]}, {data["prefill_recovery_ms"]:.2f} ms '
                  "for the discarded attempt, included in prefill wall time."
                  for row, data in recoveries] + [""]
    if failures:
        lines += ["## Failed samples", ""]
        lines += [f'- `{row["key"]}` repeat {row["repeat"]} — {row["error"]}' for row in failures]
    return "\n".join(lines) + "\n"


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


def save(args, report):
    report["summary"] = summarize(report["runs"])
    write_atomic(args.json, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    write_atomic(args.markdown, markdown(report))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="run a smaller smoke benchmark (default)")
    mode.add_argument("--full", action="store_true", help="run the full matrix, three repeats by default")
    parser.add_argument("--engine", type=Path, default=ROOT / "m5gemma4")
    parser.add_argument("--model", type=Path, help="equivalent to the engine's --model option")
    parser.add_argument("--mtp", type=Path, help="equivalent to the engine's --mtp option")
    parser.add_argument("--shader", type=Path, help="equivalent to the engine's --shader option")
    parser.add_argument("--groups", default=",".join(GROUPS), help="comma-separated benchmark groups")
    parser.add_argument("--only", action="append", default=[], help="select group/case/variant glob (repeatable)")
    parser.add_argument("--repeats", type=int, help="override the repeat count")
    parser.add_argument("--timeout", type=float, default=480, help="per-engine timeout in seconds")
    parser.add_argument("--json", type=Path, default=Path("bench_results/benchmark-results.json"))
    parser.add_argument("--markdown", type=Path, default=Path("bench_results/benchmark-results.md"))
    parser.add_argument("--resume", action="store_true", help="retain successful samples and retry failures")
    parser.add_argument("--list", action="store_true", help="list selected cases without running them")
    args = parser.parse_args()
    args.repeats = args.repeats if args.repeats is not None else (3 if args.full else 1)
    args.groups = set(args.groups.split(","))
    if args.groups - set(GROUPS):
        parser.error(f"unknown benchmark groups: {', '.join(sorted(args.groups - set(GROUPS)))}")
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("--repeats and --timeout must be positive")
    if args.json.resolve() == args.markdown.resolve():
        parser.error("JSON and Markdown require distinct output paths")
    return args


def redact(error, args, directory):
    message = str(error)
    for value in (directory, ROOT, Path.home(), args.model, args.mtp, args.shader,
                  *(os.environ.get(name) for name in
                    ("M5GEMMA4_MODEL_DIR", "M5GEMMA4_MTP_PATH", "M5GEMMA4_SHADER_PATH"))):
        if value and str(value) not in {".", "..", "/"}:
            message = message.replace(str(value), "<local path>")
    return message


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_identity(args, engine):
    def override(flag, env):
        value = getattr(args, flag) or os.environ.get(env)
        return Path(value) if value else None

    def model_directory(path):
        return all((path / name).is_file() for name in ("config.json", "tokenizer.json")) and any(
            (path / name).is_file() for name in ("model.safetensors.index.json", "model.safetensors")
        )

    exe = engine.parent
    model = override("model", "M5GEMMA4_MODEL_DIR")
    if model is None:
        model = next((path for path in (Path("model"), Path("weights"), Path("."), exe / "model", exe / "weights", exe)
                      if model_directory(path)), None)
    mtp = override("mtp", "M5GEMMA4_MTP_PATH")
    if mtp is None and model is not None:
        mtp = next((path for path in (model / "model-mtp.safetensors", Path("weights/model-mtp.safetensors"),
                                     exe / "weights/model-mtp.safetensors", exe / "model-mtp.safetensors")
                    if path.is_file()), None)
    shader = override("shader", "M5GEMMA4_SHADER_PATH")
    if shader is None:
        shader = next((path for path in (Path("src/gemma4_kernels.metal"), Path("gemma4_kernels.metal"),
                                        exe / "src/gemma4_kernels.metal", exe / "gemma4_kernels.metal")
                       if path.is_file()), None)
    result = {}
    if model is not None and model_directory(model):
        index = model / "model.safetensors.index.json"
        names = ("config.json", "tokenizer.json")
        if index.is_file():
            names += (index.name,)
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            shards = sorted({shard for key, shard in weight_map.items() if not key.startswith("language_model.mtp.")})
        else:
            shards = ["model.safetensors"]
        result["model_metadata_sha256"] = {name: sha256(model / name) for name in names}
        result["model_shards"] = {
            name: {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            for name in shards if (model / name).is_file() for stat in [(model / name).stat()]
        }
    if mtp is not None and mtp.is_file():
        stat = mtp.stat()
        result["mtp"] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if shader is not None and shader.is_file():
        result["shader_sha256"] = sha256(shader)
    return result


def main():
    args = parse_args()
    cases = [case for case in make_cases(not args.full) if case.group in args.groups
             and (not args.only or any(fnmatch.fnmatchcase(case.key, glob) for glob in args.only))]
    if not cases:
        print("No benchmark cases match the selection.", file=sys.stderr)
        return 2
    if args.list:
        print("\n".join(case.key for case in cases))
        return 0
    if sys.platform != "darwin":
        print("Benchmarks require macOS and a supported Apple Silicon device.", file=sys.stderr)
        return 2
    engine = args.engine.resolve()
    if not engine.is_file() or not os.access(engine, os.X_OK):
        print("Build the engine with make or pass an executable with --engine.", file=sys.stderr)
        return 2
    hw = hardware()
    version = command_text((str(engine), "--version"))
    digest = sha256(engine)
    script_digest = sha256(Path(__file__))
    inputs = input_identity(args, engine) if any(case.group != "roofline" for case in cases) else {}
    if args.resume and args.json.exists():
        report = json.loads(args.json.read_text(encoding="utf-8"))
        if report.get("schema") != 1 or report["hardware"] != hw or report["engine_version"] != version:
            print("Existing report has a different schema, engine version, or machine.", file=sys.stderr)
            return 2
    else:
        report = {"schema": 1, "engine_version": version, "hardware": hw, "runs": []}
    identities = {case.key: {
        "inputs": inputs if case.group != "roofline" else {},
        "case_sha256": hashlib.sha256(json.dumps((case.arguments, case.metadata), sort_keys=True).encode()).hexdigest(),
    } for case in cases}
    if any(row["key"] in identities and (row["engine_sha256"] != digest or row.get("script_sha256") != script_digest or
           any(row.get(key) != value for key, value in identities[row["key"]].items()))
           for row in report["runs"] if "measurement" in row):
        print("Selected cases include observations from a different binary, harness or inputs. Use fresh output paths.",
              file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="m5gemma4-bench-") as directory_name:
        directory = Path(directory_name)
        fixtures = {}
        for repeat in range(1, args.repeats + 1):
            for case in cases:
                previous = next((row for row in report["runs"]
                                 if row["key"] == case.key and row["repeat"] == repeat), None)
                if previous and "measurement" in previous:
                    continue
                if previous:
                    report["runs"].remove(previous)
                print(f"[{repeat}/{args.repeats}] {case.key}", flush=True)
                row = {"key": case.key, "group": case.group, "name": case.name, "variant": case.variant,
                       "metadata": case.metadata, "repeat": repeat, "engine_sha256": digest,
                       "script_sha256": script_digest, **identities[case.key],
                       "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                try:
                    for name in case.metadata.get("attachments", ()):
                        if name not in fixtures:
                            fixtures[name] = create_fixture(directory, name)
                    if case.metadata.get("cache") == "process-primed":
                        run_case(case, args, engine, fixtures)
                    row["measurement"] = run_case(case, args, engine, fixtures)
                except subprocess.TimeoutExpired:
                    row["error"] = f"Engine exceeded the {args.timeout:g} s process timeout"
                    print(row["error"], file=sys.stderr)
                except (ValueError, OSError, KeyError, wave.Error, subprocess.SubprocessError) as error:
                    row["error"] = redact(error, args, directory)
                    print(row["error"], file=sys.stderr)
                report["runs"].append(row)
                save(args, report)
    save(args, report)
    selected = {case.key for case in cases}
    failed_sample = any("error" in row and row["key"] in selected for row in report["runs"])
    failed_check = any(
        row["key"] in selected and (
            (row.get("exact_token_ids", {}).get("mode") == "greedy" and
             row["exact_token_ids"]["matched"] != row["exact_token_ids"]["compared"])
            or ("semantic" in row and
                any(name in AUDIO_CASES for name in row["metadata"].get("attachments", ())) and
                row["semantic"]["passed"] != row["semantic"]["compared"])
        )
        for row in report["summary"]
    )
    return int(failed_sample or failed_check)


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
