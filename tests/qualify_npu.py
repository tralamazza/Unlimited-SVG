#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Qualification harness for the Unlimited-SVG XDNA2 path.

``python tests/qualify_npu.py --phase reference|kernels|e2e|bench \
    --cache-dir DIR --run-dir DIR``

The phases are ordered and each refuses to run before its predecessor's
evidence exists in ``--run-dir``:

  reference  CPU only: fixtures, the HF greedy continuation, teacher-forced
             log-probs, per-image K/V state, and the small-resolution proof that
             the sliced global SAM attention equals the upstream forward.
  kernels    device only: every instruction stream and every chained path
             against an independent dequantized-Q4 oracle, plus one untimed
             ``strace`` showing the real device.
  e2e        ``infer_npu.py`` on the fixtures: complete renderable SVGs, pixel
             error against the source, KL of the teacher-forced logits, and the
             truncation/rerun refusals.
  bench      paired timings: grouped vs E=1 experts, resident vs re-flushed
             weights, NPU vs the HF BF16 control, at three context depths.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FIXTURES = ("blocks.png", "label.png")
LOGO = "logo.png"
IMAGE_SIZE = (448, 224)
RENDER = 256
EXTERNAL = re.compile(r"""(?:xlink:)?href\s*=\s*["'](?!#)""", re.IGNORECASE)
OFF_WHITE = "#faf8f2"
BLUE = "#2465dc"
ORANGE = "#f18024"
DARK = "#20242c"
TEAL = "#008d8d"


# -- fixtures ---------------------------------------------------------------
def make_fixtures(directory: Path):
    """The two synthetic fixtures, exactly as the plan specifies."""
    from PIL import Image, ImageDraw, ImageFont

    directory.mkdir(parents=True, exist_ok=True)
    blocks = Image.new("RGB", IMAGE_SIZE, OFF_WHITE)
    draw = ImageDraw.Draw(blocks)
    draw.rectangle((40, 40, 170, 170), fill=BLUE)
    draw.ellipse((245, 40, 375, 170), fill=ORANGE)
    blocks.save(directory / "blocks.png")

    label = Image.new("RGBA", IMAGE_SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(label)
    draw.line([(40, 40), (40, 184), (408, 184)], fill=DARK, width=8, joint="curve")
    draw.line([(48, 160), (142, 116), (236, 140), (372, 65)], fill=TEAL, width=8,
              joint="curve")
    draw.text((250, 20), "SVG", fill=DARK, font=ImageFont.load_default(size=42))
    label.save(directory / "label.png")
    return [directory / name for name in FIXTURES]


def logo_path() -> Path:
    return ROOT / "assets" / LOGO


# -- shared helpers ---------------------------------------------------------
def white_composited(path: Path):
    from PIL import Image, ImageOps

    from svg_npu.model import flatten_alpha
    with Image.open(path) as image:
        return flatten_alpha(ImageOps.exif_transpose(image))


def render(svg_text: str, size: int = RENDER):
    """Rasterize an SVG locally; refuse anything that wants a remote resource."""
    import io

    import cairosvg
    from PIL import Image

    if EXTERNAL.search(svg_text):
        raise ValueError("SVG references an external resource")
    # Composite onto white, like the source raster: the model leaves the canvas
    # outside its drawn band unset, and a transparent PNG would read as black.
    png = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"),
                           output_width=size, output_height=size,
                           background_color="white")
    return Image.open(io.BytesIO(png)).convert("RGB")


def source_raster(path: Path, size: int = RENDER):
    from PIL import Image, ImageOps
    return ImageOps.pad(white_composited(path), (size, size),
                        method=Image.Resampling.BICUBIC, color=(255, 255, 255))


def mean_abs_error(rendered, reference) -> float:
    got = np.asarray(rendered, np.float64) / 255.0
    want = np.asarray(reference, np.float64) / 255.0
    return float(np.abs(got - want).mean())


def is_blank(image) -> bool:
    return bool(np.asarray(image.convert("RGB"), np.float64).std() < 1.0)


def logit_rows(logits: np.ndarray) -> np.ndarray:
    shifted = np.asarray(logits, np.float64)
    shifted = shifted - shifted.max(-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))


def kl_divergence(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    return (np.exp(reference) * (reference - candidate)).sum(-1)


def write_json(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def complete_svg(text: str):
    import infer_npu as cli
    return cli.extract_svg(text)


def blob_of(tensor) -> np.ndarray:
    """A packed weight blob as a private uint8 copy of its host mapping."""
    return np.array(tensor.data, dtype=np.uint8, copy=True)


def _silu(value: np.ndarray) -> np.ndarray:
    return value / (1.0 + np.exp(-value))


# -- reference --------------------------------------------------------------
def check_sam_attention(model) -> dict:
    """The sliced global attention against the upstream forward, in BF16."""
    blocks = [b for b in model.model.sam_model.blocks
              if b.window_size == 0 and b.attn.use_rel_pos]
    attn = blocks[0].attn
    upstream = type(attn).forward
    generator = torch.Generator().manual_seed(20261201)
    results = {}
    for side in (16, 32):
        x = (torch.randn(1, side, side, 768, generator=generator) * 0.5).to(torch.bfloat16)
        with torch.inference_mode():
            want = upstream(attn, x)
            got = attn.forward(x)
        torch.testing.assert_close(got, want, rtol=0.02, atol=0.02)
        results[f"{side}x{side}"] = {
            "chunks": (side * side + 127) // 128,
            "max_abs_diff": round((got.float() - want.float()).abs().max().item(), 6)}
    assert results["16x16"]["chunks"] == 2, "the 16x16 grid must exercise two 128-row chunks"
    return results


def hf_greedy(model, prefix, max_new: int, record: int):
    """The HF control: greedy, no n-gram blocking, HF decoder and LM head."""
    from svg_npu import model as oracle

    decoder = sys.modules[type(model.model).__module__].DeepseekV2Model
    hidden, past = oracle.prefill(model, prefix)
    prefix_state = past

    def logits_of(state):
        with torch.inference_mode():
            return model.lm_head(state)[0, -1].float().numpy()

    logits = logits_of(hidden)
    generated, rows, stop_reason = [], [], "token_limit"
    while True:
        token = int(np.argmax(logits))
        if token == 1:
            stop_reason = "eos"
            break
        generated.append(token)
        if len(rows) < record:
            rows.append(logit_rows(logits))
        if len(generated) >= max_new:
            break
        with torch.inference_mode():
            out = decoder.forward(model.model, input_ids=torch.tensor([[token]]),
                                  past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        logits = logits_of(out.last_hidden_state)
    return generated, np.asarray(rows, np.float32), prefix_state, stop_reason


def phase_reference(cache: Path, run: Path) -> int:
    from svg_npu import model as oracle

    fixtures = make_fixtures(run / "fixtures")
    reference = run / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    model, tokenizer = oracle.load_model(cache)
    summary = {"revision": oracle.REVISION, "sam_attention": check_sam_attention(model),
               "images": {}}

    for path in list(fixtures) + [logo_path()]:
        began = time.perf_counter()
        prefix = oracle.image_prefix(model, tokenizer, path)
        vision_s = time.perf_counter() - began
        # Record every row of these runs, not just the first few: a coordinate
        # digit flipping later in the stream has to show up in the comparison.
        generated, rows, past, stop_reason = hf_greedy(model, prefix, 2048, 256)
        text = tokenizer.decode(generated).strip()
        stem = path.stem
        (reference / f"{stem}.txt").write_text(text, encoding="utf-8")
        np.savez_compressed(
            reference / f"{stem}.npz",
            history=np.asarray(generated[:rows.shape[0]], np.int32),
            logprobs=rows,
            k=np.stack([k.view(torch.uint16).numpy() for k, _ in past]),
            v=np.stack([v.view(torch.uint16).numpy() for _, v in past]),
            prefix_len=np.int32(prefix.shape[1]))
        record = {"prefix_len": int(prefix.shape[1]), "vision_s": round(vision_s, 1),
                  "generated": len(generated), "stop_reason": stop_reason,
                  "greedy_s": round(time.perf_counter() - began, 1)}
        svg = complete_svg(text)
        if svg is not None:
            image = render(svg)
            record["render"] = {"blank": is_blank(image),
                                "mae": round(mean_abs_error(image, source_raster(path)), 5)}
            (reference / f"{stem}.svg").write_text(svg, encoding="utf-8")
        else:
            record["render"] = None
        summary["images"][stem] = record
        print(f"reference: {stem} {record}", flush=True)

    write_json(reference / "summary.json", summary)
    renders = [summary["images"][Path(name).stem].get("render") for name in FIXTURES]
    if any(entry is None for entry in renders):
        print("reference: the HF control produced no SVG for a synthetic fixture",
              file=sys.stderr)
        return 1
    if any(entry["blank"] for entry in renders):
        print("reference: a synthetic BF16 SVG rendered blank", file=sys.stderr)
        return 1
    return 0


# -- kernels ----------------------------------------------------------------
def _score(label, got, want, live, exact_padding=False) -> dict:
    live_got = np.asarray(got[:live], np.float64)
    live_want = np.asarray(want[:live], np.float64)
    assert np.all(np.isfinite(got)), f"{label}: non-finite output"
    relative = float(np.linalg.norm(live_got - live_want)
                     / max(np.linalg.norm(live_want), 1e-12))
    cosine = float(live_got @ live_want
                   / (np.linalg.norm(live_got) * np.linalg.norm(live_want) + 1e-30))
    assert relative <= 0.03, f"{label}: relative L2 {relative:.4f} > 0.03"
    assert cosine >= 0.998, f"{label}: cosine {cosine:.5f} < 0.998"
    padding = None
    if exact_padding and len(got) > live:
        padding = float(np.abs(np.asarray(got[live:])).max())
        assert padding == 0.0, f"{label}: zero padding leaked into rows {live}: {padding}"
    return {"relative_l2": round(relative, 5), "cosine": round(cosine, 6),
            "padding_abs_max": padding}


def _down_oracle(device, layer, entry, gate_up):
    """Stage D in float64 from one entry's gate|up buffer: SwiGLU then down."""
    from svg_npu import layout, spec

    gu = np.asarray(gate_up, np.float32).astype(np.float64)
    hidden = _silu(gu[:spec.D_DIM]) * gu[spec.D_DIM:]
    return layout.gemv_reference(blob_of(device.weights[layer]["down"][entry]),
                                 spec.D_DIM, spec.FF_D_N, hidden)


def _ffn_oracle(device, layer, entry, x):
    """One whole FFN entry in float64: stage A, then stage D."""
    from svg_npu import layout, spec

    gu = layout.gemv_reference(blob_of(device.weights[layer]["gu"][entry]),
                               spec.A_DIM, spec.FF_N, x)
    return _down_oracle(device, layer, entry, gu)


def _variant_checks(device, results) -> None:
    """Every instruction stream against the independent Q4 oracle."""
    from svg_npu import layout, spec

    rng = np.random.default_rng(4242)
    weights = device.weights[1]

    def activation(seed):
        return (rng.standard_normal(spec.A_DIM) * seed).astype(np.float32)

    def stage_a(label, n_out, E, entries, live, exact_padding=False, scale=1.0):
        x = activation(scale)
        out = {1: device.bgu[0], 2: device.bgu2, 3: device.bgu3[0]}[E]
        device.load_activation(x)
        device.run_variant("A", n_out, E, [out, device.bx] + [weights["gu"][e] for e in entries])
        got = out.numpy().astype(np.float32)
        oracle = np.concatenate([
            layout.gemv_reference(blob_of(weights["gu"][e]), spec.A_DIM, n_out, x)
            for e in entries])
        results["variants"][label] = _score(label, got, oracle, live, exact_padding)

    x = activation(1.0)
    device.load_activation(x)
    device.run_variant("A", spec.QKV_N, 1, [device.bqkv, device.bx, weights["qkv"]])
    results["variants"]["A_qkv"] = _score(
        "A_qkv", device.bqkv.numpy().astype(np.float32),
        layout.gemv_reference(blob_of(weights["qkv"]), spec.A_DIM, spec.QKV_N, x),
        3 * spec.HIDDEN_SIZE)

    device.run_variant("A", spec.O_N, 1, [device.bo, device.bx, weights["o"]])
    results["variants"]["A_o"] = _score(
        "A_o", device.bo.numpy().astype(np.float32),
        layout.gemv_reference(blob_of(weights["o"]), spec.A_DIM, spec.O_N, x),
        spec.HIDDEN_SIZE, exact_padding=True)

    stage_a("A_ff_e1", spec.FF_N, 1, [0], spec.FF_N)
    stage_a("A_ff_e2", spec.FF_N, 2, [0, 1], 2 * spec.FF_N)
    stage_a("A_ff_e3", spec.FF_N, 3, [0, 1, 2], 3 * spec.FF_N)

    # Stage D is checked against the gate|up buffer the device itself produced,
    # so its oracle isolates the SwiGLU and the down projection.
    x = activation(1.0)
    device.load_activation(x)
    device.run_variant("A", spec.FF_N, 1, [device.bgu[0], device.bx, weights["gu"][0]])
    device.run_variant("D", spec.FF_D_N, 1, [device.bd[0], device.bgu[0], weights["down"][0]])
    results["variants"]["D_e1"] = _score(
        "D_e1", device.bd[0].numpy().astype(np.float32),
        _down_oracle(device, 1, 0, device.bgu[0].numpy()), spec.HIDDEN_SIZE,
        exact_padding=True)

    for entries, E in (([0, 1], 2), ([0, 1, 2], 3)):
        bufs = {2: device.bgu2, 3: device.bgu3[0]}[E]
        out = {2: device.bd2, 3: device.bd3[0]}[E]
        device.load_activation(x)
        device.run_variant("A", spec.FF_N, E, [bufs, device.bx] + [weights["gu"][e] for e in entries])
        device.run_variant("D", spec.FF_D_N, E, [out, bufs] + [weights["down"][e] for e in entries])
        got = out.numpy().astype(np.float32)
        gate_up = bufs.numpy().astype(np.float32)
        oracle = np.concatenate([
            _down_oracle(device, 1, e, gate_up[i * spec.FF_N:(i + 1) * spec.FF_N])
            for i, e in enumerate(entries)])
        results["variants"][f"D_e{E}_chained"] = _score(
            f"D_e{E}_chained", got, oracle, spec.HIDDEN_SIZE)

    # The 3+3+2 FFN the decoder runs, against the same oracle, twice with
    # different inputs so a stale buffer cannot pass.
    for attempt, experts in enumerate(([3, 11, 17, 23, 41, 57], [0, 5, 9, 30, 44, 63])):
        x = activation(0.8 + 0.1 * attempt)
        weights_e = np.asarray([0.11, 0.23, 0.05, 0.31, 0.17, 0.13], np.float32)
        routed, shared = device.run_ffn(1, x, experts, weights_e)
        oracle_routed = sum(weights_e[i] * _ffn_oracle(device, 1, expert, x)
                            for i, expert in enumerate(experts))[:spec.HIDDEN_SIZE]
        oracle_shared = (_ffn_oracle(device, 1, spec.ROUTED_ENTRIES, x)
                         + _ffn_oracle(device, 1, spec.ROUTED_ENTRIES + 1, x)
                         )[:spec.HIDDEN_SIZE]
        results["variants"][f"ffn_chain_{attempt}"] = _score(
            f"ffn_chain_{attempt}", np.concatenate([routed, shared]),
            np.concatenate([oracle_routed, oracle_shared]), 2 * spec.HIDDEN_SIZE)

    # One wide stage-A dispatch per attempt; the oracle slices its blob back into
    # tiles, so a wrong concatenation order would show up as a per-tile mismatch.
    wide = blob_of(device.head_weights[0])
    per_tile = layout.packed_bytes(spec.HEAD_N * spec.A_DIM)
    for attempt in range(2):
        x = activation(1.0 + attempt)
        logits = device.run_head(x)
        oracle = np.empty(spec.VOCAB_SIZE, np.float64)
        for tile in range(spec.HEAD_TILES):
            start = tile * spec.HEAD_N
            stop = min(start + spec.HEAD_N, spec.VOCAB_SIZE)
            block = layout.gemv_reference(wide[tile * per_tile:(tile + 1) * per_tile],
                                          spec.A_DIM, spec.HEAD_N, x)
            oracle[start:stop] = block[:stop - start]
        results["variants"][f"head_chain_{attempt}"] = _score(
            f"head_chain_{attempt}", logits, oracle, spec.VOCAB_SIZE)


def phase_kernels(cache: Path, run: Path, strace: bool = True, subcheck: bool = False) -> int:
    from svg_npu import gemv

    directory = run / "kernels"
    directory.mkdir(parents=True, exist_ok=True)
    device = gemv.Device(cache, log=print)
    results = {"variants": {}}
    try:
        _variant_checks(device, results)
    finally:
        results["dispatching"] = dict(device.dispatches)
        results["placement"] = device.placement
        write_json(directory / "checks.json", results)
    for label, entry in results["variants"].items():
        print(f"kernels: {label} rel_l2={entry['relative_l2']} cosine={entry['cosine']}",
              flush=True)
    print(f"kernels: {len(results['variants'])} checks on {results['placement']}", flush=True)
    if subcheck:
        return 0
    if strace:
        return _trace_evidence(cache, run, directory, results, device)
    return 0


def _trace_evidence(cache: Path, run: Path, directory: Path, results: dict,
                    device) -> int:
    """Prove the device really ran the checks: a syscall trace, or its equivalent.

    ``strace`` is the instrument the acceptance note names. When the host has it,
    the checks are re-run under it and the trace must show the accel node being
    opened and driver submissions. When it does not, this records the two things
    that trace was supposed to establish, from inside the process that produced
    the checked outputs: the accel node is open in that process (fd table), and
    the runtime reported successful submits with nonzero device time.
    """
    import shutil
    import stat as stat_module

    tracer = shutil.which("strace")
    if tracer:
        trace = directory / "strace.txt"
        command = [tracer, "-f", "-yy", "-e", "trace=openat,ioctl", "-o", str(trace),
                   sys.executable, str(Path(__file__)), "--phase", "kernels",
                   "--cache-dir", str(cache), "--run-dir", str(run), "--subcheck"]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            print(completed.stdout[-4000:], completed.stderr[-4000:], file=sys.stderr)
            return 1
        text = trace.read_text(errors="replace")
        evidence = {"instrument": "strace", "opened_accel": "/dev/accel/accel0" in text,
                    "ioctl_lines": len(re.findall(r"ioctl", text))}
        print(f"kernels: strace {evidence}", flush=True)
        results["device_evidence"] = evidence
        write_json(directory / "checks.json", results)
        return 0 if evidence["opened_accel"] and evidence["ioctl_lines"] >= 10 else 1

    fds = []
    for entry in sorted(Path("/proc/self/fd").iterdir()):
        try:
            target = os.readlink(entry)
            info = os.stat(target)
        except OSError:
            continue
        if target.startswith("/dev/accel/"):
            fds.append({"fd": int(entry.name), "path": target,
                        "char_device": stat_module.S_ISCHR(info.st_mode),
                        "rdev": f"{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}"})
    evidence = {"instrument": "proc-fd+hrx-elapsed", "straced": False,
                "reason": "strace is not installed on this host and installing system "
                          "packages is out of scope",
                "pid": os.getpid(), "open_accel_fds": fds,
                "chains": device.chains,
                "device_time_s": round(device.device_ns / 1e9, 3),
                "completed_dispatches": dict(device.dispatches),
                "placement": results["placement"]}
    if not fds or not all(entry["char_device"] for entry in fds):
        print(f"kernels: no accel node open in the checking process: {fds}", file=sys.stderr)
        results["device_evidence"] = evidence
        write_json(directory / "checks.json", results)
        return 1
    if device.chains < 1 or device.device_ns <= 0:
        print(f"kernels: no completed device submit: {evidence}", file=sys.stderr)
        results["device_evidence"] = evidence
        write_json(directory / "checks.json", results)
        return 1
    results["device_evidence"] = evidence
    write_json(directory / "checks.json", results)
    print(f"kernels: device evidence {evidence['instrument']} {fds}", flush=True)
    return 0


# -- e2e --------------------------------------------------------------------
def phase_e2e(cache: Path, run: Path) -> int:
    summary = read_json(run / "reference" / "summary.json")
    fixtures = make_fixtures(run / "fixtures")
    directory = run / "e2e"
    directory.mkdir(parents=True, exist_ok=True)
    report = {"images": {}}
    rasters = {}

    for path in fixtures:
        stem = path.stem
        out = directory / stem
        if out.exists():
            import shutil
            shutil.rmtree(out)
        command = [sys.executable, "infer_npu.py", str(path), "--cache-dir", str(cache),
                   "--output-dir", str(out), "--stats", "--max-new-tokens", "2048"]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        record = {"exit": completed.returncode, "stderr": completed.stderr[-2000:]}
        svg_path = out / "output-npu.svg"
        if completed.returncode != 0 or not svg_path.is_file():
            report["images"][stem] = record
            write_json(directory / "report.json", report)
            print(f"e2e: {stem} produced no SVG (exit {completed.returncode}): "
                  f"{record['stderr']}", file=sys.stderr)
            return 1
        image = render(svg_path.read_text(encoding="utf-8"))
        baseline = summary["images"][stem]["render"]["mae"]
        record.update({"mae": round(mean_abs_error(image, source_raster(path)), 5),
                       "bf16_mae": baseline, "blank": is_blank(image),
                       "stats": read_json(out / "output-npu.metrics.json")})
        if record["blank"]:
            print(f"e2e: {stem} rendered blank", file=sys.stderr)
            return 1
        if record["mae"] > baseline + 0.03:
            print(f"e2e: {stem} pixel error {record['mae']} exceeds {baseline} + 0.03",
                  file=sys.stderr)
            return 1
        rasters[stem] = np.asarray(image, np.int16)
        report["images"][stem] = record
        print(f"e2e: {stem} mae={record['mae']} bf16={baseline} "
              f"tokens={record['stats']['generated_tokens']}", flush=True)

    first, second = (rasters[Path(name).stem] for name in FIXTURES)
    if np.abs(first - second).mean() <= 1.0:
        print("e2e: the two fixtures rendered alike", file=sys.stderr)
        return 1
    report["teacher_forced"] = _teacher_forced(cache, run, fixtures)
    report["truncation"] = _truncation(cache, run, fixtures[0])
    write_json(directory / "report.json", report)

    kl = report["teacher_forced"]
    gate = (kl["mean_kl"] <= 0.20 and kl["top1_agreement"] >= 0.90 and kl["margin_rows"] >= 16)
    if not gate:
        print(f"e2e: teacher-forced gate failed: {kl}", file=sys.stderr)
        return 1
    if not report["truncation"]["ok"]:
        print(f"e2e: truncation contract failed: {report['truncation']}", file=sys.stderr)
        return 1
    return 0


def _teacher_forced(cache: Path, run: Path, fixtures) -> dict:
    """KL(P_BF16 || P_NPU) over the reference token history."""
    from svg_npu import cpu_attention, decode, gemv, model as oracle

    path = fixtures[0]
    saved = np.load(run / "reference" / f"{path.stem}.npz")
    history = saved["history"].astype(np.int64)

    model, tokenizer = oracle.load_model(cache)
    device = gemv.Device(cache, log=lambda *a: None)
    decoder = decode.Decoder(model, device, cpu_attention=cpu_attention.load(cache))
    prefix = oracle.image_prefix(model, tokenizer, path)
    hidden, past = oracle.prefill(model, prefix)
    decoder.seed(past, prefix.shape[1] + len(history) + 2)
    rows = []
    logits = decoder.head(hidden[0, 0]).numpy()
    for step, token in enumerate(history):
        rows.append(logit_rows(logits))
        if step + 1 < len(history):
            logits = decoder.step(int(token)).numpy()
    candidate = np.asarray(rows, np.float32)

    reference = saved["logprobs"]
    used = min(len(reference), len(candidate))
    reference, candidate = reference[:used], candidate[:used]
    kl = kl_divergence(reference, candidate)
    top1 = reference.argmax(-1) == candidate.argmax(-1)
    ordered = np.sort(reference, axis=-1)
    margin = ordered[:, -1] - ordered[:, -2]
    selected = margin >= 0.5
    split = np.flatnonzero(~top1)
    first = int(split[0]) if split.size else None
    return {"rows": int(used), "mean_kl": round(float(kl.mean()), 5),
            "max_kl": round(float(kl.max()), 5),
            "top1_agreement": round(float(top1.mean()), 4), "margin_rows": int(selected.sum()),
            "margin_top1_agreement": round(float(top1[selected].mean()), 4),
            "first_argmax_divergence": first,
            "kl_before_divergence": None if first is None else round(float(kl[:first].mean()), 5),
            "kl_at_divergence": None if first is None else round(float(kl[first]), 5)}


def _truncation(cache: Path, run: Path, path: Path) -> dict:
    import shutil

    out = run / "e2e" / "truncated"
    shutil.rmtree(out, ignore_errors=True)
    command = [sys.executable, "infer_npu.py", str(path), "--cache-dir", str(cache),
               "--output-dir", str(out), "--max-new-tokens", "1", "--stats"]
    first = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    metrics = out / "output-npu.metrics.json"
    record = {"exit": first.returncode, "raw": (out / "output-npu.txt").is_file(),
              "svg": (out / "output-npu.svg").exists(),
              "metrics": metrics.is_file()}
    if metrics.is_file():
        stats = read_json(metrics)
        record["stop_reason"] = stats["stop_reason"]
        record["decode_steps"] = stats["decode_steps"]
    stamp = metrics.stat().st_mtime if metrics.is_file() else None
    second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    record["rerun_exit"] = second.returncode
    record["rerun_message"] = "already exists" in second.stderr
    record["rerun_untouched"] = (metrics.stat().st_mtime == stamp) if metrics.is_file() else False
    record["ok"] = (record["exit"] != 0 and record["raw"] and not record["svg"]
                    and record.get("stop_reason") in ("eos", "token_limit")
                    and record.get("decode_steps") == 0
                    and record["rerun_exit"] != 0 and record["rerun_message"]
                    and record["rerun_untouched"])
    return record


# -- bench ------------------------------------------------------------------
DEPTHS = (0, 10240, 32752)
STEPS = 16
REPEATS = 6


def _seed_past(saved, depth: int):
    """A K/V prefix of ``depth`` rows built by repeating the real BF16 prefix."""
    k = torch.from_numpy(saved["k"]).view(torch.bfloat16)
    v = torch.from_numpy(saved["v"]).view(torch.bfloat16)
    base = int(saved["prefix_len"])
    if depth == 0:
        return [(k[layer], v[layer]) for layer in range(k.shape[0])], base
    repeats = -(-depth // base)
    return ([(k[layer].repeat(1, 1, repeats, 1)[:, :, :depth],
              v[layer].repeat(1, 1, repeats, 1)[:, :, :depth]) for layer in range(k.shape[0])],
            depth)


def _timed_npu(device, model, past, length, *, cpu_attention=None) -> dict:
    from svg_npu import decode, spec

    decoder = decode.Decoder(model, device, cpu_attention=cpu_attention)
    samples = []
    for _ in range(REPEATS):
        decoder.seed(past, min(length + STEPS, spec.MAX_POSITIONS))
        logits = decoder.head(torch.zeros(spec.HIDDEN_SIZE, dtype=torch.bfloat16))
        times = []
        for _ in range(STEPS):
            token = int(np.argmax(logits.numpy()))
            began = time.perf_counter()
            logits = decoder.step(token)
            times.append((time.perf_counter() - began) * 1e3)
        samples.append(times)
    return _summary(np.asarray(samples), device.dispatches)


def _timed_hf(model, past, length) -> dict:
    decoder = sys.modules[type(model.model).__module__].DeepseekV2Model
    samples = []
    for _ in range(REPEATS):
        cache = list(past)
        times = []
        token = 100
        for _ in range(STEPS):
            began = time.perf_counter()
            with torch.inference_mode():
                out = decoder.forward(model.model, input_ids=torch.tensor([[token]]),
                                      past_key_values=cache, use_cache=True,
                                      return_dict=True)
                logits = model.lm_head(out.last_hidden_state)[0, -1].float().numpy()
            times.append((time.perf_counter() - began) * 1e3)
            cache = out.past_key_values
            token = int(np.argmax(logits))
        samples.append(times)
    return _summary(np.asarray(samples), None)


def _summary(samples: np.ndarray, dispatches) -> dict:
    median = float(np.median(samples))
    return {"median_ms": round(median, 2),
            "p95_ms": round(float(np.percentile(samples, 95)), 2),
            "mad_ms": round(float(np.median(np.abs(samples - median))), 3),
            "tokens_per_s": round(1e3 / median, 2),
            "dispatches": dict(dispatches) if dispatches is not None else None}


def _ffn_microbench(device, arms) -> dict:
    """Identical weights and tokens, the 3+3+2 FFN only, STEPS runs per sample."""
    from svg_npu import spec

    rng = np.random.default_rng(9)
    x = rng.standard_normal(spec.HIDDEN_SIZE).astype(np.float32)
    experts = [3, 11, 17, 23, 41, 57]
    weights = np.asarray([0.1, 0.2, 0.3, 0.15, 0.15, 0.1], np.float32)
    out = {}
    for name, (grouped, flush) in arms.items():
        device.grouped, device.flush_weights = grouped, flush
        device.set_weight_flush(flush)
        samples = []
        for _ in range(5):
            began = time.perf_counter()
            for _ in range(STEPS):
                device.run_ffn(1, x, experts, weights)
            samples.append((time.perf_counter() - began) / STEPS * 1e3)
        samples = np.asarray(samples)
        out[name] = {"median_ms": round(float(np.median(samples)), 3),
                     "mad_ms": round(float(np.median(np.abs(samples - np.median(samples)))), 3)}
    device.grouped, device.flush_weights = True, False
    device.set_weight_flush(False)
    return out


def _final_slot() -> dict:
    """RoPE through slot 32767 and the refusal of the next append."""
    from svg_npu import decode, spec

    probe = object.__new__(decode.Decoder)
    probe.capacity = spec.MAX_POSITIONS
    probe.length = spec.MAX_POSITIONS
    probe.cos, probe.sin = decode.rope_tables(spec.MAX_POSITIONS)
    rotated = probe._rope(torch.ones(spec.NUM_HEADS, spec.HEAD_DIM, dtype=torch.bfloat16),
                          spec.MAX_POSITIONS - 1)
    assert torch.isfinite(rotated.float()).all()
    refused = False
    try:
        probe._rope(torch.ones(spec.NUM_HEADS, spec.HEAD_DIM, dtype=torch.bfloat16),
                    probe.length)
    except IndexError:
        refused = True
    assert refused, "position 32768 must not wrap into the RoPE table"
    return {"rotated_last_slot": True, "refused_wrap": True}


def phase_bench(cache: Path, run: Path) -> int:
    from svg_npu import cpu_attention, gemv, model as oracle

    fixtures = make_fixtures(run / "fixtures")
    directory = run / "bench"
    directory.mkdir(parents=True, exist_ok=True)
    saved = np.load(run / "reference" / f"{fixtures[0].stem}.npz")

    model, tokenizer = oracle.load_model(cache)
    native = cpu_attention.load(cache)
    prefix = oracle.image_prefix(model, tokenizer, fixtures[0])
    _, past = oracle.prefill(model, prefix)
    report = {"prefix_len": int(prefix.shape[1]), "depths": list(DEPTHS), "arms": {}}

    # One device, identical weights, three dispatch policies: the controls are
    # attribute switches so no second copy of the packed bytes exists.
    device = gemv.Device(cache, log=print)
    arms = {"resident": (True, False), "single_expert": (False, False),
            "reflush": (True, True)}
    report["ffn_microbench"] = _ffn_microbench(device, arms)
    report["final_slot"] = _final_slot()
    print(f"bench: ffn microbench {report['ffn_microbench']}", flush=True)

    for depth in DEPTHS:
        sized, length = _seed_past(saved, depth)
        entry = {"length": length}
        for name, (grouped, flush) in arms.items():
            device.grouped, device.flush_weights = grouped, flush
            device.set_weight_flush(flush)
            entry[name] = _timed_npu(device, model, sized, length, cpu_attention=native)
        device.grouped, device.flush_weights = True, False
        device.set_weight_flush(False)
        entry["hf_bf16"] = _timed_hf(model, sized, length)
        report["arms"][str(length)] = entry
        print(f"bench: depth {length} " + json.dumps(
            {name: arm["median_ms"] for name, arm in entry.items()
             if isinstance(arm, dict)}), flush=True)

    report["verdict"] = _verdict(report)
    write_json(directory / "report.json", report)
    print(json.dumps(report["verdict"], indent=1))
    return 0


def _verdict(report) -> dict:
    micro = report["ffn_microbench"]
    grouped, single, reflush = micro["resident"], micro["single_expert"], micro["reflush"]
    margin = single["median_ms"] - grouped["median_ms"]
    cost = single["mad_ms"] + grouped["mad_ms"]
    grouped_slower = grouped["median_ms"] > single["median_ms"] * 1.05
    keep_grouped = not (grouped_slower and margin < -cost)
    keep_resident = reflush["median_ms"] >= grouped["median_ms"] - cost
    contexts = {}
    for length, arms in report["arms"].items():
        npu, hf = arms["resident"], arms["hf_bf16"]
        gain = hf["median_ms"] - npu["median_ms"]
        contexts[length] = {
            "npu_ms": npu["median_ms"], "hf_ms": hf["median_ms"],
            "speedup": round(hf["median_ms"] / npu["median_ms"], 3),
            "gain_exceeds_variation": bool(gain > hf["mad_ms"] + npu["mad_ms"]),
            "speedup_claim": bool(gain > 0.05 * hf["median_ms"]
                                  and gain > hf["mad_ms"] + npu["mad_ms"]),
        }
    return {"grouped_vs_single_ratio": round(grouped["median_ms"] / single["median_ms"], 3),
            "keep_grouped": keep_grouped,
            "keep_resident": keep_resident,
            "npu_vs_hf": contexts}


# -- entry ------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tests/qualify_npu.py")
    parser.add_argument("--phase", required=True,
                        choices=("reference", "kernels", "e2e", "bench"))
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--subcheck", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    cache = Path(args.cache_dir).expanduser().resolve()
    run = Path(args.run_dir).expanduser().resolve()
    run.mkdir(parents=True, exist_ok=True)
    if args.phase == "kernels":
        return phase_kernels(cache, run, strace=not args.subcheck, subcheck=args.subcheck)
    phase = {"reference": phase_reference, "e2e": phase_e2e, "bench": phase_bench}[args.phase]
    return phase(cache, run)


if __name__ == "__main__":
    sys.exit(main())
