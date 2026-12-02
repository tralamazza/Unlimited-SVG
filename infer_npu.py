#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unlimited-SVG on a Linux Strix Halo XDNA2 NPU.

``python infer_npu.py IMAGE [--cache-dir DIR] [--output-dir DIR]
                          [--max-new-tokens N] [--temperature T] [--samples N]
                          [--cache-images N] [--stats]``

Every autoregressive projection runs on the NPU: Q/K/V, the output projection,
the dense and routed/shared FFN matrices, and the vocabulary head. CPU does the
vision tower, the batched prefill, attention, RoPE and the router. There is no
CPU or iGPU fallback: a missing runtime, pack, or build is an error, and the
command never compiles or packs implicitly.
"""

import argparse
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

from svg_npu import spec

TEXT_NAME = "output-npu.txt"
SVG_NAME = "output-npu.svg"
METRICS_NAME = "output-npu.metrics.json"
SVG_OPEN = re.compile(r"<svg(?=[\s/>])")
SVG_CLOSE = re.compile(r"</svg\s*>|/>")


class CliError(RuntimeError):
    """A user-facing refusal: bad limits, unreadable image, existing outputs."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="infer_npu.py", description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path, nargs="?", help="input image (omit with --serve)")
    parser.add_argument("--cache-dir", type=Path, default=spec.DEFAULT_CACHE_DIR,
                        help="model, pack and build root (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                        help="output directory (default: %(default)s)")
    parser.add_argument("--max-new-tokens", type=int, default=spec.MAX_NEW_TOKENS,
                        help="generation cap (default and maximum: %(default)s)")
    parser.add_argument("--stats", action="store_true",
                        help=f"also write {METRICS_NAME}")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature; 0 keeps the greedy decode (default: 0)")
    parser.add_argument("--seed", type=int, default=0,
                        help="sampling seed; sample k uses seed + k (default: 0)")
    parser.add_argument("--samples", type=int, default=1,
                        help="samples per image; >1 writes sample-<k>/ (default: 1)")
    parser.add_argument("--cache-images", type=int, default=2,
                        help="serve-mode LRU of prepared prefixes+prefills, keyed by pixels; "
                             "one image sampled N times pays vision+prefill once (default: 2)")
    parser.add_argument("--serve", action="store_true",
                        help="read image paths from stdin, loading the model once; "
                             "each request writes to <output-dir>/<image stem>/")
    return parser


def check_generation(args) -> None:
    """Validate the generation flags; every request path calls this first."""
    check_limits(args.max_new_tokens)
    if args.temperature < 0:
        raise CliError(f"--temperature must be >= 0, got {args.temperature}")
    if args.samples < 1:
        raise CliError(f"--samples must be >= 1, got {args.samples}")
    if args.cache_images < 0:
        raise CliError(f"--cache-images must be >= 0, got {args.cache_images}")


def check_limits(max_new_tokens: int, prefix_len: int = 0) -> int:
    """Validate the generation cap and return the cache capacity it needs."""
    if not 1 <= max_new_tokens <= spec.MAX_NEW_TOKENS:
        raise CliError(f"--max-new-tokens must be 1..{spec.MAX_NEW_TOKENS}, "
                       f"got {max_new_tokens}")
    capacity = prefix_len + max_new_tokens
    if capacity > spec.MAX_POSITIONS:
        raise CliError(f"a {prefix_len}-token prefix plus {max_new_tokens} new tokens "
                       f"needs {capacity} positions; the model has {spec.MAX_POSITIONS}")
    return capacity


def check_image(image: Path) -> Path:
    """Require a decodable image header before anything expensive runs."""
    from PIL import Image

    if not image.is_file():
        raise CliError(f"no image at {image}")
    try:
        with Image.open(image) as probe:
            probe.size, probe.mode
    except Exception as error:
        raise CliError(f"cannot read {image}: {error}") from error
    return image


def output_targets(output_dir: Path, stats: bool):
    targets = [Path(output_dir) / TEXT_NAME, Path(output_dir) / SVG_NAME]
    if stats:
        targets.append(Path(output_dir) / METRICS_NAME)
    return targets


def require_absent(targets) -> None:
    """Refuse up front instead of leaving a stale SVG behind a failed rerun."""
    for target in targets:
        if target.exists():
            raise CliError(f"{target} already exists; move it aside first")


def extract_svg(text: str):
    """The first complete, parseable ``<svg>...</svg>`` in ``text``, else None.

    A pull parser stops at the root's closing tag, so a document whose root
    carries nested ``<svg>`` elements comes back whole instead of being cut at
    the first inner close. Ported from upstream PR #7 (``svg_output.py``).
    """
    opening = SVG_OPEN.search(text)
    if opening is None:
        return None
    start = opening.start()
    cursor = start
    parser = ElementTree.XMLPullParser(events=("start", "end"))
    depth = 0
    try:
        for closing in SVG_CLOSE.finditer(text, start):
            end = closing.end()
            parser.feed(text[cursor:end])
            cursor = end
            if hasattr(parser, "flush"):
                parser.flush()
            for event, _ in parser.read_events():
                depth += 1 if event == "start" else -1
                if depth == 0:
                    return text[start:end]
    except ElementTree.ParseError:
        return None
    return None


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _serve(args) if args.serve else _run(args)
    except (CliError, RuntimeError) as error:
        print(f"infer_npu: {error}", file=sys.stderr)
        return 1


def image_key(image) -> str:
    """Content key of one prepared image: exactly the pixels the tower sees."""
    return hashlib.sha256(image.tobytes()).hexdigest()


def sample_token(logits, temperature: float, generator=None) -> int:
    """One token from ``softmax(logits / temperature)``; argmax at temperature 0."""
    import numpy as np

    if temperature <= 0:
        return int(np.argmax(logits.numpy()))
    import torch

    scores = logits.to(torch.float32).div(temperature).softmax(-1)
    return int(torch.multinomial(scores, 1, generator=generator))


class ImageCache:
    """The last ``capacity`` images' prefixes and prefills, keyed by pixels.

    One sample of an image needs its 1057-row prefix and its 1060-row prefill
    K/V (65 MB host-side) again; regenerating them costs vision + prefill
    (~3.6 s) per sample. The cache reuses both, so a sampled image pays them
    once and each further sample only decodes.
    """

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.entries = collections.OrderedDict()

    def get(self, key):
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def put(self, key, value) -> None:
        if self.capacity <= 0:
            return
        self.entries[key] = value
        self.entries.move_to_end(key)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self.entries)


class Stack:
    """One loaded model, NPU device and kernels, reused across requests.

    A request builds its own :class:`Decoder` -- K/V cache, RoPE tables, the
    attention callable -- and shares nothing mutable with the previous one, so
    the 4.2 s model load and pack flush are paid once per process instead of
    once per image.
    """

    def __init__(self, cache_dir: Path, image_cache: int = 2):
        from svg_npu import cpu_attention, decode, gemv, model as oracle

        self.decode = decode
        self.oracle = oracle
        self.native = cpu_attention.load(cache_dir)
        self.device = gemv.Device(cache_dir)
        self.model, self.tokenizer = oracle.load_model(cache_dir)
        self.weight_bytes = self.device.weight_bytes
        self.images = ImageCache(image_cache)

    def request(self, image: Path, output_dir: Path, max_new_tokens: int, *,
                stats: bool, load_s: float, release_model: bool = False,
                temperature: float = 0.0, seed: int = 0) -> dict:
        """Serve one sample of an image; writes the outputs and returns the metrics."""
        import numpy as np

        oracle = self.oracle
        request_started = time.perf_counter()
        prepared = oracle.prepare_image(image)
        key = image_key(prepared)
        cached = self.images.get(key)
        if cached is not None:
            prefix, hidden, past = cached
            vision_s = prefill_s = 0.0
        else:
            prefix = oracle.prefix_from_image(self.model, self.tokenizer, prepared)
            vision_s = time.perf_counter() - request_started
            began = time.perf_counter()
            hidden, past = oracle.prefill(self.model, prefix)
            prefill_s = time.perf_counter() - began
            self.images.put(key, (prefix, hidden, past))
        image_cached = cached is not None
        capacity = check_limits(max_new_tokens, prefix.shape[1])
        decoder = self.decode.Decoder(self.model, self.device, cpu_attention=self.native)
        decoder.seed(past, capacity)
        if release_model:
            _release(self.model)
        generator = None
        if temperature > 0:
            import torch

            generator = torch.Generator().manual_seed(int(seed))

        before = dict(self.device.dispatches)
        generated, steps, decode_s, ttft_s = [], 0, [], None
        stop_reason, failure = "token_limit", None
        try:
            logits = decoder.head(hidden[0, 0])
            ttft_s = time.perf_counter() - request_started
            for _ in range(max_new_tokens):
                token = sample_token(logits, temperature, generator)
                if token == spec.EOS_TOKEN_ID:
                    stop_reason = "eos"
                    break
                generated.append(token)
                if len(generated) >= max_new_tokens:
                    break
                began = time.perf_counter()
                logits = decoder.step(token)
                decode_s.append(time.perf_counter() - began)
                steps += 1
        except BaseException as error:
            stop_reason, failure = "error", error

        text = self.tokenizer.decode(generated).strip()
        output_dir.mkdir(parents=True, exist_ok=True)
        if failure is None or generated:
            (output_dir / TEXT_NAME).write_text(text, encoding="utf-8")
        counters = {kind: self.device.dispatches[kind] - before[kind] for kind in before}
        metrics = _metrics(self.device, generated, steps, stop_reason, load_s, vision_s,
                           prefill_s, ttft_s, decode_s, dispatches=counters)
        metrics["image_cached"] = image_cached
        if stats:
            (output_dir / METRICS_NAME).write_text(json.dumps(metrics, indent=1) + "\n",
                                                  encoding="utf-8")
        if failure is not None:
            raise failure

        svg = extract_svg(text)
        if svg is None:
            raise CliError(f"Incomplete SVG. See {output_dir / TEXT_NAME}.")
        (output_dir / SVG_NAME).write_text(svg, encoding="utf-8")
        return metrics


def sample_dir(base: Path, index: int, samples: int) -> Path:
    """``base`` for one sample, ``base/sample-<k>`` when several are requested."""
    return base / (f"sample-{index + 1}" if samples > 1 else "")


def _load_stack(cache_dir: Path, image_cache: int = 2):
    from svg_npu import gemv

    gemv.preflight()
    cache_dir = Path(cache_dir).expanduser().resolve()
    spec.require_pack(cache_dir)
    gemv.require_build(cache_dir)
    began = time.perf_counter()
    stack = Stack(cache_dir, image_cache=image_cache)
    return stack, time.perf_counter() - began


def _run(args) -> int:
    if args.image is None:
        raise CliError("an image is required (or use --serve)")
    check_generation(args)
    image = check_image(Path(args.image))
    base = Path(args.output_dir)
    targets = [sample_dir(base, index, args.samples) for index in range(args.samples)]
    for target in targets:
        require_absent(output_targets(target, args.stats))

    stack, load_s = _load_stack(args.cache_dir, image_cache=1 if len(targets) > 1 else 0)
    for index, target in enumerate(targets):
        stack.request(image, target, args.max_new_tokens, stats=args.stats,
                      load_s=load_s, release_model=index == len(targets) - 1,
                      temperature=args.temperature, seed=args.seed + index)
    return 0


def _serve(args) -> int:
    if args.image is not None:
        raise CliError("--serve reads image paths from stdin; drop the positional image")
    check_generation(args)
    stack, load_s = _load_stack(args.cache_dir, image_cache=args.cache_images)
    base = Path(args.output_dir)
    print(json.dumps({"ready": True, "load_s": round(load_s, 3),
                      "native_attention": stack.native is not None,
                      "image_cache": args.cache_images}), flush=True)

    failed = consecutive = 0
    for line in sys.stdin:
        name = line.strip()
        if not name or name.startswith("#"):
            continue
        image = Path(name)
        checked = None
        for index in range(args.samples):
            output_dir = sample_dir(base / image.stem, index, args.samples)
            try:
                checked = checked or check_image(image)
                require_absent(output_targets(output_dir, args.stats))
                metrics = stack.request(
                    checked, output_dir, args.max_new_tokens, stats=args.stats,
                    load_s=0.0, temperature=args.temperature, seed=args.seed + index)
            except Exception as error:
                failed += 1
                consecutive += 1
                print(json.dumps({"image": name, "sample": index + 1,
                                  "error": f"{type(error).__name__}: {error}"}), flush=True)
                print(f"infer_npu: {name}: {error}", file=sys.stderr)
                if consecutive >= 3:
                    print(f"infer_npu: {consecutive} consecutive failures; stopping",
                          file=sys.stderr)
                    return 1
                continue
            consecutive = 0
            print(json.dumps({"image": name, "sample": index + 1, **metrics}), flush=True)
    return 1 if failed else 0


def _metrics(device, generated, steps, stop_reason, load_s, vision_s, prefill_s,
             ttft_s, decode_s, *, dispatches=None) -> dict:
    import numpy as np
    decode_ms = np.asarray(decode_s, np.float64) * 1e3
    return {
        "model_revision": spec.REVISION,
        "runtime": "hrx",
        "device": device.placement,
        "completed_dispatches": dict(device.dispatches if dispatches is None else dispatches),
        "weight_bytes": device.weight_bytes,
        "generated_tokens": len(generated),
        "decode_steps": steps,
        "stop_reason": stop_reason,
        "load_s": round(load_s, 3),
        "vision_s": round(vision_s, 3),
        "prefill_s": round(prefill_s, 3),
        "ttft_s": None if ttft_s is None else round(ttft_s, 3),
        "decode_p50_ms": None if not steps else round(float(np.percentile(decode_ms, 50)), 2),
        "decode_p95_ms": None if not steps else round(float(np.percentile(decode_ms, 95)), 2),
        "decode_tokens_per_s": None if not steps else round(steps / float(decode_ms.sum()) * 1e3, 2),
    }


def _release(model) -> None:
    """Drop the vision tower and the prefill-only decoder weights."""
    import gc

    import torch

    for name in ("sam_model", "vision_model", "projector"):
        setattr(model.model, name, None)
    model.model.layers = torch.nn.ModuleList()
    model.lm_head = None
    gc.collect()


if __name__ == "__main__":
    sys.exit(main())
