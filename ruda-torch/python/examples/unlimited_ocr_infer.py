"""Run ``baidu/Unlimited-OCR-2`` or ``baidu/Unlimited-OCR`` on ``ruda:0`` without editing model code.

Examples::

    # Single-page OCR on ruda:0
    python ruda-torch/python/examples/unlimited_ocr_infer.py \\
        --model baidu/Unlimited-OCR-2 \\
        --images page_1.jpg \\
        --output-dir ./ocr_out \\
        --stats

    # Multi-page one-shot OCR from a directory of page images or a PDF
    python ruda-torch/python/examples/unlimited_ocr_infer.py \\
        --model baidu/Unlimited-OCR-2 \\
        --pdf document.pdf \\
        --max-pages 8 \\
        --output-dir ./ocr_out
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
import time

# Enable asynchronous RUDA dispatch before importing ruda_torch so fine-grained
# MoE expert projections do not serialize on the host after every kernel launch.
os.environ.setdefault("RUDA_TORCH_ASYNC", "1")

import torch  # noqa: E402
import ruda_torch  # noqa: E402


def _collect_images_from_dir(directory: Path, max_pages: int = 0) -> list[str]:
    candidates = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    ]

    def _sort_key(path: Path) -> tuple[int, int | str]:
        match = re.search(r"(\d+)", path.stem)
        return (0, int(match.group(1))) if match else (1, path.name.lower())

    candidates.sort(key=_sort_key)
    if max_pages > 0:
        candidates = candidates[:max_pages]
    return [str(p) for p in candidates]


def _render_pdf_to_images(pdf_path: Path, dpi: int = 200, max_pages: int = 0) -> list[str]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError(
            "PDF input requires PyMuPDF; install it with `pip install pymupdf`"
        ) from exc

    doc = fitz.open(str(pdf_path))
    out_dir = Path(tempfile.mkdtemp(prefix="ruda_uocr_pdf_"))
    matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    rendered: list[str] = []
    try:
        total = len(doc) if max_pages <= 0 else min(len(doc), max_pages)
        for idx in range(total):
            out_file = out_dir / f"page_{idx + 1:04d}.png"
            doc[idx].get_pixmap(matrix=matrix).save(str(out_file))
            rendered.append(str(out_file))
    finally:
        doc.close()
    return rendered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="baidu/Unlimited-OCR-2",
        help="Hugging Face repo ID or local directory for Unlimited-OCR(-2)",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        default=None,
        help="One or more page image files in reading order",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Directory containing page images",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="PDF file to render and parse",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Render DPI when --pdf is used (default: 200)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Maximum number of pages to process (0 = all)",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
        help="Model parameter dtype on ruda:0 (default: auto -> bfloat16 on SM80+, float16 on SM75)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./output/ruda_unlimited_ocr"),
        help="Output directory for recognized Markdown/results",
    )
    parser.add_argument(
        "--enable-triton",
        action="store_true",
        help="Route Triton sparse kernels through ruda_triton instead of dense SDPA fallback",
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Disable structural RUDA MoE/RMSNorm/SwiGLU/sparse-decode inference optimizations",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Parallel page batch size when parsing multiple independent pages (default: 16; 1 = multi-page single-context)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print RUDA native execution counters after inference",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = sum(x is not None for x in (args.images, args.image_dir, args.pdf))
    if sources != 1:
        raise SystemExit("Specify exactly one of --images, --image-dir, or --pdf")

    if args.images is not None:
        pages = list(args.images[: args.max_pages] if args.max_pages > 0 else args.images)
    elif args.image_dir is not None:
        pages = _collect_images_from_dir(args.image_dir, max_pages=args.max_pages)
    else:
        pages = _render_pdf_to_images(args.pdf, dpi=args.dpi, max_pages=args.max_pages)

    if not pages:
        raise SystemExit("No input page images found")

    # Redirect hardcoded `.cuda()` and `torch.autocast("cuda")` calls inside
    # Unlimited-OCR's remote modeling code onto `ruda:0`.
    ruda_torch.transfer_to_ruda(enable_triton=args.enable_triton)

    from transformers import AutoModel, AutoTokenizer

    dtype_map = {
        "auto": torch.bfloat16 if ruda_torch.is_bf16_supported() else torch.float16,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch_dtype,
    ).eval()
    if not args.no_optimize:
        model, opt_report = ruda_torch.optimize_transformers_inference(
            model, return_report=True
        )
        print(f"[RUDA] Applied inference optimizations: {opt_report}", flush=True)
    model = model.cuda()
    ruda_torch.synchronize()
    load_sec = time.perf_counter() - t_load

    param_device = next(model.parameters()).device
    print(
        f"[RUDA] Loaded {args.model} onto {param_device} ({args.dtype}) in {load_sec:.2f}s",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    before_stats = ruda_torch.execution_stats() if args.stats else {}
    t_infer = time.perf_counter()

    if len(pages) == 1:
        result = model.infer(
            tokenizer,
            image_file=pages[0],
            output_path=str(args.output_dir),
            save_results=True,
        )
        text = result["text"] if isinstance(result, dict) and "text" in result else str(result)
    elif args.batch_size > 1 and hasattr(model, "infer_batch"):
        chunks = model.infer_batch(
            tokenizer,
            pages,
            output_path=str(args.output_dir),
            batch_size=args.batch_size,
            crop_mode=False,
            base_size=1024,
            image_size=1024,
            save_results=True,
        )
        text = "\n\n<PAGE>\n\n".join(str(c) for c in chunks)
    elif hasattr(model, "infer_multi"):
        multi_out = model.infer_multi(
            tokenizer,
            image_files=pages,
            output_path=str(args.output_dir),
            save_results=True,
        )
        text = multi_out[0] if isinstance(multi_out, tuple) else str(multi_out)
    else:
        chunks = []
        for idx, page in enumerate(pages, start=1):
            page_dir = args.output_dir / f"page_{idx:04d}"
            page_dir.mkdir(parents=True, exist_ok=True)
            res = model.infer(
                tokenizer,
                image_file=page,
                output_path=str(page_dir),
                save_results=True,
            )
            chunks.append(res["text"] if isinstance(res, dict) and "text" in res else str(res))
        text = "\n\n<PAGE>\n\n".join(chunks)

    ruda_torch.synchronize()
    infer_sec = time.perf_counter() - t_infer

    out_md = args.output_dir / "recognized.md"
    out_md.write_text(text, encoding="utf-8")
    print(
        f"[RUDA] Parsed {len(pages)} page(s) in {infer_sec:.2f}s -> {out_md}",
        flush=True,
    )

    if args.stats:
        after_stats = ruda_torch.execution_stats()
        delta = {
            k: after_stats[k] - before_stats.get(k, 0)
            for k in after_stats
            if after_stats[k] - before_stats.get(k, 0) != 0
        }
        print("[RUDA] Inference execution stats delta:", json.dumps(delta, indent=2))


if __name__ == "__main__":
    main()
