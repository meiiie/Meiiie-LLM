"""One-command uploader for the Meiiie Ngo 1.2 HuggingFace Hub release bundle.

Usage:
    set HF_TOKEN=hf_...
    py d:\Meiiie\publish\hf_model_card_1b_v4\upload_to_hf.py --repo-id hacamy123456/Meiiie-Ngo-1.2
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


BUNDLE_DIR = Path(__file__).resolve().parent
DEFAULT_CKPT = BUNDLE_DIR.parents[1] / "runs" / "meiiie_1b_v4_final.pt"
DEFAULT_PAPER = BUNDLE_DIR.parents[1] / "paper" / "meiiie_ngo_1_2_technical_report_vi.pdf"


def main() -> None:
    p = argparse.ArgumentParser(description="Upload Meiiie Ngo 1.2 release bundle to HuggingFace Hub")
    p.add_argument("--repo-id", default="hacamy123456/Meiiie-Ngo-1.2")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--paper", type=Path, default=DEFAULT_PAPER)
    p.add_argument("--private", action="store_true")
    p.add_argument("--skip-weights", action="store_true", help="Upload only model card, tokenizer, config, assets, and PDF")
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit("Missing HF_TOKEN environment variable. Run: $env:HF_TOKEN = 'hf_...'")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    # 1. Upload bundle metadata, model card, tokenizer, config, and benchmark figures
    api.upload_folder(
        folder_path=str(BUNDLE_DIR),
        repo_id=args.repo_id,
        repo_type="model",
        ignore_patterns=["upload_to_hf.py", "__pycache__/*"],
        commit_message="Upload Meiiie Ngo 1.2 model card, config, VN-BPE-32k tokenizer, and benchmark assets",
    )

    # 2. Upload Vietnamese technical report PDF if built
    if args.paper.exists():
        api.upload_file(
            path_or_fileobj=str(args.paper),
            path_in_repo="meiiie_ngo_1_2_technical_report_vi.pdf",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload Meiiie Ngo 1.2 Vietnamese Technical Report PDF",
        )

    # 3. Upload BF16 champion weights (2.12 GB)
    if not args.skip_weights:
        if not args.checkpoint.exists():
            raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
        api.upload_file(
            path_or_fileobj=str(args.checkpoint),
            path_in_repo="meiiie_ngo_1_2_bf16.pt",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload Meiiie Ngo 1.2 BF16 champion checkpoint (CISPO v2b, 25B tokens from scratch)",
        )

    print(f"Successfully published https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
