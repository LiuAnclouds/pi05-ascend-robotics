from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

try:
    from huggingface_hub import HfApi, hf_hub_download
except ModuleNotFoundError:
    HfApi = hf_hub_download = None

from pi05_ascend.constants import DEFAULT_STATS, DEFAULT_TOKENIZER, DEFAULT_WEIGHTS, MODELS_ROOT, PROJECT_ROOT
from pi05_ascend.logger import setup_logger

_logger = setup_logger(__name__)

RUNTIME_FILES = (
    ("models/tokenizer.model", DEFAULT_TOKENIZER),
    ("config/norm_stats.json", DEFAULT_STATS),
    ("outputs/om/part1.om", MODELS_ROOT / "om" / "part1.om"),
    ("outputs/om/part2.om", MODELS_ROOT / "om" / "part2.om"),
)
WEIGHTS_FILE = ("models/weights/model.safetensors", DEFAULT_WEIGHTS / "model.safetensors")


def download_models(repo: str, revision: str, weights: bool = False) -> None:
    """Install a published Hugging Face model bundle into config/models/ atomically."""
    if HfApi is None or hf_hub_download is None:
        raise RuntimeError("Install huggingface-hub to download a published model bundle")
    commit = HfApi().model_info(repo, revision=revision).sha
    files = (*RUNTIME_FILES, WEIGHTS_FILE) if weights else RUNTIME_FILES
    _logger.info("Downloading bundle | repo=%s commit=%s", repo, commit[:12])
    with tempfile.TemporaryDirectory(prefix=".model-download-", dir=PROJECT_ROOT) as folder:
        for name, _ in files:
            hf_hub_download(repo_id=repo, filename=name, revision=commit, local_dir=folder)
        for name, _ in files:
            source = Path(folder) / name
            if not source.is_file() or source.stat().st_size == 0:
                raise RuntimeError(f"Downloaded file is missing or empty: {name}")
        for name, target in files:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(Path(folder) / name, target)
            _logger.info("Saved %s", target.relative_to(PROJECT_ROOT))


def main() -> None:
    """CLI entry point for fetching runtime OM bundles."""
    parser = argparse.ArgumentParser(
        description="Download a published Hugging Face model bundle into the project layout.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--repo", required=True, help="Published Hugging Face repository: owner/name")
    parser.add_argument("--revision", default="main", help="Tag, branch, or commit")
    parser.add_argument("--weights", action="store_true", help="Also fetch PyTorch safetensors weights")
    args = parser.parse_args()
    download_models(args.repo, args.revision, args.weights)


if __name__ == "__main__":
    main()
