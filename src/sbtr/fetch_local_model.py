"""Fetch the sbtr model and backbone files for offline use. The model and backbone are downloaded from Hugging Face, and the backbone is gated (requires a token)."""
import argparse
import json
from pathlib import Path
from huggingface_hub import snapshot_download, get_token
from huggingface_hub.errors import GatedRepoError
from sbtr import config
import sys
import shlex


def main(argv=None):

    repo_dir = Path(__file__).parent.parent
    default_model_dir = repo_dir / "model"

    p = argparse.ArgumentParser(description="Download sbtr model files for offline use (needs HF_TOKEN for the gated backbone).")
    p.add_argument(
        "--dest",
        default=default_model_dir,
        help="Local directory to store the model and backbone files. If it exists, the model and backbone will be downloaded into subdirectories 'model' and 'backbone'. If 'cache' is specified, the model and backbone will be downloaded into the Hugging Face cache directory.")
    p.add_argument("--revision", default=config.HF_REVISION)
    p.add_argument("--token", default=None,
                help="Hugging Face token (default: HF_TOKEN or the stored login). Needed once, for the gated backbone.")
    args = p.parse_args(argv)
    token = args.token or get_token()

    # check that args.dest is a directory path (create it if it doesn't exist) or "cache"
    if args.dest != "cache" and not Path(args.dest).is_dir():
        Path(args.dest).mkdir(parents=True, exist_ok=True)
    
    model_dir = Path(snapshot_download(
        config.MODEL_CONFIG["model_name"], revision=args.revision, token=token,
        local_dir=f"{args.dest}/model" if args.dest != "cache" else None,
    ))

    cfg = json.loads((model_dir / "config.json").read_text())
    try:
        backbone_dir = snapshot_download(
            cfg["backbone_name"], revision=cfg.get("backbone_revision"), token=token,
            allow_patterns=["*.json", "*.py", "*.txt"],
            local_dir=f"{args.dest}/backbone" if args.dest != "cache" else None,
        )
    except GatedRepoError:
        sys.exit(f"{cfg['backbone_name']} is gated: accept its terms on huggingface.co with the account that owns the token, then retry with HF_TOKEN set or `hf auth login`.")

    print(f"model:    {model_dir}\nbackbone: {backbone_dir}", file=sys.stderr)
    print(f"export SBTR_MODEL_DIR={shlex.quote(str(model_dir))}")
    print(f"export SBTR_BACKBONE_DIR={shlex.quote(str(backbone_dir))}")

if __name__ == "__main__":
    main()