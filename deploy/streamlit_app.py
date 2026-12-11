"""Streamlit Community Cloud entry point for the public upload demo."""

from hashlib import file_digest
import os
from pathlib import Path
import sys

os.environ["ODIR_PUBLIC_DEMO"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# These two artifacts belong to the v1 cutoffs shipped in evaluation/thresholds.csv.
CHECKPOINTS = {
    "both_eyes.pt": "aad79ed558c60631eeba9cbc2124c69ee0fb4be9e61fdc51398ca30123506d0a",
    "left_eye.pt": "3d6cc91db9e6372afa032b1f1d684efd2c60a36f9de5b7266545c14fa131e089",
}


def matches_checkpoint(path: Path, digest: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest() == digest


@st.cache_resource(show_spinner="Preparing the research models…")
def prepare_checkpoints() -> bool:
    directory = ROOT / "checkpoints"
    missing = {name: digest for name, digest in CHECKPOINTS.items()
               if not matches_checkpoint(directory / name, digest)}
    if missing:
        from huggingface_hub import hf_hub_download

        for filename in missing:
            hf_hub_download(
                repo_id=st.secrets["ODIR_HF_MODEL_REPO"], filename=filename,
                token=st.secrets["ODIR_HF_TOKEN"], local_dir=directory,
            )
        if any(not matches_checkpoint(directory / name, digest) for name, digest in missing.items()):
            raise ValueError("The host has checkpoint files that differ from the v1 release.")
    return True


def run() -> None:
    try:
        prepare_checkpoints()
    except Exception:
        st.error("The demo could not prepare its model files. The owner should check the private model repository, read token, and checkpoint files.")
        st.stop()
    from app import main

    main()


if __name__ == "__main__":
    run()
