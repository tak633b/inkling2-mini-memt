"""Hugging Face Hub resolution helpers for Inkling-2-Mini 3-bit MLX + MemT sidecar weights."""

from __future__ import annotations

from pathlib import Path

DEFAULT_BASE_MODEL = "mlx-community/Inkling-2-Mini-oQ3e-mtp"
DEFAULT_MEMT_REPO = "tak633b/inkling2-mini-memt"
DEFAULT_MEMT_FILE = "inkling2-memt-phase4-reflective-h24-bf16.safetensors"


def default_state_path() -> Path:
    d = Path.home() / ".inkling-memt"
    d.mkdir(parents=True, exist_ok=True)
    return d / "memory_state.safetensors"


def resolve_base_model(model_arg: str) -> str:
    """Return local path if it exists on disk, otherwise auto-download from Hugging Face Hub."""
    p = Path(model_arg).expanduser()
    if p.exists():
        return str(p)
    from huggingface_hub import snapshot_download

    print(f"[HUB] Resolving base model '{model_arg}' (cached after first download)...", flush=True)
    return snapshot_download(repo_id=model_arg)


def resolve_memt_weights(memt_arg: str) -> str:
    """Resolve MemT sidecar `.safetensors` path from local disk or Hugging Face (`repo` or `repo:file`)."""
    if not memt_arg:
        memt_arg = f"{DEFAULT_MEMT_REPO}:{DEFAULT_MEMT_FILE}"
    p = Path(memt_arg).expanduser()
    if p.exists():
        return str(p)

    from huggingface_hub import hf_hub_download

    if ":" in memt_arg and not memt_arg.startswith("/"):
        repo_id, filename = memt_arg.split(":", 1)
    else:
        repo_id, filename = memt_arg, DEFAULT_MEMT_FILE
    print(f"[HUB] Resolving MemT sidecar '{repo_id}/{filename}' (561 MB, cached after first download)...", flush=True)
    return hf_hub_download(repo_id=repo_id, filename=filename)
