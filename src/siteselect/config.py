"""Read only the local project file. Never interpolate environment variables."""
import re
import subprocess
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("GEMINI_API_KEY", "MISTRAL_API_KEY", "PINECONE_API_KEY")
MODELS = {
    "GEMINI_EMBEDDING_MODEL": "gemini-embedding-2",
    "GEMINI_CHAT_MODEL": "gemini-3.1-flash-lite",  # Comparison and assisted scoring
    "MISTRAL_CHAT_MODEL": "mistral-small-latest",
    "PINECONE_RERANK_MODEL": "bge-reranker-v2-m3",
}


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    keys: dict[str, SecretStr]
    models: dict[str, str]


def protected(root: Path) -> bool:
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True).returncode

    return (git("check-ignore", "--no-index", "-q", ".env") == 0
            and git("ls-files", "--error-unmatch", "--", ".env") == 1)


def load_settings(root: Path = ROOT) -> Settings:
    path = root / ".env"
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_mode & 0o077)):
        raise ValueError("Unsafe local credential file")
    values = dotenv_values(path, interpolate=False) if path.exists() else {}
    keys = {}
    for name in KEYS:
        value = (values.get(name) or "").strip()
        if (value and not value.lower().startswith(("replace_", "your_", "<", "$"))
                and not re.search(r"\s", value)):
            keys[name] = SecretStr(value)
    models = {k: values.get(k, default) for k, default in MODELS.items()}
    if any(not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,100}", v or "") for v in models.values()):
        raise ValueError("Invalid model configuration")
    if any(not re.fullmatch(r"gemini-[a-zA-Z0-9_.-]+", models[name])
           for name in ("GEMINI_CHAT_MODEL", "GEMINI_EMBEDDING_MODEL")):
        raise ValueError("Invalid Gemini model ID")
    return Settings(keys=keys, models=models)
