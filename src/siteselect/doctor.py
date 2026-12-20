"""Run with python -m siteselect.doctor. Offline unless explicitly authorized."""
import argparse
import subprocess
import sys
from importlib.metadata import version

import httpx

from siteselect.config import KEYS, ROOT, load_settings, protected
from siteselect.providers.checks import probes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Authorize up to five provider requests")
    args = parser.parse_args(argv)
    print("Python", sys.version.split()[0])
    try:
        if not protected(ROOT):
            print("STOP: .env must be ignored and untracked")
            return 1
        print("Git protection OK")
        for name in ("langchain", "langchain-text-splitters", "langgraph", "langchain-google-genai",
                     "langchain-mistralai", "pinecone", "rank-bm25", "pydantic",
                     "python-dotenv", "streamlit", "httpx"):
            print(name, version(name))
        check = subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check",
                                "--no-cache-dir", "check"], capture_output=True)
        if check.returncode:
            print("STOP: dependency check failed")
            return 1
        settings = load_settings()
        for key in KEYS:
            print(key, "configured" if key in settings.keys else "missing or placeholder")
        if len(settings.keys) != len(KEYS):
            return 1
        if not args.live:
            print("Offline checks passed. Provider access untested.")
            return 0
        with httpx.Client(timeout=20, trust_env=False) as client:
            for label, error in probes(settings, client):
                print(label, error or "OK", flush=True)
                if error:
                    return 1
        return 0
    except Exception:
        print("STOP: check local configuration, file permissions (600) and dependencies")
        return 1


if __name__ == "__main__":
    sys.exit(main())
