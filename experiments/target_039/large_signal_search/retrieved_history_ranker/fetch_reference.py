"""Fetch only the licensed model sources and license from a fixed public revision."""
import hashlib
import json
from pathlib import Path
import subprocess
import base64

REVISION = "aeb69b77d3c23fc5ce05d126a0899a65fe4e7027"
REPO = "hivaze/avito-personal-ranking-2026"
DEST = Path("/tmp/avito-retrieved-history-ranker/reference")


def fetch():
    api = f"https://api.github.com/repos/{REPO}/contents"
    def read(url):
        return json.loads(subprocess.check_output(
            ["curl", "-4fsSL", "--retry", "2", "--connect-timeout", "5", "--max-time", "18", url]))
    model = read(f"{api}/avito_ranker/model?ref={REVISION}")
    support = ["LICENSE", "avito_ranker/paths.py", "avito_ranker/data/flatten.py", "avito_ranker/io.py",
               "avito_ranker/training/optim.py"]
    for entry in [*model, *(read(f"{api}/{path}?ref={REVISION}") for path in support)]:
        path = Path(entry["path"])
        if path.as_posix() not in support and (path.parent.as_posix() != "avito_ranker/model" or path.suffix != ".py"):
            raise ValueError(path)
        dest = DEST / path
        if dest.exists():
            data = dest.read_bytes()
        else:
            content = entry if "content" in entry else read(entry["url"])
            data = base64.b64decode(content["content"])
        blob = b"blob " + str(len(data)).encode() + bytes([0]) + data
        if hashlib.sha1(blob).hexdigest() != entry["sha"]:
            raise ValueError(f"Git blob hash differs for {path}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(path, len(data), flush=True)


if __name__ == "__main__":
    fetch()
