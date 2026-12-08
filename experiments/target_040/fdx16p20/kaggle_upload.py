"""Upload one staged private FDX dataset, persisting Kaggle's native resumable transfer state."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit


def upload(folder, state):
    # The system /tmp can disappear on reboot. Kaggle stores resumable upload URLs under TMPDIR.
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    state.chmod(0o700)
    os.environ["TMPDIR"] = str(state.resolve())
    import tempfile
    tempfile.tempdir = str(state.resolve())
    from kaggle.api.kaggle_api_extended import KaggleApi

    class FileProgress(KaggleApi):
        def _upload_file(self, file_name, full_path, *args, **kwargs):
            print(f"Transferring {file_name} ({Path(full_path).stat().st_size:,} bytes)", flush=True)
            result = super()._upload_file(file_name, full_path, *args, **kwargs)
            print(f"Accepted {file_name}", flush=True)
            return result

    api = FileProgress()
    api.authenticate()
    ref = json.loads((folder / "dataset-metadata.json").read_text())["id"]
    with (state / (ref.split("/")[1] + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(6):
            try:
                result = api.dataset_create_new(str(folder), public=False, quiet=True, convert_to_csv=False)
                if result.error:
                    if "already in use" in result.error:
                        found = api.dataset_list(mine=True, search=ref.split("/")[1]) or []
                        if any(item.ref == ref and item.is_private for item in found):
                            print(f"Existing private dataset {ref}, check its manifest before launching", flush=True)
                            return
                    raise RuntimeError(result.error)
                if str(result.status).lower() not in ("ok","success"):
                    raise RuntimeError(f"Unexpected dataset creation status {result.status}")
                url = urlsplit(result.url or "")
                receipt = dict(ref=ref,status=result.status,url=f"{url.scheme}://{url.netloc}{url.path}",
                               unix_time=int(time.time()))
                (state/(ref.split("/")[1]+"-created.json")).write_text(json.dumps(receipt)+"\n")
                print(f"Created private dataset {ref} ({result.status})", flush=True)
                return
            except Exception as exc:
                detail = re.sub(r"https?://\S+", "[URL]", str(exc))
                response = getattr(exc,"response",None)
                if response is not None:
                    try:
                        body = response.json()
                        error = body.get("error",body)
                        reason = error.get("message",error.get("detail","")) if isinstance(error,dict) else str(error)
                    except (ValueError,AttributeError):
                        reason = response.text
                    reason = re.sub(r"https?://\S+|[\w+/=.-]{64,}", "[redacted]",str(reason))
                    detail += f" {urlsplit(response.url).path} {reason[:480]}"
                print(f"Upload attempt {attempt + 1}: {type(exc).__name__} {detail[:750]}", flush=True)
                if attempt == 5:
                    raise SystemExit(1)
                time.sleep(min(300, 10 * 2**attempt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("state", type=Path)
    args = parser.parse_args()
    upload(args.folder, args.state)
