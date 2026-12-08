"""Cache the official archive once in a private CPU Kaggle notebook."""

import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

SOURCE = "https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip"
SIZE = 19_246_962_474


def main():
    output = Path("/kaggle/working")
    if shutil.disk_usage(output).free < SIZE + (256 << 20):
        raise OSError("Not enough output space for the official archive")
    partial = output / "competition.zip.partial"
    started = time.monotonic()
    block = 32 << 20
    with partial.open("wb") as target:
        target.truncate(SIZE)
        descriptor = target.fileno()

        def fetch(start):
            end = min(start + block, SIZE) - 1
            for attempt in range(5):
                try:
                    request = Request(SOURCE, headers={"Range": f"bytes={start}-{end}",
                                                       "Accept-Encoding": "identity"})
                    with urlopen(request, timeout=120) as response:
                        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                            raise ValueError("Server returned an unexpected range")
                        data = response.read(end - start + 2)
                    if len(data) != end - start + 1:
                        raise ValueError("Incomplete range")
                    offset = 0
                    while offset < len(data):
                        written = os.pwrite(descriptor, data[offset:], start + offset)
                        if not written:
                            raise OSError("Short disk write")
                        offset += written
                    return len(data)
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt)

        received = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(fetch, start) for start in range(0, SIZE, block)]
            for number, future in enumerate(as_completed(futures), 1):
                received += future.result()
                if number % 16 == 0 or number == len(futures):
                    print(json.dumps({"downloaded": received, "total": SIZE,
                                      "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)
    with ZipFile(partial) as archive:
        counts = {split: sum(name.startswith(f"competition/{split}/impressions/")
                             and name.endswith(".parquet") for name in archive.namelist())
                  for split in ("train", "val", "test")}
        if counts != {"train": 512, "val": 64, "test": 64}:
            raise ValueError(f"Unexpected archive contents: {counts}")
        if archive.testzip() is not None:
            raise ValueError("Archive CRC validation failed")
    digest = hashlib.sha256()
    with partial.open("rb") as source:
        for chunk in iter(lambda: source.read(32 << 20), b""):
            digest.update(chunk)
    partial.replace(output / "competition.zip")
    report = {"state": "completed", "source": SOURCE, "bytes": SIZE, "sha256": digest.hexdigest(),
              "shards": counts, "all_members_crc_verified": True,
              "elapsed_s": round(time.monotonic() - started, 1)}
    (output / "archive.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
