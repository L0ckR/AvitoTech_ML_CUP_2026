"""Stage only the official train members absent from the local 64-shard feature cache."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

from experiments.target_039.position_permutation.score import reference
from prepare import SOURCE


WORK = Path("/tmp/avito-position-refit")
ARCHIVE = Path("/tmp/avito-ml-cup-2026/competition-index.zip")
LOCAL = Path("/tmp/avito-hindsight-expanded-039/inventory.json")
SCRATCH = Path("/mnt/c/Users/doly2/AppData/Local/Temp/avito-position-refit-20261120/raw")


def fetch_member(info):
    if info.compress_type != 0 or info.flag_bits & 1:
        raise ValueError("Expected a stored unencrypted member of the official ZIP")
    start, end = info.header_offset, info.header_offset + info.file_size + 1023
    request = Request(SOURCE + f"?refit_shard={start}", headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=120) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                    raise ValueError("Bad response range for raw train member")
                content = response.read(end - start + 2)
            if len(content) != end-start+1 or content[:4] != b"PK\x03\x04":
                raise ValueError("Wrong ZIP member header or length")
            namelen, extra = struct.unpack_from("<HH", content, 26)
            if content[30:30+namelen].decode() != info.filename:
                raise ValueError("Wrong member name in ZIP header")
            offset = 30+namelen+extra
            data = content[offset:offset+info.file_size]
            if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                raise ValueError("Original ZIP CRC mismatch")
            return data
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def stage():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    sources = json.loads(LOCAL.read_text())
    with ZipFile(ARCHIVE) as archive:
        parts = [archive.getinfo("competition/train/impressions/" + p.name)
                 for p in sorted((reference.PREPARED / "train").glob("*.parquet"))]
    def obtain(info):
        name = Path(info.filename).name
        path = Path(sources[name]["path"]) if name in sources else SCRATCH / name
        if not path.exists():
            data = fetch_member(info)
            partial = path.with_suffix(".partial")
            partial.write_bytes(data)
            partial.replace(path)
            print("Staged", name[:10], flush=True)
        if path.stat().st_size != info.file_size or zlib.crc32(path.read_bytes()) != info.CRC:
            raise ValueError(f"Local member differs from official ZIP: {path}")
        return name, str(path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        inventory = dict(pool.map(obtain, parts))
    if len(inventory) != 64:
        raise ValueError("Incomplete 64-shard inventory")
    (WORK / "raw-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print("Verified", len(inventory), "raw shards")


if __name__ == "__main__":
    stage()
