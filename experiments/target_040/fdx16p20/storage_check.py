"""Check cross-volume publication and input streaming on the local reproduction volumes."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from avito_ranker.features.trajectory_encoder.files import corpus_dir
from avito_ranker.paths import root
from . import storage


if __name__=="__main__":
    with TemporaryDirectory(dir=root()) as staging, TemporaryDirectory(dir=corpus_dir("all")) as cold:
        src,dst=Path(staging)/"probe",Path(cold)/"probe"
        rng=np.random.default_rng(53)
        with src.open("wb") as f:
            for _ in range(96):
                f.write(rng.bytes(1<<20))
        ref=storage.digest(src)
        with src.open("rb") as f:
            f.seek(1987)
            tail=hashlib.file_digest(f,"sha256").hexdigest()
        verified=storage.publish_file(src,dst)
        if verified and verified!=ref or storage.digest(dst)!=ref:
            raise ValueError("Cross-volume digest differs")
        with storage.read_payload(dst,1987) as (reader,regular):
            if hashlib.file_digest(reader,"sha256").hexdigest()!=tail:
                raise ValueError("Streamed bytes differ")
        record=dict(bytes=dst.stat().st_size,sha256=ref,native_windows_transport=not regular,offset=1987)
    Path(__file__).with_name("storage-check.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)
