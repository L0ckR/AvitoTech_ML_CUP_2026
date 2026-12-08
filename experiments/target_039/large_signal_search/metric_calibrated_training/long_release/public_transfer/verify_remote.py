"""Read only the nine user-linked ODS artifacts and hash their response bodies."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
RECEIPTS = [
    "experiments/neural_fulltrain_20261117/public-result-r02.json",
    "experiments/sid_pilot_20261118/public-result.json",
    "experiments/sid_next_item/public-result.json",
    "experiments/sid_next_item/segments/public-result-51-119.json",
    "experiments/target_039/architecture/depth/public-result-long-feeds.json",
    "experiments/target_039/full_randomized_refit/public-result.json",
    "experiments/target_039/position_permutation/refit/gate120/public-result.json",
    "experiments/target_039/large_signal_search/choice_expert/release/public-result.json",
    "experiments/target_039/large_signal_search/exact_covisits/recent/public-result.json",
]


def fetch(path):
    receipt = json.loads((ROOT / path).read_text())
    url = receipt["ods_file"]
    prefix = "https://storage.yandexcloud.net/ds-ods/files/submissions/abe51048-4772-4e93-86d0-9893c15067b2/"
    assert url.startswith(prefix) and url.endswith("/" + receipt["filename"])
    with urlopen(url, timeout=60) as response:
        assert response.geturl() == url
        return receipt["filename"], hashlib.file_digest(response, "sha256").hexdigest()


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        digests = dict(executor.map(fetch, RECEIPTS))
    (HERE / "remote-sha256.json").write_text(json.dumps(digests, indent=2) + "\n")
