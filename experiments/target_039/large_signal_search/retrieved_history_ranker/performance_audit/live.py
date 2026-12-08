"""Observe graph progress file publication; no CUDA or trainer imports."""
import json
from pathlib import Path
import statistics
import time

HERE=Path(__file__).resolve().parent
ROOT=Path("/tmp/avito-retrieved-history-ranker")


def main():
    previous,series={},[]
    end=time.monotonic()+124
    while time.monotonic()<end:
        for seed in (42,666):
            path=ROOT/"collab_input"/f"cross-buyer-graph-muon{seed}"/"progress.json"
            with path.open() as file:
                import os
                stat=os.fstat(file.fileno())
                d=json.load(file)
            if previous.get(seed)!=d["index"]:
                series.append(dict(seed=seed, index=d["index"], steps=d["steps"], time=stat.st_mtime,
                                   visits=d["last"]["visits"],candidates=d["last"]["candidates"]))
                previous[seed]=d["index"]
        time.sleep(.75)
    source={}
    for seed in (42,666):
        d=json.loads((ROOT/f"full-retrieval-muon{seed}"/"progress.json").read_text())
        rows=d["records"][-48:]
        fields=["seconds"]+(["prepare_seconds","train_seconds"] if "prepare_seconds" in rows[0] else [])
        source[str(seed)]={k:statistics.median(r[k] for r in rows) for k in fields}
        source[str(seed)]["median_source_wall_s_per_update"]=statistics.median(r["seconds"]/((r["visits"]+127)//128) for r in rows)
    result=dict(graph_publications=series,live_window_s=124,source_last48_shards=source)
    (HERE/"live.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()
