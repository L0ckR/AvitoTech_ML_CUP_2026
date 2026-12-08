"""Export the six SASRec inputs on the complete native student's fixed source roster."""
import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training.train import TrainingRecipe

from ..dec04_native.train import HISTORY
from ..dec05_history_choice.evaluate import NATIVE
from ..dec05_native_trajectory.inputs import ENCODER, array_sha, encoder_cols, from_low, load_encoder, raw_sequence, sha
from ..fdx_pilot.large_subset import compact_subset

OUT = NATIVE.parent / "dec05_student_trajectory"
SOURCE = NATIVE / "distilled"
CHUNK = 2048


def save(path, state):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(state,indent=2,allow_nan=False)+"\n")
    pending.replace(path)


def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True, parents=True)
    ids = np.load(SOURCE/"source-fidx.npy")
    source = json.loads((SOURCE/"exam-student/source.json").read_text())
    with np.load(NATIVE/"panel-context-gaps.npz") as p:
        roster = p["roster"]
        if len(roster)!=630241 or not np.isin(ids,roster).all():
            raise ValueError("Student roster is outside the 20 percent panel")
    if len(ids)!=427302 or array_sha(ids)!=source["selected_fidx_sha256"]:
        raise ValueError("The student's supervised roster changed")
    model, encoder = load_encoder("cpu")
    blank = InputView(())
    # The packaged val/test loader needs at least one stored column. The
    # sequence encoder reads only the raw request, candidates and history.
    recipe = TrainingRecipe.read(recipe_dir()/"student_wide.toml")
    eval_view = InputView((next(c for c in recipe.model.view.columns if c.file.startswith("ctx_")),))
    for split in ("val","test","train"):
        meta = read_feeds(split)
        roster_ids = ids if split=="train" else np.arange(len(meta))
        sizes = meta["M"].to_numpy()[roster_ids].astype("i8")
        offsets = np.r_[0,sizes.cumsum()]
        signature = {"input_feed_ids_sha256":array_sha(meta["feed_id"].to_numpy()[roster_ids]),
                     "roster_index_sha256":array_sha(roster_ids), "common_train_feeds":len(roster),
                     "encoder_sha256":sha(ENCODER), "encoder_fit_roster":encoder["roster_sha256"],
                     "encoder_history_limit":HISTORY,"input_order":[c.file for c in encoder_cols()],
                     "device":"cpu","dtype":"float16","rows":int(offsets[-1]),"feeds":len(roster_ids)}
        path, receipt = OUT/f"{split}.npy", OUT/f"{split}.json"
        state = json.loads(receipt.read_text()) if receipt.is_file() else {}
        if state and state["protocol"]!=signature:
            raise ValueError("The existing SASRec feature cache has different inputs")
        if "sha256" in state:
            if sha(path)!=state["sha256"]: raise ValueError("Feature checksum mismatch")
            continue
        if split=="train":
            data = compact_subset(meta,ids,blank,"cpu",HISTORY,scattered=True)
        else:
            data = load_split(split,eval_view,"cpu",HISTORY)
        np.testing.assert_array_equal(data.feed_sizes,sizes)
        start = state.get("complete_feeds",0)
        matrix = np.lib.format.open_memmap(path,mode="r+" if start else "w+",dtype="f2",shape=(int(offsets[-1]),6))
        if matrix.shape!=(offsets[-1],6) or matrix.dtype!=np.float16:
            raise ValueError("Partial feature cache has incompatible shape")
        for lo in range(start,len(roster_ids),CHUNK):
            hi = min(lo+CHUNK,len(roster_ids))
            block = from_low(raw_sequence(model,data,np.arange(lo,hi)),sizes[lo:hi])
            if not np.isfinite(block).all(): raise ValueError("Nonfinite sequence scores")
            matrix[offsets[lo]:offsets[hi]] = block
            matrix.flush()
            state = {"protocol":signature,"complete_feeds":hi}
            save(receipt,state)
            if lo//CHUNK%8==0 or hi==len(roster_ids):
                print(split,hi,len(roster_ids),flush=True)
        del matrix,data
        if np.load(path,mmap_mode="r").shape!=(int(offsets[-1]),6):
            raise ValueError("The completed cache is unreadable")
        state["sha256"] = sha(path)
        save(receipt,state)


if __name__=="__main__":
    main()
