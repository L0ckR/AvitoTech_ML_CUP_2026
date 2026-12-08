"""Apply the unchanged models to a seven-day gap in donor evidence, for both the old and new ranker."""
import json
import numpy as np
import torch

from .data import val, WORK, HERE, ANCHOR, FIT_END, TUNE_END
from .evaluate import map_to_archive, SEEDS
from .model import GraphRanker
from .run import predict
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import apply, HERE as COV, WORK as COV_CACHE
from ..choice_expert.evaluate import components,ranked_metrics,BINS,transfer


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    z = val()
    d,_,_,registry,_ = baselines()
    flags = []
    for name in ("old","recent"):
        x = np.fromfile(COV_CACHE / ("lag-"+name) / "flags.bin",dtype="u1").reshape(-1,2)
        assert np.array_equal(x[:,0],x[:,1]) and len(x)==len(d)
        flags.append(x[:,0].astype(bool))
    lagged = flags[0].astype("i8") + 2 * flags[1].astype("i8")
    native = np.empty_like(lagged)
    native[z["src"]] = lagged
    z["group"]["lagged"] = torch.from_numpy(native)
    calibration = json.loads((COV/"submission.json").read_text())["calibration"]
    baseline = apply(registry["choice_release"],*flags,z["feed"],calibration)
    saved = json.loads((COV/"lag.json").read_text())
    bins = json.loads(BINS.read_text())["bins"]
    scores = {}
    for seed in SEEDS:
        native_model = torch.load(ANCHOR.parent.parent/f"seed-{seed}/pretrained.pt",map_location="cpu",weights_only=True)
        model = GraphRanker(native_model)
        model.load_state_dict(torch.load(WORK/f"gain-seed-{seed}-real.pt",map_location="cpu",weights_only=True))
        model.cuda().eval()
        scores[seed] = predict(z,model,z["final_hold"],"lagged","cuda")
    results = {}
    for wave,mask in [("early",(z["tt"] > FIT_END)&(z["tt"] <= TUNE_END)),("late",z["tt"] > TUNE_END)]:
        f,i,y = [z[k][mask] for k in ("feed","it","y")]
        _,n = components(f)
        b = baseline[mask]
        old_nd,old_top = ranked_metrics(b,f,i,y)
        choice_nd,_ = ranked_metrics(registry["choice_release"][mask],f,i,y)
        np.testing.assert_allclose((old_nd-choice_nd).mean(),saved["waves"][wave]["delta_to_choice"],atol=1e-12,rtol=0)
        assert np.count_nonzero(lagged[mask]) == saved["waves"][wave]["covered"]
        adjusted = b.astype(float)
        for seed in SEEDS:
            ref = z["archives"][seed][mask]
            adjusted += (map_to_archive(scores[seed][mask],ref,f,i).astype(float)-ref)/3
        after,top = ranked_metrics(adjusted.astype("f4"),f,i,y)
        delta = after - old_nd
        long = n>=120
        results[wave] = dict(all_lengths=float(delta.mean()), on_long=float(delta[long].mean()),
                             long_routed_all=float((delta*long).mean()),
                             long_routed_public_length_weights=transfer(delta*long,n,bins),
                             first_fixed_long=int(((y[top]>0)&(y[old_top]==0)&long).sum()),
                             first_lost_long=int(((y[top]==0)&(y[old_top]>0)&long).sum()))
    report = dict(days=saved["bank"]["days_min_to_val"], waves=results)
    (HERE/"lag-transfer.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

if __name__ == "__main__":
    main()
