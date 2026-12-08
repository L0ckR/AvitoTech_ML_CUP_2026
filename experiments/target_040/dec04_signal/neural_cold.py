"""Distil collaborative item factors into a nonlinear content model for cold listings."""
import gc
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from avito_ranker.data.flatten import read_item_embeddings

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_e125_packed.train import store
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import STUDENT
from ..dec05_student_expand.panel import digest
from ..dec05_teacher_gate.bag_buyers import DEST as TREES
from ..fdx_pilot import blend
from ..fdx_pilot.adapt import temporal_split
from .collaborative import DISK
from .competition import normalized
from .graph_features import Projector,extract

DEST=DISK/"neural-cold"
SEED=519407
CASES=("shuffled","learned")


class ContentMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.category=nn.Embedding(54,24)
        self.net=nn.Sequential(nn.Linear(152,384),nn.SiLU(),nn.Linear(384,192),nn.SiLU(),nn.Linear(192,64))

    def forward(self,x,category):
        return F.normalize(self.net(torch.cat((x*128**.5,self.category(category)),dim=1)),dim=1)


def train():
    if (DEST/"reconstruction.json").is_file():return
    with np.load(DISK/"basis.npz") as p:
        ix,freq,cat,listing=(p[k] for k in ("emb_idx","frequency","categories","ids"))
    z=np.load(DISK/"latent.npy",mmap_mode="r")
    bank=read_item_embeddings("train")
    eligible=(ix>=0)&(freq>=2)
    rng=np.random.default_rng(SEED)
    fit=np.sort(rng.choice(np.flatnonzero(eligible&(listing%13!=0)),786432,replace=False))
    val=np.sort(rng.choice(np.flatnonzero(eligible&(listing%13==0)),32768,replace=False))
    if np.isin(listing[val],listing[fit]).any():raise ValueError("Held listing in reconstruction train")
    cell=cat[fit].astype("i4")*8+np.digitize(freq[fit],[2,4,8,16,32,64,256])
    key=np.lexsort((np.arange(len(fit)),cell));per=np.lexsort((rng.random(len(fit)),cell))
    shuffled=np.empty(len(fit),"i8");shuffled[key]=fit[per]
    assert np.array_equal(cat[fit],cat[shuffled])
    def tensor(x):return torch.from_numpy(np.ascontiguousarray(x))
    x=tensor(normalized(bank[ix[fit]]).astype("f2"))
    c=tensor(cat[fit].astype("i8"))
    w=tensor((np.minimum(freq[fit],20)/10).astype("f4"))
    xv=normalized(bank[ix[val]])
    cv=cat[val]
    true=z[val].astype("f4")
    cold=Projector()
    base=cold.project(xv,cv)
    rec={"fit":len(fit),"held":len(val),"source_fit_sha":digest(listing[fit]),"held_sha":digest(listing[val]),
         "source_cohort":json.loads((DISK/"receipt.json").read_text()),"epochs":6,"shuffle_match":"same category and graph support bin",
         "fraction_permuted":float(np.mean(fit!=shuffled)),"held_cosine":{"old_ridge":float(np.mean(np.sum(base*true,axis=1)))}}
    del cold
    for arm,target in (("shuffled",shuffled),("learned",fit)):
        file=DEST/f"{arm}.pt"
        torch.manual_seed(SEED)
        net=ContentMap().cuda()
        if not file.exists():
            y=tensor(z[target].astype("f2"))
            opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
            plan=np.random.default_rng(SEED+11)
            total=6*len(fit)//2048
            step=0
            for epoch in range(6):
                net.train()
                for batch in plan.permutation(len(fit)).reshape(-1,2048):
                    opt.zero_grad(set_to_none=True)
                    opt.param_groups[0]["lr"]=.0015*(.1+.9*(1+np.cos(np.pi*step/total))/2)
                    yp=net(x[batch].cuda().float(),c[batch].cuda())
                    ww=w[batch].cuda()
                    loss=-(ww*torch.sum(yp*y[batch].cuda().float(),dim=1)).sum()/ww.sum()
                    loss.backward()
                    opt.step();step+=1
                print(arm,"epoch",epoch+1,flush=True)
            store(file,net.state_dict())
            del y,opt
        else:net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        p=Mapping.forward_arrays(net.eval(),xv,cv)
        rec["held_cosine"][arm]=float(np.mean(np.sum(p*true,axis=1)))
        del net
    (DEST/"reconstruction.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(rec["held_cosine"],flush=True)


class Mapping(Projector):
    def __init__(self,arm):
        super().__init__()
        self.net=ContentMap().cuda().eval()
        self.net.load_state_dict(torch.load(DEST/f"{arm}.pt",map_location="cpu",weights_only=True))

    @staticmethod
    @torch.inference_mode()
    def forward_arrays(net,x,categories):
        pred=np.empty((len(x),64),"f4")
        for j in range(0,len(x),8192):
            sl=slice(j,j+8192)
            a=torch.from_numpy(np.ascontiguousarray(x[sl])).cuda()
            c=torch.from_numpy(categories[sl].astype("i8")).cuda()
            pred[sl]=net(a,c).cpu().numpy()
        return pred

    def project(self,x,categories):
        return self.forward_arrays(self.net,x,categories)


def features():
    for arm in CASES:
        model=Mapping(arm)
        for split in ("val","test"):
            path=DEST/f"{arm}-{split}.npy"
            if not path.exists():extract(split,destination=path,projector=model)
        del model


def evaluate():
    v,g,labels,t,kt,masks,_=split_data()
    u,f,y=v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    n,nt=v["M"].to_numpy(),t["M"].to_numpy()
    tu=t["user_id"].to_numpy()
    allowed=~np.isin(u,tu[tu>0])
    fold=buyer_fold(u,f,5)
    _,forward,_=temporal_split()
    early=np.zeros(len(v),bool);early[forward]=True
    a=np.load(STUDENT/"source-val.npy");at=np.load(STUDENT/"source-test.npy")
    rec={"reconstruction":json.loads((DEST/"reconstruction.json").read_text()),"weights":{},"fixed_share":.125}
    base=json.loads((TREES/"all-seeds/results.json").read_text())
    preds={}
    for arm in ("ridge",*CASES):
        def feat(s,ns):
            path=DISK/f"{s}-graph.npy" if arm=="ridge" else DEST/f"{arm}-{s}.npy"
            # Identical feature names and scaling for all projection methods.
            raw=np.load(path,mmap_mode="r")
            return np.ascontiguousarray(np.column_stack([ridge.zscore(a,ns).clip(-5,5) for a in raw.T]))
        x=feat("val",n)
        def fit(mask):
            return ridge.fit(ridge.fisher(x,a,y,n,mask),x.shape[1],1.,trust=.20)
        w=fit(early);tw=fit(allowed)
        oof=np.empty_like(a)
        for k in range(5):
            use=allowed&(fold!=k)
            if np.isin(u[use&(u>0)],u[fold==k]).any():raise ValueError("Crossing validation buyer")
            rows=fold[g]==k
            oof[rows]=a[rows]+x[rows]@fit(use)
        preds[arm]={"oof":oof,"temporal":a+x@w,"test":at+feat("test",nt)@tw}
        rec["weights"][arm]={"forward":w.tolist(),"test":tw.tolist()}
        del x
    for mode in ("oof","temporal","test"):
        size=nt if mode=="test" else n
        inc=np.load(TREES/f"all-seeds/{mode}.npy")
        vals={k:v[mode] for k,v in preds.items()}
        vals.update(incumbent=inc,fixed=inc+.125*(ridge.zscore(vals["learned"],size)-ridge.zscore(vals["ridge"],size)))
        if mode=="test":
            rec["submission"]=blend.serialize_submission(DEST/"submission.parquet",vals["fixed"],kt,blend.TEMPLATE)
            break
        mask=masks["all" if mode=="oof" else "late"]
        per={k:ridge.score(n,y,b)[mask] for k,b in vals.items()}
        met={}
        for k,b in vals.items():
            org,sig=scores.official_report(labels,b,v,g,{"held":mask})
            np.testing.assert_allclose(per[k].mean(),org["held"],rtol=0.,atol=2e-10)
            met[k]=org["held"]
        np.testing.assert_allclose(met["incumbent"],base[mode]["ndcg"],atol=2e-10,rtol=0.)
        for a1,b1 in (("learned","ridge"),("learned","shuffled"),("fixed","incumbent")):met[a1+"_minus_"+b1]=blend.pair(per[a1],per[b1],u[mask],f[mask])
        rec[mode]=met
        rec["organizer"]=sig
    (DEST/"results.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(rec["oof"]["fixed"],rec["temporal"]["fixed"],flush=True)


if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    _,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(.8*(1<<30)/total)
    train()
    gc.collect()
    features()
    gc.collect()
    evaluate()
