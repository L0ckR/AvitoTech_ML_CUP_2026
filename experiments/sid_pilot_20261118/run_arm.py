"""Train one matched SID arm and score the official fixed-candidate lists."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Subset

from evaluate import write_submission
from neural_data import FeedData
from neural_prepare import write_json
from neural_train import FIT_END, TUNE_END, amp_dtype, measure, train_epoch
from sid_data import load_assets, sid_collate, wrap_sid_data
from sid_model import SIDRanker


def reset():
    torch.manual_seed(666)
    np.random.seed(666)
    random.seed(666)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rng_hash():
    return hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()


class CountScaler(torch.amp.GradScaler):
    def __init__(self):
        super().__init__("cuda", enabled=amp_dtype("cuda") == torch.float16)
        self.skips = 0

    def update(self, new_scale=None):
        old = self.get_scale()
        super().update(new_scale)
        self.skips += int(self.get_scale() < old)


class Arm:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ck_path = cfg.original / "seed-666/pretrained.pt"
        self.ck = torch.load(self.ck_path, map_location="cpu", weights_only=True)
        if self.ck["epoch"] != 0:
            raise ValueError("Expected r02 before randomized fine-tuning")
        self.assets = load_assets(cfg.assets)
        self.priors = pl.read_parquet(cfg.prepared / "priors/item_priors.parquet")
        self.training_args = SimpleNamespace(device="cuda",loss="listnet")
        self.cfg.output.mkdir(parents=True,exist_ok=False)
        self.report = {"state":"running","config":{"seed":666,"arm":cfg.arm,"batch_size":64,"epochs":8},
                       "asset_sha256":digest(cfg.assets),"starting_sha256":digest(self.ck_path),
                       "history":[]}

    def save_report(self):
        write_json(self.cfg.output/"run.json",self.report)

    def data(self, root, features, files):
        data = FeedData(root,history_limit=256,files=files,features=features,feature_names=self.ck["feature_names"],
                        prior_table=self.priors)
        data.set_normalization(self.ck["normalization"])
        return wrap_sid_data(data,self.cfg.arm,self.assets,files)

    def model(self, path=None):
        model = SIDRanker(**self.ck["model_params"])
        if path is None:
            model.load_baseline_state_dict(self.ck["state_dict"])
        else:
            saved = torch.load(path,map_location="cpu",weights_only=True)
            if saved["arm"] != self.cfg.arm or saved["asset_sha256"] != self.report["asset_sha256"]:
                raise ValueError("SID mapping differs from training")
            model.load_state_dict(saved["state_dict"])
        return model.cuda()

    def save_model(self, model, name, epoch):
        torch.save(dict(self.ck, state_dict=model.state_dict(), arm=self.cfg.arm,
                        epoch=epoch,asset_sha256=self.report["asset_sha256"]),self.cfg.output/name)

    def production_batches(self):
        parts = sorted((self.cfg.raw / "impressions").glob("*.parquet"))
        if [int(p.name.split("-")[1]) for p in parts] != list(range(4,512,8)):
            raise ValueError("Unexpected pilot shard set")
        order = np.random.default_rng(np.random.SeedSequence([666,2]))
        count = {"feeds":0,"candidates":0,"parts":0,"steps":0}
        for i in order.permutation(len(parts)):
            p=parts[i]
            data=self.data(self.cfg.raw,self.cfg.prepared/"features/train"/p.name,[p])
            gen=torch.Generator().manual_seed(int(order.integers(0,2**63-1)))
            batches=DataLoader(data,batch_size=64,shuffle=True,generator=gen,
                               collate_fn=sid_collate,pin_memory=True,num_workers=0)
            for batch in batches:
                count["steps"]+=1
                yield batch
            count["feeds"]+=len(data)
            count["candidates"]+=len(data.keys)
            count["parts"]+=1
            del batches,data
            if count["parts"]%16==0:
                print(json.dumps({"arm":self.cfg.arm,"production":count}),flush=True)
        if list(count.values()) != [393910,30867220,64,6186]:
            raise ValueError(f"Incomplete production stream: {count}")
        self.report["counts"]=count

    def pretrain(self):
        reset()
        model=self.model()
        self.report["parameters"] = sum(p.numel() for p in model.parameters())
        original=json.loads((self.cfg.original/"seed-666/run.json").read_text())
        bias=torch.nn.Embedding.from_pretrained(torch.tensor(original["pretraining"]["position_bias"]).reshape(9,1),
                                                freeze=False).cuda()
        refs=[model.category.first_sid.weight,model.category.full_sid.weight]
        sid_params={id(p) for p in refs}
        backbone=[p for p in model.parameters() if id(p) not in sid_params]
        opt=torch.optim.AdamW([{"params":backbone},{"params":refs,"lr":.001},
                               {"params":bias.parameters(),"lr":.005}],lr=.0001,weight_decay=.01)
        scaler=CountScaler()
        reset()
        start_rng=rng_hash()
        loss=train_epoch(model,self.production_batches(),opt,self.training_args,position_bias=bias,scaler=scaler)
        self.save_model(model,"warm.pt",0)
        self.report["production"]={"initial_rng":start_rng,"final_rng":rng_hash(),"loss":loss,
            "scaler_skips":scaler.skips,"sid_norms":[float(p.detach().norm()) for p in refs],
            "absolute_bias":bias.weight.detach().flatten().tolist()}
        self.save_report()

    def split(self, name):
        root=self.cfg.prepared/name
        return self.data(root,self.cfg.prepared/"features"/name,sorted((root/"impressions").glob("*.parquet")))

    @staticmethod
    def loader(data, indices, shuffle=False):
        return DataLoader(Subset(data,list(map(int,indices))),batch_size=64,shuffle=shuffle,
                          collate_fn=sid_collate,pin_memory=True,num_workers=0)

    @torch.inference_mode()
    def scores(self, model, data, indices):
        model.eval()
        values=[]
        for host in self.loader(data,indices):
            batch={k:v.cuda(non_blocking=True) for k,v in host.items()}
            values.append(model(batch)[~batch["candidate_padding"]].float().cpu().numpy())
        ix=np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in indices])
        frame=data.keys[ix].with_columns(pl.Series("score",np.concatenate(values),dtype=pl.Float32))
        if data.targets is not None:
            frame=frame.with_columns(pl.Series("target",data.targets.numpy()[ix],dtype=pl.Int8))
        return frame

    def adapt(self):
        reset()
        data=self.split("val")
        model=self.model(self.cfg.output/"warm.pt")
        t=data.feeds["timestamp"].to_numpy()
        fit,tune,late=[np.flatnonzero(v) for v in (t<=FIT_END,(t>FIT_END)&(t<=TUNE_END),t>TUNE_END)]
        if (len(fit),len(tune),len(late))!=(7543,2069,4811):
            raise ValueError("Randomized split mismatch")
        opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.01)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=20,eta_min=.00001)
        scaler=CountScaler()
        training=self.loader(data,fit,shuffle=True)
        best=-np.inf
        for epoch in range(9):
            row={"epoch":epoch}
            if epoch:
                row["loss"]=train_epoch(model,training,opt,self.training_args,scaler=scaler)
            row["tuning"]=measure(self.scores(model,data,tune))
            if row["tuning"]["ndcg"]>best:
                self.save_model(model,"model.pt",epoch)
                self.report["selected_epoch"]=epoch
                best=row["tuning"]["ndcg"]
            self.report["history"].append(row)
            self.save_report()
            print(json.dumps({"arm":self.cfg.arm,**row}),flush=True)
            if epoch:
                sched.step()
        model=self.model(self.cfg.output/"model.pt")
        frames=[]
        for name,indices in (("tuning",tune),("holdout",late)):
            pred=self.scores(model,data,indices)
            self.report[name]=measure(pred)
            frames.append(pred.with_columns(pl.lit(name=="tuning").alias("tuning")))
        pl.concat(frames).write_parquet(self.cfg.output/"validation_predictions.parquet",compression="zstd")
        self.report["randomized_scaler_skips"]=scaler.skips
        self.report["randomized_final_cuda_rng"]=rng_hash()

    def predict(self):
        data=self.split("test")
        result=self.scores(self.model(self.cfg.output/"model.pt"),data,np.arange(len(data)))
        write_submission(result,self.cfg.prepared/"sample_submission.parquet",self.cfg.output/"submission.parquet")
        self.report["state"]="completed"
        self.save_report()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("original","raw","prepared","assets","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arm",choices=["semantic","random"],required=True)
    torch.set_num_threads(2)
    cfg=parser.parse_args()
    experiment=Arm(cfg)
    experiment.pretrain()
    experiment.adapt()
    experiment.predict()


if __name__=="__main__":
    main()
