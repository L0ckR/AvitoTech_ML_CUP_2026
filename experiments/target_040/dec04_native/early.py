"""Measure saved source epochs on the early wave without interrupting GPU training."""
import argparse
from dataclasses import replace
import time
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.model import Ranker
from avito_ranker.model.inputs import InputView
from avito_ranker.training.predict import predict
from avito_ranker.training import train as native
from avito_ranker.paths import recipe_dir
from avito_ranker.metrics import ndcg_per_feed
from .. import validation
from .panel import OUT

def main(name):
    torch.set_num_threads(2)
    rec=native.TrainingRecipe.read(recipe_dir()/'student_wide.toml')
    view=InputView(tuple(c for c in rec.model.view.columns if c.file.startswith('ctx_')))
    model=Ranker(replace(rec.model,view=view,d_model=192))
    val=load_split('val',view,'cpu',256)
    t=read_feeds('val')['timestamp'].to_numpy()
    idx=np.flatnonzero((t>validation.FIT_END)&(t<=validation.TUNE_END))
    sizes=val.feed_sizes[idx]
    rows=np.repeat((t>validation.FIT_END)&(t<=validation.TUNE_END),val.feed_sizes)
    target=val.targets[rows]
    for i in range(1,6):
        file=OUT/name/f'epoch-{i}.pt'
        while not file.exists():time.sleep(10)
        model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        score=predict(model,val,idx,max_candidates=4096,max_feeds=64)[rows]
        print(i,float(ndcg_per_feed(score,target,np.cumsum(sizes)-sizes,sizes).mean()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm');main(p.parse_args().arm)
