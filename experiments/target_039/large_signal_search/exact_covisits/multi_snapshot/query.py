"""Score by intersection; each request excludes all true historical snapshots of its buyer."""
import argparse
import json
import subprocess
import numpy as np
import polars as pl
from .data import WORK,HERE,features
from ..recent.evaluate import arrays

def binary():
    for source,name in [('indptr','ptr'),('docs','docs'),('person','user'),('fake','fake'),('added','extra')]:
        np.load(WORK/(source+'.npy'),mmap_mode='r').tofile(WORK/(name+'.bin'))
    donor=pl.read_parquet(WORK/'roster.parquet')
    bad=donor.filter(pl.struct('user_id','timestamp').is_duplicated())['user_id'].unique()
    ok=~donor['user_id'].is_in(bad.implode()).to_numpy()
    ok.astype('i4').tofile(WORK/'strict.bin')
    subprocess.run(['g++','-std=c++17','-O3',str(HERE/'search.cpp'),'-o',str(WORK/'search')],check=True)
def main(split):
    dest=WORK/split;dest.mkdir(exist_ok=True);old=features.OUT[split];people=np.load(WORK/'people.npy')
    raw,c,h,n,nh=features.raw(features.VAL if split=='val' else features.TEST)
    args=raw['user_id'].to_numpy();look=np.searchsorted(people,args);excluded=np.where((look<len(people))&(people[np.minimum(look,len(people)-1)]==args),look,-1)
    excluded.astype('i4').tofile(dest/'exclude.bin');terms=np.load(WORK/'terms.npy')
    assert pl.read_parquet(WORK/'roster.parquet',columns=['timestamp'])['timestamp'].max()<raw['timestamp'].min()
    mapping=np.searchsorted(terms,np.load(old/'terms.npy'));assert np.array_equal(terms[mapping],np.load(old/'terms.npy'))
    for source,key in [('history','h'),('query_item','c'),('query_off','co'),('hist_off','ho')]:
        v=np.load(old/(source+'.npy'));value=np.where(v>=0,mapping[v.clip(0)],-1).astype('i4') if key in ['h','c'] else v.astype('i8');value.tofile(dest/(key+'.bin'))
    subprocess.run([str(WORK/'search'),str(WORK),str(dest)],check=True)
    flags=np.fromfile(dest/'flags.bin','u1').reshape(-1,4).astype(bool);proof=np.fromfile(dest/'proof.bin','i4').reshape(-1,4)
    key,o,r=arrays(split);f=raw['feed_id'].to_numpy();assert np.array_equal(key['feed_id'],np.repeat(f,n)) and np.array_equal(key['item_id'],c)
    known=o|r;direct_all=flags[:,0]|known
    x=flags[:,1]&~known;z=flags[:,2]&~direct_all;sham=flags[:,3]&~direct_all
    assert np.all(proof[x,0]>=0) and np.all(proof[z,1:4]>=0) and np.all(proof[z,1]!=proof[z,2]) and not np.any(x&z)
    person=np.load(WORK/'person.npy');assert np.all(person[proof[z,1]]==person[proof[z,2]])
    assert not np.any((person[proof[z,1]]==np.repeat(excluded,n)[z]))
    key.with_columns(pl.Series('direct_new',x),pl.Series('cross_only',z),pl.Series('fake_cross',sham)).write_parquet(dest/'features.parquet')
    summary=dict(split=split,feeds=len(n),rows=len(c),old_or_recent=int(known.sum()),direct_new=int(x.sum()),cross_only=int(z.sum()),
                 fake_cross=int(sham.sum()),both_real_fake_cross=int((z&sham).sum()),self_excluded_feeds=int((excluded>=0).sum()),
                 any_added_snapshot_all_rows=int(flags[:,1].sum()),new_only_positive_keys_verified=bool(np.all(c[x|z]>0)))
    (HERE/(split+'-coverage.json')).write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['build','val','test']);a=parser.parse_args()
    if a.stage=='build':binary()
    else:main(a.stage)
