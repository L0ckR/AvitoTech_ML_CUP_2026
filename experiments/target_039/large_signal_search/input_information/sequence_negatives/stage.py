"""Causally bracket historical choices by two real observations of one buyer."""
import ctypes
import json
import subprocess
from pathlib import Path
import numpy as np
from ...sequential_transducer.data import ROOT,vectors

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-sequence-negatives')
CUT=1789603200
FIELDS=('feed','uid','timestamp','hlen','hid','hidx','hcat','htype','hsource','offset','iid','idx','cat','pos','target')
FW={k:n for n,k in enumerate(FIELDS)}
NUMBERS=['eligible_feeds','known_feeds','all_valid_transition_occurrences','known_valid_transition_occurrences',
         'eligible_consecutive_snapshot_pairs','valid_targets_in_later_snapshot_with_previous','unique_prefix8_and_overlap16',
         'fresh_valid_next_transitions','fresh_target_with_any_prior_menu_occurrence','fresh_target_with_confirmed_prior_positive',
         'own_confirmed_with_one_category_zero','own_confirmed_with_three_category_zero','own_confirmed_with_three_position10',
         'own_confirmed_with_three_above','own_confirmed_with_three_prior_cosine70','own_confirmed_three_near_target85',
         'own_confirmed_three_near_target85_position10','earlier_than_cut_or_crossing_valid_fresh','feed_with_own_confirmed',
         'feed_with_3_close_target85','ambiguous_or_preexisting_fresh_id_excluded','geometric_cases_emitted','foreign_review_targets',
         'own_confirmed_with_one_position10','own_confirmed_with_prior_context']

def write(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def prepare():
    WORK.mkdir(exist_ok=True)
    paths=sorted((ROOT/'train').glob('[0-9][0-9][0-9]'));assert len(paths)==512
    store=[[np.load(p/(k+'.npy'),mmap_mode='r') for k in FIELDS] for p in paths]
    store_ptr=np.asarray([[v.ctypes.data for v in row] for row in store],dtype=np.uintp)
    def column(k):return np.concatenate([r[FW[k]] for r in store])
    f,u,t=map(column,('feed','uid','timestamp'))
    exempt=np.unique(np.concatenate([np.load(q) for section in ('val','test') for q in sorted((ROOT/section).glob('[0-9][0-9][0-9]/uid.npy'))]))
    allowed=~np.isin(u,exempt[exempt>0]);eligible=np.flatnonzero(allowed)
    part=np.repeat(np.arange(len(paths),dtype='i4'),[len(row[0]) for row in store])
    start=np.r_[0,np.cumsum([len(row[0]) for row in store])]
    local=(np.arange(len(u))-start[part]).astype('i4')
    order=np.lexsort((f[eligible],t[eligible],u[eligible]))
    roster=eligible[order].astype('i4')
    assert np.max(part)<512
    size=len(roster)
    bank=vectors('train');counts=np.zeros((2,len(NUMBERS)),dtype='i8')
    compiled=WORK/'build.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(HERE/'build.cpp'),'-o',str(compiled)],check=True)
    fn=ctypes.CDLL(str(compiled)).collect
    fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*9+[ctypes.c_char_p]
    args=[store_ptr,roster,part,local,u,t,f,bank,counts]
    fn(size,CUT,*[a.ctypes.data for a in args],str(WORK).encode())
    note=dict(all_train_feeds=len(f),eligible=len(roster),excluded_known_val_test=int((~allowed).sum()),cut=CUT,
        count_early=dict(zip(NUMBERS,counts[0].tolist())),count_late=dict(zip(NUMBERS,counts[1].tolist())))
    write('coverage.json',note)
    print('coverage',note,flush=True)
if __name__=='__main__':prepare()
