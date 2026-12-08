"""Exercise the actual CPU r02 vector front end and verify recovery against raw bytes."""
from types import SimpleNamespace
import numpy as np
import torch
from neural_model import HistoryRanker
from ...catalog_comparisons.agent.stage import WORK as CAND
from ...sequential_transducer.data import vectors
from .raw import WORK,save


def decode(direction):
    candidate=np.rint(direction*np.float32(256/np.sqrt(128))).astype(np.int16)
    return candidate


def main():
    torch.set_num_threads(1)
    table=vectors('val');stub=SimpleNamespace(embedding_dim=128)
    fallback=failed=0;largest=0.
    for start in range(0,len(table),16384):
        raw=np.array(table[start:start+16384],copy=True)
        direction,_=HistoryRanker._vectors(stub,torch.from_numpy(raw))
        direct=decode(direction.numpy())
        q=direction.numpy()
        scale=np.max(abs(direct),axis=1)/np.max(abs(q),axis=1)
        consistent=np.max(abs(q*scale[:,None]-direct),axis=1)<2e-5
        needs_fallback=np.flatnonzero(~consistent)
        fallback+=len(needs_fallback)
        for j in needs_fallback:
            normalized=direction[j].double().numpy();normalized/=np.max(abs(normalized))
            cube=normalized*np.arange(1,129)[:,None]
            points=np.rint(cube)
            valid=(np.max(abs(cube-points),axis=1)<2e-5)&(np.max(points,axis=1)<=127)&(np.min(points,axis=1)>=-128)
            options=points[valid]
            best=options[np.argmin(abs(np.linalg.norm(options,axis=1)-256))]
            direct[j]=best
        failed+=int(np.any(direct!=raw,axis=1).sum())
        magnitude=np.sqrt(np.einsum('ij,ij->i',raw.astype('f4'),raw.astype('f4')))
        other=raw/magnitude[:,None]*np.float32(np.sqrt(128))
        largest=max(largest,float(np.max(abs(other-direction.numpy()))))
    assert failed==0
    h=np.load(WORK/'history.npz');pack=np.load(CAND/'groups.npz')
    ids,idx,off,items=(h['id'],h['idx'],pack['offset'],pack['i'])
    reached=hidden=0
    for a,(lo,hi) in enumerate(zip(off,off[1:])):
        past=ids[a,:h['len'][a]];absent=past[idx[a,:len(past)]<0]
        reached+=int(np.isin(items[lo:hi],past).sum())
        hidden+=int(np.isin(items[lo:hi],absent).sum())
    active=np.arange(idx.shape[1])<h['len'][:,None]
    absent=ids[active&(idx<0)]
    result=dict(actual_network_method='neural_model.HistoryRanker._vectors CPU float32',
                bank_rows=len(table),blind_fallback_calls=fallback,with_integer_fallback_failures=failed,
                max_direction_difference_numpy=float(largest),distinct_positive_item_ids_in_missing_events=len(np.unique(absent)),
                hidden_id_min=int(absent.min()),hidden_id_max=int(absent.max()),
                menu_candidate_occurrences_matching_same_buyer_history_item=reached,
                menu_candidate_occurrences_matching_same_buyer_missing_history_item=hidden)
    save('token-check',result);print(result)
if __name__=='__main__':main()
