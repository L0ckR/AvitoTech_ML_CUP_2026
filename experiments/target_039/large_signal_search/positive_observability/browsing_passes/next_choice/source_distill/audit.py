"""Replay original menus and validate that removing/reordering A never changes student inputs."""
import numpy as np
import torch

from .stage import WORK,PARENT,ARCHIVE,OFFICIAL,T,get_features,Shard,vectors,parts,save
from ..data import candidate,relations,NA,NO
from .....input_information.sequence_negatives.choice_pilot.train import Model


def main():
    torch.set_num_threads(1);rng=np.random.default_rng(92810)
    r=np.load(PARENT/'roster.npy');off=np.load(PARENT/'offset.npy')
    bank=vectors('train');x=np.load(WORK/'X.npy',mmap_mode='r');cat=np.load(WORK/'cat.npy',mmap_mode='r')
    target={k:np.load(WORK/('target-'+k+'.npy'),mmap_mode='r') for k in ('real','sham')}
    norm=np.load(WORK/'normalization.npz');mean,sd=norm['mean'],norm['sd']
    parent=np.load(PARENT/'model.npz');coef=parent['real_coef'];mu=parent['real_center'];scale=parent['real_scale']
    model=Model();model.load_state_dict(torch.load(WORK/'real.pt',map_location='cpu',weights_only=True)['state']);model.eval()
    diffs=[];td=[];invariant=[];teacher_diff=0
    for j in rng.choice(len(r),48,replace=False):
        part,g,feed,uid,a,b,fake,sp,n,pos,gap,strict=r[j];sh=Shard('train',int(part))
        slots=np.arange(n+1);keep=slots!=a;sl=slice(off[j],off[j+1]);order=rng.permutation(slots[keep]);indices=np.searchsorted(slots[keep],order)
        orig,_,cc=get_features(sh,g,slots,bank);perm,_,pc=get_features(sh,g,order,bank)
        assert np.array_equal(cc[keep],cat[sl]) and np.array_equal(cc[order],pc)
        diffs.append(np.abs(x[sl]-orig[keep]).max());diffs.append(np.abs(x[sl][indices]-perm).max())
        c=candidate(sh,g,slots,bank)
        base=np.clip((c['static']-mu[:NA])/scale[:NA],-6,6)@coef[:NA]
        for k,h in [('real',relations(c,[a])[0]),('sham',relations(c,[fake],[a])[0])]:
            s=base+np.clip((h-mu[NA+NO:])/scale[NA+NO:],-6,6)@coef[NA+NO:]
            l=s[keep].astype('f8')/T;pp=np.exp(l-l.max());pp/=pp.sum()
            td.append(np.abs(pp-target[k][sl]).max())
        with torch.no_grad():
            z=model(torch.from_numpy(np.clip((orig[keep]-mean)/sd,-6,6)),torch.from_numpy(cc[keep].astype('i8'))).numpy()
            z2=model(torch.from_numpy(np.clip((perm-mean)/sd,-6,6)),torch.from_numpy(pc.astype('i8'))).numpy()
        invariant.append(abs(z[indices]-z2).max());teacher_diff+=int(np.max(abs(target['real'][sl]-target['sham'][sl]))>1e-6)
    assert max(diffs)<1e-5 and max(td)<1e-6 and max(invariant)<1e-5
    val=np.load(ARCHIVE);ff=val['f'][val['off'][:-1]];pred=np.load(WORK/'val-real.npy')
    sample=set(rng.choice(len(ff),32,replace=False));native=[];rows=0;bank=vectors('val')
    for part in parts('val'):
        sh=Shard('val',part)
        for g,feed in enumerate(sh.feed):
            key=np.searchsorted(ff,feed)
            if key not in sample:continue
            rr=np.arange(val['off'][key],val['off'][key+1]);slots=np.argsort(sh.iid[sh.offset[g]:sh.offset[g+1]],kind='stable')
            np.testing.assert_array_equal(val['i'][rr],sh.iid[sh.offset[g]+slots])
            orig,_,cc=get_features(sh,g,slots,bank)
            with torch.no_grad():
                z=model(torch.from_numpy(np.clip((orig-mean)/sd,-6,6)),torch.from_numpy(cc.astype('i8'))).numpy()
            native.append(np.max(abs(z-pred[rr])));rows+=len(rr)
    assert max(native)<1e-5
    save('audit',dict(source_menus=48,maximum_student_feature_error=float(max(diffs)),max_teacher_probability_error=float(max(td)),
            source_differing_teachers=teacher_diff,maximum_slot_removal_permutation_logit_error=float(max(invariant)),
            native_val_menus=len(native),native_val_rows=rows,maximum_native_val_prediction_error=float(max(native))))
if __name__=='__main__':main()
