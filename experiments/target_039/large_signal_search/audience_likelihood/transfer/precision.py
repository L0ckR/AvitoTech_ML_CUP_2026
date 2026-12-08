"""Compare complete TF32 and FP32 exports with identical trained weights and inputs."""
import json
import numpy as np
from .model import HERE,WORK,TAGS,ARMS,Model,input_set,held,save
from .adapt import SPECS,data,hold_result
import torch


def main():
    old=WORK/'tf32';score={};nd={};assignment={}
    for tag in TAGS:
        score[tag]={}
        for arm in ['real','owner_sham','item_sham','cosine','real_foreign','adapt_from_real',
                    'adapt_from_owner_sham','adapt_from_init','adapt_sham_targets']:
            file=tag+'-'+arm+'.npy'
            v=np.load(WORK/file).astype('f8');d=v-np.load(old/file)
            score[tag][arm]=dict(rows=len(v),different=int((d!=0).sum()),max_abs=float(abs(d).max()),
                rms=float(np.sqrt((d*d).mean())))
    for protocol in ['pretrain','adapt']:
        cur=json.loads((HERE/(protocol+'-official.json')).read_text());orig=json.loads((old/(protocol+'-official.json')).read_text())
        nd[protocol]={}
        for arm in cur['dose']:
            m={}
            for tag in ('cal','early','late'):
                x=cur['waves'][tag]['scores']['primary']['versus_base'][arm]
                y=orig['waves'][tag]['scores']['primary']['versus_base'][arm]
                m[tag]=dict(original_tf32=y['delta'],strict_fp32=x['delta'],change=x['delta']-y['delta'],
                            change_top1_helped=x['top1_helped']-y['top1_helped'],change_top1_hurt=x['top1_hurt']-y['top1_hurt'])
            nd[protocol][arm]=dict(dose_before=orig['dose'][arm],dose_after=cur['dose'][arm],waves=m)
        cur=json.loads((HERE/(protocol+'-source.json')).read_text());orig=json.loads((old/(protocol+'-source.json')).read_text())
        assignment[protocol]={}
        for q,d in cur.items():
            assignment[protocol][q]={}
            for k,v in d['all']['models'].items():
                a=v['assignment']['accuracy'];b=orig[q]['all']['models'][k]['assignment']['accuracy']
                assignment[protocol][q][k]=dict(original_tf32=b,strict_fp32=a,change=a-b)
    torch.set_num_threads(2);dev=torch.device('cpu')
    x=input_set('hold',dev);e=data('hold',dev);held_comparison={}
    with torch.inference_mode():
        for arm in (*ARMS,*SPECS):
            checkpoint=torch.load(WORK/(arm+'.pt'),map_location='cpu',weights_only=True)
            net=Model().eval();net.load_state_dict(checkpoint['model'])
            if arm in ARMS:
                scored=held(net,checkpoint['mean'],x)
                previous=json.loads((HERE/'training.json').read_text())['arms'][arm]['hold']
                held_comparison[arm]={k:dict(cpu=rec['half_tie_accuracy'],tf32=previous[k]['half_tie_accuracy']) for k,rec in scored.items()}
            else:
                scored=hold_result(net,e)
                previous=json.loads((HERE/'adapt-training.json').read_text())['models'][arm]['after']
                held_comparison[arm]={k:dict(cpu=scored[k],tf32=previous[k]) for k in ('case_balanced_pair_accuracy','aggregate_case_accuracy')}
    save('precision.json',dict(training_precision='TF32 mixed-resolution matmuls, FP32 weights',
       primary_predictions='strict FP32 for source and official with TF32 disabled; same checkpoints and stored reference-mean vectors',
       hold_cpu_fp32=held_comparison,raw_score_differences=score,protected_ndcg=nd,source_assignment_differences=assignment))


if __name__=='__main__':main()
