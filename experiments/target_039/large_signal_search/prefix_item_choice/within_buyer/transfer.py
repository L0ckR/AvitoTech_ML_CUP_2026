"""Test downstream transfer of a within-buyer fine-tune against its randomized-label control."""
import json
import torch
from ..choice import Ranker,dataset,bank_data,fit,randomized
from ..data import HERE,WORK

def main():
    torch.set_num_threads(2)
    source=dataset("source",bank_data("train"));val=dataset("val",bank_data("val"))
    report={}
    for arm in ("real","sham"):
        torch.manual_seed(42)
        net=Ranker(source["mean"],source["dev"]).cuda()
        key="own-"+arm
        report[arm]=fit(net,source,val,key,pretrained=WORK/"within-buyer"/f"{arm}.pt")
        report[arm]["adapt"]=randomized(net,val,key)
        (HERE/"within_buyer"/"transfer-training.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
