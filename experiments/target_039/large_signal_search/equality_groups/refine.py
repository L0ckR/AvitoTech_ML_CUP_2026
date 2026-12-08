"""Reject group mergers contradicted by earlier buyers' observed f2 partitions."""
import json
import subprocess
import numpy as np
from .build import WORK,HERE,HEAD,prepare,cores,extend


def main():
    WORK.mkdir(exist_ok=True)
    item,cell,row,gcount,fcount=prepare()
    head,_,width,original=cores(item,cell,row,gcount,fcount,save_graph=True)
    binary=WORK/"constrained"
    subprocess.run(["c++","-std=c++17","-O3",str(HERE/"constrained.cpp"),"-o",str(binary)],check=True)
    output=WORK/"constrained.bin"
    subprocess.run([str(binary),str(HEAD),str(WORK/"observed.bin"),str(WORK/"edges.bin"),str(output)],check=True)
    roots=np.fromfile(output,dtype=np.int32)
    assert len(roots)==HEAD
    _,fine,sizes=np.unique(roots,return_inverse=True,return_counts=True)
    keep=np.flatnonzero(sizes>=4)
    group=np.zeros(len(sizes),np.int32)
    group[keep]=np.arange(len(keep))+1
    labels=group[fine]
    arrays,summary=extend(item,cell,head,labels,width,gcount)
    np.savez(WORK/"refined.partial.npz",**arrays)
    (WORK/"refined.partial.npz").replace(WORK/"refined.npz")
    report={"fit_feeds":fcount,"groups":len(keep),"core_items":int((labels>0).sum()),
            "largest_core_groups":np.sort(sizes[keep])[-15:][::-1].tolist(),**summary}
    (HERE/"refined.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
