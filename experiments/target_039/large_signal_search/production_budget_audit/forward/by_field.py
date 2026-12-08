"""Check each single-column intervention and replay all three frozen forwards."""
import subprocess
import sys
import time

import numpy as np

from .replay import HERE, ROOT, WORK


def main():
    names=['views_only','engagement_only','history_only']
    tables=ROOT/'val'
    while not (HERE/'val-sham512.json').exists() or not all((tables/(name+'.npy')).is_file() for name in names):
        time.sleep(5)
    old=np.load(tables/'old8.npy',mmap_mode='r')
    real=np.load(tables/'real512.npy',mmap_mode='r')
    for col,name in enumerate(names):
        table=np.load(tables/(name+'.npy'),mmap_mode='r')
        for field in range(3):np.testing.assert_array_equal(table[:,field],(real if field==col else old)[:,field])
    with (WORK/'job-by-field.log').open('w') as log:
        subprocess.run([sys.executable,'-m',__package__+'.replay','--split','val','--arms',*names,'--device','cuda'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
