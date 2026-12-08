"""Hold strict-eight exposure and historical audience fixed when replacing outcomes."""
import subprocess
import sys
import time

import numpy as np

from .replay import HERE, ROOT, WORK


def main():
    while not (HERE/'val-history_only.json').is_file():time.sleep(3)
    path=ROOT/'val';sham=np.load(path/'sham8.npy');real=np.load(path/'real8.npy',mmap_mode='r')
    np.testing.assert_array_equal(sham[:,[0,2]],real[:,[0,2]])
    assert np.any(sham[:,1]!=real[:,1])
    with (WORK/'job-sham8.log').open('w') as writer:
        subprocess.run([sys.executable,'-m',__package__+'.replay','--split','val','--arms','sham8','--device','cuda'],
            stdout=writer,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
