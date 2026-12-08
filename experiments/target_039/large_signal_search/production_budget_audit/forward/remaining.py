"""Score the published batches sequentially as their atomic source tables appear."""
import subprocess
import sys
import time

from .replay import ROOT, WORK, table_name


def main():
    for arms in [['real64'],[f'panel{i}' for i in range(8)],['real512','sham512']]:
        while not all((ROOT/'val'/(table_name(a)+'.npy')).is_file() for a in arms):
            time.sleep(5)
        with (WORK/('job-'+arms[0]+'.log')).open('w') as writer:
            subprocess.run([sys.executable,'-m',__package__+'.replay','--split','val','--arms',*arms,'--device','cuda'],
                stdout=writer,stderr=subprocess.STDOUT,check=True)
        print('published',arms,flush=True)


if __name__=='__main__':main()
