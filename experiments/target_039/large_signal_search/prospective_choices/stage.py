"""Complete the local raw train inventory for cross-shard longitudinal examples."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import zlib
from zipfile import ZipFile
from urllib.request import Request,urlopen
import struct
import time

WORK=Path('/tmp/avito-prospective-choices')
INDEX=Path('/tmp/avito-ml-cup-2026/competition-index.zip')
EXISTING=Path('/tmp/avito-expand120-20261120/raw-inventory.json')
URL='https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip'


def stage():
    dest=WORK/'raw';dest.mkdir(parents=True,exist_ok=True)
    cached=json.loads(EXISTING.read_text())
    def obtain(info):
        name=Path(info.filename).name; path=Path(cached.get(name,dest/name))
        if path.is_file() and path.stat().st_size==info.file_size and zlib.crc32(path.read_bytes())==info.CRC:
            return name,str(path)
        path=dest/name
        assert info.compress_type==0 and not info.flag_bits&1
        first=info.header_offset;last=first+info.file_size+1023
        for attempt in range(3):
            req=Request(f'{URL}?refit_shard={first}',headers={'Range':f'bytes={first}-{last}','Accept-Encoding':'identity'})
            try:
                with urlopen(req,timeout=75) as r:
                    if r.status!=206 or not r.headers['Content-Range'].startswith(f'bytes {first}-{last}/'):
                        raise ValueError('Unexpected official range response')
                    raw=r.read(last-first+2)
                assert len(raw)==last-first+1 and raw[:4]==b'PK\x03\x04'
                ns,extra=struct.unpack_from('<HH',raw,26)
                assert raw[30:30+ns].decode()==info.filename
                payload=raw[30+ns+extra:30+ns+extra+info.file_size]
                assert len(payload)==info.file_size and zlib.crc32(payload)==info.CRC
                temp=path.with_suffix('.partial');temp.write_bytes(payload);temp.replace(path)
                break
            except (OSError,ValueError,AssertionError):
                if attempt==2: raise
                time.sleep(attempt+1)
        return name,str(path)
    with ZipFile(INDEX) as ar:
        members=sorted([m for m in ar.infolist() if m.filename.startswith('competition/train/impressions/') and m.filename.endswith('.parquet')],key=lambda m:m.filename)
    assert len(members)==512
    manifest={}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for k,(name,path) in enumerate(pool.map(obtain,members),1):
            manifest[name]=path
            if k%64==0: print('Verified official raw shards',k,flush=True)
    tmp=WORK/'inventory.partial';tmp.write_text(json.dumps(manifest,indent=2)+'\n');tmp.replace(WORK/'inventory.json')


if __name__=='__main__': stage()
