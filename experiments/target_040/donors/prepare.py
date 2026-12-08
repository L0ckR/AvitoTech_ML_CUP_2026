"""Rebuild the historical graph from checked raw competition Parquets or a local ZIP."""
import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import struct
import time
from zipfile import BadZipFile, ZipFile
import zlib

import numpy as np
import polars as pl

from .index import DEFAULT_CACHE, NAMES, REFERENCE, build, checksum

REPO = Path(__file__).resolve().parents[3]
INVENTORY = REPO / 'experiments/neural_fulltrain_20261117/preparation/preparation.json'


class OfficialInputs:
    def __init__(self, raw_root, archive, wait):
        self.root, self.archive, self.wait = raw_root, archive, wait
        self.next_header = 0
        self.local_members = {}
        files = json.loads(INVENTORY.read_text())['files']
        self.files = {s: sorted([f for f in files if f['path'].startswith(s + '/impressions/')],
                                key=lambda f: f['path']) for s in ('train', 'val', 'test')}
        if [len(self.files[s]) for s in self.files] != [512, 64, 64]:
            raise ValueError('Official inventory is incomplete')

    def local_member(self, member):
        """Read verified STORED bytes even while later archive ranges are in flight."""
        header = struct.Struct('<I5H3I2H')
        with self.archive.open('rb') as stream:
            length = os.fstat(stream.fileno()).st_size
            while member['member'] not in self.local_members:
                stream.seek(self.next_header)
                raw = stream.read(header.size)
                if len(raw) < header.size:
                    return None
                magic, _, flags, method, _, _, crc, packed, unpacked, nname, nextra = header.unpack(raw)
                if magic != 0x04034b50 or flags & 9:
                    return None
                name_bytes = stream.read(nname)
                extra = stream.read(nextra)
                if len(extra) != nextra or len(name_bytes) != nname:
                    return None
                if packed == 0xffffffff:
                    j = 0
                    while j + 4 <= len(extra):
                        tag, size = struct.unpack_from('<HH', extra, j)
                        if tag == 1:
                            offset = j + 4 + (8 if unpacked == 0xffffffff else 0)
                            if offset + 8 > j + 4 + size or offset + 8 > len(extra):
                                return None
                            packed = struct.unpack_from('<Q', extra, offset)[0]
                            break
                        j += 4 + size
                    else:
                        return None
                data_at = stream.tell()
                if data_at + packed > length:
                    return None
                self.local_members[name_bytes.decode('utf-8')] = (data_at, packed, crc, method)
                self.next_header = data_at + packed
            offset, size, crc, method = self.local_members[member['member']]
            if method != 0 or size != member['bytes'] or crc != member['crc32']:
                return None
            stream.seek(offset)
            payload = stream.read(size)
            if len(payload) == size and zlib.crc32(payload) == crc:
                return payload
            return None

    def read(self, member, columns):
        path = self.root / member['path']
        while True:
            payload = None
            if path.exists() and path.stat().st_size == member['bytes']:
                payload = path.read_bytes()
            elif self.archive is not None and self.archive.is_file():
                payload = self.local_member(member)
                if payload is None:
                    try:
                        with ZipFile(self.archive) as archive:
                            payload = archive.read(member['member'])
                    except (BadZipFile, EOFError):
                        if not self.wait:
                            raise
            if payload is not None:
                if len(payload) != member['bytes'] or zlib.crc32(payload) != member['crc32']:
                    raise ValueError(f'Source does not match official CRC/size: {path}')
                return pl.read_parquet(io.BytesIO(payload), columns=columns)
            if not self.wait:
                raise FileNotFoundError(path)
            time.sleep(10)


def stage_shard(raw, part, excluded, runs):
    uid, clock = (raw[name].to_numpy() for name in ('user_id', 'timestamp'))
    period = (clock.astype('i8') - build.ORIGIN) // build.WIDTH
    if (period.min() < 0 or period.max() >= 2**build.PERIOD_BITS or uid.min() < 0 or uid.max() >= 2**build.UID_BITS):
        raise ValueError('Unsupported buyer or source time')
    eligible = (uid > 0) & ~np.isin(uid, excluded)
    packed = (uid.astype('u8') << build.PERIOD_BITS) | period.astype('u8')
    packed[~eligible] = 0
    row = {'part': part, 'eligible_feeds': int(eligible.sum())}
    for role, col in [('history', 'history__item_id'), ('shown', 'item_id')]:
        series = raw[col]
        lengths = series.list.len().fill_null(0).to_numpy()
        flat = series.filter(pl.Series(lengths > 0)).explode().to_numpy()
        if flat.dtype != np.int32:
            raise ValueError(f'Unexpected item dtype in {col}')
        row[role] = build.save_keys(runs / f'{part:03}-{role}.bin', flat, packed, lengths, clock[eligible].max(initial=0))
    return row


def build_index(raw_root, cache, archive=None, wait=False):
    cache.mkdir(parents=True, exist_ok=True)
    # Use the original sort/merge and cleanup code in this standalone builder process.
    build.WORK = cache
    source = OfficialInputs(raw_root, archive, wait)
    final = cache / 'index.json'
    if final.exists():
        return json.loads(final.read_text())
    runs = cache / 'runs'
    runs.mkdir(exist_ok=True)
    if not (cache / 'runs.json').exists():
        print('Reading val/test buyer exclusions', flush=True)
        holders = np.unique(np.concatenate([source.read(m, ['user_id'])['user_id'].to_numpy()
            for split in ('val', 'test') for m in source.files[split]]))
        holders = holders[holders > 0]
        identity = hashlib.sha256(holders.tobytes()).hexdigest()
        rows = []
        started = time.monotonic()
        for part, member in enumerate(source.files['train']):
            if int(Path(member['path']).name.split('-')[1]) != part:
                raise ValueError(f'Shard number mismatch: {member}')
            card = runs / f'{part:03}.json'
            if card.exists():
                row = json.loads(card.read_text())
                if (row['holders_sha256'] != identity or row['input_crc32'] != member['crc32'] or
                    any((runs / f'{part:03}-{r}.bin').stat().st_size != row[r]['entries'] * 8 for r in build.ROLE)):
                    raise ValueError(f'Incompatible staging checkpoint: {card}')
            else:
                raw = source.read(member, ['user_id', 'timestamp', 'history__item_id', 'item_id'])
                row = stage_shard(raw, part, holders, runs)
                row.update(holders_sha256=identity, input_crc32=member['crc32'])
                build.atomic_json(card, row)
                del raw
            rows.append(row)
            if part in (0, 7) or part % 32 == 31:
                print(f'Staged {part+1}/512 official train shards, {time.monotonic()-started:.1f}s', flush=True)
        build.atomic_json(cache / 'runs.json', {'shards': rows, 'excluded_eval_buyers': len(holders),
                          'width': build.WIDTH, 'origin': build.ORIGIN, 'holders_sha256': identity})
    for role in build.ROLE:
        build.merge(role)
    files = {}
    for name, reference in REFERENCE['source'].items():
        path = cache / name
        files[name] = {'bytes': path.stat().st_size, 'sha256': checksum(path)}
        if files[name] != reference:
            raise ValueError(f'Rebuilt {name} differs from the audited population index')
    manifest = {'fields': NAMES, 'width_seconds': build.WIDTH, 'origin': build.ORIGIN,
                'files': files, 'sources': 512, 'donor_labels_read': False, 'donor_positions_read': False,
                'runs_sha256': checksum(cache / 'runs.json')}
    build.atomic_json(final, manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True, help='Extracted competition directory')
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--zip', type=Path, help='Local ZIP fallback for unextracted members')
    parser.add_argument('--wait', action='store_true', help='Wait for the requested official member to become readable')
    args = parser.parse_args()
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:4])
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = 12 * 2**30 if soft < 0 else min(12 * 2**30, soft)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    args.cache.mkdir(parents=True, exist_ok=True)
    with (args.cache / 'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = build_index(args.raw, args.cache, args.zip, args.wait)
    print(json.dumps(receipt), flush=True)
