"""Publish verified files across the local WSL and Windows volumes."""
import errno
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time


@lru_cache(maxsize=1)
def native_powershell():
    shell=shutil.which("powershell.exe")
    if shell:
        return shell
    installed=Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
    return str(installed) if installed.is_file() else None


def windows_hash_command():
    return ("$sha=[Security.Cryptography.SHA256]::Create(); $inputFile=[IO.File]::OpenRead($p); "
            "try { [Console]::Write([BitConverter]::ToString($sha.ComputeHash($inputFile)).Replace('-','')) } "
            "finally { $inputFile.Dispose(); $sha.Dispose() }")


def digest(file):
    win=windows_path(file)
    shell=native_powershell() if win and file.stat().st_size>64<<20 else None
    if shell:
        command=("$ErrorActionPreference='Stop'; $p='"+win.replace("'","''")+"'; "+windows_hash_command())
        return subprocess.check_output([shell,"-NoProfile","-NonInteractive","-Command",command]).decode("ascii").strip().lower()
    if not win:
        with file.open("rb") as stream:
            return hashlib.file_digest(stream,"sha256").hexdigest()
    sha=hashlib.sha256()
    with file.open("rb",buffering=0) as stream:
        pos,failures=0,0
        while True:
            try:
                chunk=stream.read((16 if failures else 128)<<10)
            except OSError as exc:
                if exc.errno not in (errno.ENOMEM,errno.ENOBUFS,errno.EAGAIN) or failures>=15:
                    raise
                failures+=1
                time.sleep(min(2,.1*failures))
                stream.seek(pos)
                continue
            if not chunk:
                break
            sha.update(chunk)
            pos+=len(chunk)
            failures=0
    return sha.hexdigest()


def windows_path(path):
    parts = path.resolve().parts
    if len(parts)>=4 and parts[1]=="mnt" and len(parts[2])==1 and parts[2].isascii() and parts[2].isalpha():
        return parts[2].upper()+":/"+"/".join(parts[3:])


@contextmanager
def read_payload(file,offset):
    win=windows_path(file)
    shell=native_powershell() if win else None
    if shell:
        command=("$ErrorActionPreference='Stop'; $f=[IO.File]::OpenRead('"+win.replace("'","''")+"'); "
                 f"try {{ $f.Position={int(offset)}; $f.CopyTo([Console]::OpenStandardOutput(),131072) }} "
                 "finally { $f.Dispose() }")
        with subprocess.Popen([shell,"-NoProfile","-NonInteractive","-Command",command],
                              stdout=subprocess.PIPE) as proc:
            try:
                yield proc.stdout,False
            finally:
                proc.stdout.close()
            if proc.wait():
                raise OSError(f"Native file reader failed for {file}")
    else:
        with file.open("rb",buffering=0) as reader:
            reader.seek(offset)
            yield reader,True


def publish_file(source,target):
    """Publish one complete, generated file, including a cross-device transfer when required."""
    target.parent.mkdir(parents=True,exist_ok=True)
    try:
        os.rename(source,target)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    with TemporaryDirectory(dir=target.parent) as tmp:
        partial=Path(tmp)/target.name
        win=windows_path(partial)
        shell=native_powershell() if win else None
        if shell:
            # Native Windows writes avoid DrvFs bulk-write ENOMEM under host memory pressure.
            command=("$ErrorActionPreference='Stop'; $p='"+win.replace("'","''")+"'; "
                     "$out=[IO.File]::Open($p,'CreateNew','Write','None'); "
                     "try { [Console]::OpenStandardInput().CopyTo($out,131072) } finally { $out.Dispose() }; "
                     +windows_hash_command())
            with source.open("rb") as incoming:
                run=subprocess.run([shell,"-NoProfile","-NonInteractive","-Command",command],stdin=incoming,
                                   stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            if run.returncode:
                raise OSError(run.stderr.decode(errors="replace"))
            output_hash=run.stdout.decode("ascii").strip().lower()
        else:
            shutil.copyfile(source,partial)
            output_hash=digest(partial)
        if source.stat().st_size!=partial.stat().st_size or digest(source)!=output_hash:
            raise ValueError(f"Cross-volume transfer differs for {target}")
        partial.replace(target)
    source.unlink()
    return output_hash


def save_tensor(value,target,scratch):
    import torch
    if windows_path(target) and native_powershell():
        scratch.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=scratch) as directory:
            staged=Path(directory)/target.name
            torch.save(value,staged)
            return publish_file(staged,target)
    else:
        torch.save(value,target)


def load_verified_tensor(file, expected):
    """Hash the checkpoint bytes used for deserialization, using native reads on Windows."""
    import torch
    if windows_path(file) and native_powershell():
        with read_payload(file,0) as (stream,_):
            data=stream.read()
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError(f"Changed checkpoint tensor file {file}")
        return torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
    if digest(file)!=expected:
        raise ValueError(f"Changed checkpoint tensor file {file}")
    return torch.load(file,map_location="cpu",weights_only=True)
