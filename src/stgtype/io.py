import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def save(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    def convert(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    tmp = p.with_name(p.name + '.writing')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=convert)+'\n')
    tmp.replace(p)


def identity(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@contextlib.contextmanager
def lock(folder):
    import fcntl
    p = Path(folder); p.mkdir(parents=True, exist_ok=True)
    with (p/'.execution.lock').open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try: yield
        finally: fcntl.flock(f, fcntl.LOCK_UN)


def snapshot(folder):
    folder = Path(folder); target = folder/'source_snapshot'; target.mkdir(exist_ok=True)
    if (folder/'source_manifest.json').exists():
        manifest=read(folder/'source_manifest.json')
        for name,digest in manifest.items():
            if sha(target/name)!=digest or sha(Path(__file__).parent/name)!=digest:
                raise ValueError('Recorded implementation changed; replay its frozen source or start a new scientific run')
        return manifest
    manifest = {}
    for source in sorted(Path(__file__).parent.glob('*.py')):
        manifest[source.name] = sha(source)
        dest = target/source.name
        if dest.exists() and sha(dest) != manifest[source.name]:
            raise ValueError('The recorded numerical implementation changed; use a new run directory')
        shutil.copy2(source, dest)
    save(folder/'source_manifest.json', manifest)
    return manifest


def environment():
    import importlib.metadata
    import torch
    info = {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','torch','numba','scikit-learn']},
            'cpu_count':os.cpu_count(), 'torch_threads':torch.get_num_threads(),
            'ram_kib':int(Path('/proc/meminfo').read_text().split('MemTotal:')[1].split()[0])}
    if torch.cuda.is_available():
        info.update(gpu=torch.cuda.get_device_name(), gpu_bytes=torch.cuda.get_device_properties(0).total_memory)
    return info
