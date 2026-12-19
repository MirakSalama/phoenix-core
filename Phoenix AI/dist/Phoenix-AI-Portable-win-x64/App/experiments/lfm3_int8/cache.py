"""Persistent, versioned bank images. Never persist conversation state."""
import hashlib
import os
from pathlib import Path
import tempfile

def fingerprint(path):
    p = path.resolve(strict=True)
    s = p.stat()
    return str(p), s.st_size, s.st_mtime_ns, s.st_ino

def blocks(banks):
    for bank in banks:
        view = memoryview(bank.view('uint8')).cast('B')
        for start in range(0, len(view), 4 << 20):
            yield view[start:start + (4 << 20)]

def load_or_pack(source, version, banks, pack):
    banks = tuple(banks)
    identity = fingerprint(source)
    key = hashlib.sha256(repr((identity, version, [b.nbytes for b in banks])).encode()).digest()
    root = Path(os.environ.get('PHOENIX_LFM3_CACHE') or Path(identity[0]).parent / '.phoenix-cache')
    path = root / ('lfm3-163-' + key.hex() + '.bin')
    try:
        with path.open('rb') as f:
            digest = hashlib.sha256(key)
            for block in blocks(banks):
                if f.readinto(block) != len(block):
                    break
                digest.update(block)
            else:
                if f.read(33) == digest.digest() and fingerprint(source) == identity:
                    return 'hit'
    except OSError:
        pass
    pack()
    if fingerprint(source) != identity:
        raise RuntimeError('LFM3 changed while loading. Reload the model.')
    temp = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
            temp = Path(f.name)
            digest = hashlib.sha256(key)
            for block in blocks(banks):
                digest.update(block)
                f.write(block)
            f.write(digest.digest())
        os.replace(temp, path)
        return 'created'
    except OSError:
        return 'uncached'
    finally:
        if temp:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
