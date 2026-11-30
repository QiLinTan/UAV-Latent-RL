"""Lossless milestone compression and uncompressed content hashes."""

import contextlib
import gzip
from hashlib import sha256
from pathlib import Path
import tempfile

from stage5_paths import sha
from wiring_environment import read,write


def freeze_checkpoint(raw, node):
    folder=raw.parent
    manifest=folder/"checkpoint_sha256.json"
    entries=read(manifest) if manifest.exists() else {}
    target=folder/f"checkpoint_{node:06d}.pt.gz"
    key=str(node)
    if key in entries:
        assert sha(raw)==entries[key]["checkpoint_sha256"] and sha(target)==entries[key]["storage_sha256"]
        return
    temp=target.with_suffix(".tmp")
    digest=sha256()
    with raw.open("rb") as incoming, gzip.GzipFile(filename=str(temp),mode="wb",compresslevel=3,mtime=0) as outgoing:
        for block in iter(lambda:incoming.read(1<<20),b""):
            digest.update(block)
            outgoing.write(block)
    temp.replace(target)
    entries[key]=dict(checkpoint_sha256=digest.hexdigest(),storage_sha256=sha(target),
                      bytes=raw.stat().st_size,stored_bytes=target.stat().st_size,file=target.name)
    write(manifest,entries)


@contextlib.contextmanager
def unpack_checkpoint(entry):
    source=Path(entry["path"])
    if source.suffix!=".gz":
        yield source
        return
    with tempfile.TemporaryDirectory(prefix="closure-checkpoint-") as directory:
        target=Path(directory)/"checkpoint.pt"
        digest=sha256()
        with gzip.open(source,"rb") as incoming,target.open("wb") as outgoing:
            for block in iter(lambda:incoming.read(1<<20),b""):
                digest.update(block)
                outgoing.write(block)
        assert digest.hexdigest()==entry["checkpoint_sha256"], "Checkpoint content SHA256 mismatch"
        yield target
