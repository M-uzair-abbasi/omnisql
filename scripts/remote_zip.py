"""Read parts of a big remote .zip without downloading all of it.

The official evaluation data (`data.zip`, 22 GB) bundles the nine benchmarks
together with SynSQL-2.5M, the training set we do not need. A zip file keeps
its table of contents at the end, so with HTTP range requests we can read that
table, then fetch only the members we want.

    python3 -I scripts/remote_zip.py list                      # top-level folders + sizes
    python3 -I scripts/remote_zip.py list --depth 2
    python3 -I scripts/remote_zip.py extract --dest DIR        # the nine benchmarks only

Standard library only, so it runs before any environment is set up.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

DATA_ZIP_URL = (
    "https://huggingface.co/datasets/seeklhy/OmniSQL-datasets/resolve/main/data.zip"
)
CACHE_DIR = Path.home() / ".cache" / "omnisql-remote-zip"

# Everything the nine benchmarks need (see upstream eval_open_source_models.py):
# the pre-processed prompts, gold answers and databases. Left out on purpose:
# SynSQL-2.5M and BIRD-train (~70 GB unpacked, training only), the BM25 value
# indexes (only needed to rebuild the prompts, which ship pre-built), and a
# duplicate copy of the Spider2.0 databases.
BENCHMARK_MEMBERS = [
    # pre-processed prompts (the exact model inputs the paper used)
    "data/dev_spider.json",
    "data/test_spider.json",
    "data/dev_bird.json",
    "data/test_spider2_sqlite.json",
    "data/dev_spider_dk.json",
    "data/dev_spider_realistic.json",
    "data/dev_spider_syn.json",
    "data/dev_ehrsql.json",
    "data/dev_sciencebenchmark.json",
    # Spider dev/test (+ Syn and Realistic reuse these databases)
    "data/spider/database/",
    "data/spider/test_database/",
    "data/spider/dev_gold.sql",
    "data/spider/test_gold.sql",
    "data/spider/dev.json",
    "data/spider/test.json",
    "data/spider/tables.json",
    "data/spider/test_tables.json",
    "data/Spider-Syn/spider_syn_gold.sql",
    "data/Spider-Syn/dev.json",
    "data/spider-realistic/spider_realistic_gold.sql",
    "data/spider-realistic/spider-realistic.json",
    # Spider-DK
    "data/Spider-DK/database/",
    "data/Spider-DK/spider_dk_gold.sql",
    "data/Spider-DK/Spider-DK.json",
    "data/Spider-DK/tables.json",
    # BIRD dev
    "data/bird/dev_20240627/",
    # Spider2.0-SQLite
    "data/spider2_sqlite/databases/",
    "data/spider2_sqlite/gold_exec_result/",
    "data/spider2_sqlite/spider2_sqlite_eval.jsonl",
    "data/spider2_sqlite/test.json",
    "data/spider2_sqlite/tables.json",
    # EHRSQL
    "data/EHRSQL/database/",
    "data/EHRSQL/dev.json",
    "data/EHRSQL/tables.json",
    # ScienceBenchmark (its databases are the single biggest piece, ~11 GB)
    "data/sciencebenchmark/databases/",
    "data/sciencebenchmark/dev.json",
    "data/sciencebenchmark/tables.json",
]

DEFAULT_EXCLUDES = ["/db_contents_index/", "/__MACOSX/", ".DS_Store"]


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file backed by HTTP range requests.

    Reads are served from 1 MiB blocks so that zipfile's many small reads of
    the central directory do not each become a network round trip.
    """

    BLOCK = 1 << 20

    def __init__(self, url: str) -> None:
        self.url = url
        self.pos = 0
        self.size = self._content_length()
        self._blocks: dict[int, bytes] = {}

    def _open(self, start: int, end: int):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(5):
            try:
                return urllib.request.urlopen(req, timeout=60)
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    def _content_length(self) -> int:
        with self._open(0, 0) as resp:
            content_range = resp.headers.get("Content-Range", "")
            if "/" not in content_range:
                raise RuntimeError("server does not support range requests")
            return int(content_range.rsplit("/", 1)[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def _block(self, index: int) -> bytes:
        if index not in self._blocks:
            if len(self._blocks) > 64:  # keep memory bounded
                self._blocks.clear()
            start = index * self.BLOCK
            end = min(start + self.BLOCK, self.size) - 1
            with self._open(start, end) as resp:
                self._blocks[index] = resp.read()
        return self._blocks[index]

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n > 4 * self.BLOCK:
            # The zip's table of contents (60 MB for data.zip) sits in the last
            # few MB of the file and is read in one go every run. Keep it on
            # disk so later runs start instantly. Member payloads elsewhere are
            # streamed and never cached.
            cache = None
            if self.pos >= self.size - (128 << 20):
                cache = CACHE_DIR / f"{self.size}-{self.pos}-{n}.bin"
                if cache.exists() and cache.stat().st_size == n:
                    self.pos += n
                    return cache.read_bytes()
            with self._open(self.pos, self.pos + n - 1) as resp:
                data = resp.read()
            if cache is not None and len(data) == n:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(data)
            self.pos += len(data)
            return data
        out = bytearray()
        while len(out) < n:
            index, offset = divmod(self.pos, self.BLOCK)
            chunk = self._block(index)[offset : offset + n - len(out)]
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def open_remote_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 16))


def wanted(name: str, includes: list[str]) -> bool:
    return any(name == inc or (inc.endswith("/") and name.startswith(inc)) for inc in includes)


def safe_target(dest: Path, member: str) -> Path:
    """Refuse members that would land outside `dest` (zip-slip)."""
    path = PurePosixPath(member)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe path in archive: {member}")
    return dest.joinpath(*path.parts)


def cmd_list(zf: zipfile.ZipFile, depth: int) -> None:
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for info in zf.infolist():
        key = "/".join(info.filename.split("/")[:depth])
        totals[key][0] += info.file_size
        totals[key][1] += 1
    for key, (size, count) in sorted(totals.items()):
        print(f"{size / 1e9:9.3f} GB  {count:8d} files  {key}")


def cmd_extract(zf: zipfile.ZipFile, dest: Path, includes: list[str], excludes: list[str], dry_run: bool) -> None:
    members = [
        i for i in zf.infolist()
        if wanted(i.filename, includes) and not i.is_dir() and not any(x in i.filename for x in excludes)
    ]
    if not members:
        sys.exit("nothing matched --include")
    missing = [inc for inc in includes if not any(wanted(m.filename, [inc]) for m in members)]
    if missing:
        print("WARNING: matched nothing:", ", ".join(missing), file=sys.stderr)
    total = sum(m.compress_size for m in members)
    unpacked = sum(m.file_size for m in members)
    print(f"{len(members)} files: {total / 1e9:.2f} GB to download, {unpacked / 1e9:.2f} GB on disk -> {dest}")
    if dry_run:
        return
    done = 0
    for i, info in enumerate(members, 1):
        target = safe_target(dest, info.filename)
        if target.exists() and target.stat().st_size == info.file_size:
            done += info.compress_size
            continue  # resumable: skip files already extracted
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        with zf.open(info) as src, open(tmp, "wb") as out:
            while chunk := src.read(1 << 20):
                out.write(chunk)
        tmp.replace(target)
        done += info.compress_size
        if i % 200 == 0 or i == len(members):
            print(f"  {i}/{len(members)} files, {done / 1e9:.2f}/{total / 1e9:.2f} GB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DATA_ZIP_URL)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("--depth", type=int, default=2)
    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--dest", type=Path, required=True)
    p_ext.add_argument("--include", nargs="+", default=BENCHMARK_MEMBERS)
    p_ext.add_argument("--exclude", nargs="*", default=DEFAULT_EXCLUDES)
    p_ext.add_argument("--dry-run", action="store_true", help="only print what would be downloaded")
    args = parser.parse_args()

    zf = open_remote_zip(args.url)
    if args.cmd == "list":
        cmd_list(zf, args.depth)
    else:
        cmd_extract(zf, args.dest, args.include, args.exclude, args.dry_run)


if __name__ == "__main__":
    main()
