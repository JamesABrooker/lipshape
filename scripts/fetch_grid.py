"""Download a small, fixed subset of the GRID corpus and extract its landmarks.

GRID (Cooke, Barker, Cunningham & Shao, 2006) is CC BY 4.0: https://doi.org/10.5281/zenodo.3625687
Only the needed clips are read out of the remote zips (about 0.3 GB, not 16 GB).

    python scripts/fetch_grid.py            # writes data/grid/ (never committed)

For each speaker it takes the first ``--per-letter`` sentences (by file name) for each of
the letters R, E, U, M and N, which is what articulation_check.py compares.
"""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path, PurePosixPath

URL = "https://zenodo.org/api/records/3625687/files/{}.zip/content"
SPEAKERS = ("s1", "s2", "s4", "s5", "s7", "s10", "s11", "s12", "s15", "s18")
LETTERS = "reumn"


class HttpFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, using HTTP range requests."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with self._open(0, 0) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _open(self, first: int, last: int):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        return urllib.request.urlopen(req, timeout=60)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf) -> int:
        if self.pos >= self.size or not len(buf):
            return 0
        last = min(self.size, self.pos + len(buf)) - 1
        for attempt in range(6):
            try:
                with self._open(self.pos, last) as r:
                    data = r.read()
                break
            except (OSError, HTTPException) as e:  # timeouts, 429s, cut-off responses
                error = e
            if attempt == 5:
                raise OSError(f"{self.url}: giving up after 6 attempts ({error})")
            time.sleep(2**attempt)
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip(name: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpFile(URL.format(name)), 1 << 19))


def fetch_speaker(speaker: str, out: Path, per_letter: int) -> list[str]:
    """Download one speaker's clips. The fourth character of a GRID file name is the
    letter spoken: ``bbaf2n`` is "bin blue at F 2 now"."""
    with open_zip(speaker) as z:
        names = sorted(
            n for n in z.namelist() if n.endswith(".mpg") and not n.startswith("__MACOSX")
        )
        picked = []
        for letter in LETTERS:
            picked += [n for n in names if Path(n).stem[3] == letter][:per_letter]
        (out / speaker).mkdir(parents=True, exist_ok=True)
        for n in picked:
            dest = out / speaker / Path(n).name
            if not dest.exists():
                dest.write_bytes(z.read(n))
    print(f"{speaker}: {len(picked)} clips", flush=True)
    return [Path(n).stem for n in picked]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("-o", "--out", type=Path, default=Path("data/grid"))
    p.add_argument("--per-letter", type=int, default=12)
    args = p.parse_args()
    from lipshape.extract import extract

    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        picked = dict(
            zip(
                SPEAKERS,
                pool.map(lambda s: fetch_speaker(s, args.out, args.per_letter), SPEAKERS),
                strict=True,
            )
        )

    rows = []
    with open_zip("alignments") as z:
        folders = defaultdict(set)
        for name in map(PurePosixPath, z.namelist()):
            if name.suffix == ".align" and name.parts[0] == "alignments":
                folders[name.parent.name].add(name.stem)
        for speaker, clips in picked.items():
            # Speaker numbers differ between the video and timing archives (videos s5 are
            # timings s6), so match on the sentences, which no two speakers share.
            match = [f for f, stems in folders.items() if stems.issuperset(clips)]
            if len(match) != 1:
                raise RuntimeError(f"{speaker}: {len(match)} timing folders match its clips")
            for clip in clips:
                name = f"alignments/{match[0]}/{clip}.align"
                base = args.out / speaker / clip
                base.with_suffix(".align").write_bytes(z.read(name))
                files = [f"{base}{ext}" for ext in (".npz", ".wav", ".mpg", ".align")]
                rows.append([f"{speaker}_{clip}", speaker, *files])

    for _, speaker, npz, wav, mpg, _ in rows:
        if not Path(wav).exists():
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", mpg, "-ac", "1", wav], check=True
            )
        if not Path(npz).exists():
            extract(mpg, speaker=speaker).save(npz)

    with open(args.out / "clips.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "speaker", "landmarks", "audio", "video", "align"])
        w.writerows(rows)
    print(f"{len(rows)} clips -> {args.out / 'clips.csv'}")


if __name__ == "__main__":
    main()
