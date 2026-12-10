import re, sys, html, shutil, requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

OUT = Path(r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\new_pointclouds")
OUT.mkdir(exist_ok=True)
SRC = Path(r"D:\et-ms-fusion\newpc")
ids = [l.strip() for l in open(SRC / "links.txt") if l.strip()]
GUARD = 1.5e9


def resolve(url):
    t = requests.get(url, timeout=60).text
    m = re.search(r'href="(https://[^"]*\.zip\?[^"]+)"', t)
    return html.unescape(m.group(1))


jobs = []
for i, url in enumerate(ids, 1):
    z = resolve(url)
    n = int(requests.head(z, timeout=60).headers["content-length"])
    jobs.append((n, i, z))
jobs.sort()

old = SRC / "dl_01.zip"
if old.exists():
    shutil.move(str(old), OUT / "dl_01.zip")
    print("moved dl_01", flush=True)
(SRC / "dl_02.zip").unlink(missing_ok=True)


def get(job):
    n, i, z = job
    dest = OUT / f"dl_{i:02d}.zip"
    if dest.exists() and dest.stat().st_size == n:
        return f"{i} already complete"
    free = shutil.disk_usage(OUT).free
    if free - n < GUARD:
        return f"{i} SKIPPED (needs {n/1e9:.2f} GB, free {free/1e9:.1f} GB)"
    with requests.get(z, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for c in r.iter_content(1 << 22):
                f.write(c)
    return f"{i} done {n/1e9:.2f} GB"


with ThreadPoolExecutor(3) as ex:
    for r in ex.map(get, jobs):
        print(r, flush=True)
