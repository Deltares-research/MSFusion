import re, sys, html, os, requests
from pathlib import Path

OUT = Path(r"D:\et-ms-fusion\newpc")
ids = [l.strip() for l in open(OUT / "links.txt") if l.strip()]
mode = sys.argv[1] if len(sys.argv) > 1 else "info"


def resolve(url):
    t = requests.get(url, timeout=60).text
    plain = re.sub(r"<[^>]+>", " ", re.sub(r"data:image[^\"]+", "", t))
    m = re.search(r'href="(https://[^"]*\.zip\?[^"]+)"', t)
    size = re.search(r"Uncompressed size\s*([\d.]+ \w+)", plain)
    proj = re.search(r"(\S.*?) - Download #", plain)
    return html.unescape(m.group(1)) if m else None, size.group(1) if size else "?", proj.group(1).strip() if proj else "?"


tot = 0
for i, url in enumerate(ids, 1):
    z, size, proj = resolve(url)
    zl = None
    if z:
        h = requests.head(z, timeout=60)
        zl = int(h.headers.get("content-length", 0))
        tot += zl
    print(i, proj, size, f"zip={zl/1e9:.2f} GB" if zl else "NO ZIP", flush=True)
    if mode == "get" and z:
        dest = OUT / f"dl_{i:02d}.zip"
        if dest.exists() and dest.stat().st_size == zl:
            continue
        with requests.get(z, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for c in r.iter_content(1 << 22):
                    f.write(c)
        print("  saved", dest, flush=True)
print(f"total zip {tot/1e9:.1f} GB")
