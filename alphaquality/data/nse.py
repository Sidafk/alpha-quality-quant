"""Download NSE's public end-of-day archives.

Three archives are used, all published by the exchange:

  bhav     every security that traded that day, including ones later delisted
  actions  corporate actions with ex-dates (taken from the daily "PR" bundle)
  index    closing levels and dividend yields of every NSE index

Files are cached under data/raw and never re-fetched. Dates with no file
(weekends, holidays) are remembered so that a re-run costs nothing. The raw
files belong to NSE and are not redistributed with this repository.
"""
import argparse
import http.client
import io
import json
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

HOST = "nsearchives.nseindia.com"
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}
UDIFF_START = date(2024, 7, 8)  # NSE changed the bhavcopy format on this date
_local = threading.local()


class DownloadError(RuntimeError):
    """The server answered, but not with a file or a clean 'no such file'."""


def url_for(kind, d):
    if kind == "bhav":
        if d >= UDIFF_START:
            return f"/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
        mon = f"{d:%b}".upper()
        return f"/content/historical/EQUITIES/{d:%Y}/{mon}/cm{d:%d}{mon}{d:%Y}bhav.csv.zip"
    if kind == "actions":
        return f"/archives/equities/bhavcopy/pr/PR{d:%d%m%y}.zip"
    if kind == "index":
        return f"/content/indices/ind_close_all_{d:%d%m%Y}.csv"
    raise ValueError(kind)


def path_for(kind, d):
    ext = "zip" if kind == "bhav" else "csv"
    return RAW / kind / f"{d:%Y}" / f"{d:%Y%m%d}.{ext}"


def _get(url, tries=4):
    """Return the body, or None when the exchange has no file for that date."""
    for attempt in range(tries):
        try:
            conn = getattr(_local, "conn", None)
            if conn is None:
                conn = _local.conn = http.client.HTTPSConnection(HOST, timeout=30)
            conn.request("GET", url, headers=HEADERS)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                return body
            if resp.status == 404:
                return None
            raise DownloadError(f"HTTP {resp.status} for {url}")
        except (OSError, http.client.HTTPException, DownloadError):
            _local.conn = None
            if attempt == tries - 1:
                raise
            time.sleep(1.5 * 2 ** attempt)


def _extract(kind, body, url):
    """Check the payload is what we asked for; keep only the part we use."""
    if kind == "index":
        if not body.lstrip(b"\xef\xbb\xbf").startswith(b"Index Name"):
            raise DownloadError(f"unexpected content for {url}")
        return body
    if not body.startswith(b"PK"):
        raise DownloadError(f"not a zip file: {url}")
    if kind == "bhav":
        return body
    with zipfile.ZipFile(io.BytesIO(body)) as z:  # keep only the corporate actions
        names = [n for n in z.namelist() if n.lower().startswith("bc") and n.lower().endswith(".csv")]
        return z.read(names[0]) if names else b""


def fetch(kind, d):
    path = path_for(kind, d)
    if path.exists():
        return "cached"
    url = url_for(kind, d)
    body = _get(url)
    if body is None:
        return "missing"
    data = _extract(kind, body, url)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return "new"


def download(kind, dates, threads=3):
    """Fetch every date not already cached. Returns the list of failed dates."""
    log = RAW / f"no_file_{kind}.txt"
    known = set(log.read_text().split()) if log.exists() else set()
    todo = [d for d in dates if f"{d:%Y%m%d}" not in known and not path_for(kind, d).exists()]
    failed, lock = [], threading.Lock()
    RAW.mkdir(parents=True, exist_ok=True)

    def one(d):
        try:
            if fetch(kind, d) == "missing":
                with lock, log.open("a") as f:
                    f.write(f"{d:%Y%m%d}\n")
        except Exception as e:  # recorded and reported, never treated as a holiday
            with lock:
                failed.append((d, repr(e)))

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, todo))
    print(f"{kind}: {len(todo)} requested, {len(failed)} failed", flush=True)
    for d, e in failed[:10]:
        print(f"  {d} {e}", file=sys.stderr)
    return failed


def weekdays(start, end, step=1):
    out = [start + timedelta(i) for i in range((end - start).days + 1)]
    return [d for d in out if d.weekday() < 5][::step]


def special_sessions():
    """Weekend dates just before each break the last panel build found.

    NSE sometimes trades at weekends (Budget days, Diwali). The build notices
    because the next session's PREVCLOSE does not match the last close on file.
    """
    log = json.loads((ROOT / "data" / "panel" / "build_log.json").read_text())
    days = {date.fromisoformat(s) - timedelta(k) for s in log["sessions_missing_before"] for k in range(1, 5)}
    return sorted(d for d in days if d.weekday() >= 5)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("kind", choices=["bhav", "actions", "index"])
    p.add_argument("--start", type=date.fromisoformat, default=date(2010, 1, 1))
    p.add_argument("--end", type=date.fromisoformat, default=date.today())
    p.add_argument("--step", type=int, default=1, help="every n-th weekday")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--special", action="store_true",
                   help="only the weekend sessions that the last panel build reported missing")
    a = p.parse_args()
    dates = special_sessions() if a.special else weekdays(a.start, a.end, a.step)
    sys.exit(1 if download(a.kind, dates, a.threads) else 0)


if __name__ == "__main__":
    main()
