"""Multi-connection download (standard library only). SETUP_env.bat uses it for the PyTorch
wheels: a public mirror limits the speed of each connection, so pip's single connection is slow.

    python fast_download.py URL OUT_FILE [--conns 8] [--sha256-index URL] [--log FILE]

The file is split into pieces fetched over several connections with HTTP range requests (each
piece retried on errors), then checked: size, the CRC of every member if it is a zip/wheel, and
the sha256 from --sha256-index (a pip "simple" index page, e.g. download.pytorch.org/whl/cu126/torch/)
when that page can be read. A finished file that passes the checks is not downloaded again.
Exit code 0 = OK, 1 = failed (the caller falls back to pip's own download).
"""
import argparse
import hashlib
import os
import queue
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile

HEADERS = {"User-Agent": "dqn-setup-fast-download/1.0"}
BLOCK = 1 << 20


def log(args, msg):
    print(msg)
    if args.log:
        with open(args.log, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def quote_url(url):
    """'+' in a wheel name has to be %2B in the URL path."""
    p = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(p._replace(path=urllib.parse.quote(urllib.parse.unquote(p.path))))


def remote_size(url):
    """Total size from a 1-byte range request (also checks that ranges are supported)."""
    req = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        m = re.match(r"bytes 0-0/(\d+)", r.headers.get("Content-Range", ""))
        if r.status != 206 or not m:
            raise IOError("server does not support range requests (status %s)" % r.status)
        return r.geturl(), int(m.group(1))


def worker(url, path, pieces, progress, lock, errors):
    with open(path, "r+b") as f:
        while not errors:
            try:
                start, end = pieces.get_nowait()
            except queue.Empty:
                return
            for attempt in range(6):
                got = 0
                try:
                    req = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=%d-%d" % (start, end)})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        if r.status != 206:
                            raise IOError("status %s" % r.status)
                        while True:
                            buf = r.read(BLOCK)
                            if not buf:
                                break
                            f.seek(start + got)
                            f.write(buf)
                            got += len(buf)
                            with lock:
                                progress[0] += len(buf)
                    if got != end - start + 1:
                        raise IOError("short read: %d of %d bytes" % (got, end - start + 1))
                    break
                except Exception as e:
                    with lock:
                        progress[0] -= got
                    if attempt == 5:
                        errors.append("bytes %d-%d: %r" % (start, end, e))
                        return
                    time.sleep(2 * (attempt + 1))


def fmt_time(s):
    s = int(s)
    return "%d:%02d:%02d" % (s // 3600, s // 60 % 60, s % 60)


def download(args, url, size, part):
    with open(part, "wb") as f:
        f.truncate(size)
    piece = args.piece_mb << 20
    pieces = queue.Queue()
    for start in range(0, size, piece):
        pieces.put((start, min(start + piece, size) - 1))
    progress, lock, errors = [0], threading.Lock(), []
    threads = [threading.Thread(target=worker, args=(url, part, pieces, progress, lock, errors), daemon=True)
               for _ in range(min(args.conns, pieces.qsize()))]
    t0 = time.time()
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(0.5)
        done, el = progress[0], time.time() - t0
        rate = done / el if el > 0 else 0
        eta = fmt_time((size - done) / rate) if rate > 0 else "?"
        sys.stdout.write("\r  %.2f/%.2f GB  %.1f MB/s  eta %s  (%d connections)   "
                         % (done / 1e9, size / 1e9, rate / 1e6, eta, len(threads)))
        sys.stdout.flush()
    print()
    if errors:
        raise IOError("download failed: " + "; ".join(errors[:3]))
    el = time.time() - t0
    log(args, "  downloaded %.2f GB in %s (%.1f MB/s)" % (size / 1e9, fmt_time(el), size / el / 1e6))


def expected_sha256(args, name):
    if not args.sha256_index:
        return None
    try:
        req = urllib.request.Request(args.sha256_index, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as r:
            page = r.read().decode("utf-8", "replace")
    except Exception as e:
        log(args, "  (could not read the sha256 index: %r)" % (e,))
        return None
    for href, digest in re.findall(r'href="([^"#]+)#sha256=([0-9a-f]{64})"', page):
        if urllib.parse.unquote(href.rsplit("/", 1)[-1]) == name:
            return digest
    log(args, "  (%s is not in the sha256 index)" % name)
    return None


def check(args, path, size, sha):
    """None if the file is good, else what is wrong with it."""
    if os.path.getsize(path) != size:
        return "size %d, expected %d" % (os.path.getsize(path), size)
    if path.endswith((".whl", ".zip")):
        try:
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
        except Exception as e:
            return "not a valid zip: %r" % (e,)
        if bad:
            return "CRC error in %s" % bad
    if sha:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for buf in iter(lambda: f.read(BLOCK * 8), b""):
                h.update(buf)
        if h.hexdigest() != sha:
            return "sha256 mismatch"
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("out")
    p.add_argument("--conns", type=int, default=8)
    p.add_argument("--piece-mb", type=int, default=16)
    p.add_argument("--sha256-index", default=None)
    p.add_argument("--log", default=None)
    args = p.parse_args()
    name = os.path.basename(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    try:
        url, size = remote_size(quote_url(args.url))
        log(args, "%s (%.1f MB) from %s" % (name, size / 1e6, urllib.parse.urlsplit(url).netloc))
        sha = expected_sha256(args, name)
        if os.path.isfile(args.out) and check(args, args.out, size, sha) is None:
            log(args, "  already downloaded and checked - reusing it")
            return 0
        part = args.out + ".part"
        download(args, url, size, part)
        print("  checking the file ...")
        problem = check(args, part, size, sha)
        if problem:
            os.remove(part)
            raise IOError(problem)
        os.replace(part, args.out)
        log(args, "  OK (size, zip CRCs%s)" % (", sha256" if sha else ""))
        return 0
    except Exception as e:
        log(args, "  FAILED: %s" % (e,))
        return 1


if __name__ == "__main__":
    sys.exit(main())
