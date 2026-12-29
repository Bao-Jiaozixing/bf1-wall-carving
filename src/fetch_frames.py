# -*- coding: utf-8 -*-
"""fetch_frames.py -- parallel downloader for bad_apple_resources frames.

  python fetch_frames.py 1 6573 [cache_dir] [threads]

Skips frames already on disk (valid PNG), retries 429/slow responses across
mirrors, prints progress.  For a whole film prefer the video route:
bad_apple_video.mp4 + ffmpeg (see SKILL.md), this script is for a few frames.

Mirror speed measured from this host: v6.gh-proxy.com / gcore.jsdelivr.net
~1 MB/s; gh-proxy.com ~1.6 s per small frame; ghproxy.net ~20 s per frame.
"""
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

RAW = "https://raw.githubusercontent.com/wttdotm/bad_apple_resources/main/frames/%04d.png"
URLS = ["https://v6.gh-proxy.com/" + RAW,
        "https://gcore.jsdelivr.net/gh/wttdotm/bad_apple_resources@main/frames/%04d.png",
        "https://testingcf.jsdelivr.net/gh/wttdotm/bad_apple_resources@main/frames/%04d.png",
        "https://gh-proxy.com/" + RAW]
PNG_SIG = b"\x89PNG\r\n\x1a\n"


def ok(path):
    try:
        if os.path.getsize(path) < 200:
            return False
        with open(path, "rb") as f:
            return f.read(8) == PNG_SIG
    except OSError:
        return False


def fetch(n, d):
    path = os.path.join(d, "f%04d.png" % n)
    if ok(path):
        return "skip"
    for attempt in range(6):
        url = URLS[attempt % len(URLS)] % n
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            if len(data) > 200 and data[:8] == PNG_SIG:
                tmp = path + ".part"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, path)
                return "ok"
            return "bad"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "404"
            time.sleep(1.0 + attempt * 1.5)
        except Exception:
            time.sleep(1.0 + attempt * 1.5)
    return "fail"


def main():
    a = int(sys.argv[1]); b = int(sys.argv[2])
    d = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "..", "frames")
    th = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    os.makedirs(d, exist_ok=True)
    nums = list(range(a, b + 1))
    stats = {"ok": 0, "skip": 0, "404": [], "fail": []}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=th) as ex:
        for i, (n, r) in enumerate(zip(nums, ex.map(lambda n: fetch(n, d), nums))):
            if r == "ok":
                stats["ok"] += 1
            elif r == "skip":
                stats["skip"] += 1
            elif r == "404":
                stats["404"].append(n)
            else:
                stats["fail"].append(n)
            if (i + 1) % 200 == 0:
                print("fetched %d/%d  (ok %d skip %d 404 %d fail %d)  %.0fs" % (
                    i + 1, len(nums), stats["ok"], stats["skip"], len(stats["404"]),
                    len(stats["fail"]), time.time() - t0))
                sys.stdout.flush()
    print("DONE ok=%d skip=%d 404=%s fail=%s time=%.0fs" % (
        stats["ok"], stats["skip"], stats["404"][:20], stats["fail"][:20], time.time() - t0))


if __name__ == "__main__":
    main()
