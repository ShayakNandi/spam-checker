"""Speed and memory of the shipped model (numbers in the report, Section 5.2).

Run from the repo root:  python report/scripts/benchmark.py
Needs: pip install -r requirements.txt psutil
"""
import resource
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import sklearn.feature_extraction.text, sklearn.linear_model, sklearn.pipeline  # noqa: E401,F401 (load libraries first)
from classifier import MODEL_PATH, classify_raw, load_model

proc = psutil.Process()
rss_libs = proc.memory_info().rss
start = time.perf_counter()
model = load_model()
load_s = time.perf_counter() - start
rss_model = proc.memory_info().rss
print(f"model.joblib {MODEL_PATH.stat().st_size / 1e6:.1f} MB on disk, loads in {load_s:.2f} s, "
      f"adds {(rss_model - rss_libs) / 1e6:.0f} MB RAM (process total {rss_model / 1e6:.0f} MB)")

raws = [p.read_bytes() for p in sorted((ROOT / "demo_emails").glob("*.eml"))]
for n in (1, 200, 10000):
    batch = (raws * (n // len(raws) + 1))[:n]
    best = float("inf")
    for _ in range(3):  # best of three runs
        start = time.perf_counter()
        classify_raw(model, batch)
        best = min(best, time.perf_counter() - start)
    print(f"batch of {n:>5}: {best / n * 1e6:6.0f} us per email, {n / best:7.0f} emails/s")

long_email = ("Subject: hi\n\n" + "we have a great offer for your account please read the attached report " * 280).encode()
start = time.perf_counter()
classify_raw(model, [long_email] * 1000)
print(f"20 KB email (the body cap): {(time.perf_counter() - start):.2f} ms per email")  # 1000 emails: seconds total = ms each
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3:.0f} MB (Linux reports KB)")
