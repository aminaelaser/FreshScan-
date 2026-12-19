"""
FreshScan - end-to-end smoke test against a RUNNING backend (real model, real images).

    uvicorn main:app --port 8000          # in the backend folder, with the real model in place
    python e2e_smoke.py --images path/to/images [--expected expected.csv] [--url http://localhost:8000]

expected.csv (optional) has columns:  filename,fruit,freshness   (names exactly as in class_labels.json)
Writes e2e_results.csv. Reports HTTP status counts, latency, and - only if expected.csv is given - agreement
with YOUR expected labels on this small sample. A small sample is a smoke test, NOT a model evaluation.
"""
import argparse, csv, mimetypes, statistics, sys, time
from collections import Counter
from pathlib import Path
import requests

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--expected", default=None)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", default="e2e_results.csv")
    a = ap.parse_args()

    h = requests.get(f"{a.url}/health", timeout=10).json()
    print("health:", h)
    if not h.get("model_loaded"):
        print("WARNING: model_loaded is false - predictions will return 503 or load lazily on first call.")

    exp = {}
    if a.expected:
        with open(a.expected, newline="") as f:
            exp = {r["filename"]: r for r in csv.DictReader(f)}

    files = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in EXT)[: a.limit]
    if not files:
        sys.exit("no images found")

    rows, lat = [], []
    for p in files:
        t = time.perf_counter()
        with open(p, "rb") as fh:
            r = requests.post(f"{a.url}/predict", files={"file": (p.name, fh, mimetypes.guess_type(p.name)[0] or "image/jpeg")}, timeout=60)
        dt = (time.perf_counter() - t) * 1000; lat.append(dt)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        e = exp.get(p.name, {})
        rows.append(dict(file=p.name, http=r.status_code, ms=round(dt, 1),
                         fruit=body.get("fruit"), fruit_conf=body.get("fruit_confidence"),
                         freshness=body.get("freshness"), fresh_conf=body.get("freshness_confidence"),
                         expected_fruit=e.get("fruit"), expected_freshness=e.get("freshness"),
                         detail=body.get("detail") if r.status_code != 200 else ""))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print("HTTP status counts:", dict(Counter(r["http"] for r in rows)))
    print(f"latency ms: median {statistics.median(lat):.0f}  max {max(lat):.0f}  (first call may include model load)")
    ok = [r for r in rows if r["http"] == 200 and r["expected_fruit"]]
    if ok:
        print(f"labelled sample n={len(ok)}: fruit match {sum(r['fruit']==r['expected_fruit'] for r in ok)}/{len(ok)}, "
              f"freshness match {sum(r['freshness']==r['expected_freshness'] for r in ok)}/{len(ok)}  (smoke test only)")
    print("details:", a.out)

if __name__ == "__main__":
    main()
