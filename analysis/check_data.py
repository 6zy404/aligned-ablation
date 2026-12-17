"""Verify downloaded files in a training copy without loading any pickles."""
import csv
import hashlib
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if sys.argv[1:] not in (["stock"],["vit"]):
    raise SystemExit("Pass stock or vit")
ok = True
with (root/"DATA_SHA256.csv").open(encoding="utf8",newline="") as f:
    for r in csv.DictReader(f):
        if r["path"].startswith("data/cifar10/") != (sys.argv[1]=="vit"):
            continue
        path = root/r["path"]
        match = path.is_file() and path.stat().st_size==int(r["bytes"])
        if match:
            with path.open("rb") as data:
                match = hashlib.file_digest(data,"sha256").hexdigest()==r["sha256"]
        print("OK" if match else "MISSING OR DIFFERENT",r["path"])
        ok &= match
sys.exit(0 if ok else 1)
