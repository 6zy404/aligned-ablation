"""Preflight and bounded subprocess scheduling for a single visible GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

from data import (ARMS, CHANNELS, EPOCHS, data_hash, load_result, sha256, training_sources,
                  verify_pair, write_json, write_text)

ROOT = Path(__file__).resolve().parent
SEEDS = range(16)


def sources():
    return {**training_sources(), "gate_test.py": sha256(ROOT / "gate_test.py")}


def check(args, hashes):
    success = True
    for name, digest in hashes.items():
        code = subprocess.call([sys.executable, str(ROOT / "gate_test.py"), "--dataset", name,
                                "--data", str(args.data), "--out", str(args.out)])
        if code:
            success = False
            continue
        report = json.loads((args.out / f"gate_check_{name}.json").read_text(encoding="utf-8"))
        success &= report["passed"] and report["data_sha256"] == digest
        for label, row in report["runs"].items():
            print(f"{name} {label} {row['history'][0]['seconds']:.2f} s/epoch", flush=True)
    if not success:
        raise SystemExit("FAIL preflight. See gate_check files.")
    write_json(args.out / "PASS", dict(data=hashes, sources=sources()))
    print("PASS all requested datasets", flush=True)


def execute(args, job, digest):
    name, seed, arm = job
    folder = args.out / name
    folder.mkdir(exist_ok=True)
    tag = f"{arm}_s{seed}"
    cmd = [sys.executable, str(ROOT / "train.py"), "--dataset", name, "--data", str(args.data),
           "--arm", arm, "--seed", str(seed), "--epochs", str(EPOCHS), "--out", str(args.out)]
    for attempt in (1, 2):
        log_path = folder / f"{tag}.attempt{attempt}.log"
        try:
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            return load_result(args.out, name, arm, seed, digest)
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError,
                OverflowError, EOFError) as exc:
            status = "retry" if attempt == 1 else "MISSING"
            reason = f"exit {exc.returncode}" if isinstance(exc, subprocess.CalledProcessError) else str(exc)
            print(f"[{status}] {name} {tag} {reason} (see {log_path.name})", flush=True)
    # A failed process must never leave a completion marker for analysis.
    marker = folder / f"{tag}.json"
    if marker.exists():
        marker.replace(folder / f"{tag}.failed.json")
    return None


def run(args, hashes):
    marker = args.out / "PASS"
    if not marker.is_file():
        raise SystemExit("Missing PASS. Run check first.")
    proof = json.loads(marker.read_text(encoding="utf-8"))
    if (proof.get("sources") != sources()
            or any(proof.get("data", {}).get(k) != v for k, v in hashes.items())):
        raise SystemExit("Preflight does not cover these data and sources. Run check again.")
    start = time.monotonic()
    jobs = [(d, s, a) for d in hashes for s in args.seeds for a in ARMS]
    done, todo = {}, []
    for job in jobs:
        name, seed, arm = job
        try:
            done[job] = load_result(args.out, name, arm, seed, hashes[name])
        except (OSError, ValueError, KeyError, TypeError, OverflowError, EOFError):
            todo.append(job)
    skipped = len(done)
    print(f"{len(jobs)} jobs, {skipped} complete, {len(todo)} queued, "
          f"{args.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, args, job, hashes[job[0]]): job for job in todo}
        for count, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            row = future.result()
            if row is not None:
                done[job] = row
            eta = (time.monotonic() - start) * (len(todo) - count) / count / 3600
            state = "done" if row is not None else "MISSING"
            print(f"[{state}] {job[0]} {job[2]} s{job[1]} {skipped + count}/{len(jobs)} "
                  f"ETA {eta:.2f} h", flush=True)

    missing = [f"{d} {a} s{s}\n" for d, s, a in jobs if (d, s, a) not in done]
    write_text(args.out / "MISSING.txt", "".join(missing))
    for (dataset, seed, arm), row in done.items():
        base = done.get((dataset, seed, "base"))
        if arm != "base" and base is not None:
            verify_pair(base, row)
    print(f"R18C finished in {(time.monotonic() - start) / 3600:.2f} h; missing {len(missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "run"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", default="ETTm1,weather")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", default="0-15", help="seed range, e.g. 0-7 (all three arms of a seed always run together)")
    args = parser.parse_args()
    lo, _, hi = args.seeds.partition("-")
    args.seeds = list(range(int(lo), int(hi or lo) + 1))
    if not set(args.seeds) <= set(SEEDS) or not args.seeds:
        parser.error("--seeds must lie within 0-15")
    names = [s.strip() for s in args.datasets.split(",")]
    if len(set(names)) != len(names) or not set(names).issubset(CHANNELS) or args.workers < 1:
        parser.error("Use distinct ETTm1/weather datasets and positive --workers")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "check":
        (args.out / "PASS").unlink(missing_ok=True)
    hashes = {d: data_hash(args.data, d) for d in names}
    if args.stage == "check":
        check(args, hashes)
    else:
        run(args, hashes)


if __name__ == "__main__":
    main()
