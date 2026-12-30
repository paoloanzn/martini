#!/usr/bin/env python3
"""Check a Martini shader pack and correlate compute interfaces, graph passes and GPU samples."""
import sys

# Keep the standard library's inspect module available to argparse and its dependencies.
if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

INTERFACE = b"shader interface: "
TRACE = re.compile(rb"compute stage: frame=(\d+) command=(\d+) sample=(\d+) shader=([0-9a-f]{16})")
SELECTED = re.compile(rb"shader pack: (applied|checking)=([0-9a-f]{16})(?: body=([0-9a-f]{64}))?")
SKIPPED = re.compile(rb"shader check: skipped=([0-9a-f]{16})")
CHECK = re.compile(rb"shader check: frame=\d+ shader=([0-9a-f]{16}) bytes=(\d+) outputs=(\d+) "
                   rb"mismatches=(\d+)(?: completed=([01]))?(?: grid=([0-9]+x[0-9]+x[0-9]+))?")
FIELDS = {"shader", "threads", "buffers", "writable", "formatted"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uint(n):
    return type(n) is int and 0 <= n < 2**32


def check_interface(row):
    require(isinstance(row, dict) and set(row) in (FIELDS, {"shader", "threads", "interface"}), "unexpected interface fields")
    key = row["shader"]
    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "expected a full shader ID")
    dims = row["threads"]
    require(isinstance(dims, list) and len(dims) == 3 and all(uint(n) for n in dims)
            and 1 <= dims[0] * dims[1] * dims[2] <= 1024, f"{key}: invalid threadgroup")
    if "interface" in row:
        require(isinstance(row["interface"], str) and re.fullmatch("[0-9a-f]{64}", row["interface"]),
                f"{key}: invalid interface digest")
        return
    views = row["buffers"]
    require(isinstance(views, list) and 1 <= len(views) <= 28 and
            all(isinstance(v, list) and len(v) == 2 and all(uint(n) for n in v) for v in views),
            f"{key}: invalid buffer views")
    for field in ("writable", "formatted"):
        require(uint(row[field]) and row[field] < 1 << len(views), f"{key}: invalid {field} mask")


def read_file(path):
    require(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= 262144,
            f"{path}: expected a regular file of 1–262144 bytes")
    text = path.read_bytes().decode("utf-8")
    require("\0" not in text, f"{path}: found NUL")
    return text


def check_pack(folder):
    obj = json.loads(read_file(folder / "pack.json"))
    require(isinstance(obj, dict) and set(obj) == {"version", "kernels"} and
            type(obj["version"]) is int and obj["version"] == 1 and
            isinstance(obj["kernels"], list) and 1 <= len(obj["kernels"]) <= 256, "invalid version 1 pack")
    result = {}
    for entry in obj["kernels"]:
        require(isinstance(entry, dict) and "source" in entry, "missing kernel source")
        name = entry.pop("source")
        check_interface(entry)
        require(isinstance(name, str) and Path(name).name == name and Path(name).suffix == ".metal",
                "expected a .metal file beside pack.json")
        text = read_file(folder / name)
        require(text.strip() and "#" not in text and "kernel void" not in text,
                f"{name}: expected a function body")
        key = entry["shader"]
        require(key not in result, f"duplicate shader {key}")
        result[key] = (name, entry, hashlib.sha256(text.encode("utf-8")).hexdigest())
    return result


class Corpus:
    def __init__(self):
        self.layouts = {}
        self.applied = Counter()
        self.checking = Counter()
        self.verified = Counter()
        self.verified_sources = defaultdict(set)
        self.compared = Counter()
        self.grids = defaultdict(set)
        self.skipped = Counter()
        self.failed = Counter()
        self.rejections = 0
        self.passes = Counter()
        self.empty = Counter()
        self.unknown = Counter()
        self.indirect = 0
        self.empty_indirect = 0
        self.empty_cpu_ns = 0
        self.empty_cpu_samples = 0
        self.stamps = set()
        self.timed = Counter()
        self.calls = Counter()
        self.mixed_ns = 0
        self.frames = 0

    def verification(self, line, selected):
        if match := SKIPPED.match(line):
            self.skipped[match[1].decode()] += 1
            return
        match = CHECK.fullmatch(line.strip())
        require(match, "invalid shader check record")
        key = match[1].decode()
        size, outputs, different = map(int, match.groups()[1:4])
        if match[5] != b"1" or not size or not outputs or different:
            self.failed[key] += 1
        else:
            self.verified[key] += 1
            if match[6]:
                self.grids[key].add(match[6].decode())
            self.verified_sources[key].add(selected.get(key))
            self.compared[key] += size

    def record_pass(self, pipeline, fields):
        key = pipeline.get("cs")
        if not key:
            return
        if fields and fields.get("ts_ns") is not None:
            # Frame Graph exports nest the pipeline under its pass. Raw graph
            # files write separate pass and pipeline records. Count a pass once
            # even if the same frame appears in both inputs.
            stamp = tuple(str(fields.get(k)) for k in ("frame", "ts_ns", "command", "pass"))
            if stamp in self.stamps:
                return
            self.stamps.add(stamp)
        self.passes[key] += 1
        indirect = int(pipeline.get("indirect", 0)) != 0
        self.indirect += int(indirect)
        if any(fields.get(k, "completed") != "completed" for k in ("status", "command_status")):
            self.unknown[key] += 1
            return
        if indirect:
            grid = [fields.get("metal_groups_" + axis) for axis in "xyz"]
        else:
            grid = [pipeline.get("arg" + axis) for axis in "012"]
        if None in grid:
            self.unknown[key] += 1
        elif not all(map(int, grid)):
            self.empty[key] += 1
            self.empty_indirect += int(indirect)
            if fields.get("cpu_ns") is not None:
                self.empty_cpu_ns += int(fields["cpu_ns"])
                self.empty_cpu_samples += 1

    def capture(self, paths, route):
        samples = defaultdict(list)
        intervals = {}
        first = None
        for path in paths:
            selected = {}
            observed = {}
            last_pass = {}
            with path.open("rb") as stream:
                for line in stream:
                    if line.startswith(INTERFACE):
                        entry = json.loads(line[len(INTERFACE):])
                        check_interface(entry)
                        key = entry["shader"]
                        require(observed.setdefault(key[:16], key) == key, f"ambiguous shader ID {key[:16]}")
                        require(self.layouts.setdefault(key, entry) == entry, f"conflicting layout for {key}")
                    elif line.startswith(b"shader pack:"):
                        if match := SELECTED.match(line):
                            counts = self.applied if match[1] == b"applied" else self.checking
                            key = match[2].decode()
                            counts[key] += 1
                            if match[1] == b"checking":
                                selected[key] = (observed.get(key), match[3].decode() if match[3] else None)
                        elif line.startswith(b"shader pack: loaded="):
                            selected.clear()
                        else:
                            self.rejections += 1
                            print(line.decode(errors="replace").strip(), file=sys.stderr)
                    elif line.startswith(b"shader check:"):
                        self.verification(line, selected)
                    elif line.startswith(b"compute stage:"):
                        if match := TRACE.match(line):
                            samples[tuple(map(int, match.groups()[:3]))].append(match[4].decode())
                    elif line.startswith(b"{"):
                        if b'"cs"' in line and b'"pipeline"' in line:
                            row = json.loads(line)
                            if row.get("event") == "pipeline":
                                fields = last_pass if last_pass.get("pass") == row.get("pass") else {}
                                self.record_pass(row, fields)
                            elif isinstance(row.get("pipeline"), dict):
                                self.record_pass(row["pipeline"], row.get("fields") or {})
                        elif b'"event":"pass"' in line or b'"event": "pass"' in line:
                            last_pass = json.loads(line)
                        elif b'"gpu_compute"' in line:
                            row = json.loads(line)
                            if row.get("stage") == "gpu_compute" and "start_ns" in row:
                                key = row["frame"], row["command"], row["amount"]
                                intervals[key] = row["ts_ns"] - row["start_ns"]
                        elif b'"route_start"' in line:
                            first = json.loads(line)["frame"]
        frames = set()
        for key, ns in intervals.items():
            if route and (first is None or key[0] <= first):
                continue
            ids = samples.get(key)
            if not ids or ns < 0:
                continue
            frames.add(key[0])
            self.calls.update(ids)
            if len(set(ids)) == 1:
                self.timed[ids[0]] += ns
            else:
                self.mixed_ns += ns
        self.frames += len(frames)

    def display(self, pack, limit, require_verified):
        print(f"{len(self.layouts)} interfaces, {len(self.passes)} graph IDs, {self.frames} timed frames")
        if self.passes:
            print(f"{sum(self.passes.values()):,} compute passes, {sum(self.empty.values()):,} empty, "
                  f"{sum(self.unknown.values()):,} unknown. "
                  f"{self.empty_indirect:,}/{self.indirect:,} indirect grids confirmed empty.")
        if self.empty_cpu_samples:
            print(f"{self.empty_cpu_ns / 1e6:.3f} ms total CPU time recorded across "
                  f"{self.empty_cpu_samples:,} empty passes.")
        mismatch = bool(self.failed or self.rejections)
        if self.checking or self.verified or self.skipped or self.failed:
            print(f"Verification: {sum(self.verified.values())} passed, {sum(self.failed.values())} failed, "
                  f"{sum(self.skipped.values())} skipped, {sum(self.compared.values()):,} bytes matched")
            for key in sorted(set(self.failed) | set(self.skipped)):
                print(f"{key}  failed={self.failed[key]}  skipped={self.skipped[key]}")
        for full, (name, expected, digest) in pack.items():
            seen = self.layouts.get(full)
            status = "unobserved" if seen is None else "match" if seen == expected else "MISMATCH"
            mismatch |= status == "MISMATCH"
            key = full[:16]
            bodies = self.verified_sources[key]
            if not bodies or all(not pair or None in pair for pair in bodies):
                source = "unverified"
            else:
                source = "match" if bodies == {(full, digest)} else "MISMATCH"
            if require_verified and (seen is None or source != "match" or self.skipped[key]):
                mismatch = True
            print(f"{name} {key}  layout={status}  source={source}  applied={self.applied[key]}  "
                  f"graph_passes={self.passes[key]}  checking={self.checking[key]}  passed={self.verified[key]}  "
                  f"grids={len(self.grids[key])}")
        keys = set(self.calls) | set(self.passes) | {k[:16] for k in self.layouts}
        if keys and limit:
            print("compute ID         graph passes   empty   unknown   traced calls   single-ID GPU ms/frame")
            for key in sorted(keys, key=lambda k: (-self.timed[k], -self.passes[k], k))[:limit]:
                ms = f"{self.timed[key] / 1e6 / self.frames:.4f}" if key in self.timed else "—"
                print(f"{key}   {self.passes[key]:12}   {self.empty[key]:5}   {self.unknown[key]:7}   "
                      f"{self.calls[key]:12}   {ms:>22}")
        if self.frames:
            print(f"Mixed-ID GPU intervals held separately: {self.mixed_ns / 1e6 / self.frames:.4f} ms/frame")
        return int(mismatch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="run folders, JSONL captures or console logs")
    parser.add_argument("--pack", type=Path, help="folder containing pack.json")
    parser.add_argument("--require-verified", action="store_true",
                        help="fail unless every pack entry has a matching interface and a live comparison, with no skips")
    parser.add_argument("--route", action="store_true", help="time only frames after route_start")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--entry", help="print a new manifest entry for a unique observed compute ID")
    args = parser.parse_args()
    try:
        require(args.inputs or args.pack, "provide a capture or --pack")
        require(not args.require_verified or (args.pack and args.inputs and not args.entry),
                "--require-verified needs --pack and captures without --entry")
        require(args.limit >= 0, "use a non-negative --limit")
        pack = check_pack(args.pack) if args.pack else {}
        corpus = Corpus()
        runs = defaultdict(set)
        for path in args.inputs:
            path = path.resolve()
            files = [p for p in path.iterdir() if p.suffix in (".jsonl", ".log") and p.is_file()] if path.is_dir() else [path]
            require(files, f"{path}: no JSONL captures or logs")
            for file in files:
                runs[file.parent].add(file)
        for run in runs.values():
            corpus.capture(sorted(run), args.route)
        if args.entry:
            key = args.entry.lower()
            require(re.fullmatch(r"[a-f0-9]{16}([a-f0-9]{48})?", key), "use a 16- or 64-digit ID")
            rows = [v for k, v in corpus.layouts.items() if k.startswith(key)]
            require(len(rows) == 1, "need one matching interface from MARTINI_SHADER_INTERFACES=1")
            print(json.dumps(dict(rows[0], source=key[:16] + ".metal"), indent=2))
            return 0
        return corpus.display(pack, args.limit, args.require_verified)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
