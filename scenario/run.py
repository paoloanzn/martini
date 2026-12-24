#!/usr/bin/env python3
"""Plays scenes in the title without anyone at the controls, then reports what they cost.

    scenario/run.py shootout --game /path/to/title.exe --runs 4 --compare
    scenario/run.py --report FOLDER [--baseline OTHER_FOLDER]

One launch plays every scene. The title gets a throwaway copy of the saves, neutral input and
its own output folder, which is never inside a repository: it holds pictures of the title.
"""
import argparse
import csv
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINMAC = ROOT / "vendor/WinMac"
PLUGIN = ROOT / ".build/win/director.asi"
SUPPORT = Path.home() / "Library/Application Support/Martini/Saves"
CACHES = Path.home() / "Library/Caches/Martini"

# scenario/control.h
CONTROL = struct.Struct("<QQIIIIIIQ")
MAGIC = 0x314E4353544D5253
BOOT, SETUP, SETTLE, MEASURE, SHOT, CLEANUP, DONE, ABORTED = range(8)
STAGES = "boot setup settle measure shot cleanup done aborted".split()

SKIPPED_FRAMES = 5  # Work of the frames before a measurement still finishes in its first ones.
SCENE_DRAWS_APART = 0.05


def stop(message):
    sys.exit(f"run.py: {message}")


# --- Launching -------------------------------------------------------------------------------


def windows(path):
    return "Z:" + str(path).replace("/", "\\")


def title_running():
    pattern = r"[/]winmac\.exe|[g]ame_scarlett_master\.exe"
    return subprocess.run(["pgrep", "-if", pattern], stdout=subprocess.DEVNULL).returncode == 0


def scene_files(names):
    if not names:
        return sorted((ROOT / "scenario/scenes").glob("*.scene"))
    files = [Path(n) if n.endswith(".scene") else ROOT / f"scenario/scenes/{n}.scene" for n in names]
    for file in files:
        if not file.is_file():
            stop(f"no scene {file}")
    return files


def new_folder(asked):
    folder = Path(asked or CACHES.parent / "MartiniScenes" / time.strftime("%Y%m%d-%H%M%S")).resolve()
    if any((parent / ".git").exists() for parent in [folder, *folder.parents]):
        stop(f"{folder} is inside a repository; pictures of the title do not belong there")
    folder.mkdir(parents=True, mode=0o700)  # An existing session is never written over.
    return folder


def built():
    """The bridge and the host of the title, where this Makefile builds them."""
    made = subprocess.run(["make", "-s", "-C", str(ROOT), "--no-print-directory", "scene-paths"],
                          capture_output=True, text=True)
    paths = made.stdout.split()
    if made.returncode or len(paths) != 2:
        stop(f"make scene-paths failed: {made.stderr.strip()}")
    return ROOT / paths[0], ROOT / paths[1]


def environment(folder, bridge, host):
    """Defaults first, then the caller's own switches, then what a session cannot do without."""
    target = WINMAC / "target"
    defaults = {
        "MARTINI_JIT": "1",
        "MARTINI_TILEGRAPH": "adaptive",
        "WINMAC_SET": "16gb" if os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") <= 17 << 30 else "",
        "WINMAC_METALFX_FG": "0",  # Rendered frames only.
        "WINEPREFIX": str(target / "wineprefix-arm64-play"),
        "WINMAC_CACHE_DIR": str(CACHES),
    }
    needed = {
        "MARTINI_SCENE_DIR": str(folder),
        "WINMAC_MODS_DIR": windows(folder / "plugin"),
        "WINMAC_DATA_DIR": windows(folder / "saves"),
        "WINMAC_KEYS": "menu:Enter",
        "WINMAC_HOST_KEYS": "0",
        "WINMAC_HOST_PADS": "0",
        "WINMAC_GPU": "metal",
        "WINMAC_WINE_ARM64": "1",
        "WINE": str(target / "wine-arm64/bin/wine"),
        "BRIDGE_DIR": os.path.relpath(bridge, target),
        "WINMAC_METAL_DLL": windows(bridge / "aarch64-windows/winmac_metal.dll"),
        "WINMAC_METAL_DYLIB": str(bridge / "arm64-unix/winmac_metal.dylib"),
        "CARGO_TARGET_DIR": str(host),
        "_WINMAC_WIN_BUILT": "1",
        "WINMAC_NATIVE_PREBUILD": "0",
    }
    return {**{k: v for k, v in defaults.items() if v}, **os.environ, **needed}


def prepare(options, files):
    header = f"runs {options.runs}\ncompare {int(options.compare)}\nstreams {options.streams}\n"
    folder = new_folder(options.out)
    (folder / "session.txt").write_text(header + "\n".join(f.read_text() for f in files))
    (folder / "plugin").mkdir()
    shutil.copy(PLUGIN, folder / "plugin")
    # Copy-on-write, so it is quick and takes no room. The real saves are only read.
    subprocess.run(["cp", "-cR", str(options.saves), str(folder / "saves")], check=True)
    commit = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
                            capture_output=True, text=True).stdout.strip()
    (folder / "build.txt").write_text(commit + "\n")
    return folder


def read_control(folder):
    try:
        data = (folder / "control").read_bytes()
    except OSError:
        return None
    if len(data) != CONTROL.size:
        return None
    fields = CONTROL.unpack(data)
    check = 14695981039346656037
    words = [fields[0], fields[1]] + [fields[i] << 32 | fields[i + 1] for i in (2, 4, 6)]
    for word in words:
        check = (check ^ word) * 1099511628211 % 2**64
    if fields[0] != MAGIC or check != fields[8]:
        return None
    return dict(zip(("sequence", "scene", "run", "arm", "stage", "streams", "failed"), fields[1:8]))


def supervise(process, folder, names, limit):
    """Follows the control file. Returns why the session ended early, or an empty string."""
    seen, changed = None, time.monotonic()
    while True:
        control = read_control(folder)
        if control and control != seen:
            seen, changed = control, time.monotonic()
            scene = names[min(control["scene"], len(names) - 1)]
            print(f"  {time.strftime('%T')} {scene} run {control['run']} arm {control['arm']}: "
                  f"{STAGES[control['stage']]}{' (failed)' if control['failed'] else ''}", flush=True)
        ended = process.poll() is not None
        if seen and seen["stage"] in (DONE, ABORTED) and (ended or time.monotonic() - changed > 20):
            return "" if seen["stage"] == DONE else "the title never reached a playable world"
        if ended:
            return f"the title ended by itself (exit status {process.returncode})"
        if time.monotonic() - changed > (420 if not seen or seen["stage"] == BOOT else limit):
            return "nothing happened for too long"
        time.sleep(0.5)


def launch(options):
    files = scene_files(options.scenes)
    game = Path(options.game or os.environ.get("MARTINI_GAME", ""))
    if not game.is_file():
        stop("name the title's executable with --game or MARTINI_GAME")
    bridge, host = built()
    missing = [p for p in (PLUGIN, bridge / "aarch64-unix/winmac_metal.so",
                           host / "arm64ec-pc-windows-msvc/release/winmac.exe") if not p.exists()]
    if missing:
        stop(f"not built: {missing[0]} (make scenes)")
    if title_running():
        stop("the title is already running")
    folder = prepare(options, files)
    env = environment(folder, bridge, host)
    names = [f.stem for f in files]
    print(f"session {folder}\n  log {folder / 'title.log'}", flush=True)
    with open(folder / "title.log", "wb") as log:
        process = subprocess.Popen(
            ["caffeinate", "-di", str(WINMAC / "tools/macos/repro-native.sh"), str(game)],
            env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        why = "stopped by hand"
        try:
            why = supervise(process, folder, names, 400)
        except KeyboardInterrupt:
            pass
        finally:
            # Only this prefix, and nothing else ran in it when we started.
            subprocess.run([str(Path(env["WINE"]).with_name("wineserver")), "-k"], env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                process.wait(15)
            except subprocess.TimeoutExpired:
                process.kill()
    for line in read_lines(folder / "director.log"):
        print(f"  director: {line}")
    if why:
        print(f"  ended early: {why}")
    return folder, not why


# --- Reporting -------------------------------------------------------------------------------


def read_lines(path):
    return path.read_text(errors="replace").splitlines() if path.exists() else []


def scene_names(folder):
    return [line.split()[1] for line in read_lines(folder / "session.txt") if line.startswith("scene ")]


def percentile(values, share):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def measurements(folder):
    """One summary for each (scene, run) that was measured."""
    groups = defaultdict(list)
    frames = folder / "frames.csv"
    if not frames.exists():
        stop(f"no frames in {folder}")
    with open(frames, newline="") as file:
        for row in csv.DictReader(file):
            if None not in row.values() and int(row["stage"]) == MEASURE:
                groups[int(row["scene"]), int(row["run"])].append({k: int(v) for k, v in row.items()})
    result = {}
    for key, rows in sorted(groups.items()):
        times = [(b["ns"] - a["ns"]) / 1e6 for a, b in zip(rows, rows[1:])][SKIPPED_FRAMES:]
        kept = rows[SKIPPED_FRAMES + 1:]
        if len(times) < 10:
            continue
        result[key] = {
            "arm": rows[0]["arm"],
            "failed": any(r["failed"] for r in rows),
            "frames": len(times),
            "mean": statistics.fmean(times),
            "median": statistics.median(times),
            "p99": percentile(times, 0.99),
            "gpu": statistics.fmean(r["gpu_ns"] / 1e6 for r in kept),
            "draws": statistics.fmean(r["draws"] for r in kept),
        }
    return result


def interval(changes):
    """A bootstrap 95 % interval of the mean. Seeded: the same data gives the same report."""
    dice = random.Random(1)
    means = sorted(statistics.fmean(dice.choices(changes, k=len(changes))) for _ in range(4000))
    return means[100], means[-101]


def verdict(label, changes):
    mean = statistics.fmean(changes)
    if len(changes) < 3:
        return f"{label} {mean:+.1f} % ({len(changes)} pairs: too few to tell)"
    low, high = interval(changes)
    clear = "faster" if high < 0 else "slower" if low > 0 else "no clear difference"
    return f"{label} {mean:+.1f} % (95 %: {low:+.1f} to {high:+.1f}, {clear})"


def compare(pairs):
    """Lines for (before, after) pairs of runs of one scene."""
    if not pairs:
        return ["- No pair of good runs to compare."]
    change = lambda key: [(b[key] / a[key] - 1) * 100 for a, b in pairs if a[key] > 0]
    lines = [f"- {verdict(label, change(key))}" for label, key in
             (("GPU time", "gpu"), ("Frame time", "mean")) if change(key)]
    draws = change("draws")
    if draws and abs(statistics.fmean(draws)) > SCENE_DRAWS_APART * 100:
        lines.append(f"- Careful: the sides drew {statistics.fmean(draws):+.0f} % apart, "
                     "so they did not show the same thing.")
    return lines


def arm_pairs(runs):
    """ABBA order: runs 2k and 2k+1 hold one of each side."""
    pairs = []
    for run in range(0, max(runs, default=0) + 1, 2):
        both = {runs[r]["arm"]: runs[r] for r in (run, run + 1) if r in runs and not runs[r]["failed"]}
        if len(both) == 2:
            pairs.append((both[0], both[1]))
    return pairs


def baseline_pairs(old, new):
    good = lambda runs: [r for r in runs.values() if r["arm"] == 1 and not r["failed"]]
    return list(zip(good(old), good(new)))


def write_png(source, target):
    data = source.read_bytes()
    width, height = struct.unpack_from("<II", data)
    pixels = bytearray(data[8:])
    pixels[0::4], pixels[2::4] = pixels[2::4], pixels[0::4]  # BGRA to RGBA.
    rows = b"".join(b"\0" + pixels[y * width * 4:(y + 1) * width * 4] for y in range(height))
    chunk = lambda kind, body: (struct.pack(">I", len(body)) + kind + body
                                + struct.pack(">I", zlib.crc32(kind + body)))
    target.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
                       + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def pictures(folder):
    for source in folder.glob("picture-*.bgra"):
        if not source.with_suffix(".png").exists():
            write_png(source, source.with_suffix(".png"))


def scene_report(index, name, runs, old, folder):
    lines = [f"## {name}", "",
             "| run | side | frames | fps | median ms | p99 ms | GPU ms | draws | picture |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for run, r in runs.items():
        picture = folder / f"picture-{index}-{run}.png"
        link = f"[see]({picture.name})" if picture.exists() else ""
        lines.append(f"| {run}{' FAILED' if r['failed'] else ''} | {'on' if r['arm'] else 'off'} | {r['frames']} "
                     f"| {1000 / r['mean']:.1f} | {r['median']:.2f} | {r['p99']:.2f} | {r['gpu']:.2f} "
                     f"| {r['draws']:.0f} | {link} |")
    if len({r["arm"] for r in runs.values()}) == 2:
        lines += ["", "On against off. Off turns off the pass compiler and the tile graph; every other "
                  "`MARTINI_` switch is the same on both sides.", "", *compare(arm_pairs(runs))]
    if old is not None:
        lines += ["", "Against the baseline session:", "", *compare(baseline_pairs(old, runs))]
    return lines + [""]


def by_scene(folder):
    result = defaultdict(dict)
    for (scene, run), summary in measurements(folder).items():
        result[scene][run] = summary
    names = scene_names(folder)
    return {i: (names[i] if i < len(names) else str(i), runs) for i, runs in result.items()}


def report(folder, baseline):
    pictures(folder)
    old = {name: runs for name, runs in by_scene(baseline).values()} if baseline else {}
    lines = [f"# Scenes, {folder.name}", "", f"Build {' '.join(read_lines(folder / 'build.txt'))}.", ""]
    scenes = by_scene(folder)
    if not scenes:
        lines += ["Nothing was measured.", ""]
    for index, (name, runs) in scenes.items():
        lines += scene_report(index, name, runs, old.get(name, {}) if baseline else None, folder)
    streams = sorted(folder.glob("*.mmstream"))
    tool = ROOT / ".build/streams"
    if streams and tool.exists():
        done = subprocess.run([str(tool), *map(str, streams)], capture_output=True, text=True)
        lines += ["## Saved streams", "", "```", (done.stdout + done.stderr).strip(), "```", ""]
    text = "\n".join(lines)
    (folder / "report.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="*", help="names in scenario/scenes, or .scene files (default: all)")
    parser.add_argument("--game", help="the title's executable, from your own copy (or MARTINI_GAME)")
    parser.add_argument("--runs", type=int, default=3, help="measured runs of each scene and side (3)")
    parser.add_argument("--compare", action="store_true", help="also run without the pass compiler and tile graph, in ABBA order")
    parser.add_argument("--streams", type=int, default=0, help="frames of command streams to save after each run")
    parser.add_argument("--saves", type=Path, default=SUPPORT, help="saves to copy; never written")
    parser.add_argument("--out", help="new session folder, outside any repository")
    parser.add_argument("--baseline", type=Path, help="an earlier session folder to compare with")
    parser.add_argument("--report", type=Path, help="only report on this session folder")
    options = parser.parse_args()
    if options.report:
        report(options.report.resolve(), options.baseline)
        return
    folder, good = launch(options)
    if (folder / "frames.csv").exists():
        report(folder, options.baseline)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
