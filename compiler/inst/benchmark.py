"""Bounded free-roam runs. Use only a disposable copy, never the active save."""

import argparse
import csv
import fcntl
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time


def hot(path):
    with path.open() as stream:
        profile = csv.DictReader(stream, delimiter='\t')
        if 'batches' not in (profile.fieldnames or []):
            print('Legacy encoder timings include waits. Ranking dispatch counts only.')
            timed = False
        else:
            timed = True
        rows = list(profile)
    # Estimate only sampled grid sizes, never substitute timings between shapes or routes.
    def score(row):
        n = int(row['timings'])
        return int(row['gpu_ns']) / n * int(row['batches']) if timed and n >= 5 else 0

    print('  est_ms    mean_us    peak_us  samples dispatches  shader            groups        route')
    for row in sorted(rows, key=lambda x: (score(x), int(x['dispatches'])), reverse=True):
        n = int(row['timings']) if timed else 0
        estimate = f'{score(row) / 1e6:.2f}' if n >= 5 else '-'
        mean = f"{int(row['gpu_ns']) / n / 1e3:.2f}" if n else '-'
        peak = f"{int(row['peak_ns']) / 1e3:.2f}" if n else '-'
        print(f"{estimate:>8} {mean:>10} {peak:>10} {n:>8} {row['dispatches']:>10}  "
              f"{row['shader'][:16]:16}  {row['groups']:12}  {row['route']}")


def command_times(rows, first, last):
    # Partition the display window once. GPU intervals may overlap across queues;
    # a sum of completed command durations is not an occupancy measurement.
    events = [(first, 0, 0), (last, 0, 0)]
    def add(kind, a, b):
        a, b = max(first, a), min(last, b)
        if a < b:
            events.extend(((a, kind, 1), (b, kind, -1)))

    for row in rows:
        entry, commit, start, end = [int(row[k]) for k in ('entry_ns', 'commit_ns', 'start_ns', 'end_ns')]
        if not 0 <= entry <= commit or not 0 < start < end:
            raise ValueError('Malformed command timeline')
        add(0, start, end)
        # Present is paced separately. Its prepare timestamp precedes the
        # drawable wait, so don't treat it as pending game work.
        if row['kind'] in ('submit', 'mid'):
            add(1, commit, start)
            if entry:
                add(2, entry, commit)
    active = [0, 0, 0]
    times = [0, 0, 0, 0]
    previous = first
    for stamp, kind, delta in sorted(events):
        owner = next((i for i, count in enumerate(active) if count), 3)
        times[owner] += stamp - previous
        active[kind] += delta
        previous = stamp
    return times


def cpu_times(rows, first, last):
    # Include complete submissions only. Entry precedes acquisition of WinMac's
    # submit lock; don't mistake total elapsed time for on-core CPU cycles.
    totals = {}
    for row in rows:
        start, end = int(row['entry_ns']), int(row['commit_ns'])
        if start < first or end > last:
            continue
        ns = end - start
        if 'thread_ns' in row:
            totals['thread_ns'] = totals.get('thread_ns', 0) + int(row['thread_ns'])
        for key in ('direct', 'indirect', 'render', 'passes', 'barriers', 'copies', 'rays', 'other'):
            elapsed = int(row[key])
            if elapsed < 0 or elapsed > ns:
                raise ValueError('Malformed CPU command profile')
            totals[key] = totals.get(key, 0) + elapsed
            ns -= elapsed
        totals['residual'] = totals.get('residual', 0) + ns
    return totals


def summarize(rows, frames=None):
    ordered = sorted(rows, key=lambda row: int(row['frame']))
    measured = [row for row in ordered if row['measured'] == '1']
    timestamps = [int(row['presented_ns']) for row in measured if int(row['presented_ns']) > 0]
    if len(timestamps) < 2:
        raise ValueError('No measured presentation intervals')
    delta = [(b - a) / 1e6 for a, b in zip(timestamps, timestamps[1:])]
    if min(delta) <= 0:
        raise ValueError('Non-monotonic Metal presentation timestamps')
    ordered_ms = sorted(delta)
    p95 = ordered_ms[math.ceil(0.95 * len(delta)) - 1]
    p99 = ordered_ms[math.ceil(0.99 * len(delta)) - 1]
    displayed = [index for index, row in enumerate(measured) if int(row['presented_ns']) > 0]
    counters = [int(row['completed_gpu_ns']) for row in measured[displayed[0]:displayed[-1]+1]]
    gpu = counters[-1] - counters[0]
    if any(b < a for a, b in zip(counters, counters[1:])):
        print('Legacy GPU counter resets detected; GPU work is a lower bound.')
        gpu = sum(b - a if b >= a else b for a, b in zip(counters, counters[1:]))
    calls = sum(int(row['dispatches']) for row in measured)
    native = sum(int(row['native']) for row in measured)
    errors = max(int(row['errors']) for row in ordered)
    print(f'{len(delta)} displayed intervals, {1000 / statistics.mean(delta):.2f} real FPS, '
          f'p50/p95/p99 {statistics.median(delta):.2f}/{p95:.2f}/{p99:.2f} ms, '
          f'worst {max(delta):.2f} ms, {sum(ms > 40 for ms in delta)} over 40 ms')
    print(f'Completed GPU work {gpu / 1e6 / len(delta):.2f} ms/displayed interval, '
          f'{errors} GPU errors, {len(measured) - len(timestamps)} undisplayed, '
          f'{native}/{calls} native compute dispatches, output {measured[-1]["output"]}')
    if frames:
        commands = frames.with_suffix('').with_suffix('.commands.tsv')
        if commands.is_file():
            with commands.open() as stream:
                values = command_times(csv.DictReader(stream, delimiter='\t'), timestamps[0], timestamps[-1])
            if values[0]:
                gpu, pending, encoding, other = (ns / 1e6 / len(delta) for ns in values)
                print(f'Metal 4 timeline per interval: {gpu:.2f} ms GPU span union, '
                      f'{pending:.2f} ms gaps with commit pending, {encoding:.2f} ms in bridge, '
                      f'{other:.2f} ms without observed submission')
            else:
                print('No Metal 4 command intervals in measured window')
        cpu = frames.with_suffix('').with_suffix('.cpu.tsv')
        if cpu.is_file():
            with cpu.open() as stream:
                costs = cpu_times(csv.DictReader(stream, delimiter='\t'), timestamps[0], timestamps[-1])
            if costs:
                if 'thread_ns' in costs:
                    running = costs.pop('thread_ns') / 1e6 / len(delta)
                    print(f'Submission thread: {running:.2f} ms CPU in '
                          f'{sum(costs.values()) / 1e6 / len(delta):.2f} ms elapsed per interval')
                print('Metal 4 bridge elapsed ms/interval: ' + ' '.join(
                    f'{key}={costs[key]/1e6/len(delta):.2f}' for key in sorted(costs, key=costs.get, reverse=True)))
    return errors


def run(game, seconds, timeout):
    source = Path.home() / 'Library/Application Support/Martini/profiles/freeroam'
    if not (source / '7952987A/saves').is_dir() or not any((source / '7952987A/saves').iterdir()):
        raise SystemExit('Missing free-roam saves')
    folder = Path(tempfile.mkdtemp(dir='.build', prefix='gpo-')).resolve()
    print(folder, flush=True)
    save = folder / 'data'
    shutil.copytree(source, save)
    profile = folder / 'profile.tsv'
    frames = folder / 'profile.tsv.frames.tsv'
    env = dict(os.environ, WINMAC_DATA_DIR='Z:' + str(save).replace('/', '\\'),
               WINMAC_KEYS='menu:Enter', WINMAC_FRAME_RATE='30', WINMAC_LOG='info',
               MARTINI_WARMUP=os.getenv('MARTINI_WARMUP', '120'))
    with (folder / 'game.log').open('wb') as log:
        switches = ('WINMAC_METAL4_CMD', 'WINMAC_METAL_SERIAL_COMPUTE', 'WINMAC_MTL4_TBDR_PIPE',
                    'WINMAC_NATIVE_ATOMICS', 'WINMAC_METAL_SCOPED_BARRIERS', 'WINMAC_METAL_BARRIER_FILTER',
                    'WINMAC_UPLOAD_ASSIST', 'WINMAC_METAL_BARRIER_AFTER_PIPES', 'WINMAC_PACKET_WINDOW',
                    'MARTINI_TIMELINE', 'MARTINI_CPU', 'MARTINI_FRAME_ONLY',
                    'WINMAC_UPSCALER', 'RAYS', 'MARTINI_WARMUP', 'MARTINI_SHADER', 'MARTINI_SAMPLE_EVERY')
        log.write(('Benchmark overrides: ' + ' '.join(f'{k}={env[k]}' for k in switches if k in env) + '\n').encode())
        log.flush()
        process = subprocess.Popen(['make', 'live-profile', f'GAME={game}', f'PROFILE={profile}'],
                                   env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + timeout
        stream = None
        rows = []
        start = None
        last = 0
        failure = 'Timed out before the measurement window completed'
        try:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    failure = f'Game exited early ({process.returncode})'
                    break
                if stream is None and frames.exists() and frames.stat().st_size:
                    stream = frames.open()
                    reader = csv.DictReader(stream, delimiter='\t')
                if stream:
                    for row in reader:
                        rows.append(row)
                        stamp = int(row['presented_ns'])
                        if row['measured'] == '1' and stamp > 0:
                            start = start or stamp
                            last = max(last, stamp)
                if rows and int(rows[-1]['errors']):
                    failure = 'GPU error; capture stopped'
                    break
                if start and last - start >= seconds * 1_000_000_000:
                    failure = None
                    break
                time.sleep(0.25)
        finally:
            if stream:
                stream.close()
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
    if failure:
        raise SystemExit(f'{failure}; see {folder / "game.log"}')
    if summarize(rows, frames):
        raise SystemExit('GPU errors invalidate this run')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game', type=Path, nargs='?')
    parser.add_argument('--hot', type=Path, help='Rank dispatches in a profile TSV')
    parser.add_argument('--report', type=Path, help='Read a saved .frames.tsv instead of launching')
    parser.add_argument('--seconds', type=int, default=45)
    parser.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args()
    if args.hot:
        try:
            hot(args.hot)
            sys.stdout.flush()
        except BrokenPipeError:
            sys.stdout = None
        raise SystemExit(0)
    if args.report:
        with args.report.open() as stream:
            raise SystemExit(bool(summarize(csv.DictReader(stream, delimiter='\t'), args.report)))
    if not args.game or not args.game.is_file() or not 1 <= args.seconds < args.timeout:
        parser.error('Expected an existing game and 1 <= seconds < timeout')
    Path('.build').mkdir(exist_ok=True)
    with Path('.build/benchmark.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A free-roam benchmark is already running')
        run(args.game.resolve(), args.seconds, args.timeout)
