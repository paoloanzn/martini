"""Bounded free-roam runs on disposable saves. Set MARTINI_CYCLES=N to repeat
native/stock AB then BA and one sampling pass N times (0 until interrupted).
"""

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


def estimate(row):
    # Never substitute timings between grid sizes or routes, or use legacy encoder times.
    n = int(row['timings'])
    return int(row['gpu_ns']) / n * int(row['batches']) if n >= 5 and 'batches' in row else 0


def hot(rows, limit=None):
    timed = not rows or 'batches' in rows[0]
    if not timed:
        print('Legacy encoder timings include waits. Ranking dispatch counts only.')
    print('  est_ms    mean_us    peak_us  samples dispatches  shader            groups        route')
    ranked = sorted(rows, key=lambda x: (estimate(x), int(x['dispatches'])), reverse=True)
    for row in ranked[:limit]:
        n = int(row['timings']) if timed else 0
        ms = f'{estimate(row) / 1e6:.2f}' if n >= 5 else '-'
        mean = f"{int(row['gpu_ns']) / n / 1e3:.2f}" if n else '-'
        peak = f"{int(row['peak_ns']) / 1e3:.2f}" if n else '-'
        print(f"{ms:>8} {mean:>10} {peak:>10} {n:>8} {row['dispatches']:>10}  "
              f"{row['shader'][:16]:16}  {row['groups']:12}  {row['route']}")


def snapshot(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def decisions(path, stock=False):
    # These are routing decisions (including startup), not timed GPU work.
    # A graphics draw can execute several stages, even when it emits no pixels.
    if not path.is_file():
        raise SystemExit(f'Missing aggressive-mode decisions: {path}')
    rows = snapshot(path)
    if not rows or (stock and any(row['route'] == 'martini' for row in rows)):
        raise SystemExit(f'Empty or inconsistent decision snapshot: {path}')
    print('Stage records including startup (GPU-owned counts may be zero work):')
    for stage in sorted({r['stage'] for r in rows}):
        observed = [r for r in rows if r['stage'] == stage]
        total = sum(int(r['count']) for r in observed)
        owned = sum(int(r['count']) for r in observed if r['route'] == 'martini')
        rejections = {}
        for row in observed:
            if row['route'] == 'winmac':
                why = row['reason']
                rejections[why] = rejections.get(why, 0) + int(row['count'])
        top = sorted(rejections, key=rejections.get, reverse=True)[:3]
        print(f'  {stage}: {owned}/{total} native. ' + ', '.join(f'{why}={rejections[why]}' for why in top))


def coverage(path, stock, sampled):
    rows = snapshot(path)
    native = [r for r in rows if r['route'] == 'martini']
    if stock and native:
        raise SystemExit(f'Unexpected Martini route in stock profile {path}')

    def shaders(group):
        return {r['shader'] for r in group} - {'dxil'}

    def calls(group):
        return sum(int(r['dispatches']) for r in group)

    total = calls(rows)
    if not total:
        raise SystemExit(f'No measured compute dispatches in {path}')
    ids = shaders(rows)
    fallback = shaders(r for r in rows if r['route'] != 'martini')
    print(f'Measured compute snapshot: {len(shaders(native))}/{len(ids)} shader IDs ever native, '
          f'{len(ids - fallback)} exclusively native, {calls(native)}/{total} native dispatches')
    if not sampled:
        return
    timed = [r for r in rows if estimate(r)]
    if not timed:
        raise SystemExit(f'No batches with at least five GPU timings in {path}')
    gpu = sum(map(estimate, timed))
    owned = sum(map(estimate, native))
    samples = sum(int(r['timings']) for r in timed)
    batches = sum(int(r['batches']) for r in timed)
    print(f'Estimate coverage (>=5 timings per shader/route/grid): {len(shaders(timed))}/{len(ids)} shader IDs, '
          f'{calls(timed)}/{total} dispatches, {samples} samples representing {batches} batches')
    print(f'Partial GPU estimate: {owned/1e6:.2f}/{gpu/1e6:.2f} ms native '
          f'({owned/gpu:.2%} of estimated batch time, not frame time). Top fallbacks:')
    hot([r for r in timed if r['route'] != 'martini'], limit=5)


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
    fps = 1000 / statistics.mean(delta)
    fraction = f'{native / calls:.2%}' if calls else 'n/a'
    print(f'{len(delta)} displayed intervals, {fps:.2f} real FPS, '
          f'p50/p95/p99 {statistics.median(delta):.2f}/{p95:.2f}/{p99:.2f} ms, '
          f'worst {max(delta):.2f} ms, {sum(ms > 40 for ms in delta)} over 40 ms')
    print(f'Completed GPU work {gpu / 1e6 / len(delta):.2f} ms/displayed interval, '
          f'{errors} GPU errors, {len(measured) - len(timestamps)} undisplayed, '
          f'{native}/{calls} native compute dispatches ({fraction}), output {measured[-1]["output"]}')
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
    return errors, fps


def run(game, seconds, timeout, settings=None):
    source = Path.home() / 'Library/Application Support/Martini/profiles/freeroam'
    if not (source / '7952987A/saves').is_dir() or not any((source / '7952987A/saves').iterdir()):
        raise SystemExit('Missing free-roam saves')
    folder = Path(tempfile.mkdtemp(dir='.build', prefix='gpo-')).resolve()
    print(folder, flush=True)
    save = folder / 'data'
    shutil.copytree(source, save)
    profile = folder / 'profile.tsv'
    frames = folder / 'profile.tsv.frames.tsv'
    env = dict(os.environ if settings is None else settings,
               WINMAC_DATA_DIR='Z:' + str(save).replace('/', '\\'),
               WINMAC_KEYS='menu:Enter', WINMAC_FRAME_RATE='30', WINMAC_LOG='info')
    env.setdefault('MARTINI_WARMUP', '120')
    with (folder / 'game.log').open('wb') as log:
        switches = ('WINMAC_METAL4_CMD', 'WINMAC_METAL_SERIAL_COMPUTE', 'WINMAC_MTL4_TBDR_PIPE',
                    'WINMAC_NATIVE_ATOMICS', 'WINMAC_METAL_SCOPED_BARRIERS', 'WINMAC_METAL_BARRIER_FILTER',
                    'WINMAC_UPLOAD_ASSIST', 'WINMAC_METAL_BARRIER_AFTER_PIPES', 'WINMAC_PACKET_WINDOW',
                    'MARTINI_AGGRESSIVE', 'MARTINI_NATIVE', 'MARTINI_TIMELINE', 'MARTINI_CPU', 'MARTINI_FRAME_ONLY',
                    'WINMAC_UPSCALER', 'RAYS', 'MARTINI_WARMUP', 'MARTINI_SHADER', 'MARTINI_SAMPLE_EVERY')
        log.write(('Benchmark overrides: ' + ' '.join(f'{k}={env[k]}' for k in switches if k in env) + '\n').encode())
        log.flush()
        # A comparison cycle builds once; edits between runs must not rebuild just one arm.
        make = ['make', '-o', 'live-build'] if settings is not None else ['make']
        process = subprocess.Popen([*make, 'live-profile', f'GAME={game}', f'PROFILE={profile}'],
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
                        if int(row['errors']):
                            raise SystemExit(f'GPU error; capture stopped; see {folder / "game.log"}')
                        if env.get('MARTINI_NATIVE') == '0' and int(row['native']):
                            raise SystemExit(f'Unexpected native dispatch in stock run {folder.name}')
                        rows.append(row)
                        stamp = int(row['presented_ns'])
                        if row['measured'] == '1' and stamp > 0:
                            start = start or stamp
                            last = max(last, stamp)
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
    errors, fps = summarize(rows, frames)
    if errors:
        raise SystemExit('GPU errors invalidate this run')
    if env.get('MARTINI_AGGRESSIVE') == '1':
        decisions(folder / 'profile.tsv.decisions.tsv', stock=env.get('MARTINI_NATIVE') == '0')
    return profile, fps


def gpo(game, seconds, timeout, cycles):
    base = os.environ.copy()
    for key in ('MARTINI_CYCLES', 'MARTINI_SHADER', 'MARTINI_SAMPLE_EVERY', 'MARTINI_CPU',
                'MARTINI_TIMELINE', 'MARTINI_FRAME_ONLY'):
        base.pop(key, None)
    base.setdefault('WINMAC_METAL4_CMD', '1')
    binaries = (Path('.build/live-target/arm64ec-pc-windows-msvc/release/winmac.exe'),
                Path('.build/live-winmac/target/metal-arm64/aarch64-unix/winmac_metal.so'))

    def revision():
        return tuple(path.stat().st_mtime_ns for path in binaries)

    cycle = 0
    while not cycles or cycle < cycles:
        cycle += 1
        targets = ['live-build']
        if base.get('MARTINI_AGGRESSIVE') == '1':
            targets.append('.build/native-scan')
        subprocess.run(['make', '-j3', *targets], check=True, env=base)
        built = revision()
        fps = {'1': [], '0': []}
        for pair, native in (('AB', '1'), ('AB', '0'), ('BA', '0'), ('BA', '1'), ('sample', '1')):
            if shutil.disk_usage('.build').free < 5 * 1024**3:
                raise SystemExit('Stopping benchmark: less than 5 GiB free in .build')
            env = dict(base, MARTINI_NATIVE=native)
            sampled = pair == 'sample'
            if sampled:
                env.update(WINMAC_METAL4_CMD='1', MARTINI_SAMPLE_EVERY='128')
            print(f'Cycle {cycle} {pair} MARTINI_NATIVE={native}:', end=' ', flush=True)
            profile, rate = run(game, seconds, timeout, env)
            if revision() != built:
                raise SystemExit('Game binaries changed during the cycle; comparison invalid')
            coverage(profile, stock=native == '0', sampled=sampled)
            if sampled and env.get('MARTINI_AGGRESSIVE') == '1':
                subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('blockers.py')), str(profile)],
                               check=True, env=base)
            if not sampled:
                fps[native].append(rate)
        a, b = statistics.mean(fps['1']), statistics.mean(fps['0'])
        print(f'Cycle {cycle} AB/BA mean FPS: native enabled {a:.2f}, stock {b:.2f} '
              f'({a/b-1:+.2%}). Visual parity not tested.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game', type=Path, nargs='?')
    parser.add_argument('--decisions', type=Path, help='Summarize aggressive-mode decision counts')
    parser.add_argument('--hot', type=Path, help='Rank dispatches in a profile TSV')
    parser.add_argument('--report', type=Path, help='Read a saved .frames.tsv instead of launching')
    parser.add_argument('--seconds', type=int, default=45)
    parser.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args()
    if args.decisions:
        decisions(args.decisions)
        raise SystemExit(0)
    if args.hot:
        try:
            hot(snapshot(args.hot))
            sys.stdout.flush()
        except BrokenPipeError:
            sys.stdout = None
        raise SystemExit(0)
    if args.report:
        with args.report.open() as stream:
            errors, _ = summarize(csv.DictReader(stream, delimiter='\t'), args.report)
            raise SystemExit(bool(errors))
    if not args.game or not args.game.is_file() or not 1 <= args.seconds < args.timeout:
        parser.error('Expected an existing game and 1 <= seconds < timeout')
    cycles = os.getenv('MARTINI_CYCLES')
    if cycles is not None and not cycles.isdecimal():
        parser.error('MARTINI_CYCLES must be a nonnegative integer')
    Path('.build').mkdir(exist_ok=True)
    with Path('.build/benchmark.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A free-roam benchmark is already running')
        if cycles is None:
            run(args.game.resolve(), args.seconds, args.timeout)
        else:
            try:
                gpo(args.game.resolve(), args.seconds, args.timeout, int(cycles))
            except KeyboardInterrupt:
                raise SystemExit(130)
