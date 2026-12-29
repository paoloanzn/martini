#!/bin/sh
set -eu

: "${MARTINI_BUILD:?Set MARTINI_BUILD to the build directory}"
# Match the stream pipeline format and the cache used by replay_route.sh.
export MARTINI_CONSOLE_PIPELINES="${MARTINI_CONSOLE_PIPELINES:-0}"
if [ -z "${MARTINI_CACHE+x}${MARTINI_CACHE_DIR+x}" ]; then
    cache="$(/usr/bin/getconf DARWIN_USER_CACHE_DIR)org.martini/martini-aot"
    if [ -f "$cache/martini-pipelines-v1" ]; then
        export MARTINI_CACHE="$cache"
    fi
fi

if [ "${1:-}" = --pipelines-only ]; then
    shift
    exec python3 - "$@" <<'PYTHON'
import argparse, ctypes, fcntl, os, shutil, subprocess, tempfile
from pathlib import Path

parser = argparse.ArgumentParser(prog='./run_game.sh --pipelines-only', allow_abbrev=False)
discovery = parser.add_mutually_exclusive_group()
discovery.add_argument('--discover', action='store_true', help='collect with the guest before compiling')
discovery.add_argument('--skip-discovery', action='store_true', help='use the saved plan (default)')
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--update-cache', action='store_true', help='save new entries (default)')
mode.add_argument('--keep-cache', action='store_true', help='discard all Martini cache changes')
parser.add_argument('--rebuild-cache', action='store_true', help='ignore cached binaries; combine with --keep-cache for a disposable cold run')
parser.add_argument('--window', action='store_true', help='show the native Metal preparation window')
parser.add_argument('--telemetry', choices=['off'], default='off')
args = parser.parse_args()
program = Path(os.environ['MARTINI_BUILD']).resolve() / 'martini'
env = dict(os.environ, MARTINI_AOT='1')
env.pop('MARTINI_FRAME_GRAPH', None)
cache = Path(env.get('MARTINI_CACHE', env.get('MARTINI_CACHE_DIR', Path.home() / 'Library/Caches')))
plan = cache / 'martini-pipelines-v1'
if not cache.is_dir() or cache.is_symlink() or plan.is_symlink() or (cache / 'containers').is_symlink():
    parser.error('expected an existing cache directory and an unlinked plan')
if not args.discover and not (plan.is_file() and plan.stat().st_size):
    parser.error(f'no saved plan in {cache}; use --discover')
if args.discover:
    for key in ('MARTINI_EXE', 'MARTINI_UNIT', 'MARTINI_DLLS', 'MARTINI_TITLE_DATA'):
        if not env.get(key):
            parser.error(f'set {key} for discovery')

# APFS clones isolate writes without duplicating multi-gigabyte archives.
clonefile = ctypes.CDLL(None).clonefile
def copy_input(source, target):
    if clonefile(os.fsencode(source), os.fsencode(target), 0):
        shutil.copy2(source, target)

def collect(tmp):
    # The guest can write saves during collection. Use a disposable profile.
    source = Path(env['MARTINI_TITLE_DATA'])
    if not source.is_dir() or any(p.is_symlink() for p in source.rglob('*')):
        parser.error('discovery requires a title data directory without symlinks')
    title = shutil.copytree(source, tmp / 'title', copy_function=copy_input)
    seconds = env.get('MARTINI_COLLECTION_SECONDS', '240')
    keys = env.get('MARTINI_KEYS', '42:Enter:0.25')
    result = subprocess.run([program, 'guest', env['MARTINI_EXE'], env['MARTINI_UNIT'],
        env['MARTINI_DLLS'], '--title-data', title, '--window', '--collect-seconds', seconds],
        env=dict(env, MARTINI_KEYS=keys, MARTINI_TITLE_ASYNC='0'), stdout=subprocess.PIPE)
    if result.returncode or b'Martini collection complete' not in result.stdout.splitlines():
        raise SystemExit('Discovery interrupted or incomplete; compilation skipped')

# Only rebuilds that publish files need to stage on the same volume.
publish = args.rebuild_cache and not args.keep_cache
with tempfile.TemporaryDirectory(prefix='martini-prepare-', dir=cache.parent if publish else None) as folder:
    tmp = Path(folder)
    if args.keep_cache or args.rebuild_cache:
        work = tmp / 'cache'
        work.mkdir()
        env['MARTINI_CACHE'] = str(work)
        if plan.exists():
            lock = plan.open('rb')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit('Pipeline plan in use; close Martini first')
        inputs = (plan.name, 'containers', 'first-binds.txt', 'linked-pairs')
        outputs = ('martini-msl-', 'martini-air-', 'martini-gpu-')
        for path in cache.iterdir():
            if path.name not in inputs and (args.rebuild_cache or not path.name.startswith(outputs)):
                continue
            if path.is_symlink() or (path.is_dir() and any(p.is_symlink() for p in path.rglob('*'))):
                parser.error(f'linked cache input: {path}')
            if path.is_dir():
                shutil.copytree(path, work / path.name, copy_function=copy_input)
            else:
                copy_input(path, work / path.name)
    if args.discover:
        collect(tmp)
    print('Martini: compiling pipelines only; cache:', env.get('MARTINI_CACHE', cache), flush=True)
    if args.rebuild_cache and args.keep_cache:
        print('Cold run: using shader inputs only. Rebuilt entries will be discarded.', flush=True)
    command = [program, 'pipelines']
    if args.window:
        command.append('--window')
    status = subprocess.run(command, env=env).returncode
    if status:
        raise SystemExit(status)
    if publish:
        # Publish dependencies before the plan, preserving other targets and settings.
        for path in work.iterdir():
            if path.is_file() and path.name.startswith(outputs):
                path.replace(cache / path.name)
        if args.discover:
            (cache / 'containers').mkdir(exist_ok=True)
            for path in (work / 'containers').iterdir():
                path.replace(cache / 'containers' / path.name)
            (work / plan.name).replace(plan)
PYTHON
fi

: "${MARTINI_EXE:?Set MARTINI_EXE to the game executable}"
: "${MARTINI_UNIT:?Set MARTINI_UNIT to the translated executable}"
: "${MARTINI_DLLS:?Set MARTINI_DLLS to the translated DLL directory}"
: "${MARTINI_TITLE_DATA:?Set MARTINI_TITLE_DATA to a writable copy of the title data}"

exec "$MARTINI_BUILD/martini" guest "$MARTINI_EXE" "$MARTINI_UNIT" "$MARTINI_DLLS" \
    --title-data "$MARTINI_TITLE_DATA" --window "$@"
