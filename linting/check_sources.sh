#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
build=${1:?usage: check_sources.sh /absolute/build/path [--style]}
clang-tidy --verify-config
find . \( -path ./.git -o -path ./frame_graph/.build -o -path ./launch/.build \) -prune -o -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.m' -o -name '*.mm' -o -name '*.c' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
python3 - "$build" "${2:-}" <<'PY'
import json, pathlib, shlex, subprocess, sys
build = pathlib.Path(sys.argv[1]).resolve()
for item in json.loads((build / 'compile_commands.json').read_text()):
    path = pathlib.Path(item['file'])
    if path.suffix in ('.m', '.mm') or path.name in ('summarize.cpp','native_sweep.cpp'):
        flags = iter(shlex.split(item['command'])[1:])
        args = ['-resource-dir', subprocess.check_output(['clang', '-print-resource-dir'], text=True).strip()]
        for flag in flags:
            if flag == '-o':
                next(flags)
            elif flag not in ('-c', str(path)):
                args.append(flag)
        subprocess.run([build / 'objc-method-complexity', path, *args], check=True)
    if sys.argv[2] != '--style':
        subprocess.run(['clang-tidy', '--quiet', '--config-file=.clang-tidy', '-p', build, path], check=True)
PY
