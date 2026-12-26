"""Join actual stage decisions with a complete offline walk of the encountered containers."""

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess


def records(path):
    with path.open() as stream:
        yield from csv.DictReader(stream, delimiter='\t')


def write(path, fields, rows):
    with path.open('w', newline='') as stream:
        out = csv.writer(stream, delimiter='\t', lineterminator='\n')
        out.writerow(fields.split())
        out.writerows(rows)


def known(shader):
    return re.fullmatch('[a-f0-9]{64}', shader) is not None


@dataclass
class Work:
    native: int = 0
    rejected: int = 0
    reasons: Counter = field(default_factory=Counter)
    measured: int = 0
    # Estimates are accumulated separately by run, route and launch geometry.
    timed: int = 0
    sparse: int = 0
    ns: float = 0
    sparse_ns: float = 0

    def timing(self, row):
        calls, n = int(row['dispatches']), int(row['timings'])
        self.measured += calls
        if n:
            ns = int(row['gpu_ns']) * int(row['batches']) / n
            if n >= 5:
                self.timed += calls
                self.ns += ns
            else:
                self.sparse += calls
                self.sparse_ns += ns


def collect(profiles):
    work = defaultdict(Work)
    for path in dict.fromkeys(p.resolve() for p in profiles):
        for row in records(Path(str(path) + '.decisions.tsv')):
            item = work[row['stage'], row['shader']]
            count = int(row['count'])
            if row['route'] == 'martini':
                item.native += count
            elif row['route'] == 'winmac':
                item.rejected += count
                item.reasons[row['reason']] += count
            else:
                raise ValueError(f'Unrecognized route {row["route"]} in {path}')
        for row in records(path):
            if row['route'] != 'martini':
                work['compute', row['shader']].timing(row)
    if not work:
        raise ValueError('No stage records captured')
    return work


def scan(ids, args, path):
    if args.audit:
        path = args.audit
    else:
        result = subprocess.run([args.scanner, args.containers, '--encountered'],
                                input=''.join(s + '\n' for s in sorted(ids)), text=True,
                                stdout=subprocess.PIPE, check=True, env=dict(os.environ, MARTINI_AUDIT='1'))
        path.write_text(result.stdout)
    audit = {row['container']: row for row in records(path)}
    missing = ids - audit.keys()
    if missing:
        raise ValueError(f'Audit missing {len(missing)} IDs, including {min(missing)}')
    return audit


def labels(item, static):
    # The general path can have gaps even when an existing specialization succeeds.
    # Preserve them in the inventory but never charge them to a specialized kernel.
    counts = {}
    for pair in static.get('static_counts', '').split():
        key, value = pair.rsplit('=', 1)
        if key.startswith('audit.') and int(value):
            counts[key] = int(value)

    def features(prefix):
        return {key.removeprefix(prefix) for key in counts if key.startswith(prefix)}

    gaps, ops, needs = (features('audit.' + token + '.') for token in ('gap', 'op', 'need'))
    route = static.get('route', 'unattributed')
    first = static.get('first_blocker', '')
    problems = set()
    if route in {'invalid', 'error', 'missing', 'unattributed', 'other-stage'}:
        problems.add('identity:' + (first or route))
    if route.endswith('fallback'):
        problems.update('compiler:' + gap for gap in gaps)
        if not problems:
            problems.add('compiler:' + (first or 'unresolved'))
    else:
        ops = set()
    for combination in item.reasons:
        for reason in combination.split('+'):
            if reason == 'baseline':
                continue
            if reason.startswith(('front:', 'lower:')):
                if not route.endswith('fallback'):
                    problems.add('live-compiler:' + reason)
            elif reason:
                problems.add('runtime:' + reason)
    if item.rejected and not problems:
        problems.add('runtime:unspecified')
    if 'audit.info.root-dependent' in counts:
        needs.add('root-dependent')
    return problems, gaps, ops, needs


def milliseconds(ns, timed):
    return f'{ns / 1e6:.4f}' if timed else ''


def rank(path, grouped, work, sole, limit):
    # Attribute affected work once per stage/ID within each row. Blocker rows
    # overlap; neither the work nor the potential reductions are additive.
    table = []
    for name, members in grouped.items():
        items = [work[k] for k in members]
        total = lambda attr: sum(getattr(item, attr) for item in items)
        table.append((name, len({k for k in members if known(k[1])}), len(members & sole),
                      total('rejected'), total('measured'), total('timed'),
                      milliseconds(total('ns'), total('timed')), total('sparse'),
                      milliseconds(total('sparse_ns'), total('sparse')),
                      ','.join(sorted({k[0] for k in members}))))
    def order(column):
        return sorted(table, key=lambda row: (-float(row[column] or -1), -row[3], row[0]))
    ranks = [{row[0]: i for i, row in enumerate(order(column), 1) if row[column] not in ('', 0)}
             for column in (6, 3, 2)]
    write(path, 'blocker stage_ids sole_known_gap_ids rejected_stage_records measured_compute_calls '
          'timed_calls estimated_ms sparse_calls sparse_ms stages gpu_rank frequency_rank sole_gap_rank',
          (row + tuple(r.get(row[0], '') for r in ranks) for row in order(6)))
    if limit:
        for column, title in ((6, 'affected GPU ms'), (3, 'rejected stage records'), (2, 'sole known gap IDs')):
            top = [f'{row[0]}={row[column]}' for row in order(column) if row[column] not in ('', 0)]
            print(f'Top {title}: ' + (', '.join(top[:limit]) or 'unmeasured'))


def analyze(args):
    work = collect(args.profiles)
    ids = {shader for stage, shader in work if known(shader)}
    folder = args.output or args.profiles[0].parent / 'blockers'
    folder.mkdir(parents=True, exist_ok=True)
    audit = scan(ids, args, folder / 'audit.tsv')
    inventory = []
    families, opcodes = defaultdict(set), defaultdict(set)
    sole = set()
    for key, item in sorted(work.items()):
        stage, shader = key
        static = audit.get(shader, {})
        problems, gaps, ops, needs = labels(item, static)
        if item.rejected:
            if len(problems) == 1 and known(shader) and not next(iter(problems)).startswith('identity:'):
                sole.add(key)
            for name in problems:
                families[name].add(key)
            for name in ops:
                opcodes[name].add(key)
        inventory.append((stage, shader, static.get('route', 'unattributed'), static.get('first_blocker', ''),
                          item.native, item.rejected, item.measured, item.timed, milliseconds(item.ns, item.timed),
                          item.sparse, milliseconds(item.sparse_ns, item.sparse),
                          ';'.join(f'{r}={n}' for r, n in sorted(item.reasons.items())),
                          *(';'.join(sorted(group)) for group in (problems, gaps, ops, needs))))
    write(folder / 'shaders.tsv', 'stage shader offline_route first_blocker native_records rejected_records '
          'measured_fallback_calls timed_calls estimated_ms sparse_calls sparse_ms observed_reasons '
          'known_blockers general_gaps unsupported_ops requirements', inventory)
    total = sum(x.measured for x in work.values())
    timed = sum(x.timed for x in work.values())
    sparse = sum(x.sparse for x in work.values())
    print(f'{len(ids)} unique original IDs, {sum(not known(k[1]) for k in work)} unattributed stage buckets. '
          f'Inventory: {folder}')
    print(f'Fallback compute calls: {timed}/{total} with >=5 samples per row, {sparse} with 1–4, '
          f'{total - timed - sparse} unmeasured. Graphics time unavailable.')
    print('GPU estimates cover affected shaders, not additive frame costs. Stage counts include startup.')
    rank(folder / 'blockers.tsv', families, work, sole, args.limit)
    rank(folder / 'opcodes.tsv', opcodes, work, set(), 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles', type=Path, nargs='+', help='Aggressive native profile TSV(s)')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--scanner', type=Path, default=Path('.build/native-scan'))
    parser.add_argument('--containers', type=Path, default=Path.home() / 'Library/Caches/Martini/shader-containers')
    parser.add_argument('--audit', type=Path, help='Reuse an existing --encountered audit from this compiler')
    parser.add_argument('--limit', type=int, default=5)
    analyze(parser.parse_args())
