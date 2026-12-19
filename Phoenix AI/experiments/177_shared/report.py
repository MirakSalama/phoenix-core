"""Offline scoring. Run python -B report.py [data-folder] after the batch exits."""
import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / '176_selective'
ARCHIVE = OLD / 'data-20261216-160414'
TAGS = ('163', 'direct', '176', '177')
spec = importlib.util.spec_from_file_location('score176', OLD / 'report.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
read, check = old.read, old.check


def pinned(path, digest):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == digest, f'{path.name} reference changed')
    return json.loads(raw)


def score(tag, rows, metrics, reference, control, archived):
    # Replay the same causal policy independently for each selective arm.
    mode = '176' if tag == '177' else tag
    try:
        result = old.score(mode, rows, metrics, reference, control, archived)
    except ValueError as err:
        raise ValueError(f'{tag} scoring failed: {err}') from err
    if tag == '163':
        return result
    if mode == '176':
        for row, prior in zip(rows, archived, strict=True):
            label = f"{tag} {row['case']} {row['turn']}"
            check(row['generated_ids'] == prior['generated_ids'] and row['sources'] == prior['sources']
                  and [p[:4] for p in row['passes']] == [p[:4] for p in prior['passes']],
                  label+' differs from archived 176 IDs, sources or pass trace')
    calls = [p for row in rows for p in row['passes']]
    check(all(p[4] > 0 for p in calls), tag+' nonpositive pass time')
    for width, stats in result['by_width'].items():
        times = [p[4] for p in calls if p[1]+1 == width and p[3]]
        stats.update(stream_total_ms=sum(times), stream_median_ms=median(times) if times else None)
    metrics['stream_call_ms'] = sum(p[4] for p in calls if p[3])
    return result


def speedup(test, base):
    return dict(stream_speedup=test['tps']/base['tps'], wall_speedup=base['seconds']/test['seconds'],
                seconds_saved=base['seconds']-test['seconds'], first_delta_s=test['first']-base['first'],
                peak_delta_mib=test['peak']-base['peak'])


def compare(folder):
    power = read(folder/'power.json')
    check(power['initial'] == power['restored'] and power['idle'] is True, 'Power or idle check failed')
    check(read(folder/'parity.json') == dict(conv=0, kv=0, choices=0), 'State parity failed')
    reference = pinned(old.old.REFERENCE, read(old.old.REPLAY/'result.json')['sha256']['original'])
    archived = pinned(ARCHIVE/'176.json', '45ec71d54853e55b6d80172aaa84392c1aba6334a0f611aba3bc54d5f66195a0')
    archive_metrics = pinned(ARCHIVE/'176-metrics.json',
                             '7ad380774d9b59138949b99d5858e1edf8ec156394fa83c9c26c83adcb51d526')
    prior = pinned(ARCHIVE/'widths.json', 'c5cda879cd617aab7bafc2687181876d8b458d790cdd1e7d8a0ff49707f5389b')
    widths = read(folder/'widths.json')
    check(widths.keys() == prior.keys() and all(len(v) == 8 and
          all(math.isfinite(t) and t > 0 for t in v) for v in widths.values()), 'Invalid block timings')
    rows = {tag: read(folder/f'{tag}.json') for tag in TAGS}
    report = {tag: score(tag, rows[tag], read(folder/f'{tag}-metrics.json'),
                         reference, rows['163'], archived) for tag in TAGS}
    archive = score('176', archived, archive_metrics, reference, rows['163'], archived)
    test = report['177']['metrics']
    blocks = {}
    for width in sorted(widths):
        before, after = median(prior[width]), median(widths[width])
        blocks[width] = dict(archive_median_ms=before, median_ms=after, speedup=before/after,
                             archive_total_ms=sum(prior[width]), total_ms=sum(widths[width]))
    report['comparison'] = dict(
        archive_176_exact=True, power=power, shared_load=['direct', '177'],
        vs={tag: speedup(test, report[tag]['metrics']) for tag in TAGS[:-1]},
        vs_archive_176=speedup(test, archive_metrics), archive_176_metrics=archive_metrics,
        archive_176_by_width=archive['by_width'], block_vs_archive_176=blocks,
        block_median_ms={k: v['median_ms'] for k, v in blocks.items()})
    return report


def main(folder):
    report = compare(folder)
    fields = ('load seconds first tokens stream_steps stream_s tps wall_tps core_pass complete '
              'processed weights current peak commit stream_calls total_calls guessed_calls '
              'proposed matched positions_per_call stream_call_mean_ms stream_call_p50_ms '
              'stream_call_p95_ms stream_call_ms total_call_ms').split()
    (folder/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    with (folder/'177-lfm3.csv').open('w', newline='', encoding='utf8') as out:
        writer = csv.writer(out)
        writer.writerow(['experiment', *fields])
        for tag in TAGS:
            m = report[tag]['metrics']
            writer.writerow([tag, *(round(m[k], 5) if k in m else '' for k in fields)])
            passes = f", {m['stream_calls']}/{m['total_calls']} stream/total passes" if tag != '163' else ''
            print(f"{tag} exact, stops and facts 6/6, {m['tps']:.3f} tok/s, {m['seconds']:.3f}s wall, "
                  f"{m['first']:.3f}s first, {m['peak']:.1f} MiB peak{passes}")
    comparison = report['comparison']
    for tag, c in comparison['vs'].items():
        print(f"177 vs {tag} {c['stream_speedup']:.3f}x stream, {c['wall_speedup']:.3f}x wall")
    for width, b in comparison['block_vs_archive_176'].items():
        print(f"Width {width} median {b['median_ms']:.2f} ms vs {b['archive_median_ms']:.2f} ms "
              f"archived 176, {b['speedup']:.3f}x")


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else max(p for p in HERE.glob('data-*') if p.is_dir()))
