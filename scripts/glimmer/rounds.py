"""Summarize BEL_GLIMMER_TRACE=1 server stderr without reading prompt text."""

import argparse
from collections import defaultdict


def summarize(lines, skip=0):
    groups = defaultdict(list)
    requests = 0
    for line in lines:
        if line.startswith('glimmer: mode='):
            requests += 1
        if requests < skip or not line.startswith('glimmer_round: '):
            continue
        row = dict(field.split('=', 1) for field in line.split()[1:])
        phase = row['phase']
        groups['all'].append(row)
        groups[phase].append(row)
        groups[f"{row['drafter']}/{row['rows']}"].append(row)
        if phase in ('final', 'commentary'):
            groups['natural_language'].append(row)
        if phase in ('code', 'tool_code'):
            groups['source'].append(row)
        if phase in ('tool', 'tool_code'):
            groups['tool_arguments'].append(row)
        if phase in ('final', 'code'):
            groups['final_content'].append(row)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=argparse.FileType('r', errors='replace'))
    parser.add_argument('--skip', type=int, default=0, help='ignore this many warmup requests')
    args = parser.parse_args()
    print('group             rounds tokens commit  accept  prop_ms verify_ms    tok/s')
    for phase, rows in sorted(summarize(args.log, args.skip).items()):
        def total(field):
            return sum(float(row[field]) for row in rows)

        n = len(rows)
        emitted = int(total('committed'))
        acceptance = total('accepted') / total('width') if total('width') else float('nan')
        print(f'{phase:18} {n:5} {emitted:6} {emitted / n:6.2f} {acceptance:7.1%} '
              f'{total("proposal_ms") / n:8.2f} {total("verify_ms") / n:9.2f} {1000 * emitted / total("total_ms"):8.2f}')


if __name__ == '__main__':
    main()
