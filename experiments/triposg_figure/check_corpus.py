"""Triage of rigged figures by their automatic checks: python check_corpus.py [NAME ...]

Reads ``check.json`` (written by ``rig_figure.py``, see ``figure_check``) for each figure of the corpus and prints one line each: whether it passed, its errors and
warnings, and the measures in which it stands out from the others (``figure_check.outliers``).  The figures to look at are the ones with errors and the ones that
are outliers in several measures; the rest are not looked at.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import figure_check

CORPUS = Path(__file__).resolve().parent.parent / 'clothes_reduce' / 'corpus'


def main(names: list[str]) -> int:
    names = names or sorted(
        p.name for p in CORPUS.iterdir() if (p / 'work' / 'triposg' / 'check.json').exists()
    )
    reports = {
        name: json.loads((CORPUS / name / 'work' / 'triposg' / 'check.json').read_text()) for name in names
    }
    standing_out = figure_check.outliers(reports)
    count = dict.fromkeys(reports, 0)
    for entries in standing_out.values():
        for name, _, _ in entries:
            count[name] += 1
    print(f'{"figure":12s} {"ok":5s} {"errors":>6s} {"warns":>6s} {"outlier measures":>17s}  worst error')
    for name, report in sorted(reports.items(), key=lambda item: (item[1]['ok'], -count[item[0]])):
        errors = [f for f in report['flags'] if f['severity'] == 'error']
        worst = max(errors, key=lambda f: f['value']) if errors else None
        note = f'{worst["code"]} {worst["pose"]} {worst["value"]:.3g}' if worst else ''
        print(
            f'{name:12s} {report["ok"]!s:5s} {report["errors"]:6d} {report["warnings"]:6d} {count[name]:17d}  {note}'
        )
    print()
    for measure, entries in sorted(standing_out.items(), key=lambda item: -item[1][0][2])[:12]:
        print(
            f'{measure:34s}',
            ', '.join(f'{name} {value:.3g} ({score:g})' for name, value, score in entries[:4]),
        )
    return 0 if all(report['ok'] for report in reports.values()) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
