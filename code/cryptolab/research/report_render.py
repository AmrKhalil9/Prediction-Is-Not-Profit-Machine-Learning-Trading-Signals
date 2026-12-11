"""Render saved F1 results without reading trades, refitting models, or accessing a network."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cryptolab.research.report_figs import write_figures
from cryptolab.research.report_tables import write_macros, write_tables


def render_report(results_path: Path, out: Path) -> None:
    """All numbers in macros, T1–T7 and F1–F5 come from this one JSON artifact."""
    results = json.loads(results_path.read_text())
    # JSON keys are stored sorted as text (h24, h480, h6, h96); present holds in numeric order.
    results['horizons'] = dict(sorted(results.get('horizons', {}).items(), key=lambda kv: int(kv[0].lstrip('h'))))
    out.mkdir(parents=True, exist_ok=True)
    write_macros(results, out / 'macros.tex')
    write_tables(results, out / 'tables')
    write_figures(results, out / 'figs')
    notes = ['# F1 generated report', '', 'All tables, figures and macros derive from results.json.',
             'Tables require LaTeX packages booktabs and longtable.',
             'Percent-valued macros use percent units without an embedded percent sign.',
             'Undefined values render as --, never as zero.', '', '## Limitations', '']
    notes.extend('- ' + text for text in results.get('limitations', []))
    parity = results.get('provenance', {}).get('reference_definition_parity', {})
    if parity.get('status') != 'ok':
        notes.append('- Reference-definition parity: ' + parity.get('reason', 'not verified'))
    notes.append('- SHAP status: ' + results.get('shap', {}).get('status', 'unavailable'))
    (out / 'README.md').write_text('\n'.join(notes) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    render_report(args.results, args.out or args.results.parent)


if __name__ == '__main__':
    main()
