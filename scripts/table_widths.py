"""
Estimate the natural width of every tabular in a LaTeX file, without a TeX
installation, from Computer Modern font metrics (matplotlib's cmr10 / cmb10).
An approximation (within a few per cent): it strips most macros, measures each
cell, takes the widest per column and adds 2 * \\tabcolsep per column.
Multicolumn cells are ignored. Flags tables wider than the text width.

  .venv/bin/python scripts/table_widths.py paper/main.tex --textwidth-cm 16
  .venv/bin/python scripts/table_widths.py thesis/chapters/ch05_stride_aliasing.tex --textwidth-cm 16 --class-pt 12
"""
import argparse
import re
from pathlib import Path

from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
import matplotlib

FONTDIR = Path(matplotlib.get_data_path()) / 'fonts/ttf'
FONTS = {k: FT2Font(str(FONTDIR / f)) for k, f in
         (('rm', 'cmr10.ttf'), ('bf', 'cmb10.ttf'), ('mi', 'cmmi10.ttf'), ('sy', 'cmsy10.ttf'))}
SIZES_BY_CLASS = {   # LaTeX standard classes: \tiny ... \normalsize at 10, 11 and 12 pt
    10: {'tiny': 5, 'scriptsize': 7, 'footnotesize': 8, 'small': 9, 'normalsize': 10},
    11: {'tiny': 6, 'scriptsize': 8, 'footnotesize': 9, 'small': 10, 'normalsize': 10.95},
    12: {'tiny': 6, 'scriptsize': 8, 'footnotesize': 10, 'small': 10.95, 'normalsize': 12},
}
SIZES = dict(SIZES_BY_CLASS[11])
PT_PER_CM = 28.4528


def width(text: str, size: float, font='rm') -> float:
    f = FONTS[font]
    f.set_size(size, 72.27)
    f.set_text(text, 0.0)
    w, _ = f.get_width_height()
    return w / 64.0


def clean(cell: str):
    """Return [(text, font)] pieces of a cell, macros stripped."""
    s = cell
    s = re.sub(r'\\(?:multirow)\{[^}]*\}\{[^}]*\}\{', '{', s)
    s = re.sub(r'\\(?:cite[pt]?|ref|label)\{[^}]*\}', '[00]', s)
    s = s.replace('\\%', '%').replace('\\_', '_').replace('\\&', '&').replace('--', '0')   # an en dash is as wide as a digit
    s = s.replace('~', ' ').replace('\\,', ' ').replace('\\;', ' ').replace('\\quad', '    ')
    s = re.sub(r'\\(?:times|pm|to|le|ge|approx|cdot)\b', '+', s)          # same width as the operator
    s = re.sub(r'\{=\}', '=', s)
    pieces = []
    for m in re.finditer(r'\\textbf\{([^}]*)\}|\\mathbf\{([^}]*)\}|([^\\]+|\\[a-zA-Z]+\*?)', s):
        if m.group(1) is not None or m.group(2) is not None:
            pieces.append(((m.group(1) or m.group(2)), 'bf'))
        else:
            t = m.group(3)
            if t.startswith('\\'):
                continue
            pieces.append((t, 'rm'))
    out = []
    for t, f in pieces:
        t = t.replace('\n', ' ').replace('$', '').replace('{', '').replace('}', '').replace('^', '').replace('_', '')
        out.append((t, f))
    return out


def tables(src: str):
    for m in re.finditer(r'\\begin\{(table\*?|sidewaystable)\}(.*?)\\end\{\1\}', src, re.S):
        body = m.group(2)
        lab = re.search(r'\\label\{([^}]*)\}', body)
        size = 'normalsize'
        for k in SIZES:
            if re.search(r'\\' + k + r'\b', body.split('\\begin{tabular')[0]):
                size = k
        sep = re.search(r'\\setlength\{\\tabcolsep\}\{([\d.]+)pt\}', body)
        tab = re.search(r'\\begin\{tabular\*?\}(?:\{[^}]*\})?\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{tabular\*?\}', body, re.S)
        if not tab:
            continue
        yield (lab.group(1) if lab else '?', size, float(sep.group(1)) if sep else 6.0,
               tab.group(1), tab.group(2), src[:m.start()].count('\n') + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tex')
    ap.add_argument('--textwidth-cm', type=float, required=True)
    ap.add_argument('--class-pt', type=int, default=11, choices=(10, 11, 12),
                    help='font size option of the document class')
    a = ap.parse_args()
    SIZES.clear()
    SIZES.update(SIZES_BY_CLASS[a.class_pt])
    tw = a.textwidth_cm * PT_PER_CM
    src = Path(a.tex).read_text()
    src = re.sub(r'(?<!\\)%.*', '', src)
    bad = 0
    for lab, size, sep, spec, body, line in tables(src):
        pt = SIZES[size]
        spec = re.sub(r'[@>]\{[^}]*\}', '', spec)
        kinds = re.findall(r'p\{([\d.]+)(cm|pt|in)\}|([lcrXS])', spec)
        ncol = len(kinds)
        fixed = [float(k[0]) * {'cm': PT_PER_CM, 'pt': 1, 'in': 72.27}[k[1]] if k[0] else None
                 for k in kinds]
        cols = [0.0] * ncol
        for row in re.split(r'\\\\', body):
            row = re.sub(r'\\(?:toprule|midrule|bottomrule|hline)|\\cmidrule(?:\([^)]*\))?\{[^}]*\}', '', row)
            if '\\multicolumn' in row and row.count('&') == 0:
                continue
            for j, cell in enumerate(row.split('&')[:ncol]):
                if '\\multicolumn' in cell:
                    continue
                w = sum(width(t, pt, f) for t, f in clean(cell.strip()))
                cols[j] = max(cols[j], w)
        cols = [f if f is not None else c for f, c in zip(fixed, cols)]
        total = sum(cols) + 2 * sep * ncol
        flag = 'OVER' if total > tw else 'ok'
        bad += flag == 'OVER'
        print(f'{flag:4s} line {line:5d} {lab:28s} {size:12s} {total / PT_PER_CM:5.1f} cm of {a.textwidth_cm} cm')
    print(f'{bad} table(s) estimated wider than the text')


if __name__ == '__main__':
    main()
