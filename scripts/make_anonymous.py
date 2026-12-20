"""
Anonymised build of the paper for double-blind review (IJF).

Copies paper/ (main.tex, refs.bib, elsarticle-harv.bst, figures/) to paper_anon/ and,
in main.tex:
  - sets \\submissiontrue and \\anonymoustrue, which drop the [AUTHOR] notes on
    the title page;
  - deletes every block between "% BEGIN IDENTIFYING" and "% END IDENTIFYING" (the
    author block, and the competing-interest, funding and CRediT sections, which go
    on the separate title page), so names filled in there never reach the copy;
  - replaces every link to the code repository with [AUTHOR: anonymised link];
  - sets the PDF metadata (author, creator, producer, subject, keywords) to empty
    through hyperref.
Then checks that no author name, user name or repository link is left in any
copied text file or figure, and writes paper_anon.zip (for Overleaf).

  .venv/bin/python scripts/make_anonymous.py [--out paper_anon]

The check list (NAMES) holds the identifying strings; extend it if needed. (A bare
surname is not used: a cited author, Kasun Bandara, shares one.) Search the
compiled PDF's text as well (e.g. pdftotext paper_anon/main.pdf - | grep -i udara):
this script checks the sources only.
"""
import argparse
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'paper'
REPO = re.compile(r'\\url\{https://github\.com/UdaraN98/[^}]*\}')
NAMES = ('UdaraN98', 'Udara', 'Nilupul', 'udaranilupul', 'msc_research_code', 'Moratuwa')
MIRROR = r'\authornote{anonymised link}'
PDFMETA = ('\\hypersetup{pdfauthor={},pdfcreator={},pdfproducer={},'
           'pdfsubject={},pdfkeywords={}}\n')


IDENT = re.compile(r'^% BEGIN IDENTIFYING.*?^% END IDENTIFYING[^\n]*\n', re.S | re.M)


def anonymise(tex: str) -> str:
    for flag in ('submission', 'anonymous'):
        tex, n = re.subn(r'\\newif\\if' + flag + r'(\s*)\\' + flag + '(?:true|false)',
                         lambda m: '\\newif\\if' + flag + m.group(1) + '\\' + flag + 'true', tex)
        if n != 1:
            raise SystemExit(f'flag {flag} not found')
    tex, n = IDENT.subn('', tex)
    if n < 2:
        raise SystemExit(f'expected the author and declaration blocks, found {n} IDENTIFYING blocks')
    tex, n = REPO.subn(lambda _: MIRROR, tex)
    if n == 0:
        raise SystemExit('no repository link found: check the pattern')
    tex = tex.replace('\\begin{document}', PDFMETA + '\\begin{document}', 1)
    return tex


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', default=str(ROOT / 'paper_anon'))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / 'main.tex').write_text(anonymise((SRC / 'main.tex').read_text()))
    for f in ('refs.bib', 'elsarticle-harv.bst'):
        shutil.copy2(SRC / f, out / f)
    shutil.copytree(SRC / 'figures', out / 'figures')
    left = [(f.name, n) for f in out.rglob('*') if f.suffix in ('.tex', '.bib', '.bst')
            for n in NAMES if n.lower() in f.read_text().lower()]
    for f in (out / 'figures').glob('*.pdf'):
        raw = f.read_bytes()
        left += [(f.name, n) for n in NAMES if n.encode() in raw]
    if left:
        raise SystemExit(f'identifying strings left: {left}')
    z = out.with_suffix('.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out.rglob('*')):
            if f.is_file():
                zf.write(f, f.relative_to(out))
    print(f'wrote {out}/ and {z}; no identifying strings found in the sources')


if __name__ == '__main__':
    main()
