"""Typeset figures and tables of the paper for the page, as vector SVGs.

The floats are taken from the paper's LaTeX sources by label and set with the
paper's fonts, macros and caption style, but on a measure chosen for the page:
shown as wide as the text column, their type then has about the size of the
running text. Each float becomes one SVG with 4 pt of margin around it.

    python tools/build_floats.py PAPER_DIR OUT_DIR

Needs pdflatex with the times, booktabs and caption packages, and pdftocairo.
"""
import pathlib
import re
import subprocess
import sys
import tempfile

paper, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2])

# Width of the text block in PostScript points (the paper's is 396). The page
# column is 960 px wide, so one point becomes 1.9 px and the paper's 10 pt type
# comes out at 19 px, which matches the 16 px sans serif of the page in
# apparent size.
MEASURE = 504
MARGIN = 4

# (source file, label, kind, number in the paper, output name)
FLOATS = [
    ("main/introduction.tex", "fig:reader_pipeline", "figure", 2, "figure-pipeline.svg"),
    ("main/experiments_before_analysis.tex", "fig:agent500_accuracy_vs_k", "figure", 3, "figure-accuracy.svg"),
    ("main/experiments_before_analysis.tex", "tab:agent500_main", "table", 1, "table-agent500.svg"),
    ("main/experiments_before_analysis.tex", "tab:stress_tests", "table", 2, "table-transfer.svg"),
    ("main/experiments_after_analysis.tex", "tab:bench_a_main", "table", 3, "table-static.svg"),
]

PREAMBLE = r"""\documentclass{article}
\usepackage{times}
\usepackage{graphicx}
\usepackage{caption}
\captionsetup[table]{position=top}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage[paperwidth=%(paper_width)dbp, paperheight=4000bp, left=%(margin)dbp, top=%(margin)dbp,
            textwidth=%(measure)dbp, textheight=3900bp, headheight=0pt, headsep=0pt, footskip=0pt]{geometry}
\pdfmapfile{+utm.map}
\graphicspath{{%(paper)s/}}
\pagestyle{empty}
\parindent 0pt
\topskip 0pt
\frenchspacing
\makeatletter
%% Type sizes of the conference style.
\def\normalsize{\@setfontsize\normalsize\@xpt{11pt}}
\def\small{\@setfontsize\small\@ixpt{10pt}}
\def\footnotesize{\@setfontsize\footnotesize\@ixpt{10pt}}
\def\scriptsize{\@setfontsize\scriptsize\@viipt{8pt}}
\makeatother
\normalsize
%% Macros of the paper's tables.
\newcommand{\best}[1]{{\bfseries\boldmath #1}}
\newcommand{\second}[1]{\underline{#1}}
\newcommand{\meanstd}[2]{\mbox{#1\,{\normalfont\fontsize{7}{8}\selectfont\ensuremath{\pm}\,#2}}}
%% One float per page; the page is cut to the height of the float.
\newsavebox{\floatbox}
\newenvironment{webfloat}[2]{%%
  \begin{lrbox}{\floatbox}\begin{minipage}[t]{\textwidth}%%
  \captionsetup{type=#1}\setcounter{#1}{\numexpr#2-1\relax}}
 {\end{minipage}\end{lrbox}%%
  \pdfpageheight=\dimexpr\ht\floatbox+\dp\floatbox+%(double_margin)dbp\relax
  \noindent\usebox{\floatbox}\clearpage}
\begin{document}
"""


def float_source(path, label, kind):
    """The float environment that carries the label, as written in the paper."""
    text = (paper / path).read_text(encoding="utf-8")
    # Commented-out floats are not floats.
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("%"))
    blocks = re.findall(r"\\begin\{%s\}.*?\\end\{%s\}" % (kind, kind), text, flags=re.S)
    found = [block for block in blocks if r"\label{%s}" % label in block]
    if len(found) != 1:
        raise SystemExit(f"{path}: expected one {kind} labelled {label}, found {len(found)}")
    return found[0]


body = []
for path, label, kind, number, _ in FLOATS:
    source = float_source(path, label, kind)
    source = re.sub(r"\\begin\{%s\}(\[[^\]]*\])?" % kind, lambda m: r"\begin{webfloat}{%s}{%d}" % (kind, number), source, count=1)
    source = source.replace(r"\end{%s}" % kind, r"\end{webfloat}")
    body.append(source)

document = PREAMBLE % {"paper_width": MEASURE + 2 * MARGIN, "margin": MARGIN, "double_margin": 2 * MARGIN,
                       "measure": MEASURE, "paper": paper.as_posix()}
document += "\n\n".join(body) + "\n\\end{document}\n"

with tempfile.TemporaryDirectory() as work:
    work = pathlib.Path(work)
    (work / "floats.tex").write_text(document, encoding="utf-8")
    for _ in range(2):
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "floats.tex"],
                             cwd=work, capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(run.stdout[-3000:])
    log = (work / "floats.log").read_text(errors="replace")
    for problem in re.findall(r"^(?:Overfull|LaTeX Warning|LaTeX Font Warning).*$", log, flags=re.M):
        print("note:", problem)
    out.mkdir(parents=True, exist_ok=True)
    for page, (_, label, _, _, name) in enumerate(FLOATS, start=1):
        subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), "floats.pdf", str((out / name).resolve())],
                       cwd=work, check=True)
        head = (out / name).read_text(encoding="utf-8")[:400]
        size = re.search(r'width="([\d.]+)pt" height="([\d.]+)pt"', head)
        print(f"{name}: {label}, {size.group(1)} x {size.group(2)} pt")
