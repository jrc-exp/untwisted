# Unknotting number is not additive for infinitely many knots of unknotting number one

Manuscript, figures, and ancillary verification suite (December 2026).

| Item | Contents |
|---|---|
| `main.pdf`, `main.tex` | Compiled manuscript and LaTeX source (`counts.tex` and `sheets.tex` are read by `main.tex`) |
| `figs/` | Vector PDF figures and TikZ sources; `make_pdf.sh` rebuilds the PDF pictures from the `.tex` files |
| `anc/` | Ancillary files for arXiv: all diagram sequences (`moves_*.json`) and verification scripts |
| `check_figures.py` | Reads every drawn diagram back from the figure files and compares it with `anc/moves_*.json` |

## Building the paper

Run `pdflatex main.tex` three times. If a figure source is changed, run `sh figs/make_pdf.sh` first.

## Running the checks

| Command (in `anc/`) | Needs | Time |
|---|---|---|
| `python check_moves.py` | Python standard library only | 6 s |
| `python check_lattice.py` | Python standard library only | 4 s |
| `python check_family.py` | SnapPy | 10 s |
| `python check_signs.py` | SnapPy | 100 s (or pass family names, e.g. `A0 A1`) |
| `python check_adjacency.py` | SnapPy, `database_knotinfo` | 50 s |

Additional checks: `python check_figures.py` (in `paper/`, ~20 s) and `python check_knotinfo.py` (in `../certificates/`, ~20 s).
