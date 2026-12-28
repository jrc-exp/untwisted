#!/bin/sh
# compile every picture in this folder to a PDF file (run after anc/draw.py)
cd "$(dirname "$0")"
one(){ b="${1%.tex}"; printf '\\documentclass[11pt,border=0pt]{standalone}\n\\input{style.tex}\n\\begin{document}\\input{%s}\\end{document}\n' "$b.tex" > "w_$b.tex"
 pdflatex -interaction=nonstopmode -halt-on-error -jobname="$b" "w_$b.tex" > /dev/null || echo "failed: $b"; rm -f "w_$b.tex" "$b.aux" "$b.log"; }
n=0; for f in ${@:-all_*.tex flow_*.tex}; do one "$f" & n=$((n+1)); [ $((n % 8)) -eq 0 ] && wait; done; wait
