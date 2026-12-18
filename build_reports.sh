#!/bin/bash
set -e
cd "$(dirname "$0")"
mkdir -p .build
for name in omp_report mpi_report omp_mpi_report cuda_report cuda_mpi_report; do
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=.build "$name.tex" > ".build/$name.build.log"
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=.build "$name.tex" >> ".build/$name.build.log"
    cp ".build/$name.pdf" "$name.pdf"
done
