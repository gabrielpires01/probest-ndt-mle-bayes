#!/usr/bin/env bash
# Reproduz todo o projeto a partir do CSV bruto (data/raw/ndt_tests_corrigido.csv).
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
PY=.venv/bin/python
rm -f data/processed/ndt_clean.parquet
$PY src/load.py      > outputs/tables/load_log.txt   # passo 3: limpeza
$PY src/eda.py       > outputs/tables/eda_log.txt    # passo 4: descritivas
$PY src/fig_eda.py   > outputs/tables/fig_eda_log.txt # passo 6: gráficos
$PY src/mle.py       > outputs/tables/mle_log.txt    # passo 8: MLE
$PY src/bayes.py     > outputs/tables/bayes_log.txt  # passos 9-10: Bayes
$PY src/lrt.py       > outputs/tables/lrt_log.txt    # passo 11: LRT
$PY src/numeros.py   > outputs/tables/numeros_log.txt # números citados no relatório -> relatorio/numeros.tex
$PY src/tabelas_tex.py > outputs/tables/tabelas_log.txt # tabelas LaTeX do relatório
echo "OK: tabelas em outputs/tables, figuras em outputs/figures"
