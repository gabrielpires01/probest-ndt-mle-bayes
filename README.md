# Projeto COE241/COS868 (2026.2): M-Lab NDT

Estatística descritiva, Máxima Verossimilhança, inferência Bayesiana conjugada e
testes de razão de verossimilhança sobre medições de desempenho de rede (M-Lab NDT).

## Reproduzir

```bash
./run_all.sh            # cria .venv, roda todas as etapas (~15 s)
cd relatorio && make    # compila o relatório (tectonic)
```

## Estrutura

| Caminho | Conteúdo |
| --- | --- |
| `data/raw/ndt_tests_corrigido.csv` | CSV original da disciplina (7.087 testes, ago/2025) |
| `src/load.py` | Limpeza: sentinelas negativos -> ausente, perda % -> fração, unidades Mbps/ms |
| `src/eda.py` | Estatísticas descritivas por cliente e por servidor |
| `src/fig_eda.py` | Histogramas, boxplots, scatter RTT x throughput |
| `src/mle.py` | MLE (Gamma, Normal, Binomial) + diagnósticos (histograma+densidade, QQ) |
| `src/bayes.py` | Normal-Normal, Beta-Binomial, Gamma-Gamma; preditiva vs teste; sensibilidade a 4 priors (incl. Bayes empírico entre clientes) |
| `src/lrt.py` | LRT Gamma (throughput) e Normal (RTT); IC 95% da diferença; equivalência (TOST) e poder; LRT com k livre; sensibilidade a k e sigma^2 |
| `src/numeros.py` | Calcula todo número citado no relatório e gera `relatorio/numeros.tex` (macros `\val{chave}`) |
| `outputs/` | Tabelas (CSV) e figuras (PNG/PDF) geradas |
| `relatorio/` | Fonte LaTeX do relatório (2 colunas); nenhum número é digitado à mão |

Versões fixadas em `requirements.txt` (Python 3.14).
