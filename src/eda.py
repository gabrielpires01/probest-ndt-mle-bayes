"""Passo 4: estatísticas descritivas por cliente e por servidor (Seção 3.1).

Quantis (decisão D5):
  * RTT e perda: o desempenho ruim está na cauda SUPERIOR -> p50, p90, p95, p99.
  * Throughput: o desempenho ruim está na cauda INFERIOR -> p01, p05, p10, p50.
Variância e desvio padrão amostrais (ddof=1) -- são estatísticas descritivas,
não o MLE (que usa 1/n e aparece na Seção 3.2).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import LABELS, ROOT, VARS, load_clean  # noqa: E402

TAB = ROOT / "outputs" / "tables"

QUANTS = {
    "dl_mbps": [0.01, 0.05, 0.10, 0.50],
    "ul_mbps": [0.01, 0.05, 0.10, 0.50],
    "rtt_dl_ms": [0.50, 0.90, 0.95, 0.99],
    "rtt_ul_ms": [0.50, 0.90, 0.95, 0.99],
    "loss": [0.50, 0.90, 0.95, 0.99],
}


def describe(x: pd.Series, qs, zeros=False) -> pd.Series:
    x = x.dropna()
    s = {
        "n": len(x), "média": x.mean(), "mediana": x.median(),
        "variância": x.var(ddof=1), "desvio padrão": x.std(ddof=1),
        "CV": x.std(ddof=1) / x.mean(),
    }
    for q in qs:
        s[f"p{round(q * 100):02d}"] = x.quantile(q)
    if zeros:
        s["% zeros"] = 100 * (x == 0).mean()
    return pd.Series(s)


def table(df, var, by):
    z = var == "loss"
    t = df.groupby(by, observed=True)[var].apply(lambda s: describe(s, QUANTS[var], z)).unstack()
    t.loc["TODOS"] = describe(df[var], QUANTS[var], z)
    t["n"] = t["n"].astype(int)
    return t


def main():
    df = load_clean()
    TAB.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    for var in VARS:
        for by in ("client", "server"):
            t = table(df, var, by)
            t.to_csv(TAB / f"desc_{var}_by_{by}.csv", float_format="%.6g")
            fmt = "{:.4f}".format if var == "loss" else "{:.2f}".format
            print(f"\n=== {LABELS[var]} por {by} ===")
            print(t.to_string(float_format=fmt))


if __name__ == "__main__":
    main()
