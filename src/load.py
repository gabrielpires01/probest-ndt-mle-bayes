"""Carga e limpeza do dataset NDT (passo 3 do plano).

Regras (ver documento de planejamento, D2-D4):
  * Valor negativo = sentinela de ausência (-1 nas colunas em bps/percentual/RTT upload,
    -0.001 no RTT de download, que é -1 ms convertido para segundos). Vira NaN apenas
    na coluna afetada; a linha é mantida para as demais variáveis.
  * Perda: a coluna está em percentual (máx. 22,39 > 1), convertida para fração (/100).
  * Unidades de apresentação: throughput em Mbps, RTT em ms.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ndt_tests_corrigido.csv"
CLEAN = ROOT / "data" / "processed" / "ndt_clean.parquet"

RAW_NUM = [
    "download_throughput_bps", "rtt_download_sec",
    "upload_throughput_bps", "rtt_upload_sec", "packet_loss_percent",
]

# nome curto -> (coluna bruta, fator multiplicativo, rótulo)
VARS = {
    "dl_mbps":  ("download_throughput_bps", 1e-6, "Throughput download (Mbps)"),
    "ul_mbps":  ("upload_throughput_bps",   1e-6, "Throughput upload (Mbps)"),
    "rtt_dl_ms": ("rtt_download_sec",       1e3,  "RTT download (ms)"),
    "rtt_ul_ms": ("rtt_upload_sec",         1e3,  "RTT upload (ms)"),
    "loss":     ("packet_loss_percent",     1e-2, "Fração de perda"),
}
LABELS = {k: v[2] for k, v in VARS.items()}


RAW_SHA256 = "1e31b6d5dcc2c3fb83ed046907c2c9f587f7a4d6de00a6694ec0a887e1c0d353"
RAW_SIZE = 843_775
EXPECTED_COLS = ["timestamp", *RAW_NUM, "client", "server"]


def verify_raw():
    """Garante que o CSV é exatamente o arquivo da disciplina (tamanho e SHA-256)."""
    import hashlib
    data = RAW.read_bytes()
    if len(data) != RAW_SIZE or hashlib.sha256(data).hexdigest() != RAW_SHA256:
        raise ValueError(f"{RAW.name}: tamanho/hash inesperado; use o CSV original da disciplina")


def load_raw() -> pd.DataFrame:
    verify_raw()
    df = pd.read_csv(RAW)
    if list(df.columns) != EXPECTED_COLS or len(df) != 7087:
        raise ValueError(f"estrutura inesperada: {list(df.columns)}, {len(df)} linhas")
    if not all(pd.api.types.is_float_dtype(df[c]) for c in RAW_NUM):
        raise ValueError("colunas numéricas não foram lidas como float")
    return df


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df["timestamp"], utc=True),
        "client": df["client"].astype("category"),
        "server": df["server"].astype("category"),
    })
    log = []
    for short, (col, factor, _) in VARS.items():
        x = df[col].astype(float)
        neg = x < 0
        log.append((col, int(neg.sum()), sorted(x[neg].unique().tolist())))
        out[short] = x.where(~neg) * factor
    out = out.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if verbose:
        print("Sentinelas (valores negativos -> NaN):")
        for col, n, vals in log:
            print(f"  {col:26s} {n} linha(s) {vals}")
        print(f"Linhas: {len(out)}; linhas com algum NaN: {int(out[list(VARS)].isna().any(axis=1).sum())}")
    return out


def load_clean() -> pd.DataFrame:
    if not CLEAN.exists():
        CLEAN.parent.mkdir(parents=True, exist_ok=True)
        clean(load_raw()).to_parquet(CLEAN)
    return pd.read_parquet(CLEAN)


if __name__ == "__main__":
    d = clean(load_raw())
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(CLEAN)
    print(d.describe().T.to_string())
