"""Passo 6: gráficos exploratórios para client13 e client12 (Seção 3.1).

  * eda_hist_<cliente>: histogramas das 5 variáveis (uma figura por cliente,
    para que cada painel use a escala da própria variável).
  * eda_box: boxplots lado a lado dos dois clientes, por variável.
  * eda_scatter_rtt_tput: RTT de download x throughput de download, log-log, cor =
    grupo de servidor. A reta tracejada é throughput = janela/RTT (janela fixa), a
    relação esperada para TCP limitado pela janela.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COLOR, GROUP_COLOR, SELECTED, SERVER_GROUP, TEXT2, plt, save, style  # noqa: E402
from load import LABELS, VARS, load_clean  # noqa: E402


def hist_panels(df):
    for c in SELECTED:
        d = df[df.client == c]
        fig, axes = plt.subplots(1, 5, figsize=(15, 2.8))
        for ax, v in zip(axes, VARS):
            x = d[v].dropna()
            # Zoom no miolo de 99% (p0,5-p99,5) quando a cauda esmaga o histograma;
            # o número de pontos fora do eixo é anotado (nada é escondido em silêncio).
            lo, hi = x.quantile(0.005), x.quantile(0.995)
            zoom = (hi - lo) < 0.5 * (x.max() - x.min())
            if not zoom:
                lo, hi = x.min(), x.max()
            pad = 0.03 * (hi - lo)
            inside = x[(x >= lo) & (x <= hi)]
            ax.hist(inside, bins=40, range=(lo - pad, hi + pad), color=COLOR[c],
                    edgecolor="white", linewidth=0.4)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_xlabel(LABELS[v] + (f"\n[zoom p0,5–p99,5; {len(x) - len(inside)} pts fora do eixo]"
                                       if zoom else ""))
            ax.axvline(x.mean(), color="#191919", lw=1.2, ls="--")
            ax.axvline(x.median(), color="#191919", lw=1.2, ls=":")
        axes[0].set_ylabel("Frequência")
        fig.suptitle(f"{c}: histogramas (tracejado = média, pontilhado = mediana)", x=0.01, ha="left")
        fig.tight_layout()
        save(fig, f"eda_hist_{c}")


def boxes(df):
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for ax, v in zip(axes, VARS):
        data = [df.loc[df.client == c, v].dropna() for c in SELECTED]
        bp = ax.boxplot(data, tick_labels=SELECTED, widths=0.5, patch_artist=True,
                        flierprops=dict(marker="o", markersize=3, alpha=0.4, markeredgewidth=0))
        for patch, c, fl in zip(bp["boxes"], SELECTED, bp["fliers"]):
            patch.set_facecolor(COLOR[c]); patch.set_alpha(0.85); fl.set_markerfacecolor(COLOR[c])
        for m in bp["medians"]:
            m.set_color("#191919")
        ax.set_title(LABELS[v])
    fig.tight_layout()
    save(fig, "eda_box")


RTT_DISTANTE_MS = 100  # separa o regime de ~225 ms do client12 do regime próximo (< 30 ms)


def janela_mb(df, c="client12"):
    """Janela TCP efetiva (MB) = mediana de throughput x RTT nos testes distantes do cliente.
    Mbps * ms = 1e6 bit/s * 1e-3 s = 1e3 bit -> /1e3 = Mbit; /8 = MB."""
    d = df[(df.client == c) & (df.rtt_dl_ms > RTT_DISTANTE_MS)].dropna(subset=["dl_mbps"])
    return float(np.median(d.dl_mbps * d.rtt_dl_ms) / 1e3 / 8)


def scatter(df):
    w = janela_mb(df)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
    rtt = np.geomspace(2, 400, 100)
    for ax, c in zip(axes, SELECTED):
        d = df[df.client == c].dropna(subset=["rtt_dl_ms", "dl_mbps"])
        for g, col in GROUP_COLOR.items():
            s = d[d.server.map(SERVER_GROUP) == g]
            ax.scatter(s.rtt_dl_ms, s.dl_mbps, s=12, color=col, alpha=0.6, linewidths=0,
                       label=f"{g} (n={len(s)})")
        # throughput[Mbps] = janela[MB] * 8 / RTT[s]
        ax.plot(rtt, w * 8 / (rtt / 1000), ls="--", color=TEXT2, lw=1.2,
                label=f"janela/RTT (janela = {w:.1f} MB)".replace(".", ","))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(5, 1500)
        ax.set_title(c)
        ax.set_xlabel("RTT download (ms, escala log)")
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("Throughput download (Mbps, escala log)")
    fig.tight_layout()
    save(fig, "eda_scatter_rtt_tput")


def summary(df):
    for c in SELECTED:
        d = df[df.client == c]
        print(f"\n{c}")
        for v in VARS:
            x = d[v].dropna()
            sk = ((x - x.mean()) ** 3).mean() / x.std(ddof=0) ** 3
            print(f"  {v:10s} n={len(x):4d} média={x.mean():10.5g} dp={x.std():10.5g} "
                  f"assimetria={sk:6.2f} min={x.min():.5g} max={x.max():.5g} zeros={(x == 0).sum()}")
        r = d[["rtt_dl_ms", "dl_mbps"]].dropna()
        print("  corr(log RTT, log tput) =", round(np.corrcoef(np.log(r.rtt_dl_ms), np.log(r.dl_mbps))[0, 1], 3))


if __name__ == "__main__":
    style()
    df = load_clean()
    hist_panels(df); boxes(df); scatter(df); summary(df)
