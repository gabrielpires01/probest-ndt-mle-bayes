"""Passo 6: gráficos exploratórios para client13 e client12 (Seção 3.1).

  * eda_hist_<cliente>: histogramas das 5 variáveis (uma figura por cliente,
    para que cada painel use a escala da própria variável).
  * eda_box: boxplots lado a lado dos dois clientes, por variável.
  * eda_scatter_rtt_tput: RTT de download x throughput de download, log-log, cor =
    grupo de servidor. A reta tracejada é throughput = janela/RTT (janela fixa), a
    relação esperada para TCP limitado pela janela; a janela é estimada com os
    outros clientes distantes, não com o client12.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COLOR, FULL_W, GROUP_COLOR, SELECTED, SERVER_GROUP, SHORT, TEXT2, plt, save, style  # noqa: E402
from load import LABELS, VARS, load_clean  # noqa: E402


def hist_panels(df):
    """Uma figura com os dois clientes (linhas) x 5 variáveis (colunas); cada painel na escala da variável."""
    fig, axes = plt.subplots(2, 5, figsize=(FULL_W, 3.3))
    for i, c in enumerate(SELECTED):
        d = df[df.client == c]
        for ax, v in zip(axes[i], VARS):
            x = d[v].dropna()
            # Zoom no miolo de 99% (p0,5-p99,5) quando a cauda esmaga o histograma;
            # o número de pontos fora do eixo é anotado (nada é escondido em silêncio).
            lo, hi = x.quantile(0.005), x.quantile(0.995)
            zoom = (hi - lo) < 0.5 * (x.max() - x.min())
            if not zoom:
                lo, hi = x.min(), x.max()
            pad = 0.03 * (hi - lo)
            inside = x[(x >= lo) & (x <= hi)]
            ax.hist(inside, bins=30, range=(lo - pad, hi + pad), color=COLOR[c],
                    edgecolor="white", linewidth=0.3)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_xlabel(SHORT[v] + (f"\n[{len(x) - len(inside)} fora do eixo]" if zoom else ""))
            ax.axvline(x.mean(), color="#191919", lw=0.9, ls="--")
            ax.axvline(x.median(), color="#191919", lw=0.9, ls=":")
            ax.tick_params(axis="x", labelrotation=0)
            ax.locator_params(axis="x", nbins=3 if v == "loss" else 4)
        axes[i, 0].set_ylabel(f"{c}\nfrequência")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "eda_hist")


def boxes(df):
    fig, axes = plt.subplots(1, 5, figsize=(FULL_W, 1.9))
    for ax, v in zip(axes, VARS):
        data = [df.loc[df.client == c, v].dropna() for c in SELECTED]
        bp = ax.boxplot(data, tick_labels=[c.replace("client", "c") for c in SELECTED], widths=0.5,
                        patch_artist=True, medianprops=dict(linewidth=1),
                        flierprops=dict(marker="o", markersize=2, alpha=0.4, markeredgewidth=0))
        for patch, c, fl in zip(bp["boxes"], SELECTED, bp["fliers"]):
            patch.set_facecolor(COLOR[c]); patch.set_alpha(0.85); fl.set_markerfacecolor(COLOR[c])
        for m in bp["medians"]:
            m.set_color("#191919")
        ax.set_title(SHORT[v])
    fig.tight_layout(w_pad=0.4)
    save(fig, "eda_box")


RTT_DISTANTE_MS = 100  # separa o regime de ~225 ms do client12 do regime próximo (< 30 ms)


def testes_distantes(df):
    """Testes nos servidores 04-06 dos clientes para os quais esses servidores são distantes
    (RTT mediano > RTT_DISTANTE_MS): exclui client11 e client13, que estão perto deles."""
    far = df[df.server.isin(["server04", "server05", "server06"])].dropna(subset=["dl_mbps", "rtt_dl_ms"])
    med = far.groupby("client", observed=True).rtt_dl_ms.median()
    return far[far.client.isin(med[med > RTT_DISTANTE_MS].index)]


def janela_mb(df, excluir="client12"):
    """Janela TCP efetiva (MB) = mediana de throughput x RTT nos testes distantes dos OUTROS clientes.
    Excluir o client12 evita a circularidade: a reta da Figura 3 não usa os pontos que ela deve explicar.
    Mbps * ms = 1e6 bit/s * 1e-3 s = 1e3 bit -> /1e3 = Mbit; /8 = MB."""
    d = testes_distantes(df)
    d = d[d.client != excluir]
    return float(np.median(d.dl_mbps * d.rtt_dl_ms) / 1e3 / 8)


def scatter(df):
    w = janela_mb(df)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.6), sharex=True, sharey=True)
    rtt = np.geomspace(2, 400, 100)
    for ax, c in zip(axes, SELECTED):
        d = df[df.client == c].dropna(subset=["rtt_dl_ms", "dl_mbps"])
        for g, col in GROUP_COLOR.items():
            s = d[d.server.map(SERVER_GROUP) == g]
            ax.scatter(s.rtt_dl_ms, s.dl_mbps, s=5, color=col, alpha=0.6, linewidths=0,
                       label=f"{g} (n={len(s)})")
        # throughput[Mbps] = janela[MB] * 8 / RTT[s]
        ax.plot(rtt, w * 8 / (rtt / 1000), ls="--", color=TEXT2, lw=0.9,
                label=f"janela/RTT (janela = {w:.2f} MB)".replace(".", ","))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(5, 1500)
        ax.set_title(c)
        ax.set_xlabel("RTT download (ms, escala log)")
        ax.legend(loc="lower left", markerscale=1.8, handletextpad=0.3)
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
