"""Configuração compartilhada: entidades selecionadas, paleta e estilo das figuras."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402

from load import ROOT  # noqa: E402

FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"

# Passo 5 (aprovado): par da Parte 1
SELECTED = ["client13", "client12"]

# Paleta categórica validada (dataviz/references/palette.md, modo claro).
# Cor segue a entidade, nunca a ordem.
COLOR = {"client13": "#257de0", "client12": "#f47230"}
# Grupos de servidor (3 slots -> validados para scatter, all-pairs)
SERVER_GROUP = {
    "server01": "Próximos (01–03)", "server02": "Próximos (01–03)", "server03": "Próximos (01–03)",
    "server04": "Distantes (04–06)", "server05": "Distantes (04–06)", "server06": "Distantes (04–06)",
    "server07": "server07",
}
GROUP_COLOR = {"Próximos (01–03)": "#257de0", "Distantes (04–06)": "#f47230", "server07": "#00b894"}

# Larguras de impressão (polegadas) no relatório em 2 colunas (A4, margens 1,8 cm)
FULL_W = 6.85   # figure* (largura do texto)
COL_W = 3.3     # figure (uma coluna)
SHORT = {"dl_mbps": "Throughput dl (Mbps)", "ul_mbps": "Throughput ul (Mbps)", "rtt_dl_ms": "RTT dl (ms)",
         "rtt_ul_ms": "RTT ul (ms)", "loss": "Perda (fração)"}

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "lines.markersize": 3,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.3, "axes.linewidth": 0.6,
    })


class _VirgulaFormatter(ticker.ScalarFormatter):
    """ScalarFormatter com vírgula decimal (o relatório é em português; não há locale pt_BR no sistema)."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")

    def get_offset(self):
        return super().get_offset().replace(".", ",")


def _virgula(fig):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            f = axis.get_major_formatter()
            if type(f) is ticker.ScalarFormatter:  # eixos log e categóricos ficam como estão
                axis.set_major_formatter(_VirgulaFormatter(useOffset=f.get_useOffset(), useMathText=f.get_useMathText()))


def save(fig, name):
    _virgula(fig)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
