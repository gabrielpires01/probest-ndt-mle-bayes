"""Configuração compartilhada: entidades selecionadas, paleta e estilo das figuras."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
