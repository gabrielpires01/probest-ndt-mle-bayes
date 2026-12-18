"""Todos os números citados no relatório, calculados a partir dos dados e das tabelas.

Nenhum número do relatório é digitado à mão: este script calcula cada um, grava
outputs/numeros.json (valor bruto) e relatorio/numeros.tex (macros \\val{chave},
já formatadas em pt-BR). Rodar depois de load/eda/mle/bayes/lrt (ver run_all.sh).

Convenções de chave: c13/c12 = client13/client12; s01/s02 = server01/server02;
dl/ul = throughput; rttdl/rttul = RTT; loss = perda.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SELECTED, SERVER_GROUP, TAB  # noqa: E402
from fig_eda import RTT_DISTANTE_MS, janela_mb, testes_distantes  # noqa: E402
from load import RAW, ROOT, VARS, load_clean, load_raw  # noqa: E402
from mle import N_T, gamma_mle, loss_counts  # noqa: E402

MIN_TESTES_SEMANA = 10  # na Tabela 3, medianas semanais com menos testes recebem asterisco
OUT_JSON = ROOT / "outputs" / "numeros.json"
OUT_TEX = ROOT / "relatorio" / "numeros.tex"
TAG = {"client13": "c13", "client12": "c12", "server01": "s01", "server02": "s02"}
VTAG = {"dl_mbps": "dl", "ul_mbps": "ul", "rtt_dl_ms": "rttdl", "rtt_ul_ms": "rttul", "loss": "loss"}

F = {}  # chave -> (valor, formato)


def put(key, value, fmt):
    if hasattr(value, "item"):
        value = value.item()
    if key in F:
        raise KeyError(f"chave duplicada: {key}")
    F[key] = (value, fmt)


# ------------------------------------------------------------------ formatação pt-BR
def _thousands(int_part: str) -> str:
    neg = int_part.startswith("-")
    d = int_part.lstrip("-")
    groups = []
    while len(d) > 3:
        groups.insert(0, d[-3:]); d = d[:-3]
    groups.insert(0, d)
    return ("-" if neg else "") + ".".join(groups)


def fmt(value, f):
    if f == "str":
        return str(value)
    if f == "p":                     # p-valor
        if value == 0:
            return "\\ensuremath{<10^{-300}}"
        return fmt(value, "f3" if value >= 1e-3 else "sci1")
    if f == "int":
        s = _thousands(str(int(round(value))))
    elif f.startswith("f"):          # f2 -> 2 casas
        s = f"{value:.{int(f[1:])}f}"
        ip, _, dp = s.partition(".")
        s = _thousands(ip) + ("," + dp if dp else "")
    elif f.startswith("pct"):        # fração -> percentual
        s = fmt(100 * value, "f" + f[3:]) + "\\%"
        return s
    elif f.startswith("sci"):        # sci1 -> 1 algarismo na mantissa
        if value == 0:
            return "0"
        e = int(np.floor(np.log10(abs(value))))
        m = value / 10 ** e
        nd = int(f[3:]) - 1 if len(f) > 3 else 0
        m = round(m, nd)
        if abs(m) >= 10:
            m /= 10; e += 1
        ms = f"{m:.{nd}f}".replace(".", ",")
        return f"\\ensuremath{{{ms}\\times10^{{{e}}}}}"
    else:
        raise ValueError(f)
    if s.startswith("-"):
        s = "\\ensuremath{-}" + s[1:]
    return s


# ------------------------------------------------------------------ fatos
def dataset(raw, df):
    put("raw_bytes", RAW.stat().st_size, "int")
    put("n_testes", len(df), "int")
    put("n_colunas", raw.shape[1], "int")
    put("n_dup_linhas", int(raw.duplicated().sum()), "int")
    put("n_dup_chave", int(raw.duplicated(["timestamp", "client", "server"]).sum()), "int")
    ts = df.timestamp
    put("data_ini", ts.min().strftime("%d/%m/%Y"), "str")
    put("data_fim", ts.max().strftime("%d/%m/%Y"), "str")
    per_day = ts.dt.date.value_counts()
    put("n_dias", len(per_day), "int")
    put("testes_dia_min", per_day.min(), "int"); put("testes_dia_max", per_day.max(), "int")
    put("n_clientes", df.client.nunique(), "int"); put("n_servidores", df.server.nunique(), "int")
    pc = df.client.value_counts()
    put("testes_cliente_min", pc.min(), "int"); put("testes_cliente_max", pc.max(), "int")
    ps = df.server.value_counts()
    put("s07_n", ps["server07"], "int"); put("s07_frac", ps["server07"] / len(df), "pct0")
    put("outros_serv_min", ps.drop("server07").min(), "int")
    put("outros_serv_max", ps.drop("server07").max(), "int")
    pair = df.groupby(["client", "server"], observed=False).size()
    put("par_min", pair.min(), "int")
    for v in VARS:
        put(f"aus_{VTAG[v]}", int(df[v].isna().sum()), "int")
    na = df[list(VARS)].isna()
    put("linhas_ausente", int(na.any(axis=1).sum()), "int")
    put("linhas_aus_dl_rtt_loss", int((na.dl_mbps & na.rtt_dl_ms & na.loss & ~na.ul_mbps).sum()), "int")
    put("linhas_aus_ul_rtt", int((na.ul_mbps & na.rtt_ul_ms & ~na.dl_mbps).sum()), "int")
    put("perda_max_pct", raw.packet_loss_percent.max(), "f2")
    rtt = pd.concat([df.rtt_dl_ms, df.rtt_ul_ms]).dropna()
    put("rtt_min_ms", rtt.min(), "f0"); put("rtt_max_ms", rtt.max(), "f0")
    put("perda_zeros", int((df.loss == 0).sum()), "int")
    put("perda_zeros_frac", (df.loss == 0).sum() / df.loss.notna().sum(), "pct1")


def grupos(df):
    g = df.server.map(SERVER_GROUP)
    near, far = g.str.startswith("Próx"), g.str.startswith("Dist")
    med = df.groupby("server", observed=True)[["rtt_dl_ms", "dl_mbps"]].median()
    for name, servers in (("prox", ["server01", "server02", "server03"]),
                          ("dist", ["server04", "server05", "server06"])):
        put(f"g{name}_rtt_min", med.loc[servers, "rtt_dl_ms"].min(), "f0")
        put(f"g{name}_rtt_max", med.loc[servers, "rtt_dl_ms"].max(), "f0")
        put(f"g{name}_dl_min", med.loc[servers, "dl_mbps"].min(), "f0")
        put(f"g{name}_dl_max", med.loc[servers, "dl_mbps"].max(), "f0")
    s7 = df[df.server == "server07"]
    put("s07_rtt_med", s7.rtt_dl_ms.median(), "f0"); put("s07_rtt_p90", s7.rtt_dl_ms.quantile(0.9), "f0")
    put("s07_rtt_media", s7.rtt_dl_ms.mean(), "f1"); put("s07_dl_med", s7.dl_mbps.median(), "f0")
    # server07 mistura um destino próximo e um distante: fração de testes com RTT > 100 ms
    put("s07_n_gt100", int((s7.rtt_dl_ms > RTT_DISTANTE_MS).sum()), "int")
    put("s07_frac_gt100", (s7.rtt_dl_ms > RTT_DISTANTE_MS).mean(), "pct0")
    fr = s7.groupby("client", observed=True).rtt_dl_ms.apply(lambda r: (r > RTT_DISTANTE_MS).mean())
    farc = df[far].groupby("client", observed=True).rtt_dl_ms.median()
    longe = farc[farc > RTT_DISTANTE_MS].index
    put("n_cli_dist_longe", len(longe), "int")
    put("s07_frac_gt100_min", fr[longe].min(), "pct0"); put("s07_frac_gt100_max", fr[longe].max(), "pct0")
    put("s07_n_gt100_c13", int((s7[s7.client == "client13"].rtt_dl_ms > RTT_DISTANTE_MS).sum()), "int")
    put("s07_n_gt100_c11", int((s7[s7.client == "client11"].rtt_dl_ms > RTT_DISTANTE_MS).sum()), "int")
    # RTT mediano no grupo distante, por cliente
    fm = df[far].groupby("client", observed=True).rtt_dl_ms.median()
    for c in ("client10", "client12"):
        put(f"gdist_rtt_{c}", fm[c], "f0")
    put("gdist_rtt_c11", fm["client11"], "f0"); put("gdist_rtt_c13", fm["client13"], "f0")
    # RTT mediano em server01/02 por cliente (justifica o par do LRT)
    m12 = df[df.server.isin(["server01", "server02"])].groupby("client", observed=True).rtt_dl_ms.median()
    put("s0102_rtt_cli_min", m12.min(), "f0"); put("s0102_rtt_cli_max", m12.max(), "f0")
    # produto throughput x RTT nos servidores distantes (exemplos client01 e client10)
    for c in ("client01", "client10"):
        d = df[far & (df.client == c)]
        t, r = d.dl_mbps.median(), d.rtt_dl_ms.median()
        put(f"bdp_{c}_tput", t, "f0"); put(f"bdp_{c}_rtt_s", r / 1e3, "f3")
        put(f"bdp_{c}_mbit", t * r / 1e3, "f1"); put(f"bdp_{c}_mb", t * r / 1e3 / 8, "f1")
    put("janela_mb", janela_mb(df), "f2")
    # produto throughput x RTT por cliente nos servidores distantes (evidência de janela fixa, sem circularidade)
    d = testes_distantes(df)
    prod = (d.dl_mbps * d.rtt_dl_ms / 1e3 / 8).groupby(d.client, observed=True).median().sort_values()
    put("bdp_n_cli", len(prod), "int")
    baixos = list(prod.index[:2])
    if sorted(baixos) != ["client05", "client08"]:
        raise ValueError(f"os dois menores produtos mudaram: {baixos}; revisar o texto da Seção 3.2")
    put("bdp_c05_mb", prod["client05"], "f2"); put("bdp_c08_mb", prod["client08"], "f2")
    resto = prod.drop(baixos)
    put("bdp_n_resto", len(resto), "int")
    put("bdp_resto_min", resto.min(), "f2"); put("bdp_resto_max", resto.max(), "f2")
    put("bdp_c12_mb", prod["client12"], "f2")
    lr = stats.linregress(np.log(d.rtt_dl_ms), np.log(d.dl_mbps))
    put("loglog_n", len(d), "int")
    put("loglog_slope", lr.slope, "f2")
    put("loglog_slope_lo", lr.slope - stats.norm.ppf(0.975) * lr.stderr, "f2")
    put("loglog_slope_hi", lr.slope + stats.norm.ppf(0.975) * lr.stderr, "f2")
    # modelo de Mathis et al. (TCP Reno limitado por perda): T = (MSS/RTT) * sqrt(3/2) / sqrt(p)
    dl = d.dropna(subset=["loss"])
    MSS = 1448  # bytes: MTU 1500 - 40 (IP+TCP) - 12 (opção de timestamp)
    p_, rtt_s = dl.loss.mean(), dl.rtt_dl_ms.median() / 1e3
    put("mathis_mss", MSS, "int")
    put("mathis_p", p_, "pct1"); put("mathis_rtt_ms", rtt_s * 1e3, "f0")
    put("mathis_tput", MSS * 8 / rtt_s * np.sqrt(1.5) / np.sqrt(p_) / 1e6, "f1")
    put("mathis_obs", dl.dl_mbps.median(), "f0")
    put("dist_loss_zeros_frac", (dl.loss == 0).mean(), "pct0")
    put("rtt_distante_ms", RTT_DISTANTE_MS, "int")
    # multimodalidade do RTT de download (todos os testes)
    r = df.rtt_dl_ms.dropna()
    put("rtt_n_lt30", int((r < 30).sum()), "int")
    put("rtt_n_105_135", int(r.between(105, 135).sum()), "int")
    put("rtt_n_205_260", int(r.between(205, 260).sum()), "int")
    put("rtt_n_resto", int(len(r) - (r < 30).sum() - r.between(105, 135).sum() - r.between(205, 260).sum()), "int")
    put("rtt_med_geral", r.median(), "f0"); put("rtt_media_geral", r.mean(), "f0")
    put("rtt_p90_geral", r.quantile(0.9), "f0")


def perfil(df):
    """Perfil por cliente (tabela do passo 4) + mudanças de regime por semana."""
    g = df.server.map(SERVER_GROUP)
    rows = []
    week = np.minimum((df.timestamp.dt.day - 1) // 7, 3)  # semanas: 1-7, 8-14, 15-21, 22-30
    for c, d in df.groupby("client", observed=True):
        gg = g[d.index]
        row = dict(cliente=c, dl_med=d.dl_mbps.median(), ul_med=d.ul_mbps.median(),
                   rtt_med=d.rtt_dl_ms.median(), rtt_p90=d.rtt_dl_ms.quantile(0.9),
                   perda_media=d.loss.mean(), perda_cv=d.loss.std() / d.loss.mean(),
                   dl_cv=d.dl_mbps.std() / d.dl_mbps.mean(),
                   rtt_prox=d.rtt_dl_ms[gg.str.startswith("Próx")].median(),
                   rtt_dist=d.rtt_dl_ms[gg.str.startswith("Dist")].median(),
                   rtt_s07=d.rtt_dl_ms[gg == "server07"].median())
        for w in range(4):
            sel = week[d.index] == w
            row[f"dl_sem{w + 1}"] = d.dl_mbps[sel].median()
            row[f"ul_sem{w + 1}"] = d.ul_mbps[sel].median()
            row[f"n_sem{w + 1}"] = int(d.dl_mbps[sel].notna().sum())
        rows.append(row)
    t = pd.DataFrame(rows).set_index("cliente")
    t.to_csv(TAB / "perfil_clientes.csv", float_format="%.6g")
    rap = t.loc[["client01", "client02", "client03", "client04", "client06", "client07"]]
    put("rapidos_dl_min", rap.dl_med.min(), "f0"); put("rapidos_dl_max", rap.dl_med.max(), "f0")
    put("rapidos_perda_min", rap.perda_media.min(), "pct1"); put("rapidos_perda_max", rap.perda_media.max(), "pct1")
    for c in t.index:
        put(f"perfil_{c}_perda_pct", t.loc[c, "perda_media"], "pct1")
    put("n_cli_perda_gt5", int((t.perda_media > 0.05).sum()), "int")
    put("perfil_min_sem", MIN_TESTES_SEMANA, "int")
    for c in t.index:
        for col in t.columns:
            if col.startswith("n_sem"):
                put(f"perfil_{c}_{col}", t.loc[c, col], "int")
                continue
            f = "f4" if col.startswith("perda_media") else ("f2" if col.endswith("cv") else "f0")
            put(f"perfil_{c}_{col}", t.loc[c, col], f)
    return t


def selecao(df):
    for c in ("client13", "client12"):
        d, k = df[df.client == c], TAG[c]
        put(f"{k}_n", len(d), "int")
        for v in VARS:
            x = d[v].dropna()
            put(f"{k}_{VTAG[v]}_media", x.mean(), "f6" if v == "loss" else "f2")
            put(f"{k}_{VTAG[v]}_dp", x.std(ddof=1), "f6" if v == "loss" else "f2")
            put(f"{k}_{VTAG[v]}_mediana", x.median(), "f6" if v == "loss" else "f2")
            put(f"{k}_{VTAG[v]}_assim", stats.skew(x), "f1")
        put(f"{k}_dl_invcv2", d.dl_mbps.mean() ** 2 / d.dl_mbps.var(ddof=1), "f0")
        r = d[["rtt_dl_ms", "dl_mbps"]].dropna()
        put(f"{k}_corr_loglog", np.corrcoef(np.log(r.rtt_dl_ms), np.log(r.dl_mbps))[0, 1], "f3")
    c13, c12 = df[df.client == "client13"], df[df.client == "client12"]
    for v in ("dl_mbps", "ul_mbps"):
        put(f"c13_{VTAG[v]}_p05", c13[v].quantile(0.05), "f0")
        put(f"c13_{VTAG[v]}_p95", c13[v].quantile(0.95), "f0")
    put("c13_dl_min", c13.dl_mbps.min(), "f0")
    put("c13_rtt_gt20", int((c13.rtt_dl_ms > 20).sum()), "int")
    r13 = c13.rtt_dl_ms.dropna()
    put("c13_rtt_frac_int", ((r13 - r13.round()).abs() < 1e-9).mean(), "pct0")
    put("c13_rtt_80_120", int(c13.rtt_dl_ms.between(80, 120).sum()), "int")
    put("c13_loss_zeros", int((c13.loss == 0).sum()), "int")
    near = c12[c12.rtt_dl_ms < RTT_DISTANTE_MS]
    far = c12[c12.rtt_dl_ms > RTT_DISTANTE_MS]
    put("c12_dl_dist_med", far.dl_mbps.median(), "f0")
    put("c12_dl_prox_p05", near.dl_mbps.quantile(0.05), "f0")
    put("c12_dl_prox_p95", near.dl_mbps.quantile(0.95), "f0")
    put("c12_dl_prox_med", near.dl_mbps.median(), "f0")
    put("c12_rtt_prox_min", near.rtt_dl_ms.min(), "f0"); put("c12_rtt_prox_max", near.rtt_dl_ms.max(), "f0")
    put("c12_rtt_dist_min", far.rtt_dl_ms.min(), "f0"); put("c12_rtt_dist_max", far.rtt_dl_ms.max(), "f0")
    put("c12_n_dist", len(far), "int"); put("c12_frac_dist", len(far) / c12.rtt_dl_ms.notna().sum(), "pct0")
    put("c12_loss_zeros", int((c12.loss == 0).sum()), "int")
    put("c12_loss_n", int(c12.loss.notna().sum()), "int")
    put("c12_loss_zeros_frac", (c12.loss == 0).mean(), "pct0")
    big = np.sort(c12.loss[c12.loss > 0.01].to_numpy())
    put("c12_loss_n_gt1", len(big), "int")
    put("c12_loss_grandes", "; ".join(fmt(b, "pct1") for b in big), "str")
    put("c12_loss_max_resto", c12.loss[c12.loss <= 0.01].max(), "pct2")
    # client13: testes com RTT alto e a reta janela/RTT nesses RTTs
    w = janela_mb(df)
    put("c13_rtt_20_25", int(c13.rtt_dl_ms.between(20, 25).sum()), "int")
    out = c13[c13.rtt_dl_ms > 50].sort_values("rtt_dl_ms")
    put("c13_rtt_gt50", len(out), "int")
    for i, (_, o) in enumerate(out.iterrows(), 1):
        put(f"c13_out{i}_rtt", o.rtt_dl_ms, "f0"); put(f"c13_out{i}_dl", o.dl_mbps, "f0")
        put(f"c13_out{i}_reta", w * 8 / (o.rtt_dl_ms / 1e3), "f0")
    # lacunas de coleta (dias sem nenhum teste do cliente)
    days = pd.Index(sorted(df.timestamp.dt.day.unique()))
    gaps = {c: sorted(set(days) - set(d.timestamp.dt.day)) for c, d in df.groupby("client", observed=True)}
    gaps = {c: g for c, g in gaps.items() if g}
    put("n_clientes_lacuna", len(gaps), "int")
    late = {c: max(g) + 1 for c, g in gaps.items() if min(g) == days.min()}
    put("n_inicio_tardio", len(late), "int")
    put("inicio_tardio_min", f"{min(late.values()):02d}/08", "str")
    put("inicio_tardio_max", f"{max(late.values()):02d}/08", "str")
    for c, g in gaps.items():
        put(f"lacuna_{c}_ini", f"{min(g):02d}/08", "str"); put(f"lacuna_{c}_fim", f"{max(g):02d}/08", "str")
        put(f"lacuna_{c}_dias", len(g), "int")


def mle_facts(df):
    t = pd.read_csv(TAB / "mle_estimates.csv")
    for _, r in t.iterrows():
        k = f"mle_{TAG[r.cliente]}_{VTAG[r['variável']]}"
        if r.modelo == "Gamma":
            put(f"{k}_k", r.k, "f1" if r.k > 100 else "f3"); put(f"{k}_beta", r.beta, "f4" if r.beta > 0.01 else "f6")
        elif r.modelo == "Normal":
            put(f"{k}_mu", r.mu, "f2"); put(f"{k}_s2", r.sigma2, "f2" if r.sigma2 < 1000 else "int")
            put(f"{k}_negmass", stats.norm.cdf(0, r.mu, np.sqrt(r.sigma2)), "pct1")
        else:
            put(f"{k}_p", r.p, "f5" if r.p > 0.01 else "f7")
        put(f"{k}_media", r["média_modelo"], "f1")
        put(f"{k}_ratio", r["razão_var obs/modelo"], "f2")
        if not np.isnan(r.KS_D):
            put(f"{k}_ks", r.KS_D, "f2")
    put("mle_check_max", t.check.max(), "sci1")
    ks_good = t.dropna(subset=["KS_D"]).sort_values("KS_D").iloc[0]
    put("mle_melhor_ks", ks_good.KS_D, "f2")
    # sensibilidade do k do client13 aos testes mais lentos
    x = np.sort(df.loc[df.client == "client13", "dl_mbps"].dropna().to_numpy())
    n_cut = int(np.sum(x < np.quantile(x, 0.005)))
    put("c13_n_lentos", n_cut, "int")
    put("c13_k_sem_lentos", gamma_mle(x[n_cut:])[0], "int")
    put("c13_k_momentos", x.mean() ** 2 / x.var(), "int")
    for c in ("client13", "client12"):
        y = df.loc[df.client == c, "loss"].dropna()
        xc = loss_counts(y)
        put(f"{TAG[c]}_zeros_antes", int((y == 0).sum()), "int")
        put(f"{TAG[c]}_zeros_depois", int((xc == 0).sum()), "int")
        put(f"{TAG[c]}_perda_media_frac", y.mean(), "f6")


def bayes_facts(df):
    res = pd.read_csv(TAB / "bayes_principal.csv")
    allp = pd.read_csv(TAB / "bayes_sensibilidade_prior.csv")
    erros = []
    for _, r in res.iterrows():
        k = f"bay_{TAG[r.cliente]}_{VTAG[r['variável']]}"
        loss = r["variável"] == "loss"
        put(f"{k}_ntr", r.n_treino, "int"); put(f"{k}_nte", r.n_teste, "int")
        put(f"{k}_ini", pd.Timestamp(r.inicio_teste).strftime("%d/%m %H:%M"), "str")
        if r.modelo == "gamma":
            put(f"{k}_kfix", r.k, "f1" if r.k > 100 else "f3")
            put(f"{k}_an", r.an, "f1" if r.an < 10000 else "int"); put(f"{k}_bn", r.bn, "int")
            w = r.a0 / r.an
        elif r.modelo == "normal":
            put(f"{k}_s2fix", r.sigma2, "f2" if r.sigma2 < 1000 else "int")
            put(f"{k}_mun", r.mun, "f2"); put(f"{k}_tnsq", r.tnsq, "f4" if r.tnsq < 1 else "f2")
            w = r.tnsq / r.t0sq
        else:
            put(f"{k}_an", r.an, "int"); put(f"{k}_bn", r.bn, "int")
            w = (r.a0 + r.b0) / (r.an + r.bn)
        put(f"{k}_peso_prior", w, "sci2")
        dig = 2 if loss else 1
        put(f"{k}_Epred", r.E_pred, f"f{dig}"); put(f"{k}_mte", r.media_teste, f"f{dig}")
        put(f"{k}_Vpred", r.Var_pred, "f2" if r.Var_pred < 100 else "int")
        put(f"{k}_vte", r.var_teste, "f2" if r.var_teste < 100 else "int")
        put(f"{k}_cob", r.cobertura_IC95_pred, "pct1")
        put(f"{k}_mle", r.theta_MLE_treino, "f6" if abs(r.theta_MLE_treino) < 1 else "f4")
        put(f"{k}_post", r["E[theta|dados]"], "f6" if abs(r.theta_MLE_treino) < 1 else "f4")
        put(f"{k}_dif", r["dif_rel_%"] / 100, "pct3")
        put(f"{k}_vratio", r.var_teste / r.Var_pred, "f1")
        e = abs(r.E_pred / r.media_teste - 1)
        put(f"{k}_erro", e, "pct1")
        erros.append(e)
        for pr in ("vaga", "empirica", "forte"):
            s = allp[(allp.cliente == r.cliente) & (allp["variável"] == r["variável"]) & (allp.prior == pr)].iloc[0]
            put(f"{k}_dif_{pr}", s["dif_rel_%"] / 100, "pct1" if pr == "forte" else "pct3")
            put(f"{k}_cob_{pr}", s.cobertura_IC95_pred, "pct1")
            if pr == "forte":
                put(f"{k}_post_forte", s["E[theta|dados]"], "f4")
    erros = np.array(erros)
    put("bay_n_erro_lt5", int((erros < 0.05).sum()), "int")
    put("bay_erro_min", erros[erros < 0.05].min(), "pct2")
    put("bay_erro_max_ok", erros[erros < 0.05].max(), "pct1")
    put("bay_dif_max", res["dif_rel_%"].abs().max() / 100, "pct1")
    w_all = []
    for _, r in res.iterrows():
        w_all.append(r.a0 / r.an if r.modelo == "gamma" else r.tnsq / r.t0sq if r.modelo == "normal"
                     else (r.a0 + r.b0) / (r.an + r.bn))
    put("bay_peso_min", min(w_all), "sci1"); put("bay_peso_max", max(w_all), "sci1")
    forte = allp[allp.prior == "forte"]["dif_rel_%"].abs() / 100
    put("bay_forte_dif_min", forte.min(), "pct0"); put("bay_forte_dif_max", forte.max(), "pct0")
    emp = allp[allp.prior == "empirica"]
    put("bay_emp_dif_max", (emp["dif_rel_%"].abs() / 100).max(), "pct2")
    onde = emp.loc[emp["dif_rel_%"].abs().idxmax(), ["cliente", "variável"]].tolist()
    if onde != ["client12", "rtt_ul_ms"]:
        raise ValueError(f"maior efeito da prior empírica mudou para {onde}; revisar o texto da Seção 4.3")
    pri = res.set_index(["cliente", "variável"]).cobertura_IC95_pred
    dcob = (emp.set_index(["cliente", "variável"]).cobertura_IC95_pred - pri).abs()
    put("bay_emp_dcob_max", dcob.max() * 100, "f1")
    w_emp = [r.a0 / r.an if r.modelo == "gamma" else r.tnsq / r.t0sq if r.modelo == "normal"
             else (r.a0 + r.b0) / (r.an + r.bn) for _, r in emp.iterrows()]
    put("bay_emp_peso_max", max(w_emp), "sci1")
    # desvio padrão da prior empírica do RTT de download (heterogeneidade entre clientes)
    e = emp[(emp.cliente == "client13") & (emp["variável"] == "rtt_dl_ms")].iloc[0]
    put("bay_emp_c13_rttdl_tau0", np.sqrt(e.t0sq), "f0")
    f_ = allp[(allp.prior == "forte") & (allp.cliente == "client13") & (allp["variável"] == "rtt_dl_ms")].iloc[0]
    put("bay_forte_c13_rttdl_tau0", np.sqrt(f_.t0sq), "f2")
    # mudança de mistura no RTT de upload do client12
    from bayes import split  # noqa: E402
    tr, te = split(df, "client12", "rtt_ul_ms")
    put("c12_rttul_frac150_tr", (tr.rtt_ul_ms > 150).mean(), "pct1")
    put("c12_rttul_frac150_te", (te.rtt_ul_ms > 150).mean(), "pct1")
    tr, te = split(df, "client12", "loss")
    put("c12_loss_tr", tr.loss.mean(), "pct3"); put("c12_loss_te", te.loss.mean(), "pct3")
    put("c12_loss_dif_pp", (tr.loss.mean() - te.loss.mean()) * 100, "f2")
    tr, te = split(df, "client13", "rtt_ul_ms")
    put("c13_rttul_te_altos", "; ".join(fmt(v, "f0") for v in np.sort(te.rtt_ul_ms[te.rtt_ul_ms > 50])), "str")
    put("c13_rttul_te_n_altos", int((te.rtt_ul_ms > 50).sum()), "int")
    put("c13_rttul_tr_max", tr.rtt_ul_ms.max(), "f0")
    for v in ("dl_mbps", "ul_mbps"):
        tr, te = split(df, "client13", v)
        thr = df.loc[df.client == "client13", v].quantile(0.005)
        put(f"c13_{VTAG[v]}_lentos_tr", int((tr[v] < thr).sum()), "int")
        put(f"c13_{VTAG[v]}_lentos_te", int((te[v] < thr).sum()), "int")
    # intervalos preditivos (reconstruídos dos parâmetros da posterior)
    r = res[(res.cliente == "client12") & (res["variável"] == "rtt_dl_ms")].iloc[0]
    lo, hi = stats.norm(r.mun, np.sqrt(r.sigma2 + r.tnsq)).ppf([0.025, 0.975])
    put("c12_rttdl_ic_lo", lo, "f0"); put("c12_rttdl_ic_hi", hi, "f0")
    r = res[(res.cliente == "client12") & (res["variável"] == "dl_mbps")].iloc[0]
    lo, hi = stats.betaprime(r.k, r.an, scale=r.bn).ppf([0.025, 0.975])
    put("c12_dl_ic_lo", lo, "f0"); put("c12_dl_ic_hi", hi, "f0")
    # sensibilidade n_t
    nt = pd.read_csv(TAB / "bayes_sensibilidade_nt.csv")
    for _, r in nt.iterrows():
        k = f"nt_{TAG[r.cliente]}_{int(r.n_t)}"
        put(f"{k}_dpp", r.dp_p, "f6"); put(f"{k}_dppred", r.dp_frac_pred, "f5")
        put(f"{k}_dpte", r.dp_frac_teste, "f5"); put(f"{k}_cob", r.cobertura_IC95, "pct1")
        put(f"{k}_zeros_tr", r.zeros_treino, "int")
    r = nt[(nt.cliente == "client13") & (nt.n_t == 1000)].iloc[0]
    put("c13_nt_efetivo", r.media_frac_teste * (1 - r.media_frac_teste) / r.dp_frac_teste ** 2, "int")
    from bayes import check_pred_mc  # noqa: E402
    import inspect  # noqa: E402
    put("bay_mc_n", inspect.signature(check_pred_mc).parameters["size"].default, "int")
    ck = pd.read_csv(TAB / "bayes_verificacoes.csv")
    grid = ck[ck["verificação"].str.startswith("grid")]
    mc = ck[ck["verificação"].str.startswith("MC")]
    put("bay_grid_max", grid[["erro_1", "erro_2"]].max().max(), "sci1")
    put("bay_mc_max", mc[["erro_1", "erro_2"]].max().max(), "pct1")
    # hiperparâmetros da prior principal (lidos do código de bayes.priors)
    from bayes import priors  # noqa: E402
    pn = priors("normal", 1, s2=1.0, others=[0.0])["principal"]
    put("prior_mu0", pn["mu0"], "f0"); put("prior_tau0", np.sqrt(pn["t0sq"]), "f0")
    put("prior_mu0_negmass", stats.norm.cdf(0, pn["mu0"], np.sqrt(pn["t0sq"])), "pct0")
    pb = priors("binomial", 1, others=[0.0])["principal"]
    put("prior_a0_beta", pb["a0"], "f0"); put("prior_b0_beta", pb["b0"], "f0")
    pg = priors("gamma", 1, k=1.0, others=[1.0])["principal"]
    put("prior_a0_gamma", pg["a0"], "f0"); put("prior_media_gamma", 1.0 * pg["b0"] / (pg["a0"] - 1), "f0")
    pv = priors("normal", 1, s2=1.0, others=[0.0])["vaga"]
    put("prior_vaga_t0sq", pv["t0sq"], "sci1")
    # parâmetro fixo: treino (D10) x todos os dados (texto do enunciado)
    vr = pd.read_csv(TAB / "bayes_variante_enunciado.csv")
    a = vr[vr.fonte_param.str.startswith("treino")].reset_index(drop=True)
    b = vr[vr.fonte_param.str.startswith("todos")].reset_index(drop=True)
    put("var_dEpred_max", (abs(b.E_pred / a.E_pred - 1)).max(), "pct3")
    put("var_dcob_max", (abs(b.cobertura - a.cobertura)).max() * 100, "f1")
    i = (a.cliente == "client13") & (a["variável"] == "rtt_ul_ms")
    put("var_c13_rttul_s2_tr", a.param[i].iloc[0], "f2"); put("var_c13_rttul_s2_all", b.param[i].iloc[0], "f2")
    put("var_c13_rttul_cob_tr", a.cobertura[i].iloc[0], "pct1"); put("var_c13_rttul_cob_all", b.cobertura[i].iloc[0], "pct1")
    i = (a.cliente == "client13") & (a["variável"] == "ul_mbps")
    put("var_c13_ul_k_tr", a.param[i].iloc[0], "f1"); put("var_c13_ul_k_all", b.param[i].iloc[0], "f1")


def lrt_facts():
    res = pd.read_csv(TAB / "lrt_resultados.csv")
    sen = pd.read_csv(TAB / "lrt_sensibilidade.csv")
    from lrt import CRIT  # noqa: E402
    put("chi2_crit", CRIT, "f3")
    put("lrt_check_max", res.check_W.max(), "sci1")
    for _, r in res.iterrows():
        k = f"lrt_{TAG[r.A]}{TAG[r.B]}_{VTAG[r['variável']]}"
        put(f"{k}_nA", r.nA, "int"); put(f"{k}_nB", r.nB, "int")
        put(f"{k}_mA", r.mA, "f2"); put(f"{k}_mB", r.mB, "f2"); put(f"{k}_m", r.m, "f2")
        if r.modelo == "gamma":
            put(f"{k}_k", r.k, "f3")
        else:
            put(f"{k}_s2", r.sigma2, "f2" if r.sigma2 < 1000 else "int")
            put(f"{k}_mdd", r.dif_min_detectavel, "f2")
        put(f"{k}_W", r.W, "f3" if r.W < 10 else "f1")
        put(f"{k}_p", r.p_valor, "p")
        put(f"{k}_pwelch", r.p_Welch, "p")
        put(f"{k}_dif", r.dif, "f2"); put(f"{k}_ic_lo", r.ic_lo, "f2"); put(f"{k}_ic_hi", r.ic_hi, "f2")
        put(f"{k}_icw_lo", r.ic_Welch_lo, "f2"); put(f"{k}_icw_hi", r.ic_Welch_hi, "f2")
        put(f"{k}_rejeita", "rejeita" if r.W > CRIT else "não rejeita", "str")
        put(f"{k}_absdif", abs(r.dif), "f2")
        put(f"{k}_margem", r.margem_eq, "f1" if r.margem_eq >= 10 else "f0")
        put(f"{k}_ic90_lo", r.ic90_lo, "f2"); put(f"{k}_ic90_hi", r.ic90_hi, "f2")
        put(f"{k}_equiv", "sim" if r.equivalente else "não", "str")
        put(f"{k}_dif80", r.dif_80_poder, "f2" if r.dif_80_poder < 10 else "f0")
        put(f"{k}_dif80_rel", r.dif_80_poder / r.m, "pct0")
        if r.modelo == "gamma":
            put(f"{k}_Wklivre", r.W_k_livre, "f3" if r.W_k_livre < 10 else "f1")
            put(f"{k}_kklivre", r.k1_k_livre, "f3")
            put(f"{k}_pklivre", r.p_k_livre, "p")
    put("lrt_n_welch_concorda", int(((res.p_Welch < 0.05) == (res.W > CRIT)).sum()), "int")
    from lrt import MARGEM_RTT_MS, MARGEM_TPUT_FRAC  # noqa: E402
    put("eq_margem_rtt", MARGEM_RTT_MS, "f0"); put("eq_margem_tput", MARGEM_TPUT_FRAC, "pct0")
    s01 = res[res.A == "server01"]
    put("eq_s0102_n_equiv", int(s01.equivalente.sum()), "int")
    put("lrt_n_klivre_concorda", int(((res.p_k_livre < 0.05) == (res.W > CRIT))[res.modelo == "gamma"].sum()), "int")
    for (A, B), s in sen.groupby(["A", "B"]):
        k = f"sen_{TAG[A]}{TAG[B]}"
        for v, sv in s.groupby("variável"):
            put(f"{k}_{VTAG[v]}_Wmin", sv.W.min(), "f3" if sv.W.min() < 10 else "f1")
            put(f"{k}_{VTAG[v]}_Wmax", sv.W.max(), "f3" if sv.W.max() < 10 else "f1")
            put(f"{k}_{VTAG[v]}_pmin", sv.p_valor.min(), "p")
            put(f"{k}_{VTAG[v]}_decisoes", sv["decisão"].nunique(), "int")
            mom = sv[sv.escolha.str.startswith("k momentos")]
            if len(mom):
                put(f"{k}_{VTAG[v]}_kmom", mom.param.iloc[0], "f2")
        main_ = s[s["variável"].isin(["dl_mbps", "rtt_dl_ms"])]
        put(f"{k}_pmin_principal", main_.p_valor.min(), "f2")
    # k por grupo no par de contraste (de mle_estimates, todos os dados)
    t = pd.read_csv(TAB / "mle_estimates.csv")
    for c in ("client12", "client13"):
        put(f"lrt_k_{TAG[c]}_dl", t[(t.cliente == c) & (t["variável"] == "dl_mbps")].k.iloc[0], "f2")


def independencia(df):
    """Checagens da suposição IID: autocorrelação de defasagem 1 e teste pareado por cliente."""
    from scipy import stats  # noqa: E402

    def r1(x):
        x = pd.Series(x).dropna().to_numpy()
        return np.corrcoef(x[:-1], x[1:])[0, 1]

    cont = ["dl_mbps", "ul_mbps", "rtt_dl_ms", "rtt_ul_ms"]
    for c in SELECTED:
        d = df[df.client == c]  # já ordenado por timestamp em load_clean
        acs = {v: r1(d[v]) for v in cont}
        put(f"ac1_{TAG[c]}_maxabs", max(abs(a) for a in acs.values()), "f2")
        vmax = max(acs, key=lambda v: abs(acs[v]))
        n = int(d[vmax].notna().sum()); rho = acs[vmax]
        put(f"ac1_{TAG[c]}_banda", 2 / np.sqrt(n), "f2")
        put(f"ac1_{TAG[c]}_neff", n * (1 - rho) / (1 + rho), "int")
        put(f"ac1_{TAG[c]}_n", n, "int")
        put(f"ac1_{TAG[c]}_inflacao", (1 + rho) / (1 - rho), "f1")
        for v, a in acs.items():
            put(f"ac1_{TAG[c]}_{VTAG[v]}", a, "f2")
    # séries cliente-servidor nos servidores 01 e 02 (throughput de download)
    d = df[df.server.isin(["server01", "server02"])]
    ser = [(c, s_, r1(g.dl_mbps)) for (c, s_), g in d.groupby(["client", "server"], observed=True)]
    alto = [x for x in ser if x[2] > 0.5]
    put("ac1_s0102_n_series", len(ser), "int")
    put("ac1_s0102_dl_n_alto", len(alto), "int")
    put("ac1_s0102_dl_max", max(x[2] for x in ser), "f2")
    cl = sorted({f"do \\texttt{{{x[0]}}}" for x in alto})
    put("ac1_s0102_dl_clientes_alto", ", ".join(cl[:-1]) + " e " + cl[-1] if len(cl) > 1 else cl[0], "str")
    # teste t pareado: média por cliente em cada servidor (cliente como bloco)
    for v in cont:
        m = d.groupby(["client", "server"], observed=True)[v].mean().unstack()
        tt = stats.ttest_rel(m.server01, m.server02)
        put(f"par_s0102_{VTAG[v]}_p", tt.pvalue, "f3")
        ci = tt.confidence_interval(0.90)
        put(f"par_s0102_{VTAG[v]}_ic90_lo", ci.low, "f2"); put(f"par_s0102_{VTAG[v]}_ic90_hi", ci.high, "f2")
    put("par_s0102_n", len(m), "int")


def export():
    OUT_JSON.write_text(json.dumps({k: v for k, (v, _) in F.items()}, indent=1, ensure_ascii=False))
    lines = ["% Gerado por src/numeros.py: NÃO EDITAR À MÃO.",
             "\\makeatletter",
             "\\newcommand{\\val}[1]{\\@ifundefined{nv@#1}{\\textbf{??#1??}\\PackageWarning{numeros}{Valor indefinido: #1}}{\\@nameuse{nv@#1}}}"]
    for k, (v, f) in sorted(F.items()):
        lines.append(f"\\@namedef{{nv@{k}}}{{{fmt(v, f)}}}")
    lines.append("\\makeatother")
    OUT_TEX.write_text("\n".join(lines) + "\n")
    w = max(map(len, F))
    for k, (v, f) in sorted(F.items()):
        print(f"{k:{w}s}  {fmt(v, f)}")
    print(f"\n{len(F)} valores -> {OUT_TEX.relative_to(ROOT)}")


def main():
    raw, df = load_raw(), load_clean()
    dataset(raw, df); grupos(df); perfil(df); selecao(df)
    mle_facts(df); bayes_facts(df); lrt_facts(); independencia(df)
    put("nt_sugerido", N_T, "int")
    put("limiar_zero_frac", 0.5 / N_T, "pct2")  # round(n_t * f) = 0  <=>  f < 0,5/n_t
    export()


if __name__ == "__main__":
    main()
