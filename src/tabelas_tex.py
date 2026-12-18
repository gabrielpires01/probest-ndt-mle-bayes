"""Gera as tabelas LaTeX do relatório a partir das tabelas CSV (nenhum valor é digitado à mão).

Saída: relatorio/tabelas/*.tex, incluídas com \\input no texto.
  servidores.tex    perfil por servidor (Seção 3)
  perfil.tex        perfil por cliente (Seção 3, table*)
  par.tex           estatísticas dos dois clientes escolhidos (Seção 3)
  ap_<var>.tex      tabelas completas por cliente e por servidor (Apêndice A)
Perda: apresentada em % (média, mediana, dp e quantis x100; variância x1e4).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SELECTED, TAB  # noqa: E402
from load import ROOT, VARS, load_clean  # noqa: E402
from numeros import MIN_TESTES_SEMANA, fmt  # noqa: E402

OUT = ROOT / "relatorio" / "tabelas"
NOME = {"dl_mbps": "Throughput de download (Mbps)", "ul_mbps": "Throughput de upload (Mbps)",
        "rtt_dl_ms": "RTT de download (ms)", "rtt_ul_ms": "RTT de upload (ms)", "loss": "Perda de pacotes (\\%)"}
CURTO = {"dl_mbps": "Tput dl", "ul_mbps": "Tput ul", "rtt_dl_ms": "RTT dl", "rtt_ul_ms": "RTT ul",
         "loss": "Perda"}


def f(x, d):
    return "--" if pd.isna(x) else fmt(float(x), f"f{d}")


def tex_table(header, rows, spec, caption, label, star=False, size="\\footnotesize", sep="4pt", pos="t"):
    env = "table*" if star else "table"
    out = [f"\\begin{{{env}}}[{pos}]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
           f"\\setlength{{\\tabcolsep}}{{{sep}}}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
           " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        out.append("\\midrule" if r == "MID" else " & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]
    return "\n".join(out) + "\n"


def servidores(df):
    g = df.groupby("server", observed=True)
    t = pd.DataFrame({"n": g.size(), "rtt_med": g.rtt_dl_ms.median(), "rtt_p90": g.rtt_dl_ms.quantile(0.9),
                      "dl_med": g.dl_mbps.median(), "dl_p10": g.dl_mbps.quantile(0.1),
                      "loss": 100 * g.loss.mean()})
    rows = [[s.replace("server", "s"), fmt(r.n, "int"), f(r.rtt_med, 0), f(r.rtt_p90, 0), f(r.dl_med, 0),
             f(r.dl_p10, 0), f(r.loss, 2)] for s, r in t.iterrows()]
    return tex_table(["Servidor", "$n$", "RTT", "RTT p90", "Tput", "Tput p10", "Perda"], rows,
                     "@{}lrrrrrr@{}",
                     "Perfil por servidor, com todos os clientes juntos: mediana e p90 do RTT de download (ms), "
                     "mediana e p10 do throughput (Tput) de download (Mbps) e perda média (\\%); s$XX$ = server$XX$. Os servidores 01--03 e 04--06 formam dois "
                     "grupos homogêneos.", "tab:servidores", size="\\scriptsize", sep="3.5pt")


def perfil():
    t = pd.read_csv(TAB / "perfil_clientes.csv", index_col=0)
    rows = []
    for c, r in t.iterrows():
        rows.append([c.replace("client", "c"), f(r.dl_med, 0), f(r.ul_med, 0), f(r.rtt_med, 0), f(r.rtt_p90, 0),
                     f(100 * r.perda_media, 2), f(r.rtt_prox, 0), f(r.rtt_dist, 0), f(r.rtt_s07, 0),
                     " / ".join(f(r[f"dl_sem{w}"], 0) + ("*" if 0 < r[f"n_sem{w}"] < MIN_TESTES_SEMANA else "")
                                for w in range(1, 5))])
    return tex_table(["Cliente", "Tput dl", "Tput ul", "RTT", "RTT p90", "Perda", "RTT 01--03", "RTT 04--06",
                      "RTT s07", "Tput dl por semana"], rows, "@{}lrrrrrrrrl@{}",
                     "Perfil por cliente (c$XX$ = client$XX$; s07 = server07): medianas de throughput (Mbps) e RTT de download (ms), p90 do RTT, "
                     "perda média (\\%), RTT mediano em cada grupo de servidores e mediana semanal do "
                     "throughput de download (dias 1--7, 8--14, 15--21 e 22--30; -- indica semana sem testes e * "
                     f"semana com menos de {MIN_TESTES_SEMANA} testes).",
                     "tab:perfil", star=True)


def par(df):
    rows = []
    for v in VARS:
        for c in SELECTED:
            x = df.loc[df.client == c, v].dropna()
            s = 100 if v == "loss" else 1
            lo = v in ("dl_mbps", "ul_mbps")
            q1, q2 = (x.quantile(0.05), x.quantile(0.01)) if lo else (x.quantile(0.95), x.quantile(0.99))
            d = 3 if v == "loss" else (1 if v.startswith("rtt") else 0)
            rows.append([CURTO[v] if c == SELECTED[0] else "", c.replace("client", "c"), f(s * x.mean(), d),
                         f(s * x.median(), d), f(s * x.std(), d), f(x.std() / x.mean(), 2),
                         f(s * q1, d), f(s * q2, d)])
        if v != "loss":
            rows.append("MID")
    return tex_table(["Variável", "", "Média", "Mediana", "DP", "CV", "p05 | p95", "p01 | p99"], rows,
                     "@{}llrrrrrr@{}",
                     "Estatísticas dos dois clientes escolhidos (c13 = client13, c12 = client12; DP = desvio padrão; throughput em Mbps, RTT em ms, perda em \\%). "
                     "Os quantis olham a cauda ruim de cada "
                     "variável: a inferior (p05, p01) no throughput e a superior (p95, p99) no RTT e na perda.",
                     "tab:par", size="\\scriptsize", sep="2.5pt")


def sig(x, n=4):
    """n algarismos significativos, vírgula decimal."""
    x = float(x)
    if x == 0 or not np.isfinite(x):
        return f(x, 0)
    d = max(0, n - 1 - int(np.floor(np.log10(abs(x)))))
    return f(x, d)


VSHORT = {"dl_mbps": "Tput dl", "ul_mbps": "Tput ul", "rtt_dl_ms": "RTT dl", "rtt_ul_ms": "RTT ul", "loss": "Perda"}


def mle_tab():
    t = pd.read_csv(TAB / "mle_estimates.csv")
    rows, last = [], None
    for _, r in t.iterrows():
        if last and r.cliente != last:
            rows.append("MID")
        last = r.cliente
        if r.modelo == "Gamma":
            e1, e2 = f"$\\hat k={sig(r.k)}$", f"$\\hat\\beta={sig(r.beta)}$"
        elif r.modelo == "Normal":
            e1, e2 = f"$\\hat\\mu={sig(r.mu)}$", f"$\\hat\\sigma^2={sig(r.sigma2)}$"
        else:
            e1, e2 = f"$\\hat p={sig(r.p)}$", ""
        rows.append([r.cliente.replace("client", "c"), VSHORT[r["variável"]], e1, e2,
                     sig(r["média_modelo"]), f(r["razão_var obs/modelo"], 2),
                     "--" if pd.isna(r.KS_D) else f(r.KS_D, 2)])
    # o cabeçalho "Estimativas MLE" ocupa as duas colunas de estimativa
    return tex_table(["", "Var.", "\\multicolumn{2}{l}{Estimativas MLE}", "Média", "$V_o/V_m$", "$D$"], rows,
                     "@{}llllrrr@{}",
                     "Estimativas MLE com todos os dados de cada cliente: Gamma no throughput, Normal no RTT e "
                     "Binomial na perda. $\\beta$ em Mbps$^{-1}$, $\\mu$ em ms, "
                     "$\\sigma^2$ em ms$^2$; na perda, a média é em perdas por 1000 pacotes. $V_o/V_m$ é a variância "
                     "observada dividida pela variância do modelo ajustado, e $D$ é a estatística de "
                     "Kolmogorov--Smirnov (KS), a maior distância vertical entre a função de distribuição "
                     "empírica e a do modelo.", "tab:mle", size="\\scriptsize", sep="3pt")


def bayes_tab():
    t = pd.read_csv(TAB / "bayes_principal.csv")
    rows, last = [], None
    for _, r in t.iterrows():
        if last and r.cliente != last:
            rows.append("MID")
        last = r.cliente
        if r.modelo == "normal":
            post = f"$\\mu\\sim N({sig(r.mun)};\\,{sig(r.tnsq, 3)})$"
            fixo = f"$\\sigma^2={sig(r.sigma2)}$"
        elif r.modelo == "gamma":
            post = f"$\\beta\\sim\\mathrm{{Gamma}}({sig(r.an, 5)};\\,{sig(r.bn, 5)})$"
            fixo = f"$k={sig(r.k)}$"
        else:
            post = f"$p\\sim\\mathrm{{Beta}}({sig(r.an, 5)};\\,{sig(r.bn, 5)})$"
            fixo = f"$n_t={fmt(r.n_t, 'int')}$"
        rows.append([r.cliente.replace("client", "c"), VSHORT[r["variável"]], fixo, post, sig(r.E_pred),
                     sig(r.media_teste), sig(r.Var_pred, 3), sig(r.var_teste, 3), fmt(r.cobertura_IC95_pred, "pct1")])
    return tex_table(["", "Var.", "Fixo (treino)", "Posterior", "$E$ pred.", "Média teste", "Var pred.",
                      "Var teste", "Cobertura"], rows, "@{}llllrrrrr@{}",
                     "Inferência Bayesiana com a prior principal: parâmetro fixo da verossimilhança (estimado no "
                     "treino), posterior, média e variância da preditiva contra a média e a variância dos dados "
                     "de teste, e fração dos testes dentro do intervalo preditivo de 95\\%. Throughput em Mbps, "
                     "RTT em ms, perda em pacotes perdidos por 1000.", "tab:bayes", star=True)


def mle_bayes_tab():
    t = pd.read_csv(TAB / "bayes_sensibilidade_prior.csv")
    rows, last = [], None
    PAR = {"normal": "$\\mu$", "gamma": "$\\beta$", "binomial": "$p$"}
    for c in SELECTED:
      for v in VARS:  # noqa: E111
        g = t[(t.cliente == c) & (t["variável"] == v)].set_index("prior")
        if last and c != last:
            rows.append("MID")
        last = c
        r = g.loc["principal"]
        w = (r.a0 / r.an if r.modelo == "gamma" else r.tnsq / r.t0sq if r.modelo == "normal"
             else (r.a0 + r.b0) / (r.an + r.bn))
        rows.append([c.replace("client", "c"), f"{VSHORT[v]} ({PAR[r.modelo]})", sig(r.theta_MLE_treino, 6),
                     sig(r["E[theta|dados]"], 6), fmt(w, "sci2"), fmt(r["dif_rel_%"] / 100, "pct3"),
                     fmt(g.loc["vaga", "dif_rel_%"] / 100, "pct3"), fmt(g.loc["empirica", "dif_rel_%"] / 100, "pct3"),
                     fmt(g.loc["forte", "dif_rel_%"] / 100, "pct1"),
                     fmt(g.loc["forte", "cobertura_IC95_pred"], "pct1")])
    return tex_table(["", "Parâmetro", "$\\hat\\theta_{\\mathrm{MLE}}$", "$E[\\theta\\mid r]$",
                      "Peso da prior", "Dif. principal", "Dif. vaga", "Dif. empírica", "Dif. forte", "Cob. forte"],
                     rows, "@{}llrrrrrrrr@{}",
                     "MLE no treino contra a média da posterior com a prior principal, e diferença relativa "
                     "$(E[\\theta\\mid r]-\\hat\\theta_{\\mathrm{MLE}})/\\hat\\theta_{\\mathrm{MLE}}$ "
                     "com cada prior. O peso da prior é a fração da posterior que vem dela "
                     "($\\tau_n^2/\\tau_0^2$, $(a_0+b_0)/(a_n+b_n)$ ou $a_0/a_n$). A última coluna é a "
                     "cobertura do intervalo preditivo de 95\\% com a prior forte.", "tab:mle-bayes",
                     star=True)


def nt_tab():
    t = pd.read_csv(TAB / "bayes_sensibilidade_nt.csv")
    rows, last = [], None
    for _, r in t.iterrows():
        if last and r.cliente != last:
            rows.append("MID")
        last = r.cliente
        rows.append([r.cliente.replace("client", "c"), fmt(r.n_t, "int"), sig(r.dp_p, 2), sig(r.dp_frac_pred, 2),
                     sig(r.dp_frac_teste, 2) if r.dp_frac_teste > 0 else "0", fmt(r.cobertura_IC95, "pct1")])
    return tex_table(["", "$n_t$", "DP de $p\\mid D$", "DP pred.", "DP teste", "Cobertura"], rows,
                     "@{}lrrrrr@{}",
                     "Sensibilidade da perda ao número de pacotes $n_t$ (prior uniforme): desvio padrão da "
                     "posterior de $p$, desvio padrão preditivo e observado da fração de perda no teste, e "
                     "cobertura do intervalo preditivo de 95\\%.", "tab:nt", size="\\scriptsize")


def lrt_tab():
    t = pd.read_csv(TAB / "lrt_resultados.csv")
    rows, last = [], None
    UN = {"dl_mbps": "Mbps", "ul_mbps": "Mbps", "rtt_dl_ms": "ms", "rtt_ul_ms": "ms"}
    for _, r in t.iterrows():
        par = f"{r.A.replace('server', 's').replace('client', 'c')} $\\times$ {r.B.replace('server', 's').replace('client', 'c')}"
        if last and par != last:
            rows.append("MID")
        last = par
        fixo = f"$k={sig(r.k)}$" if r.modelo == "gamma" else f"$\\sigma^2={sig(r.sigma2)}$"
        pv = fmt(r.p_valor, "f3") if r.p_valor >= 1e-3 else (fmt(r.p_valor, "sci1") if r.p_valor > 0 else "$<10^{-300}$")
        nome = VSHORT[r["variável"]] + ("" if r.principal else "$^\\dagger$")
        rows.append([par, nome, f"{r.nA} / {r.nB}", f"{sig(r.mA)} / {sig(r.mB)}", fixo, sig(r.W, 3), pv,
                     "rejeita" if r.W > r.chi2_crit else "não rejeita",
                     f"{sig(r.dif, 3)} [{sig(r.ic_lo, 3)}; {sig(r.ic_hi, 3)}] {UN[r['variável']]}"])
    return tex_table(["Par", "Var.", "$n_A$ / $n_B$", "$\\bar Y_A$ / $\\bar Y_B$", "Fixo", "$W_{\\mathrm{obs}}$",
                      "$p$-valor", "$H_0$", "$\\bar Y_A-\\bar Y_B$ [IC 95\\%]"], rows, "@{}llrrlrrll@{}",
                     "Testes de razão de verossimilhança com $\\alpha=0{,}05$ (valor crítico "
                     "$\\chi^2_{1;0,95}=" + fmt(float(t.chi2_crit.iloc[0]), "f3") + "$). $k$ e $\\sigma^2$ são os MLE na "
                     "amostra conjunta dos dois grupos. A última coluna traz a diferença de médias com o intervalo "
                     "de confiança (IC) de 95\\% do mesmo modelo. $^\\dagger$Upload: complemento aos testes "
                     "pedidos no enunciado.", "tab:lrt", star=True, size="\\footnotesize", sep="3.5pt")


def apendice():
    out = {}
    for v in VARS:
        blocks = []
        for by in ("client", "server"):
            t = pd.read_csv(TAB / f"desc_{v}_by_{by}.csv", index_col=0)
            qcols = [c for c in t.columns if c.startswith("p") and c != "p50"]
            s = 100 if v == "loss" else 1
            d = 3 if v == "loss" else (1 if v.startswith("rtt") else 1)
            rows = []
            for e, r in t.iterrows():
                if e == "TODOS":
                    rows.append("MID")
                row = [e, fmt(r.n, "int"), f(s * r["média"], d), f(s * r.mediana, d),
                       f(s * s * r["variância"], 1 if v != "loss" else 3), f(s * r["desvio padrão"], d),
                       f(r.CV, 2)] + [f(s * r[q], d) for q in qcols]
                if v == "loss":
                    row.append(f(r["% zeros"], 1))
                rows.append(row)
            head = ["Cliente" if by == "client" else "Servidor", "$n$", "Média", "Mediana", "Variância", "DP",
                    "CV"] + qcols + (["\\% zeros"] if v == "loss" else [])
            blocks.append(tex_table(head, rows, "@{}l" + "r" * (len(head) - 1) + "@{}",
                                    f"{NOME[v]} por {'cliente' if by == 'client' else 'servidor'}."
                                    + (" Variância em \\%$^2$." if v == "loss" else ""),
                                    f"tab:ap_{v}_{by}", size="\\small", pos="H"))
        out[v] = "\n".join(blocks)
    return out


def main():
    df = load_clean()
    OUT.mkdir(parents=True, exist_ok=True)
    hdr = "% Gerado por src/tabelas_tex.py: NÃO EDITAR À MÃO.\n"
    (OUT / "servidores.tex").write_text(hdr + servidores(df))
    (OUT / "perfil.tex").write_text(hdr + perfil())
    (OUT / "par.tex").write_text(hdr + par(df))
    (OUT / "mle.tex").write_text(hdr + mle_tab())
    (OUT / "bayes.tex").write_text(hdr + bayes_tab())
    (OUT / "mle_bayes.tex").write_text(hdr + mle_bayes_tab())
    (OUT / "nt.tex").write_text(hdr + nt_tab())
    (OUT / "lrt.tex").write_text(hdr + lrt_tab())
    for v, s in apendice().items():
        (OUT / f"ap_{v}.tex").write_text(hdr + s)
    print("tabelas:", sorted(p.name for p in OUT.glob("*.tex")))


if __name__ == "__main__":
    main()
