"""Passo 11 (Parte 2): testes de razão de verossimilhança (Seção 6).

Pares (aprovados): server01 x server02 (principal: servidores que parecem réplicas)
                   client12 x client13 (contraste: diferença evidente)
Variáveis: throughput de download (Gamma) e RTT de download (Normal); o upload é
reportado como complemento.

Parâmetros "conhecidos" (D12, confirmado):
  k      = MLE da Gamma na amostra conjunta A u B
  sigma2 = MLE da variância comum sob H1: [S(yA-yA_bar)^2 + S(yB-yB_bar)^2] / (nA+nB)

Estatísticas (fórmulas fechadas do enunciado):
  Gamma : W = 2k [ nA log(Y/YA) + nB log(Y/YB) ]
  Normal: W = (1/sigma2) * nA nB/(nA+nB) * (YA - YB)^2
Equivalência (TOST, dois testes unilaterais, alfa = 0,05): os grupos são declarados equivalentes
se o IC de 90% da diferença de médias (mesmo erro padrão do modelo) cabe em [-margem, +margem].
Margens fixadas antes de olhar o resultado: 1 ms no RTT e 5% da média conjunta no throughput.
Poder: diferença verdadeira detectada com 80% de poder = (z_0,975 + z_0,80) * erro padrão.
Robustez (Gamma): LRT com k livre, estimado por MLE sob H0 e sob H1 (k perfilado), em vez de fixo.
Verificação: W também é calculado como 2[l1(theta1_hat) - l0(theta0_hat)] com a
log-verossimilhança completa (scipy.stats.logpdf), que deve coincidir.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FULL_W, SHORT, TAB, TEXT, TEXT2, plt, save, style  # noqa: E402
from load import LABELS, load_clean  # noqa: E402
from mle import gamma_mle  # noqa: E402

ALPHA = 0.05
CRIT = stats.chi2.ppf(1 - ALPHA, df=1)
Z95 = stats.norm.ppf(0.975)  # note: Z95**2 == CRIT (W = z^2 com 1 g.l.)
Z90 = stats.norm.ppf(0.95)   # IC 90% bilateral <-> TOST com alfa = 0,05
Z_PODER = Z95 + stats.norm.ppf(0.80)
MARGEM_RTT_MS = 1.0
MARGEM_TPUT_FRAC = 0.05
PAIRS = [("server", "server01", "server02"), ("client", "client12", "client13")]
PAIR_COLOR = {"server01": "#00b894", "server02": "#6a4ce2",
              "client13": "#257de0", "client12": "#f47230"}


def lrt_gamma(a, b, k=None):
    y = np.concatenate([a, b])
    if k is None:
        k, _ = gamma_mle(y)
    nA, nB, n = len(a), len(b), len(y)
    YA, YB, Y = a.mean(), b.mean(), y.mean()
    W = 2 * k * (nA * np.log(Y / YA) + nB * np.log(Y / YB))
    # verificação pela log-verossimilhança completa (rate beta = k/média)
    l1 = (stats.gamma.logpdf(a, k, scale=YA / k).sum() + stats.gamma.logpdf(b, k, scale=YB / k).sum())
    l0 = stats.gamma.logpdf(y, k, scale=Y / k).sum()
    # IC 95% (Wald) para mu_A - mu_B: sob o modelo, Var(Ybar_g) = mu_g^2 / (n_g k)
    se = np.sqrt(YA ** 2 / (nA * k) + YB ** 2 / (nB * k))
    return dict(nA=nA, nB=nB, mA=YA, mB=YB, m=Y, k=k, W=W, W_loglik=2 * (l1 - l0),
                dif=YA - YB, ic_lo=YA - YB - Z95 * se, ic_hi=YA - YB + Z95 * se,
                **equivalencia(YA - YB, se, MARGEM_TPUT_FRAC * Y))


def lrt_gamma_k_livre(a, b):
    """LRT com k também livre: k_0 = MLE conjunto sob H0; k_1 = MLE do k comum sob H1 (perfilado)."""
    from scipy import optimize
    y = np.concatenate([a, b])
    k0 = gamma_mle(y)[0]
    l0 = stats.gamma.logpdf(y, k0, scale=y.mean() / k0).sum()

    def nll1(lk):
        k = np.exp(lk)
        return -(stats.gamma.logpdf(a, k, scale=a.mean() / k).sum() + stats.gamma.logpdf(b, k, scale=b.mean() / k).sum())
    r = optimize.minimize_scalar(nll1, bounds=(np.log(k0) - 5, np.log(k0) + 5), method="bounded",
                                 options={"xatol": 1e-10})
    return dict(k0=k0, k1=float(np.exp(r.x)), W=2 * (-r.fun - l0))


def equivalencia(dif, se, margem):
    lo, hi = dif - Z90 * se, dif + Z90 * se
    return dict(margem_eq=margem, ic90_lo=lo, ic90_hi=hi, equivalente=bool(-margem < lo and hi < margem),
                dif_80_poder=Z_PODER * se)


def lrt_normal(a, b, s2=None):
    y = np.concatenate([a, b])
    nA, nB = len(a), len(b)
    if s2 is None:
        s2 = (((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / (nA + nB)
    W = (nA * nB / (nA + nB)) * (a.mean() - b.mean()) ** 2 / s2
    sd = np.sqrt(s2)
    l1 = stats.norm.logpdf(a, a.mean(), sd).sum() + stats.norm.logpdf(b, b.mean(), sd).sum()
    l0 = stats.norm.logpdf(y, y.mean(), sd).sum()
    # menor diferença de médias que o teste rejeitaria (com estes n e sigma2)
    mdd = np.sqrt(CRIT * s2 * (1 / nA + 1 / nB))
    # IC 95% para mu_A - mu_B com sigma2 conhecido: dif +- z * sqrt(sigma2 (1/nA + 1/nB))
    se = np.sqrt(s2 * (1 / nA + 1 / nB))
    dif = a.mean() - b.mean()
    return dict(nA=nA, nB=nB, mA=a.mean(), mB=b.mean(), m=y.mean(), sigma2=s2, W=W,
                W_loglik=2 * (l1 - l0), dif_min_detectavel=mdd,
                dif=dif, ic_lo=dif - Z95 * se, ic_hi=dif + Z95 * se,
                **equivalencia(dif, se, MARGEM_RTT_MS))


def decide(r):
    r["chi2_crit"] = CRIT
    r["p_valor"] = stats.chi2.sf(r["W"], 1)
    r["decisão"] = "rejeita H0" if r["W"] > CRIT else "não rejeita H0"
    return r


def get(df, col, g, v):
    return df.loc[df[col] == g, v].dropna().to_numpy()


def main():
    style()
    df = load_clean()
    rows, sens = [], []
    for col, A, B in PAIRS:
        for v, model in [("dl_mbps", "gamma"), ("rtt_dl_ms", "normal"),
                         ("ul_mbps", "gamma"), ("rtt_ul_ms", "normal")]:
            a, b = get(df, col, A, v), get(df, col, B, v)
            r = lrt_gamma(a, b) if model == "gamma" else lrt_normal(a, b)
            r = decide(r)
            if model == "gamma":
                kl = lrt_gamma_k_livre(a, b)
                r["W_k_livre"], r["k1_k_livre"] = kl["W"], kl["k1"]
                r["p_k_livre"] = stats.chi2.sf(kl["W"], 1)
            r["check_W"] = abs(r["W"] - r["W_loglik"]) / max(1.0, r["W"])  # antes de arredondar no CSV
            # robustez: Welch t (não supõe variâncias iguais nem o modelo paramétrico)
            welch = stats.ttest_ind(a, b, equal_var=False)
            r["p_Welch"] = welch.pvalue
            ci = welch.confidence_interval(0.95)
            r["ic_Welch_lo"], r["ic_Welch_hi"] = ci.low, ci.high
            rows.append({"A": A, "B": B, "variável": v, "modelo": model,
                         "principal": v in ("dl_mbps", "rtt_dl_ms"), **r})
            # sensibilidade à escolha do parâmetro "conhecido"
            if model == "gamma":
                y = np.concatenate([a, b])
                alts = {"k MLE conjunto (D12)": gamma_mle(y)[0],
                        "k MLE só de A": gamma_mle(a)[0], "k MLE só de B": gamma_mle(b)[0],
                        "k momentos (ȳ²/s²)": y.mean() ** 2 / y.var()}
                for name, kk in alts.items():
                    s = decide(lrt_gamma(a, b, k=kk))
                    sens.append({"A": A, "B": B, "variável": v, "escolha": name, "param": kk,
                                 "W": s["W"], "p_valor": s["p_valor"], "decisão": s["decisão"]})
            else:
                y = np.concatenate([a, b])
                alts = {"σ² comum sob H1 (D12)": None, "σ² total sob H0": y.var(),
                        "σ² só de A": a.var(), "σ² só de B": b.var()}
                for name, ss in alts.items():
                    s = decide(lrt_normal(a, b, s2=ss))
                    sens.append({"A": A, "B": B, "variável": v, "escolha": name, "param": s["sigma2"],
                                 "W": s["W"], "p_valor": s["p_valor"], "decisão": s["decisão"]})
    res = pd.DataFrame(rows)
    sen = pd.DataFrame(sens)
    res.to_csv(TAB / "lrt_resultados.csv", index=False, float_format="%.8g")
    sen.to_csv(TAB / "lrt_sensibilidade.csv", index=False, float_format="%.8g")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    f = lambda z: f"{z:.6g}"  # noqa: E731
    print(f"chi2_1 crítico (alpha={ALPHA}) = {CRIT:.4f}\n")
    print(res.to_string(float_format=f))
    print("\nmax |W - W_loglik| / max(1, W) =",
          float((abs(res.W - res.W_loglik) / np.maximum(1, res.W)).max()))
    print("\n=== Sensibilidade ao parâmetro conhecido ===")
    print(sen.to_string(float_format=f))
    figure(df)


def figure(df):
    """Distribuições dos dois pares nas variáveis testadas (ECDF: compara posição e forma)."""
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.6))
    for i, (col, A, B) in enumerate(PAIRS):
        for j, v in enumerate(["dl_mbps", "rtt_dl_ms"]):
            ax = axes[i, j]
            for g in (A, B):
                x = np.sort(get(df, col, g, v))
                lab = f"{g} (n={len(x)}, média={x.mean():.1f})".replace(".", ",")
                ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=PAIR_COLOR[g], lw=1.2, label=lab)
            if v == "rtt_dl_ms":
                ax.set_xscale("log")
            ax.set_xlabel(SHORT[v] + (", escala log" if v == "rtt_dl_ms" else ""))
            ax.set_ylabel("FDA empírica")
            ax.legend(loc=[["upper left", "lower right"], ["upper left", "lower right"]][i][j], handlelength=1.2)
            ax.set_title(f"{A} × {B}", color=TEXT)
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save(fig, "lrt_ecdf")


if __name__ == "__main__":
    main()
