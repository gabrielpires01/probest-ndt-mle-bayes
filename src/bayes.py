"""Passos 9 e 10: inferência Bayesiana conjugada (Seção 3.3 / Seção 4) e MLE vs Bayes.

Split (D9): cronológico por cliente e variável -> primeiros 70% dos testes = treino.
Parâmetros "conhecidos" da likelihood (D10): sigma^2 (Normal) e k (Gamma) = MLE no TREINO.

Modelos e fórmulas (numeração do enunciado):
  RTT   r_i|mu ~ N(mu, s2), mu ~ N(mu0, t0^2)
        tn^2 = (1/t0^2 + n/s2)^-1                       (4)
        mun  = tn^2 (mu0/t0^2 + n rbar/s2)              (5)
        R_novo|r ~ N(mun, s2 + tn^2)                    (6)
  Perda X_t|p ~ Bin(n_t, p), p ~ Beta(a0, b0)
        an = a0 + x_tot, bn = b0 + n_tot - x_tot        (10)(11)
        X_novo|D ~ BetaBin(n*, an, bn)                  (12)
        E = n* an/(an+bn); Var = n* an bn (an+bn+n*)/((an+bn)^2 (an+bn+1))   (13)(14)
  Tput  y_i|beta ~ Gamma(k, beta), beta ~ Gamma(a0, b0) (rate)
        an = a0 + n k, bn = b0 + sum y                  (20)(21)
        Y_novo|y ~ BetaPrime(k, an) * bn                (23)
        E = k bn/(an-1); Var = k (k+an-1) bn^2 / ((an-1)^2 (an-2))          (24)(25)

Priors (D11), quatro por modelo:
  vaga      : quase sem informação
  principal : fracamente informativa (a usada no relatório)
  empirica  : Bayes empírico entre clientes: média E variância das médias dos OUTROS 12 clientes
              (a variância da prior é a heterogeneidade entre clientes, por momentos)
  forte     : centrada nos outros 12 clientes, mas com peso igual ao do treino
              (n0 = n_treino pseudo-observações, como se fossem a mesma população)
              -> mostra o efeito de uma prior errada com peso grande.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COLOR, FULL_W, SELECTED, SHORT, TAB, TEXT, TEXT2, plt, save, style  # noqa: E402
from load import LABELS, VARS, load_clean  # noqa: E402
from mle import MODEL, N_T, gamma_mle, loss_counts, normal_mle  # noqa: E402

TRAIN_FRAC = 0.70


def split(df, c, v):
    d = df.loc[df.client == c, ["timestamp", v]].dropna().sort_values("timestamp", kind="stable")
    n_tr = int(np.floor(TRAIN_FRAC * len(d)))
    return d.iloc[:n_tr], d.iloc[n_tr:]


# ------------------------------------------------------------------ priors
def priors(model, n_tr, k=None, s2=None, others=None, cmeans=None):
    """others = vetor da variável nos outros 12 clientes (prior forte);
    cmeans = média da variável em cada um dos outros 12 clientes (prior empírica; omitida se None)."""
    if model == "normal":
        P = {
            "vaga": dict(mu0=0.0, t0sq=1e8),
            "principal": dict(mu0=50.0, t0sq=100.0 ** 2),
            "forte": dict(mu0=float(np.mean(others)), t0sq=s2 / n_tr),
        }
        if cmeans is not None:
            P["empirica"] = dict(mu0=float(np.mean(cmeans)), t0sq=float(np.var(cmeans, ddof=1)))
        return P
    if model == "binomial":
        m = float(np.mean(others))  # perda média (fração) dos outros clientes
        w = n_tr * N_T               # força = n_tot do treino
        P = {
            "vaga": dict(a0=0.5, b0=0.5),        # Jeffreys
            "principal": dict(a0=1.0, b0=1.0),   # uniforme
            "forte": dict(a0=m * w, b0=(1 - m) * w),
        }
        if cmeans is not None:  # Beta com a média e a variância das perdas médias dos clientes
            mc, vc = float(np.mean(cmeans)), float(np.var(cmeans, ddof=1))
            soma = mc * (1 - mc) / vc - 1
            P["empirica"] = dict(a0=mc * soma, b0=(1 - mc) * soma)
        return P
    # gamma: prior no rate beta. E[k/beta] = k b0/(a0-1).
    m = float(np.mean(others))
    P = {
        "vaga": dict(a0=1e-3, b0=1e-3),
        "principal": dict(a0=2.0, b0=50.0 / k),          # E[média] = k*b0/(a0-1) = 50 Mbps
        "forte": dict(a0=n_tr * k, b0=n_tr * m),         # n_tr pseudo-obs. com média m
    }
    if cmeans is not None:  # Gamma nos rates beta_c = k / média_c dos outros clientes, por momentos
        bc = k / np.asarray(cmeans, float)
        mb, vb = float(np.mean(bc)), float(np.var(bc, ddof=1))
        P["empirica"] = dict(a0=mb ** 2 / vb, b0=mb / vb)
    return P


# ------------------------------------------------------------------ atualizações
def post_normal(r, s2, mu0, t0sq):
    n = len(r)
    tnsq = 1.0 / (1.0 / t0sq + n / s2)
    mun = tnsq * (mu0 / t0sq + n * np.mean(r) / s2)
    return dict(mun=mun, tnsq=tnsq, E_theta=mun, pred=stats.norm(mun, np.sqrt(s2 + tnsq)),
                E_pred=mun, V_pred=s2 + tnsq)


def post_binom(xc, a0, b0, n_t=N_T, n_star=N_T):
    xtot, ntot = int(xc.sum()), n_t * len(xc)
    an, bn = a0 + xtot, b0 + ntot - xtot
    E = n_star * an / (an + bn)
    V = n_star * an * bn * (an + bn + n_star) / ((an + bn) ** 2 * (an + bn + 1))
    return dict(an=an, bn=bn, xtot=xtot, ntot=ntot, E_theta=an / (an + bn),
                pred=stats.betabinom(n_star, an, bn), E_pred=E, V_pred=V)


def post_gamma(y, k, a0, b0):
    an, bn = a0 + len(y) * k, b0 + float(np.sum(y))
    E = k * bn / (an - 1) if an > 1 else np.inf
    V = k * (k + an - 1) * bn ** 2 / ((an - 1) ** 2 * (an - 2)) if an > 2 else np.inf
    return dict(an=an, bn=bn, E_theta=an / bn, V_theta=an / bn ** 2,
                pred=stats.betaprime(k, an, scale=bn), E_pred=E, V_pred=V)


# ------------------------------------------------------------------ verificações
def check_normal_grid(r, s2, mu0, t0sq, post):
    g = np.linspace(post["mun"] - 12 * np.sqrt(post["tnsq"]), post["mun"] + 12 * np.sqrt(post["tnsq"]), 20001)
    lp = stats.norm.logpdf(g, mu0, np.sqrt(t0sq)) - len(r) * (g - np.mean(r)) ** 2 / (2 * s2)
    w = np.exp(lp - lp.max()); w /= w.sum()
    m = (w * g).sum(); v = (w * (g - m) ** 2).sum()
    return abs(m - post["mun"]) / np.sqrt(post["tnsq"]), abs(v / post["tnsq"] - 1)


def check_pred_mc(post, model, k=None, s2=None, n_star=N_T, rng=None, size=400_000):
    if model == "normal":
        th = rng.normal(post["mun"], np.sqrt(post["tnsq"]), size)
        y = rng.normal(th, np.sqrt(s2))
    elif model == "binomial":
        th = rng.beta(post["an"], post["bn"], size)
        y = rng.binomial(n_star, th)
    else:
        th = rng.gamma(post["an"], 1 / post["bn"], size)
        y = rng.gamma(k, 1 / th)
    return abs(y.mean() / post["E_pred"] - 1), abs(y.var() / post["V_pred"] - 1)


# ------------------------------------------------------------------ principal
def run(df, rng):
    res, sens, checks, figdata = [], [], [], {}
    for c in SELECTED:
        for v in VARS:
            model = MODEL[v]
            tr, te = split(df, c, v)
            ytr, yte = tr[v].to_numpy(), te[v].to_numpy()
            others = df.loc[df.client != c, v].dropna().to_numpy()
            od = df.loc[df.client != c, ["client", v]].dropna()
            if model == "binomial":  # perda média de cada cliente, nas mesmas contagens da verossimilhança
                od = od.assign(**{v: loss_counts(od[v]) / N_T})
            cmeans = od.groupby("client", observed=True)[v].mean().to_numpy()
            n_tr = len(ytr)
            info = dict(cliente=c, variável=v, modelo=model, n_treino=n_tr, n_teste=len(yte),
                        inicio_teste=str(te.timestamp.iloc[0])[:16])
            if model == "normal":
                mu_hat, s2 = normal_mle(ytr)
                P = priors(model, n_tr, s2=s2, others=others, cmeans=cmeans)
                obs_te = (yte.mean(), yte.var())
                mle_theta = mu_hat
                fixed = dict(sigma2=s2)
            elif model == "binomial":
                xtr, xte = loss_counts(ytr), loss_counts(yte)
                P = priors(model, n_tr, others=others, cmeans=cmeans)
                obs_te = (xte.mean(), xte.var())
                mle_theta = xtr.sum() / (N_T * len(xtr))
                fixed = dict(n_t=N_T)
            else:
                k, b_hat = gamma_mle(ytr)
                P = priors(model, n_tr, k=k, others=others, cmeans=cmeans)
                obs_te = (yte.mean(), yte.var())
                mle_theta = b_hat
                fixed = dict(k=k)
            for pname, hp in P.items():
                if model == "normal":
                    post = post_normal(ytr, s2, **hp)
                elif model == "binomial":
                    post = post_binom(xtr, **hp)
                else:
                    post = post_gamma(ytr, k, **hp)
                target = xte if model == "binomial" else yte
                lo, hi = post["pred"].ppf([0.025, 0.975])
                cover = np.mean((target >= lo) & (target <= hi))
                row = {**info, "prior": pname, **{f"{h}": val for h, val in hp.items()}, **fixed,
                       **{key: post[key] for key in ("mun", "tnsq", "an", "bn") if key in post},
                       "theta_MLE_treino": mle_theta, "E[theta|dados]": post["E_theta"],
                       "dif_rel_%": 100 * (post["E_theta"] - mle_theta) / mle_theta,
                       "E_pred": post["E_pred"], "media_teste": obs_te[0],
                       "Var_pred": post["V_pred"], "var_teste": obs_te[1],
                       "cobertura_IC95_pred": cover}
                (res if pname == "principal" else sens).append(row)
                if pname == "principal":
                    figdata[(c, v)] = (target, post, model)
                    if model == "normal":
                        checks.append((c, v, "grid posterior (dif média em dp, dif var rel)",
                                       *check_normal_grid(ytr, s2, hp["mu0"], hp["t0sq"], post)))
                    checks.append((c, v, "MC preditiva (dif rel média, dif rel var)",
                                   *check_pred_mc(post, model, k=fixed.get("k"), s2=fixed.get("sigma2"), rng=rng)))
    return pd.DataFrame(res), pd.DataFrame(sens), checks, figdata


def nt_sensitivity(df):
    rows = []
    for c in SELECTED:
        tr, te = split(df, c, "loss")
        for n_t in (100, 1000, 10000):
            xtr, xte = loss_counts(tr.loss, n_t), loss_counts(te.loss, n_t)
            post = post_binom(xtr, 1.0, 1.0, n_t=n_t, n_star=n_t)
            sd_post = np.sqrt(post["an"] * post["bn"] / ((post["an"] + post["bn"]) ** 2 * (post["an"] + post["bn"] + 1)))
            lo, hi = post["pred"].ppf([0.025, 0.975])
            rows.append(dict(cliente=c, n_t=n_t, zeros_treino=int((xtr == 0).sum()), n_treino=len(xtr),
                             E_p=post["E_theta"], dp_p=sd_post,
                             E_frac_pred=post["E_pred"] / n_t, dp_frac_pred=np.sqrt(post["V_pred"]) / n_t,
                             media_frac_teste=(xte / n_t).mean(), dp_frac_teste=(xte / n_t).std(),
                             cobertura_IC95=np.mean((xte >= lo) & (xte <= hi))))
    return pd.DataFrame(rows)


def pred_figure(figdata):
    """Uma figura: clientes nas linhas, variáveis nas colunas; dados de teste x preditiva (prior principal)."""
    fig, axes = plt.subplots(2, 5, figsize=(FULL_W, 3.4))
    for i, c in enumerate(SELECTED):
        for ax, v in zip(axes[i], VARS):
            target, post, model = figdata[(c, v)]
            if model == "binomial":
                ks = np.arange(0, max(target.max(), post["pred"].ppf(0.999)) + 1)
                emp = np.bincount(target, minlength=len(ks))[: len(ks)] / len(target)
                ax.bar(ks, emp, width=1, color=COLOR[c], alpha=0.8, label="teste")
                ax.plot(ks, post["pred"].pmf(ks), color=TEXT, lw=1, label="preditiva")
                ax.set_xlabel(f"Perdas em {N_T} pacotes")
            else:
                lo, hi = np.quantile(target, [0.005, 0.995])
                if (hi - lo) >= 0.5 * (target.max() - target.min()):
                    lo, hi = target.min(), target.max()
                inside = target[(target >= lo) & (target <= hi)]
                ax.hist(inside, bins=30, density=True, color=COLOR[c], alpha=0.8, edgecolor="white",
                        linewidth=0.3, label="teste")
                g = np.linspace(lo, hi, 400)
                mass = post["pred"].cdf(hi) - post["pred"].cdf(lo)
                ax.plot(g, post["pred"].pdf(g) / max(mass, 1e-12), color=TEXT, lw=1, label="preditiva")
                extra = "" if inside.size == target.size else f"\n[{target.size - inside.size} fora do eixo]"
                ax.set_xlabel(SHORT[v] + extra)
            ax.axvline(post["E_pred"], color=TEXT2, ls="--", lw=0.9, label="E[novo | treino]")
            ax.locator_params(axis="x", nbins=3)
        axes[i, 0].set_ylabel(f"{c}\ndensidade / massa")
    axes[0, 0].legend(loc="upper left", handlelength=1.2, framealpha=0.85, frameon=True, edgecolor="none")
    fig.tight_layout(h_pad=0.5, w_pad=0.3)
    save(fig, "bayes_pred")


def variante_enunciado(df):
    """Checagem: parâmetro fixo (sigma2, k) estimado em TODOS os dados, como no texto do enunciado
    (Seção 3.2), em vez de só no treino (D10). Prior principal."""
    rows = []
    for c in SELECTED:
        for v in ("dl_mbps", "ul_mbps", "rtt_dl_ms", "rtt_ul_ms"):
            model = MODEL[v]
            tr, te = split(df, c, v)
            ytr, yte = tr[v].to_numpy(), te[v].to_numpy()
            yall = df.loc[df.client == c, v].dropna().to_numpy()
            for fonte, base in (("treino (D10)", ytr), ("todos os dados (enunciado)", yall)):
                if model == "normal":
                    s2 = normal_mle(base)[1]
                    post = post_normal(ytr, s2, **priors(model, len(ytr), s2=s2, others=[0])["principal"])
                    par = s2
                else:
                    k = gamma_mle(base)[0]
                    post = post_gamma(ytr, k, **priors(model, len(ytr), k=k, others=[1])["principal"])
                    par = k
                lo, hi = post["pred"].ppf([0.025, 0.975])
                rows.append(dict(cliente=c, variável=v, fonte_param=fonte, param=par, E_pred=post["E_pred"],
                                 V_pred=post["V_pred"], var_teste=yte.var(),
                                 cobertura=np.mean((yte >= lo) & (yte <= hi))))
    return pd.DataFrame(rows)


def main():
    style()
    df = load_clean()
    rng = np.random.default_rng(20261216)
    res, sens, checks, figdata = run(df, rng)
    nt = nt_sensitivity(df)
    var = variante_enunciado(df)
    var.to_csv(TAB / "bayes_variante_enunciado.csv", index=False, float_format="%.8g")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    f = lambda z: f"{z:.6g}"  # noqa: E731
    res.to_csv(TAB / "bayes_principal.csv", index=False, float_format="%.8g")
    pd.concat([res, sens]).sort_values(["cliente", "variável", "prior"]).to_csv(
        TAB / "bayes_sensibilidade_prior.csv", index=False, float_format="%.8g")
    nt.to_csv(TAB / "bayes_sensibilidade_nt.csv", index=False, float_format="%.8g")
    cols = ["cliente", "variável", "n_treino", "n_teste", "inicio_teste", "theta_MLE_treino", "E[theta|dados]",
            "dif_rel_%", "E_pred", "media_teste", "Var_pred", "var_teste", "cobertura_IC95_pred"]
    print("=== PRIOR PRINCIPAL ===")
    print(res[cols].to_string(float_format=f))
    print("\n=== POSTERIOR (parâmetros) ===")
    pc = [c for c in ["cliente", "variável", "mu0", "t0sq", "a0", "b0", "sigma2", "k", "mun", "tnsq", "an", "bn"] if c in res]
    print(res[pc].to_string(float_format=f))
    print("\n=== SENSIBILIDADE À PRIOR ===")
    allp = pd.concat([res, sens]).sort_values(["cliente", "variável", "prior"])
    print(allp[["cliente", "variável", "prior", "theta_MLE_treino", "E[theta|dados]", "dif_rel_%", "E_pred",
                "media_teste", "cobertura_IC95_pred"]].to_string(float_format=f))
    print("\n=== SENSIBILIDADE n_t (perda, prior uniforme) ===")
    print(nt.to_string(float_format=f))
    print("\n=== PARÂMETRO FIXO: TREINO vs TODOS OS DADOS ===")
    print(var.to_string(float_format=f))
    pd.DataFrame(checks, columns=["cliente", "variável", "verificação", "erro_1", "erro_2"]).to_csv(
        TAB / "bayes_verificacoes.csv", index=False, float_format="%.3e")
    print("\n=== VERIFICAÇÕES ===")
    for ch in checks:
        print(f"  {ch[0]} {ch[1]:10s} {ch[2]}: {ch[3]:.2e}, {ch[4]:.2e}")
    pred_figure(figdata)
    # onde caem os testes lentos do client13?
    for v in ("dl_mbps", "ul_mbps"):
        tr, te = split(df, "client13", v)
        thr = df.loc[df.client == "client13", v].quantile(0.005)
        print(f"client13 {v}: testes abaixo de p0,5 ({thr:.1f}) -> treino {int((tr[v] < thr).sum())}, "
              f"teste {int((te[v] < thr).sum())}")


if __name__ == "__main__":
    main()
