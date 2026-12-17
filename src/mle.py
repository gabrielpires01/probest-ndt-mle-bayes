"""Passo 8: Máxima Verossimilhança (Seção 3.2) + diagnósticos.

Modelos (D6):
  throughput  y ~ Gamma(k, beta)   (shape k, rate beta)
      l(k,beta) = n k log beta - n log Gamma(k) + (k-1) sum log y - beta sum y
      d/dbeta = 0  ->  beta_hat = k / ybar
      d/dk = 0     ->  log k - digamma(k) = log ybar - mean(log y)   (sem forma fechada: Newton)
  RTT         r ~ Normal(mu, sigma^2)
      mu_hat = rbar,  sigma2_hat = (1/n) sum (r - rbar)^2     (MLE: divisor n, não n-1)
  perda       X_t ~ Binomial(n_t, p),  n_t = 1000 (sugestão do enunciado)
      X_t = round(n_t * fração_t);   p_hat = sum X_t / sum n_t

Diagnósticos: histograma + densidade/massa ajustada, QQ plot, e a estatística D de
Kolmogorov-Smirnov (distância máxima entre FDA empírica e ajustada) como resumo numérico.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COLOR, FULL_W, SELECTED, SHORT, TAB, TEXT, plt, save, style  # noqa: E402
from load import LABELS, VARS, load_clean  # noqa: E402

N_T = 1000
MODEL = {"dl_mbps": "gamma", "ul_mbps": "gamma", "rtt_dl_ms": "normal",
         "rtt_ul_ms": "normal", "loss": "binomial"}


# ---------------------------------------------------------------- estimadores
def gamma_mle(y, tol=1e-12, maxit=100):
    """Newton em k para log k - psi(k) = s, s = log(ybar) - mean(log y) > 0."""
    y = np.asarray(y, float)
    s = np.log(y.mean()) - np.log(y).mean()
    k = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)  # aproximação inicial (Minka)
    for _ in range(maxit):
        f = np.log(k) - special.digamma(k) - s
        fp = 1 / k - special.polygamma(1, k)
        step = f / fp
        k_new = k - step
        if k_new <= 0:
            k_new = k / 2
        if abs(k_new - k) < tol * k:
            k = k_new
            break
        k = k_new
    return k, k / y.mean()


def normal_mle(r):
    r = np.asarray(r, float)
    mu = r.mean()
    return mu, ((r - mu) ** 2).mean()


def loss_counts(frac, n_t=N_T):
    return np.rint(np.asarray(frac, float) * n_t).astype(int)


def binom_mle(x, n_t=N_T):
    return x.sum() / (n_t * len(x))


def fit(v, x):
    m = MODEL[v]
    if m == "gamma":
        k, b = gamma_mle(x)
        return {"modelo": "Gamma", "k": k, "beta": b, "média_modelo": k / b,
                "var_modelo": k / b ** 2, "dist": stats.gamma(k, scale=1 / b)}
    if m == "normal":
        mu, s2 = normal_mle(x)
        return {"modelo": "Normal", "mu": mu, "sigma2": s2, "média_modelo": mu,
                "var_modelo": s2, "dist": stats.norm(mu, np.sqrt(s2))}
    xc = loss_counts(x)
    p = binom_mle(xc)
    return {"modelo": f"Binomial(n_t={N_T})", "p": p, "média_modelo": N_T * p,
            "var_modelo": N_T * p * (1 - p), "dist": stats.binom(N_T, p), "counts": xc}


# ---------------------------------------------------------------- diagnósticos
def diag_figure(df, c, fits):
    fig, axes = plt.subplots(2, 5, figsize=(FULL_W, 3.4))
    for j, v in enumerate(VARS):
        x = df.loc[df.client == c, v].dropna().to_numpy()
        f = fits[v]
        top, bot = axes[0, j], axes[1, j]
        if f["modelo"].startswith("Binomial"):
            xc = f["counts"]
            ks = np.arange(xc.min(), xc.max() + 1)
            emp = np.bincount(xc - xc.min()) / len(xc)
            top.bar(ks, emp, width=1.0, color=COLOR[c], alpha=0.8, label="dados")
            top.plot(ks, f["dist"].pmf(ks), color=TEXT, lw=1, marker="o", ms=1.5, label="modelo")
            top.set_xlabel(f"Perdas em $n_t$={N_T} pacotes")
            probs = (np.arange(1, len(xc) + 1) - 0.5) / len(xc)
            th = f["dist"].ppf(probs)
            bot.scatter(th, np.sort(xc), s=3, color=COLOR[c], alpha=0.6, linewidths=0)
        else:
            lo, hi = np.quantile(x, [0.005, 0.995])
            if (hi - lo) >= 0.5 * (x.max() - x.min()):
                lo, hi = x.min(), x.max()
            inside = x[(x >= lo) & (x <= hi)]
            top.hist(inside, bins=30, density=True, color=COLOR[c], alpha=0.8, edgecolor="white",
                     linewidth=0.3, label="dados")
            grid = np.linspace(lo, hi, 400)
            # densidade renormalizada à janela exibida, para comparar formas no mesmo eixo
            mass = f["dist"].cdf(hi) - f["dist"].cdf(lo)
            top.plot(grid, f["dist"].pdf(grid) / max(mass, 1e-12), color=TEXT, lw=1,
                     label="modelo")
            top.set_xlabel(SHORT[v] + ("" if inside.size == x.size else f"\n[{x.size - inside.size} fora do eixo]"))
            probs = (np.arange(1, len(x) + 1) - 0.5) / len(x)
            th = f["dist"].ppf(probs)
            bot.scatter(th, np.sort(x), s=3, color=COLOR[c], alpha=0.6, linewidths=0)
        lims = [min(bot.get_xlim()[0], bot.get_ylim()[0]), max(bot.get_xlim()[1], bot.get_ylim()[1])]
        bot.plot(lims, lims, color=TEXT, lw=0.8, ls="--")
        bot.set_xlim(lims); bot.set_ylim(lims)
        bot.set_xlabel("Quantis do modelo")
        top.locator_params(axis="x", nbins=3); bot.locator_params(axis="both", nbins=4)
        if j == 0:
            top.set_ylabel("Densidade / massa"); bot.set_ylabel("Quantis observados")
            top.legend(loc="upper left", handlelength=1.2)
        top.set_title(f["modelo"].replace("(n_t=1000)", ""))
    fig.tight_layout(h_pad=0.5, w_pad=0.3)
    save(fig, f"mle_diag_{c}")


def main():
    style()
    df = load_clean()
    rows, all_fits = [], {}
    for c in SELECTED:
        fits = {}
        for v in VARS:
            x = df.loc[df.client == c, v].dropna().to_numpy()
            f = fit(v, x)
            fits[v] = f
            if f["modelo"] == "Gamma":
                ks, _, sc = stats.gamma.fit(x, floc=0)
                check = abs(ks - f["k"]) / f["k"]
                D = stats.kstest(x, f["dist"].cdf).statistic
                emp_m, emp_v = x.mean(), x.var()
            elif f["modelo"] == "Normal":
                check = 0.0
                D = stats.kstest(x, f["dist"].cdf).statistic
                emp_m, emp_v = x.mean(), x.var()
            else:
                xc = f["counts"]
                check = abs(f["p"] - xc.mean() / N_T)
                D = np.nan
                emp_m, emp_v = xc.mean(), xc.var()
            rows.append({"cliente": c, "variável": v, "n": len(x), "modelo": f["modelo"],
                         **{p: f.get(p, np.nan) for p in ("k", "beta", "mu", "sigma2", "p")},
                         "média_obs": emp_m, "média_modelo": f["média_modelo"],
                         "var_obs(1/n)": emp_v, "var_modelo": f["var_modelo"],
                         "razão_var obs/modelo": emp_v / f["var_modelo"],
                         "KS_D": D, "check": check})
        diag_figure(df, c, fits)
        all_fits[c] = fits
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "mle_estimates.csv", index=False, float_format="%.8g")
    pd.set_option("display.width", 250)
    print(t.drop(columns=["check"]).to_string(float_format=lambda z: f"{z:.6g}"))
    print("\nVerificação k Newton vs scipy (rel.) / p vs média contagens (abs.): max =", t["check"].max())
    # informação extra p/ perda: quantos zeros após arredondar
    for c in SELECTED:
        x = df.loc[df.client == c, "loss"].dropna()
        xc = loss_counts(x)
        print(f"{c}: perda média (fração) = {x.mean():.6g}; p_hat (contagens) = {binom_mle(xc):.6g}; "
              f"zeros antes/depois do arredondamento = {(x == 0).sum()}/{(xc == 0).sum()} de {len(x)}")
    return all_fits


if __name__ == "__main__":
    main()
