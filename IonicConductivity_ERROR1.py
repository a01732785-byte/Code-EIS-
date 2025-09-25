# -*- coding: utf-8 -*-
"""
Fit global (ZARC) + métodos de banda (círculo / cuantil / Rmin) para obtener Rb y σ,
con estimación de incertidumbre (errores) y figuras resumen con barras de error.

Autor: tú + ChatGPT :)

Requiere: numpy, pandas, matplotlib, scipy
pip install numpy pandas matplotlib scipy
"""

import os, re, math, warnings, itertools, random
from typing import Optional, Dict, Tuple, List, Callable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import least_squares

# ============ CONFIGURA TUS ARCHIVOS Y GEOMETRÍA ============

SAMPLES: Dict[str, str] = {
    # --- AA ---
    "AA_10RH":    r"D:\Documentos\VScode Achivos\EIS\Resultfiles\AA_10RH.txt",
    "AA_50RH":    r"D:\Documentos\VScode Achivos\EIS\Resultfiles\AA_50RH.txt",
    "AA_80RH":    r"D:\Documentos\VScode Achivos\EIS\Resultfiles\AA_80RH.txt",
    # --- CH ---
    "CH_10RH":    r"D:\Documentos\VScode Achivos\EIS\Resultfiles\CH_10RH.txt",
    "CH_50RH":    r"D:\Documentos\VScode Achivos\EIS\Resultfiles\CH_50RH.txt",
    "CH_80RH":    r"D:\Documentos\VScode Achivos\EIS\Resultfiles\CH_80RH.txt",
    # --- CNF ---
    "AACNF_80RH": r"D:\Documentos\VScode Achivos\EIS\Resultfiles\AACNF_80RH.txt",
    "CHCNF_80RH": r"D:\Documentos\VScode Achivos\EIS\Resultfiles\CHCNF_80RH.txt",
    # AACH25 se EXCLUYE a petición
}

# Geometría (puedes personalizar por muestra si lo necesitas)
THICKNESS_M = 0.000225   # L [m]
AREA_M2     = 0.000196   # A [m^2]

# Incertidumbres (si las conoces); por defecto 0
THICKNESS_ERR = 0.000025      # [m]
AREA_ERR      = 0.0      # [m^2]

# Tus x_end (rebote HF)
X_END: Dict[str, float] = {
    "AA_10RH":    25000.0,
    "AA_50RH":    10500.0,
    "AA_80RH":     5500.0,
    "CH_10RH":     8000.0,
    "CH_50RH":     6500.0,
    "CH_80RH":     5000.0,
    "AACNF_80RH": 20000.0,
    "CHCNF_80RH": 20000.0,
}

# Parámetros de incertidumbre
BOOTSTRAP_B = 500        # número de re-muestreos para métodos de banda
RANDOM_SEED = 12345      # reproducibilidad
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ============ LECTURA Y LIMPIEZA ============

def _to_float_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")

def load_eis(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = None
    for sep in ["\t", ";", ",", r"\s+"]:
        try:
            tmp = pd.read_csv(path, sep=sep, engine="python", dtype=str)
            if tmp.shape[1] >= 2:
                df = tmp
                break
        except Exception:
            pass
    if df is None:
        raise ValueError(f"No pude leer: {path}")

    df.columns = [c.strip() for c in df.columns]

    def pick(pats: List[str]) -> Optional[str]:
        for p in pats:
            for c in df.columns:
                if re.search(p, c, re.I): return c
        return None

    c_Re = pick([r"^Re\(Z\)", r"\bReZ\b", r"Real"])
    c_Im = pick([r"-?Im\(Z\)", r"\bImZ\b", r"Imag"])
    c_f  = pick([r"\bfreq|frequency|Hz\b"])

    if c_Re is None:
        raise ValueError(f"Falta Re(Z) en {path}")

    out = pd.DataFrame()
    out["ReZ"] = _to_float_series(df[c_Re])

    if c_Im is not None:
        out["ImZ"] = _to_float_series(df[c_Im])
    else:
        out["ImZ"] = np.nan

    if c_f is not None:
        out["freq"] = _to_float_series(df[c_f])
    else:
        out["freq"] = np.nan

    # Nyquist tradicional usa -Im(Z). Guardamos mImZ = -Im(Z) (>=0 si ImZ<=0)
    out["mImZ"] = -out["ImZ"]

    # limpieza básica
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["ReZ"])
    out = out[(out["ReZ"] > 0)]
    if out["freq"].notna().any():
        out = out[out["freq"] > 0].sort_values("freq", ascending=False)
    else:
        out = out.sort_values("ReZ", ascending=True)
    out = out.reset_index(drop=True)
    return out

def idx_peak(df: pd.DataFrame) -> Optional[int]:
    if df["mImZ"].notna().any() and df["mImZ"].max() > 0:
        return int(df["mImZ"].idxmax())
    return None

# ============ MÉTODOS “BANDA ≤ x_end” ============

def band_left(df: pd.DataFrame, x_end: float) -> pd.DataFrame:
    """Puntos hasta el pico y con ReZ ≤ x_end (1er arco)."""
    if not np.isfinite(x_end) or x_end <= 0: 
        return pd.DataFrame(columns=df.columns)
    d = df.copy()
    ip = idx_peak(d)
    if ip is not None and ip > 0:
        d = d.iloc[:ip+1].copy()
    return d[d["ReZ"] <= x_end].copy()

# — Círculo robusto (Taubin) en banda —
def taubin_circle(x: np.ndarray, y: np.ndarray) -> Tuple[float,float,float]:
    x = np.asarray(x, float); y = np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    u, v = x - xm, y - ym
    Suu = np.sum(u*u); Svv = np.sum(v*v); Suv = np.sum(u*v)
    Suuu = np.sum(u*u*u); Svvv = np.sum(v*v*v)
    Suvv = np.sum(u*v*v); Svuu = np.sum(v*u*u)
    A = np.array([[Suu, Suv],[Suv, Svv]], float)
    B = 0.5*np.array([Suuu + Suvv, Svvv + Svuu], float)
    eps = 1e-12
    if abs(np.linalg.det(A)) < eps:
        A = A + eps*np.eye(2)
    uc, vc = np.linalg.solve(A, B)
    xc, yc = xm + uc, ym + vc
    R = math.sqrt(uc*uc + vc*vc + (Suu + Svv)/len(x))
    return float(xc), float(yc), float(R)

def rb_circle_in_band(band: pd.DataFrame) -> Optional[float]:
    if band is None or band.shape[0] < 10: return None
    x = band["ReZ"].to_numpy(float); y = band["mImZ"].to_numpy(float)
    # trimming 15% más lejano (ruido)
    X = np.vstack([x, y]).T
    c = np.median(X, axis=0)
    d = np.sqrt(((X - c)**2).sum(axis=1))
    keep = d <= np.quantile(d, 0.85)
    x, y = x[keep], y[keep]
    if x.size < 10: return None
    xc, yc, R = taubin_circle(x, y)
    D = R*R - yc*yc
    if not np.isfinite(D) or D <= 0: return None
    x1 = xc - math.sqrt(D)  # intercepto izquierdo
    # verificación suave: que caiga dentro de la banda ±5%
    xmin, xmax = float(np.min(x)), float(np.max(x))
    if np.isfinite(x1) and (xmin*0.5 <= x1 <= xmax*1.05):
        return float(x1)
    return None

def rb_hfq_in_band(band: pd.DataFrame, top_pct=0.08, q=0.10) -> Optional[float]:
    if band is None or band.empty: return None
    d = band.copy()
    if d["freq"].notna().any():
        cutoff = d["freq"].quantile(1 - top_pct)
        d = d[d["freq"] >= cutoff]
    if d.empty: return None
    return float(d["ReZ"].quantile(q))

def rb_rmin_in_band(band: pd.DataFrame) -> Optional[float]:
    if band is None or band.empty: return None
    return float(band["ReZ"].min())

# ============ FIT GLOBAL: serie R0 + n ZARC (n=1,2) ============

def zarc_impedance(f: np.ndarray, R: float, Q: float, alpha: float) -> np.ndarray:
    """Z de un ZARC (R//CPE) sin R0. CPE: Z = 1/(Q*(jω)^α); paralelo con R."""
    w = 2*np.pi*f
    jw_alpha = (1j*w) ** alpha
    Y = (1.0/R) + Q * jw_alpha
    Z = 1.0 / Y
    return Z

def circuit_Z(f: np.ndarray, p: np.ndarray, n_arcs: int) -> np.ndarray:
    """p = [R0, R1, Q1, a1, (R2, Q2, a2)]"""
    R0 = abs(p[0])  # asegurar positivo
    Z = R0 + 0j
    off = 1
    for k in range(n_arcs):
        Rk, Qk, ak = abs(p[off+3*k+0]), abs(p[off+3*k+1]), 0.3 + 0.7/(1+np.exp(-p[off+3*k+2]))  # map a ∈ (0.3,1)
        Z = Z + zarc_impedance(f, Rk, Qk, ak)
    return Z

def residuals_realimag(p: np.ndarray, f: np.ndarray, Z_data: np.ndarray, n_arcs: int, w_scale: float) -> np.ndarray:
    Zm = circuit_Z(f, p, n_arcs)
    res = np.concatenate(((Zm.real - Z_data.real)/w_scale, (Zm.imag - Z_data.imag)/w_scale))
    return res

def _cov_from_jac(res_obj) -> Optional[np.ndarray]:
    """Aproxima la matriz de covarianza de parámetros a partir de la Jacobiana del ajuste."""
    try:
        J = res_obj.jac
        N = J.shape[0]
        p = J.shape[1]
        # chi2 ~ sum(res^2). Estimador s^2:
        s2 = 2.0 * res_obj.cost / (N - p) if (N > p) else 2.0 * res_obj.cost / max(1, N)
        JTJ = J.T @ J
        # Regularización si mal condicionado
        eps = 1e-12
        if np.linalg.cond(JTJ) > 1/eps:
            JTJ = JTJ + eps*np.eye(JTJ.shape[0])
        cov = s2 * np.linalg.inv(JTJ)
        return cov
    except Exception:
        return None

def fit_global_zarc(df: pd.DataFrame, x_end: float) -> Tuple[Optional[float], Optional[dict], str, Optional[float]]:
    """Devuelve Rb_fit (R0), params del mejor modelo, etiqueta y error std de R0 si se puede."""
    if not df["freq"].notna().any():
        return None, None, "no_freq", None

    f = df["freq"].to_numpy(float)
    # reconstruye Im(Z) a partir de mImZ si hace falta
    if df["ImZ"].notna().any():
        Im = df["ImZ"].to_numpy(float)
    else:
        Im = -df["mImZ"].to_numpy(float)
    Re = df["ReZ"].to_numpy(float)
    Z_data = Re + 1j*Im

    # escalado de pesos para estabilidad numérica
    w_scale = np.median(np.abs(Z_data)) if np.isfinite(np.median(np.abs(Z_data))) else 1.0

    # Guesses
    Rmin_global = float(np.nanmin(Re))
    R0_guess = max(1e-3, min(Rmin_global, x_end if np.isfinite(x_end) else Rmin_global))

    # Primer arco (en banda)
    b = band_left(df, x_end)
    diam1 = max(1e-2, float((b["ReZ"].max() - b["ReZ"].min())) if not b.empty else (np.percentile(Re, 30) - R0_guess))
    R1_guess = max(1.0, diam1*0.6)
    Q1_guess = 1e-6
    a1_guess = 0.8

    # Segundo arco (resto)
    diam2 = max(1e-2, float((Re.max() - max(x_end, b["ReZ"].max() if not b.empty else x_end))))
    R2_guess = max(1.0, diam2*0.3)
    Q2_guess = 1e-6
    a2_guess = 0.7

    models = []
    res_objs = []
    for n_arcs in [1, 2]:
        if n_arcs == 1:
            p0 = np.array([R0_guess, R1_guess, Q1_guess, math.log(a1_guess/(1-a1_guess+1e-6))])
            lb = [0.0, 1e-6, 1e-12, -10]
            ub = [max(x_end*1.5, Re.max()*1.1), Re.max()*10, 1.0, 10]
        else:
            p0 = np.array([R0_guess, 
                           R1_guess, Q1_guess, math.log(a1_guess/(1-a1_guess+1e-6)),
                           R2_guess, Q2_guess, math.log(a2_guess/(1-a2_guess+1e-6))])
            lb = [0.0, 1e-6, 1e-12, -10, 1e-6, 1e-12, -10]
            ub = [max(x_end*1.5, Re.max()*1.1), Re.max()*10, 1.0, 10, Re.max()*20, 1.0, 10]

        try:
            res = least_squares(residuals_realimag, p0, args=(f, Z_data, n_arcs, w_scale),
                                method="trf", loss="soft_l1", f_scale=1.0, bounds=(lb, ub), max_nfev=20000)
            if not res.success: 
                continue
            p_fit = res.x
            Z_fit = circuit_Z(f, p_fit, n_arcs)
            rss = np.sum((Z_fit.real - Z_data.real)**2 + (Z_fit.imag - Z_data.imag)**2)
            k = len(p_fit)
            N = 2*len(f)  # real + imag
            bic = N*np.log(rss/N + 1e-30) + k*np.log(N)
            models.append((bic, rss, n_arcs, p_fit))
            res_objs.append((n_arcs, res))
        except Exception:
            continue

    if not models:
        return None, None, "fit_fail", None

    models.sort(key=lambda t: t[0])
    best = models[0]
    _, _, n_arcs_best, p_fit = best

    # Encuentra el res_obj correspondiente para covarianza
    res_obj_best = None
    for n_arcs_r, res in res_objs:
        if n_arcs_r == n_arcs_best:
            res_obj_best = res
            break

    R0_fit = abs(p_fit[0])
    R0_err = None
    if res_obj_best is not None:
        cov = _cov_from_jac(res_obj_best)
        if cov is not None and np.isfinite(cov[0,0]) and cov[0,0] >= 0:
            R0_err = float(np.sqrt(cov[0,0]))

    pars = {"n_arcs": n_arcs_best, "params": p_fit}
    return float(R0_fit), pars, f"global_fit_{n_arcs_best}zarc", R0_err

# ============ INCERTIDUMBRE POR MÉTODO (BOOTSTRAP + FIT COV) ============

def _bootstrap_stat(band: pd.DataFrame, func: Callable[[pd.DataFrame], Optional[float]], B: int = BOOTSTRAP_B) -> Tuple[Optional[float], Optional[Tuple[float,float,float]]]:
    """Remuestreo con reemplazo sobre la banda para estimar dispersión del estimador 'func'.
    Devuelve (std, (p16, p50, p84)) de la distribución bootstrap.
    """
    if band is None or band.empty or band.shape[0] < 8:
        return None, None
    vals = []
    n = band.shape[0]
    for _ in range(B):
        idx = np.random.randint(0, n, size=n)
        b = band.iloc[idx].reset_index(drop=True)
        v = func(b)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    if len(vals) < max(10, 0.1*B):
        return None, None
    arr = np.array(vals, float)
    p16, p50, p84 = np.percentile(arr, [16, 50, 84])
    std = float(np.std(arr, ddof=1))
    return std, (float(p16), float(p50), float(p84))

def estimate_uncertainties(df: pd.DataFrame, x_end: float, methods: dict, band: pd.DataFrame) -> Dict[str, dict]:
    """Calcula dispersión para cada método: fit (via cov), circle/hfq/rmin (via bootstrap)."""
    out = {}

    # FIT GLOBAL
    r_fit, fit_info, fit_tag, r_fit_err = fit_global_zarc(df, x_end)
    out["fit"] = {
        "value": r_fit,
        "err_std": r_fit_err,
        "p16": None, "p50": None, "p84": None,
        "fit_info": fit_info,
        "fit_tag": fit_tag
    }

    # CIRCLE
    std_c, pct_c = _bootstrap_stat(band, rb_circle_in_band, BOOTSTRAP_B)
    out["circle"] = {
        "value": methods.get("circle"),
        "err_std": std_c,
        "p16": None if pct_c is None else pct_c[0],
        "p50": None if pct_c is None else pct_c[1],
        "p84": None if pct_c is None else pct_c[2],
    }

    # HFQ
    std_h, pct_h = _bootstrap_stat(band, lambda b: rb_hfq_in_band(b, top_pct=0.08, q=0.10), BOOTSTRAP_B)
    out["hfq"] = {
        "value": methods.get("hfq"),
        "err_std": std_h,
        "p16": None if pct_h is None else pct_h[0],
        "p50": None if pct_h is None else pct_h[1],
        "p84": None if pct_h is None else pct_h[2],
    }

    # RMIN
    std_r, pct_r = _bootstrap_stat(band, rb_rmin_in_band, BOOTSTRAP_B)
    out["rmin"] = {
        "value": methods.get("rmin"),
        "err_std": std_r,
        "p16": None if pct_r is None else pct_r[0],
        "p50": None if pct_r is None else pct_r[1],
        "p84": None if pct_r is None else pct_r[2],
    }

    return out

# ============ COMBINADOR Y CONDUCTIVIDAD ============

def robust_pick_Rb(df: pd.DataFrame, x_end: float) -> Tuple[Optional[float], dict, pd.DataFrame]:
    band = band_left(df, x_end)
    rmin = rb_rmin_in_band(band)
    r_circle = rb_circle_in_band(band)
    r_hfq = rb_hfq_in_band(band, top_pct=0.08, q=0.10)

    r_fit, fit_info, fit_tag, _ = fit_global_zarc(df, x_end)

    method = {}
    # Validación suave: Rmin_banda ≤ Rb ≤ 1.05*x_end
    def ok(v):
        return (v is not None) and np.isfinite(v) and (rmin is not None) and (rmin*0.8 <= v <= 1.05*x_end)

    if ok(r_fit):
        Rb_final = r_fit; method["final"] = fit_tag
    elif ok(r_circle):
        Rb_final = r_circle; method["final"] = "circle@band"
    elif ok(r_hfq):
        Rb_final = r_hfq; method["final"] = "hf_quantile@band"
    else:
        Rb_final = rmin; method["final"] = "Rmin@band"

    method.update({"fit": r_fit, "fit_tag": fit_tag, "circle": r_circle, "hfq": r_hfq, "rmin": rmin})
    return Rb_final, method, band

def sigma_from_Rb(Rb: Optional[float], L: float, A: float) -> float:
    return float(L/(Rb*A)) if (Rb is not None and np.isfinite(Rb) and Rb > 0) else np.nan

def sigma_err_from_Rb(Rb: Optional[float], Rb_err: Optional[float], L: float, A: float, L_err: float=0.0, A_err: float=0.0) -> Optional[float]:
    """Propagación: σ = L/(A*Rb). δσ ≈ σ·sqrt((δL/L)^2 + (δA/A)^2 + (δRb/Rb)^2)."""
    if (Rb is None) or (not np.isfinite(Rb)) or (Rb <= 0):
        return None
    sigma = sigma_from_Rb(Rb, L, A)
    terms = []
    if L > 0 and L_err >= 0:
        terms.append((L_err / L)**2)
    if A > 0 and A_err >= 0:
        terms.append((A_err / A)**2)
    if (Rb_err is not None) and np.isfinite(Rb_err) and (Rb > 0):
        terms.append((Rb_err / Rb)**2)
    if not terms:
        return 0.0
    return float(abs(sigma) * math.sqrt(sum(terms)))

# ============ PLOTS DE CONTROL (NYQUIST) ============

def plot_with_fit(name: str, df: pd.DataFrame, band: pd.DataFrame, x_end: float,
                  methods: dict, fit_info: Optional[dict], outdir="Nyquist_fit"):
    os.makedirs(outdir, exist_ok=True)

    # reconstruir Z_data y Z_fit para trazar
    if df["ImZ"].notna().any():
        Im = df["ImZ"].to_numpy(float)
    else:
        Im = -df["mImZ"].to_numpy(float)
    Re = df["ReZ"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(7,5), dpi=140)
    # Para que se vea como Nyquist convencional: eje y = -Im(Z)
    ax.plot(Re, -Im, ".", ms=3, alpha=0.5, label="Datos")

    if band is not None and not band.empty:
        ax.plot(band["ReZ"], band["mImZ"] * (-1), "o", ms=4, alpha=0.8, label="Banda (≤ x_end)")

    # línea del fit global (si hubo)
    if fit_info and df["freq"].notna().any():
        f = df["freq"].to_numpy(float)
        p = fit_info["params"]; n_arcs = fit_info["n_arcs"]
        Z_fit = circuit_Z(f, p, n_arcs)
        ax.plot(Z_fit.real, -Z_fit.imag, "-", lw=1.8, label=f"Fit global ({n_arcs} ZARC)")

    # líneas verticales
    if np.isfinite(x_end):
        ax.axvline(x_end, color="k", ls="--", lw=1.2, label=f"x_end={x_end:.0f} Ω")

    if methods.get("fit") is not None and np.isfinite(methods["fit"]):
        ax.axvline(methods["fit"], color="tab:red", lw=2.0, label=f"Rb_fit={methods['fit']:.2f} Ω")

    if methods.get("circle") is not None and np.isfinite(methods["circle"]):
        ax.axvline(methods["circle"], color="tab:purple", lw=1.6, ls="--", label=f"Rb_circle={methods['circle']:.2f} Ω")

    if methods.get("hfq") is not None and np.isfinite(methods["hfq"]):
        ax.axvline(methods["hfq"], color="tab:green", lw=1.6, ls="--", label=f"Rb_hfq={methods['hfq']:.2f} Ω")

    if methods.get("rmin") is not None and np.isfinite(methods["rmin"]):
        ax.axvline(methods["rmin"], color="tab:orange", lw=1.2, ls=":", label=f"Rmin_banda={methods['rmin']:.2f} Ω")

    if methods.get("final") is not None and methods.get("fit") is not None:
        ax.set_title(f"{name} — Nyquist (fit & banda) · Rb_final = {methods['fit']:.2f} Ω" 
                     if methods["final"].startswith("global_fit")
                     else f"{name} — Nyquist (fit & banda) · Rb_final via {methods['final']}")

    ax.set_xlabel("Re(Z) [Ω]"); ax.set_ylabel("-Im(Z) [Ω]")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{name}_fit.png"))
    plt.close(fig)

# ============ FIGURAS RESUMEN CON BARRAS DE ERROR ============

def plot_summary_sigma(df_sum: pd.DataFrame, out_png="Summary_sigma.png", logy=True):
    """Bar chart de sigma con barras de error (σ_err) para todas las muestras."""
    d = df_sum.copy()
    d = d.sort_values("Sample")
    x = np.arange(len(d))
    vals = d["sigma (S/m)"].to_numpy(float)
    errs = d["sigma_err"].to_numpy(float) if "sigma_err" in d.columns else np.zeros_like(vals)

    fig, ax = plt.subplots(figsize=(9,5), dpi=150)
    ax.bar(x, vals, yerr=errs, capsize=4, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(d["Sample"], rotation=45, ha="right")
    ax.set_ylabel("σ [S/m]")
    ax.set_title("Ionic conductivity with error bars")
    if logy:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

def plot_summary_Rb(df_sum: pd.DataFrame, out_png="Summary_Rb.png", logy=True):
    """Bar chart de Rb con barras de error (Rb_err)."""
    d = df_sum.copy()
    d = d.sort_values("Sample")
    x = np.arange(len(d))
    vals = d["Rb_final (Ohm)"].to_numpy(float)
    errs = d["Rb_err"].to_numpy(float) if "Rb_err" in d.columns else np.zeros_like(vals)

    fig, ax = plt.subplots(figsize=(9,5), dpi=150)
    ax.bar(x, vals, yerr=errs, capsize=4, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(d["Sample"], rotation=45, ha="right")
    ax.set_ylabel("Rb [Ω]")
    ax.set_title("Bulk resistance with error bars")
    if logy:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

# ============ MAIN ============

def main(out_csv="ionic_conductivity_GLOBAL.csv", make_plots=True):
    rows = []
    os.makedirs("Nyquist_fit", exist_ok=True)

    for name, path in SAMPLES.items():
        try:
            df = load_eis(path)
            x_end = X_END.get(name, np.nan)

            Rb_final, methods, band = robust_pick_Rb(df, x_end)

            # Estima incertidumbres por método
            unc = estimate_uncertainties(df, x_end, methods, band)

            # Determina el error de Rb coherente con el método final
            Rb_err = None
            p16 = p84 = None
            final = str(methods.get("final", ""))
            if final.startswith("global_fit"):
                Rb_err = unc["fit"]["err_std"]
                # percentiles no aplican directo al fit (no bootstrap), lo dejamos en None
                fit_info = unc["fit"]["fit_info"]
                fit_tag  = unc["fit"]["fit_tag"]
            elif final == "circle@band":
                Rb_err = unc["circle"]["err_std"]
                p16, p84 = unc["circle"]["p16"], unc["circle"]["p84"]
                fit_info = None
                fit_tag  = methods.get("fit_tag")
            elif final == "hf_quantile@band":
                Rb_err = unc["hfq"]["err_std"]
                p16, p84 = unc["hfq"]["p16"], unc["hfq"]["p84"]
                fit_info = None
                fit_tag  = methods.get("fit_tag")
            else:  # Rmin@band
                Rb_err = unc["rmin"]["err_std"]
                p16, p84 = unc["rmin"]["p16"], unc["rmin"]["p84"]
                fit_info = None
                fit_tag  = methods.get("fit_tag")

            sigma = sigma_from_Rb(Rb_final, THICKNESS_M, AREA_M2)
            sigma_err = sigma_err_from_Rb(Rb_final, Rb_err, THICKNESS_M, AREA_M2, THICKNESS_ERR, AREA_ERR)

            rows.append({
                "Sample": name,
                "Rb_final (Ohm)": Rb_final,
                "Rb_err": Rb_err,
                "Rb_p16": p16,
                "Rb_p84": p84,
                "sigma (S/m)": sigma,
                "sigma_err": sigma_err,
                "sigma_p16": None if (sigma is None or p16 is None) else float(THICKNESS_M/(AREA_M2*p84)),
                "sigma_p84": None if (sigma is None or p84 is None) else float(THICKNESS_M/(AREA_M2*p16)),
                "L (m)": THICKNESS_M,
                "L_err (m)": THICKNESS_ERR,
                "A (m^2)": AREA_M2,
                "A_err (m^2)": AREA_ERR,
                "x_end (Ohm)": x_end,
                "Method_final": methods.get("final"),
                "Rb_fit (Ohm)": methods.get("fit"),
                "Fit_tag": fit_tag,
                "Rb_circle (Ohm)": methods.get("circle"),
                "Rb_hfq (Ohm)": methods.get("hfq"),
                "Rmin_band (Ohm)": methods.get("rmin"),
                "N_band": (0 if band is None else int(band.shape[0])),
                "File": path,
            })

            if make_plots:
                # Si hubo fit, pásale la info para graficar Nyquist
                plot_with_fit(name, df, band, x_end, methods, fit_info, outdir="Nyquist_fit")

        except Exception as e:
            rows.append({
                "Sample": name,
                "Rb_final (Ohm)": np.nan, "Rb_err": np.nan,
                "sigma (S/m)": np.nan, "sigma_err": np.nan,
                "L (m)": THICKNESS_M, "L_err (m)": THICKNESS_ERR,
                "A (m^2)": AREA_M2, "A_err (m^2)": AREA_ERR,
                "x_end (Ohm)": X_END.get(name, np.nan),
                "Method_final": f"ERROR: {e}", "File": path
            })

    res = pd.DataFrame(rows).sort_values("Sample")
    res.to_csv(out_csv, index=False)
    print(res.to_string(index=False))
    print(f"\nCSV guardado: {os.path.abspath(out_csv)}")

    # Figuras resumen representativas con error (magnitud y barras)
    try:
        plot_summary_sigma(res, out_png="Summary_sigma.png", logy=True)
        plot_summary_Rb(res, out_png="Summary_Rb.png", logy=True)
        if make_plots:
            print("Figuras Nyquist en carpeta: Nyquist_fit")
        print("Figuras resumen: Summary_sigma.png y Summary_Rb.png")
    except Exception as e:
        print(f"Advertencia al generar figuras resumen: {e}")

if __name__ == "__main__":
    main()
