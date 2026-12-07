"""
Triangula · MMM fit (uncalibrated and calibrated with lift tests), bootstrap,
response curves, budget reallocation, backtest and plan-vs-actual forecasts.

Deliberately transparent: geometric adstock + Michaelis-Menten (Hill, alpha=1)
saturation, fitted by penalised non-linear least squares (scipy). Weak priors
keep saturation and decay in a plausible range; calibration adds one residual
per incrementality test (model iROAS in the test window vs measured iROAS / SE),
the same idea Robyn and Meridian use to anchor an MMM to experiments.

Output: data/model.json
"""
import json, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize

ROOT = Path(__file__).resolve().parent.parent
raw = json.loads((ROOT / "data" / "raw.json").read_text())
rng = np.random.default_rng(7)

N = raw["meta"]["n_weeks"]; L0 = raw["meta"]["launch_idx"]
CH = raw["channels"]; C = len(CH)
S = np.array(raw["spend"]) / 1e5            # spend in R$ 100k
P = np.array(raw["plan"]) / 1e5
Y = np.array(raw["revenue"]) / 1e6           # revenue in R$ mi
EV = raw["events"]
t = np.arange(N)
weeks = raw["weeks"]


def controls(n_weeks):
    tt = np.arange(n_weeks)
    cols = [np.ones(n_weeks), tt / 52,
            np.sin(2 * np.pi * tt / 52), np.cos(2 * np.pi * tt / 52),
            np.sin(4 * np.pi * tt / 52), np.cos(4 * np.pi * tt / 52),
            np.clip(tt - L0, 0, None) / 52]
    for k in ["bf", "prebf", "natal1", "natal2", "maes", "pais", "mega", "launch"]:
        cols.append(np.array(EV[k][:n_weeks], float))
    return np.vstack(cols).T

X_ALL = controls(N)
NL = X_ALL.shape[1]
MEAN_ON = np.array([S[c][S[c] > 0].mean() for c in range(C)])


def adstock(x, lam):
    a = np.empty_like(x); prev = 0.0
    for i, v in enumerate(x):
        prev = v + lam * prev; a[i] = prev
    return a


def unpack(p):
    lin = p[:NL]; beta = p[NL:NL + C]; lam = p[NL + C:NL + 2 * C]; lk = p[NL + 2 * C:]
    return lin, beta, lam, lk


def Kof(lam, lk):
    return np.exp(lk) * MEAN_ON / (1 - lam)


def media_contrib(Sm, beta, lam, lk):
    K = Kof(lam, lk)
    out = np.empty_like(Sm)
    for c in range(C):
        a = adstock(Sm[c], lam[c]); out[c] = beta[c] * a / (a + K[c])
    return out


def window_iroas(Sm, beta, lam, lk, c, i0, i1):
    """model iROAS for a holdout: switch spend off in [i0,i1), read effect until i1+4"""
    K = Kof(lam, lk)[c]
    a = adstock(Sm[c], lam[c]); alt = Sm[c].copy(); alt[i0:i1] = 0; a2 = adstock(alt, lam[c])
    j1 = min(len(a), i1 + 4)
    inc = beta[c] * (a / (a + K) - a2 / (a2 + K))[i0:j1].sum()
    return inc * 1e6 / (Sm[c, i0:i1].sum() * 1e5)


SIG = 0.03 * Y.mean()


def residuals(p, Sm, Ym, X, tests, calibrate, w_cal=1.0):
    lin, beta, lam, lk = unpack(p)
    yhat = X @ lin + media_contrib(Sm, beta, lam, lk).sum(0)
    r = [(Ym - yhat) / SIG]
    r.append(lk / 0.7)                       # prior: saturation K near typical adstocked spend
    r.append((lam - 0.35) / 0.35)            # prior: moderate carryover
    if calibrate:
        cal = [w_cal * (window_iroas(Sm, beta, lam, lk, tt["ch"], tt["i0"], tt["i1"]) - tt["iroas_draw"]) / tt["se"]
               for tt in tests if tt["i1"] <= Sm.shape[1]]
        r.append(np.array(cal))
    return np.concatenate(r)


def bounds():
    lo = np.r_[np.full(NL, -np.inf), np.zeros(C), np.zeros(C), np.full(C, np.log(0.15))]
    hi = np.r_[np.full(NL, np.inf), np.full(C, 20.0), np.full(C, 0.85), np.full(C, np.log(5.0))]
    return lo, hi


def fit(Sm, Ym, tests, calibrate, starts=6, init=None):
    n = Sm.shape[1]; X = controls(n)
    lo, hi = bounds(); best = None
    dead = np.where(np.abs(X).sum(0) == 0)[0]          # e.g. an event that never happened in the training window
    lo[dead] = -1e-9; hi[dead] = 1e-9
    inits = [init] if init is not None else []
    while len(inits) < starts:
        lam0 = rng.uniform(0.05, 0.7, C); lk0 = rng.uniform(-0.7, 0.7)
        lin0 = np.linalg.lstsq(X, Ym, rcond=None)[0] * 0.7
        inits.append(np.r_[lin0, np.full(C, 0.5), lam0, np.full(C, lk0)])
    for p0 in inits:
        p0 = np.clip(p0, lo + 1e-10, hi - 1e-10)
        res = least_squares(residuals, p0, bounds=(lo, hi), args=(Sm, Ym, X, tests, calibrate),
                            method="trf", max_nfev=3000, x_scale="jac")
        if best is None or res.cost < best.cost:
            best = res
    return best.x


tests = [dict(tt, iroas_draw=tt["iroas"]) for tt in raw["tests"]]

t0 = time.time()
p_unc = fit(S, Y, tests, calibrate=False, starts=8)
p_cal = fit(S, Y, tests, calibrate=True, starts=8)
print("point fits %.1fs" % (time.time() - t0))


def summarize(p, Sm=S):
    lin, beta, lam, lk = unpack(p)
    mc = media_contrib(Sm, beta, lam, lk)
    yhat = controls(Sm.shape[1]) @ lin + mc.sum(0)
    return mc, yhat


mc_unc, yhat_unc = summarize(p_unc)
mc_cal, yhat_cal = summarize(p_cal)
roi = lambda mc: mc.sum(1) * 1e6 / (S.sum(1) * 1e5)


def fit_stats(yhat):
    r2 = 1 - ((Y - yhat) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
    mape = np.mean(np.abs(Y - yhat) / Y)
    return float(r2), float(mape)

# ---------- block bootstrap ----------
def bootstrap(p_hat, calibrate, B=40, block=4):
    _, yhat = summarize(p_hat); resid = Y - yhat
    reps = []
    nb = int(np.ceil(N / block))
    for b in range(B):
        starts = rng.integers(0, N - block + 1, nb)
        e = np.concatenate([resid[s:s + block] for s in starts])[:N]
        Yb = yhat + e
        tb = [dict(tt, iroas_draw=float(tt["iroas"] + rng.normal(0, tt["se"]))) for tt in raw["tests"]]
        reps.append(fit(S, Yb, tb, calibrate, starts=1, init=p_hat))
    return np.array(reps)

t0 = time.time()
R_unc = bootstrap(p_unc, False)
R_cal = bootstrap(p_cal, True)
print("bootstrap %.1fs" % (time.time() - t0))


def roi_ci(R):
    rois = np.array([roi(summarize(p)[0]) for p in R])
    return np.percentile(rois, 5, 0), np.percentile(rois, 95, 0)

unc_lo, unc_hi = roi_ci(R_unc)
cal_lo, cal_hi = roi_ci(R_cal)

# ---------- response curves (steady state, weekly) ----------
S_last52 = S[:, -52:]
REF = np.array([S_last52[c][S_last52[c] > 0].mean() for c in range(C)])   # typical weekly level when live


def steady(p, c, s):
    _, beta, lam, lk = unpack(p)
    K = Kof(lam, lk)[c]; a = s / (1 - lam[c])
    return beta[c] * a / (a + K)          # R$ mi / week


GRID = np.linspace(0, 2.0, 41)
curves = []
for c in range(C):
    xs = GRID * REF[c]
    y_pt = [steady(p_cal, c, s) for s in xs]
    band = np.array([[steady(p, c, s) for s in xs] for p in R_cal])
    eps = REF[c] * 0.01
    mroi = (steady(p_cal, c, REF[c] + eps) - steady(p_cal, c, REF[c] - eps)) / (2 * eps) * 10
    mroi_b = np.array([(steady(p, c, REF[c] + eps) - steady(p, c, REF[c] - eps)) / (2 * eps) * 10 for p in R_cal])
    aroi = steady(p_cal, c, REF[c]) / REF[c] * 10
    curves.append({
        "ref": round(float(REF[c] * 1e5), 0),
        "x": [round(float(v * 1e5), 0) for v in xs],
        "y": [round(float(v * 1e6), 0) for v in y_pt],
        "lo": [round(float(v * 1e6), 0) for v in np.percentile(band, 5, 0)],
        "hi": [round(float(v * 1e6), 0) for v in np.percentile(band, 95, 0)],
        "mroi": round(float(mroi), 3), "mroi_lo": round(float(np.percentile(mroi_b, 5)), 3),
        "mroi_hi": round(float(np.percentile(mroi_b, 95)), 3), "aroi": round(float(aroi), 3),
    })

# ---------- reallocation for next quarter (same total weekly budget) ----------
B_TOTAL = REF.sum()
# Guardrail: only channels with an incrementality test can move (+-40%); untested
# channels stay at their current level until a test exists.
TESTED = sorted({tt["ch"] for tt in raw["tests"]})
lo_b = np.array([0.6 * REF[c] if c in TESTED else REF[c] * 0.999999 for c in range(C)])
hi_b = np.array([1.4 * REF[c] if c in TESTED else REF[c] * 1.000001 for c in range(C)])


def neg_total(s, p):
    return -sum(steady(p, c, s[c]) for c in range(C))

cons = [{"type": "eq", "fun": lambda s: s.sum() - B_TOTAL}]
opt = minimize(neg_total, REF.copy(), args=(p_cal,), bounds=list(zip(lo_b, hi_b)), constraints=cons, method="SLSQP")
s_new = opt.x
gain_pt = (-neg_total(s_new, p_cal) + neg_total(REF, p_cal)) * 13 * 1e6
gains = np.array([(-neg_total(s_new, p) + neg_total(REF, p)) * 13 * 1e6 for p in R_cal])
realloc = {
    "weekly_total": round(float(B_TOTAL * 1e5), 0),
    "current": [round(float(v * 1e5), 0) for v in REF],
    "proposed": [round(float(v * 1e5), 0) for v in s_new],
    "gain_13w": round(float(gain_pt), 0),
    "gain_lo": round(float(np.percentile(gains, 5)), 0), "gain_hi": round(float(np.percentile(gains, 95)), 0),
    "p_positive": round(float((gains > 0).mean()), 3), "tested": TESTED,
    "mroi_after": [round(float((steady(p_cal, c, s_new[c] * 1.01) - steady(p_cal, c, s_new[c] * 0.99)) / (0.02 * s_new[c]) * 10), 3) for c in range(C)],
}

# ---------- grade against the planted truth ----------
TP = raw["true_params"]


def steady_true(c, s_rs):
    q = TP[CH[c]]; a = s_rs / (1 - q["lam"])
    return q["beta"] * a / (a + q["K"])

true_mroi = []
for c in range(C):
    r0 = REF[c] * 1e5; e = r0 * 0.01
    true_mroi.append(round(float((steady_true(c, r0 + e) - steady_true(c, r0 - e)) / (2 * e)), 3))
true_gain = sum(steady_true(c, s_new[c] * 1e5) - steady_true(c, REF[c] * 1e5) for c in range(C)) * 13
realloc["true_gain_13w"] = round(float(true_gain), 0)
realloc["true_mroi"] = true_mroi

# ---------- backtest: fit on first 92 weeks, forecast last 12 with actual spend ----------
NT = 92
tests_tr = [tt for tt in tests if tt["i1"] <= NT]
p_bt = fit(S[:, :NT], Y[:NT], tests_tr, calibrate=True, starts=6)
lin, beta, lam, lk = unpack(p_bt)
yhat_bt = controls(N) @ lin + media_contrib(S, beta, lam, lk).sum(0)
sig_tr = np.std(Y[:NT] - yhat_bt[:NT], ddof=1)
bt_mape = float(np.mean(np.abs(Y[NT:] - yhat_bt[NT:]) / Y[NT:]))
backtest = {"train_weeks": NT, "pred": [round(float(v * 1e6), 0) for v in yhat_bt],
            "sigma": round(float(sig_tr * 1e6), 0), "mape_oos": round(bt_mape, 4),
            "mape_in": round(float(np.mean(np.abs(Y[:NT] - yhat_bt[:NT]) / Y[:NT])), 4)}

# ---------- plan vs actual: forecast made at planning time (data until Dec/2025) ----------
i2026 = next(i for i, w in enumerate(weeks) if w >= "2026-01-01")
tests_pl = [tt for tt in tests if tt["i1"] <= i2026]
p_pl = fit(S[:, :i2026], Y[:i2026], tests_pl, calibrate=True, starts=6)
lin, beta, lam, lk = unpack(p_pl)
S_planpath = S.copy(); S_planpath[:, i2026:] = P[:, i2026:]
mc_plan = media_contrib(S_planpath, beta, lam, lk)
mc_act = media_contrib(S, beta, lam, lk)
Xf = controls(N)
# planning assumption: TikTok Shop organic ramp is held flat at its Dec/2025 level
# (a linear ramp extrapolated a full year ahead is not a defensible plan)
Xf[i2026:, 6] = Xf[i2026 - 1, 6]
ctrl = Xf @ lin
fc_plan = ctrl + mc_plan.sum(0)
fc_act = ctrl + mc_act.sum(0)

# ---------- write ----------
out = {
    "fit": {
        "unc": {"r2": fit_stats(yhat_unc)[0], "mape": fit_stats(yhat_unc)[1]},
        "cal": {"r2": fit_stats(yhat_cal)[0], "mape": fit_stats(yhat_cal)[1]},
        "unc_lam": unpack(p_unc)[2].round(3).tolist(), "cal_lam": unpack(p_cal)[2].round(3).tolist(),
        "cal_test_fit": [round(float(window_iroas(S, *unpack(p_cal)[1:], tt["ch"], tt["i0"], tt["i1"])), 3) for tt in raw["tests"]],
        "unc_test_fit": [round(float(window_iroas(S, *unpack(p_unc)[1:], tt["ch"], tt["i0"], tt["i1"])), 3) for tt in raw["tests"]],
        "boot_B": int(len(R_cal)),
    },
    "roi": {
        "unc": roi(mc_unc).round(3).tolist(), "unc_lo": unc_lo.round(3).tolist(), "unc_hi": unc_hi.round(3).tolist(),
        "cal": roi(mc_cal).round(3).tolist(), "cal_lo": cal_lo.round(3).tolist(), "cal_hi": cal_hi.round(3).tolist(),
    },
    "contrib_unc": (mc_unc * 1e6).round(0).tolist(),
    "contrib_cal": (mc_cal * 1e6).round(0).tolist(),
    "fit_cal": (yhat_cal * 1e6).round(0).tolist(),
    "curves": curves, "realloc": realloc, "backtest": backtest,
    "plan": {"i2026": i2026, "fc_plan": (fc_plan * 1e6).round(0).tolist(), "fc_act": (fc_act * 1e6).round(0).tolist(),
             "mc_plan": (mc_plan * 1e6).round(0).tolist(), "mc_act": (mc_act * 1e6).round(0).tolist()},
}
(ROOT / "data" / "model.json").write_text(json.dumps(out))

tr = np.array(raw["true_contrib"]).sum(1) / np.array(raw["spend"]).sum(1)
print("fit unc R2 %.3f MAPE %.3f | cal R2 %.3f MAPE %.3f" % (*fit_stats(yhat_unc), *fit_stats(yhat_cal)))
for c in range(C):
    print(f"{CH[c]:9s} true {tr[c]:.2f} | unc {roi(mc_unc)[c]:.2f} [{unc_lo[c]:.2f},{unc_hi[c]:.2f}] | cal {roi(mc_cal)[c]:.2f} [{cal_lo[c]:.2f},{cal_hi[c]:.2f}] | mROI {curves[c]['mroi']:.2f} ref {REF[c]*1e5:,.0f} -> {s_new[c]*1e5:,.0f}")
print("realloc gain 13w %.0f [%.0f, %.0f] p+ %.2f" % (gain_pt, realloc['gain_lo'], realloc['gain_hi'], realloc['p_positive']))
print("true mROI", true_mroi, "true gain", round(true_gain))
print("backtest MAPE in %.3f oos %.3f" % (backtest['mape_in'], bt_mape))
print("plan: 2026 fc_plan %.1fM fc_act %.1fM actual %.1fM" % (fc_plan[i2026:].sum(), fc_act[i2026:].sum(), Y[i2026:].sum()))
