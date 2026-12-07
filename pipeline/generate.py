"""
Triangula · synthetic data generator with a planted ground truth.

Fictitious global audio brand ("Vantra Audio") selling in Brazil through its own
site, marketplaces and TikTok Shop (from the Brazilian launch in May 2025).
104 weeks, 7 media channels. Because the data is synthetic we KNOW the true
incremental effect of every channel, so every measurement method in the
dashboard (platform attribution, lift tests, MMM) can be graded against it.

Output: data/raw.json (consumed by model.py)
"""
import json, math
from datetime import date, timedelta
from pathlib import Path
import numpy as np

SEED = 42
rng = np.random.default_rng(SEED)
OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)

START = date(2024, 12, 2)          # Monday
N = 104                            # last week starts 2026-11-23
weeks = [START + timedelta(days=7 * i) for i in range(N)]
TTS_LAUNCH = date(2025, 5, 12)     # first full week after TikTok Shop BR launch
launch_idx = next(i for i, d in enumerate(weeks) if d >= TTS_LAUNCH)

CHANNELS = [
    # id, adstock decay, saturation K multiplier, target true ROI, platform inflation
    ("gmvmax",   0.15, 0.6, 2.6, 1.10),
    ("creators", 0.35, 1.0, 2.2, 1.35),
    ("ttbrand",  0.60, 1.5, 1.7, 0.25),
    ("meta",     0.30, 0.9, 2.0, 1.70),
    ("youtube",  0.55, 2.0, 1.5, 0.45),
    ("search",   0.05, 0.5, 1.1, 1.20),
    ("spotify",  0.50, 2.5, 1.4, 0.15),
]
C = len(CHANNELS)


def wk_contains(d0, target):
    return d0 <= target < d0 + timedelta(days=7)


def nth_sunday(y, m, n):
    d = date(y, m, 1)
    d += timedelta(days=(6 - d.weekday()) % 7)
    return d + timedelta(days=7 * (n - 1))


def black_friday(y):
    d = date(y, 11, 30)
    while d.weekday() != 4:
        d -= timedelta(days=1)
    return d


# ---------- calendar / events ----------
ev = {k: np.zeros(N) for k in ["bf", "prebf", "natal1", "natal2", "maes", "pais", "mega", "launch"]}
for i, d in enumerate(weeks):
    for y in (2024, 2025, 2026):
        bf = black_friday(y)
        if wk_contains(d, bf): ev["bf"][i] = 1
        if wk_contains(d, bf - timedelta(days=7)): ev["prebf"][i] = 1
        xmas = date(y, 12, 25)
        if wk_contains(d, xmas - timedelta(days=7)): ev["natal1"][i] = 1
        if wk_contains(d, xmas - timedelta(days=14)): ev["natal2"][i] = 1
        if wk_contains(d, nth_sunday(y, 5, 2) - timedelta(days=1)): ev["maes"][i] = 1
        if wk_contains(d, nth_sunday(y, 8, 2) - timedelta(days=1)): ev["pais"][i] = 1
        for mm in (9, 10, 11, 12):          # TikTok Shop mega sale days 9.9 10.10 11.11 12.12
            if d >= TTS_LAUNCH and wk_contains(d, date(y, mm, mm)): ev["mega"][i] = 1
    if date(2026, 3, 9) <= d < date(2026, 4, 6): ev["launch"][i] = 1   # new earbuds launch

t = np.arange(N)
season = 1 + 0.08 * np.sin(2 * np.pi * (t + 10) / 52) + 0.04 * np.cos(4 * np.pi * t / 52)
jan = np.array([1.0 if d.month != 1 else 0.85 for d in weeks])
event_mult = (1 + 0.85 * ev["bf"] + 0.22 * ev["prebf"] + 0.55 * ev["natal1"] + 0.35 * ev["natal2"]
              + 0.30 * ev["maes"] + 0.25 * ev["pais"] + 0.10 * ev["launch"])
core_base = 1_550_000 * (1 + 0.0018 * t) * season * jan * event_mult
# TikTok Shop organic store sales (logistic ramp after launch, boosted on mega sale days)
tt = np.clip(t - launch_idx, 0, None)
tts_org_share = np.where(t >= launch_idx, 0.20 / (1 + np.exp(-(tt - 28) / 9)), 0.0)
tts_organic = core_base * tts_org_share * (1 + 0.6 * ev["mega"])
base = core_base + tts_organic

# ---------- spend (actual) ----------
def flight(starts, length, level):
    s = np.zeros(N)
    for st in starts:
        s[st:st + length] = level
    return s

idx = lambda d: next(i for i, w in enumerate(weeks) if w >= d)
burst_q4_25 = idx(date(2025, 11, 3)); burst_q4_24 = 0
burst_maes25 = idx(date(2025, 4, 21)); burst_maes26 = idx(date(2026, 4, 20))
burst_pais25 = idx(date(2025, 7, 21)); burst_pais26 = idx(date(2026, 7, 20))
burst_launch = idx(date(2026, 3, 2)); burst_q4_26 = idx(date(2026, 11, 2))

noise = lambda sd=0.08: np.exp(rng.normal(0, sd, N))
on = (t >= launch_idx).astype(float)
ramp = np.clip((t - launch_idx) / 20, 0, 1) * on

spend = np.zeros((C, N))
# GMV Max: always-on after launch, scaling, extra on mega sale days and Q4
spend[0] = on * (60_000 + 110_000 * ramp) * (1 + 0.5 * ev["mega"] + 0.6 * ev["bf"] + 0.3 * ev["prebf"]) * noise()
# Creators & LIVE (commissions + seeding + live hosts)
# Creators & LIVE: monthly payday live marathons (week with the 5th), fast ramp, and the
# affiliate program PAUSED in Jan-Feb/2026 to renegotiate commissions (a natural experiment)
payday = np.array([1.0 if any((d + timedelta(days=k)).day == 5 for k in range(7)) else 0.0 for d in weeks])
pause = np.array([0.0 if date(2026, 1, 5) <= d < date(2026, 3, 2) else 1.0 for d in weeks])
ramp_fast = np.clip((t - launch_idx) / 8, 0, 1) * on
spend[1] = on * pause * (45_000 + 40_000 * ramp_fast) * (1 + 1.4 * payday + 0.3 * ev["bf"]) * noise(0.15)
# TikTok brand (TopView / Reach & Frequency) flighted
spend[2] = (flight([burst_q4_24, burst_maes25, burst_pais25, burst_q4_25, burst_launch, burst_maes26, burst_pais26, burst_q4_26], 4, 230_000)
            + 15_000) * noise(0.1)
# Meta always-on + bursts
spend[3] = (140_000 + flight([burst_q4_24, burst_maes25, burst_pais25, burst_q4_25, burst_maes26, burst_pais26, burst_q4_26], 4, 90_000)
            + flight([burst_launch], 5, 60_000)) * noise()
# YouTube flighted
spend[4] = flight([burst_q4_24, burst_maes25, burst_q4_25, burst_launch, burst_pais26, burst_q4_26], 5, 170_000) * noise(0.1)
# Search & PMax follows demand (correlated with base -> classic MMM confounder)
spend[5] = 0.065 * core_base * noise(0.06)
# Spotify Ads flighted (audio + video takeovers), aligned with launch & gifting moments
spend[6] = flight([burst_maes25, burst_q4_25, burst_launch, burst_pais26, burst_q4_26], 4, 55_000) * noise(0.1)
spend = np.round(spend, 0)

# ---------- true response ----------
def adstock(x, lam):
    a = np.zeros_like(x, dtype=float); prev = 0.0
    for i, v in enumerate(x):
        prev = v + lam * prev; a[i] = prev
    return a

true = {}
contrib = np.zeros((C, N))
for c, (cid, lam, kmult, roi, infl) in enumerate(CHANNELS):
    a = adstock(spend[c], lam)
    K = kmult * a[a > 0].mean()
    h = a / (a + K)
    beta = roi * spend[c].sum() / h.sum()
    contrib[c] = beta * h
    true[cid] = {"lam": lam, "K": float(K), "beta": float(beta)}

eps = rng.normal(0, 0.025, N)
revenue = (base + contrib.sum(0)) * (1 + eps)
revenue = np.round(revenue, 0)
# TikTok Shop GMV (part of revenue that happens inside the shop)
tts_gmv = on * (tts_organic + 0.92 * contrib[0] + 0.95 * contrib[1] + 0.30 * contrib[2]) * (1 + rng.normal(0, 0.02, N))

# ---------- platform-reported (attributed) revenue ----------
attrib = np.zeros((C, N))
for c, (cid, lam, kmult, roi, infl) in enumerate(CHANNELS):
    attrib[c] = contrib[c] * infl * np.exp(rng.normal(0, 0.10, N))
attrib[0] += 0.50 * tts_organic           # GMV Max reports on whole-store GMV incl. organic
attrib[5] += 0.20 * core_base              # search harvests brand demand that exists anyway
attrib = np.round(attrib, 0)

# ---------- delivery ----------
cpm_base = [14, 9, 11, 18, 22, 0, 26]       # search uses clicks instead, handled below
impr = np.zeros((C, N))
q4 = np.array([1.25 if d.month in (11, 12) else 1.0 for d in weeks])
for c in range(C):
    if c == 5:
        cpc = 1.35 * q4 * np.exp(rng.normal(0, 0.05, N))
        impr[c] = spend[c] / cpc * 22         # ~4.5% CTR proxy -> impressions
    else:
        cpm = cpm_base[c] * q4 * np.exp(rng.normal(0, 0.06, N))
        impr[c] = spend[c] / cpm * 1000
impr = np.round(impr, 0)

# ---------- media plan (made in Dec/2025 for 2026) ----------
# Planned monthly budget per channel; actual deviates for operational reasons.
dev_by_ch = {
    0: lambda m: 0.80 if m >= 9 else 0.95,   # GMV Max scaled ABOVE plan in Q3/Q4 (plan = actual*0.8)
    1: lambda m: 0.90,
    2: lambda m: 1.00,
    3: lambda m: 0.92,                       # Meta over-delivered vs plan
    4: lambda m: 1.25 if m in (7, 8) else 1.05,   # YouTube under-delivered (inventory) in Jul/Aug
    5: lambda m: 1.00,
    6: lambda m: 1.10,
}
plan = np.zeros((C, N))
for i, d in enumerate(weeks):
    if d.year == 2026:
        for c in range(C):
            plan[c, i] = round(spend[c, i] * dev_by_ch[c](d.month) * math.exp(rng.normal(0, 0.03)), 0)
plan[plan < 0] = 0

# ---------- incrementality tests (measured against the truth + sampling noise) ----------
def window(d0, n):
    i0 = idx(d0); return i0, i0 + n

TESTS = [
    # id, channel, design, start, weeks, relative SE
    ("T1", 0, "conversion_lift", date(2025, 9, 1), 4, 0.12),
    ("T2", 3, "conversion_lift", date(2025, 10, 6), 4, 0.10),
    ("T3", 5, "geo_matched", date(2026, 2, 2), 6, 0.18),
    ("T4", 4, "geo_matched", date(2026, 7, 20), 6, 0.20),
    ("T5", 0, "conversion_lift", date(2026, 9, 7), 4, 0.11),
]
tests = []
for tid, c, design, d0, n, rse in TESTS:
    i0, i1 = window(d0, n)
    # true incremental revenue in window incl. carryover for 8 weeks after (what a holdout read captures over its read window)
    s_alt = spend[c].copy(); s_alt[i0:i1] = 0
    a_alt = adstock(s_alt, CHANNELS[c][1]); K = true[CHANNELS[c][0]]["K"]; b = true[CHANNELS[c][0]]["beta"]
    inc_true = (contrib[c] - b * a_alt / (a_alt + K))[i0:min(N, i1 + 4)].sum()
    sp = spend[c, i0:i1].sum()
    iroas_true = inc_true / sp
    iroas_meas = iroas_true * (1 + rng.normal(0, rse * 0.6))
    se = iroas_meas * rse
    plat = attrib[c, i0:i1].sum() / sp
    tests.append({"id": tid, "ch": c, "design": design, "start": d0.isoformat(), "weeks": n,
                  "i0": int(i0), "i1": int(i1), "spend": float(sp),
                  "iroas": round(float(iroas_meas), 3), "se": round(float(se), 3),
                  "iroas_true": round(float(iroas_true), 3), "plat_roas": round(float(plat), 3)})

# ---------- brand lift studies (control vs exposed survey) ----------
BL = [
    # id, channel, campaign, start, metric, n_ctrl, n_exp, p_ctrl, true lift (pp), reach (people)
    ("B1", 2, "launch_topview", date(2026, 3, 2), "recall", 1800, 1900, 0.142, 0.118, 9_400_000),
    ("B2", 2, "launch_topview", date(2026, 3, 2), "awareness", 1800, 1900, 0.231, 0.054, 9_400_000),
    ("B3", 2, "launch_topview", date(2026, 3, 2), "consideration", 1800, 1900, 0.118, 0.021, 9_400_000),
    ("B4", 4, "launch_youtube", date(2026, 3, 2), "recall", 1500, 1550, 0.128, 0.091, 7_100_000),
    ("B5", 4, "launch_youtube", date(2026, 3, 2), "awareness", 1500, 1550, 0.236, 0.047, 7_100_000),
    ("B6", 4, "launch_youtube", date(2026, 3, 2), "consideration", 1500, 1550, 0.121, 0.026, 7_100_000),
    ("B7", 6, "launch_audio", date(2026, 3, 2), "recall", 1100, 1150, 0.097, 0.083, 3_200_000),
    ("B8", 6, "launch_audio", date(2026, 3, 2), "awareness", 1100, 1150, 0.219, 0.041, 3_200_000),
    ("B9", 6, "launch_audio", date(2026, 3, 2), "consideration", 1100, 1150, 0.109, 0.012, 3_200_000),
    ("B10", 3, "maes_reach", date(2026, 4, 20), "recall", 2000, 2100, 0.155, 0.044, 12_800_000),
    ("B11", 3, "maes_reach", date(2026, 4, 20), "awareness", 2000, 2100, 0.247, 0.016, 12_800_000),
    ("B12", 3, "maes_reach", date(2026, 4, 20), "intent", 2000, 2100, 0.083, 0.009, 12_800_000),
    ("B13", 2, "q4_reach", date(2026, 11, 2), "recall", 1700, 1750, 0.168, 0.097, 8_600_000),
    ("B14", 2, "q4_reach", date(2026, 11, 2), "intent", 1700, 1750, 0.094, 0.028, 8_600_000),
]
brand_lift = []
for bid, c, camp, d0, metric, nc, ne, pc, lift, reach in BL:
    xc = int(rng.binomial(nc, pc))
    xe = int(rng.binomial(ne, pc + lift))
    i0 = idx(d0)
    n_w = 5 if c == 4 else 4
    camp_spend = float(spend[c, i0:i0 + n_w].sum())
    brand_lift.append({"id": bid, "ch": c, "camp": camp, "start": d0.isoformat(), "metric": metric,
                       "n_c": nc, "x_c": xc, "n_e": ne, "x_e": xe, "reach": reach,
                       "spend": round(camp_spend, 0), "true_lift": lift})

raw = {
    "meta": {"seed": SEED, "start": START.isoformat(), "n_weeks": N, "launch_idx": int(launch_idx)},
    "weeks": [d.isoformat() for d in weeks],
    "channels": [c[0] for c in CHANNELS],
    "events": {k: v.astype(int).tolist() for k, v in ev.items()},
    "spend": spend.tolist(), "plan": plan.tolist(), "impr": impr.tolist(),
    "attrib": attrib.tolist(), "true_contrib": np.round(contrib, 0).tolist(),
    "revenue": revenue.tolist(), "tts_gmv": np.round(tts_gmv, 0).tolist(),
    "true_base": np.round(base, 0).tolist(),
    "true_params": true,
    "tests": tests, "brand_lift": brand_lift,
}
(OUT / "raw.json").write_text(json.dumps(raw))

# quick sanity print
tot_sp = spend.sum(1)
print("weeks", weeks[0], "->", weeks[-1], "launch idx", launch_idx)
for c, ch in enumerate(CHANNELS):
    print(f"{ch[0]:9s} spend {tot_sp[c]/1e6:6.2f}M  trueROI {contrib[c].sum()/tot_sp[c]:.2f}  platROAS {attrib[c].sum()/tot_sp[c]:.2f}")
print("revenue total %.1fM  media share %.1f%%" % (revenue.sum() / 1e6, 100 * contrib.sum() / revenue.sum()))
print("tests", [(x["id"], x["iroas"], x["iroas_true"], x["plat_roas"]) for x in tests])
