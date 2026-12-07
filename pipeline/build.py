"""
Triangula · assemble the dashboard payload, compute the Python side of the
Python x JavaScript crosscheck, and inject everything into the HTML template.

Output: docs/index.html (single file, Chart.js inlined, opens offline)
"""
import json, math, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
raw = json.loads((ROOT / "data" / "raw.json").read_text())
mod = json.loads((ROOT / "data" / "model.json").read_text())

N = raw["meta"]["n_weeks"]; CHID = raw["channels"]; C = len(CHID)
i26 = mod["plan"]["i2026"]
LABELS = {
    "gmvmax":   ("TikTok Shop · GMV Max", "TikTok Shop · GMV Max", "GMV Max"),
    "creators": ("TikTok Shop · Creators & LIVE", "TikTok Shop · Creators & LIVE", "Creators"),
    "ttbrand":  ("TikTok · Marca (TopView/Reach)", "TikTok · Brand (TopView/Reach)", "TikTok Marca"),
    "meta":     ("Meta · Advantage+ & Reach", "Meta · Advantage+ & Reach", "Meta"),
    "youtube":  ("YouTube", "YouTube", "YouTube"),
    "search":   ("Google Search & PMax", "Google Search & PMax", "Search"),
    "spotify":  ("Spotify Ads", "Spotify Ads", "Spotify"),
}
tested = set(mod["realloc"]["tested"])
ch = [{"id": c, "pt": LABELS[c][0], "en": LABELS[c][1], "short": LABELS[c][2], "tested": i in tested}
      for i, c in enumerate(CHID)]

R = lambda v: int(round(v))
F = []
for w in range(N):
    for c in range(C):
        post = w >= i26
        F.append([w, c, R(raw["spend"][c][w]), R(raw["plan"][c][w]) if post else -1, R(raw["impr"][c][w]),
                  R(raw["attrib"][c][w]), R(mod["contrib_cal"][c][w]), R(mod["contrib_unc"][c][w]),
                  R(raw["true_contrib"][c][w]),
                  R(mod["plan"]["mc_plan"][c][w]) if post else -1, R(mod["plan"]["mc_act"][c][w]) if post else -1])
W = []
bt = mod["backtest"]
for w in range(N):
    post = w >= i26
    W.append([w, R(raw["revenue"][w]), R(raw["tts_gmv"][w]), R(mod["fit_cal"][w]), R(raw["true_base"][w]),
              R(mod["plan"]["fc_plan"][w]) if post else -1, R(mod["plan"]["fc_act"][w]) if post else -1,
              R(bt["pred"][w])])

# ---------- Python side of the crosscheck (computed independently from the arrays above) ----------
sp = np.array(raw["spend"]).sum(1); at = np.array(raw["attrib"]).sum(1)
ca = np.array(mod["contrib_cal"]).sum(1)


def bl_stats(b):
    pc = b["x_c"] / b["n_c"]; pe = b["x_e"] / b["n_e"]
    lift = pe - pc
    se = math.sqrt(pc * (1 - pc) / b["n_c"] + pe * (1 - pe) / b["n_e"])
    z = lift / se
    p = math.erfc(abs(z) / math.sqrt(2))
    return {"pc": pc, "pe": pe, "lift": lift, "rel": lift / pc, "z": z, "p": p,
            "lo": lift - 1.645 * se, "hi": lift + 1.645 * se,
            "cpl": b["spend"] / (b["reach"] * lift) if (p < 0.05 and lift > 0) else -1}

plan26 = sum(raw["plan"][c][w] for c in range(C) for w in range(i26, N))
act26 = sum(raw["spend"][c][w] for c in range(C) for w in range(i26, N))
fcp = sum(mod["plan"]["fc_plan"][w] for w in range(i26, N))
fca = sum(mod["plan"]["fc_act"][w] for w in range(i26, N))
rev26 = sum(raw["revenue"][w] for w in range(i26, N))
py = {
    "total_spend": float(sp.sum()), "total_revenue": float(sum(raw["revenue"])),
    "spend_by_ch": sp.tolist(), "attrib_by_ch": at.tolist(), "cal_by_ch": ca.tolist(),
    "roi_cal_full": (ca / sp).tolist(),
    "plan26": plan26, "act26": act26, "fc_plan26": fcp, "fc_act26": fca, "rev26": rev26,
    "spend_effect26": sum(mod["plan"]["mc_act"][c][w] - mod["plan"]["mc_plan"][c][w] for c in range(C) for w in range(i26, N)),
    "perf_effect26": rev26 - fca,
    "bl": [bl_stats(b) for b in raw["brand_lift"]],
    "test_factor": [t["iroas"] / t["plat_roas"] for t in raw["tests"]],
}

data = {
    "ch": ch, "weeks": raw["weeks"], "i2026": i26, "launch": raw["meta"]["launch_idx"],
    "events": raw["events"], "F": F, "W": W,
    "roi": mod["roi"], "curves": mod["curves"], "realloc": mod["realloc"],
    "backtest": {k: v for k, v in bt.items() if k != "pred"}, "fit": mod["fit"],
    "tests": raw["tests"], "bl": raw["brand_lift"], "py": py,
    "true_roi": (np.array(raw["true_contrib"]).sum(1) / sp).round(3).tolist(),
    "true_lam": [raw["true_params"][c]["lam"] for c in CHID],
}
payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
fp = hashlib.sha256(payload.encode()).hexdigest()[:10]

tpl = (ROOT / "src" / "template.html").read_text()
chart = (ROOT / "node_modules" / "chart.js" / "dist" / "chart.umd.js").read_text()
html = (tpl.replace("/*__CHARTJS__*/", chart)
           .replace("__DATA__", payload)
           .replace("__FP__", fp))
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "index.html").write_text(html)
(ROOT / "data" / "dashboard_data.json").write_text(payload)
print("docs/index.html", round(len(html) / 1024), "KB · fingerprint", fp, "· F rows", len(F))
