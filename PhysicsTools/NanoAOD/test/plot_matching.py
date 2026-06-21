"""
PF ↔ CaloTower matching analysis in the HF region (|η| > 3).
Usage: python3 plot_matching.py [input.root] [--suffix LABEL]

Requires: RecoPFCand_* and CaloTower_* branches (produced with saveCollections=True).

Output with --suffix data:
  plots/data/<name>.png/.pdf
  html/data/matching.html
"""
import ROOT
import numpy as np
import os
import argparse
import array


parser = argparse.ArgumentParser(description="PF-CaloTower matching in HF")
parser.add_argument("infile", nargs="?", default="step0_1000evts.root",
                    help="Input ROOT file (default: step0_1000evts.root)")
parser.add_argument("--suffix", default="",
                    help="Output label: plots go to plots/<suffix>/, HTML to html/<suffix>/matching.html")
args = parser.parse_args()

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)

SUFFIX    = args.suffix
PLOTS_DIR = f"plots/{SUFFIX}" if SUFFIX else "plots"
HTML_DIR  = f"html/{SUFFIX}"  if SUFFIX else "html"
IMG_REL   = os.path.relpath(PLOTS_DIR, HTML_DIR) + "/"

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(HTML_DIR,  exist_ok=True)

infile = args.infile
print(f"Input:  {infile}")
print(f"Suffix: {SUFFIX!r}  →  plots → {PLOTS_DIR}/  html → {HTML_DIR}/matching.html")

df = ROOT.RDataFrame("Events", infile)
cols = set(str(c) for c in df.GetColumnNames())
for req in ("RecoPFCand_pt", "CaloTower_pt"):
    if req not in cols:
        raise RuntimeError(f"Required branch '{req}' not in file — rerun with saveCollections=True")

# ── helpers ────────────────────────────────────────────────────────────────────
def legend(entries, x1=0.55, y1=0.18, x2=0.88, y2=0.42):
    leg = ROOT.TLegend(x1, y1, x2, y2)
    leg.SetBorderSize(0); leg.SetFillStyle(0); leg.SetTextSize(0.042)
    for h, lbl, opt in entries:
        leg.AddEntry(h, lbl, opt)
    return leg

def save(c, name):
    c.SaveAs(f"{PLOTS_DIR}/{name}.png")
    c.SaveAs(f"{PLOTS_DIR}/{name}.pdf")
    print(f"  {PLOTS_DIR}/{name}.png")

saved = []
alive = []

# ── create all histograms before the event loop ────────────────────────────────
PHI_BINS = 36;  PHI_LO = -3.15;  PHI_HI = 3.15
DIST_PHI_BINS = PHI_BINS // 2   # 18 bins — halved to wash out tower-granularity artefact
ETA_BINS = 50;  ETA_LO = -5.5;   ETA_HI = 5.5

# Combined: TH2F + TProfile for three quantities
h2_dphi    = ROOT.TH2F("h2_dphi",    ";#phi_{PF} [rad];#Delta#phi [rad]",           PHI_BINS, PHI_LO, PHI_HI, 80, -0.15,  0.15)
prof_dphi  = ROOT.TProfile("prof_dphi",  ";#phi_{PF} [rad];#Delta#phi [rad]",        PHI_BINS, PHI_LO, PHI_HI)
h2_deta    = ROOT.TH2F("h2_deta",    ";#phi_{PF} [rad];#Delta#eta",                  PHI_BINS, PHI_LO, PHI_HI, 80, -0.15,  0.15)
prof_deta  = ROOT.TProfile("prof_deta",  ";#phi_{PF} [rad];#Delta#eta",              PHI_BINS, PHI_LO, PHI_HI)
h2_ratio   = ROOT.TH2F("h2_ratio",   ";#phi_{PF} [rad];p_{T}^{PF}/p_{T}^{CT}",      PHI_BINS, PHI_LO, PHI_HI, 80,  0.5,   2.0)
prof_ratio = ROOT.TProfile("prof_ratio", ";#phi_{PF} [rad];p_{T}^{PF}/p_{T}^{CT}",  PHI_BINS, PHI_LO, PHI_HI)

# Split profiles: 4 groups × 3 quantities
GROUP_STYLES = [
    ("pos_had", ROOT.kRed,      20, "#eta>0  HAD"),
    ("pos_em",  ROOT.kOrange+1, 24, "#eta>0  EM"),
    ("neg_had", ROOT.kBlue,     20, "#eta<0  HAD"),
    ("neg_em",  ROOT.kAzure+2,  24, "#eta<0  EM"),
]
sp_dphi      = {k: ROOT.TProfile(f"sp_dphi_{k}",      ";#phi_{PF} [rad];#Delta#phi [rad]",          PHI_BINS, PHI_LO, PHI_HI) for k, *_ in GROUP_STYLES}
sp_deta      = {k: ROOT.TProfile(f"sp_deta_{k}",      ";#phi_{PF} [rad];#Delta#eta",                 PHI_BINS, PHI_LO, PHI_HI) for k, *_ in GROUP_STYLES}
sp_ratio     = {k: ROOT.TProfile(f"sp_ratio_{k}",     ";#phi_{PF} [rad];p_{T}^{PF}/p_{T}^{CT}",     PHI_BINS, PHI_LO, PHI_HI) for k, *_ in GROUP_STYLES}

# pT ratio vs η
h2_ratio_eta   = ROOT.TH2F("h2_ratio_eta",   ";#eta_{PF};p_{T}^{PF}/p_{T}^{CT}",              ETA_BINS, ETA_LO, ETA_HI, 80, 0.5, 2.0)
prof_ratio_eta = ROOT.TProfile("prof_ratio_eta", ";#eta_{PF};p_{T}^{PF}/p_{T}^{CT}",           ETA_BINS, ETA_LO, ETA_HI)
sp_ratio_eta   = {k: ROOT.TProfile(f"sp_ratio_eta_{k}", ";#eta_{PF};p_{T}^{PF}/p_{T}^{CT}",   ETA_BINS, ETA_LO, ETA_HI) for k, *_ in GROUP_STYLES}

# Efficiency histograms (φ and η)
h_pf_all = ROOT.TH1F("h_match_pf_all", ";#phi [rad];Entries", PHI_BINS, PHI_LO, PHI_HI)
h_pf_mat = ROOT.TH1F("h_match_pf_mat", ";#phi [rad];Entries", PHI_BINS, PHI_LO, PHI_HI)
h_ct_all = ROOT.TH1F("h_match_ct_all", ";#phi [rad];Entries", PHI_BINS, PHI_LO, PHI_HI)
h_ct_mat = ROOT.TH1F("h_match_ct_mat", ";#phi [rad];Entries", PHI_BINS, PHI_LO, PHI_HI)
h_pf_all_eta = ROOT.TH1F("h_match_pf_all_eta", ";#eta_{PF};Entries", ETA_BINS, ETA_LO, ETA_HI)
h_pf_mat_eta = ROOT.TH1F("h_match_pf_mat_eta", ";#eta_{PF};Entries", ETA_BINS, ETA_LO, ETA_HI)
h_ct_all_eta = ROOT.TH1F("h_match_ct_all_eta", ";#eta_{CT};Entries", ETA_BINS, ETA_LO, ETA_HI)
h_ct_mat_eta = ROOT.TH1F("h_match_ct_mat_eta", ";#eta_{CT};Entries", ETA_BINS, ETA_LO, ETA_HI)

# Distribution histograms: pt and E (log-spaced), eta, phi
_pt_edges = array.array('d', np.logspace(np.log10(0.5), np.log10(500),   51))
_en_edges = array.array('d', np.logspace(np.log10(1.0), np.log10(10000), 51))
N_PT = N_EN = 50
h_dist_pf_em_pt  = ROOT.TH1F("h_dist_pf_em_pt",  ";p_{T} [GeV];Entries", N_PT, _pt_edges)
h_dist_pf_had_pt = ROOT.TH1F("h_dist_pf_had_pt", ";p_{T} [GeV];Entries", N_PT, _pt_edges)
h_dist_ct_pt     = ROOT.TH1F("h_dist_ct_pt",      ";p_{T} [GeV];Entries", N_PT, _pt_edges)
h_dist_pf_em_en  = ROOT.TH1F("h_dist_pf_em_en",  ";E [GeV];Entries",     N_EN, _en_edges)
h_dist_pf_had_en = ROOT.TH1F("h_dist_pf_had_en", ";E [GeV];Entries",     N_EN, _en_edges)
h_dist_ct_en     = ROOT.TH1F("h_dist_ct_en",      ";E [GeV];Entries",     N_EN, _en_edges)
h_dist_pf_em_eta  = ROOT.TH1F("h_dist_pf_em_eta",  ";#eta;Entries", ETA_BINS, ETA_LO, ETA_HI)
h_dist_pf_had_eta = ROOT.TH1F("h_dist_pf_had_eta", ";#eta;Entries", ETA_BINS, ETA_LO, ETA_HI)
h_dist_ct_eta     = ROOT.TH1F("h_dist_ct_eta",      ";#eta;Entries", ETA_BINS, ETA_LO, ETA_HI)
h_dist_pf_em_phi  = ROOT.TH1F("h_dist_pf_em_phi",  ";#phi [rad];Entries", DIST_PHI_BINS, PHI_LO, PHI_HI)
h_dist_pf_had_phi = ROOT.TH1F("h_dist_pf_had_phi", ";#phi [rad];Entries", DIST_PHI_BINS, PHI_LO, PHI_HI)
h_dist_ct_phi     = ROOT.TH1F("h_dist_ct_phi",      ";#phi [rad];Entries", DIST_PHI_BINS, PHI_LO, PHI_HI)

# pt-weighted eta/phi  (y = Σ pT)
h_dist_pf_em_eta_wpt  = ROOT.TH1F("h_dist_pf_em_eta_wpt",  ";#eta;#Sigma p_{T} [GeV]", ETA_BINS, ETA_LO, ETA_HI)
h_dist_pf_had_eta_wpt = ROOT.TH1F("h_dist_pf_had_eta_wpt", ";#eta;#Sigma p_{T} [GeV]", ETA_BINS, ETA_LO, ETA_HI)
h_dist_ct_eta_wpt     = ROOT.TH1F("h_dist_ct_eta_wpt",      ";#eta;#Sigma p_{T} [GeV]", ETA_BINS, ETA_LO, ETA_HI)
h_dist_pf_em_phi_wpt  = ROOT.TH1F("h_dist_pf_em_phi_wpt",  ";#phi [rad];#Sigma p_{T} [GeV]", DIST_PHI_BINS, PHI_LO, PHI_HI)
h_dist_pf_had_phi_wpt = ROOT.TH1F("h_dist_pf_had_phi_wpt", ";#phi [rad];#Sigma p_{T} [GeV]", DIST_PHI_BINS, PHI_LO, PHI_HI)
h_dist_ct_phi_wpt     = ROOT.TH1F("h_dist_ct_phi_wpt",      ";#phi [rad];#Sigma p_{T} [GeV]", DIST_PHI_BINS, PHI_LO, PHI_HI)

# energy-weighted eta/phi  (y = Σ E = Σ pT·cosh η)
h_dist_pf_em_eta_wen  = ROOT.TH1F("h_dist_pf_em_eta_wen",  ";#eta;#Sigma E [GeV]", ETA_BINS, ETA_LO, ETA_HI)
h_dist_pf_had_eta_wen = ROOT.TH1F("h_dist_pf_had_eta_wen", ";#eta;#Sigma E [GeV]", ETA_BINS, ETA_LO, ETA_HI)
h_dist_ct_eta_wen     = ROOT.TH1F("h_dist_ct_eta_wen",      ";#eta;#Sigma E [GeV]", ETA_BINS, ETA_LO, ETA_HI)
h_dist_pf_em_phi_wen  = ROOT.TH1F("h_dist_pf_em_phi_wen",  ";#phi [rad];#Sigma E [GeV]", DIST_PHI_BINS, PHI_LO, PHI_HI)
h_dist_pf_had_phi_wen = ROOT.TH1F("h_dist_pf_had_phi_wen", ";#phi [rad];#Sigma E [GeV]", DIST_PHI_BINS, PHI_LO, PHI_HI)
h_dist_ct_phi_wen     = ROOT.TH1F("h_dist_ct_phi_wen",      ";#phi [rad];#Sigma E [GeV]", DIST_PHI_BINS, PHI_LO, PHI_HI)

# 2D eta vs phi  (count, unit weight)
h2_pf_em_etaphi  = ROOT.TH2F("h2_pf_em_etaphi",  ";#eta;#phi [rad]", ETA_BINS, ETA_LO, ETA_HI, PHI_BINS, PHI_LO, PHI_HI)
h2_pf_had_etaphi = ROOT.TH2F("h2_pf_had_etaphi", ";#eta;#phi [rad]", ETA_BINS, ETA_LO, ETA_HI, PHI_BINS, PHI_LO, PHI_HI)
h2_ct_etaphi     = ROOT.TH2F("h2_ct_etaphi",      ";#eta;#phi [rad]", ETA_BINS, ETA_LO, ETA_HI, PHI_BINS, PHI_LO, PHI_HI)
h2_hf_etaphi     = ROOT.TH2F("h2_hf_etaphi",      ";#eta;#phi [rad]", ETA_BINS, ETA_LO, ETA_HI, PHI_BINS, PHI_LO, PHI_HI)

# ── fetch arrays then single-pass: match + fill all histograms ─────────────────
print("Fetching per-event arrays …")
mdata = df.AsNumpy([
    "RecoPFCand_pt", "RecoPFCand_eta", "RecoPFCand_phi", "RecoPFCand_pdgId",
    "CaloTower_pt",  "CaloTower_eta",  "CaloTower_phi",
])
nevts = len(mdata["RecoPFCand_pt"])
print(f"  {nevts} events — matching and filling all histograms in one pass …")

n_matched = 0;  n_unmat_pf = 0;  n_unmat_ct = 0;  n_pos = 0;  n_neg = 0

for ievt in range(nevts):
    pf_eta   = np.asarray(mdata["RecoPFCand_eta"][ievt])
    pf_phi   = np.asarray(mdata["RecoPFCand_phi"][ievt])
    pf_pt    = np.asarray(mdata["RecoPFCand_pt"][ievt])
    pf_pdgid = np.asarray(mdata["RecoPFCand_pdgId"][ievt])
    ct_eta   = np.asarray(mdata["CaloTower_eta"][ievt])
    ct_phi   = np.asarray(mdata["CaloTower_phi"][ievt])
    ct_pt    = np.asarray(mdata["CaloTower_pt"][ievt])

    pf_hf = np.abs(pf_eta) > 3.0
    ct_hf = np.abs(ct_eta) > 3.0
    pf_eta_hf = pf_eta[pf_hf];   pf_phi_hf = pf_phi[pf_hf]
    pf_pt_hf  = pf_pt[pf_hf];    pf_pid_hf = pf_pdgid[pf_hf]
    ct_eta_hf = ct_eta[ct_hf];   ct_phi_hf = ct_phi[ct_hf];  ct_pt_hf = ct_pt[ct_hf]

    n_pf = len(pf_phi_hf);  n_ct = len(ct_phi_hf)

    # efficiency denominator: all HF objects
    if n_pf:
        h_pf_all.FillN(n_pf, pf_phi_hf.astype(np.float64), np.ones(n_pf))
        h_pf_all_eta.FillN(n_pf, pf_eta_hf.astype(np.float64), np.ones(n_pf))
    if n_ct:
        h_ct_all.FillN(n_ct, ct_phi_hf.astype(np.float64), np.ones(n_ct))
        h_ct_all_eta.FillN(n_ct, ct_eta_hf.astype(np.float64), np.ones(n_ct))

    # fill distribution histograms (all HF objects, independent of matching)
    em_m  = pf_pid_hf == 2;  n_em  = int(em_m.sum())
    had_m = pf_pid_hf == 1;  n_had = int(had_m.sum())
    if n_em:
        em_pt  = pf_pt_hf[em_m].astype(np.float64)
        em_eta = pf_eta_hf[em_m].astype(np.float64)
        em_phi = pf_phi_hf[em_m].astype(np.float64)
        em_en  = em_pt * np.cosh(em_eta)
        h_dist_pf_em_pt.FillN(n_em,  em_pt,  np.ones(n_em))
        h_dist_pf_em_en.FillN(n_em,  em_en,  np.ones(n_em))
        h_dist_pf_em_eta.FillN(n_em, em_eta, np.ones(n_em))
        h_dist_pf_em_phi.FillN(n_em, em_phi, np.ones(n_em))
        h_dist_pf_em_eta_wpt.FillN(n_em, em_eta, em_pt)
        h_dist_pf_em_phi_wpt.FillN(n_em, em_phi, em_pt)
        h_dist_pf_em_eta_wen.FillN(n_em, em_eta, em_en)
        h_dist_pf_em_phi_wen.FillN(n_em, em_phi, em_en)
        h2_pf_em_etaphi.FillN(n_em, em_eta, em_phi, np.ones(n_em))
        h2_hf_etaphi.FillN(n_em, em_eta, em_phi, np.ones(n_em))
    if n_had:
        had_pt  = pf_pt_hf[had_m].astype(np.float64)
        had_eta = pf_eta_hf[had_m].astype(np.float64)
        had_phi = pf_phi_hf[had_m].astype(np.float64)
        had_en  = had_pt * np.cosh(had_eta)
        h_dist_pf_had_pt.FillN(n_had,  had_pt,  np.ones(n_had))
        h_dist_pf_had_en.FillN(n_had,  had_en,  np.ones(n_had))
        h_dist_pf_had_eta.FillN(n_had, had_eta, np.ones(n_had))
        h_dist_pf_had_phi.FillN(n_had, had_phi, np.ones(n_had))
        h_dist_pf_had_eta_wpt.FillN(n_had, had_eta, had_pt)
        h_dist_pf_had_phi_wpt.FillN(n_had, had_phi, had_pt)
        h_dist_pf_had_eta_wen.FillN(n_had, had_eta, had_en)
        h_dist_pf_had_phi_wen.FillN(n_had, had_phi, had_en)
        h2_pf_had_etaphi.FillN(n_had, had_eta, had_phi, np.ones(n_had))
        h2_hf_etaphi.FillN(n_had, had_eta, had_phi, np.ones(n_had))
    if n_ct:
        ct_pt64 = ct_pt_hf.astype(np.float64)
        ct_eta64 = ct_eta_hf.astype(np.float64)
        ct_phi64 = ct_phi_hf.astype(np.float64)
        ct_en64  = ct_pt64 * np.cosh(ct_eta64)
        h_dist_ct_pt.FillN(n_ct,  ct_pt64,  np.ones(n_ct))
        h_dist_ct_en.FillN(n_ct,  ct_en64,  np.ones(n_ct))
        h_dist_ct_eta.FillN(n_ct, ct_eta64, np.ones(n_ct))
        h_dist_ct_phi.FillN(n_ct, ct_phi64, np.ones(n_ct))
        h_dist_ct_eta_wpt.FillN(n_ct, ct_eta64, ct_pt64)
        h_dist_ct_phi_wpt.FillN(n_ct, ct_phi64, ct_pt64)
        h_dist_ct_eta_wen.FillN(n_ct, ct_eta64, ct_en64)
        h_dist_ct_phi_wen.FillN(n_ct, ct_phi64, ct_en64)
        h2_ct_etaphi.FillN(n_ct, ct_eta64, ct_phi64, np.ones(n_ct))

    if n_pf == 0 or n_ct == 0:
        n_unmat_pf += n_pf;  n_unmat_ct += n_ct
        continue

    # vectorised (N_pf × N_ct) distance matrix
    deta_mat = pf_eta_hf[:, None] - ct_eta_hf[None, :]
    dphi_mat = pf_phi_hf[:, None] - ct_phi_hf[None, :]
    dphi_mat = (dphi_mat + np.pi) % (2 * np.pi) - np.pi
    dR_mat   = np.sqrt(deta_mat**2 + dphi_mat**2)

    best_k  = np.argmin(dR_mat, axis=1)
    best_dR = dR_mat[np.arange(n_pf), best_k]
    matched = best_dR < 0.15

    ct_used = np.zeros(n_ct, dtype=bool)
    ct_used[best_k[matched]] = True
    n_matched  += int(matched.sum())
    n_unmat_pf += int((~matched).sum())
    n_unmat_ct += int((~ct_used).sum())

    if not matched.any():
        continue

    # per-event arrays of matched quantities (float64 for ROOT FillN)
    js     = np.where(matched)[0]
    ks     = best_k[js]
    phi_m  = pf_phi_hf[js].astype(np.float64)
    eta_m  = pf_eta_hf[js]
    dphi_m = dphi_mat[js, ks].astype(np.float64)
    deta_m = deta_mat[js, ks].astype(np.float64)
    pid_m  = pf_pid_hf[js]
    pt_pf  = pf_pt_hf[js].astype(np.float64)
    pt_ct  = ct_pt_hf[ks].astype(np.float64)

    safe  = pt_ct > 0
    ratio = np.where(safe, pt_pf / np.where(safe, pt_ct, 1.0), np.nan)
    valid = np.isfinite(ratio)
    n_pos += int((eta_m > 0).sum());  n_neg += int((eta_m < 0).sum())

    n = len(js);  w = np.ones(n, dtype=np.float64)

    # fill combined histograms
    h2_dphi.FillN(n, phi_m, dphi_m, w);    prof_dphi.FillN(n, phi_m, dphi_m, w)
    h2_deta.FillN(n, phi_m, deta_m, w);    prof_deta.FillN(n, phi_m, deta_m, w)
    eta_m64 = eta_m.astype(np.float64)
    if valid.any():
        nv = int(valid.sum());  wv = np.ones(nv, dtype=np.float64)
        h2_ratio.FillN(nv, phi_m[valid], ratio[valid], wv)
        prof_ratio.FillN(nv, phi_m[valid], ratio[valid], wv)
        h2_ratio_eta.FillN(nv, eta_m64[valid], ratio[valid], wv)
        prof_ratio_eta.FillN(nv, eta_m64[valid], ratio[valid], wv)

    # fill split profiles
    gmasks = {
        "pos_had": (eta_m > 0) & (pid_m == 1),
        "pos_em":  (eta_m > 0) & (pid_m == 2),
        "neg_had": (eta_m < 0) & (pid_m == 1),
        "neg_em":  (eta_m < 0) & (pid_m == 2),
    }
    for gk, gm in gmasks.items():
        if not gm.any(): continue
        ng = int(gm.sum());  wg = np.ones(ng, dtype=np.float64)
        sp_dphi[gk].FillN(ng, phi_m[gm], dphi_m[gm], wg)
        sp_deta[gk].FillN(ng, phi_m[gm], deta_m[gm], wg)
        gv = gm & valid
        if gv.any():
            nrv = int(gv.sum());  wgv = np.ones(nrv, dtype=np.float64)
            sp_ratio[gk].FillN(nrv, phi_m[gv], ratio[gv], wgv)
            sp_ratio_eta[gk].FillN(nrv, eta_m64[gv], ratio[gv], wgv)

    # efficiency numerator: matched φ and η values
    h_pf_mat.FillN(n, phi_m, w)
    h_pf_mat_eta.FillN(n, eta_m64, w)
    ct_mat_phi = ct_phi_hf[ct_used].astype(np.float64)
    ct_mat_eta = ct_eta_hf[ct_used].astype(np.float64)
    nct_m = len(ct_mat_phi)
    if nct_m:
        h_ct_mat.FillN(nct_m, ct_mat_phi, np.ones(nct_m))
        h_ct_mat_eta.FillN(nct_m, ct_mat_eta, np.ones(nct_m))

print(f"  Matched pairs  : {n_matched}")
print(f"  Unmatched PF   : {n_unmat_pf}")
print(f"  Unmatched CT   : {n_unmat_ct}")
print(f"  η>0: {n_pos}   η<0: {n_neg}")

for _h in [h_pf_all, h_ct_all, h_pf_all_eta, h_ct_all_eta,
           h_pf_mat, h_ct_mat, h_pf_mat_eta, h_ct_mat_eta,
           h_dist_pf_em_pt,  h_dist_pf_had_pt,  h_dist_ct_pt,
           h_dist_pf_em_en,  h_dist_pf_had_en,  h_dist_ct_en,
           h_dist_pf_em_eta, h_dist_pf_had_eta, h_dist_ct_eta,
           h_dist_pf_em_phi, h_dist_pf_had_phi, h_dist_ct_phi,
           h2_pf_em_etaphi, h2_pf_had_etaphi, h2_ct_etaphi, h2_hf_etaphi]:
    _h.Sumw2(True)

# ── draw helpers (histograms already filled above) ─────────────────────────────

def profile_canvas(name, title, h2, prof, refline=None):
    """Draw a pre-filled TH2F + TProfile combo and save."""
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    h2.GetXaxis().SetTitleSize(0.05);  h2.GetYaxis().SetTitleSize(0.05)
    h2.GetXaxis().SetLabelSize(0.043); h2.GetYaxis().SetLabelSize(0.043)
    h2.Draw("COLZ")
    prof.SetLineColor(ROOT.kRed); prof.SetLineWidth(2)
    prof.SetMarkerColor(ROOT.kRed); prof.SetMarkerStyle(20); prof.SetMarkerSize(0.7)
    prof.Draw("SAME E")
    ln = None
    if refline is not None:
        ln = ROOT.TLine(PHI_LO, refline, PHI_HI, refline)
        ln.SetLineStyle(2); ln.SetLineColor(ROOT.kWhite); ln.SetLineWidth(2); ln.Draw()
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
    t.DrawLatex(0.15, 0.93, title)
    c.Update(); save(c, name)
    return c, ln, t

def four_canvas(name, title, sp_dict, ylo, yhi, refline=None, leg_x1=0.55, leg_y1=0.60):
    """Draw four pre-filled split TProfiles and save."""
    profiles = []
    for gk, col, mstyle, lbl in GROUP_STYLES:
        p = sp_dict[gk]
        p.SetLineColor(col);  p.SetMarkerColor(col)
        p.SetLineWidth(2);    p.SetLineStyle(1)
        p.SetMarkerStyle(mstyle);  p.SetMarkerSize(0.8)
        profiles.append((p, lbl))

    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    profiles[0][0].SetMinimum(ylo); profiles[0][0].SetMaximum(yhi)
    profiles[0][0].GetXaxis().SetTitleSize(0.05); profiles[0][0].GetYaxis().SetTitleSize(0.05)
    profiles[0][0].GetXaxis().SetLabelSize(0.043); profiles[0][0].GetYaxis().SetLabelSize(0.043)
    profiles[0][0].Draw("E")
    for p, _ in profiles[1:]:
        p.Draw("SAME E")
    ln = None
    if refline is not None:
        ln = ROOT.TLine(PHI_LO, refline, PHI_HI, refline)
        ln.SetLineStyle(2); ln.SetLineColor(ROOT.kGray+1); ln.SetLineWidth(1); ln.Draw()
    leg = legend([(p, lbl, "lp") for p, lbl in profiles],
                 x1=leg_x1, y1=leg_y1, x2=leg_x1+0.32, y2=leg_y1+0.28)
    leg.Draw()
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
    t.DrawLatex(0.15, 0.93, title)
    c.Update(); save(c, name)
    return [c] + [p for p, _ in profiles] + [ln, leg, t]

def stacked_ratio_canvas(name, title, h_em, h_had, h_ct, logx=False, logy=False, ylabel="Entries", ratio_range=(0.5, 1.5)):
    """Stacked PF HF EM + HAD with CaloTower overlay, plus CT/(EM+HAD) ratio panel."""
    em  = h_em.Clone(f"_em_{name}")
    had = h_had.Clone(f"_had_{name}")
    ct  = h_ct.Clone(f"_ct_{name}")

    em.SetFillColor(ROOT.kAzure+2);   em.SetLineColor(ROOT.kAzure+2)
    had.SetFillColor(ROOT.kOrange+1); had.SetLineColor(ROOT.kOrange+1)
    ct.SetLineColor(ROOT.kBlack);     ct.SetLineWidth(2); ct.SetFillStyle(0)

    c = ROOT.TCanvas(name, name, 800, 700)
    pad1 = ROOT.TPad(f"p1_{name}", "", 0.0, 0.28, 1.0, 1.0)
    pad1.SetLeftMargin(0.13); pad1.SetRightMargin(0.04)
    pad1.SetBottomMargin(0.02); pad1.SetTopMargin(0.09)
    if logx: pad1.SetLogx()
    if logy: pad1.SetLogy()
    pad1.Draw(); pad1.cd()

    stack = ROOT.THStack(f"stk_{name}", "")
    stack.Add(em); stack.Add(had)
    stack.Draw("HIST")
    # suppress x labels in upper pad; style y axis
    stack.GetXaxis().SetLabelSize(0)
    stack.GetYaxis().SetTitle(ylabel)
    stack.GetYaxis().SetTitleSize(0.055); stack.GetYaxis().SetLabelSize(0.05)
    stack.GetYaxis().SetTitleOffset(1.1)
    # set y max so both stack and CaloTower are fully visible
    y_max = max(stack.GetMaximum(), ct.GetMaximum())
    if logy:
        stack.SetMinimum(0.5)
        stack.SetMaximum(y_max * 10)
    else:
        stack.SetMaximum(y_max * 1.2)
    ct.Draw("HIST SAME")

    leg = legend([(had, "PF HF HAD", "f"), (em, "PF HF EM", "f"),
                  (ct, "CaloTower", "l")],
                 x1=0.55, y1=0.55, x2=0.88, y2=0.80)
    leg.Draw()
    tl = ROOT.TLatex(); tl.SetNDC(); tl.SetTextSize(0.052)
    tl.DrawLatex(0.15, 0.93, title)

    # ── ratio pad ──────────────────────────────────────────────────────────────
    c.cd()
    pad2 = ROOT.TPad(f"p2_{name}", "", 0.0, 0.0, 1.0, 0.28)
    pad2.SetLeftMargin(0.13); pad2.SetRightMargin(0.04)
    pad2.SetTopMargin(0.02); pad2.SetBottomMargin(0.38)
    if logx: pad2.SetLogx()
    pad2.Draw(); pad2.cd()

    h_tot   = em.Clone(f"_tot_{name}"); h_tot.Add(had)
    h_ratio = ct.Clone(f"_rat_{name}"); h_ratio.Divide(h_tot)
    h_ratio.SetLineColor(ROOT.kBlack); h_ratio.SetLineWidth(2)
    h_ratio.SetMarkerStyle(20); h_ratio.SetMarkerSize(0.6)
    h_ratio.SetMinimum(ratio_range[0]); h_ratio.SetMaximum(ratio_range[1])
    xa = h_ratio.GetXaxis(); ya = h_ratio.GetYaxis()
    xa.SetTitleSize(0.14); xa.SetLabelSize(0.12); xa.SetTitleOffset(1.0)
    ya.SetTitle("CT / PF")
    ya.SetTitleSize(0.13); ya.SetLabelSize(0.11); ya.SetTitleOffset(0.45)
    ya.SetNdivisions(505)
    h_ratio.Draw("E")
    xlo = xa.GetXmin(); xhi = xa.GetXmax()
    rln = ROOT.TLine(xlo, 1.0, xhi, 1.0)
    rln.SetLineStyle(2); rln.SetLineColor(ROOT.kGray+1); rln.SetLineWidth(1); rln.Draw()

    c.Update(); save(c, name)
    return [c, pad1, pad2, stack, em, had, ct, h_tot, h_ratio, leg, tl, rln]

def etaphi_canvas(name, title, h2):
    """Draw a 2D eta-phi count map (COLZ, log-z) and save."""
    c = ROOT.TCanvas(name, name, 900, 600)
    c.SetRightMargin(0.15); c.SetLeftMargin(0.10); c.SetBottomMargin(0.12)
    c.SetLogz()
    h = h2.Clone(name + "_draw")
    h.SetTitle("")
    h.GetXaxis().SetTitleSize(0.05); h.GetYaxis().SetTitleSize(0.05)
    h.GetXaxis().SetLabelSize(0.042); h.GetYaxis().SetLabelSize(0.042)
    h.Draw("COLZ")
    tl = ROOT.TLatex(); tl.SetNDC(); tl.SetTextSize(0.038)
    tl.DrawLatex(0.10, 0.93, title)
    c.Update(); save(c, name)
    return [c, h, tl]

saved_dist = []
saved_2d   = []

# ── 1. Δφ vs φ (combined + 4-way split) ───────────────────────────────────────
alive.append(profile_canvas(
    "match_dphi_vs_phi",
    "#Delta#phi (PF #minus CaloTower) vs #phi_{PF}",
    h2_dphi, prof_dphi, refline=0.0))
saved.append(("match_dphi_vs_phi", "&Delta;&phi; vs &phi; (combined)"))

alive.append(four_canvas(
    "match_dphi_vs_phi_split",
    "#Delta#phi (PF #minus CaloTower) vs #phi_{PF}",
    sp_dphi, -0.015, 0.015, refline=0.0, leg_x1=0.55, leg_y1=0.60))
saved.append(("match_dphi_vs_phi_split", "&Delta;&phi; vs &phi; split by &eta; &amp; type"))

# ── 2. Δη vs φ (combined + 4-way split) ───────────────────────────────────────
alive.append(profile_canvas(
    "match_deta_vs_phi",
    "#Delta#eta (PF #minus CaloTower) vs #phi_{PF}",
    h2_deta, prof_deta, refline=0.0))
saved.append(("match_deta_vs_phi", "&Delta;&eta; vs &phi; (combined)"))

alive.append(four_canvas(
    "match_deta_vs_phi_split",
    "#Delta#eta (PF #minus CaloTower) vs #phi_{PF}",
    sp_deta, -0.08, 0.08, refline=0.0, leg_x1=0.55, leg_y1=0.18))
saved.append(("match_deta_vs_phi_split", "&Delta;&eta; vs &phi; split by &eta; &amp; type"))

# ── 3. p_T ratio vs φ (combined + 4-way split) ────────────────────────────────
alive.append(profile_canvas(
    "match_pt_ratio_vs_phi",
    "p_{T}(PF) / p_{T}(CaloTower) vs #phi_{PF}",
    h2_ratio, prof_ratio, refline=1.07))
saved.append(("match_pt_ratio_vs_phi", "p<sub>T</sub> ratio vs &phi; (combined)"))

alive.append(four_canvas(
    "match_pt_ratio_vs_phi_split",
    "p_{T}(PF) / p_{T}(CaloTower) vs #phi_{PF}",
    sp_ratio, 0.7, 1.4, refline=1.07, leg_x1=0.55, leg_y1=0.60))
saved.append(("match_pt_ratio_vs_phi_split", "p<sub>T</sub> ratio vs &phi; split by &eta; &amp; type"))

# ── 4. p_T ratio vs η (combined + 4-way split) ────────────────────────────────
alive.append(profile_canvas(
    "match_pt_ratio_vs_eta",
    "p_{T}(PF) / p_{T}(CaloTower) vs #eta_{PF}",
    h2_ratio_eta, prof_ratio_eta, refline=1.07))
saved.append(("match_pt_ratio_vs_eta", "p<sub>T</sub> ratio vs &eta; (combined)"))

alive.append(four_canvas(
    "match_pt_ratio_vs_eta_split",
    "p_{T}(PF) / p_{T}(CaloTower) vs #eta_{PF}",
    sp_ratio_eta, 0.7, 1.4, refline=1.07, leg_x1=0.55, leg_y1=0.60))
saved.append(("match_pt_ratio_vs_eta_split", "p<sub>T</sub> ratio vs &eta; split by &eta; &amp; type"))

# ── 5. Matching efficiency vs φ ────────────────────────────────────────────────
eff_pf = ROOT.TEfficiency(h_pf_mat, h_pf_all)
eff_ct = ROOT.TEfficiency(h_ct_mat, h_ct_all)
for eff, col in [(eff_pf, ROOT.kBlue), (eff_ct, ROOT.kRed)]:
    eff.SetLineColor(col); eff.SetMarkerColor(col)
    eff.SetMarkerStyle(20); eff.SetMarkerSize(0.7)

c4 = ROOT.TCanvas("match_eff_vs_phi", "match_eff_vs_phi", 800, 600)
c4.SetLeftMargin(0.13); c4.SetBottomMargin(0.13)
for _e in [eff_pf, eff_ct]:
    _e.SetTitle(";#phi [rad];Matching efficiency")
eff_pf.Draw("AP"); eff_ct.Draw("P SAME")
ROOT.gPad.Update()
eff_pf.GetPaintedGraph().SetMinimum(0.9)
eff_pf.GetPaintedGraph().SetMaximum(1.04)
eff_pf.GetPaintedGraph().GetXaxis().SetTitleSize(0.05)
eff_pf.GetPaintedGraph().GetYaxis().SetTitleSize(0.05)
leg4 = legend([(eff_pf, "PF matched to CT", "lp"),
               (eff_ct, "CT matched to PF", "lp")],
              x1=0.15, y1=0.18, x2=0.55, y2=0.38)
leg4.Draw()
t4 = ROOT.TLatex(); t4.SetNDC(); t4.SetTextSize(0.042)
t4.DrawLatex(0.15, 0.93,
             "PF #leftrightarrow CaloTower matching efficiency vs #phi (|#eta|>3)")
c4.Modified(); c4.Update(); save(c4, "match_eff_vs_phi")
saved.append(("match_eff_vs_phi", "Matching efficiency vs &phi;"))
alive += [c4, eff_pf, eff_ct, h_pf_all, h_pf_mat, h_ct_all, h_ct_mat, leg4, t4]

# ── matching efficiency vs η ───────────────────────────────────────────────────
eff_pf_eta = ROOT.TEfficiency(h_pf_mat_eta, h_pf_all_eta)
eff_ct_eta = ROOT.TEfficiency(h_ct_mat_eta, h_ct_all_eta)
for eff, col in [(eff_pf_eta, ROOT.kBlue), (eff_ct_eta, ROOT.kRed)]:
    eff.SetLineColor(col); eff.SetMarkerColor(col)
    eff.SetMarkerStyle(20); eff.SetMarkerSize(0.7)

c5 = ROOT.TCanvas("match_eff_vs_eta", "match_eff_vs_eta", 800, 600)
c5.SetLeftMargin(0.13); c5.SetBottomMargin(0.13)
for _e in [eff_pf_eta, eff_ct_eta]:
    _e.SetTitle(";#eta;Matching efficiency")
eff_pf_eta.Draw("AP"); eff_ct_eta.Draw("P SAME")
ROOT.gPad.Update()
eff_pf_eta.GetPaintedGraph().SetMinimum(0.9)
eff_pf_eta.GetPaintedGraph().SetMaximum(1.04)
eff_pf_eta.GetPaintedGraph().GetXaxis().SetTitleSize(0.05)
eff_pf_eta.GetPaintedGraph().GetYaxis().SetTitleSize(0.05)
leg5 = legend([(eff_pf_eta, "PF matched to CT", "lp"),
               (eff_ct_eta, "CT matched to PF", "lp")],
              x1=0.15, y1=0.18, x2=0.55, y2=0.38)
leg5.Draw()
t5 = ROOT.TLatex(); t5.SetNDC(); t5.SetTextSize(0.042)
t5.DrawLatex(0.15, 0.93,
             "PF #leftrightarrow CaloTower matching efficiency vs #eta (|#eta|>3)")
c5.Modified(); c5.Update(); save(c5, "match_eff_vs_eta")
saved.append(("match_eff_vs_eta", "Matching efficiency vs &eta;"))
alive += [c5, eff_pf_eta, eff_ct_eta, h_pf_all_eta, h_pf_mat_eta,
          h_ct_all_eta, h_ct_mat_eta, leg5, t5]

# ── distributions: pt, eta, phi ────────────────────────────────────────────────
alive.append(stacked_ratio_canvas(
    "dist_pt", "HF p_{T} distribution (|#eta|>3)",
    h_dist_pf_em_pt, h_dist_pf_had_pt, h_dist_ct_pt, logx=True, logy=True))
saved_dist.append(("dist_pt", "p<sub>T</sub> distribution"))

alive.append(stacked_ratio_canvas(
    "dist_en", "HF E distribution (|#eta|>3)",
    h_dist_pf_em_en, h_dist_pf_had_en, h_dist_ct_en, logx=True, logy=True))
saved_dist.append(("dist_en", "E distribution"))

alive.append(stacked_ratio_canvas(
    "dist_eta", "HF #eta distribution (|#eta|>3)",
    h_dist_pf_em_eta, h_dist_pf_had_eta, h_dist_ct_eta))
saved_dist.append(("dist_eta", "&eta; (count)"))

alive.append(stacked_ratio_canvas(
    "dist_eta_wpt", "HF #eta p_{T}-weighted (|#eta|>3)",
    h_dist_pf_em_eta_wpt, h_dist_pf_had_eta_wpt, h_dist_ct_eta_wpt,
    ylabel="#Sigma p_{T} [GeV]"))
saved_dist.append(("dist_eta_wpt", "&eta; (&Sigma;p<sub>T</sub>-weighted)"))

alive.append(stacked_ratio_canvas(
    "dist_eta_wen", "HF #eta energy-weighted (|#eta|>3)",
    h_dist_pf_em_eta_wen, h_dist_pf_had_eta_wen, h_dist_ct_eta_wen,
    ylabel="#Sigma E [GeV]"))
saved_dist.append(("dist_eta_wen", "&eta; (&Sigma;E-weighted)"))

alive.append(stacked_ratio_canvas(
    "dist_phi", "HF #phi distribution (|#eta|>3)",
    h_dist_pf_em_phi, h_dist_pf_had_phi, h_dist_ct_phi,
    ratio_range=(0.8, 1.2)))
saved_dist.append(("dist_phi", "&phi; (count)"))

alive.append(stacked_ratio_canvas(
    "dist_phi_wpt", "HF #phi p_{T}-weighted (|#eta|>3)",
    h_dist_pf_em_phi_wpt, h_dist_pf_had_phi_wpt, h_dist_ct_phi_wpt,
    ylabel="#Sigma p_{T} [GeV]", ratio_range=(0.8, 1.2)))
saved_dist.append(("dist_phi_wpt", "&phi; (&Sigma;p<sub>T</sub>-weighted)"))

alive.append(stacked_ratio_canvas(
    "dist_phi_wen", "HF #phi energy-weighted (|#eta|>3)",
    h_dist_pf_em_phi_wen, h_dist_pf_had_phi_wen, h_dist_ct_phi_wen,
    ylabel="#Sigma E [GeV]", ratio_range=(0.8, 1.2)))
saved_dist.append(("dist_phi_wen", "&phi; (&Sigma;E-weighted)"))

# ── 2D eta-phi ────────────────────────────────────────────────────────────────
for _n, _t, _h2, _ht in [
        ("dist2d_pf_em",  "PF HF EM #eta-#phi (|#eta|>3)",       h2_pf_em_etaphi,  "PF HF EM &eta;-&phi;"),
        ("dist2d_pf_had", "PF HF HAD #eta-#phi (|#eta|>3)",      h2_pf_had_etaphi, "PF HF HAD &eta;-&phi;"),
        ("dist2d_ct",     "CaloTower #eta-#phi (|#eta|>3)",       h2_ct_etaphi,     "CaloTower &eta;-&phi;"),
        ("dist2d_hf",     "All HF PF (EM+HAD) #eta-#phi (|#eta|>3)", h2_hf_etaphi, "All HF PF &eta;-&phi;")]:
    alive.append(etaphi_canvas(_n, _t, _h2))
    saved_2d.append((_n, _ht))

# ══════════════════════════════════════════════════════════════════════════════
# HTML output
# ══════════════════════════════════════════════════════════════════════════════
html = [
    "<!DOCTYPE html><html><head><meta charset='utf-8'>",
    "<title>PF-CaloTower matching</title>",
    "<style>",
    "  body{font-family:sans-serif;background:#fff;color:#222;margin:20px}",
    "  h1{color:#111}",
    "  h2{color:#444;border-bottom:1px solid #ccc;padding-bottom:4px;margin-top:32px}",
    "  .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;max-width:1800px}",
    "  .card{background:#f5f5f5;border-radius:8px;padding:10px}",
    "  .card p{margin:4px 0 8px;font-size:0.88em;color:#555}",
    "  .card img{width:100%;border-radius:4px}",
    "  .card a{font-size:0.78em;color:#06c}",
    "</style></head><body>",
    f"<h1>PF &mdash; CaloTower matching &mdash; {os.path.basename(infile)}</h1>",
    "<p>Per-object matching in HF (|&eta;| &gt; 3) with &Delta;R &lt; 0.15 threshold.</p>",
    f"<p>Matched pairs: <b>{n_matched}</b> &nbsp;|&nbsp; "
    f"Unmatched PF: <b>{n_unmat_pf}</b> &nbsp;|&nbsp; "
    f"Unmatched CT: <b>{n_unmat_ct}</b></p>",
    f"<p>&eta; &gt; 0: <b>{n_pos}</b> &nbsp;|&nbsp; "
    f"&eta; &lt; 0: <b>{n_neg}</b></p>",
]
combined = [(n, t) for n, t in saved if "split" not in t.lower()]
split    = [(n, t) for n, t in saved if "split" in t.lower()]
eff_item = [(n, t) for n, t in saved if "efficiency" in t.lower()]

for sec, items in [("Distributions",
                    saved_dist),
                   ("2D &eta;-&phi; maps",
                    saved_2d),
                   ("Combined (both hemispheres)",
                    [(n,t) for n,t in saved if "split" not in t.lower() and "efficiency" not in t.lower()]),
                   ("Split by &eta; and PF type",
                    [(n,t) for n,t in saved if "split" in t.lower()]),
                   ("Matching efficiency",
                    [(n,t) for n,t in saved if "efficiency" in t.lower()])]:
    html.append(f"<h2>{sec}</h2><div class='grid'>")
    for name, title in items:
        html += [
            "  <div class='card'>",
            f"    <p>{title}</p>",
            f"    <img src='{IMG_REL}{name}.png' alt='{name}'>",
            f"    <a href='{IMG_REL}{name}.pdf'>PDF</a>",
            "  </div>",
        ]
    html.append("</div>")
html += ["</body></html>"]

with open(f"{HTML_DIR}/matching.html", "w") as f:
    f.write("\n".join(html))
print(f"  {HTML_DIR}/matching.html")
