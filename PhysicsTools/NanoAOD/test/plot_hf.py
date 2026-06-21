"""
HF analysis plotting script.
Usage: python3 plot_hf.py [input.root] [--suffix LABEL]

Always produces: HF ±η vector-sum distributions (requires HFSum_* branches).
Also produces when full collections are present (CaloTower_pt etc.):
  - Full-detector vector-sum distributions
  - Vector-sum vs MET scatter plots
  - CaloMET reconstruction check
Gen-level plots (scatter vs gen, residuals, GenMET) are only produced when
GenMET_pt is present in the file (MC) or --gen is explicitly passed.

Output with --suffix data:
  plots/data/<name>.png/.pdf
  html/data/hf.html
"""
import ROOT
import numpy as np
import os
import argparse

parser = argparse.ArgumentParser(description="HF analysis plotting script")
parser.add_argument("infile", nargs="?", default="step0_1000evts.root",
                    help="Input ROOT file (default: step0_1000evts.root)")
parser.add_argument("--suffix", default="",
                    help="Output label: plots go to plots/<suffix>/, HTML to html/<suffix>/hf.html")
parser.add_argument("--collections", dest="collections", action="store_true",  default=None,
                    help="Force-enable full-detector collection plots")
parser.add_argument("--no-collections", dest="collections", action="store_false",
                    help="Force-disable full-detector collection plots")
parser.add_argument("--gen",    dest="gen", action="store_true",  default=None,
                    help="Force-enable gen-level plots")
parser.add_argument("--no-gen", dest="gen", action="store_false",
                    help="Force-disable gen-level plots (default for data)")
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
print(f"Suffix: {SUFFIX!r}  →  plots → {PLOTS_DIR}/  html → {HTML_DIR}/hf.html")

df   = ROOT.RDataFrame("Events", infile)
cols = set(str(c) for c in df.GetColumnNames())

if args.collections is None:
    HAS_COLLECTIONS = "CaloTower_pt" in cols
    print(f"Full collections available: {HAS_COLLECTIONS} (auto-detected)")
else:
    HAS_COLLECTIONS = args.collections
    print(f"Full collections: {HAS_COLLECTIONS} (forced via CLI)")

if args.gen is None:
    HAS_GEN = "GenMET_pt" in cols
    print(f"Gen level available: {HAS_GEN} (auto-detected from GenMET_pt)")
else:
    HAS_GEN = args.gen
    print(f"Gen level: {HAS_GEN} (forced via CLI)")

# ── shared helpers ─────────────────────────────────────────────────────────────
def style_h(h, color, linestyle=1):
    h.SetLineColor(color); h.SetLineWidth(2); h.SetLineStyle(linestyle)
    return h

def get_h(H, key, name, color, linestyle=1):
    """Clone a lazy-result histogram and apply styling."""
    return style_h(H[key].GetValue().Clone(name), color, linestyle)

def tgraph(xvals, yvals, color):
    g = ROOT.TGraph(len(xvals),
                    np.asarray(xvals, dtype=np.float64),
                    np.asarray(yvals, dtype=np.float64))
    g.SetMarkerColor(color); g.SetMarkerStyle(20); g.SetMarkerSize(0.7)
    g.SetLineColor(color)
    return g

def diag_line(lo, hi, slope=1):
    l = ROOT.TLine(lo, slope * lo, hi, slope * hi)
    l.SetLineColor(ROOT.kGray + 1); l.SetLineStyle(2); l.SetLineWidth(1)
    return l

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

saved = []   # (filename, html_title, section)
alive = []   # keep ROOT objects from GC

COL = {
    "tower":    ROOT.kBlue,
    "pf":       ROOT.kRed,
    "gen":      ROOT.kBlack,
    "pfEM":     ROOT.kOrange + 1,
    "pfHAD":    ROOT.kGreen  + 2,
    "towerEM":  ROOT.kAzure  + 2,
    "towerHAD": ROOT.kCyan   + 2,
}

MET_BRANCH = {"tower": "CaloMET", "pf": "RawPFMET"}
MET_LBL    = {"tower": "CaloMET", "pf": "RawPFMET"}
if HAS_GEN:
    MET_BRANCH["gen"] = "GenMET"
    MET_LBL["gen"]    = "GenMET"

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — HF ±η vector-sum plots  (always)
# ══════════════════════════════════════════════════════════════════════════════
OBJ_MAP = {"tower": "caloTower", "pf": "pfCand"}
if HAS_GEN:
    OBJ_MAP["gen"] = "genPart"

# Split PF into EM (pdgId=2) and HAD (pdgId=1) for HF±
HAS_PF_COLL = "RecoPFCand_pdgId" in cols
if HAS_PF_COLL:
    for side, eta_cut in [("plus", "> 3.0f"), ("minus", "< -3.0f")]:
        for cat, pdg in [("Em", "2"), ("Had", "1")]:
            Side = side.capitalize()
            df = df.Define(f"_mask_pf{cat}{Side}",
                           f"RecoPFCand_eta {eta_cut} && RecoPFCand_pdgId == {pdg}")
            df = df.Define(f"_pf{cat}{Side}_sumx",
                           f"Sum(RecoPFCand_pt[_mask_pf{cat}{Side}]"
                           f"    * cos(RecoPFCand_phi[_mask_pf{cat}{Side}]))")
            df = df.Define(f"_pf{cat}{Side}_sumy",
                           f"Sum(RecoPFCand_pt[_mask_pf{cat}{Side}]"
                           f"    * sin(RecoPFCand_phi[_mask_pf{cat}{Side}]))")
            df = df.Define(f"HFSum_pf{cat}{Side}Pt",
                           f"hypot(_pf{cat}{Side}_sumx, _pf{cat}{Side}_sumy)")
            df = df.Define(f"HFSum_pf{cat}{Side}Phi",
                           f"atan2(_pf{cat}{Side}_sumy, _pf{cat}{Side}_sumx)")
    OBJ_MAP["pfEM"]  = "pfEm"
    OBJ_MAP["pfHAD"] = "pfHad"

# Split CaloTower into EM and HAD components for HF±
HAS_TOWER_COLL = "CaloTower_emEnergy" in cols
if HAS_TOWER_COLL:
    for side, eta_cut in [("plus", "> 3.0f"), ("minus", "< -3.0f")]:
        Side = side.capitalize()
        df = df.Define(f"_mask_twr{Side}", f"CaloTower_eta {eta_cut}")
        for comp, ebranch in [("Em", "CaloTower_emEnergy"), ("Had", "CaloTower_hadEnergy")]:
            df = df.Define(f"_twr{comp}{Side}_sumx",
                           f"Sum(({ebranch}[_mask_twr{Side}] / cosh(CaloTower_eta[_mask_twr{Side}]))"
                           f"    * cos(CaloTower_phi[_mask_twr{Side}]))")
            df = df.Define(f"_twr{comp}{Side}_sumy",
                           f"Sum(({ebranch}[_mask_twr{Side}] / cosh(CaloTower_eta[_mask_twr{Side}]))"
                           f"    * sin(CaloTower_phi[_mask_twr{Side}]))")
            df = df.Define(f"HFSum_caloTower{comp}{Side}Pt",
                           f"hypot(_twr{comp}{Side}_sumx, _twr{comp}{Side}_sumy)")
            df = df.Define(f"HFSum_caloTower{comp}{Side}Phi",
                           f"atan2(_twr{comp}{Side}_sumy, _twr{comp}{Side}_sumx)")
    OBJ_MAP["towerEM"]  = "caloTowerEm"
    OBJ_MAP["towerHAD"] = "caloTowerHad"

OBJ_LEG = {"tower": "CaloTower", "pf": "PF total", "gen": "Gen",
            "pfEM": "PF EM", "pfHAD": "PF HAD",
            "towerEM": "Tower EM", "towerHAD": "Tower HAD"}

# px / py from vector-sum magnitude × direction
for side, Side in [("plus", "Plus"), ("minus", "Minus")]:
    for obj, Obj in OBJ_MAP.items():
        df = df.Define(f"{obj}_{side}_px", f"HFSum_{Obj}{Side}Pt * std::cos(HFSum_{Obj}{Side}Phi)")
        df = df.Define(f"{obj}_{side}_py", f"HFSum_{Obj}{Side}Pt * std::sin(HFSum_{Obj}{Side}Phi)")

# ── Geometric-centre PF HF sums ───────────────────────────────────────────────
# For each HF PF candidate with stored phi (computed from PV as reference):
#   R_transverse = |z_HF| / sinh(|eta|)
#   phi_geo = atan2(R*sin(phi) + PV_y, R*cos(phi) + PV_x)   (restore to beam-axis origin)
#   pt_geo  = pt * (z_HF - PV_z) / z_HF                     (theta from z=0 reference)
GEO_MAP = {}
if HAS_PF_COLL:
    for side, eta_cond, z_hf in [("Plus", "> 3.0f", 1115.0), ("Minus", "< -3.0f", -1115.0)]:
        z_str = f"{z_hf:.1f}f"
        abs_z = abs(z_hf)
        for cat, pdg_cond in [("Cand", ""),
                               ("Em",   " && RecoPFCand_pdgId==2"),
                               ("Had",  " && RecoPFCand_pdgId==1")]:
            p = f"_geo{cat}{side}"
            df = df.Define(f"{p}_mask", f"RecoPFCand_eta {eta_cond}{pdg_cond}")
            df = df.Define(f"{p}_eta",  f"RecoPFCand_eta[{p}_mask]")
            df = df.Define(f"{p}_phi",  f"RecoPFCand_phi[{p}_mask]")
            df = df.Define(f"{p}_pt",   f"RecoPFCand_pt[{p}_mask]")
            # transverse distance from beam axis
            df = df.Define(f"{p}_r",   f"{abs_z:.1f}f / sinh(abs({p}_eta))")
            # phi from geometric origin (0,0): undo PV_xy offset
            df = df.Define(f"{p}_pg",
                           f"atan2({p}_r*sin({p}_phi) + (float)PV_y,"
                           f"      {p}_r*cos({p}_phi) + (float)PV_x)")
            # pt from geometric origin: correct for z_PV shift in theta
            df = df.Define(f"{p}_tg", f"{p}_pt * ({z_str} - (float)PV_z) / {z_str}")
            df = df.Define(f"{p}_sx", f"Sum({p}_tg * cos({p}_pg))")
            df = df.Define(f"{p}_sy", f"Sum({p}_tg * sin({p}_pg))")
            Obj = "pfCandGeo" if cat == "Cand" else f"pf{cat}Geo"
            df = df.Define(f"HFSum_{Obj}{side}Phi", f"atan2({p}_sy, {p}_sx)")
            df = df.Define(f"HFSum_{Obj}{side}Pt",  f"hypot({p}_sx, {p}_sy)")
    GEO_MAP = {"pfGeo": "pfCandGeo", "pfGeoEM": "pfEmGeo", "pfGeoHAD": "pfHadGeo"}

GEO_LEG = {"pfGeo":    "PF total (geo ctr)",
            "pfGeoEM":  "PF EM (geo ctr)",
            "pfGeoHAD": "PF HAD (geo ctr)"}
GEO_COL = {"pfGeo": COL["pf"], "pfGeoEM": COL["pfEM"], "pfGeoHAD": COL["pfHAD"]}

# Full geo correction: phi AND eta corrected to geometric origin
#   R = (z_HF - PV_z) / sinh(eta)   (accurate transverse distance including z_PV shift)
#   (x_geo, y_geo) = (R·cos(φ)+PV_x, R·sin(φ)+PV_y)   (cell position from beam axis)
#   D = |r_geo, z_HF|               (3-D distance from origin to cell)
#   E = pt·cosh(|η|)                (energy, massless)
#   p_T^geo = E · r_geo / D         (transverse momentum in geometric frame)
GEO_FULL_MAP = {}
GEO_FULL_LEG = {"pfGeoFull": "PF total (full geo)"}
GEO_FULL_COL = {"pfGeoFull": ROOT.kOrange + 7}
if HAS_PF_COLL:
    for side, eta_cond, z_hf in [("Plus", "> 3.0f", 1115.0), ("Minus", "< -3.0f", -1115.0)]:
        lo_side = side.lower()
        abs_z   = abs(z_hf)
        z_s     = f"{z_hf:.1f}f"
        p       = f"_geoFull{side}"
        df = df.Define(f"{p}_mask", f"RecoPFCand_eta {eta_cond}")
        df = df.Define(f"{p}_eta",  f"RecoPFCand_eta[{p}_mask]")
        df = df.Define(f"{p}_phi",  f"RecoPFCand_phi[{p}_mask]")
        df = df.Define(f"{p}_pt",   f"RecoPFCand_pt[{p}_mask]")
        df = df.Define(f"{p}_R",    f"({z_s} - (float)PV_z) / sinh({p}_eta)")
        df = df.Define(f"{p}_xg",   f"{p}_R * cos({p}_phi) + (float)PV_x")
        df = df.Define(f"{p}_yg",   f"{p}_R * sin({p}_phi) + (float)PV_y")
        df = df.Define(f"{p}_D",
                       f"sqrt({p}_xg*{p}_xg + {p}_yg*{p}_yg + {abs_z:.1f}f*{abs_z:.1f}f)")
        df = df.Define(f"{p}_E",    f"{p}_pt * cosh({p}_eta)")
        df = df.Define(f"{p}_sx",   f"Sum({p}_E * {p}_xg / {p}_D)")
        df = df.Define(f"{p}_sy",   f"Sum({p}_E * {p}_yg / {p}_D)")
        df = df.Define(f"HFSum_pfCandGeoFull{side}Pt",  f"hypot({p}_sx, {p}_sy)")
        df = df.Define(f"HFSum_pfCandGeoFull{side}Phi", f"atan2({p}_sy, {p}_sx)")
        df = df.Define(f"pfGeoFull_{lo_side}_px", f"{p}_sx")
        df = df.Define(f"pfGeoFull_{lo_side}_py", f"{p}_sy")
    GEO_FULL_MAP = {"pfGeoFull": "pfCandGeoFull"}

# Residual columns for gen comparison (needed before booking)
if HAS_GEN:
    res_objs_list = [("tower", "caloTower"), ("pf", "pfCand")]
    if HAS_PF_COLL:
        res_objs_list += [("pfEM", "pfEm"), ("pfHAD", "pfHad")]
    for side, Side in [("plus", "Plus"), ("minus", "Minus")]:
        for obj, Obj in res_objs_list:
            df = df.Define(f"_res_{obj}_{side}",
                           f"HFSum_{Obj}{Side}Pt - HFSum_genPart{Side}Pt")

# PVBS: detect RVec<float>[1] vs scalar
_pvbs_type = str(df.GetColumnType("PVBS_x"))
if "RVec" in _pvbs_type or "vector" in _pvbs_type:
    for _c in ("x", "y", "z"):
        df = df.Define(f"_pvbs_{_c}", f"PVBS_{_c}[0]")
    _pvbs_col = lambda c: f"_pvbs_{c}"
else:
    _pvbs_col = lambda c: f"PVBS_{c}"

# ── Book all Section-1 1D histograms lazily ────────────────────────────────────
H = {}   # key → RResultPtr — all filled in a SINGLE event loop below

HF_1D_VARS = [
    ("pt",  "#Sigma p_{T} [GeV]",   50,  0,     120),
    ("px",  "vec-sum p_{x} [GeV]",  50, -100,   100),
    ("py",  "vec-sum p_{y} [GeV]",  50, -100,   100),
    ("phi", "vec-sum #phi [rad]",   20, -3.15, 3.15),
]
for side, Side in [("plus", "Plus"), ("minus", "Minus")]:
    for varname, xtitle, n, lo, hi in HF_1D_VARS:
        for obj, Obj in OBJ_MAP.items():
            col = {"pt":  f"HFSum_{Obj}{Side}Pt",
                   "phi": f"HFSum_{Obj}{Side}Phi",
                   "px":  f"{obj}_{side}_px",
                   "py":  f"{obj}_{side}_py"}[varname]
            H[f"hf|{varname}|{side}|{obj}"] = df.Histo1D(
                (f"h_{obj}_1d_{varname}_{side}", f";{xtitle};Events", n, lo, hi), col)

# Geo-corrected phi histograms (phi-only overlay comparison)
for geo_obj, Obj in GEO_MAP.items():
    for side, Side in [("plus", "Plus"), ("minus", "Minus")]:
        H[f"hf|phi|{side}|{geo_obj}"] = df.Histo1D(
            (f"h_{geo_obj}_phi_{side}", ";vec-sum #phi [rad];Events", 20, -3.15, 3.15),
            f"HFSum_{Obj}{Side}Phi")

# Full-geo histograms (all varnames: pt, px, py, phi)
for geo_obj in GEO_FULL_MAP:
    for side, Side in [("plus", "Plus"), ("minus", "Minus")]:
        for varname, xtitle, n, lo, hi in HF_1D_VARS:
            col = {"pt":  f"HFSum_pfCandGeoFull{Side}Pt",
                   "phi": f"HFSum_pfCandGeoFull{Side}Phi",
                   "px":  f"pfGeoFull_{side}_px",
                   "py":  f"pfGeoFull_{side}_py"}[varname]
            H[f"hf|{varname}|{side}|{geo_obj}"] = df.Histo1D(
                (f"h_{geo_obj}_1d_{varname}_{side}", f";{xtitle};Events", n, lo, hi), col)

if HAS_GEN:
    for side in ("plus", "minus"):
        for obj, _ in res_objs_list:
            H[f"res|{side}|{obj}"] = df.Histo1D(
                (f"h_{obj}_res_{side}",
                 ";#Sigma p_{T}^{reco} #minus #Sigma p_{T}^{gen} [GeV];Events",
                 60, -50, 100),
                f"_res_{obj}_{side}")

for obj in MET_BRANCH:
    for varname, n, lo, hi, xtitle in [
        ("pt",  50,  0,    150, "MET [GeV]"),
        ("phi", 20, -3.15, 3.15, "MET #phi [rad]"),
    ]:
        H[f"met|{obj}|{varname}"] = df.Histo1D(
            (f"h_met_{obj}_{varname}", f";{xtitle};Events", n, lo, hi),
            f"{MET_BRANCH[obj]}_{varname}")

for coord in ("x", "y"):
    H[f"pv|pv|{coord}"] = df.Histo1D(
        (f"h_pv_{coord}",  f";{coord} [cm];Events", 80, -0.2, 0.2), f"PV_{coord}")
    H[f"pv|bs|{coord}"] = df.Histo1D(
        (f"h_bs_{coord}",  f";{coord} [cm];Events", 80, -0.2, 0.2), _pvbs_col(coord))
    H[f"pv|bsmean|{coord}"] = df.Mean(_pvbs_col(coord))
H["pv|pv|z"]      = df.Histo1D(("h_pv_z",        ";z [cm];Events",  60, -30, 30), "PV_z")
H["pv|npvs"]      = df.Histo1D(("h_pv_npvs",     ";N_{PV};Events",  80, 0, 80),   "PV_npvs")
H["pv|npvsgood"]  = df.Histo1D(("h_pv_npvsgood", ";N_{PV};Events",  80, 0, 80),   "PV_npvsGood")

# ── Single event loop: AsNumpy for scatter data triggers all H bookings above ──
fetch_scatter = []
for side, Side in [("plus", "Plus"), ("minus", "Minus")]:
    for obj, Obj in OBJ_MAP.items():
        fetch_scatter += [f"HFSum_{Obj}{Side}Pt", f"HFSum_{Obj}{Side}Phi",
                          f"{obj}_{side}_px", f"{obj}_{side}_py"]
for br in ["CaloMET_pt", "CaloMET_phi", "RawPFMET_pt", "RawPFMET_phi"]:
    fetch_scatter.append(br)
if HAS_GEN:
    fetch_scatter += ["GenMET_pt", "GenMET_phi"]

if HAS_PF_COLL:
    for side, Side in [("plus", "Plus"), ("minus", "Minus")]:
        fetch_scatter += [f"HFSum_pfCandGeo{Side}Pt",  f"HFSum_pfCandGeo{Side}Phi",
                          f"_geoCand{Side}_sx", f"_geoCand{Side}_sy",
                          f"HFSum_pfCandGeoFull{Side}Pt", f"HFSum_pfCandGeoFull{Side}Phi",
                          f"pfGeoFull_{side}_px", f"pfGeoFull_{side}_py"]

scatter_data = df.AsNumpy(fetch_scatter)   # one C++ event loop; fills all H above

def hf_pt (obj, side): return scatter_data[f"HFSum_{OBJ_MAP[obj]}{'Plus' if side=='plus' else 'Minus'}Pt"]
def hf_phi(obj, side): return scatter_data[f"HFSum_{OBJ_MAP[obj]}{'Plus' if side=='plus' else 'Minus'}Phi"]
def hf_px (obj, side): return scatter_data[f"{obj}_{side}_px"]
def hf_py (obj, side): return scatter_data[f"{obj}_{side}_py"]
def hf_get(obj, side, var): return {"pt": hf_pt, "phi": hf_phi, "px": hf_px, "py": hf_py}[var](obj, side)
def met_val(obj, var): return scatter_data[f"{MET_BRANCH[obj]}_{var}"]

def hf_geo_get(geo_type, side, varname):
    Side = "Plus" if side == "plus" else "Minus"
    if geo_type == "phi":
        return {"pt":  scatter_data[f"HFSum_pfCandGeo{Side}Pt"],
                "phi": scatter_data[f"HFSum_pfCandGeo{Side}Phi"],
                "px":  scatter_data[f"_geoCand{Side}_sx"],
                "py":  scatter_data[f"_geoCand{Side}_sy"]}[varname]
    else:
        return {"pt":  scatter_data[f"HFSum_pfCandGeoFull{Side}Pt"],
                "phi": scatter_data[f"HFSum_pfCandGeoFull{Side}Phi"],
                "px":  scatter_data[f"pfGeoFull_{side}_px"],
                "py":  scatter_data[f"pfGeoFull_{side}_py"]}[varname]

# ── HF 1D distributions ────────────────────────────────────────────────────────
RECO_LBL = {"tower": "CaloTower", "pf": "PF total",
             "pfEM": "PF EM", "pfHAD": "PF HAD",
             "towerEM": "Tower EM", "towerHAD": "Tower HAD"}

def _ax(h):
    h.GetXaxis().SetTitleSize(0.05); h.GetYaxis().SetTitleSize(0.05)
    h.GetXaxis().SetLabelSize(0.043); h.GetYaxis().SetLabelSize(0.043)

# towerEM/towerHAD kept in H for scatter plots but excluded from 1D distributions
_HF1D_OBJS = [obj for obj in OBJ_MAP if obj not in ("towerEM", "towerHAD")]

def plot_hf_1d(varname, xtitle, n, lo, hi, side,
               obj_list=None, geo_phi_keys=None, geo_full_keys=None, name_sfx=""):
    obj_list      = obj_list      if obj_list      is not None else _HF1D_OBJS
    geo_phi_keys  = geo_phi_keys  if geo_phi_keys  is not None else list(GEO_MAP)
    geo_full_keys = geo_full_keys if geo_full_keys is not None else list(GEO_FULL_MAP)
    name = f"1d_{varname}_{side}{name_sfx}"
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    hs = {obj: get_h(H, f"hf|{varname}|{side}|{obj}", f"hc_{obj}_{name}", COL[obj])
          for obj in obj_list if f"hf|{varname}|{side}|{obj}" in H}
    hs_geo = {}
    if varname == "phi":
        for geo_obj in geo_phi_keys:
            k = f"hf|phi|{side}|{geo_obj}"
            if k in H:
                hs_geo[geo_obj] = get_h(H, k, f"hc_{geo_obj}_{name}",
                                        GEO_COL[geo_obj], linestyle=2)
    for geo_obj in geo_full_keys:
        k = f"hf|{varname}|{side}|{geo_obj}"
        if k in H:
            hs_geo[geo_obj] = get_h(H, k, f"hc_{geo_obj}_{name}",
                                    GEO_FULL_COL[geo_obj], linestyle=2)
    all_hs = list(hs.values()) + list(hs_geo.values())
    ymax = max(h.GetMaximum() for h in all_hs) * 1.35
    first = True
    for obj in obj_list:
        if obj not in hs: continue
        h = hs[obj]; h.SetMaximum(ymax); h.SetMinimum(0); _ax(h)
        h.Draw("HIST" if first else "HIST SAME"); first = False
    for h in hs_geo.values():
        h.SetMaximum(ymax); h.SetMinimum(0); _ax(h)
        h.Draw("HIST SAME")
    leg_entries  = [(hs[obj], OBJ_LEG[obj], "l") for obj in obj_list if obj in hs]
    leg_entries += [(hs_geo[g], GEO_LEG[g],      "l") for g in geo_phi_keys  if g in hs_geo]
    leg_entries += [(hs_geo[g], GEO_FULL_LEG[g], "l") for g in geo_full_keys if g in hs_geo]
    n_ent = len(leg_entries)
    y1 = max(0.06, 0.48 - 0.045 * n_ent)
    leg = legend(leg_entries, x1=0.53, y1=y1, x2=0.92, y2=0.50)
    leg.Draw()
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
    eta_lbl = "#eta>3.0" if side == "plus" else "#eta<-3.0"
    vlbl = {"pt": "#Sigma p_{T}", "px": "vec-sum p_{x}", "py": "vec-sum p_{y}", "phi": "vec-sum #phi"}[varname]
    t.DrawLatex(0.15, 0.93, f"{vlbl} ({eta_lbl})")
    c.Update(); save(c, name)
    var_html = {"pt": "p<sub>T</sub>", "px": "p<sub>x</sub>", "py": "p<sub>y</sub>", "phi": "&phi;"}[varname]
    eta_html = "&eta;&gt;3.0" if side == "plus" else "&eta;&lt;-3.0"
    saved.append((name, var_html, f"HF {eta_html}"))
    return c, hs, leg, t



# ── HF scatter: reco vs gen ────────────────────────────────────────────────────
def plot_hf_scatter(varname, xtitle, lo, hi, reco, side):
    name = f"scatter_{reco}_{varname}_{side}"
    c = ROOT.TCanvas(name, name, 700, 650)
    c.SetLeftMargin(0.14); c.SetBottomMargin(0.13)
    g = tgraph(hf_get("gen", side, varname), hf_get(reco, side, varname), COL[reco])
    albl = f"#Sigma {xtitle}" if varname == "pt" else xtitle
    frame = c.DrawFrame(lo, lo, hi, hi,
                        f";gen {albl};{RECO_LBL[reco]} {albl}")
    frame.GetXaxis().SetTitleSize(0.048); frame.GetYaxis().SetTitleSize(0.048)
    frame.GetXaxis().SetLabelSize(0.042); frame.GetYaxis().SetLabelSize(0.042)
    dl = diag_line(lo, hi); dl.Draw()
    g.Draw("P SAME")
    eta_lbl = "#eta>3.0" if side == "plus" else "#eta<-3.0"
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
    t.DrawLatex(0.15, 0.93, f"{RECO_LBL[reco]} vs gen {albl} ({eta_lbl})")
    c.Update(); save(c, name)
    var_html = {"pt": "p<sub>T</sub>", "px": "p<sub>x</sub>", "py": "p<sub>y</sub>", "phi": "&phi;"}[varname]
    eta_html = "&eta;&gt;3.0" if side == "plus" else "&eta;&lt;-3.0"
    saved.append((name, f"Scatter {RECO_LBL[reco]} vs gen {var_html}", f"HF {eta_html}"))
    return c, g, dl, frame, t

# ── HF scatter: reco vs reco ───────────────────────────────────────────────────
def plot_hf_scatter_reco_vs_reco(varname, xtitle, lo, hi, xobj, yobj, side):
    name = f"scatter_{yobj}_vs_{xobj}_{varname}_{side}"
    c = ROOT.TCanvas(name, name, 700, 650)
    c.SetLeftMargin(0.14); c.SetBottomMargin(0.13)
    g = tgraph(hf_get(xobj, side, varname), hf_get(yobj, side, varname), ROOT.kViolet + 1)
    xlbl = RECO_LBL[xobj]; ylbl = RECO_LBL[yobj]
    albl = f"#Sigma {xtitle}" if varname == "pt" else xtitle
    frame = c.DrawFrame(lo, lo, hi, hi, f";{xlbl} {albl};{ylbl} {albl}")
    frame.GetXaxis().SetTitleSize(0.048); frame.GetYaxis().SetTitleSize(0.048)
    frame.GetXaxis().SetLabelSize(0.042); frame.GetYaxis().SetLabelSize(0.042)
    dl = diag_line(lo, hi); dl.Draw()
    g.Draw("P SAME")
    eta_lbl = "#eta>3.0" if side == "plus" else "#eta<-3.0"
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
    t.DrawLatex(0.15, 0.93, f"{ylbl} vs {xlbl} {albl} ({eta_lbl})")
    c.Update(); save(c, name)
    var_html = {"pt": "p<sub>T</sub>", "px": "p<sub>x</sub>", "py": "p<sub>y</sub>", "phi": "&phi;"}[varname]
    eta_html = "&eta;&gt;3.0" if side == "plus" else "&eta;&lt;-3.0"
    saved.append((name, f"Scatter {ylbl} vs {xlbl} {var_html}", f"HF {eta_html}"))
    return c, g, dl, frame, t

def plot_hf_scatter_geo_vs_tower(varname, xtitle, lo, hi, geo_type, side):
    lbl = "PF geo #phi-corr" if geo_type == "phi" else "PF full geo"
    col = ROOT.kViolet + 1 if geo_type == "phi" else ROOT.kOrange + 7
    name = f"scatter_geo{geo_type}_vs_tower_{varname}_{side}"
    c = ROOT.TCanvas(name, name, 700, 650)
    c.SetLeftMargin(0.14); c.SetBottomMargin(0.13)
    g = tgraph(hf_get("tower", side, varname), hf_geo_get(geo_type, side, varname), col)
    albl = f"#Sigma {xtitle}" if varname == "pt" else xtitle
    frame = c.DrawFrame(lo, lo, hi, hi,
                        f";CaloTower {albl};{lbl} {albl}")
    frame.GetXaxis().SetTitleSize(0.048); frame.GetYaxis().SetTitleSize(0.048)
    frame.GetXaxis().SetLabelSize(0.042); frame.GetYaxis().SetLabelSize(0.042)
    dl = diag_line(lo, hi); dl.Draw()
    g.Draw("P SAME")
    eta_lbl = "#eta>3.0" if side == "plus" else "#eta<-3.0"
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
    t.DrawLatex(0.15, 0.93, f"{lbl} vs CaloTower {albl} ({eta_lbl})")
    c.Update(); save(c, name)
    var_html = {"pt": "p<sub>T</sub>", "px": "p<sub>x</sub>", "py": "p<sub>y</sub>", "phi": "&phi;"}[varname]
    eta_html = "&eta;&gt;3.0" if side == "plus" else "&eta;&lt;-3.0"
    geo_html = "geo &phi;" if geo_type == "phi" else "full geo"
    saved.append((name, f"Scatter PF {geo_html} vs CaloTower {var_html}", f"HF {eta_html}"))
    return c, g, dl, frame, t

# ── HF response profiles (Y/X vs X, or Y−X vs X for phi) ─────────────────────
def _make_response_profile(x_arr, y_arr, varname, n, lo, hi, pname):
    is_phi = (varname == "phi")
    prof = ROOT.TProfile(pname, "", n, lo, hi)
    x_f = np.asarray(x_arr, dtype=np.float64)
    y_f = np.asarray(y_arr, dtype=np.float64)
    if is_phi:
        for xi, yi in zip(x_f, y_f):
            prof.Fill(xi, yi - xi)
    else:
        mask = np.abs(x_f) > 0.5
        for xi, yi in zip(x_f[mask], y_f[mask]):
            prof.Fill(xi, yi / xi)
    return prof

def _draw_profile(prof, varname, xtitle, col, name, xlbl, ylbl, eta_lbl, ref_line_val):
    albl = xtitle if varname == "phi" else f"#Sigma {xtitle}"
    ytitle = ("mean(Y #minus X) [rad]" if varname == "phi"
              else "mean(Y / X)  [response]")
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.14); c.SetBottomMargin(0.13)
    prof.SetLineColor(col); prof.SetMarkerColor(col)
    prof.SetMarkerStyle(20); prof.SetMarkerSize(0.7)
    prof.GetXaxis().SetTitle(albl)
    prof.GetYaxis().SetTitle(ytitle)
    _ax(prof)
    prof.Draw("E1")
    ref = ROOT.TLine(prof.GetXaxis().GetXmin(), ref_line_val,
                     prof.GetXaxis().GetXmax(), ref_line_val)
    ref.SetLineStyle(2); ref.SetLineColor(ROOT.kBlack); ref.Draw()
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
    t.DrawLatex(0.15, 0.93, f"{ylbl} / {xlbl}  ({eta_lbl})")
    c.Update(); save(c, name)
    return c, prof, ref, t

def plot_hf_profile(varname, xtitle, lo, hi, reco, side):
    x = hf_get("gen", side, varname)
    y = hf_get(reco,  side, varname)
    name = f"profile_{reco}_{varname}_{side}"
    eta_lbl = "#eta>3.0" if side == "plus" else "#eta<-3.0"
    ref = 0 if varname == "phi" else 1
    result = _draw_profile(_make_response_profile(x, y, varname, 25, lo, hi, f"p_{name}"),
                           varname, xtitle, COL[reco], name,
                           "gen", RECO_LBL[reco], eta_lbl, ref)
    var_html = {"pt": "p<sub>T</sub>", "px": "p<sub>x</sub>", "py": "p<sub>y</sub>", "phi": "&phi;"}[varname]
    eta_html = "&eta;&gt;3.0" if side == "plus" else "&eta;&lt;-3.0"
    saved.append((name, f"Profile {RECO_LBL[reco]} / gen {var_html}", f"HF {eta_html}"))
    return result

def plot_hf_profile_reco_vs_reco(varname, xtitle, lo, hi, xobj, yobj, side):
    x = hf_get(xobj, side, varname)
    y = hf_get(yobj, side, varname)
    name = f"profile_{yobj}_vs_{xobj}_{varname}_{side}"
    eta_lbl = "#eta>3.0" if side == "plus" else "#eta<-3.0"
    ref = 0 if varname == "phi" else 1
    result = _draw_profile(_make_response_profile(x, y, varname, 25, lo, hi, f"p_{name}"),
                           varname, xtitle, ROOT.kViolet + 1, name,
                           RECO_LBL[xobj], RECO_LBL[yobj], eta_lbl, ref)
    var_html = {"pt": "p<sub>T</sub>", "px": "p<sub>x</sub>", "py": "p<sub>y</sub>", "phi": "&phi;"}[varname]
    eta_html = "&eta;&gt;3.0" if side == "plus" else "&eta;&lt;-3.0"
    saved.append((name, f"Profile {RECO_LBL[yobj]} / {RECO_LBL[xobj]} {var_html}", f"HF {eta_html}"))
    return result

def plot_hf_profile_geo_vs_tower(varname, xtitle, lo, hi, geo_type, side):
    x = hf_get("tower",        side, varname)
    y = hf_geo_get(geo_type,   side, varname)
    lbl = "PF geo #phi-corr" if geo_type == "phi" else "PF full geo"
    col = ROOT.kViolet + 1 if geo_type == "phi" else ROOT.kOrange + 7
    name = f"profile_geo{geo_type}_vs_tower_{varname}_{side}"
    eta_lbl = "#eta>3.0" if side == "plus" else "#eta<-3.0"
    ref = 0 if varname == "phi" else 1
    result = _draw_profile(_make_response_profile(x, y, varname, 25, lo, hi, f"p_{name}"),
                           varname, xtitle, col, name,
                           "CaloTower", lbl, eta_lbl, ref)
    var_html = {"pt": "p<sub>T</sub>", "px": "p<sub>x</sub>", "py": "p<sub>y</sub>", "phi": "&phi;"}[varname]
    eta_html = "&eta;&gt;3.0" if side == "plus" else "&eta;&lt;-3.0"
    geo_html = "geo &phi;" if geo_type == "phi" else "full geo"
    saved.append((name, f"Profile PF {geo_html} / CaloTower {var_html}", f"HF {eta_html}"))
    return result

# ── HF residuals ───────────────────────────────────────────────────────────────
def plot_hf_res(side):
    name = f"res_{side}"
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    res_objs = [("tower", "CaloTower"), ("pf", "PF total")]
    if HAS_PF_COLL:
        res_objs += [("pfEM", "PF EM"), ("pfHAD", "PF HAD")]
    hs = [get_h(H, f"res|{side}|{obj}", f"hc_{obj}_{name}", COL[obj])
          for obj, _ in res_objs]
    ymax = max(h.GetMaximum() for h in hs) * 1.35
    for i, h in enumerate(hs):
        h.SetMaximum(ymax); _ax(h)
        h.Draw("HIST" if i == 0 else "HIST SAME")
    ln = ROOT.TLine(0, 0, 0, ymax); ln.SetLineStyle(3); ln.Draw()
    leg = legend([(h, f"{lbl} #minus gen", "l") for h, (_, lbl) in zip(hs, res_objs)])
    leg.Draw()
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
    eta_lbl = "#eta>3.0" if side == "plus" else "#eta<-3.0"
    t.DrawLatex(0.15, 0.93, f"reco #minus gen #Sigma p_{{T}} ({eta_lbl})")
    c.Update(); save(c, name)
    eta_html = "&eta;&gt;3.0" if side == "plus" else "&eta;&lt;-3.0"
    saved.append((name, "Residuals", f"HF {eta_html}"))
    return [c] + hs + [ln, leg, t]

# ── Primary Vertex / Beam Spot ────────────────────────────────────────────────
def plot_pv_xy(coord):
    name = f"pv_{coord}"
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    h_pv = get_h(H, f"pv|pv|{coord}", f"hc_pv_{coord}",  ROOT.kBlue)
    h_bs = get_h(H, f"pv|bs|{coord}", f"hc_bs_{coord}",  ROOT.kRed, linestyle=2)
    ymax = max(h_pv.GetMaximum(), h_bs.GetMaximum()) * 1.4
    for h in (h_pv, h_bs):
        h.SetMaximum(ymax); h.SetMinimum(0); _ax(h)
    h_pv.Draw("HIST"); h_bs.Draw("HIST SAME")
    bs_mean = float(H[f"pv|bsmean|{coord}"].GetValue())
    leg = legend([(h_pv, f"Leading PV {coord}", "l"),
                  (h_bs, f"Beam spot {coord}  (#bar{{x}}={bs_mean:.3f} cm)", "l")],
                 x1=0.14, y1=0.65, x2=0.86, y2=0.88)
    leg.Draw()
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
    t.DrawLatex(0.15, 0.93, f"Primary vertex {coord}")
    c.Update(); save(c, name)
    saved.append((name, f"PV {coord}", "Primary Vertex"))
    return c, h_pv, h_bs, leg, t

def plot_pv_z():
    name = "pv_z"
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    h = get_h(H, "pv|pv|z", "hc_pv_z", ROOT.kBlue)
    _ax(h); h.Draw("HIST")
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
    t.DrawLatex(0.15, 0.93, "Primary vertex z")
    c.Update(); save(c, name)
    saved.append((name, "PV z", "Primary Vertex"))
    return c, h, t

def plot_pv_npvs():
    name = "pv_npvs"
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    h_all  = get_h(H, "pv|npvs",     "hc_npvs",     ROOT.kBlue)
    h_good = get_h(H, "pv|npvsgood", "hc_npvsgood", ROOT.kRed, linestyle=2)
    ymax = max(h_all.GetMaximum(), h_good.GetMaximum()) * 1.35
    for h in (h_all, h_good):
        h.SetMaximum(ymax); h.SetMinimum(0); _ax(h)
    h_all.Draw("HIST"); h_good.Draw("HIST SAME")
    leg = legend([(h_all, "N_{PV} (all)", "l"), (h_good, "N_{PV}^{good}", "l")],
                 x1=0.55, y1=0.65, x2=0.88, y2=0.88)
    leg.Draw()
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
    t.DrawLatex(0.15, 0.93, "Number of reconstructed primary vertices")
    c.Update(); save(c, name)
    saved.append((name, "N_{PV}", "Primary Vertex"))
    return c, h_all, h_good, leg, t

alive.append(plot_pv_xy("x"))
alive.append(plot_pv_xy("y"))
alive.append(plot_pv_z())
alive.append(plot_pv_npvs())

# ── MET distributions ──────────────────────────────────────────────────────────
def plot_met(varname):
    name = f"met_{varname}"
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    objs = list(MET_BRANCH.keys())
    hs = {obj: get_h(H, f"met|{obj}|{varname}", f"hc_met_{obj}_{varname}", COL[obj])
          for obj in objs}
    ymax = max(h.GetMaximum() for h in hs.values()) * 1.35
    first = True
    for obj, h in hs.items():
        h.SetMaximum(ymax); h.SetMinimum(0); _ax(h)
        h.Draw("HIST" if first else "HIST SAME"); first = False
    leg = legend([(hs[obj], MET_LBL[obj], "l") for obj in objs])
    leg.Draw()
    t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
    t.DrawLatex(0.15, 0.93, "MET")
    c.Update(); save(c, name)
    var_html = "p<sub>T</sub>" if varname == "pt" else "&phi;"
    saved.append((name, f"MET {var_html}", "MET distributions"))
    return c, hs, leg, t

# produce HF plots
_phi_main_objs  = [o for o in _HF1D_OBJS if o not in ("pfEM", "pfHAD")]
for side in ["plus", "minus"]:
    for var, xtitle, n, lo, hi in [
        ("pt",  "#Sigma p_{T} [GeV]", 50,  0,   120),
        ("px",  "#Sigma p_{x} [GeV]", 50, -100, 100),
        ("py",  "#Sigma p_{y} [GeV]", 50, -100, 100),
        ("phi", "vec-sum #phi [rad]", 20, -3.15, 3.15),
    ]:
        if var == "phi" and HAS_PF_COLL:
            alive.append(plot_hf_1d(var, xtitle, n, lo, hi, side,
                                    obj_list=_phi_main_objs,
                                    geo_phi_keys=["pfGeo"]))
            alive.append(plot_hf_1d(var, xtitle, n, lo, hi, side,
                                    obj_list=["pfEM", "pfHAD"],
                                    geo_phi_keys=["pfGeoEM", "pfGeoHAD"],
                                    geo_full_keys=[],
                                    name_sfx="_emhad"))
        else:
            alive.append(plot_hf_1d(var, xtitle, n, lo, hi, side))

SCATTER_VARS = [("pt",  "p_{T} [GeV]",          0,     100),
                ("px",  "vec-sum p_{x} [GeV]", -70,    70),
                ("py",  "vec-sum p_{y} [GeV]", -70,    70),
                ("phi", "vec-sum #phi [rad]",  -3.15, 3.15)]
_reco_list = ["tower", "pf"] + (["pfEM", "pfHAD"] if HAS_PF_COLL else [])
if HAS_GEN:
    for side in ["plus", "minus"]:
        for var, xtitle, lo, hi in SCATTER_VARS:
            for reco in _reco_list:
                alive.append(plot_hf_scatter(var, xtitle, lo, hi, reco, side))
                alive.append(plot_hf_profile(var, xtitle, lo, hi, reco, side))

_reco_reco_pairs = [("tower", "pf")]
if HAS_PF_COLL:
    _reco_reco_pairs += [("pf", "pfEM"), ("pf", "pfHAD")]
    if HAS_TOWER_COLL:
        _reco_reco_pairs += [("towerEM", "pfEM"), ("towerHAD", "pfHAD")]
    else:
        _reco_reco_pairs += [("tower", "pfEM"), ("tower", "pfHAD")]
for side in ["plus", "minus"]:
    for var, xtitle, lo, hi in SCATTER_VARS:
        for xobj, yobj in _reco_reco_pairs:
            alive.append(plot_hf_scatter_reco_vs_reco(var, xtitle, lo, hi, xobj, yobj, side))
            alive.append(plot_hf_profile_reco_vs_reco(var, xtitle, lo, hi, xobj, yobj, side))

if HAS_PF_COLL:
    for side in ["plus", "minus"]:
        for var, xtitle, lo, hi in SCATTER_VARS:
            for geo_type in ["phi", "full"]:
                alive.append(plot_hf_scatter_geo_vs_tower(var, xtitle, lo, hi, geo_type, side))
                alive.append(plot_hf_profile_geo_vs_tower(var, xtitle, lo, hi, geo_type, side))

for varname in ["pt", "phi"]:
    alive.append(plot_met(varname))

if HAS_GEN:
    for side in ["plus", "minus"]:
        alive.append(plot_hf_res(side))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Full-detector vector-sum plots  (optional)
# ══════════════════════════════════════════════════════════════════════════════
if HAS_COLLECTIONS:
    HAS_GEN_COLL = HAS_GEN and "AllGenPart_pt" in cols

    COLLS = [
        ("tower", "CaloTower",  "CaloTower"),
        ("pf",    "PF cand",    "RecoPFCand"),
    ]
    if HAS_GEN_COLL:
        COLLS.append(("gen", "Gen", "AllGenPart"))

    OBJ_LBL = {"tower": "CaloTower", "pf": "PF cand", "gen": "Gen"}

    df2 = ROOT.RDataFrame("Events", infile)
    if HAS_GEN_COLL:
        df2 = df2.Define("gen_nonnu",
            "abs(AllGenPart_pdgId) != 12 && abs(AllGenPart_pdgId) != 14 && abs(AllGenPart_pdgId) != 16")
    for short, _, branch in COLLS:
        mask = "[gen_nonnu]" if short == "gen" else ""
        df2 = df2.Define(f"vs_{short}_sumx",  f"Sum({branch}_pt{mask} * cos({branch}_phi{mask}))")
        df2 = df2.Define(f"vs_{short}_sumy",  f"Sum({branch}_pt{mask} * sin({branch}_phi{mask}))")
        df2 = df2.Define(f"vs_{short}_sumpt", f"hypot(vs_{short}_sumx, vs_{short}_sumy)")

    for short, met_b in MET_BRANCH.items():
        df2 = df2.Define(f"vs_met_{short}_px", f"{met_b}_pt * cos({met_b}_phi)")
        df2 = df2.Define(f"vs_met_{short}_py", f"{met_b}_pt * sin({met_b}_phi)")

    # CaloMET reconstruction check
    df2 = df2.Define("muon_calosel",
        "Muon_tightId == 1 && Muon_pt > 10.f && abs(Muon_eta) < 2.5f")
    df2 = df2.Define("vs_muon_sel_sumx", "Sum(Muon_pt[muon_calosel] * cos(Muon_phi[muon_calosel]))")
    df2 = df2.Define("vs_muon_sel_sumy", "Sum(Muon_pt[muon_calosel] * sin(Muon_phi[muon_calosel]))")
    df2 = df2.Define("tower_pt03",   "CaloTower_pt[CaloTower_pt > 0.3f]")
    df2 = df2.Define("tower_phi03",  "CaloTower_phi[CaloTower_pt > 0.3f]")
    df2 = df2.Define("vs_tower_sumx03", "Sum(tower_pt03 * cos(tower_phi03))")
    df2 = df2.Define("vs_tower_sumy03", "Sum(tower_pt03 * sin(tower_phi03))")

    # Per-object distributions |eta|>3
    OBJ_DIST = [("tower", "CaloTower", False), ("pf", "RecoPFCand", False)]
    if HAS_GEN_COLL:
        OBJ_DIST.append(("gen", "AllGenPart", True))
    for short, branch, nu_cut in OBJ_DIST:
        nu = " && gen_nonnu" if nu_cut else ""
        cut = f"abs({branch}_eta) > 3.0{nu}"
        df2 = df2.Define(f"obj_{short}_pt",  f"{branch}_pt[{cut}]")
        df2 = df2.Define(f"obj_{short}_eta", f"{branch}_eta[{cut}]")
        df2 = df2.Define(f"obj_{short}_phi", f"{branch}_phi[{cut}]")
    for short, _, _ in OBJ_DIST:
        df2 = df2.Define(f"obj_{short}_E", f"obj_{short}_pt * cosh(obj_{short}_eta)")

    df2 = df2.Define("vs_reco_calomet_px_v0", "-vs_tower_sumx")
    df2 = df2.Define("vs_reco_calomet_py_v0", "-vs_tower_sumy")
    df2 = df2.Define("vs_reco_calomet_px_v4", "-vs_tower_sumx03 - vs_muon_sel_sumx")
    df2 = df2.Define("vs_reco_calomet_py_v4", "-vs_tower_sumy03 - vs_muon_sel_sumy")

    # CaloMET residual columns for lazy histogram booking
    CALOMET_CHECK = [
        ("v0", "-(all towers)",             ROOT.kBlue + 1),
        ("v4", "-(towers E_{T}>0.3) - #mu", ROOT.kRed  + 1),
    ]
    for v, _, _ in CALOMET_CHECK:
        for comp in ("px", "py"):
            df2 = df2.Define(f"_calores_{v}_{comp}",
                             f"vs_reco_calomet_{comp}_{v} - vs_met_tower_{comp}")

    # HF sum-E
    for sign, cut in [("plus", "> 3.0f"), ("minus", "< -3.0f")]:
        df2 = df2.Define(f"vs_tower_hf_sumE_{sign}",
            f"Sum((CaloTower_emEnergy + CaloTower_hadEnergy)[CaloTower_eta {cut}])")
        df2 = df2.Define(f"vs_pf_hf_sumE_{sign}",
            f"Sum(RecoPFCand_energy[RecoPFCand_eta {cut}])")
    df2 = df2.Define("vs_tower_hf_sumE", "vs_tower_hf_sumE_plus + vs_tower_hf_sumE_minus")
    df2 = df2.Define("vs_pf_hf_sumE",    "vs_pf_hf_sumE_plus + vs_pf_hf_sumE_minus")

    # PF categories
    PF_CATS = [
        ("all",     "All PF",        None),
        ("charged", "Charged PF",    "abs(RecoPFCand_pdgId)==11 || abs(RecoPFCand_pdgId)==13 || abs(RecoPFCand_pdgId)==211"),
        ("hf",      "HF (|#eta|>3)", "abs(RecoPFCand_eta)>3.0f"),
    ]
    for cat, _, filt in PF_CATS:
        if filt is None:
            df2 = df2.Define(f"pfcat_{cat}_pt",  "RecoPFCand_pt")
            df2 = df2.Define(f"pfcat_{cat}_phi", "RecoPFCand_phi")
        else:
            df2 = df2.Define(f"pfcat_{cat}_mask", filt)
            df2 = df2.Define(f"pfcat_{cat}_pt",   f"RecoPFCand_pt[pfcat_{cat}_mask]")
            df2 = df2.Define(f"pfcat_{cat}_phi",  f"RecoPFCand_phi[pfcat_{cat}_mask]")
        df2 = df2.Define(f"pfcat_{cat}_sumx",   f"Sum(pfcat_{cat}_pt * cos(pfcat_{cat}_phi))")
        df2 = df2.Define(f"pfcat_{cat}_sumy",   f"Sum(pfcat_{cat}_pt * sin(pfcat_{cat}_phi))")
        df2 = df2.Define(f"pfcat_{cat}_sumpt",  f"hypot(pfcat_{cat}_sumx, pfcat_{cat}_sumy)")
        df2 = df2.Define(f"pfcat_{cat}_sumphi", f"atan2(pfcat_{cat}_sumy, pfcat_{cat}_sumx)")

    # CaloTower |eta|>3 vector sum
    df2 = df2.Define("ct_hf_pt",     "CaloTower_pt[abs(CaloTower_eta) > 3.0f]")
    df2 = df2.Define("ct_hf_phi",    "CaloTower_phi[abs(CaloTower_eta) > 3.0f]")
    df2 = df2.Define("ct_hf_sumx",   "Sum(ct_hf_pt * cos(ct_hf_phi))")
    df2 = df2.Define("ct_hf_sumy",   "Sum(ct_hf_pt * sin(ct_hf_phi))")
    df2 = df2.Define("ct_hf_sumpt",  "hypot(ct_hf_sumx, ct_hf_sumy)")
    df2 = df2.Define("ct_hf_sumphi", "atan2(ct_hf_sumy, ct_hf_sumx)")

    # PF HF EM / HAD combined both sides
    if HAS_PF_COLL:
        for cat, pdg in [("Em", "2"), ("Had", "1")]:
            df2 = df2.Define(f"_pfHF{cat}_mask",
                             f"abs(RecoPFCand_eta) > 3.0f && RecoPFCand_pdgId == {pdg}")
            df2 = df2.Define(f"vs_pfHF{cat}_sumx",
                             f"Sum(RecoPFCand_pt[_pfHF{cat}_mask] * cos(RecoPFCand_phi[_pfHF{cat}_mask]))")
            df2 = df2.Define(f"vs_pfHF{cat}_sumy",
                             f"Sum(RecoPFCand_pt[_pfHF{cat}_mask] * sin(RecoPFCand_phi[_pfHF{cat}_mask]))")
            df2 = df2.Define(f"vs_pfHF{cat}_sumpt",
                             f"hypot(vs_pfHF{cat}_sumx, vs_pfHF{cat}_sumy)")

    # Geo-corrected HF PF vector sum (both sides, phi and pt referenced to (0,0,0))
    #   R_HF = 1115 / sinh(|eta|)   — transverse distance from beam axis to cell
    #   x_geo, y_geo — Cartesian geo-centre position (undoing PV transverse offset)
    #   pt_geo = pt * (1 - PV_z * sign(eta) / 1115)  — corrects theta for z_PV
    df2 = df2.Define("_pfhfgeo_mask", "abs(RecoPFCand_eta) > 3.0f")
    df2 = df2.Define("_pfhfgeo_eta",  "RecoPFCand_eta[_pfhfgeo_mask]")
    df2 = df2.Define("_pfhfgeo_phi",  "RecoPFCand_phi[_pfhfgeo_mask]")
    df2 = df2.Define("_pfhfgeo_pt",   "RecoPFCand_pt[_pfhfgeo_mask]")
    df2 = df2.Define("_pfhfgeo_r",    "1115.0f / sinh(abs(_pfhfgeo_eta))")
    df2 = df2.Define("_pfhfgeo_xg",   "_pfhfgeo_r*cos(_pfhfgeo_phi) + (float)PV_x")
    df2 = df2.Define("_pfhfgeo_yg",   "_pfhfgeo_r*sin(_pfhfgeo_phi) + (float)PV_y")
    df2 = df2.Define("_pfhfgeo_rg",   "sqrt(_pfhfgeo_xg*_pfhfgeo_xg + _pfhfgeo_yg*_pfhfgeo_yg)")
    df2 = df2.Define("_pfhfgeo_sg",   "_pfhfgeo_eta / abs(_pfhfgeo_eta)")  # ±1: sign(eta)
    df2 = df2.Define("_pfhfgeo_tg",   "_pfhfgeo_pt * (1.0f - (float)PV_z * _pfhfgeo_sg / 1115.0f)")
    df2 = df2.Define("pfcat_hf_geo_sumx",   "Sum(_pfhfgeo_tg * _pfhfgeo_xg / _pfhfgeo_rg)")
    df2 = df2.Define("pfcat_hf_geo_sumy",   "Sum(_pfhfgeo_tg * _pfhfgeo_yg / _pfhfgeo_rg)")
    df2 = df2.Define("pfcat_hf_geo_sumpt",  "hypot(pfcat_hf_geo_sumx, pfcat_hf_geo_sumy)")
    df2 = df2.Define("pfcat_hf_geo_sumphi", "atan2(pfcat_hf_geo_sumy, pfcat_hf_geo_sumx)")

    # Full geo-corrected HF PF sum: both phi AND eta/pt referenced to geometric origin
    #   R = (sign(eta)*1115 - PV_z) / sinh(eta)  (accurate R including z_PV)
    #   D = sqrt(x_geo^2 + y_geo^2 + 1115^2)     (3-D distance, for correct sin(theta))
    #   E = pt * cosh(|eta|);  p_T^geo = E * r_geo / D
    df2 = df2.Define("_pfhfgeoeta_R",
                     "(_pfhfgeo_sg * 1115.0f - (float)PV_z) / sinh(_pfhfgeo_eta)")
    df2 = df2.Define("_pfhfgeoeta_xg",  "_pfhfgeoeta_R * cos(_pfhfgeo_phi) + (float)PV_x")
    df2 = df2.Define("_pfhfgeoeta_yg",  "_pfhfgeoeta_R * sin(_pfhfgeo_phi) + (float)PV_y")
    df2 = df2.Define("_pfhfgeoeta_D",
                     "sqrt(_pfhfgeoeta_xg*_pfhfgeoeta_xg"
                     "   + _pfhfgeoeta_yg*_pfhfgeoeta_yg + 1115.0f*1115.0f)")
    df2 = df2.Define("_pfhfgeoeta_E",   "_pfhfgeo_pt * cosh(_pfhfgeo_eta)")
    df2 = df2.Define("pfcat_hf_geoeta_sumx",  "Sum(_pfhfgeoeta_E * _pfhfgeoeta_xg / _pfhfgeoeta_D)")
    df2 = df2.Define("pfcat_hf_geoeta_sumy",  "Sum(_pfhfgeoeta_E * _pfhfgeoeta_yg / _pfhfgeoeta_D)")
    df2 = df2.Define("pfcat_hf_geoeta_sumpt", "hypot(pfcat_hf_geoeta_sumx, pfcat_hf_geoeta_sumy)")
    df2 = df2.Define("pfcat_hf_geoeta_sumphi","atan2(pfcat_hf_geoeta_sumy, pfcat_hf_geoeta_sumx)")

    # ── Book all Section-2 histograms lazily ────────────────────────────────────
    H2 = {}

    # per-object distributions |eta|>3
    OBJ_HIST_CFG = [
        ("pt",  "p_{T} [GeV]", 50,   0,   10),
        ("eta", "#eta",        60,  -6,    6),
        ("phi", "#phi [rad]",  36, -3.15, 3.15),
    ]
    for short, _, _ in OBJ_DIST:
        for varname, _, n, lo, hi in OBJ_HIST_CFG:
            col = f"obj_{short}_{varname}"
            H2[(short, varname, None)] = df2.Histo1D(
                (f"h_obj_{short}_{varname}", "", n, lo, hi), col)
            if varname in ("eta", "phi"):
                H2[(short, varname, "pt")] = df2.Histo1D(
                    (f"h_obj_{short}_{varname}_wpt", "", n, lo, hi), col, f"obj_{short}_pt")
                H2[(short, varname, "E")] = df2.Histo1D(
                    (f"h_obj_{short}_{varname}_wE",  "", n, lo, hi), col, f"obj_{short}_E")

    # HF sum-E
    H2["sumE|tower"] = df2.Histo1D(("h_sumE_tower", ";#Sigma E [GeV];Events", 60, 0, 90000), "vs_tower_hf_sumE")
    H2["sumE|pf"]    = df2.Histo1D(("h_sumE_pf",    ";#Sigma E [GeV];Events", 60, 0, 90000), "vs_pf_hf_sumE")

    # full-detector 1D (COLLS + pfHFEm/Had overlay)
    _VS1D_ENTRIES = [(s, l) for s, l, _ in COLLS]
    if HAS_PF_COLL:
        _VS1D_ENTRIES += [("pfHFEm", "PF HF EM"), ("pfHFHad", "PF HF HAD")]
    _VS1D_COL = {**{s: COL[s] for s, _, _ in COLLS},
                 "pfHFEm": ROOT.kOrange + 1, "pfHFHad": ROOT.kGreen + 2}

    _VS1D_VARS = [
        ("pt", "#Sigma p_{T} [GeV]", 50,    0, 3000),
        ("px", "#Sigma p_{x} [GeV]", 60, -300,  300),
        ("py", "#Sigma p_{y} [GeV]", 60, -300,  300),
    ]
    _vs1d_col_map = {
        "pt": lambda s: f"vs_{s}_sumpt",
        "px": lambda s: f"vs_{s}_sumx",
        "py": lambda s: f"vs_{s}_sumy",
    }
    for varname, xtitle, n, lo, hi in _VS1D_VARS:
        for s, _ in _VS1D_ENTRIES:
            H2[f"vs1d|{varname}|{s}"] = df2.Histo1D(
                (f"h_vs1d_{s}_{varname}", f";{xtitle};Events", n, lo, hi),
                _vs1d_col_map[varname](s))

    # CaloMET residuals
    for v, _, col in CALOMET_CHECK:
        for comp in ("px", "py"):
            H2[f"calores|{v}|{comp}"] = df2.Histo1D(
                (f"h_calores_{v}_{comp}",
                 f";Reconstructed #minus stored CaloMET "
                 f"{'p_{x}' if comp=='px' else 'p_{y}'} [GeV];Events",
                 50, -40, 40),
                f"_calores_{v}_{comp}")
    # StdDev of residuals (for legend RMS label)
    for v, _, _ in CALOMET_CHECK:
        for comp in ("px", "py"):
            H2[f"caloresstd|{v}|{comp}"] = df2.StdDev(f"_calores_{v}_{comp}")

    # PF category vector sum
    PF_CAT_COLS = [ROOT.kBlack, ROOT.kRed, ROOT.kBlue]
    for varname in ("pt", "phi"):
        n, lo, hi, xtitle = {
            "pt":  (50,    0, 500, "#Sigma p_{T} [GeV]"),
            "phi": (36, -3.15, 3.15, "Vec-sum #phi [rad]"),
        }[varname]
        col_key = {"pt": "pfcat_{}_sumpt", "phi": "pfcat_{}_sumphi"}[varname]
        ct_col  = {"pt": "ct_hf_sumpt",    "phi": "ct_hf_sumphi"}[varname]
        for cat, _, _ in PF_CATS:
            H2[f"pfcat|{varname}|{cat}"] = df2.Histo1D(
                (f"h_pfcat_{cat}_{varname}", f";{xtitle};Events", n, lo, hi),
                col_key.format(cat))
        H2[f"pfcat|{varname}|ct_hf"] = df2.Histo1D(
            (f"h_ct_hf_{varname}", f";{xtitle};Events", n, lo, hi), ct_col)
        H2[f"pfcat|{varname}|hf_geo"] = df2.Histo1D(
            (f"h_pfcat_hf_geo_{varname}", f";{xtitle};Events", n, lo, hi),
            {"pt": "pfcat_hf_geo_sumpt", "phi": "pfcat_hf_geo_sumphi"}[varname])
        H2[f"pfcat|{varname}|hf_geoeta"] = df2.Histo1D(
            (f"h_pfcat_hf_geoeta_{varname}", f";{xtitle};Events", n, lo, hi),
            {"pt": "pfcat_hf_geoeta_sumpt", "phi": "pfcat_hf_geoeta_sumphi"}[varname])

    # ── Scatter data for Section 2 (AsNumpy triggers event loop → fills H2) ──────
    fetch_vs_scatter = []
    for short, _, _ in COLLS:
        fetch_vs_scatter += [f"vs_{short}_sumx", f"vs_{short}_sumy", f"vs_{short}_sumpt"]
    for short, met_b in MET_BRANCH.items():
        fetch_vs_scatter += [f"{met_b}_pt", f"vs_met_{short}_px", f"vs_met_{short}_py"]
    for v in ["v0", "v4"]:
        fetch_vs_scatter += [f"vs_reco_calomet_px_{v}", f"vs_reco_calomet_py_{v}"]
    fetch_vs_scatter += ["vs_met_tower_px", "vs_met_tower_py"]
    for sign in ["plus", "minus"]:
        fetch_vs_scatter += [f"vs_tower_hf_sumE_{sign}", f"vs_pf_hf_sumE_{sign}"]

    vs_data = df2.AsNumpy(fetch_vs_scatter)   # one C++ event loop; fills all H2 above

    n_events = len(vs_data["vs_tower_sumx"])

    def vs_val(short, var):
        return {"pt": vs_data[f"vs_{short}_sumpt"],
                "px": vs_data[f"vs_{short}_sumx"],
                "py": vs_data[f"vs_{short}_sumy"]}[var]

    def vs_met(short, var):
        return {"pt": vs_data[f"{MET_BRANCH[short]}_pt"],
                "px": vs_data[f"vs_met_{short}_px"],
                "py": vs_data[f"vs_met_{short}_py"]}[var]

    # ── per-object distributions |eta|>3 ────────────────────────────────────────
    OBJ_COL  = {"tower": ROOT.kBlue, "pf": ROOT.kRed,  "gen": ROOT.kBlack}
    OBJ_LBL2 = {"tower": "CaloTower", "pf": "PF cand", "gen": "Gen (no #nu)"}

    def plot_obj_dist(varname, xtitle, n, lo, hi, logy=False, overflow=False, weight_var=None):
        suffix = f"_w{weight_var}" if weight_var else ""
        name = f"obj_dist_{varname}{suffix}"
        c = ROOT.TCanvas(name, name, 800, 600)
        c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
        hs = {}
        for short, _, _ in OBJ_DIST:
            h = H2[(short, varname, weight_var)].GetValue().Clone(
                    f"hc_obj_{short}_{varname}{suffix}")
            if overflow:
                nb = h.GetNbinsX()
                h.SetBinContent(nb, h.GetBinContent(nb) + h.GetBinContent(nb + 1))
                h.SetBinContent(nb + 1, 0)
            if weight_var is not None:
                h.Scale(1.0 / n_events)
            h.SetLineColor(OBJ_COL[short]); h.SetLineWidth(2)
            hs[short] = h
        ytitle = {"pt": "#Sigma p_{T} / event [GeV]",
                  "E":  "#Sigma E / event [GeV]"}.get(weight_var, "Counts")
        for h in hs.values():
            h.GetYaxis().SetTitle(ytitle)
        ymax = max(h.GetMaximum() for h in hs.values()) * (3 if logy else 1.35)
        ymin = min(h.GetMinimum(0) for h in hs.values()) * 0.5 if logy else 0
        first = True
        for short, _, _ in OBJ_DIST:
            h = hs[short]; h.SetMaximum(ymax); h.SetMinimum(ymin); _ax(h)
            h.Draw("HIST" if first else "HIST SAME"); first = False
        if logy: c.SetLogy()
        leg = legend([(hs[s], OBJ_LBL2[s], "l") for s, _, _ in OBJ_DIST])
        leg.Draw()
        t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
        vlbl = {"pt": "p_{T}", "eta": "#eta", "phi": "#phi"}[varname]
        wlbl = {"pt": "#Sigma p_{T}", "E": "#Sigma E"}.get(weight_var, "Objects")
        t.DrawLatex(0.15, 0.93, f"{wlbl} vs {vlbl} (|#eta|>3.0)")
        c.Update(); save(c, name)
        var_html = {"pt": "p<sub>T</sub>", "eta": "&eta;", "phi": "&phi;"}[varname]
        sec = {"pt": "Object p<sub>T</sub> sum (|&eta;|&gt;3.0)",
               "E":  "Object E sum (|&eta;|&gt;3.0)"}.get(weight_var,
               "Object distributions (|&eta;|&gt;3.0)")
        saved.append((name, var_html, sec))
        return c, hs, leg, t

    # ── HF sum-E comparison ──────────────────────────────────────────────────────
    def plot_hf_sumE():
        name = "hf_sumE"
        c = ROOT.TCanvas(name, name, 800, 600)
        c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
        ht = get_h(H2, "sumE|tower", "hc_sumE_tower", ROOT.kBlue)
        hp = get_h(H2, "sumE|pf",    "hc_sumE_pf",    ROOT.kRed)
        ymax = max(ht.GetMaximum(), hp.GetMaximum()) * 1.35
        for h in (ht, hp):
            h.SetMaximum(ymax); h.GetYaxis().SetTitle("Events"); _ax(h)
        ht.Draw("HIST"); hp.Draw("HIST SAME")
        leg = legend([(ht, "CaloTower", "l"), (hp, "PF cand", "l")])
        leg.Draw()
        t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
        t.DrawLatex(0.15, 0.93, "#Sigma E (|#eta|>3.0)")
        c.Update(); save(c, name)
        saved.append((name, "#Sigma E", "Object distributions (|&eta;|&gt;3.0)"))
        return c, ht, hp, leg, t

    # ── HF scatter: CaloTower Σ E vs PF Σ E per side ────────────────────────────
    def plot_hf_sumE_scatter(side):
        eta_lbl  = "#eta>3.0" if side == "plus" else "#eta<-3.0"
        eta_html = "&eta;&gt;3.0" if side == "plus" else "&eta;&lt;-3.0"
        name = f"hf_scatter_sumE_{side}"
        c = ROOT.TCanvas(name, name, 700, 650)
        c.SetLeftMargin(0.14); c.SetBottomMargin(0.13)
        lo, hi = 0, 40000
        frame = c.DrawFrame(lo, lo, hi, hi, ";CaloTower #Sigma E [GeV];PF cand #Sigma E [GeV]")
        frame.GetXaxis().SetTitleSize(0.048); frame.GetYaxis().SetTitleSize(0.048)
        frame.GetXaxis().SetLabelSize(0.042); frame.GetYaxis().SetLabelSize(0.042)
        dl = diag_line(lo, hi); dl.Draw()
        g = tgraph(vs_data[f"vs_tower_hf_sumE_{side}"],
                   vs_data[f"vs_pf_hf_sumE_{side}"], ROOT.kViolet + 1)
        g.Draw("P SAME")
        t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
        t.DrawLatex(0.15, 0.93, f"PF cand vs CaloTower #Sigma E ({eta_lbl})")
        c.Update(); save(c, name)
        saved.append((name, "#Sigma E scatter", f"HF {eta_html}"))
        return c, g, dl, frame, t

    # ── full-detector 1D distributions ──────────────────────────────────────────
    def plot_vs_1d(varname, xtitle, n, lo, hi):
        name = f"all_1d_{varname}"
        c = ROOT.TCanvas(name, name, 800, 600)
        c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
        hs = {s: get_h(H2, f"vs1d|{varname}|{s}", f"hc_vs1d_{s}_{varname}", _VS1D_COL[s])
              for s, _ in _VS1D_ENTRIES}
        ymax = max(h.GetMaximum() for h in hs.values()) * 1.35
        first = True
        for s, _ in _VS1D_ENTRIES:
            h = hs[s]; h.SetMaximum(ymax); h.SetMinimum(0); _ax(h)
            h.Draw("HIST" if first else "HIST SAME"); first = False
        objs = [c, hs]
        if varname in ("px", "py"):
            ln0 = ROOT.TLine(0, 0, 0, ymax)
            ln0.SetLineStyle(2); ln0.SetLineColor(ROOT.kGray + 1); ln0.SetLineWidth(1)
            ln0.Draw(); objs.append(ln0)
        leg = legend([(hs[s], lbl, "l") for s, lbl in _VS1D_ENTRIES])
        leg.Draw()
        t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
        vlbl = {"pt": "p_{T}", "px": "p_{x}", "py": "p_{y}"}[varname]
        t.DrawLatex(0.15, 0.93, f"#Sigma {vlbl} (full detector)")
        c.Update(); save(c, name)
        var_html = {"pt": "p<sub>T</sub>", "px": "p<sub>x</sub>", "py": "p<sub>y</sub>", "phi": "&phi;"}[varname]
        saved.append((name, f"Full-detector #Sigma {var_html}", "Full-detector vector sum"))
        return tuple(objs) + (leg, t)

    # ── full-detector scatter: vecsum vs MET ────────────────────────────────────
    VS_SCATTER_RANGES = {"pt": (0, 300), "px": (-200, 200), "py": (-200, 200)}

    def plot_vs_scatter_met(short, varname):
        name = f"all_scatter_vs_met_{short}_{varname}"
        c = ROOT.TCanvas(name, name, 700, 650)
        c.SetLeftMargin(0.14); c.SetBottomMargin(0.13)
        lo, hi = VS_SCATTER_RANGES[varname]
        vlbl = {"pt": "p_{T}", "px": "p_{x}", "py": "p_{y}"}[varname]
        frame = c.DrawFrame(lo, lo if varname == "pt" else -hi, hi, hi,
                            f";{OBJ_LBL[short]} #Sigma {vlbl} [GeV];{MET_LBL[short]} {vlbl} [GeV]")
        frame.GetXaxis().SetTitleSize(0.048); frame.GetYaxis().SetTitleSize(0.048)
        frame.GetXaxis().SetLabelSize(0.042); frame.GetYaxis().SetLabelSize(0.042)
        slope = 1 if varname == "pt" else -1
        rl = diag_line(lo, hi, slope); rl.Draw()
        g = tgraph(vs_val(short, varname), vs_met(short, varname), COL[short])
        g.Draw("P SAME")
        t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
        t.DrawLatex(0.15, 0.93, f"{MET_LBL[short]} vs {OBJ_LBL[short]} #Sigma {vlbl}")
        c.Update(); save(c, name)
        var_html = {"pt": "p<sub>T</sub>", "px": "p<sub>x</sub>", "py": "p<sub>y</sub>", "phi": "&phi;"}[varname]
        saved.append((name, f"{MET_LBL[short]} vs {OBJ_LBL[short]} {var_html}", "Full-detector vecsum vs MET"))
        return c, g, rl, frame, t

    # ── CaloMET reconstruction check ────────────────────────────────────────────
    def plot_calomet_check(component):
        name = f"calomet_check_{component}"
        c = ROOT.TCanvas(name, name, 800, 650)
        c.SetLeftMargin(0.14); c.SetBottomMargin(0.13)
        lo, hi = -200, 200
        clbl = {"px": "p_{x}", "py": "p_{y}"}[component]
        frame = c.DrawFrame(lo, lo, hi, hi,
                            f";Stored CaloMET {clbl} [GeV];Reconstructed CaloMET {clbl} [GeV]")
        frame.GetXaxis().SetTitleSize(0.046); frame.GetYaxis().SetTitleSize(0.046)
        frame.GetXaxis().SetLabelSize(0.042); frame.GetYaxis().SetLabelSize(0.042)
        rl = diag_line(lo, hi); rl.Draw()
        stored = vs_data[f"vs_met_tower_{component}"]
        graphs, leg_entries = [], []
        for v, lbl, col in CALOMET_CHECK:
            reco = vs_data[f"vs_reco_calomet_{component}_{v}"]
            g = tgraph(stored, reco, col)
            g.Draw("P SAME"); graphs.append(g); leg_entries.append((g, lbl, "p"))
        leg = legend(leg_entries, x1=0.15, y1=0.68, x2=0.60, y2=0.90)
        leg.Draw()
        t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
        t.DrawLatex(0.15, 0.93, f"CaloMET {clbl}: stored vs reconstructed")
        c.Update(); save(c, name)
        c_html = {"px": "p<sub>x</sub>", "py": "p<sub>y</sub>"}[component]
        saved.append((name, f"CaloMET check {c_html}", "CaloMET reconstruction check"))
        return c, graphs, rl, frame, leg, t

    def plot_calomet_residual(component):
        name = f"calomet_residual_{component}"
        c = ROOT.TCanvas(name, name, 800, 600)
        c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
        clbl = {"px": "p_{x}", "py": "p_{y}"}[component]
        hs, leg_entries = [], []
        for v, lbl, col in CALOMET_CHECK:
            h = get_h(H2, f"calores|{v}|{component}", f"hc_calores_{v}_{component}", col)
            rms = float(H2[f"caloresstd|{v}|{component}"].GetValue())
            hs.append(h); leg_entries.append((h, f"{lbl}  (RMS={rms:.1f})", "l"))
        ymax = max(h.GetMaximum() for h in hs) * 1.45
        for i, h in enumerate(hs):
            h.SetMaximum(ymax); _ax(h)
            h.GetXaxis().SetTitleSize(0.046); h.GetYaxis().SetTitleSize(0.046)
            h.GetXaxis().SetLabelSize(0.042); h.GetYaxis().SetLabelSize(0.042)
            h.Draw("HIST" if i == 0 else "HIST SAME")
        ln = ROOT.TLine(0, 0, 0, ymax); ln.SetLineStyle(3); ln.Draw()
        leg = legend(leg_entries, x1=0.15, y1=0.65, x2=0.88, y2=0.90)
        leg.Draw()
        t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.042)
        t.DrawLatex(0.15, 0.93, f"CaloMET {clbl} residual vs stored")
        c.Update(); save(c, name)
        c_html = {"px": "p<sub>x</sub>", "py": "p<sub>y</sub>"}[component]
        saved.append((name, f"CaloMET residual {c_html}", "CaloMET reconstruction check"))
        return c, hs, ln, leg, t

    # ── PF category vector-sum distributions ────────────────────────────────────
    _PFCAT_GEO_COL    = ROOT.kViolet + 1
    _PFCAT_GEOETA_COL = ROOT.kTeal   + 2

    def plot_pfcat(varname):
        n, lo, hi, xtitle = {
            "pt":  (50,    0, 500, "#Sigma p_{T} [GeV]"),
            "phi": (36, -3.15, 3.15, "Vec-sum #phi [rad]"),
        }[varname]
        name = f"pfcat_{varname}"
        c = ROOT.TCanvas(name, name, 800, 600)
        c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
        if varname == "pt":
            c.SetLogy()
        hs = {}
        for i, (cat, lbl, _) in enumerate(PF_CATS):
            hs[cat] = get_h(H2, f"pfcat|{varname}|{cat}", f"hc_pfcat_{cat}_{varname}", PF_CAT_COLS[i])
        h_ct        = get_h(H2, f"pfcat|{varname}|ct_hf",     f"hc_ct_hf_{varname}",     ROOT.kBlue,        linestyle=2)
        h_hf_geo    = get_h(H2, f"pfcat|{varname}|hf_geo",    f"hc_hf_geo_{varname}",    _PFCAT_GEO_COL,    linestyle=1)
        h_hf_geoeta = get_h(H2, f"pfcat|{varname}|hf_geoeta", f"hc_hf_geoeta_{varname}", _PFCAT_GEOETA_COL, linestyle=1)
        hs["ct_hf"]     = h_ct
        hs["hf_geo"]    = h_hf_geo
        hs["hf_geoeta"] = h_hf_geoeta
        ymin = 0.5 if varname == "pt" else 0
        ymax = max(h.GetMaximum() for h in hs.values()) * (50 if varname == "pt" else 1.35)
        first = True
        for cat, _, _ in PF_CATS:
            h = hs[cat]; h.SetMaximum(ymax); h.SetMinimum(ymin); _ax(h)
            h.Draw("HIST" if first else "HIST SAME"); first = False
        for h in (h_ct, h_hf_geo, h_hf_geoeta):
            h.SetMaximum(ymax); h.SetMinimum(ymin); _ax(h); h.Draw("HIST SAME")
        leg_entries = [(hs[cat], lbl, "l") for cat, lbl, _ in PF_CATS]
        leg_entries.append((h_ct,        "CaloTower (|#eta|>3)", "l"))
        leg_entries.append((h_hf_geo,    "HF geo ctr (#phi)",    "l"))
        leg_entries.append((h_hf_geoeta, "HF full geo ctr",      "l"))
        leg = legend(leg_entries, x1=0.55, y1=0.40, x2=0.92, y2=0.90)
        leg.Draw()
        t = ROOT.TLatex(); t.SetNDC(); t.SetTextSize(0.045)
        vlbl = {"pt": "p_{T}", "phi": "#phi"}[varname]
        t.DrawLatex(0.15, 0.93, f"PF vec-sum {vlbl} by category (full detector)")
        c.Update(); save(c, name)
        var_html = {"pt": "p<sub>T</sub>", "phi": "&phi;"}[varname]
        saved.append((name, f"Vec-sum {var_html}", "PF category vector sum"))
        return c, hs, h_ct, h_hf_geo, h_hf_geoeta, leg, t

    # produce per-object distributions
    alive.append(plot_obj_dist("pt",  "p_{T} [GeV]", 50,   0,   10,  logy=True, overflow=True))
    alive.append(plot_obj_dist("eta", "#eta",         60,  -6,   6))
    alive.append(plot_obj_dist("phi", "#phi [rad]",   36, -3.15, 3.15))
    alive.append(plot_obj_dist("eta", "#eta",         60,  -6,   6,   weight_var="pt"))
    alive.append(plot_obj_dist("phi", "#phi [rad]",   36, -3.15, 3.15, weight_var="pt"))
    alive.append(plot_obj_dist("eta", "#eta",         60,  -6,   6,   weight_var="E"))
    alive.append(plot_obj_dist("phi", "#phi [rad]",   36, -3.15, 3.15, weight_var="E"))
    alive.append(plot_hf_sumE())
    for side in ["plus", "minus"]:
        alive.append(plot_hf_sumE_scatter(side))

    for varname, xtitle, n, lo, hi in _VS1D_VARS:
        alive.append(plot_vs_1d(varname, xtitle, n, lo, hi))

    for short, _, _ in COLLS:
        for var in ["pt", "px", "py"]:
            alive.append(plot_vs_scatter_met(short, var))

    for comp in ["px", "py"]:
        alive.append(plot_calomet_check(comp))
        alive.append(plot_calomet_residual(comp))

    for var in ["pt", "phi"]:
        alive.append(plot_pfcat(var))

else:
    print("  (skipping full-detector plots — collections not in this file)")

# ══════════════════════════════════════════════════════════════════════════════
# HTML output
# ══════════════════════════════════════════════════════════════════════════════
sections = {}
for name, title, sec in saved:
    sections.setdefault(sec, []).append((name, title))

html = [
    "<!DOCTYPE html><html><head><meta charset='utf-8'>",
    "<title>HF plots</title>",
    "<style>",
    "  body{font-family:sans-serif;background:#fff;color:#222;margin:20px}",
    "  h1{color:#111} h2{color:#444;border-bottom:1px solid #ccc;padding-bottom:4px;margin-top:32px}",
    "  .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;max-width:1800px}",
    "  .card{background:#f5f5f5;border-radius:8px;padding:10px}",
    "  .card p{margin:4px 0 8px;font-size:0.88em;color:#555}",
    "  .card img{width:100%;border-radius:4px}",
    "  .card a{font-size:0.78em;color:#06c}",
    "</style></head><body>",
    f"<h1>HF plots &mdash; {os.path.basename(infile)}</h1>",
]
for sec, items in sections.items():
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

with open(f"{HTML_DIR}/hf.html", "w") as f:
    f.write("\n".join(html))
print(f"  {HTML_DIR}/hf.html")
