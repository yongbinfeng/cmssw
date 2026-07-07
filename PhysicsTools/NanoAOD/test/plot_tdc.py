"""
HF TDC comparison: long fibre (depth=1) vs short fibre (depth=2).
Usage: python3 plot_tdc.py [input.root]

NanoAOD branches (HFRecHit_*) produced by HFRecHitTableProducer
----------------------------------------------------------------
  ieta, iphi, depth   Detector address.  depth=1 = long fibre (165 cm, EM+had);
                       depth=2 = short fibre (starts at 22 cm, misses EM core).
  energy [GeV]        Calibrated RecHit energy from upstream reco.
  time   [ns]         RecHit time from upstream reco (-100 if no valid TDC in SOI).
  flags               RecHit quality bitmask.
  presamples          QIE10 SOI index (= 1 for Flavor 2 → SOI is TS1); -1 if no digi.

  tdc0 … tdc7         Leading-edge TDC code per time-sample (TS).
                       QIE10 Flavor 2 stores 3 TS (0-2); TS3-7 are filled with -1.
                       Code meanings:
                         0–49   valid timing; time within TS = code × 0.5 ns
                         50–62  DLL / special error codes (rare)
                         63     no rising edge (pulse below comparator threshold)
                         -1     TS not read out (no digi)
                       SOI = TS1 (presamples=1).  TS0 = previous BX; TS2 = next BX.

  tdc_time [ns]       Best-estimate pulse arrival time relative to the SOI window.
                       Formula: (ts − presamples) × 25 + tdc_code × 0.5
                       Search order: SOI first, then ±1, ±2 neighbours.
                       −999 if no valid TDC found in any neighbour.

  tetdc0 … tetdc2     Trailing-edge TDC code per TS (3 TS only, Flavor 2).
                         0–29   nominally valid; time = code × (25/30) ns
                         30     special
                         31     no falling edge detected
                         -1     no digi
                       NOTE: In QIE10 Flavor 2 te_tdc cycles with the capid counter
                       and does NOT encode real trailing-edge timing.  All "valid"
                       (0–29) entries are the same code (=16) for a given capid phase,
                       giving 13.33 ns with zero spread — not a physics measurement.

  tot [ns]            Time over threshold at SOI: tetdc1×(25/30) − tdc1×0.5.
                       −999 if either TDC is invalid.  Non-physical in Flavor 2 (see
                       tetdc note above); included for completeness / future use.

Plots produced
----------------------------------------------------------------
  Section 1  Full LE-TDC spectrum 0-63 (log):    TS0, TS1, TS2
  Section 2  Valid LE-TDC timing [6,14] ns (lin): TS0, TS1, TS2
  Section 3  tdc_time (lin):                       depth-1 vs depth-2
  Section 4  Energy vs SOI time:                   2D COLZ + TProfile (time-walk)
  Section 5  TE-TDC and ToT:                       confirms te_tdc non-functional in Flavor 2
"""
import ROOT
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("infile", nargs="?", default="step0.root")
args = parser.parse_args()

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)
os.makedirs("plots", exist_ok=True)
os.makedirs("html",  exist_ok=True)

infile = args.infile
print(f"Input: {infile}")

COL = {1: ROOT.kBlue, 2: ROOT.kRed}
LBL = {1: "Depth 1  (long fibre)",  2: "Depth 2  (short fibre)"}
TS_LBL = {
    0: "TS0  (BX#minus1, early)",
    1: "TS1  (SOI, in-time)",
    2: "TS2  (BX+1, late)",
}

saved = []   # (filename, title, section)
alive = []   # keep ROOT objects alive until script ends


# ── shared helpers ─────────────────────────────────────────────────────────────
def setup_axes(h):
    for ax in (h.GetXaxis(), h.GetYaxis()):
        ax.SetTitleSize(0.05)
        ax.SetLabelSize(0.043)


def save_canvas(c, name, title, section):
    c.SaveAs(f"plots/{name}.png")
    c.SaveAs(f"plots/{name}.pdf")
    print(f"  plots/{name}.png")
    saved.append((name, title, section))


def draw_overlay(name, hptr_l, hptr_s, xtitle, title, section,
                 logy=False, leg_x1=0.38, leg_y1=0.72, show_means=False):
    """Overlay depth-1 and depth-2 histograms, normalised to unit area."""
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    if logy:
        c.SetLogy()

    hl = hptr_l.GetValue().Clone(f"{name}_l")
    hs = hptr_s.GetValue().Clone(f"{name}_s")

    for h, d in [(hl, 1), (hs, 2)]:
        h.SetLineColor(COL[d])
        h.SetLineWidth(2)
        setup_axes(h)

    ml = hl.GetMean(); sl = hl.GetRMS()
    ms = hs.GetMean(); ss = hs.GetRMS()
    # Total counts including overflow/underflow (for legend N and normalisation)
    nl = hl.Integral(0, hl.GetNbinsX() + 1)
    ns = hs.Integral(0, hs.GetNbinsX() + 1)
    # Fold overflow into last bin and underflow into first bin
    for h in (hl, hs):
        nb = h.GetNbinsX()
        h.SetBinContent(nb, h.GetBinContent(nb) + h.GetBinContent(nb + 1))
        h.SetBinContent(1,  h.GetBinContent(1)  + h.GetBinContent(0))
    if nl > 0: hl.Scale(1.0 / nl)
    if ns > 0: hs.Scale(1.0 / ns)

    hl.GetXaxis().SetTitle(xtitle)
    hl.SetYTitle("Fraction of hits / bin")
    ymax = max(hl.GetMaximum(), hs.GetMaximum()) * (6.0 if logy else 1.40)
    hl.SetMaximum(ymax)
    hl.SetMinimum(3e-5 if logy else 0)

    hl.Draw("HIST")
    hs.Draw("HIST SAME")

    extras = []
    if show_means:
        # vertical lines at means
        ylo = hl.GetMinimum()
        for m, col in [(ml, COL[1]), (ms, COL[2])]:
            ln = ROOT.TLine(m, ylo, m, ymax * 0.85)
            ln.SetLineColor(col); ln.SetLineStyle(2); ln.SetLineWidth(2)
            ln.Draw(); extras.append(ln)

    leg = ROOT.TLegend(leg_x1, leg_y1, leg_x1 + 0.57, leg_y1 + 0.18)
    leg.SetBorderSize(0); leg.SetFillStyle(0); leg.SetTextSize(0.038)
    leg.AddEntry(hl, f"{LBL[1]}  #bar{{x}}={ml:.2f}  #sigma={sl:.2f}  (N={int(nl):,d})", "l")
    leg.AddEntry(hs, f"{LBL[2]}  #bar{{x}}={ms:.2f}  #sigma={ss:.2f}  (N={int(ns):,d})", "l")
    leg.Draw()

    lat = ROOT.TLatex(); lat.SetNDC(); lat.SetTextSize(0.044)
    lat.DrawLatex(0.15, 0.93, title)

    # print mean difference to stdout for quick inspection
    print(f"  {name}: mean_long={ml:.3f} rms={sl:.3f}  |  mean_short={ms:.3f} rms={ss:.3f}"
          f"  |  Δmean={ms-ml:+.4f}  Δrms={ss-sl:+.4f}")

    c.Update()
    save_canvas(c, name, title, section)
    return c, hl, hs, leg, lat, extras


# ── Book histograms via RDataFrame ────────────────────────────────────────────
df = ROOT.RDataFrame("Events", infile)

# Per-TS leading-edge TDC filtered by depth.
# Full (0-63): excludes tdc=-1 (TS not read out).
# Valid ns zoomed to codes [5,35]: multiply by 0.5 to convert to ns.
for ts in [0, 1, 2]:
    for d, dn in [(1, "long"), (2, "short")]:
        df = df.Define(
            f"tdc{ts}_{dn}_all",
            f"HFRecHit_tdc{ts}[HFRecHit_depth == {d} && HFRecHit_tdc{ts} >= 0]",
        )
        df = df.Define(
            f"tdc{ts}_{dn}_valid_ns",
            f"HFRecHit_tdc{ts}[HFRecHit_depth == {d} "
            f"&& HFRecHit_tdc{ts} >= 0 && HFRecHit_tdc{ts} <= 49] * 0.5f",
        )

# Trailing-edge TDC (SOI = TS1): valid codes 0-29, time = code * 25/30 ns
# 31 = no falling edge, -1 = no digi
for d, dn in [(1, "long"), (2, "short")]:
    df = df.Define(
        f"tetdc1_{dn}_all",
        f"HFRecHit_tetdc1[HFRecHit_depth == {d} && HFRecHit_tetdc1 >= 0]",
    )
    df = df.Define(
        f"tetdc1_{dn}_valid_ns",
        f"HFRecHit_tetdc1[HFRecHit_depth == {d} "
        f"&& HFRecHit_tetdc1 >= 0 && HFRecHit_tetdc1 <= 29] * float(25.0/30.0)",
    )
    # ToT = te - le at SOI, valid hits only, paired with energy
    df = df.Define(
        f"tot_{dn}",
        f"HFRecHit_tot[HFRecHit_depth == {d} && HFRecHit_tot > -990.f]",
    )
    df = df.Define(
        f"rh_energy_{dn}_tot",
        f"HFRecHit_energy[HFRecHit_depth == {d} && HFRecHit_tot > -990.f]",
    )

# tdc_time: best timing estimate (SOI-first search), valid hits only
df = df.Define("tdc_time_long",
    "HFRecHit_tdc_time[HFRecHit_depth == 1 && HFRecHit_tdc_time > -990.f]")
df = df.Define("tdc_time_short",
    "HFRecHit_tdc_time[HFRecHit_depth == 2 && HFRecHit_tdc_time > -990.f]")

hptrs = {}
for ts in [0, 1, 2]:
    for dn in ["long", "short"]:
        # Full spectrum 0-63 (64 bins, one per code)
        hptrs[f"full_{ts}_{dn}"] = df.Histo1D(
            (f"h_full_{ts}_{dn}", "", 64, 0, 64),
            f"tdc{ts}_{dn}_all",
        )
        # Valid codes zoomed to [6,14] ns, 0.5 ns bins (= 1 TDC code per bin)
        hptrs[f"valid_{ts}_{dn}"] = df.Histo1D(
            (f"h_valid_{ts}_{dn}", "", 16, 6.0, 14.0),
            f"tdc{ts}_{dn}_valid_ns",
        )

hptrs["tdc_time_long"]  = df.Histo1D(("h_tdctime_long",  "", 80, -30, 55), "tdc_time_long")
hptrs["tdc_time_short"] = df.Histo1D(("h_tdctime_short", "", 80, -30, 55), "tdc_time_short")

# TE-TDC SOI histograms
for dn in ["long", "short"]:
    # Full TE spectrum 0-31 (32 bins)
    hptrs[f"te_full_{dn}"] = df.Histo1D(
        (f"h_te_full_{dn}", "", 32, 0, 32), f"tetdc1_{dn}_all")
    # Valid TE codes 0-29 as time [ns], full range [0,25] ns; 30 bins = 1 code/bin
    hptrs[f"te_valid_{dn}"] = df.Histo1D(
        (f"h_te_valid_{dn}", "", 30, 0.0, 25.0), f"tetdc1_{dn}_valid_ns")
    # ToT distribution
    hptrs[f"tot_{dn}"] = df.Histo1D(
        (f"h_tot_{dn}", "", 50, -5, 20), f"tot_{dn}")
    # ToT vs energy profile
    hptrs[f"prof_tot_{dn}"] = df.Profile1D(
        (f"prof_tot_{dn}", "", 20, 5, 100), f"rh_energy_{dn}_tot", f"tot_{dn}")

# LE vs TE 2D: all hits that have a digi for both (codes 0-63 for LE, 0-31 for TE)
for d, dn in [(1, "long"), (2, "short")]:
    df = df.Define(f"le_for_te_{dn}",
        f"HFRecHit_tdc1[HFRecHit_depth == {d} && HFRecHit_tdc1 >= 0 && HFRecHit_tetdc1 >= 0]")
    df = df.Define(f"te_for_le_{dn}",
        f"HFRecHit_tetdc1[HFRecHit_depth == {d} && HFRecHit_tdc1 >= 0 && HFRecHit_tetdc1 >= 0]")

# Energy vs SOI TDC time: pairs energy with tdc1 for hits where tdc1 is valid.
# Used for 2D (energy, time) histograms and profile (mean time vs energy).
for d, dn in [(1, "long"), (2, "short")]:
    df = df.Define(
        f"rh_energy_{dn}_v1",
        f"HFRecHit_energy[HFRecHit_depth == {d} "
        f"&& HFRecHit_tdc1 >= 0 && HFRecHit_tdc1 <= 49 && HFRecHit_energy >= 10.f]",
    )
    df = df.Define(
        f"rh_tdc1ns_{dn}",
        f"HFRecHit_tdc1[HFRecHit_depth == {d} "
        f"&& HFRecHit_tdc1 >= 0 && HFRecHit_tdc1 <= 49 && HFRecHit_energy >= 10.f] * 0.5f",
    )

for dn in ["long", "short"]:
    # 2D: LE code (x) vs TE code (y), all hits with both digis
    hptrs[f"le_vs_te_{dn}"] = df.Histo2D(
        (f"h_le_vs_te_{dn}", "", 64, 0, 64, 32, 0, 32),
        f"le_for_te_{dn}", f"te_for_le_{dn}")

# Log-spaced bin edges 5-500 GeV: fine bins at low E where stats are high,
# coarse bins at high E where they are sparse.
import array as _array
_E_EDGES = _array.array('d', [10, 14, 20, 28, 40, 55, 75, 100,
                               140, 200, 280, 400, 500])
_NE = len(_E_EDGES) - 1  # 14 bins

for dn in ["long", "short"]:
    # 2D: energy [GeV] vs SOI arrival time [ns], variable x bins
    hptrs[f"h2d_{dn}"] = df.Histo2D(
        ROOT.RDF.TH2DModel(f"h2d_{dn}", "", _NE, _E_EDGES, 16, 6.0, 14.0),
        f"rh_energy_{dn}_v1", f"rh_tdc1ns_{dn}",
    )
    # Profile: mean SOI time vs energy, variable x bins
    hptrs[f"prof_{dn}"] = df.Profile1D(
        ROOT.RDF.TProfile1DModel(f"prof_{dn}", "", _NE, _E_EDGES),
        f"rh_energy_{dn}_v1", f"rh_tdc1ns_{dn}",
    )

# ieta and iphi paired with valid SOI TDC (same filter as rh_tdc1ns)
for d, dn in [(1, "long"), (2, "short")]:
    _filt = (f"HFRecHit_depth == {d} && HFRecHit_tdc1 >= 0 "
             f"&& HFRecHit_tdc1 <= 49 && HFRecHit_energy >= 10.f")
    df = df.Define(f"rh_ieta_{dn}_v1", f"HFRecHit_ieta[{_filt}]")
    df = df.Define(f"rh_iphi_{dn}_v1", f"HFRecHit_iphi[{_filt}]")

for dn in ["long", "short"]:
    hptrs[f"prof_ieta_{dn}"] = df.Profile1D(
        ROOT.RDF.TProfile1DModel(f"prof_ieta_{dn}", "", 84, -42, 42),
        f"rh_ieta_{dn}_v1", f"rh_tdc1ns_{dn}")
    hptrs[f"prof_iphi_{dn}"] = df.Profile1D(
        ROOT.RDF.TProfile1DModel(f"prof_iphi_{dn}", "", 72, 0, 72),
        f"rh_iphi_{dn}_v1", f"rh_tdc1ns_{dn}")

# Run all histogram fills in one pass
ROOT.RDF.RunGraphs(list(hptrs.values()))


# ── Section 1: Full TDC code spectrum  0-63  (log scale) ─────────────────────
# The spike at bin 63 = "no rising edge" (pulse below comparator threshold).
# Codes 50-62 are DLL/special errors (rare). Codes 0-49 are valid timing.
for ts in [0, 1, 2]:
    alive.append(draw_overlay(
        f"tdc_full_ts{ts}",
        hptrs[f"full_{ts}_long"],
        hptrs[f"full_{ts}_short"],
        "QIE10 LE-TDC code  (63 = no rising edge)",
        f"Full TDC spectrum  #minus  {TS_LBL[ts]}",
        "Full TDC spectrum (0-63, log scale)",
        logy=True,
    ))

# ── Section 2: Valid TDC codes  0-49  (linear, shape comparison) ─────────────
# t = code × 0.5 ns measured from the start of the 25 ns TS window.
# Shapes reveal the arrival-time spread within each BX.
for ts in [0, 1, 2]:
    alive.append(draw_overlay(
        f"tdc_valid_ts{ts}",
        hptrs[f"valid_{ts}_long"],
        hptrs[f"valid_{ts}_short"],
        "Arrival time within TS [ns]",
        f"Valid TDC timing  #minus  {TS_LBL[ts]}",
        "Valid TDC codes (0-49)",
        show_means=True,
    ))

# ── Section 3: tdc_time  (best-timing estimate, all valid TSs) ────────────────
# tdc_time = (ts - SOI) × 25 + code × 0.5 ns.
# In-time window: 0-25 ns.  Early: <0 ns (TS0 fired).  Late: >25 ns (TS2 fired).
alive.append(draw_overlay(
    "tdc_time_depth",
    hptrs["tdc_time_long"],
    hptrs["tdc_time_short"],
    "tdc_time [ns]  ((ts#minusSOI)#times25 + code#times0.5)",
    "Best-TDC timing: long vs short fibre  (#minus999 excluded)",
    "TDC timing",
    leg_x1=0.14,
    show_means=True,
))


# ── Section 4: Energy vs SOI TDC time ────────────────────────────────────────

def draw_2d(name, hptr, title, section,
            xtitle="RecHit energy [GeV]", ytitle="SOI arrival time [ns]",
            logz=False, logx=False):
    h = hptr.GetValue().Clone(name)
    c = ROOT.TCanvas(name, name, 850, 650)
    c.SetLeftMargin(0.12); c.SetBottomMargin(0.13); c.SetRightMargin(0.15)
    if logz: c.SetLogz()
    if logx: c.SetLogx()
    h.GetXaxis().SetTitle(xtitle)
    h.GetYaxis().SetTitle(ytitle)
    h.GetZaxis().SetTitle("Hits")
    for ax in (h.GetXaxis(), h.GetYaxis(), h.GetZaxis()):
        ax.SetTitleSize(0.048); ax.SetLabelSize(0.042)
    h.Draw("COLZ")
    lat = ROOT.TLatex(); lat.SetNDC(); lat.SetTextSize(0.044)
    lat.DrawLatex(0.13, 0.93, title)
    c.Update()
    save_canvas(c, name, title, section)
    return c, h, lat

def draw_profile_overlay(name, hptr_l, hptr_s, title, section,
                         xtitle="RecHit energy [GeV]", ytitle="Mean [ns]",
                         logx=False, ymin=None, ymax=None, erroropt=""):
    pl = hptr_l.GetValue().Clone(f"{name}_l")
    ps = hptr_s.GetValue().Clone(f"{name}_s")
    for p, d in [(pl, 1), (ps, 2)]:
        if erroropt: p.SetErrorOption(erroropt)
        p.SetLineColor(COL[d]); p.SetMarkerColor(COL[d])
        p.SetMarkerStyle(20); p.SetMarkerSize(0.8); p.SetLineWidth(2)
        for ax in (p.GetXaxis(), p.GetYaxis()):
            ax.SetTitleSize(0.05); ax.SetLabelSize(0.043)
    c = ROOT.TCanvas(name, name, 800, 600)
    c.SetLeftMargin(0.13); c.SetBottomMargin(0.13)
    if logx: c.SetLogx()
    ylo = min(pl.GetMinimum(), ps.GetMinimum())
    yhi = max(pl.GetMaximum(), ps.GetMaximum())
    margin = (yhi - ylo) * 0.3
    pl.GetXaxis().SetTitle(xtitle)
    pl.GetYaxis().SetTitle(ytitle)
    _ymin = ymin if ymin is not None else ylo - margin
    _ymax = ymax if ymax is not None else yhi + margin
    pl.SetMaximum(_ymax); pl.SetMinimum(_ymin)
    pl.Draw("E1"); ps.Draw("E1 SAME")
    leg = ROOT.TLegend(0.45, 0.72, 0.90, 0.88)
    leg.SetBorderSize(0); leg.SetFillStyle(0); leg.SetTextSize(0.040)
    leg.AddEntry(pl, LBL[1], "lp")
    leg.AddEntry(ps, LBL[2], "lp")
    leg.Draw()
    lat = ROOT.TLatex(); lat.SetNDC(); lat.SetTextSize(0.044)
    lat.DrawLatex(0.15, 0.93, title)
    c.Update()
    save_canvas(c, name, title, section)
    return c, pl, ps, leg, lat

for dn, d in [("long", 1), ("short", 2)]:
    alive.append(draw_2d(
        f"energy_vs_time_{dn}",
        hptrs[f"h2d_{dn}"],
        f"Energy vs SOI time  #minus  {LBL[d]}",
        "Energy vs TDC time (2D)",
        logx=True,
    ))

alive.append(draw_profile_overlay(
    "profile_time_vs_energy",
    hptrs["prof_long"],
    hptrs["prof_short"],
    "Mean SOI TDC time vs energy  (time-walk)",
    "Energy vs TDC time (2D)",
    xtitle="RecHit energy [GeV]",
    ytitle="Mean SOI arrival time [ns]",
    logx=True,
    ymin=7,
    ymax=12,
    erroropt="S",
))


# ── Section 6: Basic kinematics ──────────────────────────────────────────────
import math
PI = math.pi

for d, dn in [(1, "long"), (2, "short")]:
    df = df.Define(f"rh_energy_{dn}",
        f"HFRecHit_energy[HFRecHit_depth == {d}]")
    df = df.Define(f"rh_pt_{dn}",
        f"HFRecHit_energy[HFRecHit_depth == {d}] / cosh(HFRecHit_eta[HFRecHit_depth == {d}])")
    df = df.Define(f"rh_eta_{dn}",
        f"HFRecHit_eta[HFRecHit_depth == {d}]")
    df = df.Define(f"rh_phi_{dn}",
        f"HFRecHit_phi[HFRecHit_depth == {d}]")
    df = df.Define(f"rh_eta_all_{dn}",   # for E-weighted 2D
        f"HFRecHit_eta[HFRecHit_depth == {d}]")
    df = df.Define(f"rh_phi_all_{dn}",
        f"HFRecHit_phi[HFRecHit_depth == {d}]")
    df = df.Define(f"rh_energy_w_{dn}",
        f"HFRecHit_energy[HFRecHit_depth == {d}]")

for dn in ["long", "short"]:
    hptrs[f"kin_E_{dn}"]   = df.Histo1D((f"h_E_{dn}",   "", 100,  0, 300),  f"rh_energy_{dn}")
    hptrs[f"kin_pt_{dn}"]  = df.Histo1D((f"h_pt_{dn}",  "", 100,  0,  50),  f"rh_pt_{dn}")
    hptrs[f"kin_eta_{dn}"] = df.Histo1D((f"h_eta_{dn}", "",  60, -6,   6),  f"rh_eta_{dn}")
    hptrs[f"kin_phi_{dn}"] = df.Histo1D((f"h_phi_{dn}", "",  72, -PI, PI),  f"rh_phi_{dn}")
    hptrs[f"kin_etaphi_{dn}"] = df.Histo2D(
        (f"h_etaphi_{dn}", "", 52, -5.5, 5.5, 72, -PI, PI),
        f"rh_eta_all_{dn}", f"rh_phi_all_{dn}", f"rh_energy_w_{dn}")

alive.append(draw_profile_overlay(
    "profile_time_vs_ieta",
    hptrs["prof_ieta_long"], hptrs["prof_ieta_short"],
    "Mean SOI TDC time vs i#eta",
    "Energy vs TDC time (2D)",
    xtitle="i#eta",
    ytitle="Mean SOI arrival time [ns]",
    erroropt="S", ymin=7, ymax=12,
))
alive.append(draw_profile_overlay(
    "profile_time_vs_iphi",
    hptrs["prof_iphi_long"], hptrs["prof_iphi_short"],
    "Mean SOI TDC time vs i#phi",
    "Energy vs TDC time (2D)",
    xtitle="i#phi",
    ytitle="Mean SOI arrival time [ns]",
    erroropt="S", ymin=7, ymax=12,
))

# ── Section 5: Trailing-edge TDC and Time over Threshold ─────────────────────
alive.append(draw_overlay(
    "te_full_ts1",
    hptrs["te_full_long"], hptrs["te_full_short"],
    "QIE10 TE-TDC code  (31 = no falling edge)",
    "TE-TDC full spectrum  #minus  TS1 (SOI)",
    "Trailing-edge TDC",
    logy=True,
))

alive.append(draw_overlay(
    "te_valid_ts1",
    hptrs["te_valid_long"], hptrs["te_valid_short"],
    "TE falling-edge time within TS [ns]",
    "Valid TE-TDC timing (codes 0#minus29)  #minus  TS1 (SOI)",
    "Trailing-edge TDC",
    show_means=True,
))

for dn, d in [("long", 1), ("short", 2)]:
    alive.append(draw_2d(
        f"le_vs_te_{dn}",
        hptrs[f"le_vs_te_{dn}"],
        f"LE-TDC vs TE-TDC codes  #minus  {LBL[d]}",
        "Trailing-edge TDC",
        xtitle="LE-TDC code (SOI)  [0#minus49 valid, 63=no rise]",
        ytitle="TE-TDC code (SOI)  [0#minus29 valid, 31=no fall]",
        logz=True,
    ))

alive.append(draw_overlay(
    "tot_depth",
    hptrs["tot_long"], hptrs["tot_short"],
    "Time over threshold [ns]  (te_{SOI}#times25/30 #minus le_{SOI}#times0.5)",
    "Time over threshold at SOI",
    "Trailing-edge TDC",
    show_means=True,
    leg_x1=0.14,
))

alive.append(draw_profile_overlay(
    "profile_tot_vs_energy",
    hptrs["prof_tot_long"], hptrs["prof_tot_short"],
    "Mean ToT vs energy  (time-walk proxy)",
    "Trailing-edge TDC",
    ytitle="Mean time over threshold [ns]",
))


# ── Section 6: Basic kinematics ──────────────────────────────────────────────
alive.append(draw_overlay(
    "kin_energy",
    hptrs["kin_E_long"], hptrs["kin_E_short"],
    "RecHit energy [GeV]",
    "RecHit energy",
    "Kinematics",
    logy=True, leg_x1=0.45,
))
alive.append(draw_overlay(
    "kin_pt",
    hptrs["kin_pt_long"], hptrs["kin_pt_short"],
    "RecHit p_{T} [GeV]",
    "RecHit p_{T}",
    "Kinematics",
    logy=True, leg_x1=0.45,
))
alive.append(draw_overlay(
    "kin_eta",
    hptrs["kin_eta_long"], hptrs["kin_eta_short"],
    "#eta",
    "RecHit #eta",
    "Kinematics",
    leg_x1=0.14,
))
alive.append(draw_overlay(
    "kin_phi",
    hptrs["kin_phi_long"], hptrs["kin_phi_short"],
    "#phi [rad]",
    "RecHit #phi",
    "Kinematics",
    leg_x1=0.14,
))
for dn, d in [("long", 1), ("short", 2)]:
    alive.append(draw_2d(
        f"kin_etaphi_{dn}",
        hptrs[f"kin_etaphi_{dn}"],
        f"#eta vs #phi (energy-weighted)  #minus  {LBL[d]}",
        "Kinematics",
        xtitle="#eta", ytitle="#phi [rad]",
    ))

# ── HTML index ────────────────────────────────────────────────────────────────
sections = {}
for name, title, sec in saved:
    sections.setdefault(sec, []).append((name, title))

html = [
    "<!DOCTYPE html><html><head><meta charset='utf-8'>",
    "<title>HF TDC: long vs short fibre</title>",
    "<style>",
    "  body{font-family:sans-serif;background:#fff;color:#222;margin:20px}",
    "  h1{color:#111}",
    "  h2{color:#444;border-bottom:1px solid #ccc;padding-bottom:4px;margin-top:32px}",
    "  .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;max-width:1400px}",
    "  .card{background:#f5f5f5;border-radius:8px;padding:10px}",
    "  .card p{margin:4px 0 8px;font-size:0.88em;color:#555}",
    "  .card img{width:100%;border-radius:4px}",
    "  .card a{font-size:0.78em;color:#06c}",
    "</style></head><body>",
    f"<h1>HF TDC: long fibre vs short fibre &mdash; {os.path.basename(infile)}</h1>",
    "<p>Blue = depth 1 (long, hadronic).  Red = depth 2 (short, EM).  "
    "All histograms normalised to unit area.</p>",
]
for sec, items in sections.items():
    html.append(f"<h2>{sec}</h2><div class='grid'>")
    for name, title in items:
        html += [
            "  <div class='card'>",
            f"    <p>{title}</p>",
            f"    <img src='../plots/{name}.png' alt='{name}'>",
            f"    <a href='../plots/{name}.pdf'>PDF</a>",
            "  </div>",
        ]
    html.append("</div>")
html += ["</body></html>"]

with open("html/tdc_index.html", "w") as f:
    f.write("\n".join(html))
print("  html/tdc_index.html")
