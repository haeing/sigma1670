// Toy comparison of the Lambda / Sigma0 separation at p_K = 0.735 and 1.17 GeV/c (three-body phase space, no acceptance).
//  MM(pi- pi+) for K- p -> Lambda pi+ pi- and Sigma0 pi+ pi- : the missing system is the hyperon itself (gamma included for Sigma0)
//  MM2(Lambda) for K- p -> Lambda pi0 and Sigma0 pi0       : Lambda measured, the gamma of Sigma0 -> Lambda gamma is lost
// Charged tracks smeared by sigma_p/p s and angles a (3 %, 10 mrad and 5 %, 15 mrad), beam 0.2 %.
// Output mm-pipi-compare.{pdf,root,txt} (in this directory).
#include <cmath>
#include <cstdio>
#include <vector>
#include "TCanvas.h"
#include "TFile.h"
#include "TGenPhaseSpace.h"
#include "TH1D.h"
#include "TLegend.h"
#include "TLorentzVector.h"
#include "TRandom3.h"
#include "TROOT.h"
#include "TStyle.h"
void mm_pipi_compare(int nev = 200000)
{
  gROOT->SetBatch(true); gStyle->SetOptStat(0); gStyle->SetOptTitle(0);
  const double mK = 0.493677, mp = 0.938272, mpi = 0.13957, mpi0 = 0.134977, mL = 1.115683, mS = 1.192642;
  TRandom3 r(1);
  auto sm = [&](const TLorentzVector &v, double s, double a) {
    const double p = v.P() * (1 + r.Gaus(0, s)), th = v.Theta() + r.Gaus(0, a), ph = v.Phi() + r.Gaus(0, a) / std::max(0.05, std::sin(v.Theta()));
    TLorentzVector o; o.SetXYZM(p * std::sin(th) * std::cos(ph), p * std::sin(th) * std::sin(ph), p * std::cos(th), v.M()); return o;
  };
  const double pbs[2] = {0.735, 1.17}, res[2][2] = {{0.03, 0.010}, {0.05, 0.015}};
  TFile fo("mm-pipi-compare.root", "RECREATE");
  FILE *ft = fopen("mm-pipi-compare.txt", "w");
  fprintf(ft, "# p_K, s, a | pi mean p | MM(pi- pi+) rms Lambda, Sigma0 [MeV] | Sigma0 window 1.16-1.23: Sigma0 eff, Lambda leak\n");
  TCanvas c("c", "", 800, 680); c.SetCanvasSize(800, 680); c.SetMargin(0.13, 0.08, 0.12, 0.05);
  c.Print("mm-pipi-compare.pdf[");
  for (int ir = 0; ir < 2; ++ir) for (int ib = 0; ib < 2; ++ib) {
    const double pb = pbs[ib], s = res[ir][0], a = res[ir][1];
    const TLorentzVector bm0(0, 0, pb, std::sqrt(pb * pb + mK * mK)), tgt(0, 0, 0, mp), W = bm0 + tgt;
    TH1D *h[2]; double pmean = 0; long np = 0;
    for (int k = 0; k < 2; ++k) {
      h[k] = new TH1D(Form("mm_pipi_%s_p%.0f_s%.0f", k ? "S0" : "L", 1e3 * pb, 100 * s), ";MM(#pi^{-}#pi^{+}) [GeV/c^{2}];Fraction / 4 MeV", 150, 0.95, 1.55);
      TGenPhaseSpace g; double m[3] = {k ? mS : mL, mpi, mpi}; TLorentzVector Wc = W; g.SetDecay(Wc, 3, m);
      for (int i = 0; i < nev;) {
        const double w = g.Generate(); if (r.Uniform(g.GetWtMax()) > w) continue; ++i;
        pmean += g.GetDecay(1)->P(); ++np;
        TLorentzVector bm; bm.SetVectM(bm0.Vect() * (1 + r.Gaus(0, 0.002)), mK);
        h[k]->Fill((bm + tgt - sm(*g.GetDecay(1), s, a) - sm(*g.GetDecay(2), s, a)).M());
      }
      h[k]->Scale(1. / nev);
    }
    const int lo = h[0]->FindBin(1.1601), hi = h[0]->FindBin(1.2299);
    fprintf(ft, "%.3f %.2f %.3f | %.3f | %5.1f %5.1f | %.3f %.3f\n", pb, s, a, pmean / np, 1e3 * h[0]->GetRMS(), 1e3 * h[1]->GetRMS(), h[1]->Integral(lo, hi), h[0]->Integral(lo, hi));
    c.Clear(); c.SetGrid();
    h[0]->SetLineColor(kBlue + 1); h[1]->SetLineColor(kRed + 1); for (auto *x : h) x->SetLineWidth(2);
    h[0]->SetMinimum(0); h[0]->SetMaximum(1.35 * std::max(h[0]->GetMaximum(), h[1]->GetMaximum()));
    h[0]->Draw("hist"); h[1]->Draw("hist same");
    TLegend lg(0.15, 0.76, 0.75, 0.94); lg.SetBorderSize(0); lg.SetFillStyle(0); lg.SetTextSize(0.03);
    lg.SetHeader(Form("p_{K} = %.3f GeV/c, #sigma_{p}/p %.0f %%, %.0f mrad", pb, 100 * s, 1e3 * a));
    lg.AddEntry(h[0], Form("#Lambda#pi^{+}#pi^{-} (rms %.1f MeV, %.1f %% in #Sigma^{0} window)", 1e3 * h[0]->GetRMS(), 100 * h[0]->Integral(lo, hi)), "l");
    lg.AddEntry(h[1], Form("#Sigma^{0}#pi^{+}#pi^{-} (rms %.1f MeV, %.1f %% in #Sigma^{0} window)", 1e3 * h[1]->GetRMS(), 100 * h[1]->Integral(lo, hi)), "l");
    lg.Draw(); c.Print("mm-pipi-compare.pdf");
    fo.cd(); for (auto *x : h) x->Write();
  }
  // MM2(Lambda): Lambda pi0 vs Sigma0 pi0, Lambda smeared as its p pi- decay products would give (s on p and pi-)
  fprintf(ft, "# MM2(Lambda) for Lambda pi0 / Sigma0 pi0 (Lambda from smeared p pi-) | Lambda pi0 mean, rms | Sigma0 pi0 mean, rms [GeV2] | Sigma0 pi0 fraction within the Lambda pi0 mean +-2 rms\n");
  for (int ib = 0; ib < 2; ++ib) {
    const double pb = pbs[ib], s = 0.05, a = 0.015;
    const TLorentzVector bm0(0, 0, pb, std::sqrt(pb * pb + mK * mK)), tgt(0, 0, 0, mp), W = bm0 + tgt;
    TH1D *h[2];
    for (int k = 0; k < 2; ++k) {
      h[k] = new TH1D(Form("mm2_lam_%s_p%.0f", k ? "S0pi0" : "Lpi0", 1e3 * pb), ";MM^{2}(#Lambda) [GeV^{2}/c^{4}];Fraction / 0.004 GeV^{2}", 100, -0.1, 0.3);
      TGenPhaseSpace g; double m[2] = {k ? mS : mL, mpi0}; TLorentzVector Wc = W; g.SetDecay(Wc, 2, m);
      for (int i = 0; i < nev; ++i) {
        g.Generate(); TLorentzVector Y = *g.GetDecay(0), L = Y;
        if (k) { TGenPhaseSpace g2; double m2[2] = {mL, 0.}; g2.SetDecay(Y, 2, m2); g2.Generate(); L = *g2.GetDecay(0); }
        TGenPhaseSpace g3; double m3[2] = {mp, mpi}; g3.SetDecay(L, 2, m3); g3.Generate();
        TLorentzVector Lm = sm(*g3.GetDecay(0), s, a) + sm(*g3.GetDecay(1), s, a), Lc; Lc.SetVectM(Lm.Vect(), mL);
        TLorentzVector bm; bm.SetVectM(bm0.Vect() * (1 + r.Gaus(0, 0.002)), mK);
        const TLorentzVector X = bm + tgt - Lc; h[k]->Fill(X.M2());
      }
      h[k]->Scale(1. / nev);
    }
    const double m0 = h[0]->GetMean(), w0 = h[0]->GetRMS();
    fprintf(ft, "%.3f | %.4f %.4f | %.4f %.4f | %.3f\n", pb, m0, w0, h[1]->GetMean(), h[1]->GetRMS(), h[1]->Integral(h[1]->FindBin(m0 - 2 * w0), h[1]->FindBin(m0 + 2 * w0)));
    c.Clear(); c.SetGrid();
    h[0]->SetLineColor(kBlue + 1); h[1]->SetLineColor(kRed + 1); for (auto *x : h) x->SetLineWidth(2);
    h[0]->SetMinimum(0); h[0]->SetMaximum(1.35 * std::max(h[0]->GetMaximum(), h[1]->GetMaximum()));
    h[0]->Draw("hist"); h[1]->Draw("hist same");
    TLegend lg(0.40, 0.76, 0.92, 0.94); lg.SetBorderSize(0); lg.SetFillStyle(0); lg.SetTextSize(0.03);
    lg.SetHeader(Form("p_{K} = %.3f GeV/c, #sigma_{p}/p 5 %%, 15 mrad", pb));
    lg.AddEntry(h[0], "#Lambda#pi^{0}", "l"); lg.AddEntry(h[1], "#Sigma^{0}#pi^{0} (#gamma lost)", "l");
    lg.Draw(); c.Print("mm-pipi-compare.pdf");
    fo.cd(); for (auto *x : h) x->Write();
  }
  c.Print("mm-pipi-compare.pdf]");
  fclose(ft); fo.Close();
}
