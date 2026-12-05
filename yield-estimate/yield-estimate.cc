// Expected yields of K- p -> Sigma(1670) pi at 1.17 GeV/c following ~/sigma1670_yield_1p17_GeV.txt.
// Chain 1: Sigma(1670) -> Sigma0 pi, yield vs sigma_chain (10 ub .. 10 mb); the other pages for sigma = 10 ub, 100 ub, 1 mb, 10 mb
//          with the non-resonant Sigma0 pi+ pi- fixed at 1 mb (total at 1.15 GeV/c); both charges summed; the acceptance of Sigma(1670)+ pi- (Geant4 7218) is used for both.
// Chain 2: Sigma(1670) -> Lambda(1405) pi -> Sigma+ pi- pi+ (Geant4 7219); no absolute cross section at 1.17 GeV/c, shown vs sigma.
// N = sigma x (K/h x protons/cm2) x DAQ 0.8 x offline 0.5 x acceptance; 10.904 reactions per ub per h (4.286e7 K/h: 50k/spill,
// 4.2 s; LH2 6.0 cm mean path, 2.544e23 /cm2). Acceptance: HTOF Mp >= k (as AnaManager).
// Later decays happen in Geant4, so no branching ratio is multiplied.
// MM(pi-) page: pi resolution toy (3 %, 10 mrad, beam 0.2 %); signal width added as M_true ~ BW(1.670, 0.060) x two-body q,
// cut to 1.33 .. W - m_pi, shifted by (MM_reco - 1.670) (approximation, acceptance vs M ignored). Backgrounds: Sigma0 pi+ pi-
// (7213) with 1 mb, Lambda pi+ pi- (7212) with 3.44 mb (cs-info value at 793 MeV/c, placeholder).
// In MM(pi-) only Sigma(1670)+ peaks: half of sigma_chain (equal charges assumed); Sigma(1670)- would peak in MM(pi+).
// Pseudo-data pages: Poisson fluctuations around the expectation (backgrounds smoothed: limited MC statistics).
// Sigma pi pi: backgrounds 7220-7222 at 100 ub each (placeholder). Sigma0 window: MM(pi- pi+) in 1.16 .. 1.23 GeV. All yields are for `hours` of beam (default 1 h). Output yield-estimate.{pdf,root,txt} (in this directory).
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <vector>
#include "TCanvas.h"
#include "TVirtualPad.h"
#include "TChain.h"
#include "TFile.h"
#include "TGraph.h"
#include "TH1D.h"
#include "TLatex.h"
#include "TLegend.h"
#include "TLine.h"
#include "TLorentzVector.h"
#include "TMultiGraph.h"
#include "TParticle.h"
#include "TRandom3.h"
#include "TROOT.h"
#include "TStyle.h"
namespace ye {
const double kRxnPerUbPerHour = 10.904, kEff = 0.8 * 0.5;
const double mK = 0.493677, mp = 0.938272, mpi = 0.13957, W = 1.8695;
TRandom3 rnd(11);
TLorentzVector Smear(const TLorentzVector &v, double s = 0.03, double a = 0.010)
{
  const double p = v.P() * (1 + rnd.Gaus(0, s)), th = v.Theta() + rnd.Gaus(0, a);
  const double ph = v.Phi() + rnd.Gaus(0, a) / std::max(0.05, std::sin(v.Theta()));
  TLorentzVector o; o.SetXYZM(p * std::sin(th) * std::cos(ph), p * std::sin(th) * std::sin(ph), p * std::cos(th), v.M()); return o;
}
double Q(double M) { const double a = W * W - (M + mpi) * (M + mpi), b = W * W - (M - mpi) * (M - mpi); return a > 0 ? std::sqrt(a * b) / (2 * W) : 0; }
// mean of Q(M)/Q(1.670) for M ~ BW(1.670, 0.060) in [lo, W - m_pi]: keeps the total = sigma after the q weighting
double QNorm(double lo)
{
  TRandom3 r(5); double s = 0; const int n = 200000;
  for (int i = 0; i < n; ++i) { double M; do { M = r.BreitWigner(1.670, 0.060); } while (M < lo || M > W - mpi); s += Q(M); }
  return s / n / Q(1.670);
}
struct Ev { int mp; bool prot; double cs, mm1, mm2, mm1w, mm2w; }; // w: the other pi- (7219: Lambda(1405) pi-)
std::vector<Ev> Read(int gen)
{
  const char *files = (gen == 7218 || gen == 7219) ? "s1670_%d_c*.root" : "bkg_%d_c*.root";
  TChain t("g4hyptpc"); t.Add(Form("/gpfs/group/had/sks/Users/haein/simul-data/e72-k18ana/sigma1670-test/%s", Form(files, gen)));
  Int_t g; Double_t cs; std::vector<TParticle> *prm = 0, *htof = 0; std::vector<int> *pid = 0;
  t.SetBranchStatus("*", 0); for (auto b : {"generator", "PRM", "HTOF", "pidtpc", "cos_theta_lambda"}) t.SetBranchStatus(b, 1);
  t.SetBranchAddress("generator", &g); t.SetBranchAddress("PRM", &prm); t.SetBranchAddress("HTOF", &htof);
  t.SetBranchAddress("pidtpc", &pid); t.SetBranchAddress("cos_theta_lambda", &cs);
  std::vector<Ev> v;
  for (Long64_t i = 0; i < t.GetEntries(); ++i) {
    t.GetEntry(i);
    if (g != gen || !prm || prm->empty()) continue;
    std::set<int> sg; for (auto &p : *htof) { const int q = p.GetMother(1); if (p.GetWeight() > 0.2 && q != 0 && q != 5) sg.insert(q == 2 ? 1 : q == 4 ? 3 : q); }
    bool prot = false; for (int x : *pid) if (x == 2212) { prot = true; break; }
    TLorentzVector sum, pip; std::vector<TLorentzVector> pim; bool hp = false;
    for (auto &p : *prm) { TLorentzVector L; p.Momentum(L); L *= 1e-3; sum += L; if (p.GetPdgCode() == -211) pim.push_back(L); if (p.GetPdgCode() == 211) { pip = L; hp = true; } }
    TLorentzVector bm; bm.SetVectM(sum.Vect() * (1 + rnd.Gaus(0, 0.002)), mK);
    const TLorentzVector tgt(0, 0, 0, mp);
    double mm1 = -1, mm2 = -1, mm1w = -1, mm2w = -1;
    const TLorentzVector spip = Smear(pip);
    if (!pim.empty()) { const TLorentzVector a = Smear(pim.back()); mm1 = (bm + tgt - a).M(); if (hp) mm2 = (bm + tgt - a - spip).M(); }
    if (pim.size() > 1) { const TLorentzVector a = Smear(pim.front()); mm1w = (bm + tgt - a).M(); if (hp) mm2w = (bm + tgt - a - spip).M(); }
    v.push_back({(int)sg.size(), prot, cs, mm1, mm2, mm1w, mm2w});
  }
  return v;
}
}
void yield_estimate(double hours = 1.)
{
  using namespace ye;
  gROOT->SetBatch(true); gStyle->SetOptStat(0); gStyle->SetOptTitle(0);
  std::map<int, std::vector<Ev>> S;
  for (int g : {7218, 7219, 7212, 7213, 7220, 7221, 7222}) S[g] = Read(g);
  auto acc = [&](int g, int k, bool prot) { long n = 0; for (auto &e : S[g]) n += (e.mp >= k && (!prot || e.prot)); return double(n) / S[g].size(); };
  auto perday = [&](double sig, double a) { return sig * kRxnPerUbPerHour * kEff * hours * a; };
  TFile fo("yield-estimate.root", "RECREATE");
  FILE *ft = fopen("yield-estimate.txt", "w");
  fprintf(ft, "# 1.17 GeV/c, 50k K/spill, 4.2 s, LH2 6.0 cm, DAQ 0.8 x offline 0.5: %.3f reactions per ub per h; yields below for %g h of beam (x DAQ 0.8 x offline 0.5 x acceptance)\n", kRxnPerUbPerHour, hours);
  fprintf(ft, "# events per %g h | acceptance in ()\n", hours);
  const int col[3] = {kBlue + 1, kGreen + 2, kOrange + 7};
  TCanvas c("c", "", 800, 800); c.SetCanvasSize(800, 800); c.SetMargin(0.13, 0.08, 0.12, 0.08);
  c.Print("yield-estimate.pdf[");
  {
    c.Clear(); c.SetLogx(); c.SetLogy(); c.SetGrid(); c.SetBottomMargin(0.14);
    TMultiGraph mg; TLegend lg(0.47, 0.15, 0.91, 0.42); lg.SetFillColor(kWhite); lg.SetFillStyle(1001); lg.SetBorderSize(0); lg.SetTextSize(0.027);
    lg.SetHeader("1.17 GeV/c, solid #Sigma#pi, dashed #Sigma#pi#pi");
    for (int g : {7218, 7219}) {
      fprintf(ft, "== %s (%zu generated reactions)\n", g == 7218 ? "Sigma pi: Sigma(1670) -> Sigma0 pi (7218)" : "Sigma pi pi: Sigma(1670) -> Lambda(1405) pi -> Sigma+ pi- pi (7219)", S[g].size());
      for (int k = 2; k <= 4; ++k) {
        TGraph *gr = new TGraph(); const double a = acc(g, k, false);
        for (int i = 0; i <= 50; ++i) { const double sg = std::pow(10., 1. + 3. * i / 50.); gr->SetPoint(i, sg, perday(sg, a)); }
        gr->SetLineColor(col[k - 2]); gr->SetLineWidth(g == 7218 ? 3 : 2); gr->SetLineStyle(g == 7218 ? 1 : 2);
        gr->SetName(Form("g_yield_%d_mp%d", g, k)); mg.Add(gr, "l"); fo.cd(); gr->Write();
        lg.AddEntry(gr, Form("%s, HTOF Mp#geq%d (acc %.3f)", g == 7218 ? "#Sigma#pi" : "#Sigma#pi#pi", k, a), "l");
        fprintf(ft, "Mp>=%d (%.3f) |", k, a);
        for (double sg : {10., 50., 100., 1000., 10000.}) fprintf(ft, " %g ub: %8.1f", sg, perday(sg, a));
        fprintf(ft, "\n");
      }
    }
    mg.Draw("a"); mg.GetXaxis()->SetTitle("#sigma(K^{-}p#rightarrow#Sigma(1670)#pi, #rightarrow#Sigma^{0}#pi or #rightarrow#Lambda(1405)#pi#rightarrow#Sigma^{+}#pi^{-}#pi) [#mub]");
    mg.GetYaxis()->SetTitle(Form("Expected events / %g h", hours)); mg.GetXaxis()->SetLimits(10, 1e4); mg.SetMinimum(1 * hours); mg.SetMaximum(3e5 * hours);
    mg.GetXaxis()->SetTitleSize(0.032); mg.GetXaxis()->SetTitleOffset(1.5); mg.GetXaxis()->SetMoreLogLabels(); mg.Draw("a");
    lg.Draw(); c.Print("yield-estimate.pdf");
  }
  // signal cross sections for the remaining pages [ub]; Sigma0 pi+ pi- non-resonant fixed at 1 mb, Lambda pi+ pi- 3.44 mb
  const std::vector<double> sigs = {10., 100., 1000., 10000.};
  auto sname = [](double s) { return s < 1000. ? TString(Form("%.0f #mub", s)) : TString(Form("%.0f mb", s / 1000.)); };
  const int scol[4] = {kBlue + 1, kGreen + 2, kOrange + 7, kRed + 1};
  // HTOF Mp >= 3: expected events vs cos theta CM for each sigma, one page per chain
  for (int g : {7218, 7219}) {
    c.Clear(); c.SetLogx(0); c.SetLogy(); c.SetGrid(); c.SetBottomMargin(0.12);
    TLegend l3(0.15, 0.70, 0.75, 0.90); l3.SetBorderSize(0); l3.SetFillStyle(0); l3.SetTextSize(0.028);
    l3.SetHeader(Form("%s, HTOF Mp#geq3, %g h", g == 7218 ? "#Sigma#pi: #Sigma(1670)#rightarrow#Sigma^{0}#pi" : "#Sigma#pi#pi: #Sigma(1670)#rightarrow#Lambda(1405)#pi", hours));
    std::vector<TH1D *> hcs;
    for (size_t k = 0; k < sigs.size(); ++k) {
      TH1D *h = new TH1D(Form("h_cos_%d_mp3_%.0fub", g, sigs[k]), ";cos#theta_{#Sigma(1670)}^{CM};", 20, -1, 1);
      const double w = perday(sigs[k], 1.) / S[g].size();
      for (auto &e : S[g]) if (e.mp >= 3) h->Fill(e.cs, w);
      h->SetLineColor(scol[k]); h->SetLineWidth(2); hcs.push_back(h);
      l3.AddEntry(h, Form("#sigma = %s (%.0f)", sname(sigs[k]).Data(), h->Integral()), "l");
    }
    hcs[0]->SetMinimum(0.3 * hcs[0]->GetMinimum() + 1e-3); hcs[0]->SetMaximum(50 * hcs.back()->GetMaximum());
    hcs[0]->GetYaxis()->SetTitle(Form("Expected events / 0.1 / %g h", hours));
    for (size_t k = 0; k < hcs.size(); ++k) hcs[k]->Draw(k ? "hist same" : "hist");
    l3.Draw(); c.Print("yield-estimate.pdf"); c.SetLogy(0);
    fo.cd(); for (auto *h : hcs) h->Write();
  }
  // MM(pi-) per hours, HTOF Mp >= 3, 10 MeV bins: Sigma(1670)+ (half of sigma, equal charges) + Sigma0 pi+ pi- + Lambda pi+ pi-
  fprintf(ft, "== MM(pi-) per %g h, HTOF Mp>=3, window 1.64-1.70 GeV (signal with BW width, Sigma(1670)+ = half of sigma); Sigma0 pi+ pi- 1 mb, Lambda pi+ pi- 3.44 mb\n", hours);
  TH1D *comp[2][3];
  const double qn1 = QNorm(1.33);
  for (int cut = 0; cut < 2; ++cut) {
    TH1D *hb2 = new TH1D(Form("u_L2pi_cut%d", cut), "", 35, 1.40, 1.75), *hb3 = new TH1D(Form("u_S2pi_cut%d", cut), "", 35, 1.40, 1.75), *hs = new TH1D(Form("u_sig_cut%d", cut), "", 35, 1.40, 1.75);
    const double wb2 = perday(3440., 1.) / S[7212].size(), wb3 = perday(1000., 1.) / S[7213].size(), ws = perday(1., 1.) / S[7218].size();
    auto win = [&](const Ev &e) { return !cut || (e.mm2 > 1.16 && e.mm2 < 1.23); };
    for (auto &e : S[7212]) if (e.mp >= 3 && e.mm1 > 0 && win(e)) hb2->Fill(e.mm1, wb2);
    for (auto &e : S[7213]) if (e.mp >= 3 && e.mm1 > 0 && win(e)) hb3->Fill(e.mm1, wb3);
    for (auto &e : S[7218]) if (e.mp >= 3 && e.mm1 > 0 && win(e)) for (int j = 0; j < 20; ++j) {
      double M; do { M = rnd.BreitWigner(1.670, 0.060); } while (M < 1.33 || M > W - mpi);
      hs->Fill(M + (e.mm1 - 1.670), 0.5 * ws / 20. * Q(M) / Q(1.670) / qn1); // per 1 ub of sigma, Sigma(1670)+ half
    }
    comp[cut][0] = hb2; comp[cut][1] = hb3; comp[cut][2] = hs;
    fo.cd(); hb2->Write(); hb3->Write(); hs->Write();
  }
  // smoothed background with the Sigma0 window for the pseudo-data (limited MC statistics), raw above 1.70
  TH1D *bs = (TH1D *)comp[1][0]->Clone("smooth_bkg_win"); bs->Add(comp[1][1]); bs->Smooth(3, "R");
  for (int b = bs->FindBin(1.7001); b <= bs->GetNbinsX(); ++b) bs->SetBinContent(b, comp[1][0]->GetBinContent(b) + comp[1][1]->GetBinContent(b));
  fo.cd(); bs->Write();
  const int b1 = comp[0][0]->FindBin(1.6401), b2 = comp[0][0]->FindBin(1.6999);
  TCanvas *cg[3];
  for (int q = 0; q < 3; ++q) { cg[q] = new TCanvas(Form("cg%d", q), "", 1000, 1000); cg[q]->SetCanvasSize(1000, 1000); cg[q]->Divide(2, 2, 0.002, 0.002); }
  auto padset = [&](TCanvas *cv, int i) { TVirtualPad *pd = cv->cd(i + 1); pd->SetGrid(); pd->SetMargin(0.14, 0.04, 0.12, 0.10); return pd; };
  for (size_t ik = 0; ik < sigs.size(); ++ik) {
    const double sg = sigs[ik];
    for (int cut = 0; cut < 2; ++cut) {
      TH1D *L = comp[cut][0], *Sz = comp[cut][1];
      TH1D *sig = (TH1D *)comp[cut][2]->Clone(Form("sig_%.0fub_cut%d", sg, cut)); sig->Scale(sg);
      const double Sv = sig->Integral(b1, b2), Bv = L->Integral(b1, b2) + Sz->Integral(b1, b2);
      fprintf(ft, "%s sigma %6.0f ub | signal %9.1f, Sigma0 pi+ pi- %7.1f, Lambda pi+ pi- %7.1f, S/B %7.3f, S/sqrt(B) %7.2f\n", cut ? "Sigma0 window" : "no cut       ", sg,
              Sv, Sz->Integral(b1, b2), L->Integral(b1, b2), Sv / Bv, Sv / std::sqrt(Bv));
      padset(cg[cut], ik);
      TH1D *t1 = (TH1D *)L->Clone(Form("st1_%.0f_%d", sg, cut)), *t2 = (TH1D *)L->Clone(Form("st2_%.0f_%d", sg, cut)); t2->Add(Sz);
      TH1D *t3 = (TH1D *)t2->Clone(Form("st3_%.0f_%d", sg, cut)); t3->Add(sig);
      t3->SetFillColor(kRed - 9); t3->SetLineColor(kRed + 1); t2->SetFillColor(kGreen - 9); t2->SetLineColor(kGreen + 2); t1->SetFillColor(kBlue - 9); t1->SetLineColor(kBlue + 1);
      t3->SetMinimum(0); t3->SetMaximum(2.0 * t3->GetMaximum());
      t3->GetXaxis()->SetTitle("MM(#pi^{-}) [GeV/c^{2}]"); t3->GetYaxis()->SetTitle(Form("Expected events / 10 MeV / %g h", hours));
      t3->Draw("hist"); t2->Draw("hist same"); t1->Draw("hist same"); gPad->RedrawAxis();
      TLegend *l5 = new TLegend(0.16, 0.65, 0.80, 0.89); l5->SetBorderSize(0); l5->SetFillStyle(0); l5->SetTextSize(0.042);
      l5->SetHeader(Form("#sigma = %s, Mp#geq3, %s, %g h", sname(sg).Data(), cut ? "#Sigma^{0} window" : "no cut", hours));
      l5->AddEntry(t3, Form("#Sigma(1670)^{+} (%.0f; S/B %.2f)", sig->Integral(), Sv / Bv), "f");
      l5->AddEntry(t2, Form("#Sigma^{0}#pi^{+}#pi^{-} 1 mb (%.0f)", Sz->Integral()), "f");
      l5->AddEntry(t1, Form("#Lambda#pi^{+}#pi^{-} 3.44 mb (%.0f)", L->Integral()), "f"); l5->Draw();
      fo.cd(); sig->Write();
    }
    // pseudo-data, Sigma0 window
    TH1D *sig = (TH1D *)comp[1][2]->Clone(Form("psig_%.0fub", sg)); sig->Scale(sg);
    TH1D *ex = (TH1D *)bs->Clone(Form("expect_%.0fub", sg)); ex->Add(sig);
    TH1D *pd = (TH1D *)ex->Clone(Form("pseudo_%.0fub", sg)); pd->Reset();
    for (int b = 1; b <= pd->GetNbinsX(); ++b) { const double mu = ex->GetBinContent(b); pd->SetBinContent(b, rnd.Poisson(mu)); pd->SetBinError(b, std::sqrt(std::max(1., mu))); }
    padset(cg[2], ik);
    pd->SetMarkerStyle(20); pd->SetMarkerSize(0.8); pd->SetLineColor(kBlack); pd->SetMinimum(0); pd->SetMaximum(1.9 * std::max(pd->GetMaximum(), ex->GetMaximum()));
    pd->GetXaxis()->SetTitle("MM(#pi^{-}) [GeV/c^{2}]"); pd->GetYaxis()->SetTitle(Form("Events / 10 MeV / %g h", hours));
    TH1D *eb = (TH1D *)bs->Clone(Form("eb_%.0fub", sg));
    eb->SetLineColor(kGreen + 2); eb->SetLineStyle(2); eb->SetLineWidth(2); ex->SetLineColor(kRed + 1); ex->SetLineWidth(2);
    pd->Draw("E1"); eb->Draw("hist same"); ex->Draw("hist same");
    TLegend *l6 = new TLegend(0.16, 0.67, 0.80, 0.89); l6->SetBorderSize(0); l6->SetFillStyle(0); l6->SetTextSize(0.042);
    l6->SetHeader(Form("#sigma = %s, Mp#geq3, #Sigma^{0} window, %g h", sname(sg).Data(), hours));
    l6->AddEntry(pd, "pseudo-data", "lep"); l6->AddEntry(ex, "expected total", "l"); l6->AddEntry(eb, "expected background", "l");
    l6->Draw();
    fo.cd(); pd->Write(); ex->Write();
  }
  for (int q = 0; q < 3; ++q) cg[q]->Print("yield-estimate.pdf");
  // Sigma pi pi (7219), HTOF Mp >= 3: MM(pi-) for both pi- pairings (the production pi- is not known in data), each with the
  // Lambda(1405) window MM(pi- pi+) 1.33-1.48. Signal: production pairing (Sigma(1670)+ peak, BW width added) and the other pairing.
  // Backgrounds 7220 (Sigma+ pi- pi+ pi-), 7221 (Lambda(1405) pi+ pi-), 7222 (Sigma(1385)0 pi+ pi-), both pairings, 100 ub each
  // (placeholder: no measurement at 1.17 GeV/c; per-ub numbers in the txt).
  {
    const double sbkg = 100.;
    TH1D *hr = new TH1D("u7219_right", "", 35, 1.40, 1.75), *hw = new TH1D("u7219_wrong", "", 35, 1.40, 1.75);
    const double ws = perday(1., 1.) / S[7219].size(), qn2 = QNorm(1.33 + mpi);
    for (auto &e : S[7219]) {
      if (e.mp < 3) continue;
      for (int j = 0; j < 20; ++j) {
        double M; do { M = rnd.BreitWigner(1.670, 0.060); } while (M < 1.33 + mpi || M > W - mpi);
        const double wt = 0.5 * ws / 20. * Q(M) / Q(1.670) / qn2;
        if (e.mm2 > 1.33 && e.mm2 < 1.48) hr->Fill(M + (e.mm1 - 1.670), wt);
        if (e.mm2w > 1.33 && e.mm2w < 1.48) hw->Fill(e.mm1w + (M - 1.670), wt);
      }
    }
    const int bkgs[3] = {7220, 7221, 7222};
    TH1D *hb[3];
    for (int k = 0; k < 3; ++k) {
      hb[k] = new TH1D(Form("u%d_both", bkgs[k]), "", 35, 1.40, 1.75);
      const double wb = perday(1., 1.) / S[bkgs[k]].size();
      for (auto &e : S[bkgs[k]]) {
        if (e.mp < 3) continue;
        if (e.mm2 > 1.33 && e.mm2 < 1.48) hb[k]->Fill(e.mm1, wb);
        if (e.mm2w > 1.33 && e.mm2w < 1.48) hb[k]->Fill(e.mm1w, wb);
      }
      fo.cd(); hb[k]->Write();
    }
    const int c1 = hr->FindBin(1.6401), c2 = hr->FindBin(1.6999);
    fprintf(ft, "== Sigma pi pi, MM(pi-) per %g h per ub, HTOF Mp>=3, Lambda(1405) window, both pairings | all | 1.64-1.70\n", hours);
    fprintf(ft, "7219 production pi- %.3f | %.3f ; other pi- %.3f | %.3f\n", hr->Integral(), hr->Integral(c1, c2), hw->Integral(), hw->Integral(c1, c2));
    for (int k = 0; k < 3; ++k) fprintf(ft, "%d (both pairings) %.3f | %.3f\n", bkgs[k], hb[k]->Integral(), hb[k]->Integral(c1, c2));
    double B = 0; for (int k = 0; k < 3; ++k) B += sbkg * hb[k]->Integral(c1, c2);
    TCanvas *cpp = new TCanvas("cpp", "", 1000, 1000); cpp->SetCanvasSize(1000, 1000); cpp->Divide(2, 2, 0.002, 0.002);
    for (size_t ik = 0; ik < sigs.size(); ++ik) {
      const double sg = sigs[ik];
      const double Sv = sg * (hr->Integral(c1, c2) + hw->Integral(c1, c2));
      fprintf(ft, "sigma %6.0f ub, backgrounds %.0f ub each: signal %8.1f, background %7.1f, S/B %7.3f, S/sqrt(B) %7.2f\n", sg, sbkg, Sv, B, Sv / B, Sv / std::sqrt(B));
      const char *bl[3] = {"#Sigma^{+}#pi^{-}#pi^{+}#pi^{-}", "#Lambda(1405)#pi^{+}#pi^{-}", "#Sigma(1385)^{0}#pi^{+}#pi^{-}"};
      const int bc[3] = {kBlue - 9, kGreen - 9, kOrange - 9}, blc[3] = {kBlue + 1, kGreen + 2, kOrange + 7};
      std::vector<TH1D *> st;
      TH1D *acc = (TH1D *)hb[0]->Clone(Form("s7219_0_%.0f", sg)); acc->Reset();
      for (int k = 0; k < 3; ++k) { acc->Add(hb[k], sbkg); TH1D *t = (TH1D *)acc->Clone(Form("s7219_b%d_%.0f", k, sg)); t->SetFillColor(bc[k]); t->SetLineColor(blc[k]); st.push_back(t); }
      acc->Add(hw, sg); TH1D *tw = (TH1D *)acc->Clone(Form("s7219_w_%.0f", sg)); tw->SetFillColor(kGray); tw->SetLineColor(kGray + 2);
      acc->Add(hr, sg); TH1D *tr = (TH1D *)acc->Clone(Form("s7219_r_%.0f", sg)); tr->SetFillColor(kRed - 9); tr->SetLineColor(kRed + 1);
      { TVirtualPad *pd = cpp->cd(ik + 1); pd->SetGrid(); pd->SetMargin(0.14, 0.04, 0.12, 0.10); }
      tr->SetMinimum(0); tr->SetMaximum(2.2 * tr->GetMaximum());
      tr->GetXaxis()->SetTitle("MM(#pi^{-}) [GeV/c^{2}]"); tr->GetYaxis()->SetTitle(Form("Expected entries / 10 MeV / %g h", hours));
      tr->Draw("hist"); tw->Draw("hist same"); for (int k = 2; k >= 0; --k) st[k]->Draw("hist same"); gPad->RedrawAxis();
      TLegend *l7 = new TLegend(0.16, 0.55, 0.80, 0.89); l7->SetBorderSize(0); l7->SetFillStyle(0); l7->SetTextSize(0.040);
      l7->SetHeader(Form("#Sigma#pi#pi, #sigma = %s, Mp#geq3, #Lambda(1405) win., %g h", sname(sg).Data(), hours));
      l7->AddEntry(tr, Form("#Sigma(1670)^{+}, prod. #pi^{-} (%.0f)", sg * hr->Integral()), "f");
      l7->AddEntry(tw, Form("#Sigma(1670)^{+}, other #pi^{-} (%.0f)", sg * hw->Integral()), "f");
      for (int k = 0; k < 3; ++k) l7->AddEntry(st[k], Form("%s %.0f #mub (%.0f)", bl[k], sbkg, sbkg * hb[k]->Integral()), "f");
      l7->Draw();
      fo.cd(); tr->Write();
    }
    cpp->Print("yield-estimate.pdf");
    fo.cd(); hr->Write(); hw->Write();
  }
  c.Print("yield-estimate.pdf]");
  fclose(ft); fo.Close();
}
