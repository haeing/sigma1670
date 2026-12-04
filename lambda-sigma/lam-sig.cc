// Separation of Sigma(1670)+ -> Lambda pi+ and -> Sigma0 pi+ (Sigma0 -> Lambda gamma, gamma not detected) in K- p -> Sigma(1670)+ pi-
// at 1.17 GeV/c. Phase-space toy (Sigma(1670) Breit-Wigner, M 1.670, Gamma 0.060, cut to the kinematic range), Lambda -> p pi-.
// Measured: beam K- (sigma_p/p 0.2 %), production pi-, decay pi+, Lambda (p and pi- of its decay); charged tracks smeared by
// sigma_p/p = s and angles by a [rad]. Observables: MM(pi- pi+) (Lambda 1.116 vs Sigma0 1.193) and the missing momentum
// |p(K- p - pi- pi+ Lambda)| (0 vs the gamma). Cross-check: the same MM(pi- pi+) from the Geant4 7218 primaries with HTOF Mp >= 3.
// Output lam-sig.{pdf,root,txt} (in this directory).
#include <cmath>
#include <cstdio>
#include <set>
#include <vector>
#include "TCanvas.h"
#include "TChain.h"
#include "TFile.h"
#include "TGenPhaseSpace.h"
#include "TH1D.h"
#include "TLegend.h"
#include "TLorentzVector.h"
#include "TParticle.h"
#include "TRandom3.h"
#include "TROOT.h"
#include "TStyle.h"
namespace ls {
const double mK = 0.493677, mp = 0.938272, mpi = 0.13957, mL = 1.115683, mS0 = 1.192642, pbeam = 1.17;
TRandom3 rnd(7);
TLorentzVector Smear(const TLorentzVector &v, double s, double a)
{
  const double p = v.P() * (1 + rnd.Gaus(0, s)), th = v.Theta() + rnd.Gaus(0, a);
  const double ph = v.Phi() + rnd.Gaus(0, a) / std::max(0.05, std::sin(v.Theta()));
  TLorentzVector o; o.SetXYZM(p * std::sin(th) * std::cos(ph), p * std::sin(th) * std::sin(ph), p * std::cos(th), v.M()); return o;
}
}
void lam_sig(int nev = 200000)
{
  using namespace ls;
  gROOT->SetBatch(true); gStyle->SetOptStat(0); gStyle->SetOptTitle(0);
  const std::vector<std::pair<double, double>> res = {{0.03, 0.010}, {0.05, 0.015}, {0.08, 0.025}};
  TFile fo("lam-sig.root", "RECREATE");
  FILE *ft = fopen("lam-sig.txt", "w");
  fprintf(ft, "# Sigma(1670)+ -> Lambda pi+ (L) vs Sigma0 pi+ (S), toy, %d events each\n", nev);
  fprintf(ft, "# s, a | MM(pi-pi+) rms L, S [MeV] | cut MM < 1.155: eff L, S | cut MM > 1.155: eff S, L | pmiss < 40 MeV/c: eff L, S\n");
  const TLorentzVector beam0(0, 0, pbeam, std::sqrt(pbeam * pbeam + mK * mK)), tgt(0, 0, 0, mp);
  std::vector<TH1D *> keep;
  for (size_t r = 0; r < res.size(); ++r) {
    const double s = res[r].first, a = res[r].second;
    TH1D *hm[2], *hp[2];
    for (int c = 0; c < 2; ++c) {
      hm[c] = new TH1D(Form("mm_%zu_%d", r, c), Form("%s;MM(#pi^{-}#pi^{+}) [GeV/c^{2}];Events / 4 MeV", c ? "#Sigma^{0}#pi^{+}" : "#Lambda#pi^{+}"), 150, 0.9, 1.5);
      hp[c] = new TH1D(Form("pm_%zu_%d", r, c), Form("%s;p_{miss}(#pi^{-}#pi^{+}#Lambda) [GeV/c];Events / 5 MeV", c ? "#Sigma^{0}#pi^{+}" : "#Lambda#pi^{+}"), 80, 0, 0.4);
    }
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < nev; ++i) {
        const TLorentzVector W = beam0 + tgt;
        double M;
        do { M = rnd.BreitWigner(1.670, 0.060); } while (M < (c ? mS0 : mL) + mpi + 0.002 || M > W.M() - mpi - 0.002);
        TGenPhaseSpace g1; double m1[2] = {M, mpi}; TLorentzVector Wc = W; g1.SetDecay(Wc, 2, m1); g1.Generate();
        TLorentzVector Y = *g1.GetDecay(0), pim = *g1.GetDecay(1);
        TGenPhaseSpace g2; double m2[2] = {c ? mS0 : mL, mpi}; g2.SetDecay(Y, 2, m2); g2.Generate();
        TLorentzVector H = *g2.GetDecay(0), pip = *g2.GetDecay(1), L = H, gam;
        if (c) { TGenPhaseSpace g3; double m3[2] = {mL, 0.}; g3.SetDecay(H, 2, m3); g3.Generate(); L = *g3.GetDecay(0); gam = *g3.GetDecay(1); }
        TGenPhaseSpace g4; double m4[2] = {mp, mpi}; g4.SetDecay(L, 2, m4); g4.Generate();
        const TLorentzVector Lm = Smear(*g4.GetDecay(0), s, a) + Smear(*g4.GetDecay(1), s, a);
        TLorentzVector bm; bm.SetVectM(beam0.Vect() * (1 + rnd.Gaus(0, 0.002)), mK);
        const TLorentzVector a1 = Smear(pim, s, a), a2 = Smear(pip, s, a);
        hm[c]->Fill((bm + tgt - a1 - a2).M());
        TLorentzVector Lc; Lc.SetVectM(Lm.Vect(), mL);
        hp[c]->Fill((bm + tgt - a1 - a2 - Lc).P());
      }
    }
    const int bc = hm[0]->FindBin(1.155);
    const double eLlo = hm[0]->Integral(1, bc - 1) / nev, eSlo = hm[1]->Integral(1, bc - 1) / nev;
    const int pb = hp[0]->FindBin(0.0399);
    fprintf(ft, "%.2f %.3f | %5.1f %5.1f | %.3f %.3f | %.3f %.3f | %.3f %.3f\n", s, a, 1e3 * hm[0]->GetRMS(), 1e3 * hm[1]->GetRMS(), eLlo, eSlo, 1 - eSlo, 1 - eLlo,
            hp[0]->Integral(1, pb) / nev, hp[1]->Integral(1, pb) / nev);
    for (int c = 0; c < 2; ++c) { keep.push_back(hm[c]); keep.push_back(hp[c]); }
  }
  // Geant4 7218 (Sigma0 pi+) with HTOF Mp >= 3: MM(pi- pi+) at the first resolution, and the truth photon momentum
  TChain t("g4hyptpc"); t.Add("/gpfs/group/had/sks/Users/haein/simul-data/e72-k18ana/sigma1670-test/s1670_7218_c*.root");
  Int_t gen; std::vector<TParticle> *prm = 0, *htof = 0;
  t.SetBranchStatus("*", 0); for (auto b : {"generator", "PRM", "HTOF"}) t.SetBranchStatus(b, 1);
  t.SetBranchAddress("generator", &gen); t.SetBranchAddress("PRM", &prm); t.SetBranchAddress("HTOF", &htof);
  TH1D *hg = new TH1D("mm_g4_7218_mp3", "Geant4 7218, HTOF Mp#geq3;MM(#pi^{-}#pi^{+}) [GeV/c^{2}];Events / 4 MeV", 150, 0.9, 1.5);
  for (Long64_t i = 0; i < t.GetEntries(); ++i) {
    t.GetEntry(i); if (gen != 7218) continue;
    std::set<int> sg; for (auto &p : *htof) { const int q = p.GetMother(1); if (p.GetWeight() > 0.2 && q != 0 && q != 5) sg.insert(q == 2 ? 1 : q == 4 ? 3 : q); }
    if (sg.size() < 3) continue;
    TLorentzVector sum, pim, pip;
    for (auto &p : *prm) { TLorentzVector L; p.Momentum(L); L *= 1e-3; sum += L; if (p.GetPdgCode() == -211) pim = L; if (p.GetPdgCode() == 211) pip = L; }
    TLorentzVector bm; bm.SetVectM(sum.Vect() * (1 + rnd.Gaus(0, 0.002)), mK);
    hg->Fill((bm + tgt - Smear(pim, 0.03, 0.010) - Smear(pip, 0.03, 0.010)).M());
  }
  fprintf(ft, "# Geant4 7218 HTOF Mp>=3 (s 0.03, a 0.010): %.0f events, MM(pi-pi+) mean %.4f rms %.1f MeV, fraction below 1.155 %.3f\n", hg->GetEntries(), hg->GetMean(),
          1e3 * hg->GetRMS(), hg->Integral(1, hg->FindBin(1.155) - 1) / hg->GetEntries());
  fclose(ft);
  TCanvas cv("c", "", 800, 680); cv.SetCanvasSize(800, 680); cv.SetMargin(0.13, 0.08, 0.12, 0.05);
  cv.Print("lam-sig.pdf[");
  for (size_t r = 0; r < res.size(); ++r) for (int k = 0; k < 2; ++k) {
    TH1D *h0 = keep[4 * r + k], *h1 = keep[4 * r + 2 + k];
    h0->SetLineColor(kBlue + 1); h1->SetLineColor(kRed + 1); h0->SetLineWidth(2); h1->SetLineWidth(2);
    h0->SetMaximum(1.35 * std::max(h0->GetMaximum(), h1->GetMaximum())); h0->SetMinimum(0);
    h0->Draw("hist"); h1->Draw("hist same");
    TLegend lg(0.50, 0.75, 0.92, 0.93); lg.SetBorderSize(0); lg.SetFillStyle(0); lg.SetTextSize(0.03);
    lg.SetHeader(Form("#sigma_{p}/p %.0f %%, %.0f mrad", 100 * res[r].first, 1e3 * res[r].second));
    lg.AddEntry(h0, "#Sigma(1670)^{+}#rightarrow#Lambda#pi^{+}", "l"); lg.AddEntry(h1, "#Sigma(1670)^{+}#rightarrow#Sigma^{0}#pi^{+}", "l");
    lg.Draw(); cv.Print("lam-sig.pdf");
  }
  TH1D *ht = (TH1D *)keep[2]->Clone("toy_s0"); ht->Scale(hg->Integral() / ht->Integral());
  hg->SetLineColor(kBlack); hg->SetLineWidth(2); ht->SetLineColor(kRed + 1); ht->SetLineStyle(2);
  hg->SetMaximum(1.35 * std::max(hg->GetMaximum(), ht->GetMaximum())); hg->Draw("hist"); ht->Draw("hist same");
  TLegend lg(0.50, 0.78, 0.92, 0.93); lg.SetBorderSize(0); lg.SetFillStyle(0); lg.SetTextSize(0.03);
  lg.AddEntry(hg, "Geant4 7218, HTOF Mp#geq3", "l"); lg.AddEntry(ht, "toy #Sigma^{0}#pi^{+} (scaled)", "l"); lg.Draw(); cv.Print("lam-sig.pdf");
  cv.Print("lam-sig.pdf]");
  fo.cd(); for (auto *h : keep) h->Write(); hg->Write(); fo.Close();
}
