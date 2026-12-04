// Separation of Sigma(1670)+ -> Sigma0 pi+ (Sigma pi, 7218) and -> Lambda(1405) pi+ -> Sigma+ pi- pi+ (Sigma pi pi, 7219) in
// K- p -> Sigma(1670)+ pi- at 1.17 GeV/c, from the Geant4 primaries with HTOF Mp >= mpmin and a resolution toy
// (charged pi sigma_p/p s, angles a; beam 0.2 %). Observables:
//   MM(pi- pi+)        : production pi- and the pi+ ; 7218 -> Sigma0 (1.193), 7219 -> Lambda(1405) (1.405) for the right pi-
//   MM(pi- pi+ pi-)    : all three pions ; 7219 -> Sigma+ (1.189), 7218 -> pi- of the Lambda decay is not a primary, so 7218 uses the
//                        Lambda-decay-free combination only (not filled)
// For 7219 both pi- are tried (the production pi- is not known in data): "right" = production pi-, "wrong" = Lambda(1405) pi-.
// Output sigpi-sigpipi.{pdf,root,txt} (in this directory).
#include <cmath>
#include <cstdio>
#include <set>
#include <vector>
#include "TCanvas.h"
#include "TChain.h"
#include "TFile.h"
#include "TH1D.h"
#include "TLegend.h"
#include "TLorentzVector.h"
#include "TParticle.h"
#include "TRandom3.h"
#include "TROOT.h"
#include "TStyle.h"
namespace sp {
TRandom3 rnd(3);
TLorentzVector Smear(const TLorentzVector &v, double s, double a)
{
  const double p = v.P() * (1 + rnd.Gaus(0, s)), th = v.Theta() + rnd.Gaus(0, a);
  const double ph = v.Phi() + rnd.Gaus(0, a) / std::max(0.05, std::sin(v.Theta()));
  TLorentzVector o; o.SetXYZM(p * std::sin(th) * std::cos(ph), p * std::sin(th) * std::sin(ph), p * std::cos(th), v.M()); return o;
}
int HtofMp(const std::vector<TParticle> &h)
{
  std::set<int> s;
  for (auto &p : h) { const int g = p.GetMother(1); if (p.GetWeight() > 0.2 && g != 0 && g != 5) s.insert(g == 2 ? 1 : g == 4 ? 3 : g); }
  return s.size();
}
}
void sigpi_sigpipi(int mpmin = 3, double s = 0.03, double a = 0.010)
{
  using namespace sp;
  gROOT->SetBatch(true); gStyle->SetOptStat(0); gStyle->SetOptTitle(0);
  const double mK = 0.493677, mp = 0.938272;
  const char *dir = "/gpfs/group/had/sks/Users/haein/simul-data/e72-k18ana/sigma1670-test";
  TFile fo("sigpi-sigpipi.root", "RECREATE");
  TH1D h18("mm2_7218", "7218 #Sigma^{0}#pi^{+};MM(#pi^{-}#pi^{+}) [GeV/c^{2}];Events / 5 MeV", 140, 1.0, 1.7);
  TH1D h19r("mm2_7219_right", "7219, production #pi^{-};MM(#pi^{-}#pi^{+}) [GeV/c^{2}];Events / 5 MeV", 140, 1.0, 1.7);
  TH1D h19w("mm2_7219_wrong", "7219, #Lambda(1405) #pi^{-};MM(#pi^{-}#pi^{+}) [GeV/c^{2}];Events / 5 MeV", 140, 1.0, 1.7);
  TH1D h19s("mm3_7219", "7219;MM(#pi^{-}#pi^{+}#pi^{-}) [GeV/c^{2}];Events / 5 MeV", 140, 0.9, 1.6);
  long n18 = 0, n19 = 0;
  for (int gen : {7218, 7219}) {
    TChain t("g4hyptpc"); t.Add(Form("%s/s1670_%d_c*.root", dir, gen));
    Int_t g; std::vector<TParticle> *prm = 0, *htof = 0;
    t.SetBranchStatus("*", 0); for (auto b : {"generator", "PRM", "HTOF"}) t.SetBranchStatus(b, 1);
    t.SetBranchAddress("generator", &g); t.SetBranchAddress("PRM", &prm); t.SetBranchAddress("HTOF", &htof);
    for (Long64_t i = 0; i < t.GetEntries(); ++i) {
      t.GetEntry(i);
      if (g != gen || HtofMp(*htof) < mpmin) continue;
      TLorentzVector sum, pip; std::vector<TLorentzVector> pim;
      for (auto &p : *prm) { TLorentzVector L; p.Momentum(L); L *= 1e-3; sum += L; if (p.GetPdgCode() == -211) pim.push_back(L); if (p.GetPdgCode() == 211) pip = L; }
      TLorentzVector bm; bm.SetVectM(sum.Vect() * (1 + rnd.Gaus(0, 0.002)), mK);
      const TLorentzVector tgt(0, 0, 0, mp), sp_ = Smear(pip, s, a);
      if (gen == 7218) { h18.Fill((bm + tgt - Smear(pim.at(0), s, a) - sp_).M()); ++n18; }
      else {
        // primaries order: Sigma+, pi-(Lambda(1405)), pi+, pi-(production)
        const TLorentzVector wl = Smear(pim.at(0), s, a), pr = Smear(pim.at(1), s, a);
        h19r.Fill((bm + tgt - pr - sp_).M()); h19w.Fill((bm + tgt - wl - sp_).M()); h19s.Fill((bm + tgt - pr - wl - sp_).M()); ++n19;
      }
    }
  }
  auto frac = [](TH1D &h, double lo, double hi) { return h.Integral(h.FindBin(lo + 1e-6), h.FindBin(hi - 1e-6)) / h.GetEntries(); };
  FILE *ft = fopen("sigpi-sigpipi.txt", "w");
  fprintf(ft, "# HTOF Mp >= %d, pi sigma_p/p %.3f, angle %.3f rad, beam 0.002\n", mpmin, s, a);
  fprintf(ft, "7218 (Sigma0 pi+)   %6ld events: MM(pi-pi+) mean %.4f rms %.1f MeV; in Sigma window 1.13-1.26 %.3f, in 1.30-1.50 %.3f\n", n18, h18.GetMean(), 1e3 * h18.GetRMS(), frac(h18, 1.13, 1.26), frac(h18, 1.30, 1.50));
  fprintf(ft, "7219 right pi-      %6ld events: MM(pi-pi+) mean %.4f rms %.1f MeV; in Sigma window 1.13-1.26 %.3f, in 1.30-1.50 %.3f\n", n19, h19r.GetMean(), 1e3 * h19r.GetRMS(), frac(h19r, 1.13, 1.26), frac(h19r, 1.30, 1.50));
  fprintf(ft, "7219 wrong pi-      %6ld events: MM(pi-pi+) mean %.4f rms %.1f MeV; in Sigma window 1.13-1.26 %.3f, in 1.30-1.50 %.3f\n", n19, h19w.GetMean(), 1e3 * h19w.GetRMS(), frac(h19w, 1.13, 1.26), frac(h19w, 1.30, 1.50));
  fprintf(ft, "7219 MM(pi-pi+pi-)  %6ld events: mean %.4f rms %.1f MeV; in 1.13-1.26 %.3f\n", n19, h19s.GetMean(), 1e3 * h19s.GetRMS(), frac(h19s, 1.13, 1.26));
  fclose(ft);
  TCanvas c("c", "", 800, 680); c.SetCanvasSize(800, 680); c.SetMargin(0.13, 0.08, 0.12, 0.05);
  c.Print("sigpi-sigpipi.pdf[");
  h18.SetLineColor(kRed + 1); h19r.SetLineColor(kMagenta + 1); h19w.SetLineColor(kMagenta + 1); h19w.SetLineStyle(2);
  for (TH1D *h : {&h18, &h19r, &h19w, &h19s}) h->SetLineWidth(2);
  h18.SetMaximum(1.3 * std::max(h18.GetMaximum(), h19r.GetMaximum())); h18.SetMinimum(0);
  h18.Draw("hist"); h19r.Draw("hist same"); h19w.Draw("hist same");
  TLegend lg(0.45, 0.75, 0.92, 0.93); lg.SetBorderSize(0); lg.SetFillStyle(0); lg.SetTextSize(0.03);
  lg.SetHeader(Form("HTOF Mp#geq%d, #sigma_{p}/p %.0f %%, %.0f mrad", mpmin, 100 * s, 1e3 * a));
  lg.AddEntry(&h18, "7218 #Sigma(1670)^{+}#rightarrow#Sigma^{0}#pi^{+}", "l");
  lg.AddEntry(&h19r, "7219 #rightarrow#Lambda(1405)#pi^{+}, production #pi^{-}", "l");
  lg.AddEntry(&h19w, "7219, #Lambda(1405) #pi^{-} (wrong)", "l");
  lg.Draw(); c.Print("sigpi-sigpipi.pdf");
  h19s.SetLineColor(kMagenta + 1); h19s.Draw("hist"); c.Print("sigpi-sigpipi.pdf");
  c.Print("sigpi-sigpipi.pdf]");
  fo.cd(); for (TH1D *h : {&h18, &h19r, &h19w, &h19s}) h->Write(); fo.Close();
}
