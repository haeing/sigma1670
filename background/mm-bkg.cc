// Missing mass MM(pi-) = (K- + p - pi-) for the Sigma(1670)+ pi- signals (7218, 7219) and three-body backgrounds (7212 L pi+ pi-,
// 7213 S0 pi+ pi-, 7214 S+ pi- pi0, 7215 S- pi+ pi0) at 1.17 GeV/c, from the Geant4 primaries (pi- at the production vertex only;
// the K- is the sum of the primaries minus the target proton). Resolution toy: pi sigma_p/p 3 %, angles 10 mrad, beam 0.2 %.
// Trigger: HTOF Mp >= mpmin (as AnaManager; default 2). Normalisation: yield per hour for a cross section of 1 ub:
// 2.544e-7 reactions per K per ub (LH2 6.0 cm) x 4.286e7 K/h (50k/spill, 4.2 s) x DAQ 0.8 x offline 0.5 = 4.362 / ub / h.
// Output mm-bkg-mp<mpmin>.{pdf,root,txt} (in this directory).
#include <cmath>
#include <cstdio>
#include <set>
#include <string>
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
#include "TString.h"
namespace mmb {
const double kPerUbPerHour = 4.362;
struct Sample { const char *files; int gen; const char *label; int col; };
int HtofMp(const std::vector<TParticle> &h)
{
  std::set<int> s;
  for (auto &p : h) { const int g = p.GetMother(1); if (p.GetWeight() > 0.2 && g != 0 && g != 5) s.insert(g == 2 ? 1 : g == 4 ? 3 : g); }
  return s.size();
}
}
void mm_bkg(int mpmin = 2, const char *dir = "/gpfs/group/had/sks/Users/haein/simul-data/e72-k18ana/sigma1670-test")
{
  gROOT->SetBatch(true); gStyle->SetOptStat(0); gStyle->SetOptTitle(0);
  const std::vector<mmb::Sample> S = {
      {"s1670_7218_c*.root", 7218, "#Sigma(1670)^{+}#pi^{-}, #Sigma^{0}#pi^{+} (7218)", kRed + 1},
      {"s1670_7219_c*.root", 7219, "#Sigma(1670)^{+}#pi^{-}, #Lambda(1405)#pi^{+} (7219)", kMagenta + 1},
      {"bkg_7212_c*.root", 7212, "#Lambda#pi^{+}#pi^{-} (7212)", kBlue + 1},
      {"bkg_7213_c*.root", 7213, "#Sigma^{0}#pi^{+}#pi^{-} (7213)", kGreen + 2},
      {"bkg_7214_c*.root", 7214, "#Sigma^{+}#pi^{-}#pi^{0} (7214)", kOrange + 7},
      {"bkg_7215_c*.root", 7215, "#Sigma^{-}#pi^{+}#pi^{0} (7215)", kGray + 2}};
  TRandom3 rnd(1);
  const double mK = 0.493677, mp = 0.938272, mpi = 0.13957, spi = 0.03, sang = 0.010, sbeam = 0.002;
  auto smear = [&](const TLorentzVector &v) {
    const double p = v.P() * (1 + rnd.Gaus(0, spi)), th = v.Theta() + rnd.Gaus(0, sang);
    const double ph = v.Phi() + rnd.Gaus(0, sang) / std::max(0.05, std::sin(v.Theta()));
    TLorentzVector o; o.SetXYZM(p * std::sin(th) * std::cos(ph), p * std::sin(th) * std::sin(ph), p * std::cos(th), mpi); return o;
  };
  const TString out = Form("mm-bkg-mp%d", mpmin);
  TFile fo(out + ".root", "RECREATE");
  FILE *ft = fopen(out + ".txt", "w");
  fprintf(ft, "# MM(pi-) per 1 ub cross section and hour (HTOF Mp >= %d, DAQ 0.8 x offline 0.5); pi- from the production vertex\n", mpmin);
  fprintf(ft, "# sample | generated reactions | HTOF Mp>=k fraction | entries/h/ub all MM | in 1.60-1.73 GeV | in 1.64-1.70 GeV\n");
  std::vector<TH1D *> hs;
  for (auto &s : S) {
    TChain t("g4hyptpc"); t.Add(Form("%s/%s", dir, s.files));
    Int_t g = 0; std::vector<TParticle> *prm = 0, *htof = 0;
    t.SetBranchStatus("*", 0); for (auto b : {"generator", "PRM", "HTOF"}) t.SetBranchStatus(b, 1);
    t.SetBranchAddress("generator", &g); t.SetBranchAddress("PRM", &prm); t.SetBranchAddress("HTOF", &htof);
    long n = 0, nacc = 0;
    TH1D *h = new TH1D(Form("h_mm_%d", s.gen), Form("%s;MM(#pi^{-}) [GeV/c^{2}];Entries / 5 MeV / h / #mub", s.label), 100, 1.30, 1.80);
    std::vector<std::vector<TLorentzVector>> pims; std::vector<TLorentzVector> beams; std::vector<bool> acc;
    for (Long64_t i = 0; i < t.GetEntries(); ++i) {
      t.GetEntry(i);
      if (g != s.gen || !prm || prm->empty()) continue;
      ++n;
      TLorentzVector sum; std::vector<TLorentzVector> pm;
      for (auto &p : *prm) { TLorentzVector L; p.Momentum(L); L *= 1e-3; sum += L; if (p.GetPdgCode() == -211) pm.push_back(L); }
      const bool a = mmb::HtofMp(*htof) >= mpmin; nacc += a;
      if (!a) continue;
      TLorentzVector beam; beam.SetVectM(sum.Vect() * (1 + rnd.Gaus(0, sbeam)), mK);
      const TLorentzVector tgt(0, 0, 0, mp);
      for (auto &pi : pm) h->Fill((beam + tgt - smear(pi)).M());
    }
    if (n > 0) h->Scale(mmb::kPerUbPerHour / n);
    const int b1 = h->FindBin(1.6001), b2 = h->FindBin(1.7299), c1 = h->FindBin(1.6401), c2 = h->FindBin(1.6999);
    fprintf(ft, "%-6d | %7ld | %.3f | %.3f | %.3f | %.3f\n", s.gen, n, n ? double(nacc) / n : 0., h->Integral(), h->Integral(b1, b2), h->Integral(c1, c2));
    h->SetLineColor(s.col); h->SetLineWidth(2); h->SetDirectory(&fo); hs.push_back(h);
  }
  fclose(ft);
  TCanvas c("c", "", 800, 680); c.SetCanvasSize(800, 680); c.SetMargin(0.13, 0.08, 0.12, 0.05);
  c.Print(out + ".pdf[");
  double mx = 0; for (auto *h : hs) mx = std::max(mx, h->GetMaximum());
  for (size_t i = 0; i < hs.size(); ++i) { hs[i]->SetMaximum(1.4 * mx); hs[i]->SetMinimum(0); hs[i]->Draw(i ? "hist same" : "hist"); }
  TLegend lg(0.15, 0.72, 0.70, 0.94); lg.SetBorderSize(0); lg.SetFillStyle(0); lg.SetTextSize(0.028);
  lg.SetHeader(Form("1.17 GeV/c, 1 #mub each, HTOF Mp#geq%d, DAQ 0.8 #times offline 0.5", mpmin));
  for (auto *h : hs) lg.AddEntry(h, h->GetTitle(), "l");
  lg.Draw(); c.Print(out + ".pdf");
  c.SetLogy(); for (auto *h : hs) h->SetMinimum(1e-4); c.Print(out + ".pdf"); c.SetLogy(0);
  c.Print(out + ".pdf]");
  fo.Write(); fo.Close();
}
