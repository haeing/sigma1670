// Realistic check of the Sigma0 window MM(pi- pi+) in 1.16 .. 1.23 GeV for the Sigma pi chain (7218) and the backgrounds
// 7213 (Sigma0 pi+ pi-) and 7212 (Lambda pi+ pi-) at 1.17 GeV/c, HTOF Mp >= 3 and a proton TPC hit (Lambda -> p pi-).
// The Lambda is taken from the Geant4 primaries (7212) or from the recorded Sigma0 -> Lambda gamma vertex (7213, 7218), and decayed
// to p pi- in the toy (isotropic). All charged tracks are smeared (sigma_p/p s, angles a; beam 0.2 %). The production pi- is not
// taken from the truth: the pi- whose M(p pi-) is closest to the Lambda mass is the Lambda daughter, the other one the production
// pi- (no vertex information, conservative). Lambda mass window |M(p pi-) - 1.1157| < 3 sigma of the resolution.
// Output sigma0-window.{pdf,root,txt} (in this directory).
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
#ifdef __ROOTCLING__
#pragma link C++ class std::vector<std::vector<int> >+;
#endif
namespace s0w {
const double mK = 0.493677, mp = 0.938272, mpi = 0.13957, mL = 1.115683;
TRandom3 rnd(17);
TLorentzVector Smear(const TLorentzVector &v, double s, double a)
{
  const double p = v.P() * (1 + rnd.Gaus(0, s)), th = v.Theta() + rnd.Gaus(0, a);
  const double ph = v.Phi() + rnd.Gaus(0, a) / std::max(0.05, std::sin(v.Theta()));
  TLorentzVector o; o.SetXYZM(p * std::sin(th) * std::cos(ph), p * std::sin(th) * std::sin(ph), p * std::cos(th), v.M()); return o;
}
struct Ev { TLorentzVector beam, pim, pip, lam; };
std::vector<Ev> Read(int gen)
{
  const char *f = gen == 7218 ? "s1670_%d_c*.root" : "bkg_%d_c*.root";
  TChain t("g4hyptpc"); t.Add(Form("/gpfs/group/had/sks/Users/haein/simul-data/e72-k18ana/sigma1670-test/%s", Form(f, gen)));
  Int_t g; std::vector<TParticle> *prm = 0, *htof = 0; std::vector<int> *pid = 0, *mpid = 0;
  std::vector<std::vector<int>> *tpid = 0; std::vector<std::vector<double>> *px = 0, *py = 0, *pz = 0;
  t.SetBranchStatus("*", 0);
  for (auto b : {"generator", "PRM", "HTOF", "pidtpc", "vtx_motherpid", "vtx_trackpid", "vtx_px", "vtx_py", "vtx_pz"}) t.SetBranchStatus(b, 1);
  t.SetBranchAddress("generator", &g); t.SetBranchAddress("PRM", &prm); t.SetBranchAddress("HTOF", &htof); t.SetBranchAddress("pidtpc", &pid);
  t.SetBranchAddress("vtx_motherpid", &mpid); t.SetBranchAddress("vtx_trackpid", &tpid);
  t.SetBranchAddress("vtx_px", &px); t.SetBranchAddress("vtx_py", &py); t.SetBranchAddress("vtx_pz", &pz);
  std::vector<Ev> v;
  for (Long64_t i = 0; i < t.GetEntries(); ++i) {
    t.GetEntry(i);
    if (g != gen) continue;
    std::set<int> sg; for (auto &p : *htof) { const int q = p.GetMother(1); if (p.GetWeight() > 0.2 && q != 0 && q != 5) sg.insert(q == 2 ? 1 : q == 4 ? 3 : q); }
    if (sg.size() < 3) continue;
    bool prot = false; for (int x : *pid) if (x == 2212) { prot = true; break; }
    if (!prot) continue;
    Ev e; TLorentzVector sum; bool hl = false;
    for (auto &p : *prm) {
      TLorentzVector L; p.Momentum(L); L *= 1e-3; sum += L;
      if (p.GetPdgCode() == -211) e.pim = L;
      if (p.GetPdgCode() == 211) e.pip = L;
      if (p.GetPdgCode() == 3122) { e.lam = L; hl = true; }
    }
    if (!hl) // Lambda from the Sigma0 decay vertex
      for (size_t j = 0; j < mpid->size(); ++j) if (mpid->at(j) == 3212)
        for (size_t k = 0; k < tpid->at(j).size(); ++k) if (tpid->at(j).at(k) == 3122) {
          e.lam.SetXYZM(px->at(j).at(k), py->at(j).at(k), pz->at(j).at(k), mL); hl = true;
        }
    if (!hl) continue;
    e.beam.SetVectM(sum.Vect(), mK);
    v.push_back(e);
  }
  return v;
}
}
void sigma0_window()
{
  using namespace s0w;
  gROOT->SetBatch(true); gStyle->SetOptStat(0); gStyle->SetOptTitle(0);
  std::vector<std::pair<int, std::vector<Ev>>> S;
  for (int g : {7218, 7213, 7212}) S.push_back({g, Read(g)});
  const double res[3][2] = {{0.03, 0.010}, {0.05, 0.015}, {0.08, 0.025}};
  const TLorentzVector tgt(0, 0, 0, mp);
  TFile fo("sigma0-window.root", "RECREATE");
  FILE *ft = fopen("sigma0-window.txt", "w");
  fprintf(ft, "# HTOF Mp>=3 & proton TPC hit; pairing by M(p pi-) closest to Lambda (no truth, no vertex); Sigma0 window MM(pi- pi+) 1.16-1.23\n");
  fprintf(ft, "# s, a | sample | events | Lambda window eff | correct pairing | Sigma0 window: truth pairing, reconstructed pairing (fraction of events)\n");
  TCanvas c("c", "", 800, 680); c.SetCanvasSize(800, 680); c.SetMargin(0.13, 0.08, 0.12, 0.05);
  c.Print("sigma0-window.pdf[");
  for (int r = 0; r < 3; ++r) {
    const double s = res[r][0], a = res[r][1];
    // Lambda mass resolution for the window: from 7218 truth pairing
    TH1D hml("hml", "", 200, 1.06, 1.17);
    std::vector<TH1D *> hh;
    const int col[3] = {kRed + 1, kGreen + 2, kBlue + 1};
    const char *lab[3] = {"#Sigma(1670)^{+}#rightarrow#Sigma^{0}#pi^{+} (7218)", "#Sigma^{0}#pi^{+}#pi^{-} (7213)", "#Lambda#pi^{+}#pi^{-} (7212)"};
    double lw = 0;
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t k = 0; k < S.size(); ++k) {
        long n = 0, nl = 0, nok = 0, wt = 0, wr = 0;
        TH1D *h = pass ? new TH1D(Form("mm2_%d_r%d", S[k].first, r), Form("%s;MM(#pi^{-}#pi^{+}) [GeV/c^{2}];Fraction / 5 MeV", lab[k]), 120, 0.95, 1.55) : nullptr;
        for (auto &e : S[k].second) {
          TGenPhaseSpace gd; double m2[2] = {mp, mpi}; TLorentzVector L = e.lam; gd.SetDecay(L, 2, m2); gd.Generate();
          const TLorentzVector p = Smear(*gd.GetDecay(0), s, a), pl = Smear(*gd.GetDecay(1), s, a), pp = Smear(e.pim, s, a), pip = Smear(e.pip, s, a);
          TLorentzVector bm; bm.SetVectM(e.beam.Vect() * (1 + rnd.Gaus(0, 0.002)), mK);
          const double m_right = (p + pl).M(), m_wrong = (p + pp).M();
          if (!pass) { if (k == 0) hml.Fill(m_right); continue; }
          ++n;
          const bool right = std::fabs(m_right - mL) < std::fabs(m_wrong - mL);
          const double mbest = right ? m_right : m_wrong;
          if (std::fabs(mbest - mL) > lw) continue;
          ++nl; nok += right;
          const TLorentzVector prod = right ? pp : pl;
          const double mmt = (bm + tgt - pp - pip).M(), mmr = (bm + tgt - prod - pip).M();
          wt += (mmt > 1.16 && mmt < 1.23); wr += (mmr > 1.16 && mmr < 1.23);
          h->Fill(mmr);
        }
        if (!pass) continue;
        fprintf(ft, "%.2f %.3f | %d | %6ld | %.3f | %.3f | %.3f %.3f\n", s, a, S[k].first, n, double(nl) / n, nl ? double(nok) / nl : 0., double(wt) / n, double(wr) / n);
        h->Scale(1. / n); h->SetLineColor(col[k]); h->SetLineWidth(2); hh.push_back(h);
      }
      if (!pass) { lw = 3 * hml.GetRMS(); fprintf(ft, "# s %.2f a %.3f: M(p pi-) rms %.1f MeV -> Lambda window +- %.1f MeV\n", s, a, 1e3 * hml.GetRMS(), 1e3 * lw); }
    }
    c.Clear(); c.SetGrid();
    double mx = 0; for (auto *h : hh) mx = std::max(mx, h->GetMaximum());
    for (size_t k = 0; k < hh.size(); ++k) { hh[k]->SetMaximum(1.4 * mx); hh[k]->SetMinimum(0); hh[k]->Draw(k ? "hist same" : "hist"); }
    TLegend lg(0.45, 0.74, 0.92, 0.94); lg.SetBorderSize(0); lg.SetFillStyle(0); lg.SetTextSize(0.028);
    lg.SetHeader(Form("#sigma_{p}/p %.0f %%, %.0f mrad; reconstructed pairing", 100 * s, 1e3 * a));
    for (size_t k = 0; k < hh.size(); ++k) lg.AddEntry(hh[k], lab[k], "l");
    lg.Draw(); c.Print("sigma0-window.pdf");
    fo.cd(); for (auto *h : hh) h->Write();
  }
  c.Print("sigma0-window.pdf]");
  fclose(ft); fo.Close();
}
