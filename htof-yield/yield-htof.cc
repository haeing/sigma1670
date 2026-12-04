// HTOF acceptance (and yield) of the Geant4 K- p -> Sigma(1670)+ pi- generators (7218: -> Sigma0 pi+, 7219: -> Lambda(1405) pi+) vs cos(theta) of the
// Sigma(1670)+ in the CM (cos_theta_lambda), per HTOF condition, no beam (BH2 / BAC) condition.
// HTOF multiplicity as AnaManager: segments with edep > 0.2 MeV/cm x 1.0 cm, segments 0 and 5 skipped, (1,2) and (3,4) merged;
// HTOF forward: a segment 9-29 with edep > 3 MeV. Classes: Mp >= 1, 2, 3, 4, 5 (cumulative); Fwd; Mp >= 2 or Fwd.
// Acceptance = events passing the HTOF condition / all generated reactions, per cos bin (binomial errors).
// Output <out>.{pdf,root,txt} (in this directory): pages 1-2 acceptance (Mp >= k; A, Fwd, A or Fwd), pages 3-4 yields.
#include <algorithm>
#include <cstdio>
#include <set>
#include <vector>
#include "TCanvas.h"
#include "TChain.h"
#include "TFile.h"
#include "TH1D.h"
#include "TLegend.h"
#include "TParticle.h"
#include "TROOT.h"
#include "TStyle.h"
void yield_htof(const char *in, int gen, const char *out)
{
  gROOT->SetBatch(true); gStyle->SetOptStat(0); gStyle->SetOptTitle(0);
  TChain t("g4hyptpc"); t.Add(in);
  Int_t g = 0, trig = 0; Double_t cs = 0; std::vector<TParticle> *htof = 0;
  t.SetBranchStatus("*", 0); for (auto b : {"generator", "trig_flag", "cos_theta_lambda", "HTOF"}) t.SetBranchStatus(b, 1);
  t.SetBranchAddress("generator", &g); t.SetBranchAddress("trig_flag", &trig); t.SetBranchAddress("cos_theta_lambda", &cs); t.SetBranchAddress("HTOF", &htof);
  const double thr_mp = 0.2 * 1.0, thr_fwd = 3.0;
  const char *names[9] = {"all", "Mp>=1", "Mp>=2", "Mp>=3", "Mp>=4", "Mp>=5", "Mp>=2 (A)", "Fwd", "Mp>=2 or Fwd"};
  TFile fo(Form("%s.root", out), "RECREATE");
  std::vector<TH1D *> h;
  for (int k = 0; k < 9; ++k) h.push_back(new TH1D(Form("h_%d", k), Form("%s;cos#theta_{#Sigma(1670)}^{CM};Events / 0.1", names[k]), 20, -1, 1));
  long n = 0, agree_mp = 0, agree_fwd = 0;
  for (Long64_t i = 0; i < t.GetEntries(); ++i) {
    t.GetEntry(i);
    if (g != gen) continue;
    std::set<int> segs; bool fwd = false;
    for (auto &p : *htof) {
      const int s = p.GetMother(1); const double e = p.GetWeight();
      if (e > thr_mp && s != 0 && s != 5) segs.insert((s == 2) ? 1 : (s == 4) ? 3 : s);
      if (e > thr_fwd && s >= 9 && s <= 29) fwd = true;
    }
    const int mp = segs.size();
    agree_mp += ((mp >= 2) == bool(trig & (1 << 2))); agree_fwd += (fwd == bool(trig & (1 << 1)));
    h[0]->Fill(cs);
    for (int k = 1; k <= 5; ++k) if (mp >= k) h[k]->Fill(cs);
    if (mp >= 2) h[6]->Fill(cs);
    if (fwd) h[7]->Fill(cs);
    if (mp >= 2 || fwd) h[8]->Fill(cs);
    ++n;
  }
  FILE *ft = fopen(Form("%s.txt", out), "w");
  fprintf(ft, "# %s, generator %d: %ld reaction events; agreement with trig_flag: Mp>=2 %.4f, Fwd %.4f\n", in, gen, n, double(agree_mp) / n, double(agree_fwd) / n);
  fprintf(ft, "# class | events | acceptance | yield per cos bin (20 bins, -1 .. 1)\n");
  for (int k = 0; k < 9; ++k) {
    fprintf(ft, "%-13s | %6.0f | %.3f |", names[k], h[k]->GetEntries(), h[k]->GetEntries() / n);
    for (int b = 1; b <= 20; ++b) fprintf(ft, " %.0f", h[k]->GetBinContent(b));
    fprintf(ft, "\n");
  }
  fprintf(ft, "# acceptance per cos bin (20 bins, -1 .. 1)\n");
  for (int k = 1; k < 9; ++k) {
    fprintf(ft, "%-13s |", names[k]);
    for (int b = 1; b <= 20; ++b) fprintf(ft, " %.3f", h[0]->GetBinContent(b) > 0 ? h[k]->GetBinContent(b) / h[0]->GetBinContent(b) : 0.);
    fprintf(ft, "\n");
  }
  fclose(ft);
  TCanvas c("c", "", 800, 680); c.SetCanvasSize(800, 680); c.Print(Form("%s.pdf[", out));
  const int col[9] = {kBlack, kOrange + 7, kBlue + 1, kGreen + 2, kMagenta + 1, kCyan + 2, kBlue + 1, kRed + 1, kGreen + 2};
  auto page = [&](std::vector<int> ks, const char *head, bool frac) {
    c.Clear(); c.SetMargin(0.13, 0.08, 0.12, 0.05); c.SetGridy();
    double mx = 0; std::vector<TH1D *> d;
    for (int k : ks) {
      TH1D *x = (TH1D *)h[k]->Clone(Form("d_%d_%d", k, frac)); x->SetDirectory(nullptr);
      if (frac) { x->Divide(h[k], h[0], 1, 1, "B"); x->GetYaxis()->SetTitle("Acceptance"); }
      mx = std::max(mx, x->GetMaximum()); d.push_back(x);
    }
    for (size_t j = 0; j < d.size(); ++j) {
      d[j]->SetLineColor(col[ks[j]]); d[j]->SetMarkerColor(col[ks[j]]); d[j]->SetLineWidth(2);
      d[j]->SetMarkerStyle(20 + j); d[j]->SetMinimum(0); d[j]->SetMaximum(frac ? 1.35 : 1.45 * mx);
      d[j]->Draw(j ? "E same" : "E");
    }
    TLegend lg(0.15, 0.80, 0.92, 0.93); lg.SetBorderSize(0); lg.SetFillStyle(0); lg.SetNColumns(3); lg.SetTextSize(0.03); lg.SetHeader(head);
    for (size_t j = 0; j < d.size(); ++j) lg.AddEntry(d[j], Form("%s (%.0f)", names[ks[j]], h[ks[j]]->GetEntries()), "lp");
    lg.Draw(); c.Print(Form("%s.pdf", out));
    if (frac) for (size_t j = 0; j < d.size(); ++j) { fo.cd(); d[j]->SetName(Form("acc_%d", ks[j])); d[j]->SetTitle(Form("acceptance %s", names[ks[j]])); d[j]->Write(); }
  };
  const char *ch = gen == 7218 ? "7218: #Sigma(1670)^{+}#rightarrow#Sigma^{0}#pi^{+}, 1.17 GeV/c" : "7219: #Sigma(1670)^{+}#rightarrow#Lambda(1405)#pi^{+}, 1.17 GeV/c";
  page({1, 2, 3, 4, 5}, ch, true);
  page({6, 7, 8}, ch, true);
  page({0, 1, 2, 3, 4, 5}, ch, false);
  page({0, 6, 7, 8}, ch, false);
  c.Print(Form("%s.pdf]", out));
  fo.cd(); for (auto *x : h) x->Write(); fo.Close();
  printf("events %ld\n", n);
}
