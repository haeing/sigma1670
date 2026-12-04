// Run: root -l -b -q reaction_phase_space.cc
// Fixed-mass, isotropic sequential two-body phase space; no detector cuts.
// Both channels: K- p -> Sigma(1670)+ pi-.
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include "TCanvas.h"
#include "TDatabasePDG.h"
#include "TGenPhaseSpace.h"
#include "TH2D.h"
#include "TLatex.h"
#include "TLorentzVector.h"
#include "TPad.h"
#include "TParticlePDG.h"
#include "TRandom.h"
#include "TStyle.h"
#include "TLegend.h"
#include "cdc_acceptance.cc" // Shared target geometry and CDC propagation.

namespace {
struct Decay {
  TLorentzVector first, second;
  double weight;
};
Decay generateDecay(const TLorentzVector& parent, double m1, double m2) {
  TGenPhaseSpace gen;
  double masses[] = {m1, m2};
  auto source = parent;
  if (!gen.SetDecay(source, 2, masses))
    throw std::runtime_error("Kinematically forbidden decay");
  const double weight = gen.Generate();
  return {*gen.GetDecay(0), *gen.GetDecay(1), weight};
}
}

void reaction_phase_space() {
  gStyle->SetOptStat(0);
  gStyle->SetTextFont(132);
  gStyle->SetLabelFont(132, "XYZ");
  gStyle->SetTitleFont(132, "XYZ");
  gStyle->SetPalette(kViridis);
  gRandom->SetSeed(1670);
  auto* pdg = TDatabasePDG::Instance();
  auto mass = [pdg](int code) { return pdg->GetParticle(code)->Mass(); };
  const double mp = mass(2212), mn = mass(2112), mpi = mass(211);
  const double mLambda = mass(3122), mSigma0 = mass(3212), mSigmaPlus = mass(3222);
  const double pBeam = 1.17;
  TLorentzVector initial(0, 0, pBeam,
      std::sqrt(pBeam*pBeam + mass(-321)*mass(-321)) + mp);
  const auto betaCM = initial.BoostVector();
  TRandom3 vertexRng(1671);
  const TargetCyl target{30.0, 75.0};
  const CDCTube chamber{150.0, 530.0, 1340.0};
  const double cos20 = std::cos(20.0 * kPi / 180.0);
  const double cos8 = std::cos(8.0 * kPi / 180.0);
  const std::array<std::array<const char*, 5>, 2> labels = {{
      {"p from #Lambda", "#pi^{-} from #Lambda", "#gamma from #Sigma^{0}",
       "#pi^{+} from #Sigma(1670)^{+}", "#pi^{-} associated"},
      {"p from #Sigma^{+}", "#pi^{0} from #Sigma^{+}", "#pi^{-} from #Lambda(1405)",
       "#pi^{+} from #Sigma(1670)^{+}", "#pi^{-} associated"}
  }};
  TH2D* hist[2][5];
  TH1D* generated[2];
  TH1D* accepted[2][2];
  for (int channel = 0; channel < 2; ++channel) {
    generated[channel] = new TH1D(Form("generated_%d", channel),
        ";cos#theta*_{#Sigma(1670)} (beam axis);Weighted events", 20, -1, 1);
    generated[channel]->Sumw2();
    for (int coverage = 0; coverage < 2; ++coverage) {
      accepted[channel][coverage] = static_cast<TH1D*>(generated[channel]->Clone(
          Form("accepted_%d_%d", channel, coverage)));
    }
    for (int track = 0; track < 5; ++track) {
      hist[channel][track] = new TH2D(Form("phase_%d_%d", channel, track),
          ";cos#theta_{CM} (beam axis);cos#theta_{lab} (beam axis);Weighted events",
          60, -1, 1, 60, -1, 1);
      hist[channel][track]->Sumw2();
    }
  }
  const int events = 200000;
  for (int channel = 0; channel < 2; ++channel) {
    for (int event = 0; event < events; ++event) {
      const auto production = generateDecay(initial, 1.670, mpi);
      const auto resonance = generateDecay(production.first, channel == 0 ? mSigma0 : 1.405, mpi);
      const auto middle = generateDecay(resonance.first,
          channel == 0 ? mLambda : mSigmaPlus, channel == 0 ? 0.0 : mpi);
      const auto last = generateDecay(middle.first, mp, channel == 0 ? mpi : mass(111));
      const double weight = production.weight * resonance.weight * middle.weight * last.weight;
      const std::array<TLorentzVector, 5> final = {
          last.first, last.second, middle.second, resonance.second, production.second};
      auto resonanceCM = production.first;
      resonanceCM.Boost(-betaCM);
      const double cosProduction = resonanceCM.CosTheta();
      generated[channel]->Fill(cosProduction, weight);
      const auto primary = sampleVertexInTarget(vertexRng, target);
      // Sigma0 -> Lambda gamma is prompt; propagate Lambda or Sigma+ before weak decay.
      const double ctau = channel == 0 ? 78.9 : 24.04; // mm
      const auto secondary = primary + middle.first.Vect().Unit() *
          sampleDecayLength_mm(vertexRng, middle.first.P() / middle.first.M(), ctau);
      const std::array<int, 5> charges = channel == 0
          ? std::array<int, 5>{1, -1, 0, 1, -1}
          : std::array<int, 5>{1, 0, -1, 1, -1};
      bool passBaseline = true, passExtended = true;
      for (int track = 0; track < 5; ++track) {
        if (charges[track] == 0) continue;
        const double cosLab = final[track].CosTheta();
        if (std::abs(cosLab) > cos20) passBaseline = false;
        if (cosLab < -cos20 || cosLab > cos8) passExtended = false;
        if (!passExtended) break;
        const auto origin = track < 2 ? secondary : primary;
        if (!propagateToCDC_helixBz(origin, final[track].Vect(), charges[track],
                                  0.7, chamber, 1.0, 8000.0).entered) {
          passExtended = false;
          break;
        }
      }
      if (passExtended) {
        accepted[channel][1]->Fill(cosProduction, weight);
        if (passBaseline) accepted[channel][0]->Fill(cosProduction, weight);
      }
      for (int track = 0; track < 5; ++track) {
        auto cm = final[track];
        cm.Boost(-betaCM);
        hist[channel][track]->Fill(cm.CosTheta(), final[track].CosTheta(), weight);
      }
    }
    auto* canvas = new TCanvas(Form("phase_canvas_%d", channel), "Final-state phase space", 1800, 1200);
    canvas->SetCanvasSize(1800, 1200);
    canvas->Divide(3, 2, 0, 0);
    for (int track = 0; track < 5; ++track) {
      canvas->cd(track + 1);
      gPad->SetLeftMargin(0.16);
      gPad->SetRightMargin(0.20);
      gPad->SetBottomMargin(0.22);
      gPad->SetTopMargin(0.14);
      auto* h = hist[channel][track];
      for (auto* axis : {h->GetXaxis(), h->GetYaxis(), h->GetZaxis()}) {
        axis->SetLabelFont(132);
        axis->SetTitleFont(132);
        axis->SetLabelSize(0.032);
        axis->SetTitleSize(0.035);
        axis->SetMaxDigits(3);
      }
      h->GetXaxis()->SetTitleOffset(1.4);
      h->GetYaxis()->SetTitleOffset(1.7);
      h->GetZaxis()->SetTitleOffset(1.7);
      h->SetMinimum(0);
      h->Draw("COLZ");
      TLatex title;
      title.SetNDC();
      title.SetTextFont(132);
      title.SetTextSize(0.040);
      title.DrawLatex(0.16, 0.91, labels[channel][track]);
    }
    canvas->cd(6);
    TLatex text;
    text.SetNDC();
    text.SetTextFont(132);
    text.SetTextSize(0.040);
    text.DrawLatex(0.07, 0.83, "K^{-}p #rightarrow #Sigma(1670)^{+}#pi^{-}");
    text.DrawLatex(0.07, 0.70, channel == 0
        ? "#Sigma(1670)^{+} #rightarrow #Sigma^{0}#pi^{+}"
        : "#Sigma(1670)^{+} #rightarrow #Lambda(1405)#pi^{+}");
    text.DrawLatex(0.07, 0.57, channel == 0
        ? "#Sigma^{0} #rightarrow #Lambda#gamma;  #Lambda #rightarrow p#pi^{-}"
        : "#Lambda(1405) #rightarrow #Sigma^{+}#pi^{-};  #Sigma^{+} #rightarrow p#pi^{0}");
    text.DrawLatex(0.07, 0.40, "p_{beam} = 1.17 GeV/c;  200,000 events");
    text.DrawLatex(0.07, 0.29, "Fixed masses, isotropic decays");
    text.DrawLatex(0.07, 0.18, "No detector cuts; both axes along beam");
    canvas->SaveAs(channel == 0 ? "phase_space_sigma_pi.pdf" : "phase_space_sigma_pipi.pdf");
    auto* acceptanceCanvas = new TCanvas(Form("acceptance_channel_%d", channel),
                                         "Channel acceptance", 800, 800);
    acceptanceCanvas->SetCanvasSize(800, 800);
    acceptanceCanvas->cd();
    gPad->SetLeftMargin(0.18);
    gPad->SetRightMargin(0.06);
    gPad->SetBottomMargin(0.18);
    gPad->SetTopMargin(0.06);
    for (int coverage = 1; coverage < 2; ++coverage) {
      const double efficiency = accepted[channel][coverage]->Integral() / generated[channel]->Integral();
      std::cout << "Channel " << channel + 1 << ", lab " << (coverage == 0 ? 20 : 8)
                << "-160 deg: acceptance = " << efficiency << "\n";
      auto* h = static_cast<TH1D*>(accepted[channel][coverage]->Clone(
          Form("efficiency_%d_%d", channel, coverage)));
      h->Divide(accepted[channel][coverage], generated[channel], 1, 1, "B");
      h->SetTitle(";cos#theta*_{#Sigma(1670)};Acceptance");
      h->SetMinimum(0);
      h->SetMaximum(1);
      for (auto* axis : {h->GetXaxis(), h->GetYaxis()}) {
        axis->SetTitleFont(132);
        axis->SetLabelFont(132);
        axis->SetTitleSize(0.040);
        axis->SetLabelSize(0.035);
        axis->SetTitleOffset(1.5);
      }
      h->SetLineColor(coverage == 0 ? kBlue + 1 : kRed + 1);
      h->SetMarkerColor(h->GetLineColor());
      h->SetMarkerStyle(coverage == 0 ? 20 : 24);
      h->Draw("E1");
    }
    acceptanceCanvas->SaveAs(channel == 0 ? "acceptance_sigma_pi.pdf" : "acceptance_sigma_pipi.pdf");
  }
  auto* combined = new TCanvas("acceptance_combined", "Forward coverage: two reactions", 800, 800);
  combined->SetCanvasSize(800, 800);
  combined->cd();
  gPad->SetLeftMargin(0.18);
  gPad->SetRightMargin(0.06);
  gPad->SetBottomMargin(0.18);
  gPad->SetTopMargin(0.06);
  auto* legend = new TLegend(0.25, 0.24, 0.60, 0.38);
  legend->SetTextFont(132);
  legend->SetTextSize(0.035);
  legend->SetBorderSize(0);
  for (int channel = 0; channel < 2; ++channel) {
    auto* h = static_cast<TH1D*>(gROOT->FindObject(Form("efficiency_%d_1", channel)));
    h->SetLineColor(channel == 0 ? kBlue + 1 : kRed + 1);
    h->SetMarkerColor(h->GetLineColor());
    h->SetMarkerStyle(channel == 0 ? 20 : 24);
    h->Draw(channel == 0 ? "E1" : "E1 SAME");
    legend->AddEntry(h, channel == 0 ? "#Sigma#pi" : "#Sigma#pi#pi", "lp");
  }
  legend->Draw();
  combined->SaveAs("acceptance_reactions_forward.pdf");
  std::cout << "Generated " << events << " events per channel (no detector cuts).\n";
}
