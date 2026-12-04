// root -l -b -q sigma_miscombination.cc
#include "reaction_phase_space.cc"

void sigma_miscombination() {
  gStyle->SetOptStat(0);
  gStyle->SetTextFont(132);
  gRandom->SetSeed(1670);
  auto* pdg = TDatabasePDG::Instance();
  auto mass = [pdg](int code) { return pdg->GetParticle(code)->Mass(); };
  const double mpi = mass(211), mp = mass(2212), mn = mass(2112);
  const double pBeam = 1.17;
  TLorentzVector initial(0, 0, pBeam,
      std::sqrt(pBeam*pBeam + mass(-321)*mass(-321)) + mp);
  TRandom3 rng(1671);
  const TargetCyl target{30, 75};
  const CDCTube chamber{150, 530, 1340};
  TH1D* h[2][2][2]; // mode, all/accepted, correct/wrong
  for (int mode = 0; mode < 2; ++mode)
    for (int selection = 0; selection < 2; ++selection)
      for (int combination = 0; combination < 2; ++combination) {
        h[mode][selection][combination] = new TH1D(
            Form("mass_%d_%d_%d", mode, selection, combination),
            ";M(N#pi) [GeV/c^{2}];Weighted candidates / 5 MeV/c^{2}", 140, 1.05, 1.75);
        h[mode][selection][combination]->Sumw2();
      }
  for (int mode = 0; mode < 2; ++mode) {
    long long wrongInWindow[2] = {}, wrongTotal[2] = {};
    for (int event = 0; event < 200000; ++event) {
      const auto production = generateDecay(initial, 1.670, mpi);
      const auto resonance = generateDecay(production.first, 1.405, mpi);
      const auto lambda = generateDecay(resonance.first, mass(3222), mpi);
      const auto sigma = generateDecay(lambda.first, mode == 0 ? mn : mp,
                                       mode == 0 ? mpi : mass(111));
      const double weight = production.weight * resonance.weight * lambda.weight * sigma.weight;
      const auto primary = sampleVertexInTarget(rng, target);
      const auto secondary = primary + lambda.first.Vect().Unit() *
          sampleDecayLength_mm(rng, lambda.first.P()/lambda.first.M(), 24.04);
      const std::array<TLorentzVector, 5> tracks = {
          sigma.first, sigma.second, lambda.second, resonance.second, production.second};
      const std::array<int, 5> charges = mode == 0
          ? std::array<int, 5>{0, 1, -1, 1, -1}
          : std::array<int, 5>{1, 0, -1, 1, -1};
      bool accepted = true;
      for (int track = 0; track < 5; ++track) {
        if (!charges[track]) continue;
        const double cosine = tracks[track].CosTheta();
        if (cosine < -std::cos(20*kPi/180) || cosine > std::cos(8*kPi/180) ||
            !propagateToCDC_helixBz(track < 2 ? secondary : primary,
                tracks[track].Vect(), charges[track], 0.7, chamber, 1, 8000).entered) {
          accepted = false;
          break;
        }
      }
      for (int selection = 0; selection < 2; ++selection) {
        if (selection && !accepted) continue;
        h[mode][selection][0]->Fill((sigma.first + sigma.second).M(), weight);
        // n pi+: one other positive pion. p pi0: no alternative pi0 exists;
        // display all three p pi(charged) pairs only as different-charge controls.
        for (int track = 2; track < 5; ++track) {
          if (mode == 0 && charges[track] != 1) continue;
          const double wrongMass = (sigma.first + tracks[track]).M();
          h[mode][selection][1]->Fill(wrongMass, weight);
          ++wrongTotal[selection];
          if (std::abs(wrongMass - mass(3222)) < 0.010) ++wrongInWindow[selection];
        }
      }
    }
    for (int selection = 0; selection < 2; ++selection)
      std::cout << (mode == 0 ? "n pi+" : "p pi0 (charged-pion controls)")
                << (selection == 0 ? " all" : " accepted")
                << ": wrong candidates in +/-10 MeV = " << wrongInWindow[selection]
                << "/" << wrongTotal[selection] << "\n";
  }
  auto* canvas = new TCanvas("miscombination", "Truth-level Sigma combinations", 1400, 1400);
  canvas->SetCanvasSize(1400, 1400);
  canvas->Divide(2, 2, 0, 0);
  for (int mode = 0; mode < 2; ++mode) {
    for (int selection = 0; selection < 2; ++selection) {
      canvas->cd(mode*2 + selection + 1);
      gPad->SetLeftMargin(0.18); gPad->SetRightMargin(0.06);
      gPad->SetBottomMargin(0.18); gPad->SetTopMargin(0.10);
      gPad->SetLogy();
      auto* correct = h[mode][selection][0];
      auto* wrong = h[mode][selection][1];
      for (auto* histogram : {correct, wrong}) {
        for (auto* axis : {histogram->GetXaxis(), histogram->GetYaxis()}) {
          axis->SetTitleFont(132); axis->SetLabelFont(132);
          axis->SetTitleSize(0.035); axis->SetLabelSize(0.032);
          axis->SetTitleOffset(1.8);
        }
      }
      correct->SetMinimum(0.1);
      correct->SetMaximum(correct->GetMaximum()*3);
      correct->SetLineColor(kBlue+1); correct->SetLineWidth(2);
      wrong->SetLineColor(kRed+1); wrong->SetLineWidth(2);
      correct->Draw("HIST"); wrong->Draw("HIST SAME");
      auto* legend = new TLegend(0.34, 0.67, 0.92, 0.88);
      legend->SetBorderSize(0); legend->SetTextFont(132); legend->SetTextSize(0.030);
      legend->AddEntry(correct, mode == 0 ? "Correct n#pi^{+}" : "Correct p#pi^{0}", "l");
      legend->AddEntry(wrong, mode == 0 ? "Wrong n#pi^{+} (bachelor #pi^{+})"
                                             : "p#pi^{#pm}: different-charge controls", "l");
      legend->AddEntry((TObject*)nullptr, selection == 0 ? "All generated events"
                                   : "Charged tracks: lab 8#circ-160#circ + CDC", "");
      legend->Draw();
    }
  }
  canvas->SaveAs("sigma_miscombination.pdf");
}
