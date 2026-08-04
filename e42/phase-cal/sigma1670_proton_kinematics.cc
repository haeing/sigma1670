// Proton kinematics for the two Sigma(1670)+ decay chains
//
// (1) K- p -> Sigma(1670)+ pi-
//             -> Sigma0 pi+ pi-
//             -> Lambda gamma pi+ pi-
//             -> p pi- gamma pi+ pi-
//
// (2) K- p -> Sigma(1670)+ pi-
//             -> Lambda(1405) pi+ pi-
//             -> Sigma+ pi- pi+ pi-
//             -> p pi0 pi- pi+ pi-
//
// Only final-proton observables are histogrammed. Intermediate particles are
// retained solely to construct and validate the decay kinematics.

#include <TCanvas.h>
#include <TFile.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TLegend.h>
#include <TLorentzVector.h>
#include <TMath.h>
#include <TRandom3.h>
#include <TString.h>
#include <TVector3.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace Sigma1670ProtonKinematics {

// PDG masses in GeV/c^2. Resonance pole masses are fixed for this phase-space
// calculation; no Breit-Wigner line shape is assumed.
constexpr double kMassKMinus     = 0.493677;
constexpr double kMassProton     = 0.9382720813;
constexpr double kMassPiCharged  = 0.13957039;
constexpr double kMassPi0        = 0.1349768;
constexpr double kMassSigma0     = 1.192642;
constexpr double kMassSigmaPlus  = 1.18937;
constexpr double kMassLambda     = 1.115683;
constexpr double kMassSigma1670  = 1.670;
constexpr double kMassLambda1405 = 1.4051;

constexpr int kProductionBins = 20;
// TLorentzVector::M() loses a few digits for highly boosted massless/soft
// daughters; 10^-8 GeV is still far below any physical resolution here.
constexpr double kToleranceGeV = 1.0e-8;

struct Histograms {
  const char *tag;
  const char *label;
  TH2D *protonMomentumVsTheta;
  TH1D *protonMomentum;
  TH1D *protonTheta;
  TH1D *productionAll;
  TH1D *productionProtonCut;
  TH1D *protonAcceptance;
  Long64_t generated = 0;
  Long64_t passedProtonCut = 0;
  double maxFourMomentumResidual = 0.0;
  double maxMassShellResidual = 0.0;
};

double TwoBodyMomentum(double parentMass, double m1, double m2) {
  if (parentMass < m1 + m2) return -1.0;
  const double plus = parentMass*parentMass - (m1 + m2)*(m1 + m2);
  const double minus = parentMass*parentMass - (m1 - m2)*(m1 - m2);
  return std::sqrt(std::max(0.0, plus*minus)) / (2.0*parentMass);
}

// Generate an isotropic two-body decay in the parent rest frame and boost the
// daughters back into the frame in which 'parent' was supplied.
bool TwoBodyDecay(const TLorentzVector &parent, double m1, double m2,
                  TRandom3 &random, TLorentzVector &daughter1,
                  TLorentzVector &daughter2) {
  const double parentMass = parent.M();
  const double momentum = TwoBodyMomentum(parentMass, m1, m2);
  if (momentum < 0.0) return false;

  const double cosTheta = random.Uniform(-1.0, 1.0);
  const double sinTheta = std::sqrt(std::max(0.0, 1.0 - cosTheta*cosTheta));
  const double phi = random.Uniform(0.0, 2.0*TMath::Pi());
  const TVector3 p(momentum*sinTheta*std::cos(phi),
                   momentum*sinTheta*std::sin(phi),
                   momentum*cosTheta);

  daughter1.SetPxPyPzE(p.X(), p.Y(), p.Z(),
                       std::sqrt(momentum*momentum + m1*m1));
  daughter2.SetPxPyPzE(-p.X(), -p.Y(), -p.Z(),
                       std::sqrt(momentum*momentum + m2*m2));
  const TVector3 boost = parent.BoostVector();
  daughter1.Boost(boost);
  daughter2.Boost(boost);
  return true;
}

void ValidateDecay(const TLorentzVector &parent,
                   const TLorentzVector &daughter1, double expectedMass1,
                   const TLorentzVector &daughter2, double expectedMass2,
                   Histograms &histograms) {
  const TLorentzVector residual = parent - daughter1 - daughter2;
  const double fourResidual = std::max(
    {std::abs(residual.Px()), std::abs(residual.Py()),
     std::abs(residual.Pz()), std::abs(residual.E())});
  const double massResidual = std::max(std::abs(daughter1.M() - expectedMass1),
                                       std::abs(daughter2.M() - expectedMass2));
  histograms.maxFourMomentumResidual =
    std::max(histograms.maxFourMomentumResidual, fourResidual);
  histograms.maxMassShellResidual =
    std::max(histograms.maxMassShellResidual, massResidual);
}

Histograms MakeHistograms(const char *tag, const char *label) {
  Histograms h;
  h.tag = tag;
  h.label = label;
  h.protonMomentumVsTheta = new TH2D(
    Form("h_proton_p_theta_%s", tag),
    Form("%s;final proton p_{lab} [GeV/c];final proton #theta_{lab} [deg]", label),
    250, 0.0, 2.5, 180, 0.0, 180.0);
  h.protonMomentum = new TH1D(
    Form("h_proton_p_%s", tag),
    Form("%s;final proton p_{lab} [GeV/c];events", label),
    250, 0.0, 2.5);
  h.protonTheta = new TH1D(
    Form("h_proton_theta_%s", tag),
    Form("%s;final proton #theta_{lab} [deg];events", label),
    180, 0.0, 180.0);
  h.productionAll = new TH1D(
    Form("h_costheta_sigma1670_%s", tag),
    Form("%s;cos#theta^{CM}_{p_{target},#Sigma(1670)};events", label),
    kProductionBins, -1.0, 1.0);
  h.productionProtonCut = new TH1D(
    Form("h_costheta_sigma1670_proton_cut_%s", tag),
    Form("%s, proton cut;cos#theta^{CM}_{p_{target},#Sigma(1670)};events", label),
    kProductionBins, -1.0, 1.0);
  h.protonAcceptance = new TH1D(
    Form("h_proton_acceptance_%s", tag),
    Form("%s;cos#theta^{CM}_{p_{target},#Sigma(1670)};proton-cut acceptance", label),
    kProductionBins, -1.0, 1.0);
  h.protonAcceptance->Sumw2();
  return h;
}

void RecordProton(const TLorentzVector &proton,
                  const TLorentzVector &targetProtonCM,
                  const TLorentzVector &sigma1670CM,
                  double protonMomentumCut, double protonThetaCutDeg,
                  Histograms &histograms) {
  const double momentum = proton.P();
  const double thetaDeg = proton.Theta()*180.0/TMath::Pi();
  const double productionCosTheta =
    targetProtonCM.Vect().Unit().Dot(sigma1670CM.Vect().Unit());

  histograms.protonMomentumVsTheta->Fill(momentum, thetaDeg);
  histograms.protonMomentum->Fill(momentum);
  histograms.protonTheta->Fill(thetaDeg);
  histograms.productionAll->Fill(productionCosTheta);
  ++histograms.generated;

  if (momentum > protonMomentumCut && thetaDeg < protonThetaCutDeg) {
    histograms.productionProtonCut->Fill(productionCosTheta);
    ++histograms.passedProtonCut;
  }
}

void GenerateSigma0Chain(const TLorentzVector &sigma1670Lab,
                         const TLorentzVector &sigma1670CM,
                         const TLorentzVector &targetProtonCM,
                         TRandom3 &random, double protonMomentumCut,
                         double protonThetaCutDeg, Histograms &histograms) {
  TLorentzVector sigma0, pionFromSigma1670;
  if (!TwoBodyDecay(sigma1670Lab, kMassSigma0, kMassPiCharged, random,
                    sigma0, pionFromSigma1670)) return;
  ValidateDecay(sigma1670Lab, sigma0, kMassSigma0,
                pionFromSigma1670, kMassPiCharged, histograms);

  TLorentzVector lambda, photon;
  if (!TwoBodyDecay(sigma0, kMassLambda, 0.0, random, lambda, photon)) return;
  ValidateDecay(sigma0, lambda, kMassLambda, photon, 0.0, histograms);

  TLorentzVector proton, pionMinus;
  if (!TwoBodyDecay(lambda, kMassProton, kMassPiCharged, random,
                    proton, pionMinus)) return;
  ValidateDecay(lambda, proton, kMassProton,
                pionMinus, kMassPiCharged, histograms);
  RecordProton(proton, targetProtonCM, sigma1670CM,
               protonMomentumCut, protonThetaCutDeg, histograms);
}

void GenerateLambda1405Chain(const TLorentzVector &sigma1670Lab,
                             const TLorentzVector &sigma1670CM,
                             const TLorentzVector &targetProtonCM,
                             TRandom3 &random, double protonMomentumCut,
                             double protonThetaCutDeg,
                             Histograms &histograms) {
  TLorentzVector lambda1405, pionFromSigma1670;
  if (!TwoBodyDecay(sigma1670Lab, kMassLambda1405, kMassPiCharged, random,
                    lambda1405, pionFromSigma1670)) return;
  ValidateDecay(sigma1670Lab, lambda1405, kMassLambda1405,
                pionFromSigma1670, kMassPiCharged, histograms);

  TLorentzVector sigmaPlus, pionFromLambda1405;
  if (!TwoBodyDecay(lambda1405, kMassSigmaPlus, kMassPiCharged, random,
                    sigmaPlus, pionFromLambda1405)) return;
  ValidateDecay(lambda1405, sigmaPlus, kMassSigmaPlus,
                pionFromLambda1405, kMassPiCharged, histograms);

  TLorentzVector proton, pion0;
  if (!TwoBodyDecay(sigmaPlus, kMassProton, kMassPi0, random,
                    proton, pion0)) return;
  ValidateDecay(sigmaPlus, proton, kMassProton, pion0, kMassPi0, histograms);
  RecordProton(proton, targetProtonCM, sigma1670CM,
               protonMomentumCut, protonThetaCutDeg, histograms);
}

void FinalizeAcceptance(Histograms &histograms) {
  histograms.protonAcceptance->Divide(histograms.productionProtonCut,
                                      histograms.productionAll,
                                      1.0, 1.0, "B");
  histograms.protonAcceptance->SetMinimum(0.0);
  histograms.protonAcceptance->SetMaximum(1.05);
}

void PrintSummary(const Histograms &histograms) {
  const double acceptance = histograms.generated > 0
    ? 100.0*histograms.passedProtonCut/histograms.generated : 0.0;
  std::cout << histograms.label << "\n"
            << "  generated final protons: " << histograms.generated << "\n"
            << "  passing proton cut: " << histograms.passedProtonCut
            << " (" << acceptance << " %)\n"
            << "  max four-momentum residual: "
            << histograms.maxFourMomentumResidual << " GeV\n"
            << "  max on-shell mass residual: "
            << histograms.maxMassShellResidual << " GeV/c^2" << std::endl;
  if (histograms.maxFourMomentumResidual > kToleranceGeV ||
      histograms.maxMassShellResidual > kToleranceGeV)
    throw std::runtime_error("four-vector validation failed");
}

void WriteHistograms(Histograms &histograms) {
  histograms.protonMomentumVsTheta->Write();
  histograms.protonMomentum->Write();
  histograms.protonTheta->Write();
  histograms.productionAll->Write();
  histograms.productionProtonCut->Write();
  histograms.protonAcceptance->Write();
}

} // namespace Sigma1670ProtonKinematics

void sigma1670_proton_kinematics(Long64_t numberOfEvents = 300000,
                                 double kaonMomentumLab = 1.8,
                                 double protonMomentumCut = 1.1,
                                 double protonThetaCutDeg = 15.0,
                                 UInt_t randomSeed = 1670) {
  using namespace Sigma1670ProtonKinematics;

  const TLorentzVector kaonLab(
    0.0, 0.0, kaonMomentumLab,
    std::sqrt(kaonMomentumLab*kaonMomentumLab + kMassKMinus*kMassKMinus));
  const TLorentzVector targetProtonLab(0.0, 0.0, 0.0, kMassProton);
  const TLorentzVector initialLab = kaonLab + targetProtonLab;
  const double sqrtS = initialLab.M();
  if (sqrtS < kMassSigma1670 + kMassPiCharged)
    throw std::runtime_error("K- p energy is below Sigma(1670)+ pi- threshold");

  const TVector3 labToCM = initialLab.BoostVector();
  TLorentzVector initialCM = initialLab;
  TLorentzVector targetProtonCM = targetProtonLab;
  initialCM.Boost(-labToCM);
  targetProtonCM.Boost(-labToCM);

  Histograms sigma0 = MakeHistograms(
    "Sigma0Pi",
    "#Sigma(1670)^{+}#rightarrow#Sigma^{0}#pi^{+}, #Sigma^{0}#rightarrow#Lambda#gamma, #Lambda#rightarrowp#pi^{-}");
  Histograms lambda1405 = MakeHistograms(
    "Lambda1405Pi",
    "#Sigma(1670)^{+}#rightarrow#Lambda(1405)#pi^{+}, #Lambda(1405)#rightarrow#Sigma^{+}#pi^{-}, #Sigma^{+}#rightarrowp#pi^{0}");

  TRandom3 random(randomSeed);
  for (Long64_t event = 0; event < numberOfEvents; ++event) {
    // Generate the common K- p -> Sigma(1670)+ pi- production kinematics once
    // per event. Both decay hypotheses therefore receive the same parent
    // Sigma(1670) four-vector and production angle.
    TLorentzVector sigma1670CM, productionPionCM;
    if (!TwoBodyDecay(initialCM, kMassSigma1670, kMassPiCharged, random,
                      sigma1670CM, productionPionCM)) continue;
    ValidateDecay(initialCM, sigma1670CM, kMassSigma1670,
                  productionPionCM, kMassPiCharged, sigma0);
    ValidateDecay(initialCM, sigma1670CM, kMassSigma1670,
                  productionPionCM, kMassPiCharged, lambda1405);

    TLorentzVector sigma1670Lab = sigma1670CM;
    sigma1670Lab.Boost(labToCM);

    GenerateSigma0Chain(sigma1670Lab, sigma1670CM, targetProtonCM, random,
                        protonMomentumCut, protonThetaCutDeg, sigma0);
    GenerateLambda1405Chain(sigma1670Lab, sigma1670CM, targetProtonCM, random,
                            protonMomentumCut, protonThetaCutDeg, lambda1405);
  }

  FinalizeAcceptance(sigma0);
  FinalizeAcceptance(lambda1405);
  std::cout << "K- lab momentum: " << kaonMomentumLab << " GeV/c"
            << "  sqrt(s): " << sqrtS << " GeV\n"
            << "Proton cut: p_lab > " << protonMomentumCut
            << " GeV/c and theta_lab < " << protonThetaCutDeg << " deg\n";
  PrintSummary(sigma0);
  PrintSummary(lambda1405);

  const char *pdf = "sigma1670_proton_kinematics.pdf";
  TCanvas canvas("c_sigma1670_proton", "Sigma(1670) proton kinematics", 950, 750);
  canvas.Print(Form("%s[", pdf));

  canvas.SetRightMargin(0.15);
  sigma0.protonMomentumVsTheta->Draw("COLZ");
  canvas.Print(pdf);
  lambda1405.protonMomentumVsTheta->Draw("COLZ");
  canvas.Print(pdf);

  canvas.SetRightMargin(0.05);
  canvas.Clear();
  canvas.Divide(2, 1);
  canvas.cd(1);
  sigma0.protonMomentum->SetLineColor(kBlue + 1);
  lambda1405.protonMomentum->SetLineColor(kRed + 1);
  sigma0.protonMomentum->Draw("HIST");
  lambda1405.protonMomentum->Draw("HIST SAME");
  auto *momentumLegend = new TLegend(0.48, 0.74, 0.88, 0.88);
  momentumLegend->AddEntry(sigma0.protonMomentum, "#Sigma^{0}#pi^{+} chain", "l");
  momentumLegend->AddEntry(lambda1405.protonMomentum, "#Lambda(1405)#pi^{+} chain", "l");
  momentumLegend->Draw();
  canvas.cd(2);
  sigma0.protonTheta->SetLineColor(kBlue + 1);
  lambda1405.protonTheta->SetLineColor(kRed + 1);
  sigma0.protonTheta->Draw("HIST");
  lambda1405.protonTheta->Draw("HIST SAME");
  auto *thetaLegend = new TLegend(0.48, 0.74, 0.88, 0.88);
  thetaLegend->AddEntry(sigma0.protonTheta, "#Sigma^{0}#pi^{+} chain", "l");
  thetaLegend->AddEntry(lambda1405.protonTheta, "#Lambda(1405)#pi^{+} chain", "l");
  thetaLegend->Draw();
  canvas.Print(pdf);

  canvas.Clear();
  sigma0.protonAcceptance->SetLineColor(kBlue + 1);
  sigma0.protonAcceptance->SetMarkerColor(kBlue + 1);
  sigma0.protonAcceptance->SetMarkerStyle(20);
  lambda1405.protonAcceptance->SetLineColor(kRed + 1);
  lambda1405.protonAcceptance->SetMarkerColor(kRed + 1);
  lambda1405.protonAcceptance->SetMarkerStyle(21);
  sigma0.protonAcceptance->Draw("E1");
  lambda1405.protonAcceptance->Draw("E1 SAME");
  auto *acceptanceLegend = new TLegend(0.54, 0.74, 0.89, 0.88);
  acceptanceLegend->AddEntry(sigma0.protonAcceptance, "#Sigma^{0}#pi^{+} chain", "lep");
  acceptanceLegend->AddEntry(lambda1405.protonAcceptance, "#Lambda(1405)#pi^{+} chain", "lep");
  acceptanceLegend->Draw();
  canvas.Print(pdf);
  canvas.Print(Form("%s]", pdf));

  TFile output("sigma1670_proton_kinematics.root", "RECREATE");
  WriteHistograms(sigma0);
  WriteHistograms(lambda1405);
  output.Close();
  std::cout << "Wrote " << pdf << " and sigma1670_proton_kinematics.root" << std::endl;
}
