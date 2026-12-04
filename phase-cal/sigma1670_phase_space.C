// root -l -b -q 'sigma1670_phase_space.C(20000, 1.17)'
#include <TFile.h>
#include <TGenPhaseSpace.h>
#include <TH2D.h>
#include <TLorentzVector.h>
#include <TParameter.h>
#include <TRandom.h>
#include <TTree.h>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace Sigma1670PhaseSpace {

constexpr double massKaon = 0.493677;
constexpr double massProton = 0.9382720813;
constexpr double massPion = 0.13957039;
constexpr double massPi0 = 0.1349768;
constexpr double massSigma0 = 1.192642;
constexpr double massSigmaPlus = 1.18937;
constexpr double massLambda = 1.115683;
constexpr double massSigma1670 = 1.670;
constexpr double massLambda1405 = 1.4051;

std::array<TLorentzVector, 2> Decay(TLorentzVector parent,
                                 double firstMass, double secondMass) {
  double masses[] = {firstMass, secondMass};
  TGenPhaseSpace generator;
  if (!generator.SetDecay(parent, 2, masses))
    throw std::runtime_error("Two-body decay is below threshold");
  // The phase-space weight is constant for a fixed-mass two-body decay.
  generator.Generate();
  return {*generator.GetDecay(0), *generator.GetDecay(1)};
}

template <std::size_t N>
void Record(const TLorentzVector &initial, const TVector3 &labToCM,
            const std::array<TLorentzVector, N> &final,
            std::array<TH2D *, N> &labPlots, std::array<TH2D *, N> &cmPlots,
            TTree &tree) {
  TLorentzVector sum;
  for (const auto &particle : final) sum += particle;
  const auto residual = sum - initial;
  if (residual.Vect().Mag() > 1e-9 || std::abs(residual.E()) > 1e-9)
    throw std::runtime_error("Final-state four-momentum does not close");

  for (std::size_t i = 0; i < N; ++i) {
    auto cm = final[i];
    cm.Boost(labToCM);
    labPlots[i]->Fill(final[i].CosTheta(), final[i].P());
    cmPlots[i]->Fill(cm.CosTheta(), cm.P());
  }
  if (tree.Fill() < 0) throw std::runtime_error("Could not fill event tree");
}

template <std::size_t N>
void Book(TTree &tree, std::array<TLorentzVector, N> &final,
          const std::array<const char *, N> &names,
          std::array<TH2D *, N> &labPlots, std::array<TH2D *, N> &cmPlots,
          double maxLabP, double maxCmP) {
  for (std::size_t i = 0; i < N; ++i) {
    tree.Branch(names[i], &final[i]);
    labPlots[i] = new TH2D(TString::Format("lab_%s", names[i]),
        ";cos#theta_{lab};p_{lab} (GeV/c)", 80, -1, 1, 100, 0, maxLabP);
    cmPlots[i] = new TH2D(TString::Format("cm_%s", names[i]),
        ";cos#theta_{CM};p_{CM} (GeV/c)", 80, -1, 1, 100, 0, maxCmP);
  }
}
} // namespace Sigma1670PhaseSpace

void sigma1670_phase_space(Long64_t events = 20000, double beamMomentum = 1.17,
                           UInt_t seed = 1670,
                           const char *output = "sigma1670_phase_space.root") {
  using namespace Sigma1670PhaseSpace;
  if (events <= 0 || !std::isfinite(beamMomentum) || beamMomentum <= 0)
    throw std::invalid_argument("Set a positive event count and beam momentum");

  const TLorentzVector initial(0, 0, beamMomentum,
      std::hypot(beamMomentum, massKaon) + massProton);
  const double sqrtS = initial.M();
  if (sqrtS <= massSigma1670 + massPion)
    throw std::invalid_argument("K- p energy is at or below Sigma(1670)+ pi- threshold");

  TFile file(output, "RECREATE");
  if (file.IsZombie()) throw std::runtime_error("Could not open output ROOT file");
  gRandom->SetSeed(seed);
  TParameter<double>("beam_momentum_GeV_c", beamMomentum).Write();
  TParameter<double>("sqrt_s_GeV", sqrtS).Write();
  TParameter<Long64_t>("events_per_channel", events).Write();
  TParameter<Long64_t>("seed", gRandom->GetSeed()).Write();

  auto *sigmaDir = file.mkdir("Sigma0Pi");
  sigmaDir->cd();
  std::array<TLorentzVector, 5> sigmaFinal;
  std::array<TH2D *, 5> sigmaLab, sigmaCM;
  TTree sigmaTree("events", "Sigma0 chain, final-state lab four-vectors in GeV");
  Book(sigmaTree, sigmaFinal,
       {"proton", "pim_from_Lambda", "gamma_from_Sigma0", "pip_from_Sigma1670",
        "pim_from_production"}, sigmaLab, sigmaCM, initial.E(), sqrtS);
  TH2D sigmaDalitz("dalitz", ";M^{2}(#Sigma^{0}#pi^{+}) (GeV^{2}/c^{4});"
      "M^{2}(#pi^{+}#pi^{-}_{prod}) (GeV^{2}/c^{4})", 120, 2.70, 2.88,
      120, 4 * massPion * massPion, std::pow(sqrtS - massSigma0, 2));

  file.cd();
  auto *lambdaDir = file.mkdir("Lambda1405Pi");
  lambdaDir->cd();
  std::array<TLorentzVector, 6> lambdaFinal;
  std::array<TH2D *, 6> lambdaLab, lambdaCM;
  TTree lambdaTree("events", "Lambda(1405) chain, final-state lab four-vectors in GeV");
  Book(lambdaTree, lambdaFinal,
       {"proton", "gamma1_from_pi0", "gamma2_from_pi0", "pim_from_Lambda1405",
        "pip_from_Sigma1670", "pim_from_production"}, lambdaLab, lambdaCM,
       initial.E(), sqrtS);
  TH2D lambdaDalitz("dalitz", ";M^{2}(#Lambda(1405)#pi^{+}) (GeV^{2}/c^{4});"
      "M^{2}(#pi^{+}#pi^{-}_{prod}) (GeV^{2}/c^{4})", 120, 2.70, 2.88,
      120, 4 * massPion * massPion, std::pow(sqrtS - massLambda1405, 2));

  const auto labToCM = -initial.BoostVector();
  for (Long64_t i = 0; i < events; ++i) {
    const auto [sigma1670, productionPion] = Decay(initial, massSigma1670, massPion);

    const auto [sigma0, sigmaPion] = Decay(sigma1670, massSigma0, massPion);
    const auto [lambda, sigmaPhoton] = Decay(sigma0, massLambda, 0.0);
    const auto [sigmaProton, lambdaPion] = Decay(lambda, massProton, massPion);
    sigmaFinal = {sigmaProton, lambdaPion, sigmaPhoton, sigmaPion, productionPion};
    Record(initial, labToCM, sigmaFinal, sigmaLab, sigmaCM, sigmaTree);
    sigmaDalitz.Fill((sigma0 + sigmaPion).M2(), (sigmaPion + productionPion).M2());

    const auto [lambda1405, lambda1405Pion] = Decay(sigma1670, massLambda1405, massPion);
    const auto [sigmaPlus, pionFromLambda1405] = Decay(lambda1405, massSigmaPlus, massPion);
    const auto [lambdaProton, pi0] = Decay(sigmaPlus, massProton, massPi0);
    const auto [photon1, photon2] = Decay(pi0, 0.0, 0.0);
    lambdaFinal = {lambdaProton, photon1, photon2, pionFromLambda1405,
                   lambda1405Pion, productionPion};
    Record(initial, labToCM, lambdaFinal, lambdaLab, lambdaCM, lambdaTree);
    lambdaDalitz.Fill((lambda1405 + lambda1405Pion).M2(),
                     (lambda1405Pion + productionPion).M2());
  }

  if (file.Write() <= 0 || file.TestBit(TFile::kWriteError))
    throw std::runtime_error("Could not write phase-space ROOT file");
  std::cout << output << " — " << events << " events per channel, p(K-) = "
            << beamMomentum << " GeV/c, sqrt(s) = " << sqrtS << " GeV\n";
}
