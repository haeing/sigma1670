// K- p -> Σ(1670) π -> Λ(1405) π π -> Σ π π π -> p π π π π

#include <TFile.h>
#include <TRandom3.h>
#include <TH2F.h>
#include <TCanvas.h>
#include <TLorentzVector.h>
#include <TMath.h>
#include <iostream>

const int nbin_sig = 20;

bool TwoBodyDecay(TLorentzVector& parent,
                  double m1, double m2,
                  TLorentzVector& d1, TLorentzVector& d2)
{
  const double M  = parent.M();
  if (M < m1 + m2) return false;
  
  const double masses[2] = {m1, m2};
  TGenPhaseSpace event;
  event.SetDecay(parent,2,masses);
  event.Generate();
  d1 = *event.GetDecay(0);
  d2 = *event.GetDecay(1);

  return true;
}

void phase_production_Sigmapipi(Long64_t Nevt = 300000, double pK_lab_GeV = 1.8, bool usePi0_in_production = false)
{
  // -------- masses (GeV) ----------
  const double mK   = 0.493677;       // K-
  const double mp   = 0.9382720813;   // proton
  const double mSigStar = 1.670;      // Σ(1670) (fixed mass)
  const double mSig0 = 1.192642;      // Σ0
  const double mSigp = 1.18937;       // Σ+
  const double mSigm = 1.197449;      // Σ-
  const double mLam1670 = 1.674;      // Λ(1674)
  const double mLam1405 = 1.4051;     // Λ(1405)
  const double mLam  = 1.115683;      // Λ
  const double mpiC  = 0.13957039;    // π±
  const double mpi0  = 0.1349768;     // π0
  const double mGam  = 0.0;           // γ

  const double mPiProd = usePi0_in_production ? mpi0 : mpiC; // production π mass

  // -------- initial 4-vectors (lab) ----------
  TLorentzVector k_lab(0,0,pK_lab_GeV, std::sqrt(pK_lab_GeV*pK_lab_GeV + mK*mK));
  TLorentzVector p_tgt(0,0,0, mp);
  TLorentzVector Ptot = k_lab + p_tgt;


  // CM frame of initial state
  TVector3 beta_CM = Ptot.BoostVector();

  TLorentzVector p_tgt_CM;
  p_tgt_CM = p_tgt;
  p_tgt_CM.Boost(-beta_CM);

  // Hist: x=p (GeV/c), y=theta (deg)
  
  TH2F *h_p_theta = new TH2F("h_p_theta",
    "Final proton (lab): momentum vs polar angle; p_{p} [GeV/c]; #theta_{p} [deg]",
    200, 0.0, 2.5, 90, 0.0, 90.0);

  TH2F *h_pi_prod_p_theta = new TH2F("h_pi_prod_p_theta",
    "Production #pi from K^{-}p #rightarrow #Sigma(1670)#pi (lab);p_{#pi} [GeV/c];#theta_{#pi} [deg]",
    200, 0.0, 2.5, 180, 0.0, 180.0);

  TH1F *h_sigma = new TH1F("h_sigma","#Sigma(1670) production angle in overall CM;cos#theta_{p_{target},#Sigma*}^{CM};Entries",nbin_sig,-1.,1.);
  TH1F *h_sigma_e42 = new TH1F("h_sigma_e42","#Sigma(1670) production angle in overall CM;cos#theta_{p_{target},#Sigma*}^{CM};Entries",nbin_sig,-1.,1.); 

  TRandom3 rng(0);

  Long64_t nacc = 0;
  for (Long64_t i=0; i<Nevt; ++i) {
    // --- Step 1: K- p -> Σ*(1670) + π  (two-body in CM) ---
    TLorentzVector sigstar_CM, pi_prod_CM;

    // Build total in CM
    TLorentzVector P_CM = Ptot;
    P_CM.Boost(-beta_CM); // to CM
    
    // Make two-body in CM then boost to LAB
    TLorentzVector sigstar_lab, pi_prod_lab;
    if (!TwoBodyDecay(P_CM, mSigStar, mPiProd, sigstar_CM, pi_prod_CM))
      continue;

    // boost CM daughters back to LAB
    sigstar_lab = sigstar_CM; pi_prod_lab = pi_prod_CM;
    sigstar_lab.Boost(beta_CM);
    pi_prod_lab.Boost(beta_CM);

    // --- Step 2: Σ*(1670) -> Λ(1405) + π (two-body in Σ* rest) ---
    TLorentzVector lam1405_lab, pi_from_sigstar_lab;
    if (!TwoBodyDecay(sigstar_lab, mLam1405, mpiC, lam1405_lab, pi_from_sigstar_lab))
      continue;
    
    // --- Step 3: Λ(1405) -> Σ + π ---
    TLorentzVector sig_lab, pi_from_lam1405_lab;
    if (!TwoBodyDecay(lam1405_lab, mSigp, mpiC, sig_lab, pi_from_lam1405_lab))
      continue;

    // --- Step 4: Σ -> p + π ---
    TLorentzVector p_fin_lab, pi_from_sig_lab;
    if (!TwoBodyDecay(sig_lab, mp, mpi0, p_fin_lab, pi_from_sig_lab))
      continue;

    // Record proton lab kinematics
    const double pmag  = p_fin_lab.P();
    const double theta = p_fin_lab.Vect().Theta() * 180.0 / TMath::Pi();

    const double pi_prod_p = pi_prod_lab.P();
    const double pi_prod_theta =
      pi_prod_lab.Vect().Theta() * 180.0 / TMath::Pi();


    // Angle between the target-proton and Sigma(1670) momenta
    // in the overall K-p center-of-mass frame.
    const double cosTheta_target_sigma =
      p_tgt_CM.Vect().Unit().Dot(sigstar_CM.Vect().Unit());

    

    h_p_theta->Fill(pmag, theta);
    h_pi_prod_p_theta->Fill(pi_prod_p, pi_prod_theta);
    h_sigma->Fill(cosTheta_target_sigma);
    if(pmag > 1.1 && theta < 15)h_sigma_e42->Fill(cosTheta_target_sigma);
    ++nacc;
  }

  std::cout << "Generated: " << Nevt << "  |  Accepted (all decays valid): " << nacc << std::endl;

  TCanvas *c1 = new TCanvas("c1","c1",900,750);
  c1->SetRightMargin(0.16);
  h_p_theta->SetContour(100);
  h_p_theta->Draw("COLZ");

  TCanvas *c3 = new TCanvas("c3","Production pion lab phase space",900,750);
  c3->SetRightMargin(0.16);
  h_pi_prod_p_theta->SetContour(100);
  h_pi_prod_p_theta->Draw("COLZ");

  TCanvas *c2 = new TCanvas("c2","c2",900,750);
  c2->SetRightMargin(0.16);
  //h_sigma->SetContour(100);
  h_sigma->SetMinimum(0);
  h_sigma->SetMaximum(Nevt / nbin_sig * 1.2);
  h_sigma->Draw();
  h_sigma_e42->SetLineColor(kRed);
  h_sigma_e42->Draw("same");

  TLegend *leg = new TLegend(0.6, 0.7, 0.9, 0.9);
  leg->AddEntry(h_sigma, "Generated", "l");
  leg->AddEntry(h_sigma_e42, "E42 Range", "l");
  
  leg->Draw("same");
  // Optional: save
  TFile outf("km_p_chain.root","RECREATE");
  //h_p_theta->Write();
  //outf.Close();

}
